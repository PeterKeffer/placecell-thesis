"""Compare each GPU implementation to independent CPU PyTorch, including terminal states."""

import pytest
import torch
from torch import nn

from placecell_research.acceleration import fused_recurrent
from placecell_research.acceleration.recurrent import _weight_gradient


@pytest.fixture(params=["mps", "mps_mixed", "cuda"])
def gpu(request, monkeypatch):
    device = request.param.split("_")[0]
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda":
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    return device, request.param == "mps_mixed"


def _outputs(result):
    sequence, state = result
    return (sequence, *state) if isinstance(state, tuple) else (sequence, state)


@pytest.mark.parametrize("kind,width", [(nn.LSTM, 1024), (nn.GRU, 512)])
@pytest.mark.parametrize("batch,steps,layers", [(16, 1, 1), (32, 7, 2), (16, 128, 1)])
def test_fused_matches_native_outputs_and_derivatives(gpu, kind, width, batch, steps, layers):
    torch.manual_seed(42)
    if kind is nn.GRU and steps == 128:
        steps = 127
    layer = kind(width, width, num_layers=layers, batch_first=True)
    inputs = torch.randn(steps, batch, width).transpose(0, 1).requires_grad_()
    expected = _outputs(layer(inputs))
    upstream = tuple(torch.randn_like(value) for value in expected)
    expected_grads = torch.autograd.grad(expected, (inputs, *layer.parameters()), upstream)

    device, mixed = gpu
    layer.to(device)
    device_inputs = inputs.detach().to(device).requires_grad_()
    actual = _outputs(fused_recurrent(layer, device_inputs, mixed=mixed))
    actual_grads = torch.autograd.grad(
        actual,
        (device_inputs, *layer.parameters()),
        tuple(value.to(device) for value in upstream),
    )
    for reference, result in zip(expected + expected_grads, actual + actual_grads, strict=True):
        result = result.detach().cpu()
        assert result.dtype == torch.float32
        if mixed:
            assert (result - reference).norm() <= 0.005 * reference.norm()
            continue
        # Parameter gradients sum up to 2,048 contributions in a different order.
        assert (result - reference).norm() <= 3e-6 * reference.norm()
        torch.testing.assert_close(result, reference, rtol=1e-4, atol=1e-4)


def test_saturated_lstm_cell_only_backward(gpu):
    device, mixed = gpu
    layer = nn.LSTM(1024, 1024, batch_first=True, device=device)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.zero_()
        layer.bias_ih_l0.fill_(100)
        layer.bias_ih_l0[2048:2560].neg_()
    inputs = torch.zeros(16, 128, 1024, device=device, requires_grad=True)
    sequence, (_, cell) = fused_recurrent(layer, inputs, mixed=mixed)
    cell.sum().backward()
    assert torch.isfinite(inputs.grad).all()
    assert torch.isfinite(sequence).all()
    assert (cell[:, :, :512] == -128).all() and (cell[:, :, 512:] == 128).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
@pytest.mark.parametrize("steps", [2047, 2048])
def test_long_mps_weight_gradient(steps):
    generator = torch.Generator().manual_seed(7)
    gradients = torch.randn(32 * steps, 32, generator=generator)
    inputs = torch.randn(32 * steps, 16, generator=generator)
    expected = gradients.double().T @ inputs.double()
    actual = _weight_gradient(gradients.to("mps"), inputs.to("mps")).cpu()
    assert (actual - expected).norm() <= 5e-6 * expected.norm()


def test_fused_rejects_unsupported_inputs_before_kernel_launch():
    layer = nn.GRU(512, 512, batch_first=True)
    with pytest.raises(ValueError, match="multiple of 16"):
        fused_recurrent(layer, torch.zeros(15, 7, 512))
    with pytest.raises(ValueError, match="MPS or CUDA"):
        fused_recurrent(layer, torch.zeros(16, 7, 512))
    with pytest.raises(ValueError, match="batch-first"):
        fused_recurrent(nn.LSTM(512, 512, batch_first=True), torch.zeros(16, 7, 512))
