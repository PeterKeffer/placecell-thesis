"""First-order recurrence. PyTorch handles all time-independent matrix products."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch.nn.functional import linear

from . import _cuda, _metal

if TYPE_CHECKING:
    from placecell_research.config.schema import TrainingAcceleration

_mode: ContextVar[TrainingAcceleration] = ContextVar("recurrent_acceleration", default="native")


@contextmanager
def training_recurrence(mode: TrainingAcceleration):
    """Scope dispatch to the student, teacher and predictor of a single training forward."""
    token = _mode.set(mode)
    try:
        yield
    finally:
        _mode.reset(token)


def run_recurrent(layer: nn.GRU | nn.LSTM, inputs: Tensor, initial_state):
    mode = _mode.get()
    if initial_state is None:
        if mode in ("cuda_fused", "mps_fused", "mps_mixed") and inputs.size(0) % 16 == 0:
            return fused_recurrent(layer, inputs, mixed=mode == "mps_mixed")
        if mode == "cuda_mixed":
            with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                sequence, state = layer(inputs)
            if isinstance(state, tuple):
                return sequence.float(), (state[0].float(), state[1].float())
            return sequence.float(), state.float()
    return run_native_recurrent(layer, inputs, initial_state)


def run_native_recurrent(layer: nn.GRU | nn.LSTM, inputs: Tensor, initial_state):
    # PyTorch 2.16's oneDNN cannot create the single-sequence LSTM inference primitive on Mac.
    if (
        sys.platform == "darwin"
        and inputs.device.type == "cpu"
        and inputs.size(0) == 1
        and isinstance(layer, nn.LSTM)
        and not torch.is_grad_enabled()
    ):
        with torch.backends.mkldnn.flags(enabled=False, allow_tf32=None):
            return layer(inputs, initial_state)
    return layer(inputs, initial_state)


def _unpack(values: Tensor) -> Tensor:
    return _cuda.unpack(values) if values.is_cuda else values


def _weight_gradient(gradients: Tensor, inputs: Tensor) -> Tensor:
    # MPS slows down sharply for a single reduction over a full 32 x 2048 batch.
    rows = 32768
    if gradients.device.type != "mps" or gradients.size(0) <= rows:
        return gradients.T @ inputs
    result = gradients[:rows].T @ inputs[:rows]
    for start in range(rows, gradients.size(0), rows):
        result.addmm_(gradients[start : start + rows].T, inputs[start : start + rows])
    return result


class _Layer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight_ih, weight_hh, bias_ih, bias_hh, lstm):
        backend = _cuda if inputs.is_cuda else _metal
        bias = bias_ih + bias_hh if lstm else bias_ih
        projected = linear(inputs, weight_ih, bias)
        gates, hidden, state = backend.forward(projected, weight_hh, bias_hh, lstm)
        ctx.save_for_backward(inputs, weight_ih, weight_hh, gates, hidden, state)
        ctx.lstm = lstm
        ctx.set_materialize_grads(False)
        return hidden[1:], state[-1:] if lstm else None

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output, grad_cell):
        inputs, weight_ih, weight_hh, gates, hidden, state = ctx.saved_tensors
        backend = _cuda if inputs.is_cuda else _metal
        if grad_output is None:
            grad_output = torch.zeros_like(hidden[1:])
        # The kernel overwrites the carry. A terminal cell gradient can alias another input.
        carry = (
            torch.zeros_like(hidden[0], dtype=torch.float32)
            if grad_cell is None
            else grad_cell.clone(memory_format=torch.contiguous_format)
        )
        input_grad, recurrent_grad = backend.backward(
            weight_hh, gates, hidden, state, grad_output.contiguous(), carry, ctx.lstm
        )
        # Only the GRU candidate applies the reset gate after the recurrent projection.
        grad_ih = _unpack(input_grad).flatten(0, 1)
        grad_hh = grad_ih if ctx.lstm else _unpack(recurrent_grad).flatten(0, 1)
        grad_bias = grad_ih.sum(0)
        return (
            (grad_ih @ weight_ih).view_as(inputs),
            _weight_gradient(grad_ih, inputs.flatten(0, 1)),
            _weight_gradient(grad_hh, _unpack(hidden[:-1]).flatten(0, 1)),
            grad_bias,
            grad_bias if ctx.lstm else grad_hh.sum(0),
            None,
        )


def fused_recurrent(layer: nn.GRU | nn.LSTM, inputs: Tensor, *, mixed: bool = False):
    """Run a batch-first LSTM or GRU from zero, returning the PyTorch sequence and states."""
    lstm = isinstance(layer, nn.LSTM)
    width = 1024 if lstm else 512
    if (
        not isinstance(layer, (nn.LSTM, nn.GRU))
        or layer.input_size != width
        or layer.hidden_size != width
        or layer.proj_size
        or not layer.batch_first
        or layer.bidirectional
        or not layer.bias
        or layer.dropout
    ):
        raise ValueError(
            "Expected a batch-first LSTM(1024, 1024) or GRU(512, 512) with bias, "
            "one direction, no projection and no dropout."
        )
    if inputs.ndim != 3 or inputs.size(2) != width or not inputs.numel() or inputs.size(0) % 16:
        raise ValueError(f"Expected nonempty [batch, time, {width}] with batch a multiple of 16.")
    gate_width = (4 if lstm else 3) * width
    if inputs.size(0) * inputs.size(1) * gate_width >= 2**31:
        raise ValueError("Recurrent gate tensor exceeds the kernel's 32-bit index range.")
    if (
        inputs.device.type not in ("mps", "cuda")
        or torch.is_autocast_enabled(inputs.device.type)
        or inputs.dtype != torch.float32
        or any(p.dtype != inputs.dtype or p.device != inputs.device for p in layer.parameters())
    ):
        raise ValueError("Expected FP32 inputs and weights on one MPS or CUDA device, no autocast.")
    if mixed and inputs.device.type != "mps":
        raise ValueError("Mixed custom kernels require MPS. On CUDA use cuda_mixed with cuDNN.")
    sequence = inputs.transpose(0, 1)
    if mixed:
        sequence = sequence.half(memory_format=torch.contiguous_format)
    else:
        sequence = sequence.contiguous()
    hidden, cells = [], []
    for weights in layer.all_weights:
        if [tuple(p.shape) for p in weights] != [(gate_width, width)] * 2 + [(gate_width,)] * 2:
            raise ValueError("Recurrent weights and biases do not match the layer dimensions.")
        if mixed:
            weights = [w.half() for w in weights]
        output, cell = _Layer.apply(sequence, *weights, lstm)
        sequence = _unpack(output)
        hidden.append(sequence[-1])
        if lstm:
            cells.append(_unpack(cell)[0])
    final_hidden = torch.stack(hidden).float()
    state = (final_hidden, torch.stack(cells)) if lstm else final_hidden
    # Keep time-major storage so the next recurrent layer reuses this buffer.
    return sequence.float().transpose(0, 1), state
