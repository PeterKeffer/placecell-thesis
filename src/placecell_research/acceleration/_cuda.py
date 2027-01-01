"""CUDA tiles keep 16 batch entries contiguous for vectorized loads."""

from functools import cache
from pathlib import Path

import torch
from torch import Tensor


@cache
def _kernel(device: torch.device, lstm: bool, backward: bool):
    if torch.version.hip:
        raise RuntimeError("The fused CUDA kernel requires NVIDIA's 32-thread warps.")
    if not hasattr(torch.cuda, "_compile_kernel"):
        raise RuntimeError(
            "cuda_fused requires torch.cuda._compile_kernel. Use cuda_graph or native."
        )
    warps = 8 if backward else (2 if lstm else 4)
    source = f"#define LSTM {int(lstm)}\n#define WARPS {warps}\n"
    source += Path(__file__).with_name("recurrent.cu").read_text()
    name = "backward_step" if backward else "forward_step"
    groups = 1 if backward else (4 if lstm else 3)
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(source, name), (32 * warps * groups, 1, 1)


def _pack(values: Tensor) -> Tensor:
    return values.unflatten(1, (-1, 16)).transpose(2, 3).contiguous()


def unpack(values: Tensor) -> Tensor:
    return values.transpose(2, 3).contiguous().flatten(1, 2)


def forward(gates: Tensor, weight: Tensor, bias: Tensor, lstm: bool):
    gates = _pack(gates)
    steps, tiles, _, _ = gates.shape
    width = weight.size(1)
    packed = weight.view(-1, width // 4, 4, width).permute(1, 0, 3, 2).contiguous()
    hidden = gates.new_empty((steps + 1, tiles, width, 16))
    hidden[0].zero_()
    state = gates.new_empty((steps + int(lstm), tiles, width, 16))
    if lstm:
        state[0].zero_()
    kernel, block = _kernel(gates.device, lstm, False)
    args = [packed, gates, state, hidden, bias.contiguous()]
    with torch.cuda.device(gates.device):
        for t in range(steps):
            kernel(grid=(width // 4, tiles, 1), block=block, args=[*args, t])
    return gates, hidden, state


def backward(weight, gates, hidden, state, grad_output, grad_cell, lstm):
    steps, tiles, _, _ = gates.shape
    width = weight.size(1)
    packed = weight.view(len(weight), -1, 4).transpose(0, 1).contiguous()
    input_grad = torch.empty_like(gates)
    recurrent_grad = input_grad if lstm else torch.empty_like(gates)
    kernel, block = _kernel(gates.device, lstm, True)
    args = [packed, gates, state, hidden, grad_output, grad_cell, input_grad, recurrent_grad]
    with torch.cuda.device(gates.device):
        for t in reversed(range(steps)):
            kernel(grid=(width // 4, tiles, 1), block=block, args=[*args, t, steps])
    return input_grad, recurrent_grad
