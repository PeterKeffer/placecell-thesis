"""Metal tiles keep the hidden channel contiguous for SIMD-group matrix products."""

from functools import cache
from pathlib import Path

import torch
from torch import Tensor


@cache
def _library(dtype: torch.dtype):
    if not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError(
            "Metal recurrence requires torch.mps.compile_shader. Use native or update torch."
        )
    source = Path(__file__).with_name("recurrent.metal").read_text()
    if dtype == torch.float16:
        source = "#define MIXED_PRECISION\n" + source
    return torch.mps.compile_shader(source)


def forward(gates: Tensor, weight: Tensor, bias: Tensor, lstm: bool):
    steps, batch, _ = gates.shape
    width = weight.size(1)
    packed = weight.view(-1, width // 8, 8, width).permute(1, 3, 0, 2).contiguous()
    hidden = gates.new_empty((steps + 1, batch, width))
    hidden[0].zero_()
    state = gates.new_empty(
        (steps + int(lstm), batch, width), dtype=torch.float32 if lstm else gates.dtype
    )
    library = _library(gates.dtype)
    if lstm:
        state[0].zero_()
        kernel = library.lstm_forward
        args = (packed, gates, state, hidden)
    else:
        kernel = library.gru_forward
        args = (packed, gates, state, hidden, bias.contiguous())
    grid = (width // 8 * 128, batch // 16)
    for t in range(steps):
        kernel(*args, t, threads=grid, group_size=(128, 1))
    return gates, hidden, state


def backward(weight, gates, hidden, state, grad_output, grad_cell, lstm):
    steps, batch, _ = gates.shape
    width = weight.size(1)
    packed = weight.view(len(weight), -1, 8).transpose(0, 1).contiguous()
    input_grad = torch.empty_like(gates)
    library = _library(gates.dtype)
    if lstm:
        recurrent_grad = input_grad
        kernel, group = library.lstm_backward, 64
        args = (packed, gates, state, grad_output, grad_cell, input_grad)
    else:
        recurrent_grad = torch.empty_like(gates)
        kernel, group = library.gru_backward, 128
        args = (packed, gates, state, hidden, grad_output, grad_cell, input_grad, recurrent_grad)
    grid = (width // 8 * group, batch // 16)
    for t in reversed(range(steps)):
        kernel(*args, t, steps, threads=grid, group_size=(group, 1))
    return input_grad, recurrent_grad
