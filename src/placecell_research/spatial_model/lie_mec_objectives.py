"""Label-free, strictly isotropic self-supervised objectives for Lie-ReLU MEC operators.

Implements the exact three-term emergence objectives verified for:
  - 1D SO(2) HD ring operator (``FreeLieReLU1DOperator``): 4 angular shells + 1D path
    commutativity/reversibility + unit-sphere VICReg (zero neuron ordering, zero theta labels).
  - 2D R^2 hexagonal grid operator (``FreeLieReLU2DOperator``, A4_shell5_r52): 5 isotropic
    radial shells up to r = 5.2 + random SO(2) compass rotation + 2D Abelian path independence
    + unit-sphere VICReg (9/10 independent seeds full hexagonal, 0/10 squares, zero labels).
  - Multi-world zero-room-ID visual anchoring: within-walk variance floor preventing collapse.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .lie_mec import FreeLieReLU1DOperator, FreeLieReLU2DOperator

DEFAULT_1D_SHELLS: tuple[tuple[float, float], ...] = (
    (0.0, 0.6),
    (0.6, 1.3),
    (1.3, 2.2),
    (2.2, math.pi + 0.01),
)
DEFAULT_2D_SHELLS: tuple[tuple[float, float], ...] = (
    (0.0, 1.2),
    (1.2, 2.4),
    (2.4, 3.6),
    (3.6, 4.4),
    (4.4, 5.2),
)


def vicreg_unit_sphere_loss(
    states_flat: Tensor,
    *,
    target_std_mult: float = 0.76,
    cov_weight: float = 2.0,
) -> Tensor:
    """Periodicity-neutral variance floor and off-diagonal decorrelation on S^{D-1}_+."""
    if states_flat.ndim != 2 or states_flat.shape[0] < 2:
        raise ValueError(f"Expected states_flat shape (N >= 2, D), got {tuple(states_flat.shape)}.")
    dim = states_flat.shape[-1]
    std = torch.sqrt(states_flat.var(dim=0) + 1e-4)
    var_loss = F.relu(target_std_mult / math.sqrt(float(dim)) - std).mean()
    centered = states_flat - states_flat.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(states_flat.shape[0] - 1)
    off_cov = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / float(dim)
    return var_loss + cov_weight * off_cov


def within_walk_variance_loss(state_seq: Tensor, *, target_std_mult: float = 0.55) -> Tensor:
    """Prevent per-room collapse across shared zero-room-ID visual anchors."""
    if state_seq.ndim != 3 or state_seq.shape[1] < 2:
        raise ValueError(f"Expected state_seq shape (B, T >= 2, D), got {tuple(state_seq.shape)}.")
    target = target_std_mult / math.sqrt(float(state_seq.shape[-1]))
    std_walk = torch.sqrt(state_seq.var(dim=1, unbiased=False) + 1e-4)
    return F.relu(target - std_walk).mean()


def rotate_2d_velocity_batch(
    dx: Tensor,
    dy: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Random SO(2) compass rotation per trajectory (removes rectangular maze-wall 0/90 bias)."""
    if dx.ndim != 2 or dy.shape != dx.shape:
        raise ValueError(
            f"Expected matching (B, T) dx/dy, got {tuple(dx.shape)} and {tuple(dy.shape)}."
        )
    phi = torch.rand((dx.shape[0], 1), generator=generator, device=dx.device, dtype=dx.dtype) * (
        2.0 * math.pi
    )
    cos_p, sin_p = torch.cos(phi), torch.sin(phi)
    return cos_p * dx - sin_p * dy, sin_p * dx + cos_p * dy


def radial_1d_circle_loss(
    state_seq: Tensor,
    omega_seq: Tensor,
    *,
    sigma_theta: float = 0.58,
    shells: Sequence[tuple[float, float]] = DEFAULT_1D_SHELLS,
) -> Tensor:
    """Strictly isotropic 1D angular overlap balanced across angular shells (zero neuron order)."""
    if state_seq.ndim != 3 or omega_seq.shape != state_seq.shape[:2]:
        raise ValueError("Expected state_seq (B, T, D) and matching omega_seq (B, T).")
    seq_len = state_seq.shape[1]
    cum_w = torch.cumsum(omega_seq, dim=1)
    dth = cum_w.unsqueeze(2) - cum_w.unsqueeze(1)
    dth_abs = torch.atan2(torch.sin(dth), torch.cos(dth)).abs()
    chord_sq = 2.0 * (1.0 - torch.cos(dth))
    tri = torch.triu(
        torch.ones((seq_len, seq_len), device=state_seq.device, dtype=torch.bool), diagonal=1
    ).unsqueeze(0)

    dots = torch.bmm(state_seq, state_seq.transpose(1, 2))
    target = torch.exp(-0.5 * chord_sq / (sigma_theta * sigma_theta))
    diff_sq = (dots - target).pow(2)

    shell_losses = []
    for low, high in shells:
        mask = tri & (dth_abs > low) & (dth_abs <= high)
        if mask.any():
            shell_losses.append(diff_sq[mask].mean())
    if not shell_losses:
        return diff_sq[tri.expand_as(diff_sq)].mean()
    return torch.stack(shell_losses).mean()


def path_1d_independence_loss(
    operator: FreeLieReLU1DOperator,
    initial_state: Tensor,
    omega_seg: Tensor,
    *,
    neg_slope: float = 0.0,
) -> Tensor:
    """1D SO(2) commutativity, reversibility, and zero-velocity fixed point."""
    seq_len = omega_seg.shape[1]
    forward_state = initial_state
    for idx in range(1, seq_len):
        forward_state = operator.step(forward_state, omega_seg[:, idx], neg_slope=neg_slope)
    reversed_state = initial_state
    for idx in range(seq_len - 1, 0, -1):
        reversed_state = operator.step(reversed_state, omega_seg[:, idx], neg_slope=neg_slope)
    back_state = forward_state
    for idx in range(seq_len - 1, 0, -1):
        back_state = operator.step(back_state, -omega_seg[:, idx], neg_slope=neg_slope)
    zero_state = operator.step(
        initial_state, torch.zeros_like(omega_seg[:, 0]), neg_slope=neg_slope
    )
    return (
        0.4 * (forward_state - reversed_state).pow(2).sum(dim=-1).mean()
        + 0.4 * (back_state - initial_state).pow(2).sum(dim=-1).mean()
        + 0.2 * (zero_state - initial_state).pow(2).sum(dim=-1).mean()
    )


def radial_2d_shell_loss(
    state_seq: Tensor,
    dx_seq: Tensor,
    dy_seq: Tensor,
    *,
    sigma: float = 1.22,
    shells: Sequence[tuple[float, float]] = DEFAULT_2D_SHELLS,
) -> Tensor:
    """Strictly rotationally isotropic 2D Gaussian overlap balanced equally across radial shells."""
    if state_seq.ndim != 3 or dx_seq.shape != state_seq.shape[:2] or dy_seq.shape != dx_seq.shape:
        raise ValueError("Expected state_seq (B, T, D) and matching dx_seq, dy_seq (B, T).")
    seq_len = state_seq.shape[1]
    cx = torch.cumsum(dx_seq, dim=1)
    cy = torch.cumsum(dy_seq, dim=1)
    ddx = cx.unsqueeze(2) - cx.unsqueeze(1)
    ddy = cy.unsqueeze(2) - cy.unsqueeze(1)
    radius_sq = ddx * ddx + ddy * ddy
    tri = torch.triu(
        torch.ones((seq_len, seq_len), device=state_seq.device, dtype=torch.bool), diagonal=1
    ).unsqueeze(0)

    dots = torch.bmm(state_seq, state_seq.transpose(1, 2))
    target = torch.exp(-0.5 * radius_sq / (sigma * sigma))
    diff_sq = (dots - target).pow(2)

    shell_losses = []
    for low, high in shells:
        mask = tri & (radius_sq > low * low) & (radius_sq <= high * high)
        if mask.any():
            shell_losses.append(diff_sq[mask].mean())
    if not shell_losses:
        return diff_sq[tri.expand_as(diff_sq)].mean()
    return torch.stack(shell_losses).mean()


def path_2d_independence_loss(
    operator: FreeLieReLU2DOperator,
    initial_state: Tensor,
    dx_seg: Tensor,
    dy_seg: Tensor,
    *,
    neg_slope: float = 0.0,
) -> Tensor:
    """2D Abelian order-independence and exact round-trip reversibility."""
    seq_len = dx_seg.shape[1]
    forward_state = initial_state
    for idx in range(1, seq_len):
        forward_state = operator.step(
            forward_state, dx_seg[:, idx], dy_seg[:, idx], neg_slope=neg_slope
        )
    reversed_state = initial_state
    for idx in range(seq_len - 1, 0, -1):
        reversed_state = operator.step(
            reversed_state, dx_seg[:, idx], dy_seg[:, idx], neg_slope=neg_slope
        )
    back_state = forward_state
    for idx in range(seq_len - 1, 0, -1):
        back_state = operator.step(
            back_state, -dx_seg[:, idx], -dy_seg[:, idx], neg_slope=neg_slope
        )
    return (
        0.5 * (forward_state - reversed_state).pow(2).sum(dim=-1).mean()
        + 0.5 * (back_state - initial_state).pow(2).sum(dim=-1).mean()
    )


def lie_1d_operator_loss(
    operator: FreeLieReLU1DOperator,
    initial_state: Tensor,
    omega_seq: Tensor,
    *,
    neg_slope: float = 0.0,
    path_len: int = 11,
) -> dict[str, Tensor]:
    """Full 3-term self-supervised loss for 1D SO(2) HD ring emergence."""
    seq_len = omega_seq.shape[1]
    states = [initial_state]
    current = initial_state
    for idx in range(1, seq_len):
        current = operator.step(current, omega_seq[:, idx], neg_slope=neg_slope)
        states.append(current)
    state_seq = torch.stack(states, dim=1)

    l_local = radial_1d_circle_loss(state_seq, omega_seq)
    l_path = path_1d_independence_loss(
        operator, initial_state, omega_seq[:, : min(path_len, seq_len)], neg_slope=neg_slope
    )
    l_vic = vicreg_unit_sphere_loss(
        state_seq[:, ::4, :].reshape(-1, operator.d_hd), target_std_mult=0.84, cov_weight=0.8
    )
    total = 35.0 * l_local + 14.0 * l_path + 12.0 * l_vic
    return {"total": total, "local": l_local, "path": l_path, "vicreg": l_vic}


def lie_2d_operator_loss(
    operator: FreeLieReLU2DOperator,
    initial_state: Tensor,
    dx_seq: Tensor,
    dy_seq: Tensor,
    *,
    neg_slope: float = 0.0,
    path_len: int = 11,
) -> dict[str, Tensor]:
    """Full 3-term A4_shell5_r52 self-supervised loss for reliable 2D hex grid emergence."""
    seq_len = dx_seq.shape[1]
    states = [initial_state]
    current = initial_state
    for idx in range(1, seq_len):
        current = operator.step(current, dx_seq[:, idx], dy_seq[:, idx], neg_slope=neg_slope)
        states.append(current)
    state_seq = torch.stack(states, dim=1)

    l_local = radial_2d_shell_loss(state_seq, dx_seq, dy_seq)
    cut = min(path_len, seq_len)
    l_path = path_2d_independence_loss(
        operator, initial_state, dx_seq[:, :cut], dy_seq[:, :cut], neg_slope=neg_slope
    )
    l_vic = vicreg_unit_sphere_loss(
        state_seq[:, ::3, :].reshape(-1, operator.d_grid), target_std_mult=0.76, cov_weight=2.0
    )
    total = 35.0 * l_local + 14.0 * l_path + 6.0 * l_vic
    return {"total": total, "local": l_local, "path": l_path, "vicreg": l_vic}
