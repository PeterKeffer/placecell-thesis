"""Topology-free Lie-ReLU MEC cascade: emergent 1D HD ring driving multi-scale 2D hex grids.

Implements the zero-label, zero-room-ID medial entorhinal path-integration stack:
  - ``FreeLieReLU1DOperator``: 1D SO(2) continuous ring attractor without hardcoded neuron order.
  - ``FreeLieReLU2DOperator``: 2D R^2 hexagonal torus attractor reused across spatial scales.
  - ``VisualRingAnchor`` / ``SparseGlobalRemapAnchor``: single shared multi-world visual anchors.
  - ``MultiScaleLieMEC``: end-to-end closed-loop HD -> 3-scale Grid cascade with 0-parameter
    conflict-gated visual re-anchoring and pure path integration in darkness.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class CompetitiveThreshold(nn.Module):
    """Per-unit positive threshold on population-standardized activations."""

    def __init__(self, num_units: int, init_theta: float = 0.75) -> None:
        super().__init__()
        if num_units <= 0:
            raise ValueError(f"num_units must be positive, got {num_units}.")
        if init_theta <= 0.0:
            raise ValueError(f"init_theta must be positive, got {init_theta}.")
        init_raw = math.log(math.expm1(max(init_theta, 1e-4)))
        self.raw_theta = nn.Parameter(torch.full((num_units,), init_raw, dtype=torch.float32))

    def threshold(self) -> Tensor:
        return F.softplus(self.raw_theta)

    def forward(self, values: Tensor) -> Tensor:
        mean = values.mean(dim=-1, keepdim=True)
        std = values.std(dim=-1, keepdim=True).clamp_min(1e-5)
        return F.relu((values - mean) / std - self.threshold())


class VisualRingAnchor(nn.Module):
    """Shared zero-room-ID visual anchor mapping observation features to the HD ring."""

    def __init__(
        self,
        in_dim: int = 64,
        hidden: int = 384,
        n_units: int = 32,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if in_dim <= 0 or hidden <= 0 or n_units <= 0:
            raise ValueError(
                f"in_dim, hidden, and n_units must be positive; got {(in_dim, hidden, n_units)}."
            )
        self.in_dim = in_dim
        self.hidden = hidden
        self.n_units = n_units
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, n_units)
        self.thresh = CompetitiveThreshold(n_units, init_theta=0.75)

    def forward(self, observations: Tensor) -> Tensor:
        if observations.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected observation width {self.in_dim}, got {observations.shape[-1]}."
            )
        raw = self.thresh(self.head(self.trunk(observations)))
        return F.normalize(raw, dim=-1, eps=1e-6)


class SparseGlobalRemapAnchor(nn.Module):
    """Shared zero-room-ID visual anchor with k-Winners hidden remapping layer."""

    def __init__(
        self,
        in_dim: int = 64,
        hidden: int = 1024,
        k_win: int = 24,
        d_grid: int = 24,
    ) -> None:
        super().__init__()
        if in_dim <= 0 or hidden <= 0 or d_grid <= 0:
            raise ValueError(
                f"in_dim, hidden, and d_grid must be positive; got {(in_dim, hidden, d_grid)}."
            )
        if not 1 <= k_win < hidden:
            raise ValueError(f"k_win must satisfy 1 <= k_win < hidden ({hidden}), got {k_win}.")
        self.in_dim = in_dim
        self.hidden = hidden
        self.k_win = k_win
        self.d_grid = d_grid
        self.enc = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, hidden),
            nn.LayerNorm(hidden),
        )
        self.head = nn.Linear(hidden, d_grid)
        nn.init.constant_(self.head.bias, 0.15)
        self.register_buffer("homeo_b", torch.zeros(hidden))
        self.register_buffer("rate_ema", torch.full((hidden,), k_win / float(hidden)))

    def hidden_codes(self, observations: Tensor, *, update_homeo: bool = False) -> Tensor:
        if observations.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected observation width {self.in_dim}, got {observations.shape[-1]}."
            )
        logits = self.enc(observations) + self.homeo_b
        top_vals, _ = torch.topk(logits, self.k_win + 1, dim=-1)
        thresh = top_vals[..., -1:].detach()
        hidden_state = F.normalize(F.relu(logits - thresh), dim=-1, eps=1e-6)
        if update_homeo and self.training:
            with torch.no_grad():
                target = self.k_win / float(self.hidden)
                current_rate = (hidden_state > 0).float().reshape(-1, self.hidden).mean(dim=0)
                self.rate_ema.mul_(0.95).add_(current_rate, alpha=0.05)
                self.homeo_b.add_((target - self.rate_ema) * 0.5)
                self.homeo_b.sub_(self.homeo_b.mean())
        return hidden_state

    def forward(self, observations: Tensor, *, update_homeo: bool = False) -> Tensor:
        hidden_state = self.hidden_codes(observations, update_homeo=update_homeo)
        return F.normalize(F.relu(self.head(hidden_state)) + 1e-6, dim=-1, eps=1e-6)


class FreeLieReLU1DOperator(nn.Module):
    """Topology-free 1D SO(2) Lie-ReLU continuous ring attractor on S^{D-1}_+."""

    def __init__(self, d_hd: int = 32) -> None:
        super().__init__()
        if d_hd <= 0:
            raise ValueError(f"d_hd must be positive, got {d_hd}.")
        self.d_hd = d_hd
        self.h0_raw = nn.Parameter(torch.randn(d_hd) * 0.3 + 0.5)
        self.A = nn.Parameter(torch.eye(d_hd) + torch.randn(d_hd, d_hd) * 0.03)
        self.Bw = nn.Parameter(torch.randn(d_hd, d_hd) * 0.05)
        self.b = nn.Parameter(torch.full((d_hd,), 0.08))

    def step(self, state: Tensor, angular_velocity: Tensor, neg_slope: float = 0.0) -> Tensor:
        if state.shape[-1] != self.d_hd:
            raise ValueError(f"Expected state width {self.d_hd}, got {state.shape[-1]}.")
        half_dw = 0.5 * angular_velocity.unsqueeze(-1)
        current = state
        for _ in range(2):
            pre = current @ self.A.T + half_dw * (current @ self.Bw.T) + self.b
            active = F.leaky_relu(pre, negative_slope=neg_slope) if neg_slope > 0.0 else F.relu(pre)
            current = F.normalize(active + 1e-6, dim=-1, eps=1e-6)
        return current

    def step_angle(self, state: Tensor, delta_theta: Tensor, n_sub: int = 6) -> Tensor:
        """Apply an arbitrary rotation via wrapped substeps."""
        if n_sub <= 0:
            raise ValueError(f"n_sub must be positive, got {n_sub}.")
        wrapped = torch.atan2(torch.sin(delta_theta), torch.cos(delta_theta))
        substep = wrapped / float(n_sub)
        current = state
        for _ in range(n_sub):
            current = self.step(current, substep)
        return current

    @torch.no_grad()
    def live_origin(self, relax_steps: int = 16) -> Tensor:
        """Project h0_raw onto the learned S^1 attractor via zero-velocity relaxation."""
        state = F.normalize(F.relu(self.h0_raw) + 1e-6, dim=-1, eps=1e-6).unsqueeze(0)
        zero = torch.zeros(1, device=state.device, dtype=state.dtype)
        for _ in range(relax_steps):
            state = self.step(state, zero)
        return state[0]

    @torch.no_grad()
    def self_calibrate_phasor(self, n_bins: int = 128) -> tuple[Tensor, dict[str, float | int]]:
        """Calibrate preferred unit angles via one synthetic 2*pi rollout (zero data or labels)."""
        if n_bins < 8:
            raise ValueError(f"n_bins must be at least 8, got {n_bins}.")
        origin = self.live_origin().unsqueeze(0)
        dphi = 2.0 * math.pi / float(n_bins)
        step_angle = torch.tensor([dphi], device=origin.device, dtype=origin.dtype)
        states = [origin[0]]
        current = origin
        for _ in range(n_bins):
            current = self.step(current, step_angle)
            states.append(current[0])
        ring_states = torch.stack(states[:-1], dim=0)
        closure_cos = float((states[-1] * states[0]).sum().item())

        phis = torch.linspace(
            0.0, 2.0 * math.pi, n_bins + 1, device=origin.device, dtype=origin.dtype
        )[:-1]
        mass = ring_states.sum(dim=0).clamp_min(1e-6)
        cos_u = (ring_states * torch.cos(phis)[:, None]).sum(dim=0) / mass
        sin_u = (ring_states * torch.sin(phis)[:, None]).sum(dim=0) / mass
        rayleigh_u = torch.sqrt(cos_u * cos_u + sin_u * sin_u + 1e-8)
        preferred_angle = torch.atan2(sin_u, cos_u)
        live_mask = ring_states.max(dim=0).values >= 0.05
        w_dir = torch.stack([torch.cos(preferred_angle), torch.sin(preferred_angle)], dim=-1)
        w_dir = w_dir * live_mask.to(ring_states.dtype).unsqueeze(-1)

        probs = ring_states / ring_states.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        phasor = probs @ w_dir
        decoded = torch.atan2(phasor[:, 1], phasor[:, 0])
        ang_err_deg = torch.rad2deg(
            torch.atan2(torch.sin(decoded - phis), torch.cos(decoded - phis)).abs()
        )
        stats: dict[str, float | int] = {
            "closure_cos": closure_cos,
            "dead_units": int((~live_mask).sum().item()),
            "live_units": int(live_mask.sum().item()),
            "unit_rayleigh_mean": float(rayleigh_u[live_mask].mean().item())
            if live_mask.any()
            else 0.0,
            "circle_err_med_deg": float(ang_err_deg.median().item()),
        }
        return w_dir, stats


class FreeLieReLU2DOperator(nn.Module):
    """Topology-free 2D R^2 Lie-ReLU hexagonal torus attractor on S^{D-1}_+."""

    def __init__(self, d_grid: int = 24) -> None:
        super().__init__()
        if d_grid <= 0:
            raise ValueError(f"d_grid must be positive, got {d_grid}.")
        self.d_grid = d_grid
        self.z0_raw = nn.Parameter(torch.randn(d_grid) * 0.3 + 0.5)
        self.A = nn.Parameter(torch.eye(d_grid) + torch.randn(d_grid, d_grid) * 0.03)
        self.Bx = nn.Parameter(torch.randn(d_grid, d_grid) * 0.05)
        self.By = nn.Parameter(torch.randn(d_grid, d_grid) * 0.05)
        self.b = nn.Parameter(torch.zeros(d_grid))

    def step(self, state: Tensor, dx: Tensor, dy: Tensor, neg_slope: float = 0.0) -> Tensor:
        if state.shape[-1] != self.d_grid:
            raise ValueError(f"Expected state width {self.d_grid}, got {state.shape[-1]}.")
        half_dx = 0.5 * dx.unsqueeze(-1)
        half_dy = 0.5 * dy.unsqueeze(-1)
        current = state
        for _ in range(2):
            pre = (
                current @ self.A.T
                + half_dx * (current @ self.Bx.T)
                + half_dy * (current @ self.By.T)
                + self.b
            )
            active = F.leaky_relu(pre, negative_slope=neg_slope) if neg_slope > 0.0 else F.relu(pre)
            current = F.normalize(active + 1e-6, dim=-1, eps=1e-6)
        return current

    @torch.no_grad()
    def live_origin(self, relax_steps: int = 12) -> Tensor:
        """Project z0_raw onto the learned T^2 attractor via zero-velocity relaxation."""
        state = F.normalize(F.relu(self.z0_raw) + 1e-6, dim=-1, eps=1e-6).unsqueeze(0)
        zero = torch.zeros(1, device=state.device, dtype=state.dtype)
        for _ in range(relax_steps):
            state = self.step(state, zero, zero)
        return state[0]

    @torch.no_grad()
    def rollout_lattice(
        self, size: int = 23, *, cell_step: float = 1.0, substeps_per_cell: int = 4
    ) -> Tensor:
        """Roll out the operator over a centered ``(size, size, d_grid)`` 2D lattice."""
        if size < 3 or size % 2 == 0:
            raise ValueError(f"size must be an odd integer >= 3, got {size}.")
        if substeps_per_cell <= 0:
            raise ValueError(f"substeps_per_cell must be positive, got {substeps_per_cell}.")
        origin = self.live_origin()
        mid = size // 2
        sub = cell_step / float(substeps_per_cell)
        device, dtype = origin.device, origin.dtype
        lattice = torch.zeros((size, size, self.d_grid), device=device, dtype=dtype)

        row_mid: list[Tensor | None] = [None] * size
        row_mid[mid] = origin
        pos_step = torch.tensor([sub], device=device, dtype=dtype)
        neg_step = torch.tensor([-sub], device=device, dtype=dtype)
        zero_one = torch.zeros(1, device=device, dtype=dtype)

        current = origin.unsqueeze(0)
        for col in range(mid + 1, size):
            for _ in range(substeps_per_cell):
                current = self.step(current, pos_step, zero_one)
            row_mid[col] = current[0]
        current = origin.unsqueeze(0)
        for col in range(mid - 1, -1, -1):
            for _ in range(substeps_per_cell):
                current = self.step(current, neg_step, zero_one)
            row_mid[col] = current[0]

        row_tensor = torch.stack([cell for cell in row_mid if cell is not None], dim=0)
        lattice[mid] = row_tensor
        zero_row = torch.zeros(size, device=device, dtype=dtype)
        pos_row = torch.full((size,), sub, device=device, dtype=dtype)
        neg_row = torch.full((size,), -sub, device=device, dtype=dtype)

        current = row_tensor
        for row in range(mid + 1, size):
            for _ in range(substeps_per_cell):
                current = self.step(current, zero_row, pos_row)
            lattice[row] = current
        current = row_tensor
        for row in range(mid - 1, -1, -1):
            for _ in range(substeps_per_cell):
                current = self.step(current, zero_row, neg_row)
            lattice[row] = current
        return lattice


def decode_ring_heading(hd_codes: Tensor, w_dir: Tensor) -> tuple[Tensor, Tensor]:
    """Decode heading angle (radians) and resultant length r1 from unordered ring codes."""
    probs = hd_codes / hd_codes.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    phasor = probs @ w_dir.to(device=hd_codes.device, dtype=hd_codes.dtype)
    heading = torch.atan2(phasor[..., 1], phasor[..., 0])
    resultant = torch.sqrt(phasor[..., 0].square() + phasor[..., 1].square() + 1e-8)
    return heading, resultant


@dataclass(frozen=True, slots=True)
class MECRolloutOutput:
    """Outputs of a closed-loop HD -> multi-scale Grid MEC rollout."""

    hd_codes: Tensor
    heading_rad: Tensor
    grid_codes_by_scale: tuple[Tensor, ...]
    grid_codes_concat: Tensor


class MultiScaleLieMEC(nn.Module):
    """Unified zero-room-ID Lie1D HD -> multi-scale A4 Grid cascade."""

    def __init__(
        self,
        *,
        hd_operator: FreeLieReLU1DOperator,
        hd_anchor: VisualRingAnchor,
        grid_operator: FreeLieReLU2DOperator,
        grid_anchors: Sequence[SparseGlobalRemapAnchor],
        gains: Sequence[float] = (1.00, 0.70, 0.45),
        w_dir: Tensor | None = None,
    ) -> None:
        super().__init__()
        if len(grid_anchors) == 0:
            raise ValueError("At least one grid anchor is required.")
        if len(grid_anchors) != len(gains):
            raise ValueError(
                f"grid_anchors length ({len(grid_anchors)}) must match gains length ({len(gains)})."
            )
        if any(gain <= 0.0 for gain in gains):
            raise ValueError(f"All grid gains must be positive, got {tuple(gains)}.")
        self.hd_operator = hd_operator
        self.hd_anchor = hd_anchor
        self.grid_operator = grid_operator
        self.grid_anchors = nn.ModuleList(grid_anchors)
        self.gains = tuple(float(gain) for gain in gains)

        if w_dir is None:
            calibrated, _ = hd_operator.self_calibrate_phasor()
            self.register_buffer("w_dir", calibrated)
        else:
            if w_dir.shape != (hd_operator.d_hd, 2):
                raise ValueError(
                    f"Expected w_dir shape ({hd_operator.d_hd}, 2), got {tuple(w_dir.shape)}."
                )
            self.register_buffer("w_dir", w_dir.detach().clone())

    @property
    def total_grid_dim(self) -> int:
        return self.grid_operator.d_grid * len(self.gains)

    @torch.inference_mode()
    def rollout_hd(
        self,
        observations: Tensor,
        angular_velocity: Tensor,
        visible_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run 0-parameter conflict-gated closed-loop HD integration over ``(B, T, D_obs)``."""
        if observations.ndim != 3:
            raise ValueError(
                f"Expected observations shape (B, T, D), got {tuple(observations.shape)}."
            )
        batch_size, seq_len, _ = observations.shape
        if angular_velocity.shape != (batch_size, seq_len):
            raise ValueError(
                f"Expected angular_velocity shape {(batch_size, seq_len)}, "
                f"got {tuple(angular_velocity.shape)}."
            )
        if visible_mask is None:
            mask = torch.ones(
                (batch_size, seq_len), device=observations.device, dtype=observations.dtype
            )
        else:
            if visible_mask.shape != (batch_size, seq_len):
                raise ValueError(
                    f"Expected visible_mask shape {(batch_size, seq_len)}, "
                    f"got {tuple(visible_mask.shape)}."
                )
            mask = visible_mask.to(device=observations.device, dtype=observations.dtype)

        visual_hd = self.hd_anchor(observations)
        belief = visual_hd[:, 0]
        outputs = [belief]
        for step_idx in range(1, seq_len):
            predicted = self.hd_operator.step(belief, angular_velocity[:, step_idx])
            vis_now = visual_hd[:, step_idx]
            conflict = 1.0 - (predicted * vis_now).sum(dim=-1, keepdim=True)
            alpha = mask[:, step_idx : step_idx + 1] * (
                0.28 + 0.67 * ((conflict - 0.15) / 0.45).clamp(0.0, 1.0)
            )
            belief = F.normalize((1.0 - alpha) * predicted + alpha * vis_now, dim=-1, eps=1e-6)
            outputs.append(belief)
        hd_codes = torch.stack(outputs, dim=1)
        heading_rad, _ = decode_ring_heading(hd_codes, self.w_dir)
        return hd_codes, heading_rad

    @torch.inference_mode()
    def rollout_grid_scale(
        self,
        scale_index: int,
        observations: Tensor,
        dx: Tensor,
        dy: Tensor,
        visible_mask: Tensor | None = None,
    ) -> Tensor:
        """Run 0-parameter conflict-gated closed-loop 2D grid integration for one scale."""
        if not 0 <= scale_index < len(self.gains):
            raise IndexError(
                f"scale_index {scale_index} out of range for {len(self.gains)} scales."
            )
        batch_size, seq_len, _ = observations.shape
        if dx.shape != (batch_size, seq_len) or dy.shape != (batch_size, seq_len):
            raise ValueError(f"dx and dy must have shape {(batch_size, seq_len)}.")
        mask = (
            torch.ones((batch_size, seq_len), device=observations.device, dtype=observations.dtype)
            if visible_mask is None
            else visible_mask.to(device=observations.device, dtype=observations.dtype)
        )
        gain = self.gains[scale_index]
        visual_grid = self.grid_anchors[scale_index](observations)
        belief = visual_grid[:, 0]
        outputs = [belief]
        for step_idx in range(1, seq_len):
            predicted = self.grid_operator.step(
                belief, gain * dx[:, step_idx], gain * dy[:, step_idx]
            )
            vis_now = visual_grid[:, step_idx]
            conflict = 1.0 - (predicted * vis_now).sum(dim=-1)
            weight = (0.22 + 0.72 * torch.sigmoid(10.0 * (conflict - 0.50))) * mask[:, step_idx]
            weight = weight.unsqueeze(-1)
            belief = F.normalize((1.0 - weight) * predicted + weight * vis_now, dim=-1, eps=1e-6)
            outputs.append(belief)
        return torch.stack(outputs, dim=1)

    @torch.inference_mode()
    def rollout(
        self,
        observations: Tensor,
        speed: Tensor,
        angular_velocity: Tensor,
        visible_mask: Tensor | None = None,
        *,
        grid_observations: Tensor | None = None,
    ) -> MECRolloutOutput:
        """End-to-end closed-loop rollout from egocentric (speed, angular_velocity) and vision."""
        if observations.ndim != 3:
            raise ValueError(
                f"Expected observations shape (B, T, D), got {tuple(observations.shape)}."
            )
        batch_size, seq_len, _ = observations.shape
        if speed.shape != (batch_size, seq_len):
            raise ValueError(
                f"Expected speed shape {(batch_size, seq_len)}, got {tuple(speed.shape)}."
            )

        hd_codes, heading_rad = self.rollout_hd(observations, angular_velocity, visible_mask)
        dx = speed * torch.cos(heading_rad)
        dy = speed * torch.sin(heading_rad)
        grid_obs = observations if grid_observations is None else grid_observations
        per_scale = tuple(
            self.rollout_grid_scale(idx, grid_obs, dx, dy, visible_mask)
            for idx in range(len(self.gains))
        )
        return MECRolloutOutput(
            hd_codes=hd_codes,
            heading_rad=heading_rad,
            grid_codes_by_scale=per_scale,
            grid_codes_concat=torch.cat(per_scale, dim=-1),
        )

    @classmethod
    def from_checkpoints(
        cls,
        *,
        hd_operator_path: Path | str,
        hd_anchor_path: Path | str,
        grid_operator_path: Path | str,
        grid_anchor_paths: Sequence[Path | str],
        gains: Sequence[float] = (1.00, 0.70, 0.45),
        map_location: str | torch.device = "cpu",
    ) -> MultiScaleLieMEC:
        """Load a trained zero-room-ID HD -> multi-scale Grid cascade with strict shape checks."""
        hd_payload = torch.load(hd_operator_path, map_location=map_location)
        hd_state = (
            hd_payload["op"] if isinstance(hd_payload, dict) and "op" in hd_payload else hd_payload
        )
        w_dir = hd_payload.get("W_dir") if isinstance(hd_payload, dict) else None
        hd_op = FreeLieReLU1DOperator(d_hd=int(hd_state["A"].shape[0]))
        hd_op.load_state_dict(hd_state, strict=True)

        hd_anc_payload = torch.load(hd_anchor_path, map_location=map_location)
        hd_anc_state = (
            hd_anc_payload["anc"]
            if isinstance(hd_anc_payload, dict) and "anc" in hd_anc_payload
            else hd_anc_payload
        )
        hd_in = int(hd_anc_state["trunk.0.weight"].shape[1])
        hd_hidden = int(hd_anc_state["trunk.0.weight"].shape[0])
        hd_units = int(hd_anc_state["head.weight"].shape[0])
        hd_anc = VisualRingAnchor(in_dim=hd_in, hidden=hd_hidden, n_units=hd_units)
        hd_anc.load_state_dict(hd_anc_state, strict=True)

        grid_state = torch.load(grid_operator_path, map_location=map_location)
        grid_op = FreeLieReLU2DOperator(d_grid=int(grid_state["A"].shape[0]))
        grid_op.load_state_dict(grid_state, strict=True)

        grid_anchors: list[SparseGlobalRemapAnchor] = []
        for path in grid_anchor_paths:
            anc_state = torch.load(path, map_location=map_location)
            in_dim = int(anc_state["enc.0.weight"].shape[1])
            hidden = int(anc_state["enc.3.weight"].shape[0])
            d_grid = int(anc_state["head.weight"].shape[0])
            k_win = max(1, int(round(float(anc_state["rate_ema"].mean().item()) * hidden)))
            anchor = SparseGlobalRemapAnchor(
                in_dim=in_dim, hidden=hidden, k_win=k_win, d_grid=d_grid
            )
            anchor.load_state_dict(anc_state, strict=True)
            grid_anchors.append(anchor)

        model = cls(
            hd_operator=hd_op,
            hd_anchor=hd_anc,
            grid_operator=grid_op,
            grid_anchors=grid_anchors,
            gains=gains,
            w_dir=w_dir,
        )
        return model.eval()
