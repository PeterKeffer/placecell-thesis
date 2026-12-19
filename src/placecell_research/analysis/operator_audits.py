"""Group-theoretic operator audits: emergent circulant connectivity and attractor contraction.

Reusable diagnostics inspired by Kunin et al. (2026):
  1. ``audit_ring_connectivity``: measures emergent symmetric cosine (A) and antisymmetric
     sine / Gaussian-derivative (Bw) connectivity on unordered 1D ring operators.
  2. ``audit_hex_connectivity``: extracts emergent 60-deg wavevectors from 2D rate maps and
     measures how well A, Bx, By match theoretical 3-wave hexagonal cosine/sine kernels.
  3. ``measure_attractor_contraction``: quantifies off-manifold noise rejection onto a
     reference S^1 or T^2 manifold under zero-motion updates (continuous attractor test).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True, slots=True)
class LinearFitMetrics:
    r2: float
    pearson_r: float
    coefficients: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class RingConnectivityAudit:
    num_live_units: int
    a_off_cos1: LinearFitMetrics
    a_off_cos3: LinearFitMetrics
    a_off_gaussian: LinearFitMetrics
    bw_off_sin1: LinearFitMetrics
    bw_off_sin3: LinearFitMetrics
    bw_off_dgaussian: LinearFitMetrics
    a_symmetry_ratio: float
    bw_antisymmetry_ratio: float
    preferred_angles_rad: np.ndarray
    a_sorted: np.ndarray
    bw_sorted: np.ndarray


@dataclass(frozen=True, slots=True)
class HexConnectivityAudit:
    num_units: int
    wavevector_angles_deg: tuple[float, float]
    wavevector_sum_residual: float
    wavelength_fft: float
    a_off_hex_cos1: LinearFitMetrics
    bx_off_hex_sin: LinearFitMetrics
    by_off_hex_sin: LinearFitMetrics
    bx_cross_talk_ratio: float
    by_cross_talk_ratio: float
    a_symmetry_ratio: float
    bx_antisymmetry_ratio: float
    by_antisymmetry_ratio: float
    a_sorted: np.ndarray
    k_hex_sorted: np.ndarray


@dataclass(frozen=True, slots=True)
class ContractionLevel:
    sigma: float
    manifold_dist_by_step: dict[int, float]
    cos_to_clean_by_step: dict[int, float]
    contraction_pct: float


@dataclass(frozen=True, slots=True)
class AttractorContractionAudit:
    levels: dict[float, ContractionLevel]


def _to_numpy_2d(matrix: np.ndarray | Tensor, name: str) -> np.ndarray:
    arr = matrix.detach().cpu().numpy() if isinstance(matrix, Tensor) else np.asarray(matrix)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be a square 2D matrix, got shape {arr.shape}.")
    return arr


def _fit_ols(y: np.ndarray, columns: Sequence[np.ndarray]) -> LinearFitMetrics:
    design = np.column_stack([np.ones_like(y)] + list(columns))
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    pearson_r = float(np.corrcoef(y, pred)[0, 1]) if np.std(pred) > 1e-9 else 0.0
    return LinearFitMetrics(
        r2=r2,
        pearson_r=pearson_r,
        coefficients=tuple(float(val) for val in coef),
    )


def _symmetry_ratios(matrix: np.ndarray) -> tuple[float, float]:
    sym_norm = float(np.linalg.norm(matrix + matrix.T))
    anti_norm = float(np.linalg.norm(matrix - matrix.T))
    denom = sym_norm + anti_norm + 1e-12
    return sym_norm / denom, anti_norm / denom


def audit_ring_connectivity(
    a_matrix: np.ndarray | Tensor,
    bw_matrix: np.ndarray | Tensor,
    w_dir: np.ndarray | Tensor,
    *,
    bump_sigma: float = 0.58,
) -> RingConnectivityAudit:
    """Measure emergent circulant cosine/sine connectivity of an unordered 1D ring operator."""
    a_np = _to_numpy_2d(a_matrix, "a_matrix")
    bw_np = _to_numpy_2d(bw_matrix, "bw_matrix")
    if a_np.shape != bw_np.shape:
        raise ValueError(f"a_matrix {a_np.shape} and bw_matrix {bw_np.shape} must match.")
    w_np = w_dir.detach().cpu().numpy() if isinstance(w_dir, Tensor) else np.asarray(w_dir)
    w_np = np.asarray(w_np, dtype=np.float64)
    if w_np.shape != (a_np.shape[0], 2):
        raise ValueError(f"w_dir must have shape ({a_np.shape[0]}, 2), got {w_np.shape}.")

    live_idx = np.flatnonzero(np.linalg.norm(w_np, axis=-1) > 0.5)
    if len(live_idx) < 4:
        raise ValueError(f"Need at least 4 live ring units, found {len(live_idx)}.")

    angles = np.mod(np.arctan2(w_np[:, 1], w_np[:, 0]), 2.0 * math.pi)
    order = live_idx[np.argsort(angles[live_idx])]
    phi = angles[order]

    a_sorted = a_np[np.ix_(order, order)]
    bw_sorted = bw_np[np.ix_(order, order)]
    dphi = phi[:, None] - phi[None, :]
    off_mask = ~np.eye(len(order), dtype=bool)
    dphi_off = dphi[off_mask]
    gauss_ring = np.exp(-(1.0 - np.cos(dphi_off)) / (bump_sigma * bump_sigma))

    a_sym, _ = _symmetry_ratios(a_sorted)
    _, bw_antisym = _symmetry_ratios(bw_sorted)
    return RingConnectivityAudit(
        num_live_units=len(order),
        a_off_cos1=_fit_ols(a_sorted[off_mask], [np.cos(dphi_off)]),
        a_off_cos3=_fit_ols(
            a_sorted[off_mask], [np.cos(dphi_off), np.cos(2.0 * dphi_off), np.cos(3.0 * dphi_off)]
        ),
        a_off_gaussian=_fit_ols(a_sorted[off_mask], [gauss_ring]),
        bw_off_sin1=_fit_ols(bw_sorted[off_mask], [np.sin(dphi_off)]),
        bw_off_sin3=_fit_ols(
            bw_sorted[off_mask], [np.sin(dphi_off), np.sin(2.0 * dphi_off), np.sin(3.0 * dphi_off)]
        ),
        bw_off_dgaussian=_fit_ols(bw_sorted[off_mask], [np.sin(dphi_off) * gauss_ring]),
        a_symmetry_ratio=a_sym,
        bw_antisymmetry_ratio=bw_antisym,
        preferred_angles_rad=phi,
        a_sorted=a_sorted,
        bw_sorted=bw_sorted,
    )


def audit_hex_connectivity(
    a_matrix: np.ndarray | Tensor,
    bx_matrix: np.ndarray | Tensor,
    by_matrix: np.ndarray | Tensor,
    grid_ratemaps: np.ndarray | Tensor,
    *,
    fft_pad: int = 256,
) -> HexConnectivityAudit:
    """Extract emergent 2D FFT wavevectors and compare A, Bx, By to 3-wave hex torus kernels."""
    a_np = _to_numpy_2d(a_matrix, "a_matrix")
    bx_np = _to_numpy_2d(bx_matrix, "bx_matrix")
    by_np = _to_numpy_2d(by_matrix, "by_matrix")
    rm_np = (
        grid_ratemaps.detach().cpu().numpy()
        if isinstance(grid_ratemaps, Tensor)
        else np.asarray(grid_ratemaps)
    )
    rm_np = np.asarray(rm_np, dtype=np.float64)
    num_units = a_np.shape[0]
    if bx_np.shape != a_np.shape or by_np.shape != a_np.shape:
        raise ValueError("a_matrix, bx_matrix, and by_matrix must share the same square shape.")
    if rm_np.ndim != 3 or rm_np.shape[2] != num_units:
        raise ValueError(f"Expected grid_ratemaps shape (H, W, {num_units}), got {rm_np.shape}.")

    height, width, _ = rm_np.shape
    ys, xs = np.mgrid[0:height, 0:width]
    power_sum = np.zeros((fft_pad, fft_pad), dtype=np.float64)
    for unit_idx in range(num_units):
        centered = rm_np[:, :, unit_idx] - rm_np[:, :, unit_idx].mean()
        spectrum = np.fft.fftshift(np.fft.fft2(centered, s=(fft_pad, fft_pad)))
        power_sum += np.abs(spectrum) ** 2

    center = fft_pad // 2
    fy, fx = np.mgrid[0:fft_pad, 0:fft_pad]
    radius = np.hypot(fy - center, fx - center)
    min_r = max(4.0, fft_pad / float(max(height, width)) * 1.4)
    max_r = fft_pad * 0.35
    work = power_sum * ((radius >= min_r) & (radius <= max_r))
    suppress_r = max(6.0, fft_pad / float(max(height, width)) * 1.2)

    raw_ks: list[np.ndarray] = []
    for _ in range(3):
        py, px = divmod(int(np.argmax(work)), fft_pad)
        ky = 2.0 * math.pi * (py - center) / float(fft_pad)
        kx = 2.0 * math.pi * (px - center) / float(fft_pad)
        raw_ks.append(np.array([kx, ky], dtype=np.float64))
        d_pos = np.hypot(fy - py, fx - px)
        d_neg = np.hypot(fy - (2 * center - py), fx - (2 * center - px))
        work[(d_pos < suppress_r) | (d_neg < suppress_r)] = 0.0

    # Orient signs so k1 + k2 + k3 is minimal (exact 120-deg triplet for a hex lattice).
    k1, k2_raw, k3_raw = raw_ks
    best_signs = (1.0, 1.0)
    best_norm = float("inf")
    for s2 in (1.0, -1.0):
        for s3 in (1.0, -1.0):
            norm = float(np.linalg.norm(k1 + s2 * k2_raw + s3 * k3_raw))
            if norm < best_norm:
                best_norm = norm
                best_signs = (s2, s3)
    k2 = best_signs[0] * k2_raw
    k3 = best_signs[1] * k3_raw
    wavevectors = (k1, k2, k3)

    def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
        denom = float(np.linalg.norm(u) * np.linalg.norm(v)) + 1e-12
        return math.degrees(math.acos(float(np.clip(np.dot(u, v) / denom, -1.0, 1.0))))

    phases = np.zeros((3, num_units), dtype=np.float64)
    for mode_idx, k_vec in enumerate(wavevectors):
        basis = np.exp(-1j * (k_vec[0] * xs + k_vec[1] * ys))
        for unit_idx in range(num_units):
            centered = rm_np[:, :, unit_idx] - rm_np[:, :, unit_idx].mean()
            phases[mode_idx, unit_idx] = float(np.angle(np.sum(centered * basis)))

    p1_mod = np.mod(phases[0], 2.0 * math.pi)
    p2_mod = np.mod(phases[1], 2.0 * math.pi)
    order = np.lexsort((p2_mod, np.floor(p1_mod / (2.0 * math.pi / 5.0))))

    a_sorted = a_np[np.ix_(order, order)]
    bx_sorted = bx_np[np.ix_(order, order)]
    by_sorted = by_np[np.ix_(order, order)]
    dp = phases[:, order, None] - phases[:, None, order]
    off_mask = ~np.eye(num_units, dtype=bool)

    k_hex = np.cos(dp[0]) + np.cos(dp[1]) + np.cos(dp[2])
    sin_x = k1[0] * np.sin(dp[0]) + k2[0] * np.sin(dp[1]) + k3[0] * np.sin(dp[2])
    sin_y = k1[1] * np.sin(dp[0]) + k2[1] * np.sin(dp[1]) + k3[1] * np.sin(dp[2])

    bx_xy = _fit_ols(bx_sorted[off_mask], [sin_x[off_mask], sin_y[off_mask]])
    by_xy = _fit_ols(by_sorted[off_mask], [sin_x[off_mask], sin_y[off_mask]])
    bx_cross = abs(bx_xy.coefficients[2]) / max(abs(bx_xy.coefficients[1]), 1e-9)
    by_cross = abs(by_xy.coefficients[1]) / max(abs(by_xy.coefficients[2]), 1e-9)

    a_sym, _ = _symmetry_ratios(a_sorted)
    _, bx_antisym = _symmetry_ratios(bx_sorted)
    _, by_antisym = _symmetry_ratios(by_sorted)
    mean_k_norm = float(np.mean([np.linalg.norm(k) for k in wavevectors]))
    wavelength = 2.0 * math.pi / max(mean_k_norm, 1e-9)

    return HexConnectivityAudit(
        num_units=num_units,
        wavevector_angles_deg=(_angle_deg(k1, k2), _angle_deg(k2, k3)),
        wavevector_sum_residual=best_norm,
        wavelength_fft=wavelength,
        a_off_hex_cos1=_fit_ols(a_sorted[off_mask], [k_hex[off_mask]]),
        bx_off_hex_sin=_fit_ols(bx_sorted[off_mask], [sin_x[off_mask]]),
        by_off_hex_sin=_fit_ols(by_sorted[off_mask], [sin_y[off_mask]]),
        bx_cross_talk_ratio=bx_cross,
        by_cross_talk_ratio=by_cross,
        a_symmetry_ratio=a_sym,
        bx_antisymmetry_ratio=bx_antisym,
        by_antisymmetry_ratio=by_antisym,
        a_sorted=a_sorted,
        k_hex_sorted=k_hex,
    )


@torch.no_grad()
def measure_attractor_contraction(
    step_zero_fn: Callable[[Tensor], Tensor],
    reference_manifold: Tensor,
    *,
    sigmas: Sequence[float] = (0.05, 0.15, 0.30, 0.50),
    num_steps: int = 16,
    eval_steps: Sequence[int] = (0, 1, 2, 4, 8, 16),
    num_samples: int = 128,
    nonnegative_unit_sphere: bool = True,
    seed: int = 42,
) -> AttractorContractionAudit:
    """Quantify off-manifold noise contraction under autonomous zero-motion updates."""
    if reference_manifold.ndim != 2 or reference_manifold.shape[0] < 4:
        raise ValueError(
            f"Expected reference_manifold shape (N >= 4, D), got {tuple(reference_manifold.shape)}."
        )
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")

    ref = reference_manifold.detach().float()
    sample_count = min(int(num_samples), ref.shape[0])
    sample_idx = torch.linspace(0, ref.shape[0] - 1, sample_count, device=ref.device).long()
    base_states = ref[sample_idx]
    eval_set = sorted({int(s) for s in eval_steps if 0 <= int(s) <= num_steps} | {0, num_steps})

    gen = torch.Generator(device=ref.device).manual_seed(seed)
    levels: dict[float, ContractionLevel] = {}
    for sigma in sigmas:
        if sigma <= 0.0:
            raise ValueError(f"sigma must be positive, got {sigma}.")
        noise = (
            torch.randn(base_states.shape, generator=gen, device=ref.device, dtype=ref.dtype)
            * sigma
        )
        if nonnegative_unit_sphere:
            current = F.normalize(F.relu(base_states + noise) + 1e-6, dim=-1, eps=1e-6)
        else:
            current = base_states + noise

        dist_by_step: dict[int, float] = {}
        cos_by_step: dict[int, float] = {}
        for step_idx in range(num_steps + 1):
            if step_idx in eval_set:
                min_dist = torch.cdist(current, ref).min(dim=1).values
                cos_clean = (
                    F.normalize(current, dim=-1, eps=1e-6)
                    * F.normalize(base_states, dim=-1, eps=1e-6)
                ).sum(dim=-1)
                dist_by_step[step_idx] = float(min_dist.mean().item())
                cos_by_step[step_idx] = float(cos_clean.mean().item())
            if step_idx < num_steps:
                current = step_zero_fn(current)

        d0 = dist_by_step[0]
        d_end = dist_by_step[num_steps]
        contraction_pct = 100.0 * (1.0 - d_end / max(d0, 1e-9))
        levels[float(sigma)] = ContractionLevel(
            sigma=float(sigma),
            manifold_dist_by_step=dist_by_step,
            cos_to_clean_by_step=cos_by_step,
            contraction_pct=contraction_pct,
        )
    return AttractorContractionAudit(levels=levels)
