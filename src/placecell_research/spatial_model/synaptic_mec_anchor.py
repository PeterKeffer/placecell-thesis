"""Fixed-size local Hebbian/Delta synaptic anchoring directly into emergent Lie-ReLU attractors.

Replaces unbounded episodic frame lists, kNN retrieval, external 72-bin circular histograms,
and S^1/T^2 atlas lookups with a single fixed-size synaptic weight matrix ``W`` of shape
``(D_attractor, M_features)`` feeding directly into the continuous attractor neurons:

  1. ``FixedFlyHash``: untrained sparse k-Winners cortical expansion (Dasgupta et al., 2017).
  2. ``explore_synaptic_hd``: zero-list, zero-puzzle, zero-histogram 1D HD anchoring from ``W = 0``
     via coupled Lie1D path integration and purely local ``O(D*M)`` normalized Delta plasticity
     with forward/backward replay (Kim et al., 2019; Ocko et al., 2018; Foster & Wilson, 2006).
  3. ``explore_synaptic_grid_wake_sleep``: zero-list, zero-puzzle wake-sleep local Delta
     consolidation for 2D/multi-scale ``FreeLieReLU2DOperator`` grids (prevents self-echo metric
     stretching by freezing ``W_read`` within each sweep).
  4. ``consolidate_synced_grid_to_matrix``: Complementary Learning Systems (CLS) sleep
     consolidation compiling globally synchronized build phases into the same fixed-size matrix
     ``W`` so deployment requires zero frame list, zero histogram, and zero atlas.
  5. ``rollout_synaptic_hd`` / ``rollout_synaptic_grid``: strictly causal direct synaptic current
     ``u_vis = h_bar + W @ z_t`` into ``Lie1D``/``A4`` with automatic 180-deg alias suppression
     via centered synaptic norm ``||W @ z_t||`` and 2-step neural kinematic resonance.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .lie_mec import (
    FreeLieReLU1DOperator,
    FreeLieReLU2DOperator,
    T2Calibration,
    lookup_t2_atlas,
)


class FixedFlyHash:
    """Fixed, untrained random sparse k-Winners expansion (constant size independent of T)."""

    def __init__(self, d_in: int, m_dim: int, k_win: int, *, seed: int = 202) -> None:
        if d_in <= 0 or m_dim <= 0:
            raise ValueError(f"d_in and m_dim must be positive, got {(d_in, m_dim)}.")
        if not 1 <= k_win < m_dim:
            raise ValueError(f"k_win must satisfy 1 <= k_win < m_dim ({m_dim}), got {k_win}.")
        gen = torch.Generator().manual_seed(seed)
        proj = torch.randn(d_in, m_dim, generator=gen) / math.sqrt(d_in)
        self.proj = F.normalize(proj, dim=0)
        self.d_in = d_in
        self.m_dim = m_dim
        self.k_win = k_win

    @torch.no_grad()
    def __call__(self, observations: Tensor) -> Tensor:
        if observations.shape[-1] != self.d_in:
            raise ValueError(
                f"Expected observation width {self.d_in}, got {observations.shape[-1]}."
            )
        obs_u = F.normalize(observations.detach().float(), dim=-1, eps=1e-6)
        logits = obs_u @ self.proj.to(device=obs_u.device, dtype=obs_u.dtype)
        top_vals, _ = torch.topk(logits, self.k_win + 1, dim=-1)
        thresh = top_vals[..., -1:]
        sparse = F.relu(logits - thresh)
        return F.normalize(sparse, dim=-1, eps=1e-6)


@dataclass(frozen=True, slots=True)
class SynapticAttractorAnchor:
    """Fixed-size synaptic matrix ``W (D, M)`` mapping visual features straight to an attractor."""

    w_mat: Tensor
    h_bar: Tensor
    origin: Tensor
    ref_dev: float
    stats: dict[str, int]


@torch.no_grad()
def estimate_hd_manifold_stats(hd_operator: FreeLieReLU1DOperator) -> tuple[Tensor, Tensor, float]:
    """Estimate neutral mean activity ``h_bar``, ``origin``, and deviation scale from 0 data."""
    origin = hd_operator.live_origin()
    cur = origin.unsqueeze(0)
    dphi = torch.tensor([2.0 * math.pi / 64.0], device=origin.device, dtype=origin.dtype)
    states = [cur[0]]
    for _ in range(63):
        cur = hd_operator.step(cur, dphi)
        states.append(cur[0])
    h_bar = torch.stack(states, dim=0).mean(dim=0)
    ref_dev = max(float((origin - h_bar).norm().item()), 0.2)
    return origin, h_bar, ref_dev


@torch.no_grad()
def estimate_grid_manifold_stats(
    grid_operator: FreeLieReLU2DOperator,
) -> tuple[Tensor, Tensor, float]:
    """Estimate neutral mean activity ``h_bar``, ``origin``, and deviation scale from 0 data."""
    origin = grid_operator.live_origin()
    cur_y = origin.unsqueeze(0)
    step = torch.tensor([1.0], device=origin.device, dtype=origin.dtype)
    zero = torch.zeros(1, device=origin.device, dtype=origin.dtype)
    states: list[Tensor] = []
    for _ in range(8):
        cur_x = cur_y
        for _ in range(8):
            states.append(cur_x[0])
            cur_x = grid_operator.step(cur_x, step, zero)
        cur_y = grid_operator.step(cur_y, zero, step)
    h_bar = torch.stack(states, dim=0).mean(dim=0)
    ref_dev = max(float((origin - h_bar).norm().item()), 0.2)
    return origin, h_bar, ref_dev


@torch.no_grad()
def consolidate_local_delta(
    z_samples: Tensor,
    h_samples: Tensor,
    h_bar: Tensor,
    *,
    lam: float = 3.0,
    n_steps: int = 80,
) -> Tensor:
    """Converged purely local ``O(D * M)`` weight-decay Delta plasticity (no ``M x M`` matrix).

    Minimizes ``0.5 * ||(H - h_bar) - Z W^T||_F^2 + 0.5 * lam * ||W||_F^2`` via accelerated
    local pre-synaptic x post-synaptic error updates.
    """
    if z_samples.ndim != 2 or h_samples.ndim != 2:
        raise ValueError("Expected 2D tensors z_samples (N, M) and h_samples (N, D).")
    if z_samples.shape[0] != h_samples.shape[0]:
        raise ValueError("z_samples and h_samples must share the same sample count.")
    n_samples, m_dim = z_samples.shape
    d_attr = h_bar.shape[0]
    if n_samples == 0:
        return torch.zeros((d_attr, m_dim), device=z_samples.device, dtype=z_samples.dtype)

    z = z_samples.float()
    hc = h_samples.float() - h_bar.float()

    # Estimate Lipschitz constant ||Z||_2^2 + lam using 6 power-iteration matvecs (O(N * M)).
    vec = torch.ones(m_dim, device=z.device, dtype=z.dtype) / math.sqrt(m_dim)
    for _ in range(6):
        z_vec = z @ vec
        vec_next = z.T @ z_vec
        norm_v = float(vec_next.norm().item())
        if norm_v < 1e-8:
            break
        vec = vec_next / norm_v
    lip = float((z @ vec).pow(2).sum().item()) + lam
    eta = 1.0 / max(lip, 1.0)
    momentum = 0.85

    w_cur = torch.zeros((d_attr, m_dim), device=z.device, dtype=z.dtype)
    w_ext = torch.zeros_like(w_cur)
    for _ in range(n_steps):
        err = hc - (z @ w_ext.T)
        w_next = w_ext + eta * (err.T @ z - lam * w_ext)
        w_ext = w_next + momentum * (w_next - w_cur)
        w_cur = w_next
    return w_cur


@torch.no_grad()
def _explore_coupled_online_delta(
    *,
    origin: Tensor,
    h_bar: Tensor,
    ref_dev: float,
    step_single: Callable[[Tensor, Tensor], Tensor],
    relax_single: Callable[[Tensor], Tensor],
    z_exp: Tensor,
    motion_exp: Tensor,
    num_cycles: int,
    use_backward: bool,
    lr: float,
    weight_decay: float,
    gain_pull: float,
    tau_lock_conf: float,
    tau_res: float,
    lock_streak_req: int,
    seed_max_steps: int,
    max_unanchored_write: int,
) -> SynapticAttractorAnchor:
    if z_exp.ndim != 3:
        raise ValueError(f"Expected z_exp shape (W, T, M), got {tuple(z_exp.shape)}.")
    num_walks, seq_len, m_dim = z_exp.shape
    if motion_exp.shape[:2] != (num_walks, seq_len):
        raise ValueError("motion_exp leading dimensions must match z_exp (W, T).")

    d_attr = origin.shape[0]
    w_mat = torch.zeros((d_attr, m_dim), device=origin.device, dtype=origin.dtype)
    writes = 0
    locked_walks = 0

    schedule: list[tuple[int, bool]] = []
    for cyc in range(num_cycles):
        schedule.append((cyc, False))
        if use_backward:
            schedule.append((cyc, True))

    for pass_idx, (cyc, is_rev) in enumerate(schedule):
        lr_now = lr / (1.0 + 0.35 * cyc)
        locked_walks = 0
        walk_order = range(num_walks - 1, -1, -1) if is_rev else range(num_walks)

        for walk_idx in walk_order:
            is_seed = pass_idx == 0 and walk_idx == 0
            if is_rev:
                z_seq = torch.flip(z_exp[walk_idx], dims=[0])
                m_rev = -torch.flip(motion_exp[walk_idx], dims=[0])
                m_seq = torch.zeros_like(m_rev)
                m_seq[1:] = m_rev[:-1]
            else:
                z_seq = z_exp[walk_idx]
                m_seq = motion_exp[walk_idx]

            locked = is_seed
            cur = origin.clone()
            h_cand = origin.clone()
            lock_streak = 0
            disagree_streak = 0
            steps_since_anchor = 0 if is_seed else 999
            if is_seed:
                locked_walks += 1

            for t in range(seq_len):
                zt = z_seq[t].float()
                mt = m_seq[t]
                h_pred = step_single(cur, mt) if t > 0 else cur

                u_c = w_mat @ zt
                conf = float(u_c.norm().item()) / ref_dev
                u_hat = F.normalize(F.relu(u_c + h_bar) + 1e-6, dim=-1, eps=1e-6)

                if not locked:
                    cand_pred = step_single(h_cand, mt) if (t > 0 and lock_streak > 0) else h_cand
                    if conf >= tau_lock_conf:
                        if lock_streak == 0:
                            h_cand = relax_single(u_hat)
                            lock_streak = 1
                        elif float((cand_pred * u_hat).sum().item()) >= tau_res:
                            h_cand = relax_single(
                                F.normalize(0.60 * cand_pred + 0.40 * u_hat + 1e-6, dim=-1)
                            )
                            lock_streak += 1
                            if lock_streak >= lock_streak_req:
                                cur = h_cand
                                locked = True
                                locked_walks += 1
                                steps_since_anchor = 0
                        else:
                            h_cand = relax_single(u_hat)
                            lock_streak = 1
                    elif lock_streak > 0:
                        h_cand = cand_pred
                    continue

                agree = float((h_pred * u_hat).sum().item())
                if conf >= tau_lock_conf:
                    if agree >= 0.30:
                        disagree_streak = 0
                        gain = gain_pull * min(1.0, conf)
                        cur = relax_single(
                            F.normalize(h_pred + gain * u_hat + 1e-6, dim=-1, eps=1e-6)
                        )
                        steps_since_anchor = 0 if agree >= 0.60 else steps_since_anchor + 1
                    else:
                        disagree_streak += 1
                        if conf >= 0.55 and disagree_streak >= 3:
                            cur = relax_single(u_hat)
                            disagree_streak = 0
                            steps_since_anchor = 0
                        else:
                            cur = h_pred
                            steps_since_anchor += 1
                else:
                    disagree_streak = 0
                    cur = h_pred
                    steps_since_anchor += 1

                max_unanc = seed_max_steps if is_seed else max_unanchored_write
                if steps_since_anchor <= max_unanc:
                    err = (cur - h_bar) - u_c
                    z_n2 = float((zt * zt).sum().item()) + 0.25
                    if weight_decay > 0.0:
                        w_mat.mul_(1.0 - lr_now * weight_decay)
                    w_mat.add_(torch.outer(err, zt), alpha=lr_now / z_n2)
                    writes += 1

    return SynapticAttractorAnchor(
        w_mat=w_mat,
        h_bar=h_bar,
        origin=origin,
        ref_dev=ref_dev,
        stats={"writes": writes, "locked_walks": locked_walks, "synapses": int(w_mat.numel())},
    )


@torch.no_grad()
def explore_synaptic_hd(
    hd_operator: FreeLieReLU1DOperator,
    z_exp: Tensor,
    omega_exp: Tensor,
    *,
    num_cycles: int = 3,
    use_backward: bool = True,
    lr: float = 0.18,
    weight_decay: float = 5e-4,
    gain_pull: float = 0.25,
    tau_lock_conf: float = 0.34,
    tau_res: float = 0.76,
    lock_streak_req: int = 3,
) -> SynapticAttractorAnchor:
    """Learn a fixed-size ``(D_hd, M)`` HD synaptic matrix from ``W = 0`` (no list/puzzle)."""
    origin, h_bar, ref_dev = estimate_hd_manifold_stats(hd_operator)
    zero1 = torch.zeros(1, device=origin.device, dtype=origin.dtype)
    return _explore_coupled_online_delta(
        origin=origin,
        h_bar=h_bar,
        ref_dev=ref_dev,
        step_single=lambda s, w: hd_operator.step(s.unsqueeze(0), w.unsqueeze(0))[0],
        relax_single=lambda s: hd_operator.step(s.unsqueeze(0), zero1)[0],
        z_exp=z_exp,
        motion_exp=omega_exp,
        num_cycles=num_cycles,
        use_backward=use_backward,
        lr=lr,
        weight_decay=weight_decay,
        gain_pull=gain_pull,
        tau_lock_conf=tau_lock_conf,
        tau_res=tau_res,
        lock_streak_req=lock_streak_req,
        seed_max_steps=omega_exp.shape[1],
        max_unanchored_write=48,
    )


@torch.no_grad()
def explore_synaptic_grid_wake_sleep(
    grid_operator: FreeLieReLU2DOperator,
    z_exp: Tensor,
    dx_exp: Tensor,
    dy_exp: Tensor,
    *,
    gain: float = 1.0,
    num_cycles: int = 5,
    lam: float = 3.0,
    gain_pull: float = 0.14,
    tau_lock_conf: float = 0.28,
    tau_res: float = 0.74,
    lock_streak_req: int = 3,
    seed_start_t: int = 0,
    seed_len: int = 140,
    max_unanchored_write: int = 44,
) -> SynapticAttractorAnchor:
    """Zero-puzzle wake-sleep local-Delta 2D grid anchoring (freezes ``W_read`` per sweep)."""
    if z_exp.ndim != 3:
        raise ValueError(f"Expected z_exp shape (W, T, M), got {tuple(z_exp.shape)}.")
    num_walks, seq_len, m_dim = z_exp.shape
    motion_exp = torch.stack([dx_exp, dy_exp], dim=-1)
    if motion_exp.shape[:2] != (num_walks, seq_len):
        raise ValueError("dx_exp and dy_exp leading dimensions must match z_exp (W, T).")

    origin, h_bar, ref_dev = estimate_grid_manifold_stats(grid_operator)
    zero1 = torch.zeros(1, device=origin.device, dtype=origin.dtype)

    def step_single(state: Tensor, vel: Tensor) -> Tensor:
        return grid_operator.step(state.unsqueeze(0), vel[0:1] * gain, vel[1:2] * gain)[0]

    def relax_single(state: Tensor) -> Tensor:
        return grid_operator.step(state.unsqueeze(0), zero1, zero1)[0]

    w_read = torch.zeros((origin.shape[0], m_dim), device=origin.device, dtype=origin.dtype)
    locked_total = 0
    samples_last = 0

    for cyc in range(num_cycles):
        if cyc == 0:
            z_seed: list[Tensor] = []
            h_seed: list[Tensor] = []
            cur = origin.clone()
            t_start = min(seed_start_t, seq_len - 1)
            for t in range(t_start, min(seq_len, t_start + seed_len)):
                if t > t_start:
                    cur = step_single(cur, motion_exp[0, t])
                z_seed.append(z_exp[0, t].float())
                h_seed.append(cur)
            cur = origin.clone()
            for t in range(t_start - 1, max(-1, t_start - seed_len), -1):
                cur = step_single(cur, -motion_exp[0, t + 1])
                z_seed.append(z_exp[0, t].float())
                h_seed.append(cur)
            w_read = consolidate_local_delta(
                torch.stack(z_seed, dim=0), torch.stack(h_seed, dim=0), h_bar, lam=lam
            )

        z_buf: list[Tensor] = []
        h_buf: list[Tensor] = []
        locked_cyc = 0
        g_pull_now = gain_pull * (0.75 if cyc == 0 else 1.0)
        unanc_limit = max_unanchored_write if cyc < num_cycles - 1 else (max_unanchored_write + 24)

        for is_rev in (False, True):
            walk_order = range(num_walks - 1, -1, -1) if is_rev else range(num_walks)
            for walk_idx in walk_order:
                if is_rev:
                    z_seq = torch.flip(z_exp[walk_idx].float(), dims=[0])
                    m_rev = -torch.flip(motion_exp[walk_idx], dims=[0])
                    m_seq = torch.zeros_like(m_rev)
                    m_seq[1:] = m_rev[:-1]
                else:
                    z_seq = z_exp[walk_idx].float()
                    m_seq = motion_exp[walk_idx]

                u_c_seq = z_seq @ w_read.T
                conf_seq = u_c_seq.norm(dim=-1) / ref_dev
                u_hat_seq = F.normalize(F.relu(u_c_seq + h_bar) + 1e-6, dim=-1, eps=1e-6)

                locked = False
                cur = origin.clone()
                h_cand = origin.clone()
                lock_streak = 0
                disagree_streak = 0
                steps_since_anchor = 999

                for t in range(seq_len):
                    mt = m_seq[t]
                    conf = float(conf_seq[t].item())
                    u_hat = u_hat_seq[t]

                    if not locked:
                        cand_pred = (
                            step_single(h_cand, mt) if (t > 0 and lock_streak > 0) else h_cand
                        )
                        if conf >= tau_lock_conf:
                            if lock_streak == 0:
                                h_cand = relax_single(u_hat)
                                lock_streak = 1
                            elif float((cand_pred * u_hat).sum().item()) >= tau_res:
                                h_cand = relax_single(
                                    F.normalize(0.65 * cand_pred + 0.35 * u_hat + 1e-6, dim=-1)
                                )
                                lock_streak += 1
                                if lock_streak >= lock_streak_req:
                                    cur = h_cand
                                    locked = True
                                    locked_cyc += 1
                                    steps_since_anchor = 0
                                    z_buf.append(z_seq[t])
                                    h_buf.append(cur)
                            else:
                                h_cand = relax_single(u_hat)
                                lock_streak = 1
                        elif lock_streak > 0:
                            h_cand = cand_pred
                        continue

                    h_pred = step_single(cur, mt)
                    agree = float((h_pred * u_hat).sum().item())
                    if conf >= tau_lock_conf:
                        if agree >= 0.35:
                            disagree_streak = 0
                            g = g_pull_now * min(1.0, conf)
                            cur = relax_single(F.normalize(h_pred + g * u_hat + 1e-6, dim=-1))
                            steps_since_anchor = 0 if agree >= 0.65 else steps_since_anchor + 1
                        else:
                            disagree_streak += 1
                            if conf >= 0.55 and disagree_streak >= 3:
                                cur = relax_single(u_hat)
                                disagree_streak = 0
                                steps_since_anchor = 0
                            else:
                                cur = h_pred
                                steps_since_anchor += 1
                    else:
                        disagree_streak = 0
                        cur = h_pred
                        steps_since_anchor += 1

                    if steps_since_anchor <= unanc_limit:
                        z_buf.append(z_seq[t])
                        h_buf.append(cur)

        locked_total = locked_cyc
        if z_buf:
            samples_last = len(z_buf)
            w_read = consolidate_local_delta(
                torch.stack(z_buf, dim=0), torch.stack(h_buf, dim=0), h_bar, lam=lam
            )

    return SynapticAttractorAnchor(
        w_mat=w_read,
        h_bar=h_bar,
        origin=origin,
        ref_dev=ref_dev,
        stats={
            "locked_halfwalks": locked_total,
            "samples_last_cycle": samples_last,
            "synapses": int(w_read.numel()),
        },
    )


@torch.no_grad()
def consolidate_synced_grid_to_matrix(
    grid_operator: FreeLieReLU2DOperator,
    calibration: T2Calibration,
    z_exp: Tensor,
    synced_build_phases: Tensor,
    *,
    lam: float = 3.0,
    n_steps: int = 80,
) -> SynapticAttractorAnchor:
    """Compile globally synced ``T^2`` phases into one fixed synaptic matrix ``W``."""
    if z_exp.ndim != 3 or synced_build_phases.ndim != 3:
        raise ValueError("Expected z_exp (W, T, M) and synced_build_phases (W, T, 2).")
    origin, h_bar, ref_dev = estimate_grid_manifold_stats(grid_operator)
    h_targets = lookup_t2_atlas(calibration.atlas, synced_build_phases)
    w_mat = consolidate_local_delta(
        z_exp.reshape(-1, z_exp.shape[-1]),
        h_targets.reshape(-1, origin.shape[0]),
        h_bar,
        lam=lam,
        n_steps=n_steps,
    )
    return SynapticAttractorAnchor(
        w_mat=w_mat,
        h_bar=h_bar,
        origin=origin,
        ref_dev=ref_dev,
        stats={"samples": int(z_exp.shape[0] * z_exp.shape[1]), "synapses": int(w_mat.numel())},
    )


@torch.no_grad()
def rollout_direct_synaptic(
    anchor: SynapticAttractorAnchor,
    *,
    step_batch: Callable[[Tensor, Tensor], Tensor],
    relax_batch: Callable[[Tensor], Tensor],
    z_batch: Tensor,
    motion_batch: Tensor,
    visible_mask: Tensor | None = None,
    gain_track: float = 0.28,
    tau_lock_conf: float = 0.36,
    tau_shock_conf: float = 0.50,
    tau_res: float = 0.76,
    lock_streak_req: int = 2,
    shock_streak_req: int = 2,
) -> tuple[Tensor, np.ndarray]:
    """Strictly causal direct synaptic drive ``W @ z_t`` into a Lie-ReLU attractor (0 list/hist)."""
    if z_batch.ndim != 3:
        raise ValueError(f"Expected z_batch shape (B, T, M), got {tuple(z_batch.shape)}.")
    bsz, seq_len, _ = z_batch.shape
    if motion_batch.shape[:2] != (bsz, seq_len):
        raise ValueError("motion_batch leading dimensions must match z_batch (B, T).")

    mask = (
        torch.ones((bsz, seq_len), dtype=torch.bool, device=z_batch.device)
        if visible_mask is None
        else (visible_mask > 0.5)
    )
    if mask.shape != (bsz, seq_len):
        raise ValueError(f"Expected visible_mask shape {(bsz, seq_len)}, got {tuple(mask.shape)}.")

    w_mat = anchor.w_mat.to(device=z_batch.device, dtype=torch.float32)
    h_bar = anchor.h_bar.to(device=z_batch.device, dtype=torch.float32)
    origin = anchor.origin.to(device=z_batch.device, dtype=torch.float32)
    d_attr = origin.shape[0]

    u_c_all = z_batch.float() @ w_mat.T
    conf_all = (u_c_all.norm(dim=-1) / anchor.ref_dev).clamp(0.0, 2.0)
    u_hat_all = F.normalize(F.relu(u_c_all + h_bar) + 1e-6, dim=-1, eps=1e-6)

    cur = origin.unsqueeze(0).expand(bsz, -1).clone()
    h_cand = cur.clone()
    h_shock = cur.clone()
    locked = torch.zeros(bsz, dtype=torch.bool, device=z_batch.device)
    lock_streak = torch.zeros(bsz, dtype=torch.long, device=z_batch.device)
    shock_streak = torch.zeros(bsz, dtype=torch.long, device=z_batch.device)
    lock_step = np.full(bsz, -1, dtype=np.int32)
    out = torch.zeros((bsz, seq_len, d_attr), device=z_batch.device, dtype=torch.float32)

    for t in range(seq_len):
        mt = mask[:, t]
        mot = motion_batch[:, t]
        h_pred = step_batch(cur, mot) if t > 0 else cur
        cand_pred = step_batch(h_cand, mot) if t > 0 else h_cand
        shock_pred = step_batch(h_shock, mot) if t > 0 else h_shock

        u_hat = u_hat_all[:, t]
        conf = conf_all[:, t]

        unlk = ~locked
        vis_lock = unlk & mt & (conf >= tau_lock_conf)
        newly_locked = torch.zeros(bsz, dtype=torch.bool, device=z_batch.device)
        if vis_lock.any():
            res_cos = (cand_pred * u_hat).sum(dim=-1)
            continue_ok = vis_lock & (lock_streak > 0) & (res_cos >= tau_res)
            restart_ok = vis_lock & (~continue_ok)

            fused_cand = relax_batch(
                F.normalize(0.55 * cand_pred + 0.45 * u_hat + 1e-6, dim=-1, eps=1e-6)
            )
            h_cand = torch.where(continue_ok.unsqueeze(-1), fused_cand, h_cand)
            h_cand = torch.where(restart_ok.unsqueeze(-1), relax_batch(u_hat), h_cand)

            lock_streak = torch.where(continue_ok, lock_streak + 1, lock_streak)
            lock_streak = torch.where(restart_ok, torch.ones_like(lock_streak), lock_streak)

            newly_locked = unlk & (lock_streak >= lock_streak_req)
            if newly_locked.any():
                cur = torch.where(newly_locked.unsqueeze(-1), h_cand, h_pred)
                idx_new = newly_locked.nonzero(as_tuple=False).squeeze(-1).cpu().numpy()
                lock_step[idx_new] = t
                locked = locked | newly_locked
            else:
                cur = h_pred
        else:
            cur = h_pred

        coast = unlk & (~vis_lock) & (lock_streak > 0)
        h_cand = torch.where(coast.unsqueeze(-1), cand_pred, h_cand)

        lk_vis = locked & mt & (~newly_locked)
        if lk_vis.any():
            agree = (h_pred * u_hat).sum(dim=-1)
            strong_disagree = lk_vis & (conf >= tau_shock_conf) & (agree < 0.30)
            sh_res = (shock_pred * u_hat).sum(dim=-1)
            sh_cont = strong_disagree & (shock_streak > 0) & (sh_res >= tau_res)
            sh_start = strong_disagree & (~sh_cont)

            h_shock = torch.where(
                sh_cont.unsqueeze(-1),
                relax_batch(F.normalize(0.5 * shock_pred + 0.5 * u_hat + 1e-6, dim=-1)),
                h_shock,
            )
            h_shock = torch.where(sh_start.unsqueeze(-1), relax_batch(u_hat), h_shock)
            shock_streak = torch.where(
                sh_cont,
                shock_streak + 1,
                torch.where(
                    sh_start, torch.ones_like(shock_streak), torch.zeros_like(shock_streak)
                ),
            )
            do_shock = lk_vis & (shock_streak >= shock_streak_req)

            g_pull = torch.where(
                lk_vis & (conf >= 0.25) & (agree >= 0.25),
                gain_track * conf.clamp(0.0, 1.0),
                torch.zeros(bsz, device=z_batch.device),
            )
            tracked = relax_batch(
                F.normalize(h_pred + g_pull.unsqueeze(-1) * u_hat + 1e-6, dim=-1, eps=1e-6)
            )
            updated = torch.where(do_shock.unsqueeze(-1), h_shock, tracked)
            cur = torch.where(lk_vis.unsqueeze(-1), updated, cur)
            shock_streak = torch.where(do_shock, torch.zeros_like(shock_streak), shock_streak)
        else:
            shock_streak = torch.where(locked & (~mt), torch.zeros_like(shock_streak), shock_streak)

        out[:, t] = cur
    return out, lock_step


def rollout_synaptic_hd(
    anchor: SynapticAttractorAnchor,
    hd_operator: FreeLieReLU1DOperator,
    z_batch: Tensor,
    omega_batch: Tensor,
    visible_mask: Tensor | None = None,
    *,
    gain_track: float = 0.28,
    tau_lock_conf: float = 0.36,
    tau_shock_conf: float = 0.50,
    tau_res: float = 0.76,
) -> tuple[Tensor, np.ndarray]:
    """Strictly causal direct synaptic rollout on ``FreeLieReLU1DOperator`` (zero list/hist)."""
    return rollout_direct_synaptic(
        anchor,
        step_batch=lambda s, w: hd_operator.step(s, w),
        relax_batch=lambda s: hd_operator.step(s, torch.zeros(s.shape[0], device=s.device)),
        z_batch=z_batch,
        motion_batch=omega_batch,
        visible_mask=visible_mask,
        gain_track=gain_track,
        tau_lock_conf=tau_lock_conf,
        tau_shock_conf=tau_shock_conf,
        tau_res=tau_res,
        lock_streak_req=2,
        shock_streak_req=2,
    )


def rollout_synaptic_grid(
    anchor: SynapticAttractorAnchor,
    grid_operator: FreeLieReLU2DOperator,
    z_batch: Tensor,
    dx_batch: Tensor,
    dy_batch: Tensor,
    visible_mask: Tensor | None = None,
    *,
    gain: float = 1.0,
    gain_track: float = 0.22,
    tau_lock_conf: float = 0.28,
    tau_shock_conf: float = 0.48,
    tau_res: float = 0.74,
) -> tuple[Tensor, np.ndarray]:
    """Strictly causal direct synaptic rollout on ``FreeLieReLU2DOperator`` (zero list/hist)."""
    motion = torch.stack([dx_batch, dy_batch], dim=-1)
    return rollout_direct_synaptic(
        anchor,
        step_batch=lambda s, v: grid_operator.step(s, v[:, 0] * gain, v[:, 1] * gain),
        relax_batch=lambda s: grid_operator.step(
            s,
            torch.zeros(s.shape[0], device=s.device),
            torch.zeros(s.shape[0], device=s.device),
        ),
        z_batch=z_batch,
        motion_batch=motion,
        visible_mask=visible_mask,
        gain_track=gain_track,
        tau_lock_conf=tau_lock_conf,
        tau_shock_conf=tau_shock_conf,
        tau_res=tau_res,
        lock_streak_req=2,
        shock_streak_req=3,
    )


class CompetitiveHebbPlaceLayer:
    """Zero-gradient sparse k-WTA CA1 place-cell layer driven by multi-scale MEC grids.

    With ``fit_competitive_hebb`` skipped, implements de Almeida et al. (2009) random sparse
    k-WTA place formation (0 learning). Calling ``fit_competitive_hebb`` self-organizes uniform
    single-field place tiling on an unseen room via local Grossberg/Hebbian plasticity and
    homeostatic excitability without gradients or spatial labels.
    """

    def __init__(self, d_in: int, n_place: int = 512, k_win: int = 15, *, seed: int = 77) -> None:
        if d_in <= 0 or n_place <= 0:
            raise ValueError(f"d_in and n_place must be positive, got {(d_in, n_place)}.")
        if not 1 <= k_win < n_place:
            raise ValueError(f"k_win must satisfy 1 <= k_win < n_place ({n_place}), got {k_win}.")
        gen = torch.Generator().manual_seed(seed)
        self.w = F.normalize(torch.randn(n_place, d_in, generator=gen), dim=-1, eps=1e-6)
        self.homeo = torch.zeros(n_place)
        self.d_in = d_in
        self.n_place = n_place
        self.k_win = k_win

    @torch.no_grad()
    def forward(self, inputs: Tensor) -> Tensor:
        """Map ``(..., d_in)`` inputs to L2-normalized sparse k-WTA place codes."""
        if inputs.shape[-1] != self.d_in:
            raise ValueError(f"Expected input width {self.d_in}, got {inputs.shape[-1]}.")
        xu = F.normalize(inputs.detach().float(), dim=-1, eps=1e-6)
        w = self.w.to(device=xu.device, dtype=xu.dtype)
        homeo = self.homeo.to(device=xu.device, dtype=xu.dtype)
        logits = xu @ w.T + homeo
        top_vals, _ = torch.topk(logits, self.k_win + 1, dim=-1)
        act = F.relu(logits - top_vals[..., -1:])
        return F.normalize(act, dim=-1, eps=1e-6)

    @torch.no_grad()
    def fit_competitive_hebb(
        self,
        inputs_exp: Tensor,
        *,
        epochs: int = 12,
        lr: float = 0.08,
        homeo_lr: float = 0.25,
        batch_size: int = 64,
        seed: int = 141,
    ) -> None:
        """Self-organize place prototypes via local competitive Hebb + homeostatic threshold."""
        if inputs_exp.ndim != 2 or inputs_exp.shape[1] != self.d_in:
            raise ValueError(
                f"Expected inputs_exp shape (N, {self.d_in}), got {tuple(inputs_exp.shape)}."
            )
        xu = F.normalize(inputs_exp.detach().float(), dim=-1, eps=1e-6)
        n_samples = xu.shape[0]
        if n_samples == 0:
            return
        target_rate = self.k_win / float(self.n_place)
        gen = torch.Generator().manual_seed(seed)
        if n_samples >= self.n_place:
            idx0 = torch.randperm(n_samples, generator=gen)[: self.n_place]
            self.w = F.normalize(0.70 * xu[idx0] + 0.30 * self.w, dim=-1, eps=1e-6)

        for ep in range(epochs):
            lr_ep = lr / (1.0 + 0.25 * ep)
            perm = torch.randperm(n_samples, generator=gen)
            for start in range(0, n_samples, batch_size):
                xb = xu[perm[start : start + batch_size]]
                logits = xb @ self.w.T + self.homeo
                top_vals, _ = torch.topk(logits, self.k_win + 1, dim=-1)
                act = F.normalize(F.relu(logits - top_vals[..., -1:]), dim=-1, eps=1e-6)

                mass = act.sum(dim=0, keepdim=True).T
                active_units = mass.squeeze(-1) > 1e-6
                if active_units.any():
                    target_dir = (act.T @ xb) / mass.clamp_min(1e-6)
                    self.w[active_units] = F.normalize(
                        (1.0 - lr_ep) * self.w[active_units] + lr_ep * target_dir[active_units],
                        dim=-1,
                        eps=1e-6,
                    )
                rate = (act > 0).float().mean(dim=0)
                self.homeo.add_((target_rate - rate) * homeo_lr)
                self.homeo.sub_(self.homeo.mean())
