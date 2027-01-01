"""Zero-gradient episodic anchoring for zero-shot MEC transfer in unseen worlds.

Implements two zero-gradient, zero-label, zero-room-ID mechanisms:
  1. Legacy 3-step kinematic consistency buffer (``EpisodicHopfieldMemory``,
     ``build_episodic_hd_memory``, ``rollout_episodic_hd``, ``build_episodic_grid_memory``,
     ``rollout_episodic_grid``).
  2. Lie-group gauge synchronization & causal multi-hypothesis belief (``SyncedEpisodicMap``,
     ``build_synced_episodic_map``, ``build_synced_hd_map``, ``rollout_synced_hd``,
     ``build_synced_grid_map``, ``rollout_synced_grid``), which eliminates 180-deg symmetry
     aliasing and sequential build drift across unseen 3D environments.
"""

from __future__ import annotations

import heapq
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
    S1Calibration,
    T2Calibration,
    decode_ring_heading,
    decode_t2_phase,
    lookup_s1_atlas,
    lookup_t2_atlas,
)


class EpisodicHopfieldMemory:
    """Transient zero-gradient Modern Hopfield buffer with novelty deduplication."""

    def __init__(
        self,
        key_dim: int,
        val_dim: int,
        *,
        max_slots: int = 2400,
        beta: float = 36.0,
        top_m: int = 3,
        novelty_thresh: float = 0.94,
    ) -> None:
        if key_dim <= 0 or val_dim <= 0 or max_slots <= 0 or top_m <= 0:
            raise ValueError("key_dim, val_dim, max_slots, and top_m must be positive.")
        if beta <= 0.0:
            raise ValueError(f"beta must be positive, got {beta}.")
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.max_slots = max_slots
        self.beta = beta
        self.top_m = top_m
        self.novelty_thresh = novelty_thresh
        self.keys = torch.zeros(max_slots, key_dim)
        self.vals = torch.zeros(max_slots, val_dim)
        self.steps = torch.full((max_slots,), -10_000, dtype=torch.long)
        self.count = 0
        self.ptr = 0

    @torch.no_grad()
    def write(self, key: Tensor, value: Tensor, step_id: int) -> bool:
        """Store or softly update a unit-normalized ``(key, value)`` association."""
        key_u = F.normalize(key.detach().float(), dim=-1, eps=1e-6)
        val_u = F.normalize(value.detach().float(), dim=-1, eps=1e-6)
        if self.count > 0:
            sims = self.keys[: self.count] @ key_u
            max_sim, idx = sims.max(dim=0)
            if float(max_sim.item()) >= self.novelty_thresh:
                slot = int(idx.item())
                self.vals[slot] = F.normalize(
                    0.85 * self.vals[slot] + 0.15 * val_u, dim=-1, eps=1e-6
                )
                return False
        slot = self.count if self.count < self.max_slots else self.ptr
        self.keys[slot] = key_u
        self.vals[slot] = val_u
        self.steps[slot] = step_id
        if self.count < self.max_slots:
            self.count += 1
        else:
            self.ptr = (self.ptr + 1) % self.max_slots
        return True

    @torch.no_grad()
    def query_single(
        self,
        key: Tensor,
        *,
        current_step: int | None = None,
        min_delay: int = 0,
    ) -> tuple[Tensor, float]:
        """Retrieve the top-m softmax-weighted value and top cosine similarity for one key."""
        if self.count == 0:
            return torch.zeros(self.val_dim), 0.0
        key_u = F.normalize(key.detach().float(), dim=-1, eps=1e-6)
        k_act = self.keys[: self.count]
        v_act = self.vals[: self.count]
        sims = k_act @ key_u
        if current_step is not None and min_delay > 0:
            valid = (current_step - self.steps[: self.count]) >= min_delay
            if not valid.any():
                return torch.zeros(self.val_dim), 0.0
            sims = sims.masked_fill(~valid, -1e4)
        k_take = min(self.top_m, self.count)
        top_vals, top_idx = torch.topk(sims, k_take)
        best = float(top_vals[0].item())
        if best <= -1e3:
            return torch.zeros(self.val_dim), 0.0
        weights = torch.softmax(self.beta * (top_vals - top_vals[0]), dim=0)
        retrieved = F.normalize(
            (weights.unsqueeze(-1) * v_act[top_idx]).sum(dim=0) + 1e-6, dim=-1, eps=1e-6
        )
        return retrieved, best

    @torch.no_grad()
    def query_batch(self, keys: Tensor) -> tuple[Tensor, Tensor]:
        """Retrieve ``(values, top_similarities)`` for a batch ``(B, T, key_dim)``."""
        batch_size, seq_len, _ = keys.shape
        if self.count == 0:
            return (
                torch.zeros((batch_size, seq_len, self.val_dim), dtype=keys.dtype),
                torch.zeros((batch_size, seq_len), dtype=keys.dtype),
            )
        flat = F.normalize(keys.reshape(-1, self.key_dim).float(), dim=-1, eps=1e-6)
        k_act = self.keys[: self.count]
        v_act = self.vals[: self.count]
        k_take = min(self.top_m, self.count)
        sims = flat @ k_act.T
        top_vals, top_idx = torch.topk(sims, k_take, dim=-1)
        weights = torch.softmax(self.beta * (top_vals - top_vals[:, :1]), dim=-1)
        retrieved = (weights.unsqueeze(-1) * v_act[top_idx]).sum(dim=1)
        retrieved = F.normalize(retrieved + 1e-6, dim=-1, eps=1e-6)
        return (
            retrieved.view(batch_size, seq_len, self.val_dim),
            top_vals[:, 0].view(batch_size, seq_len),
        )


@dataclass(frozen=True, slots=True)
class EpisodicBuildStats:
    slots: int
    locked_walks: int
    num_walks: int
    reanchors: int


@torch.no_grad()
def _build_outward_memory(
    *,
    origin: Tensor,
    step_single: Callable[[Tensor, Tensor], Tensor],
    keys_exp: Tensor,
    motion_exp: Tensor,
    max_slots: int,
    beta: float,
    novelty_thresh: float,
    tau_sim: float,
    tau_cons: float,
    strong_sim: float,
    alpha_base: float,
    alpha_span: float,
    seed_steps: int,
    growth_guard: int,
    num_passes: int,
) -> tuple[EpisodicHopfieldMemory, EpisodicBuildStats]:
    if keys_exp.ndim != 3:
        raise ValueError(f"Expected keys_exp shape (W, T, D_key), got {tuple(keys_exp.shape)}.")
    num_walks, seq_len, key_dim = keys_exp.shape
    if motion_exp.shape[:2] != (num_walks, seq_len):
        raise ValueError("motion_exp leading dimensions must match keys_exp (W, T).")

    memory = EpisodicHopfieldMemory(
        key_dim,
        origin.shape[0],
        max_slots=max_slots,
        beta=beta,
        top_m=3,
        novelty_thresh=novelty_thresh,
    )
    global_step = 0
    locked_walks = 0
    reanchors = 0
    for pass_idx in range(num_passes):
        locked_walks = 0
        for walk_idx in range(num_walks):
            if pass_idx == 0 and walk_idx == 0:
                locked = True
                current = origin.clone()
                steps_unanchored = 0
                locked_walks += 1
            else:
                locked = False
                current = origin.clone()
                steps_unanchored = 999

            val_hist: list[Tensor | None] = [None, None]
            sim_hist: list[float] = [0.0, 0.0]
            prev_motion = torch.zeros_like(motion_exp[0, 0])

            for step_idx in range(seq_len):
                global_step += 1
                key_t = keys_exp[walk_idx, step_idx]
                motion_t = motion_exp[walk_idx, step_idx]

                val, sim = memory.query_single(
                    key_t,
                    current_step=global_step if locked else None,
                    min_delay=32 if locked else 0,
                )
                ok_3step = False
                if (
                    sim >= tau_sim
                    and val_hist[0] is not None
                    and val_hist[1] is not None
                    and sim_hist[0] >= tau_sim
                    and sim_hist[1] >= tau_sim
                ):
                    c1 = float((step_single(val_hist[0], prev_motion) * val_hist[1]).sum().item())
                    c2 = float((step_single(val_hist[1], motion_t) * val).sum().item())
                    ok_3step = (c1 >= tau_cons) and (c2 >= tau_cons)

                if not locked:
                    if ok_3step or sim >= strong_sim:
                        current = val.clone()
                        locked = True
                        steps_unanchored = 0
                        locked_walks += 1
                else:
                    if step_idx > 0:
                        current = step_single(current, motion_t)
                    if ok_3step or sim >= strong_sim:
                        conflict = 1.0 - float((current * val).sum().item())
                        ramp = min(1.0, max(0.0, (conflict - 0.15) / 0.45))
                        alpha = alpha_base + alpha_span * ramp
                        current = F.normalize(
                            (1.0 - alpha) * current + alpha * val, dim=-1, eps=1e-6
                        )
                        reanchors += 1
                        steps_unanchored = 0 if conflict < 0.35 else steps_unanchored + 1
                    else:
                        steps_unanchored += 1

                    max_unanc = (
                        seed_steps
                        if (pass_idx == 0 and walk_idx == 0 and step_idx <= seed_steps)
                        else growth_guard
                    )
                    if steps_unanchored <= max_unanc:
                        memory.write(key_t, current, global_step)

                val_hist = [val_hist[1], val if sim >= tau_sim else None]
                sim_hist = [sim_hist[1], sim if sim >= tau_sim else 0.0]
                prev_motion = motion_t

    return memory, EpisodicBuildStats(
        slots=memory.count,
        locked_walks=locked_walks,
        num_walks=num_walks,
        reanchors=reanchors,
    )


@torch.no_grad()
def _rollout_3step_memory(
    *,
    memory: EpisodicHopfieldMemory,
    origin: Tensor,
    step_batch: Callable[[Tensor, Tensor], Tensor],
    keys_batch: Tensor,
    motion_batch: Tensor,
    visible_mask: Tensor | None,
    tau_sim: float,
    tau_cons: float,
    strong_sim: float,
    alpha_base: float,
    alpha_span: float,
) -> tuple[Tensor, np.ndarray]:
    if keys_batch.ndim != 3:
        raise ValueError(f"Expected keys_batch shape (B, T, D_key), got {tuple(keys_batch.shape)}.")
    batch_size, seq_len, _ = keys_batch.shape
    if motion_batch.shape[:2] != (batch_size, seq_len):
        raise ValueError("motion_batch leading dimensions must match keys_batch (B, T).")
    mask = (
        torch.ones((batch_size, seq_len), dtype=torch.bool)
        if visible_mask is None
        else (visible_mask > 0.5)
    )
    if mask.shape != (batch_size, seq_len):
        raise ValueError(
            f"Expected visible_mask shape {(batch_size, seq_len)}, got {tuple(mask.shape)}."
        )

    val_all, sim_all = memory.query_batch(keys_batch)
    current = origin.unsqueeze(0).expand(batch_size, -1).clone()
    locked = torch.zeros(batch_size, dtype=torch.bool)
    lock_step = np.full(batch_size, -1, dtype=np.int32)
    outputs = torch.zeros((batch_size, seq_len, origin.shape[0]), dtype=origin.dtype)

    for step_idx in range(seq_len):
        motion_t = motion_batch[:, step_idx]
        vis_now = mask[:, step_idx]
        predicted = step_batch(current, motion_t) if step_idx > 0 else current

        if step_idx >= 2:
            m3 = vis_now & mask[:, step_idx - 1] & mask[:, step_idx - 2]
            s3 = (
                (sim_all[:, step_idx] >= tau_sim)
                & (sim_all[:, step_idx - 1] >= tau_sim)
                & (sim_all[:, step_idx - 2] >= tau_sim)
            )
            c1 = (
                step_batch(val_all[:, step_idx - 2], motion_batch[:, step_idx - 1])
                * val_all[:, step_idx - 1]
            ).sum(dim=-1)
            c2 = (step_batch(val_all[:, step_idx - 1], motion_t) * val_all[:, step_idx]).sum(dim=-1)
            ok_3step = m3 & s3 & (c1 >= tau_cons) & (c2 >= tau_cons)
        else:
            ok_3step = torch.zeros(batch_size, dtype=torch.bool)

        ok_strong = vis_now & (sim_all[:, step_idx] >= strong_sim)
        do_lock = (~locked) & (ok_3step | ok_strong)
        if do_lock.any():
            current = torch.where(do_lock.unsqueeze(-1), val_all[:, step_idx], predicted)
            newly_locked = do_lock.nonzero(as_tuple=False).squeeze(-1).numpy()
            lock_step[newly_locked] = step_idx
            locked = locked | do_lock
        else:
            current = predicted

        do_update = locked & (~do_lock) & (ok_3step | ok_strong)
        if do_update.any():
            retrieved = val_all[:, step_idx]
            conflict = 1.0 - (current * retrieved).sum(dim=-1, keepdim=True)
            alpha = alpha_base + alpha_span * ((conflict - 0.15) / 0.45).clamp(0.0, 1.0)
            mixed = F.normalize((1.0 - alpha) * current + alpha * retrieved, dim=-1, eps=1e-6)
            current = torch.where(do_update.unsqueeze(-1), mixed, current)

        outputs[:, step_idx] = current
    return outputs, lock_step


def build_episodic_hd_memory(
    hd_operator: FreeLieReLU1DOperator,
    keys_exp: Tensor,
    omega_exp: Tensor,
    *,
    tau_sim: float = 0.78,
    tau_cons: float = 0.92,
    novelty_thresh: float = 0.94,
    num_passes: int = 2,
) -> tuple[EpisodicHopfieldMemory, EpisodicBuildStats]:
    """Build a zero-gradient episodic HD buffer in an unseen world via outward exploration."""
    return _build_outward_memory(
        origin=hd_operator.live_origin(),
        step_single=lambda state, w: hd_operator.step(state.unsqueeze(0), w.unsqueeze(0))[0],
        keys_exp=keys_exp,
        motion_exp=omega_exp,
        max_slots=2400,
        beta=36.0,
        novelty_thresh=novelty_thresh,
        tau_sim=tau_sim,
        tau_cons=tau_cons,
        strong_sim=0.94,
        alpha_base=0.28,
        alpha_span=0.67,
        seed_steps=72,
        growth_guard=24,
        num_passes=num_passes,
    )


def rollout_episodic_hd(
    memory: EpisodicHopfieldMemory,
    hd_operator: FreeLieReLU1DOperator,
    keys_batch: Tensor,
    omega_batch: Tensor,
    visible_mask: Tensor | None = None,
    *,
    tau_sim: float = 0.78,
    tau_cons: float = 0.92,
) -> tuple[Tensor, np.ndarray]:
    """Run zero-shot 1D HD rollout with 3-step kinematic consistency locking."""
    return _rollout_3step_memory(
        memory=memory,
        origin=hd_operator.live_origin(),
        step_batch=lambda states, w: hd_operator.step(states, w),
        keys_batch=keys_batch,
        motion_batch=omega_batch,
        visible_mask=visible_mask,
        tau_sim=tau_sim,
        tau_cons=tau_cons,
        strong_sim=0.94,
        alpha_base=0.28,
        alpha_span=0.67,
    )


def build_episodic_grid_memory(
    grid_operator: FreeLieReLU2DOperator,
    keys_exp: Tensor,
    dx_exp: Tensor,
    dy_exp: Tensor,
    *,
    tau_sim: float = 0.80,
    tau_cons: float = 0.88,
    novelty_thresh: float = 0.93,
    num_passes: int = 2,
) -> tuple[EpisodicHopfieldMemory, EpisodicBuildStats]:
    """Build a zero-gradient episodic 2D grid buffer in an unseen world via outward expansion."""
    dxy = torch.stack([dx_exp, dy_exp], dim=-1)
    return _build_outward_memory(
        origin=grid_operator.live_origin(),
        step_single=lambda state, v: grid_operator.step(state.unsqueeze(0), v[0:1], v[1:2])[0],
        keys_exp=keys_exp,
        motion_exp=dxy,
        max_slots=3000,
        beta=38.0,
        novelty_thresh=novelty_thresh,
        tau_sim=tau_sim,
        tau_cons=tau_cons,
        strong_sim=0.95,
        alpha_base=0.25,
        alpha_span=0.70,
        seed_steps=64,
        growth_guard=22,
        num_passes=num_passes,
    )


def rollout_episodic_grid(
    memory: EpisodicHopfieldMemory,
    grid_operator: FreeLieReLU2DOperator,
    keys_batch: Tensor,
    dx_batch: Tensor,
    dy_batch: Tensor,
    visible_mask: Tensor | None = None,
    *,
    tau_sim: float = 0.80,
    tau_cons: float = 0.88,
) -> tuple[Tensor, np.ndarray]:
    """Run zero-shot 2D grid rollout with 3-step kinematic consistency locking."""
    dxy = torch.stack([dx_batch, dy_batch], dim=-1)
    return _rollout_3step_memory(
        memory=memory,
        origin=grid_operator.live_origin(),
        step_batch=lambda states, v: grid_operator.step(states, v[:, 0], v[:, 1]),
        keys_batch=keys_batch,
        motion_batch=dxy,
        visible_mask=visible_mask,
        tau_sim=tau_sim,
        tau_cons=tau_cons,
        strong_sim=0.95,
        alpha_base=0.25,
        alpha_span=0.70,
    )


@dataclass(frozen=True, slots=True)
class SyncedMapStats:
    """Diagnostics for a globally synchronized zero-gradient episodic Lie-group map."""

    slots: int
    num_chunks: int
    connected_chunks: int
    visual_edges: int
    inlier_visual_edges: int


@dataclass(frozen=True, slots=True)
class SyncedEpisodicMap:
    """Globally synchronized episodic ``(key, phase)`` memory on an emergent torus ``T^R``."""

    keys: Tensor
    phases: Tensor
    hd_phases: Tensor | None
    stats: SyncedMapStats


def _toroidal_chord_sq(delta_a: Tensor, delta_b: Tensor) -> Tensor:
    return (2.0 * (1.0 - torch.cos(delta_a - delta_b))).sum(dim=-1)


@torch.no_grad()
def _toroidal_kernel_mode(
    deltas: Tensor, weights: Tensor, *, sigma_rad: float = 0.40
) -> tuple[Tensor, float, float]:
    diff = deltas.unsqueeze(1) - deltas.unsqueeze(0)
    d2 = (2.0 * (1.0 - torch.cos(diff))).sum(dim=-1)
    kern = torch.exp(-0.5 * d2 / (sigma_rad * sigma_rad))
    scores = kern @ weights
    best_i = int(torch.argmax(scores).item())
    best_score = float(scores[best_i].item())

    far_mask = d2[best_i] > (2.0 * (1.0 - math.cos(math.radians(65.0))))
    rival = float(scores[far_mask].max().item()) if far_mask.any() else 0.0
    dominance = best_score / max(best_score + rival, 1e-6)

    inlier_w = weights * kern[best_i]
    c = (inlier_w.unsqueeze(-1) * torch.cos(deltas)).sum(dim=0)
    s = (inlier_w.unsqueeze(-1) * torch.sin(deltas)).sum(dim=0)
    return torch.atan2(s, c).remainder(2.0 * math.pi), best_score, dominance


@torch.no_grad()
def build_synced_episodic_map(
    keys_exp: Tensor,
    pi_phases_exp: Tensor,
    *,
    hd_phases_exp: Tensor | None = None,
    chunk_len: int = 64,
    tau_sim: float = 0.76,
    min_pair_matches: int = 3,
    hd_gate_cos: float = 0.60,
    odom_weight: float = 8.0,
    sigma_mode: float = 0.42,
    sigma_sync: float = 0.38,
    num_sync_iters: int = 80,
    stride_store: int = 2,
) -> tuple[SyncedEpisodicMap, Tensor]:
    """Globally synchronize exploration walks on ``T^R`` via Cauchy-reweighted Gauss-Seidel IRLS.

    Returns ``(synced_map, synced_build_phases)`` with build phases of shape ``(W, T, R)``.
    """
    if keys_exp.ndim != 3 or pi_phases_exp.ndim != 3:
        raise ValueError("Expected keys_exp (W, T, D) and pi_phases_exp (W, T, R).")
    if keys_exp.shape[:2] != pi_phases_exp.shape[:2]:
        raise ValueError("keys_exp and pi_phases_exp leading dimensions must match.")
    num_walks, seq_len, _ = keys_exp.shape
    rank = pi_phases_exp.shape[-1]
    eff_chunk = min(chunk_len, seq_len)
    if eff_chunk < 2:
        raise ValueError(f"Sequence length must be >= 2, got {seq_len}.")

    keys_u = F.normalize(keys_exp.detach().float(), dim=-1, eps=1e-6)
    chunks: list[tuple[int, int, int]] = []
    for walk_idx in range(num_walks):
        for t0 in range(0, seq_len - eff_chunk + 1, eff_chunk):
            chunks.append((walk_idx, t0, t0 + eff_chunk))
    num_chunks = len(chunks)
    chunks_per_walk = seq_len // eff_chunk
    sub_stride = 2 if eff_chunk >= 8 else 1

    c_keys = [keys_u[w, t0:t1:sub_stride] for w, t0, t1 in chunks]
    c_phi = [pi_phases_exp[w, t0:t1:sub_stride] for w, t0, t1 in chunks]
    c_hd = (
        [hd_phases_exp[w, t0:t1:sub_stride] for w, t0, t1 in chunks]
        if hd_phases_exp is not None
        else None
    )
    l_sub = c_keys[0].shape[0]

    edges: list[tuple[int, int, Tensor, float, bool]] = []
    for idx in range(num_chunks - 1):
        w_a, _, e_a = chunks[idx]
        w_b, s_b, _ = chunks[idx + 1]
        if w_a == w_b and e_a == s_b:
            edges.append((idx, idx + 1, torch.zeros(rank), odom_weight, True))

    all_k = torch.stack(c_keys, dim=0).reshape(num_chunks * l_sub, -1)
    all_sims = all_k @ all_k.T
    if c_hd is not None:
        all_h = torch.stack(c_hd, dim=0).reshape(num_chunks * l_sub)
        h_cs = torch.stack([torch.cos(all_h), torch.sin(all_h)], dim=-1)
        all_sims = all_sims.masked_fill((h_cs @ h_cs.T) < hd_gate_cos, -1.0)
    all_sims = all_sims.view(num_chunks, l_sub, num_chunks, l_sub)

    num_vis_edges = 0
    for i in range(num_chunks):
        for j in range(i + 1, num_chunks):
            if chunks[i][0] == chunks[j][0] and abs(chunks[i][1] - chunks[j][1]) <= eff_chunk:
                continue
            sims = all_sims[i, :, j, :]
            tv, ti = torch.topk(sims, min(2, l_sub), dim=-1)
            mask = tv >= tau_sim
            if int(mask.sum().item()) < min_pair_matches:
                continue
            row_idx, col_slot = mask.nonzero(as_tuple=True)
            col_idx = ti[row_idx, col_slot]
            hit_sims = tv[row_idx, col_slot]
            deltas = (c_phi[i][row_idx] - c_phi[j][col_idx]).remainder(2.0 * math.pi)
            w_hits = torch.exp(12.0 * (hit_sims - tau_sim))
            mode, mode_score, dom = _toroidal_kernel_mode(deltas, w_hits, sigma_rad=sigma_mode)
            if dom < 0.56 or mode_score < 2.2:
                continue
            edge_w = min(20.0, mode_score * ((dom - 0.50) * 2.0))
            edges.append((i, j, mode, edge_w, False))
            num_vis_edges += 1

    vis_deg = np.zeros(num_chunks, dtype=np.float64)
    adj: list[list[tuple[int, Tensor, float, bool]]] = [[] for _ in range(num_chunks)]
    for i, j, g_ij, w_e, is_odom in edges:
        adj[i].append((j, g_ij, w_e, is_odom))
        adj[j].append((i, (-g_ij).remainder(2.0 * math.pi), w_e, is_odom))
        if not is_odom:
            vis_deg[i] += w_e
            vis_deg[j] += w_e

    root = int(np.argmax(vis_deg)) if vis_deg.max() > 0 else 0
    gammas = torch.zeros((num_chunks, rank))
    visited = [False] * num_chunks
    visited[root] = True
    heap: list[tuple[float, int, int, Tensor]] = []
    for nb, g_rel, w_e, _ in adj[root]:
        heapq.heappush(heap, (-w_e, root, nb, g_rel))
    while heap:
        _, u, v, g_uv = heapq.heappop(heap)
        if visited[v]:
            continue
        visited[v] = True
        gammas[v] = (gammas[u] + g_uv).remainder(2.0 * math.pi)
        for nb, g_rel, w_e, _ in adj[v]:
            if not visited[nb]:
                heapq.heappush(heap, (-w_e, v, nb, g_rel))

    for it in range(num_sync_iters):
        sig = sigma_sync * (2.2 if it < 15 else (1.3 if it < 40 else 1.0))
        for i in range(num_chunks):
            if i == root or not adj[i]:
                continue
            csum = torch.zeros(rank)
            ssum = torch.zeros(rank)
            for j, g_ij, w_e, is_odom in adj[i]:
                target = (gammas[j] - g_ij).remainder(2.0 * math.pi)
                d2 = float(_toroidal_chord_sq(gammas[i], target).item())
                robust = 1.0 if is_odom else (1.0 / (1.0 + d2 / (sig * sig)))
                w_eff = w_e * robust
                csum += w_eff * torch.cos(target)
                ssum += w_eff * torch.sin(target)
            if float((csum.pow(2) + ssum.pow(2)).sum().item()) > 1e-8:
                gammas[i] = torch.atan2(ssum, csum).remainder(2.0 * math.pi)

    inlier_vis = sum(
        1
        for i, j, g_ij, _, is_odom in edges
        if not is_odom
        and float(_toroidal_chord_sq((gammas[j] - gammas[i]).remainder(2.0 * math.pi), g_ij).item())
        < (1.5 * sigma_sync) ** 2
    )

    synced_build = torch.zeros((num_walks, seq_len, rank))
    out_keys: list[Tensor] = []
    out_phases: list[Tensor] = []
    out_hd: list[Tensor] = []
    for w in range(num_walks):
        base_c = w * chunks_per_walk
        w_gammas = gammas[base_c : base_c + chunks_per_walk]
        walk_ok = any(visited[base_c + c] for c in range(chunks_per_walk))
        for t in range(seq_len):
            pos_c = (t - eff_chunk * 0.5) / float(eff_chunk)
            c0 = max(0, min(chunks_per_walk - 1, int(math.floor(pos_c))))
            c1 = min(chunks_per_walk - 1, c0 + 1)
            frac = max(0.0, min(1.0, pos_c - c0)) if c1 > c0 else 0.0
            g0, g1 = w_gammas[c0], w_gammas[c1]
            dg = torch.atan2(torch.sin(g1 - g0), torch.cos(g1 - g0))
            g_t = (g0 + frac * dg).remainder(2.0 * math.pi)
            ph_t = (pi_phases_exp[w, t] + g_t).remainder(2.0 * math.pi)
            synced_build[w, t] = ph_t
            if walk_ok and (t % stride_store == 0):
                out_keys.append(keys_u[w, t])
                out_phases.append(ph_t)
                if hd_phases_exp is not None:
                    out_hd.append(hd_phases_exp[w, t])

    smap = SyncedEpisodicMap(
        keys=torch.stack(out_keys, dim=0),
        phases=torch.stack(out_phases, dim=0),
        hd_phases=torch.stack(out_hd, dim=0) if out_hd else None,
        stats=SyncedMapStats(
            slots=len(out_keys),
            num_chunks=num_chunks,
            connected_chunks=int(sum(visited)),
            visual_edges=num_vis_edges,
            inlier_visual_edges=inlier_vis,
        ),
    )
    return smap, synced_build


@torch.no_grad()
def build_synced_hd_map(
    hd_operator: FreeLieReLU1DOperator,
    calibration: S1Calibration,
    keys_exp: Tensor,
    omega_exp: Tensor,
    *,
    chunk_len: int = 64,
    tau_sim: float = 0.78,
) -> tuple[SyncedEpisodicMap, Tensor]:
    """Build a globally synchronized zero-gradient S^1 episodic HD map on an unseen world."""
    num_walks, seq_len = omega_exp.shape
    cur = hd_operator.live_origin().unsqueeze(0).expand(num_walks, -1).clone()
    h_pi = torch.zeros((num_walks, seq_len, hd_operator.d_hd), dtype=cur.dtype)
    h_pi[:, 0] = cur
    for t in range(1, seq_len):
        cur = hd_operator.step(cur, omega_exp[:, t])
        h_pi[:, t] = cur
    phi_pi, _ = decode_ring_heading(h_pi, calibration.w_dir)
    smap, build_ph = build_synced_episodic_map(
        keys_exp,
        phi_pi.remainder(2.0 * math.pi).unsqueeze(-1),
        chunk_len=chunk_len,
        tau_sim=tau_sim,
        min_pair_matches=4,
        odom_weight=8.0,
        sigma_mode=0.38,
        sigma_sync=0.30,
    )
    return smap, build_ph[..., 0]


@torch.no_grad()
def rollout_synced_hd(
    synced_map: SyncedEpisodicMap,
    hd_operator: FreeLieReLU1DOperator,
    calibration: S1Calibration,
    keys_batch: Tensor,
    omega_batch: Tensor,
    visible_mask: Tensor | None = None,
    *,
    top_k: int = 16,
    tau_sim: float = 0.72,
    beta_vote: float = 16.0,
    num_bins: int = 72,
    kappa: float = 36.0,
    decay_normal: float = 0.96,
    decay_shock: float = 0.50,
) -> tuple[Tensor, Tensor, np.ndarray]:
    """Strictly causal multi-hypothesis S^1 belief filter with unimodal shock gate."""
    batch_size, seq_len, _ = keys_batch.shape
    mask = (
        torch.ones((batch_size, seq_len), dtype=torch.bool)
        if visible_mask is None
        else (visible_mask > 0.5)
    )
    keys_u = F.normalize(keys_batch.detach().float(), dim=-1, eps=1e-6)

    cur = hd_operator.live_origin().unsqueeze(0).expand(batch_size, -1).clone()
    h_pi = torch.zeros((batch_size, seq_len, hd_operator.d_hd), dtype=cur.dtype)
    h_pi[:, 0] = cur
    for t in range(1, seq_len):
        cur = hd_operator.step(cur, omega_batch[:, t])
        h_pi[:, t] = cur
    phi_pi, _ = decode_ring_heading(h_pi, calibration.w_dir)
    phi_pi = phi_pi.remainder(2.0 * math.pi)

    sims_all = torch.matmul(keys_u, synced_map.keys.T)
    k_take = min(top_k, synced_map.keys.shape[0])
    tv, ti = torch.topk(sims_all, k_take, dim=-1)
    cand_phi = synced_map.phases[ti, 0]

    grid = torch.linspace(0.0, 2.0 * math.pi, num_bins + 1)[:-1]
    g_c, g_s = torch.cos(grid), torch.sin(grid)
    belief = torch.zeros((batch_size, num_bins))
    locked = torch.zeros(batch_size, dtype=torch.bool)
    lock_step = np.full(batch_size, -1, dtype=np.int32)
    gamma_out = torch.zeros((batch_size, seq_len))
    disagree_streak = torch.zeros(batch_size, dtype=torch.long)

    for t in range(seq_len):
        mt = mask[:, t]
        if mt.any():
            s_t = tv[:, t]
            valid = (s_t >= tau_sim) & mt.unsqueeze(-1)
            has_v = valid.any(dim=-1)
            if has_v.any():
                delta = (cand_phi[:, t] - phi_pi[:, t : t + 1]).remainder(2.0 * math.pi)
                w_cand = torch.where(
                    valid,
                    torch.exp(beta_vote * (s_t - tau_sim).clamp_max(0.35)),
                    torch.zeros_like(s_t),
                )
                kern = torch.exp(kappa * (torch.cos(grid[None, None, :] - delta[:, :, None]) - 1.0))
                votes = (w_cand.unsqueeze(-1) * kern).sum(dim=1)

                v_max, new_idx = votes.max(dim=-1)
                new_ang = grid[new_idx]
                far_new = torch.cos(grid[None, :] - new_ang[:, None]) < math.cos(math.radians(65.0))
                rival = torch.where(far_new, votes, torch.zeros_like(votes)).max(dim=-1).values
                dom_v = v_max / (v_max + rival + 1e-6)

                old_ang = grid[belief.argmax(dim=-1)]
                is_disagree = (
                    (torch.cos(old_ang - new_ang) < 0.35)
                    & (v_max > 1.8)
                    & (dom_v > 0.68)
                    & locked
                    & has_v
                )
                disagree_streak = torch.where(
                    is_disagree, disagree_streak + 1, torch.zeros_like(disagree_streak)
                )
                rho = torch.where(
                    disagree_streak >= 2,
                    torch.full((batch_size,), decay_shock),
                    torch.full((batch_size,), decay_normal),
                )
                eff_rho = torch.where(has_v, rho, torch.ones(batch_size))
                belief = eff_rho.unsqueeze(-1) * belief + votes

                newly = (~locked) & (belief.max(dim=-1).values >= 2.5)
                if newly.any():
                    lock_step[newly.nonzero(as_tuple=False).squeeze(-1).numpy()] = t
                    locked = locked | newly

        peak_ang = grid[belief.argmax(dim=-1)]
        near = torch.cos(grid[None, :] - peak_ang[:, None]) >= math.cos(math.radians(18.0))
        bw = torch.where(near, belief, torch.zeros_like(belief))
        c = (bw * g_c[None, :]).sum(dim=-1)
        s = (bw * g_s[None, :]).sum(dim=-1)
        has_b = (c.pow(2) + s.pow(2)) > 1e-8
        gamma_out[:, t] = torch.where(
            has_b, torch.atan2(s, c).remainder(2.0 * math.pi), torch.zeros(batch_size)
        )

    phi_final = (phi_pi + gamma_out).remainder(2.0 * math.pi)
    return lookup_s1_atlas(calibration.atlas, phi_final), phi_final, lock_step


@torch.no_grad()
def build_synced_grid_map(
    grid_operator: FreeLieReLU2DOperator,
    calibration: T2Calibration,
    keys_exp: Tensor,
    dx_exp: Tensor,
    dy_exp: Tensor,
    *,
    hd_phases_exp: Tensor | None = None,
    gain: float = 1.00,
    chunk_len: int = 64,
    tau_sim: float = 0.76,
    hd_gate_cos: float = 0.60,
) -> tuple[SyncedEpisodicMap, Tensor]:
    """Build a globally synchronized zero-gradient T^2 episodic 2D grid map on an unseen world."""
    num_walks, seq_len = dx_exp.shape
    cur = grid_operator.live_origin().unsqueeze(0).expand(num_walks, -1).clone()
    z_pi = torch.zeros((num_walks, seq_len, grid_operator.d_grid), dtype=cur.dtype)
    z_pi[:, 0] = cur
    for t in range(1, seq_len):
        cur = grid_operator.step(cur, gain * dx_exp[:, t], gain * dy_exp[:, t])
        z_pi[:, t] = cur
    phi_pi = decode_t2_phase(z_pi, calibration.w_t2)
    return build_synced_episodic_map(
        keys_exp,
        phi_pi,
        hd_phases_exp=hd_phases_exp,
        chunk_len=chunk_len,
        tau_sim=tau_sim,
        min_pair_matches=3,
        hd_gate_cos=hd_gate_cos,
        odom_weight=8.0,
        sigma_mode=0.46,
        sigma_sync=0.44,
    )


@torch.no_grad()
def rollout_synced_grid(
    synced_map: SyncedEpisodicMap,
    grid_operator: FreeLieReLU2DOperator,
    calibration: T2Calibration,
    keys_batch: Tensor,
    dx_batch: Tensor,
    dy_batch: Tensor,
    visible_mask: Tensor | None = None,
    *,
    hd_phases_batch: Tensor | None = None,
    hd_gate_cos: float = 0.60,
    gain: float = 1.00,
    top_k: int = 16,
    tau_sim: float = 0.72,
    beta_vote: float = 15.0,
    num_bins: int = 20,
    kappa: float = 14.0,
    decay_normal: float = 0.92,
    decay_shock: float = 0.55,
) -> tuple[Tensor, Tensor, np.ndarray]:
    """Strictly causal multi-hypothesis T^2 belief filter for zero-shot 2D hex grids."""
    batch_size, seq_len, _ = keys_batch.shape
    mask = (
        torch.ones((batch_size, seq_len), dtype=torch.bool)
        if visible_mask is None
        else (visible_mask > 0.5)
    )
    keys_u = F.normalize(keys_batch.detach().float(), dim=-1, eps=1e-6)

    cur = grid_operator.live_origin().unsqueeze(0).expand(batch_size, -1).clone()
    z_pi = torch.zeros((batch_size, seq_len, grid_operator.d_grid), dtype=cur.dtype)
    z_pi[:, 0] = cur
    for t in range(1, seq_len):
        cur = grid_operator.step(cur, gain * dx_batch[:, t], gain * dy_batch[:, t])
        z_pi[:, t] = cur
    phi_pi = decode_t2_phase(z_pi, calibration.w_t2)

    sims_all = torch.matmul(keys_u, synced_map.keys.T)
    if hd_phases_batch is not None and synced_map.hd_phases is not None:
        q_cs = torch.stack([torch.cos(hd_phases_batch), torch.sin(hd_phases_batch)], dim=-1)
        m_cs = torch.stack(
            [torch.cos(synced_map.hd_phases), torch.sin(synced_map.hd_phases)], dim=-1
        )
        sims_all = sims_all.masked_fill(torch.matmul(q_cs, m_cs.T) < hd_gate_cos, -1.0)

    k_take = min(top_k, synced_map.keys.shape[0])
    tv, ti = torch.topk(sims_all, k_take, dim=-1)
    cand_phi = synced_map.phases[ti]

    g1d = torch.linspace(0.0, 2.0 * math.pi, num_bins + 1)[:-1]
    g_c, g_s = torch.cos(g1d), torch.sin(g1d)
    belief = torch.zeros((batch_size, num_bins, num_bins))
    locked = torch.zeros(batch_size, dtype=torch.bool)
    lock_step = np.full(batch_size, -1, dtype=np.int32)
    gamma_out = torch.zeros((batch_size, seq_len, 2))

    for t in range(seq_len):
        mt = mask[:, t]
        if mt.any():
            s_t = tv[:, t]
            valid = (s_t >= tau_sim) & mt.unsqueeze(-1)
            has_v = valid.any(dim=-1)
            if has_v.any():
                delta = (cand_phi[:, t] - phi_pi[:, t : t + 1, :]).remainder(2.0 * math.pi)
                w_cand = torch.where(
                    valid,
                    torch.exp(beta_vote * (s_t - tau_sim).clamp_max(0.35)),
                    torch.zeros_like(s_t),
                )
                k1 = torch.exp(kappa * (torch.cos(g1d[None, None, :] - delta[:, :, 0:1]) - 1.0))
                k2 = torch.exp(kappa * (torch.cos(g1d[None, None, :] - delta[:, :, 1:2]) - 1.0))
                votes = torch.einsum("bk,bki,bkj->bij", w_cand, k1, k2)

                b_flat, v_flat = belief.view(batch_size, -1), votes.view(batch_size, -1)
                oi, ni = b_flat.argmax(dim=-1), v_flat.argmax(dim=-1)
                o1, o2 = g1d[oi // num_bins], g1d[oi % num_bins]
                n1, n2 = g1d[ni // num_bins], g1d[ni % num_bins]
                disagree = (
                    ((torch.cos(o1 - n1) + torch.cos(o2 - n2)) < 0.7)
                    & (v_flat.max(dim=-1).values > 2.2)
                    & locked
                )
                rho = torch.where(
                    disagree,
                    torch.full((batch_size,), decay_shock),
                    torch.full((batch_size,), decay_normal),
                )
                eff_rho = torch.where(has_v, rho, torch.ones(batch_size))
                belief = eff_rho[:, None, None] * belief + votes

                newly = (~locked) & (belief.view(batch_size, -1).max(dim=-1).values >= 2.2)
                if newly.any():
                    lock_step[newly.nonzero(as_tuple=False).squeeze(-1).numpy()] = t
                    locked = locked | newly

        p_idx = belief.view(batch_size, -1).argmax(dim=-1)
        p1, p2 = g1d[p_idx // num_bins], g1d[p_idx % num_bins]
        near1 = torch.cos(g1d[None, :] - p1[:, None]) >= math.cos(math.radians(32.0))
        near2 = torch.cos(g1d[None, :] - p2[:, None]) >= math.cos(math.radians(32.0))
        bw = torch.where(near1[:, :, None] & near2[:, None, :], belief, torch.zeros_like(belief))
        bw1, bw2 = bw.sum(dim=2), bw.sum(dim=1)
        c1, s1 = (bw1 * g_c[None, :]).sum(dim=-1), (bw1 * g_s[None, :]).sum(dim=-1)
        c2, s2 = (bw2 * g_c[None, :]).sum(dim=-1), (bw2 * g_s[None, :]).sum(dim=-1)
        has_b = (c1.pow(2) + s1.pow(2)) > 1e-8
        gamma_out[:, t, 0] = torch.where(
            has_b, torch.atan2(s1, c1).remainder(2.0 * math.pi), torch.zeros(batch_size)
        )
        gamma_out[:, t, 1] = torch.where(
            has_b, torch.atan2(s2, c2).remainder(2.0 * math.pi), torch.zeros(batch_size)
        )

    phi_final = (phi_pi + gamma_out).remainder(2.0 * math.pi)
    return lookup_t2_atlas(calibration.atlas, phi_final), phi_final, lock_step
