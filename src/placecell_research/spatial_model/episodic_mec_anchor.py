"""Zero-gradient episodic Hopfield anchoring for zero-shot MEC transfer in unseen worlds.

Implements transient key-value memory anchoring with 3-step kinematic consistency verification
(zero weight updates, zero coordinate/heading labels, zero room IDs):
  - ``EpisodicHopfieldMemory``: cosine-normalized Modern Hopfield buffer with novelty gating.
  - ``build_episodic_hd_memory`` / ``rollout_episodic_hd``: zero-shot 1D HD ring anchoring.
  - ``build_episodic_grid_memory`` / ``rollout_episodic_grid``: zero-shot 2D hex grid anchoring.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .lie_mec import FreeLieReLU1DOperator, FreeLieReLU2DOperator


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
