"""Protect learned connections across independent walks in one room."""

import torch
from torch import Tensor

from .components.teacher import EncoderStack
from .synaptic_place import SynapticPlaceEncoder


class EpisodeLockedPlaceEncoder(SynapticPlaceEncoder):
    """Let each cell learn freely on its first active walk, then fix its weights."""

    def begin_walk(self) -> None:
        super().begin_walk()
        self.locked = self.weights.ne(0).any(1)

    def _learn(self, inputs: Tensor, rows: Tensor) -> Tensor:
        return super()._learn(inputs, rows[~self.locked[rows]])


class ConsolidatingPlaceEncoder(SynapticPlaceEncoder):
    """Keep weights and confirmation counts in one room across walks."""

    def __init__(self, encoder: EncoderStack, mean: Tensor, std: Tensor, available: Tensor):
        super().__init__(encoder, mean, std, available)
        self.stability = torch.zeros_like(self.weights)

    def begin_walk(self) -> None:
        super().begin_walk()
        self.pending = self.weights.ne(0).any(1)
        self.exhausted = torch.zeros_like(self.weights, dtype=torch.bool)
        self.last_confirmed = self.units[:0]

    def _confirm(self, hidden: Tensor, code: Tensor, before: Tensor) -> None:
        rows = (self.pending & (code[self.units] > 0)).nonzero().flatten()
        self.last_confirmed = self.units[:0]
        if not len(rows):
            return
        inputs = ((hidden - self.mean) / self.std)[self.columns[rows]]
        old = before[rows].to(inputs.dtype)
        size = old.norm(dim=1) * (inputs * old.ne(0)).norm(dim=1)
        agrees = (old * inputs).sum(1) >= 0.875 * size
        matches = (inputs.abs() >= 0.5) & (inputs * old > 0)
        confirmed = agrees & matches.any(1)
        rows = rows[confirmed]
        self.stability[rows] = (self.stability[rows] + matches[confirmed]).clamp_max_(2)
        self.pending[rows] = False
        self.last_confirmed = self.units[rows]

    def _protect(self, rows: Tensor, old: Tensor) -> Tensor:
        level = self.stability[rows]
        allowed = (level < 2) & ~self.exhausted[rows]
        updated = torch.where(allowed, self.weights[rows], old)
        # A change to zero clears the confirmation but still spends this walk's update.
        self.exhausted[rows] |= (level == 1) & (updated != old)
        return updated

    @torch.inference_mode()
    def step(self, hidden: Tensor, scores: Tensor, *, learn: bool) -> tuple[Tensor, Tensor]:
        if not learn:
            return super().step(hidden, scores, learn=False)

        # The base rule emits the pre-write code and proposes bounded integer changes.
        before = self.weights.clone()
        code, proposed = super().step(hidden, scores, learn=True)
        self._confirm(hidden, code, before)
        rows = torch.searchsorted(self.units, proposed)
        old = before[rows]
        updated = self._protect(rows, old)
        self.weights[rows] = updated
        self.stability[rows] *= updated.ne(0)
        changed_rows = rows[(updated != old).any(1)]
        self.pending[changed_rows] = False
        return code, self.units[changed_rows]
