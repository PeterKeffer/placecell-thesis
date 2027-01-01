"""Bounded local plasticity in the existing GRU-to-place-cell connections."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .components.heads import SparseLinear
from .components.sparsifiers import KWinnersSparsifier
from .components.teacher import EncoderStack


class SynapticPlaceEncoder:
    """One room's synapses. Only the recurrent state is reset between walks."""

    def __init__(self, encoder: EncoderStack, mean: Tensor, std: Tensor, available: Tensor) -> None:
        head = encoder.encoder_head.linear
        competition = encoder.sparsifier
        if encoder.training:
            raise ValueError("Set the encoder to eval mode before adapting synapses.")
        if not isinstance(head, SparseLinear) or not isinstance(competition, KWinnersSparsifier):
            raise ValueError("Synaptic learning requires SparseLinear and KWinners.")
        if mean.shape != (head.in_features,) or std.shape != mean.shape:
            raise ValueError("Expected one calibration mean and deviation per input.")
        if available.shape != (head.out_features,) or available.dtype != torch.bool:
            raise ValueError("Expected a boolean eligibility mask over output cells.")
        self.encoder = encoder
        self.mean = mean.detach()
        self.std = std.detach().clamp_min(1e-6)
        self.units = available.nonzero().flatten()
        self.mask = head.weight_mask[self.units]
        degree = int(head.weight_mask[0].sum())
        self.columns = self.mask.nonzero()[:, 1].reshape(len(self.units), degree)
        self.scale = math.sqrt(degree)
        self.k = min(len(self.units), max(1, round(competition.k_fraction * head.out_features)))
        self.weights = torch.zeros_like(self.columns, dtype=torch.int8)
        self.begin_walk()

    def begin_walk(self) -> None:
        self.state = None

    def _response(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        weights = self.weights.to(inputs.dtype)
        if inputs.ndim == 1:
            local = inputs[self.columns]
            length = local.norm(dim=-1).clamp_min(1e-6)
            drive = (local * weights).sum(dim=-1) / length
        else:
            length = (inputs.square() @ self.mask.T).sqrt().clamp_min(1e-6)
            dense = torch.zeros_like(self.mask).scatter_(1, self.columns, weights)
            drive = (inputs @ dense.T) / length
        norm = weights.norm(dim=-1)
        # Keep a weak change small. Cap the gain of frequently updated cells.
        response = (drive - 0.6 * norm) / norm.clamp_min(self.scale)
        return response, length

    def _code(self, scores: Tensor, response: Tensor) -> Tensor:
        adjusted = scores.clone()
        adjusted[..., self.units] += 24 * scores.std(dim=-1, keepdim=True) * response
        return self.encoder.sparsifier(adjusted)

    @torch.inference_mode()
    def recall(self, hidden: Tensor, scores: Tensor) -> Tensor:
        """Read one state or a batch, without updating the synapses or the GRU."""
        response, _ = self._response((hidden - self.mean) / self.std)
        return self._code(scores, response)

    def _learn(self, inputs: Tensor, rows: Tensor) -> Tensor:
        local = inputs[self.columns[rows]]
        old = self.weights[rows]
        # Check agreement only where earlier updates left a nonzero weight.
        weights = old.to(inputs.dtype)
        size = weights.norm(dim=-1) * (local * old.ne(0)).norm(dim=-1)
        agrees = (local * weights).sum(dim=-1) >= 0.875 * size
        step = (local.sign() * (local.abs() >= 0.5) * agrees[:, None]).to(torch.int8)
        updated = (old + step).clamp_(-3, 3)
        self.weights[rows] = updated
        return self.units[rows[(old != updated).any(1)]]

    @torch.inference_mode()
    def step(self, hidden: Tensor, scores: Tensor, *, learn: bool) -> tuple[Tensor, Tensor]:
        """Emit the pre-update code and the indices of cells that actually changed."""
        if hidden.shape != self.mean.shape or scores.shape != (self.encoder.sparsifier.num_units,):
            raise ValueError("Expected one hidden state and one vector of scores.")
        inputs = (hidden - self.mean) / self.std
        response, length = self._response(inputs)
        code = self._code(scores, response)
        if not learn:
            return code, self.units[:0]
        # Competition before the output threshold lets silent cells learn.
        basal = (self.mask @ inputs) / (self.scale * length)
        rows = (basal + 0.35 * response).topk(self.k).indices
        return code, self._learn(inputs, rows)

    @torch.inference_mode()
    def observe(self, observation: Tensor, *, learn: bool) -> tuple[Tensor, Tensor]:
        """Advance the GRU by one camera latent for one agent."""
        out, self.state = self.encoder.forward_stateful(
            observation[None, None], initial_state=self.state
        )
        return self.step(out.hidden_state[0, 0], out.pre_sparsifier[0, 0], learn=learn)
