"""Inference-time place memory for a frozen recurrent sparse expansion."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .components.heads import SparseLinear
from .components.sparsifiers import KWinnersSparsifier
from .components.teacher import EncoderStack


def masked_cosine(inputs: Tensor, keys: Tensor, mask: Tensor) -> Tensor:
    """Compare each input to each unit key using only that unit's connected inputs."""
    lengths = (inputs.square() @ mask.T).sqrt().clamp_min(1e-6)
    return (inputs @ keys.T) / lengths


@dataclass(frozen=True)
class InactiveUnits:
    """Eligibility and score statistics from familiar observations only."""

    available: Tensor
    mean: Tensor
    std: Tensor
    center_before_projection: bool = False

    @classmethod
    @torch.inference_mode()
    def from_reference(cls, scores: Tensor, codes: Tensor) -> InactiveUnits:
        if scores.ndim != 2 or scores.shape != codes.shape or len(scores) < 2:
            raise ValueError("Expected matching [samples, units] scores and codes.")
        return cls(~codes.ne(0).any(0), scores.mean(0), scores.std(0).clamp_min(1e-6))


class OnlinePlaceEncoder:
    """One memory per room and agent. Each cell can store one local GRU pattern."""

    def __init__(
        self,
        encoder: EncoderStack,
        mean: Tensor,
        std: Tensor,
        *,
        gain: float = 24.0,
        threshold: float = 0.75,
        inactive: InactiveUnits | None = None,
    ) -> None:
        projection = encoder.encoder_head.linear
        if encoder.training:
            raise ValueError("Set the encoder to eval mode before creating a place memory.")
        if not isinstance(projection, SparseLinear) or not isinstance(
            encoder.sparsifier, KWinnersSparsifier
        ):
            raise ValueError("Online place memory requires SparseLinear and KWinners.")
        if mean.shape != (projection.in_features,) or std.shape != mean.shape:
            raise ValueError("Expected one training mean and deviation per hidden feature.")
        self.encoder = encoder
        self.mean = mean.detach()
        self.std = std.detach().clamp_min(1e-6)
        self.mask = projection.weight_mask
        self.gain = gain
        self.threshold = threshold
        self.inactive = inactive
        self.priority_weight = None
        if inactive is not None and inactive.center_before_projection:
            # A large bias can erase tiny input differences in never-active rows.
            self.priority_weight = projection.weight.detach() * self.mask / inactive.std[:, None]
        self.keys = torch.zeros_like(self.mask)
        self.strength = self.keys.new_zeros(projection.out_features)
        self.begin_walk()

    def begin_walk(self) -> None:
        """Reset only the recurrent state. A new room starts with a new memory."""
        self.state = None

    @torch.inference_mode()
    def recall(self, hidden: Tensor, scores: Tensor) -> Tensor:
        """Read a single state or a batch without changing any stored patterns."""
        used = self.strength > 0
        if not used.any():
            return self.encoder.sparsifier(scores)
        inputs = (hidden - self.mean) / self.std
        similarity = masked_cosine(inputs, self.keys[used], self.mask[used])
        adjusted = scores.clone()
        adjusted[..., used] += self.strength[used] * (similarity - self.threshold)
        return self.encoder.sparsifier(adjusted)

    @torch.inference_mode()
    def step(self, hidden: Tensor, scores: Tensor, *, learn: bool) -> tuple[Tensor, int | None]:
        """Return the code before writing and the identity of the recruited cell."""
        if hidden.shape != self.mean.shape or scores.shape != self.strength.shape:
            raise ValueError("step expects one hidden state and one vector of scores.")
        codes = self.recall(hidden, scores)
        if not learn:
            return codes, None
        used = self.strength > 0
        if self.inactive is None:
            eligible = (codes > 0) & ~used
            priority = codes
        else:
            if (used & (codes > 0)).any():
                return codes, None
            eligible = self.inactive.available & ~used & (codes == 0)
            if self.priority_weight is None:
                priority = (scores - self.inactive.mean) / self.inactive.std
            else:
                priority = self.priority_weight @ (hidden - self.mean)
        if not eligible.any():
            return codes, None
        unit = int(priority.masked_fill(~eligible, -torch.inf).argmax())
        key = (hidden - self.mean) / self.std * self.mask[unit]
        if key.norm() < 1e-6 or scores.std() == 0:
            return codes, None
        self.keys[unit] = F.normalize(key, dim=0, eps=1e-6)
        self.strength[unit] = self.gain * scores.std()
        return codes, unit

    @torch.inference_mode()
    def observe(self, observation: Tensor, *, learn: bool) -> tuple[Tensor, int | None]:
        """Advance one recurrent step from a single observation, optionally learning."""
        outputs, self.state = self.encoder.forward_stateful(
            observation[None, None], initial_state=self.state
        )
        return self.step(outputs.hidden_state[0, 0], outputs.pre_sparsifier[0, 0], learn=learn)
