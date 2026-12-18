"""Local metaplastic Delta-rule plasticity directly before k-Winners competition.

Implements complementary learning separation: a slow frozen recurrent backbone provides
context-dependent keys, while a local plastic readout matrix W recruits sparse place cells
online without backpropagation, room IDs, or memory resets across environments.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from .components.teacher import EncoderStack

KeyNormMode = Literal["layernorm", "causal_center", "causal_zscore"]
PlasticityMode = Literal["ach_top1", "softwta"]
FeatureSource = Literal["pre_sparsifier", "place_codes", "hidden_state"]

_VALID_KEY_NORMS = frozenset({"layernorm", "causal_center", "causal_zscore"})
_VALID_MODES = frozenset({"ach_top1", "softwta"})
_VALID_SOURCES = frozenset({"pre_sparsifier", "place_codes", "hidden_state"})


def topk_relu_power(scores: Tensor, k_winners: int, *, power: float = 2.0) -> Tensor:
    """Keep the top-k positive similarities and sharpen them by ``power``."""
    if k_winners <= 0 or k_winners > scores.shape[-1]:
        raise ValueError(f"k_winners must lie in [1, {scores.shape[-1]}], got {k_winners}.")
    values, indices = scores.topk(k_winners, dim=-1)
    active = F.relu(values).pow(power)
    out = torch.zeros_like(scores)
    return out.scatter(-1, indices, active)


class CausalKeyNorm:
    """Online causal or stateless unit-sphere normalization for encoder keys.

    - ``"layernorm"``: stateless per-frame centering + standardization + L2 norm.
      Zero drift across room transitions when downstream readouts are frozen.
    - ``"causal_center"``: single running mean vector updated strictly causally,
      yielding slightly sharper single-room localization.
    - ``"causal_zscore"``: causal running mean and variance per feature.
    """

    def __init__(
        self,
        dim: int,
        *,
        mode: KeyNormMode = "layernorm",
        ema_floor: float = 0.002,
        warmup_steps: int = 500,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if mode not in _VALID_KEY_NORMS:
            raise ValueError(
                f"Unsupported key_norm mode {mode!r}; expected {sorted(_VALID_KEY_NORMS)}."
            )
        if not 0.0 < ema_floor <= 1.0:
            raise ValueError(f"ema_floor must lie in (0, 1], got {ema_floor}.")
        if warmup_steps <= 0:
            raise ValueError(f"warmup_steps must be positive, got {warmup_steps}.")
        self.dim = int(dim)
        self.mode: KeyNormMode = mode
        self.ema_floor = float(ema_floor)
        self.warmup_steps = int(warmup_steps)
        self.mean = torch.zeros(self.dim, device=device, dtype=dtype)
        self.var = torch.full((self.dim,), 0.1, device=device, dtype=dtype)
        self.steps = 0

    def reset(self) -> None:
        self.mean.zero_()
        self.var.fill_(0.1)
        self.steps = 0

    def normalize(self, x: Tensor) -> Tensor:
        """Pure read-only normalization over ``(..., dim)`` without mutating stats."""
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected last dimension {self.dim}, got {x.shape[-1]}.")
        if self.mode == "layernorm":
            centered = x - x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True).clamp_min(1e-5)
            return F.normalize(centered / std, dim=-1, eps=1e-6)
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        if self.mode == "causal_zscore":
            std = self.var.to(device=x.device, dtype=x.dtype).clamp_min(0.0025).sqrt()
            return F.normalize((x - mean) / std, dim=-1, eps=1e-6)
        return F.normalize(x - mean, dim=-1, eps=1e-6)

    @torch.inference_mode()
    def update_step(self, x: Tensor) -> Tensor:
        """Update running statistics from a single ``(dim,)`` vector and return normalized key."""
        if x.ndim != 1 or x.shape[0] != self.dim:
            raise ValueError(f"update_step expects shape ({self.dim},), got {tuple(x.shape)}.")
        if self.mode == "layernorm":
            return self.normalize(x)
        x_stat = x.detach().to(device=self.mean.device, dtype=self.mean.dtype)
        self.steps += 1
        alpha = 1.0 / self.steps if self.steps < self.warmup_steps else self.ema_floor
        diff = x_stat - self.mean
        self.mean.add_(diff, alpha=alpha)
        if self.mode == "causal_zscore":
            self.var.mul_(1.0 - alpha).add_(diff * (x_stat - self.mean), alpha=alpha)
            key = F.normalize(
                (x_stat - self.mean) / self.var.clamp_min(0.0025).sqrt(), dim=0, eps=1e-6
            )
        else:
            key = F.normalize(x_stat - self.mean, dim=0, eps=1e-6)
        return key.to(device=x.device, dtype=x.dtype)

    @torch.inference_mode()
    def stream(self, x: Tensor) -> Tensor:
        """Strictly causal step-by-step normalization over ``(T, dim)``."""
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"stream expects shape (T, {self.dim}), got {tuple(x.shape)}.")
        if self.mode == "layernorm":
            return self.normalize(x)
        out = torch.empty_like(x)
        for t in range(len(x)):
            out[t] = self.update_step(x[t])
        return out

    def state_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "mean": self.mean.clone(),
            "var": self.var.clone(),
            "steps": self.steps,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if state["mode"] != self.mode:
            raise ValueError(
                f"KeyNorm mode mismatch: checkpoint={state['mode']!r}, self={self.mode!r}."
            )
        mean = state["mean"]
        var = state["var"]
        if not isinstance(mean, Tensor) or not isinstance(var, Tensor):
            raise ValueError("Expected tensor mean and var in CausalKeyNorm state_dict.")
        self.mean.copy_(mean.to(device=self.mean.device, dtype=self.mean.dtype))
        self.var.copy_(var.to(device=self.var.device, dtype=self.var.dtype))
        self.steps = int(state["steps"])


class PlasticKWinnersHead:
    """Continuous local metaplastic Delta-rule layer directly before k-Winners readout.

    Starts from unit-normalized Gaussian weights ``weights`` and zero per-unit consolidation
    ``usage``. At each step, novelty ``(1 - max(W @ x))^novelty_power`` gates plasticity,
    ``usage_penalty`` steers unfamiliar states toward free units, and ``1 / (1 + consolidation *
    usage)`` protects consolidated place fields from being overwritten across rooms.
    """

    def __init__(
        self,
        in_features: int,
        num_units: int,
        k_winners: int = 20,
        *,
        mode: PlasticityMode = "ach_top1",
        key_norm: KeyNormMode = "layernorm",
        lr_0: float = 2.4,
        consolidation: float = 10.0,
        usage_penalty: float = 0.60,
        usage_cap: float = 1.5,
        novelty_power: float = 2.0,
        soft_temp: float = 35.0,
        soft_topk: int = 8,
        usage_decay: float = 1.0,
        score_power: float = 2.0,
        seed: int = 42,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if in_features <= 0 or num_units <= 0:
            raise ValueError(
                f"in_features and num_units must be positive; got {in_features}, {num_units}."
            )
        if not 1 <= k_winners <= num_units:
            raise ValueError(f"k_winners must lie in [1, {num_units}], got {k_winners}.")
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected {sorted(_VALID_MODES)}.")
        if lr_0 <= 0.0 or consolidation < 0.0 or usage_penalty < 0.0:
            raise ValueError("lr_0 must be > 0 and consolidation/usage_penalty must be >= 0.")
        if not 0.0 < usage_decay <= 1.0:
            raise ValueError(f"usage_decay must lie in (0, 1], got {usage_decay}.")
        if soft_topk < 1:
            raise ValueError(f"soft_topk must be >= 1, got {soft_topk}.")

        self.in_features = int(in_features)
        self.num_units = int(num_units)
        self.k_winners = int(k_winners)
        self.mode: PlasticityMode = mode
        self.lr_0 = float(lr_0)
        self.consolidation = float(consolidation)
        self.usage_penalty = float(usage_penalty)
        self.usage_cap = float(usage_cap)
        self.novelty_power = float(novelty_power)
        self.soft_temp = float(soft_temp)
        self.soft_topk = min(self.num_units, int(soft_topk))
        self.usage_decay = float(usage_decay)
        self.score_power = float(score_power)
        self._device = torch.device(device) if device is not None else torch.device("cpu")
        self._dtype = dtype
        self._seed = int(seed)

        self.key_norm = CausalKeyNorm(
            self.in_features, mode=key_norm, device=self._device, dtype=self._dtype
        )
        self.weights = torch.empty(
            self.num_units, self.in_features, device=self._device, dtype=self._dtype
        )
        self.usage = torch.zeros(self.num_units, device=self._device, dtype=self._dtype)
        self.reset(seed=self._seed)

    def reset(self, *, seed: int | None = None) -> None:
        """Reinitialize weights to unit-normalized random Gaussians and zero usage."""
        use_seed = self._seed if seed is None else int(seed)
        generator = torch.Generator(device="cpu").manual_seed(use_seed)
        init_w = F.normalize(
            torch.randn(self.num_units, self.in_features, generator=generator, dtype=self._dtype),
            dim=-1,
            eps=1e-6,
        )
        self.weights.copy_(init_w.to(device=self._device))
        self.usage.zero_()
        self.key_norm.reset()

    def _update_from_key(self, key: Tensor, raw_scores: Tensor) -> Tensor:
        max_sim = raw_scores.max().clamp(0.0, 1.0)
        novelty = (1.0 - max_sim).pow(self.novelty_power)
        selection = raw_scores - self.usage_penalty * self.usage.clamp(max=self.usage_cap)

        if self.mode == "ach_top1":
            winner = selection.argmax()
            eta = ((self.lr_0 * novelty) / (1.0 + self.consolidation * self.usage[winner])).clamp(
                max=0.98
            )
            self.weights[winner] = F.normalize(
                self.weights[winner] + eta * (key - self.weights[winner]), dim=0, eps=1e-6
            )
            self.usage[winner] += eta
            changed = winner.view(1) if float(eta.item()) > 0.0 else winner.new_empty((0,))
        else:
            top_vals, indices = selection.topk(self.soft_topk)
            probs = torch.softmax(self.soft_temp * (top_vals - top_vals[0]), dim=0)
            eta = (
                (self.lr_0 * novelty * probs) / (1.0 + self.consolidation * self.usage[indices])
            ).clamp(max=0.98)
            self.weights[indices] = F.normalize(
                self.weights[indices] + eta[:, None] * (key[None, :] - self.weights[indices]),
                dim=-1,
                eps=1e-6,
            )
            self.usage[indices] += eta
            changed = indices[eta > 0.0]

        if self.usage_decay < 1.0:
            self.usage.mul_(self.usage_decay)
        return changed

    @torch.inference_mode()
    def encode(self, features: Tensor) -> Tensor:
        """Pure feedforward readout over ``(..., in_features)`` without mutating state."""
        if features.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected last dimension {self.in_features}, got {features.shape[-1]}."
            )
        keys = self.key_norm.normalize(features.to(device=self._device, dtype=self._dtype))
        scores = keys @ self.weights.T
        return topk_relu_power(scores, self.k_winners, power=self.score_power).to(
            device=features.device, dtype=features.dtype
        )

    @torch.inference_mode()
    def step(self, features: Tensor, *, learn: bool = True) -> tuple[Tensor, Tensor]:
        """Emit the causal pre-update sparse code for one ``(in_features,)`` vector.

        When ``learn=True``, updates ``key_norm`` (if stateful), ``weights``, and ``usage``
        and returns ``(code, updated_unit_indices)``.
        """
        if features.ndim != 1 or features.shape[0] != self.in_features:
            raise ValueError(
                f"step expects one feature vector of shape ({self.in_features},), "
                f"got {tuple(features.shape)}."
            )
        feat = features.to(device=self._device, dtype=self._dtype)
        key = self.key_norm.update_step(feat) if learn else self.key_norm.normalize(feat)
        raw_scores = self.weights @ key
        code = topk_relu_power(raw_scores, self.k_winners, power=self.score_power)
        if not learn:
            return (
                code.to(device=features.device, dtype=features.dtype),
                self.weights.new_empty((0,), dtype=torch.long),
            )
        changed = self._update_from_key(key, raw_scores)
        return code.to(device=features.device, dtype=features.dtype), changed

    @torch.inference_mode()
    def observe_sequence(self, features: Tensor, *, learn: bool = True) -> Tensor:
        """Stream a ``(T, in_features)`` trajectory causally and return ``(T, num_units)`` codes."""
        if features.ndim != 2 or features.shape[1] != self.in_features:
            raise ValueError(
                f"observe_sequence expects shape (T, {self.in_features}), "
                f"got {tuple(features.shape)}."
            )
        if not learn:
            return self.encode(features)
        out = torch.empty(
            len(features), self.num_units, device=features.device, dtype=features.dtype
        )
        for t in range(len(features)):
            out[t], _ = self.step(features[t], learn=True)
        return out

    def state_dict(self) -> dict[str, object]:
        return {
            "weights": self.weights.clone(),
            "usage": self.usage.clone(),
            "key_norm": self.key_norm.state_dict(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        weights = state["weights"]
        usage = state["usage"]
        key_norm_state = state["key_norm"]
        if not isinstance(weights, Tensor) or not isinstance(usage, Tensor):
            raise ValueError("Expected tensor weights and usage in PlasticKWinnersHead state_dict.")
        if not isinstance(key_norm_state, dict):
            raise ValueError("Expected dict key_norm in PlasticKWinnersHead state_dict.")
        self.weights.copy_(weights.to(device=self._device, dtype=self._dtype))
        self.usage.copy_(usage.to(device=self._device, dtype=self._dtype))
        self.key_norm.load_state_dict(key_norm_state)


class PlasticPlaceEncoder:
    """Frozen recurrent ``EncoderStack`` paired with an online ``PlasticKWinnersHead``.

    Only the recurrent hidden state resets between walks (``begin_walk``); the plastic place-cell
    weights and consolidation counters persist across walks and unseen rooms.
    """

    def __init__(
        self,
        encoder: EncoderStack,
        *,
        num_units: int = 2048,
        k_winners: int = 20,
        source: FeatureSource = "pre_sparsifier",
        mode: PlasticityMode = "ach_top1",
        key_norm: KeyNormMode = "layernorm",
        lr_0: float = 2.4,
        consolidation: float = 10.0,
        usage_penalty: float = 0.60,
        novelty_power: float = 2.0,
        soft_temp: float = 35.0,
        soft_topk: int = 8,
        usage_decay: float = 1.0,
        score_power: float = 2.0,
        seed: int = 42,
    ) -> None:
        if encoder.training:
            raise ValueError("Set the encoder to eval mode before creating a PlasticPlaceEncoder.")
        if source not in _VALID_SOURCES:
            raise ValueError(f"Unsupported source {source!r}; expected {sorted(_VALID_SOURCES)}.")
        head_linear = encoder.encoder_head.linear
        in_features = (
            head_linear.in_features if source == "hidden_state" else head_linear.out_features
        )
        ref_weight = head_linear.weight
        self.encoder = encoder
        self.source: FeatureSource = source
        self.head = PlasticKWinnersHead(
            in_features=in_features,
            num_units=num_units,
            k_winners=k_winners,
            mode=mode,
            key_norm=key_norm,
            lr_0=lr_0,
            consolidation=consolidation,
            usage_penalty=usage_penalty,
            novelty_power=novelty_power,
            soft_temp=soft_temp,
            soft_topk=soft_topk,
            usage_decay=usage_decay,
            score_power=score_power,
            seed=seed,
            device=ref_weight.device,
            dtype=ref_weight.dtype,
        )
        self.begin_walk()

    def begin_walk(self) -> None:
        """Reset only the recurrent carry. Plastic synapses persist across walks and rooms."""
        self.state = self.encoder.initial_state()

    def _extract_feature(self, outputs: object) -> Tensor:
        return getattr(outputs, self.source)

    @torch.inference_mode()
    def observe(
        self,
        observation: Tensor,
        *,
        learn: bool = True,
        action: Tensor | None = None,
        kinematics: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Advance one step through the frozen encoder and apply causal place-cell plasticity."""
        obs_batch = observation[None, None]
        act_batch = action[None, None] if action is not None else None
        kin_batch = kinematics[None, None] if kinematics is not None else None
        outputs, self.state = self.encoder.forward_stateful(
            obs_batch,
            actions=act_batch,
            kinematics=kin_batch,
            initial_state=self.state,
        )
        feature = self._extract_feature(outputs)[0, 0]
        return self.head.step(feature, learn=learn)

    @torch.inference_mode()
    def recall(
        self,
        observations: Tensor,
        *,
        actions: Tensor | None = None,
        kinematics: Tensor | None = None,
    ) -> Tensor:
        """Encode one sequence ``(T, ...)`` or a batch ``(B, T, ...)`` without mutating state."""
        unbatched = observations.ndim == 2
        obs_batch = observations.unsqueeze(0) if unbatched else observations
        act_batch = actions.unsqueeze(0) if (unbatched and actions is not None) else actions
        kin_batch = (
            kinematics.unsqueeze(0) if (unbatched and kinematics is not None) else kinematics
        )
        outputs = self.encoder(obs_batch, actions=act_batch, kinematics=kin_batch)
        codes = self.head.encode(self._extract_feature(outputs))
        return codes.squeeze(0) if unbatched else codes
