"""Compartmentalized multi-branch dendritic plasticity for multi-room place remapping."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .components.sparsifiers import KWinnersSparsifier
from .components.teacher import EncoderStack


class DendriticPlaceEncoder:
    """Shared place-cell network with compartmentalized plastic dendritic branches.

    Each of the N output place cells owns B independent plastic dendritic branches
    over a fixed sparse afferent subset of the frozen recurrent encoder state.
    No room ID, memory reset, cell lock, or stored frame list is used across rooms.
    """

    def __init__(
        self,
        encoder: EncoderStack,
        mean: Tensor,
        std: Tensor,
        *,
        n_branches: int = 12,
        input_sparsity: float = 0.5,
        tau: float = 0.68,
        response_power: float = 2.0,
        lr_0: float = 0.85,
        refine_scale: float = 0.4,
        branch_consolidation: float = 4.0,
        branch_usage_penalty: float = 0.8,
        recruit_k: int = 4,
        novelty_threshold: float = 0.86,
        homeostasis_weight: float = 0.6,
        homeostasis_rate: float = 0.004,
        branch_load_weight: float = 0.4,
        readout_gain: float = 24.0,
        seed: int = 0,
    ) -> None:
        if encoder.training:
            raise ValueError("Set the encoder to eval mode before creating a dendritic encoder.")
        competition = encoder.sparsifier
        if not isinstance(competition, KWinnersSparsifier):
            raise ValueError("DendriticPlaceEncoder requires a KWinnersSparsifier.")
        in_features = encoder.encoder_head.linear.in_features
        if mean.shape != (in_features,) or std.shape != mean.shape:
            raise ValueError(f"Expected calibration mean and std of shape ({in_features},).")
        if n_branches <= 0:
            raise ValueError(f"n_branches must be positive; got {n_branches}.")
        if not 0.0 < input_sparsity <= 1.0:
            raise ValueError(f"input_sparsity must lie in (0, 1]; got {input_sparsity}.")
        if not 0.0 <= tau < 1.0:
            raise ValueError(f"tau must lie in [0, 1); got {tau}.")

        self.encoder = encoder
        self.mean = mean.detach().clone()
        self.std = std.detach().clamp_min(1e-6).clone()
        self.num_units = competition.num_units
        self.in_features = in_features
        self.n_branches = int(n_branches)
        self.tau = float(tau)
        self.inv_excess = 1.0 / (1.0 - self.tau)
        self.response_power = float(response_power)
        self.lr_0 = float(lr_0)
        self.refine_scale = float(refine_scale)
        self.branch_consolidation = float(branch_consolidation)
        self.branch_usage_penalty = float(branch_usage_penalty)
        self.recruit_k = min(self.num_units, max(1, int(recruit_k)))
        self.novelty_threshold = float(novelty_threshold)
        self.homeostasis_weight = float(homeostasis_weight)
        self.homeostasis_rate = float(homeostasis_rate)
        self.branch_load_weight = float(branch_load_weight)
        self.readout_gain = float(readout_gain)
        self.k_active = max(1, round(competition.k_fraction * self.num_units))

        device = self.mean.device
        dtype = self.mean.dtype
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        degree = max(1, round(in_features * input_sparsity))
        if degree < in_features:
            kept = (
                torch.rand(self.num_units, in_features, generator=generator)
                .topk(degree, dim=1)
                .indices
            )
            mask = torch.zeros(self.num_units, in_features, dtype=dtype)
            mask.scatter_(1, kept, 1.0)
        else:
            mask = torch.ones(self.num_units, in_features, dtype=dtype)
        basal_w = F.normalize(
            torch.randn(self.num_units, in_features, generator=generator, dtype=dtype) * mask,
            dim=-1,
            eps=1e-6,
        )
        self.mask = mask.to(device=device)
        self.basal_w = basal_w.to(device=device)

        self.weights = torch.zeros(
            self.num_units, self.n_branches, in_features, device=device, dtype=dtype
        )
        self._directions = torch.zeros_like(self.weights)
        self._weight_norms = torch.zeros(
            self.num_units, self.n_branches, device=device, dtype=dtype
        )
        self.usage = torch.zeros(self.num_units, self.n_branches, device=device, dtype=dtype)
        self.updates = torch.zeros(
            self.num_units, self.n_branches, device=device, dtype=torch.int32
        )
        self.target_rate = self.k_active / self.num_units
        self.rate = torch.full((self.num_units,), self.target_rate, device=device, dtype=dtype)
        self.begin_walk()

    def begin_walk(self) -> None:
        """Reset only the recurrent GRU carry. Synaptic weights persist across rooms."""
        self.state = None

    def _standardize(self, hidden: Tensor) -> Tensor:
        return F.normalize((hidden - self.mean) / self.std, dim=-1, eps=1e-6)

    def _branch_similarity(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """Compute masked cosine similarity between z and every (cell, branch) weight."""
        flat_t = self._directions.reshape(self.num_units * self.n_branches, self.in_features).T
        if z.ndim == 1:
            dot = (z @ flat_t).view(self.num_units, self.n_branches)
            local_norm = (z.square() @ self.mask.T).sqrt().clamp_min(1e-6)
            return dot / local_norm[:, None], local_norm
        dot = (z @ flat_t).view(*z.shape[:-1], self.num_units, self.n_branches)
        local_norm = (z.square() @ self.mask.T).sqrt().clamp_min(1e-6)
        return dot / local_norm.unsqueeze(-1), local_norm

    def _soma_drive(self, similarity: Tensor) -> Tensor:
        maturity = (self._weight_norms / (self._weight_norms + 0.05)) * (
            self._weight_norms > 1e-6
        ).to(similarity.dtype)
        excess = F.relu((similarity - self.tau) * self.inv_excess)
        act = excess.pow(self.response_power) * maturity
        return act.amax(dim=-1)

    def _apply_branch_update(self, cells: Tensor, branches: Tensor, z: Tensor, eta: Tensor) -> None:
        target = F.normalize(z[None, :] * self.mask[cells], dim=-1, eps=1e-6)
        updated = self.weights[cells, branches] + eta[:, None] * (
            target - self.weights[cells, branches]
        )
        self.weights[cells, branches] = updated
        self.usage[cells, branches] += eta
        self.updates[cells, branches] += 1
        norms = updated.norm(dim=-1)
        self._weight_norms[cells, branches] = norms
        self._directions[cells, branches] = updated / norms[:, None].clamp_min(1e-6)

    @torch.inference_mode()
    def recall(self, hidden: Tensor, scores: Tensor, *, chunk_size: int = 2048) -> Tensor:
        """Pure feedforward readout over one state or a batch without mutating synapses."""
        z = self._standardize(hidden)
        if z.ndim == 1:
            sim, _ = self._branch_similarity(z)
            drive = self._soma_drive(sim)
        else:
            flat_z = z.reshape(-1, self.in_features)
            flat_drive = torch.empty(len(flat_z), self.num_units, device=z.device, dtype=z.dtype)
            for start in range(0, len(flat_z), chunk_size):
                sim, _ = self._branch_similarity(flat_z[start : start + chunk_size])
                flat_drive[start : start + chunk_size] = self._soma_drive(sim)
            drive = flat_drive.reshape(*z.shape[:-1], self.num_units)
        s_std = scores.std(dim=-1, keepdim=True).clamp_min(1e-6)
        logits = scores + (self.readout_gain * s_std) * drive
        return self.encoder.sparsifier(logits)

    @torch.inference_mode()
    def step(self, hidden: Tensor, scores: Tensor, *, learn: bool) -> tuple[Tensor, Tensor]:
        """Emit the causal pre-update code and return indices of cells whose dendrites updated."""
        if hidden.shape != (self.in_features,) or scores.shape != (self.num_units,):
            raise ValueError("step expects one hidden state and one score vector.")
        z = self._standardize(hidden)
        sim, local_norm = self._branch_similarity(z)
        soma = self._soma_drive(sim)
        s_std = scores.std().clamp_min(1e-6)
        code = self.encoder.sparsifier(scores + (self.readout_gain * s_std) * soma)
        if not learn:
            return code, scores.new_empty((0,), dtype=torch.long)

        cell_max_sim, best_branch = sim.max(dim=-1)
        top_sim = float(cell_max_sim.topk(self.recruit_k).values.mean().item())
        matching = cell_max_sim >= self.tau
        touched: list[Tensor] = []

        if self.refine_scale > 0.0 and matching.any():
            n_match = min(self.recruit_k, int(matching.sum().item()))
            m_cells = cell_max_sim.masked_fill(~matching, -1.0).topk(n_match).indices
            m_branches = best_branch[m_cells]
            eta = (self.refine_scale * self.lr_0) / (
                1.0 + self.branch_consolidation * self.usage[m_cells, m_branches]
            )
            self._apply_branch_update(m_cells, m_branches, z, eta)
            touched.append(m_cells)

        if top_sim < self.novelty_threshold:
            novelty = min(1.0, max(0.35, ((1.0 - top_sim) * self.inv_excess) ** 1.2))
            homeo = self.homeostasis_weight * (self.rate / self.target_rate - 1.0).clamp(-1.0, 4.0)
            branch_load = self.branch_load_weight * self.usage.mean(dim=-1)
            basal = (self.basal_w @ z) / local_norm
            selection = (0.05 * basal - homeo - branch_load).masked_fill(matching, -1e9)
            n_avail = int((~matching).sum().item())
            if n_avail > 0:
                rec_cells = selection.topk(min(self.recruit_k, n_avail)).indices
                b_scores = sim[rec_cells] - self.branch_usage_penalty * self.usage[rec_cells].clamp(
                    max=2.0
                )
                rec_branches = b_scores.argmax(dim=-1)
                eta = (self.lr_0 * novelty) / (
                    1.0 + self.branch_consolidation * self.usage[rec_cells, rec_branches]
                )
                self._apply_branch_update(rec_cells, rec_branches, z, eta)
                touched.append(rec_cells)

        self.rate.mul_(1.0 - self.homeostasis_rate)
        self.rate[code.gt(0)] += self.homeostasis_rate
        changed = (
            torch.cat(touched).unique() if touched else scores.new_empty((0,), dtype=torch.long)
        )
        return code, changed

    @torch.inference_mode()
    def observe(self, observation: Tensor, *, learn: bool) -> tuple[Tensor, Tensor]:
        """Advance the frozen GRU by one frame and apply causal dendritic plasticity."""
        out, self.state = self.encoder.forward_stateful(
            observation[None, None], initial_state=self.state
        )
        return self.step(out.hidden_state[0, 0], out.pre_sparsifier[0, 0], learn=learn)
