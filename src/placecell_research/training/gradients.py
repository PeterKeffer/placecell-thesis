"""Forward, backward and clipping shared by eager training and CUDA Graph replay."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from placecell_research.acceleration.recurrent import training_recurrence
from placecell_research.config.schema import SpatialModelConfig, SpatialTrainingConfig
from placecell_research.objectives import compute_total_loss
from placecell_research.objectives.registry import BuiltObjectives, MetricValue
from placecell_research.spatial_model.protocol import PlaceModel

from .optimizer import clip_gradients, clip_gradients_by_component


def _required_training_representations(
    objectives: list,
    model: PlaceModel,
) -> frozenset[str]:
    """Representations any active objective or auxiliary head may read during training."""
    required: set[str] = {
        "encoder.place_codes",
        "predictor.place_codes",
        "teacher.place_codes",
    }
    for objective in objectives:
        required.update(objective.required_representations())
        config = getattr(objective, "config", None)
        if config is not None:
            for target in getattr(config, "targets", ()) or ():
                required.add(str(target))
        if type(objective).__name__ == "TimescaleAlignmentObjective":
            required.update({"predictor.pre_sparsifier", "teacher.pre_sparsifier"})
    for head in getattr(model, "representation_heads", {}).values():
        source = getattr(head, "source", None)
        if source:
            required.add(str(source))
    return frozenset(required)


@dataclass
class GradientStep:
    model: PlaceModel
    objectives: BuiltObjectives
    model_config: SpatialModelConfig
    training: SpatialTrainingConfig
    optimizer: Optimizer
    parameters: list[nn.Parameter]

    def __call__(
        self,
        batch: dict[str, Tensor],
        chunk_state=None,
        active_heads: tuple[str, ...] = (),
        *,
        dense: bool = False,
    ) -> tuple[dict[str, MetricValue], object]:
        self.optimizer.zero_grad(set_to_none=True)
        next_state = None
        required = _required_training_representations(self.objectives.objectives, self.model)
        self.model._training_required_representations = required  # type: ignore[attr-defined]
        try:
            with training_recurrence(self.training.acceleration):
                if self.training.bptt_window:
                    if not hasattr(self.model, "forward_chunk") or not hasattr(
                        self.model, "detach_chunk_state"
                    ):
                        raise TypeError(
                            "training.bptt_window requires a model with forward_chunk and "
                            "detach_chunk_state."
                        )
                    bundle, next_state = self.model.forward_chunk(batch, chunk_state)
                else:
                    bundle = self.model.forward_sequence(batch)
        finally:
            self.model._training_required_representations = None  # type: ignore[attr-defined]
        if dense:
            bundle.metadata["all_steps_valid"] = True
        loss, metrics = compute_total_loss(
            self.objectives.objectives, bundle, batch, self.model_config, check_finite=not dense
        )
        del bundle
        parameters = [p for p in self.parameters if p.requires_grad]
        if self.training.acceleration in ("cuda_mixed", "mps_mixed"):
            norm = _scaled_backward(loss, parameters, self.training.gradient_clip_norm)
        else:
            loss.backward()
            isolated = [
                parameter
                for namespace in active_heads
                for parameter in self.model.representation_heads[namespace].parameters()
                if parameter.requires_grad
            ]
            if self.training.gradient_clip_mode == "component":
                groups = self.model.clip_parameter_groups()
                norm, diagnostics = clip_gradients_by_component(
                    parameters,
                    isolated,
                    {name: [p for p in group if p.requires_grad] for name, group in groups.items()},
                    self.training.gradient_clip_norm,
                )
                for name, value in diagnostics.items():
                    metrics[f"train/clip_{name}"] = value
            else:
                norm = clip_gradients(parameters, isolated, self.training.gradient_clip_norm)
        metrics["train/grad_norm"] = norm.detach().reshape(())
        return metrics, next_state


def _scaled_backward(loss: Tensor, parameters: list[nn.Parameter], max_norm: float) -> Tensor:
    scale = 256.0
    (loss * scale).backward()
    grads = [p.grad for p in parameters if p.grad is not None]
    norm = nn.utils.get_total_norm(grads) / scale
    # Combine FP16 loss unscaling and PyTorch's global norm clipping in one pass.
    clip = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    torch._foreach_mul_(grads, clip / scale)
    return norm
