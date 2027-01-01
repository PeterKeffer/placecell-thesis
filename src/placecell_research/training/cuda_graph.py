"""Capture only dense, fixed-shape gradients. Optimizer and teacher updates stay eager."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from placecell_research.objectives.registry import MetricValue
from placecell_research.spatial_model.batch_access import resolve_valid_steps
from placecell_research.utils.metrics import snapshot_metric_values

from .gradients import GradientStep


class CudaGraph:
    def __init__(self, step: GradientStep):
        self.step = step
        self.device = step.parameters[0].device
        self.inputs: dict[str, Tensor] = {}

    def accepts(self, batch: dict[str, Tensor]) -> bool:
        # Check the mask before the host batch moves to CUDA. Boolean indexing would
        # otherwise give the captured losses a data-dependent shape.
        if not all(isinstance(value, Tensor) for value in batch.values()):
            return False
        valid = resolve_valid_steps(batch)
        if valid.size(0) != self.step.training.batch_size or not valid.all():
            return False
        return not self.inputs or (
            batch.keys() == self.inputs.keys()
            and all(
                v.shape == self.inputs[k].shape and v.dtype == self.inputs[k].dtype
                for k, v in batch.items()
            )
        )

    def _capture(self, batch: dict[str, Tensor]) -> None:
        self.graph = torch.cuda.CUDAGraph()
        for module in self.step.model.modules():
            if isinstance(module, (nn.LSTM, nn.GRU)):
                module.flatten_parameters()
        self.inputs = {
            name: value.to(self.device, copy=True, non_blocking=True)
            for name, value in batch.items()
        }
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step(self.inputs, dense=True)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.metrics, _ = self.step(self.inputs, dense=True)
        self.gradients = [p.grad for p in self.step.parameters]

    def replay(self, batch: dict[str, Tensor]) -> dict[str, MetricValue]:
        with torch.cuda.device(self.device):
            if not self.inputs:
                self._capture(batch)
            else:
                for name, value in batch.items():
                    self.inputs[name].copy_(value, non_blocking=True)
            self.graph.replay()
            # An eager partial batch may have replaced .grad since the last replay.
            for parameter, gradient in zip(self.step.parameters, self.gradients, strict=True):
                parameter.grad = gradient
            return snapshot_metric_values(self.metrics)
