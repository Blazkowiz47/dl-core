"""Registered scalar statistics and variable-size metric observations."""

from typing import Any

import torch

from dl_core.core.registry import register_metric_state
from .base import MetricState


@register_metric_state("sum")
class SumState(MetricState):
    """Sum all scalar observations."""

    reductions = {"sum": "sum"}

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"sum": torch.as_tensor(inputs["values"]).sum(dtype=torch.float64)}


@register_metric_state("count")
class CountState(MetricState):
    """Count observations along the batch axis."""

    reductions = {"count": "sum"}

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        values = torch.as_tensor(inputs["values"])
        return {"count": values.new_tensor(len(values), dtype=torch.long)}


@register_metric_state("weighted_mean")
class WeightedMeanState(MetricState):
    """Weight each observation or a scalar batch mean by its actual mass."""

    bindings = {"values": "outputs.values", "weights": "batch.weights"}
    reductions = {"total": "sum", "weight": "sum"}
    outputs = ("mean", "weight")

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        values = torch.as_tensor(inputs["values"], dtype=torch.float64).reshape(-1)
        weights = torch.as_tensor(
            inputs["weights"], dtype=values.dtype, device=values.device
        ).reshape(-1)
        values, weights = torch.broadcast_tensors(values, weights)
        return {"total": (values * weights).sum(), "weight": weights.sum()}

    def finalize(self, values: dict[str, Any]) -> dict[str, Any]:
        weight = values["weight"]
        return {"mean": values["total"] / weight if weight else None, "weight": weight}


@register_metric_state(["minimum", "min"])
class MinimumState(MetricState):
    """Minimum observed scalar."""

    reductions = {"min": "min"}

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"min": torch.as_tensor(inputs["values"]).amin()}


@register_metric_state(["maximum", "max"])
class MaximumState(MetricState):
    """Maximum observed scalar."""

    reductions = {"max": "max"}

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"max": torch.as_tensor(inputs["values"]).amax()}


@register_metric_state("moments")
class MomentsState(MetricState):
    """Population mean, variance and standard deviation over scalar observations."""

    reductions = {"moments": "collect"}
    outputs = ("mean", "variance", "std", "count")

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        values = torch.as_tensor(inputs["values"], dtype=torch.float64)
        variance, mean = torch.var_mean(values, correction=0)
        count = values.new_tensor(values.numel())
        return {"moments": [torch.stack((count, mean, variance * count))]}

    @staticmethod
    def _merge_summaries(summaries: list[torch.Tensor]) -> torch.Tensor:
        # Center at the first mean to preserve small differences at large offsets.
        counts, means, squares = torch.stack(summaries).unbind(1)
        count = counts.sum()
        offsets = means - means[0]
        shift = (counts * offsets).sum() / count
        total = (squares + counts * (offsets - shift).square()).sum()
        return torch.stack((count, means[0] + shift, total))

    def _combine(self, values: dict[str, Any]) -> None:
        summary = values["moments"][0]
        if self.values:
            previous = self.values["moments"][0].to(summary.device)
            summary = self._merge_summaries([previous, summary])
        self.values["moments"] = [summary]

    def contributions(self) -> dict[str, Any]:
        """Transfer a single fixed-size summary per nonempty rank."""
        return {"moments": [self.values["moments"][0].cpu()]} if self.values else {}

    def finalize(self, values: dict[str, Any]) -> dict[str, Any]:
        count, mean, total = self._merge_summaries(values["moments"])
        variance = total / count
        return {"mean": mean, "variance": variance, "std": variance.sqrt(), "count": count.long()}


@register_metric_state("histogram")
class HistogramState(MetricState):
    """Count observations in fixed bins, including the rightmost edge."""

    reductions = {"histogram": "sum"}

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        if "edges" in self.config:
            self.edges = torch.tensor(self.config["edges"], dtype=torch.float64)
        else:
            self.edges = torch.linspace(
                self.config.get("min", 0), self.config.get("max", 1),
                steps=self.config.get("bins", 10) + 1, dtype=torch.float64,
            )
        if self.edges.ndim != 1 or len(self.edges) < 2 or not (self.edges.diff() > 0).all():
            raise ValueError("Histogram edges must be strictly increasing")

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        values = torch.as_tensor(inputs["values"], dtype=torch.float64).flatten()
        edges = self.edges.to(values.device)
        valid = (values >= edges[0]) & (values <= edges[-1])
        indices = torch.bucketize(values, edges[1:-1], right=True)
        counts = indices.new_zeros(len(edges) - 1)
        return {"histogram": counts.scatter_add_(0, indices, valid.long())}


@register_metric_state(["concatenation", "concat"])
class ConcatenationState(MetricState):
    """Concatenate tensors along their leading dimension."""

    reductions = {"values": "cat"}

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"values": torch.as_tensor(inputs["values"])}


@register_metric_state(["collection", "collect"])
class CollectionState(MetricState):
    """Collect small lists of records with detached tensor leaves."""

    reductions = {"values": "collect"}

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return {"values": list(inputs["values"])}
