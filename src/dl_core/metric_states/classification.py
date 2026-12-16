"""Sufficient classification statistics and aligned exact ROC observations."""

from typing import Any

import torch

from dl_core.core.registry import register_metric_state
from .base import MetricState, state_outputs


@register_metric_state("classification")
class ClassificationState(MetricState):
    """Accumulate true-by-predicted counts without keeping model outputs."""

    bindings = {"predictions": "shared.predictions", "labels": "shared.labels"}
    reductions = {"matrix": "sum", "invalid": "sum", "bad_index": "sum"}
    outputs = ("matrix",)

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        preds = inputs["predictions"]
        labels = inputs["labels"].to(device=preds.device)
        if preds.ndim not in (1, 2) or labels.ndim != 1 or len(preds) != len(labels):
            raise ValueError("Expected [N] or [N,C] predictions and [N] labels")
        classes = self.config.get("num_classes") or (preds.shape[1] if preds.ndim == 2 else 2)
        if preds.ndim == 2:
            if preds.shape[1] != classes:
                raise ValueError(f"Expected {classes} classes, got {preds.shape[1]}")
            indices = preds.argmax(dim=1)
        elif torch.is_floating_point(preds):
            indices = (preds >= 0.5).long()
        else:
            indices = preds.long()
        counts = torch.zeros(classes, classes, dtype=torch.long, device=preds.device)
        bad = (labels < 0) | (labels >= classes) | (labels != labels.long())
        if preds.ndim == 1 and not torch.is_floating_point(preds):
            bad |= (indices < 0) | (indices >= classes)
        # Avoid a device-side index assertion before all ranks can report errors.
        cells = labels.long() * classes + indices
        cells.masked_fill_(bad, 0)
        counts.view(-1).scatter_add_(0, cells, torch.ones_like(cells))
        return {
            "matrix": counts,
            "invalid": (~torch.isfinite(preds)).sum(),
            "bad_index": bad.sum(),
        }

    def finalize(self, values: dict[str, Any]) -> dict[str, Any]:
        if values["bad_index"]:
            raise ValueError("Classification requires valid class indices")
        matrix = values["matrix"]
        if values["invalid"]:
            matrix = matrix.float().fill_(torch.nan)
        return {"matrix": matrix}

    @state_outputs("tp", "fp", "fn")
    def per_class(self, values: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Compute shared one-vs-rest counts."""
        matrix = values["matrix"]
        tp = matrix.diagonal()
        return {"tp": tp, "fp": matrix.sum(0) - tp, "fn": matrix.sum(1) - tp}


@register_metric_state("roc")
class ROCState(MetricState):
    """Gather aligned scores and labels only when exact AUROC is requested."""

    bindings = {"scores": "shared.scores", "labels": "shared.labels"}
    reductions = {"scores": "cat", "labels": "cat"}

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        scores, labels = inputs["scores"], inputs["labels"]
        if scores.ndim not in (1, 2) or labels.ndim != 1 or len(scores) != len(labels):
            raise ValueError("Expected [N] or [N,C] scores and [N] labels")
        classes = scores.shape[1] if scores.ndim == 2 and scores.shape[1] > 1 else 2
        if self.config.get("num_classes", classes) != classes:
            raise ValueError(f"Unexpected class count for AUROC scores: {classes}")
        if scores.ndim == 2 and scores.shape[1] <= 2:
            scores = scores[:, -1].masked_fill(~torch.isfinite(scores).all(1), torch.nan)
        return {"scores": scores, "labels": labels}


@register_metric_state("roc_histogram")
class ROCHistogramState(MetricState):
    """Accumulate positive and negative counts in fixed probability bins."""

    bindings = {"scores": "shared.probabilities", "labels": "shared.labels"}
    reductions = {"histogram": "sum", "invalid": "sum", "bad_input": "sum"}
    outputs = ("histogram",)

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.bins = self.config.get("bins", 100)
        if type(self.bins) is not int or self.bins < 2 or self.config.get("num_classes", 2) != 2:
            raise ValueError("Histogram AUROC requires binary scores and at least two bins")

    def accumulate(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        scores = inputs["scores"]
        labels = inputs["labels"].to(scores.device)
        if scores.ndim == 2 and scores.shape[1] in (1, 2):
            scores = scores[:, -1].masked_fill(~torch.isfinite(scores).all(1), torch.nan)
        if scores.ndim != 1 or labels.shape != scores.shape:
            raise ValueError("Histogram AUROC requires binary probabilities and aligned labels")
        invalid = ~torch.isfinite(scores)
        bad = ((scores < 0) | (scores > 1)) & ~invalid
        bad |= (labels != 0) & (labels != 1)
        bins = (scores * self.bins).long().clamp(0, self.bins - 1)
        cells = bins + (labels == 1).long() * self.bins
        histogram = cells.new_zeros(2, self.bins)
        histogram.view(-1).scatter_add_(0, cells, torch.ones_like(cells))
        return {"histogram": histogram, "invalid": invalid.sum(), "bad_input": bad.sum()}

    def finalize(self, values: dict[str, Any]) -> dict[str, Any]:
        if values["bad_input"]:
            raise ValueError("Histogram AUROC requires probabilities in [0, 1] and binary labels")
        histogram = values["histogram"]
        if values["invalid"]:
            histogram = histogram.float().fill_(torch.nan)
        return {"histogram": histogram}
