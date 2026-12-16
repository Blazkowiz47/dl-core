"""Finalized scalar observations and independent metric monitoring policies."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any


class MetricStatus(str, Enum):
    """Outcome of computing a single metric output."""

    VALID = "VALID"
    UNDEFINED = "UNDEFINED"
    SKIPPED = "SKIPPED"
    NON_FINITE = "NON_FINITE"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class MetricResult:
    """Immutable scalar outcome shared by all consumers of an evaluation."""

    value: float | None = None
    status: MetricStatus = MetricStatus.VALID
    count: int | None = None
    reason: str | None = None
    evaluation_id: str | int | None = None

    def __post_init__(self) -> None:
        if self.count is not None and (type(self.count) is not int or self.count < 0):
            raise ValueError("Metric count must be a non-negative integer")
        status = MetricStatus(self.status)
        value = self.value
        if status == MetricStatus.VALID:
            if value is None:
                status = MetricStatus.UNDEFINED
            else:
                if isinstance(value, (str, bytes)):
                    raise TypeError("A metric value must be a numeric scalar")
                value = float(value)
                if not math.isfinite(value):
                    status = MetricStatus.NON_FINITE
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "value", value if status == MetricStatus.VALID else None)
        if self.reason is None and status != MetricStatus.VALID:
            reason = {
                MetricStatus.UNDEFINED: "Metric is undefined for these observations",
                MetricStatus.NON_FINITE: "Metric returned a non-finite value",
                MetricStatus.SKIPPED: "Metric was skipped",
                MetricStatus.ERROR: "Metric computation failed",
            }
            object.__setattr__(self, "reason", reason[status])

    @classmethod
    def wrap(
        cls, value: Any, *, evaluation_id: str | int, count: int | None = None
    ) -> MetricResult:
        """Attach identity and a default count without discarding explicit status."""
        if not isinstance(value, cls):
            return cls(value=value, count=count, evaluation_id=evaluation_id)
        if value.evaluation_id not in (None, evaluation_id):
            raise ValueError("Metric result belongs to a different evaluation")
        if value.evaluation_id is not None and (value.count is not None or count is None):
            return value
        return replace(
            value,
            evaluation_id=evaluation_id,
            count=count if value.count is None else value.count,
        )


def resolve_metric_key(logs: Mapping[str, Any], requested_key: str) -> str | None:
    """Resolve an exact key or a unique alias differing only in separators or case."""
    if requested_key in logs:
        return requested_key
    target = "".join(char for char in requested_key.casefold() if char.isalnum())
    matches = [
        key for key in logs
        if "".join(char for char in key.casefold() if char.isalnum()) == target
    ]
    return matches[0] if len(matches) == 1 else None


class MetricMonitor:
    """Track one metric independently for one callback or scheduler.

    Integer evaluation IDs are monotonic counters. String IDs are opaque.
    Smoothing is the weight of the newest observation in an exponential mean.
    Only valid observations after warmup can reset or consume patience.
    """

    def __init__(
        self,
        monitor: str,
        mode: str = "min",
        *,
        min_delta: float = 0.0,
        relative_delta: float = 0.0,
        smoothing: float | None = None,
        min_observations: int = 1,
        min_count: int = 1,
        invalid_limit: int | None = None,
    ) -> None:
        if not isinstance(monitor, str) or not monitor.strip():
            raise ValueError("A non-empty monitor key is required")
        if mode not in ("min", "max"):
            raise ValueError("Mode must be 'min' or 'max'")
        for name, delta in (("min_delta", min_delta), ("relative_delta", relative_delta)):
            if type(delta) not in (float, int) or not math.isfinite(delta) or delta < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if smoothing is not None and (
            type(smoothing) not in (float, int) or not 0 < smoothing <= 1
        ):
            raise ValueError("smoothing must be in (0, 1]")
        for name, value in (
            ("min_observations", min_observations),
            ("min_count", min_count),
            ("invalid_limit", invalid_limit if invalid_limit is not None else 1),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.monitor = monitor
        self.mode = mode
        self.min_delta = min_delta
        self.relative_delta = relative_delta
        self.smoothing = smoothing
        self.min_observations = min_observations
        self.min_count = min_count
        self.invalid_limit = invalid_limit
        self.split = next(
            (name for name in ("train", "validation", "test")
             if monitor.casefold().startswith((f"{name}/", f"{name}_", f"{name}."))),
            "validation",
        )
        self.best_value: float | None = None
        self.reference: float | None = None
        self.smoothed_value: float | None = None
        self.observations = 0
        self.wait = 0
        self.invalid_streak = 0
        self.improved = False
        self.last_id: int | None = None
        self._seen_ids: set[str] = set()

    @property
    def failed(self) -> bool:
        """Whether the stream has reached its consecutive invalid limit."""
        return self.invalid_limit is not None and self.invalid_streak >= self.invalid_limit

    def update(
        self, evaluation_id: str | int, results: Mapping[str, MetricResult | float]
    ) -> float | None:
        """Consume one snapshot and return a fresh eligible value, if any."""
        self.improved = False
        if isinstance(evaluation_id, str):
            if evaluation_id in self._seen_ids:
                return None
        elif type(evaluation_id) is int:
            if self.last_id is not None and evaluation_id <= self.last_id:
                return None
        else:
            raise TypeError("evaluation_id must be an integer or string")

        key = resolve_metric_key(results, self.monitor)
        if key is None:
            key = resolve_metric_key(results, f"{self.split}/{self.monitor}")
        result = MetricResult.wrap(
            results[key] if key is not None else None, evaluation_id=evaluation_id
        )
        if result.status == MetricStatus.ERROR:
            raise RuntimeError(f"Metric {self.monitor} failed: {result.reason}")
        if isinstance(evaluation_id, str):
            self._seen_ids.add(evaluation_id)
        else:
            self.last_id = evaluation_id

        count = result.count if result.count is not None else 1
        if result.value is None or count < self.min_count:
            self.invalid_streak += 1
            return None
        self.invalid_streak = 0
        self.observations += 1
        value = result.value
        if self.smoothing is not None and self.smoothed_value is not None:
            value = self.smoothing * value + (1 - self.smoothing) * self.smoothed_value
        self.smoothed_value = value
        if self.observations < self.min_observations:
            return None

        sign = 1 if self.mode == "max" else -1
        if self.best_value is None or sign * (value - self.best_value) > 0:
            self.best_value = value
        ref = self.reference
        delta = max(self.min_delta, abs(ref or 0) * self.relative_delta)
        if ref is None or sign * value > sign * ref + delta:
            self.reference = value
            self.improved = True
            self.wait = 0
        else:
            self.wait += 1
        return value

    def state_dict(self) -> dict[str, Any]:
        """Return detached, JSON-compatible monitor state for recovery."""
        return {
            "monitor": self.monitor,
            "mode": self.mode,
            "best_value": self.best_value,
            "reference": self.reference,
            "smoothed_value": self.smoothed_value,
            "observations": self.observations,
            "wait": self.wait,
            "invalid_streak": self.invalid_streak,
            "last_id": self.last_id,
            "seen_ids": sorted(self._seen_ids),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore this metric's comparison and duplicate detection history."""
        if state["monitor"] != self.monitor or state["mode"] != self.mode:
            raise ValueError(f"Incompatible monitor state for {self.monitor}")
        self.best_value = state["best_value"]
        self.reference = state["reference"]
        self.smoothed_value = state["smoothed_value"]
        self.observations = state["observations"]
        self.wait = state["wait"]
        self.invalid_streak = state["invalid_streak"]
        self.last_id = state["last_id"]
        self._seen_ids = set(state["seen_ids"])
        self.improved = False
