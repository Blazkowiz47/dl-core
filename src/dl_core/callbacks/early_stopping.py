"""Early stopping callback for stopping training based on monitored metrics."""

from collections.abc import Mapping
from typing import Any, Dict, List, Optional

from dl_core.core.base_callback import Callback, MONITOR_FIELDS
from dl_core.core.config_metadata import config_field
from dl_core.core.registry import register_callback
from dl_core.execution.monitoring import MetricMonitor, MetricResult


@register_callback("early_stopping")
class EarlyStoppingCallback(Callback):
    """
    Callback for early stopping based on monitored metrics.

    Supports both single-metric and multi-metric monitoring with optional target values.
    Can stop when ANY metric reaches target or when ALL metrics reach targets.

    Single metric format (backward compatible):
        callbacks:
          early_stopping:
            monitor: validation/[global] eer
            mode: min
            patience: 10
            target_value: 0.0
            target_mode: less_equal

    Multi-metric format:
        callbacks:
          early_stopping:
            stop_condition: any  # or "all"
            patience: 10
            metrics:
              - monitor: validation/[global] eer
                mode: min
                target_value: 0.0
                target_mode: less_equal
              - monitor: validation/[global] apcer
                mode: min
                target_value: 0.01
    """

    requires_all_ranks = True
    CONFIG_FIELDS = Callback.CONFIG_FIELDS + MONITOR_FIELDS + [
        config_field(
            "monitor",
            "str | None",
            "Single monitored metric for the simple early-stopping form.",
            default=None,
        ),
        config_field(
            "mode",
            "str | None",
            "Optimization direction for the single monitored metric.",
            default=None,
        ),
        config_field(
            "patience",
            "int",
            "Number of reporting checks without improvement to tolerate.",
            default=10,
        ),
        config_field(
            "target_value",
            "float | None",
            "Optional threshold that can stop training immediately.",
            default=None,
        ),
        config_field(
            "target_mode",
            "str",
            "Comparison operator used with target_value.",
            default="less_equal",
        ),
        config_field(
            "metrics",
            "list[dict] | None",
            "Multi-metric early-stopping configuration entries.",
            default=None,
        ),
        config_field(
            "stop_condition",
            "str",
            "Use 'any' or 'all' when multiple metrics are configured.",
            default="any",
        ),
    ]

    def __init__(
        self,
        monitor: Optional[str] = None,
        mode: Optional[str] = None,
        patience: int = 10,
        target_value: Optional[float] = None,
        target_mode: str = "less_equal",
        metrics: Optional[List[Dict[str, Any]]] = None,
        stop_condition: str = "any",
        enabled: bool = True,
        min_delta: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """
        Initialize early stopping callback.

        Args:
            monitor: Single metric to monitor (backward compatible)
            mode: 'min' or 'max' for single metric
            patience: Number of reporting checks with no improvement to wait
            target_value: Target value for single metric
            target_mode: How to compare target ('exact', 'less_than', 'greater_than', 'less_equal', 'greater_equal')
            metrics: List of metric configs for multi-metric monitoring
            stop_condition: 'any' or 'all' - when to trigger stopping for multi-metric
            enabled: Whether callback is enabled
            min_delta: Minimum change to qualify as improvement
            **kwargs: Additional parameters
        """
        super().__init__(**kwargs)
        self.patience = patience
        self.stop_condition = stop_condition
        self.enabled = enabled
        self.min_delta = min_delta
        self.stopped_epoch = None

        # Convert single metric to list format
        if metrics is None:
            if monitor is None:
                raise ValueError("Either 'monitor' or 'metrics' must be provided")
            metrics = [
                {
                    "monitor": monitor,
                    "mode": mode or "min",
                    "target_value": target_value,
                    "target_mode": target_mode,
                }
            ]

        if not metrics or stop_condition not in ("any", "all"):
            raise ValueError("Early stopping requires metrics and stop_condition 'any' or 'all'")
        if type(patience) is not int or patience < 0:
            raise ValueError("patience must be a non-negative integer")
        self.metrics_config = metrics
        self.monitors: dict[str, MetricMonitor] = {}
        self.stop_reason: str | None = None
        self._ready: dict[str, str] = {}
        defaults = {**kwargs, "min_delta": min_delta}
        for metric in metrics:
            key = metric["monitor"]
            if key in self.monitors:
                raise ValueError(f"Duplicate early stopping monitor {key!r}")
            options = {**defaults, **metric}
            self.monitors[key] = MetricMonitor(
                key,
                metric.get("mode", "min"),
                **{field["name"]: options[field["name"]] for field in MONITOR_FIELDS
                   if field["name"] in options},
            )

    @property
    def metric_states(self) -> dict[str, dict[str, Any]]:
        """Return an independent copy of each monitor and its target state."""
        states = {}
        for metric in self.metrics_config:
            key = metric["monitor"]
            states[key] = {
                **self.monitors[key].state_dict(),
                "target_value": metric.get("target_value"),
                "target_mode": metric.get("target_mode", "less_equal"),
                "target_reached": self._ready.get(key) == "target_reached",
            }
        return states

    def _check_target_reached(
        self, current_value: float, target_value: float, target_mode: str
    ) -> bool:
        """Check if current value meets the target condition."""
        if target_mode == "exact":
            return current_value == target_value
        elif target_mode == "less_than":
            return current_value < target_value
        elif target_mode == "greater_than":
            return current_value > target_value
        elif target_mode == "less_equal":
            return current_value <= target_value
        elif target_mode == "greater_equal":
            return current_value >= target_value
        else:
            raise ValueError(f"Unknown target_mode: {target_mode}")

    def on_snapshot(
        self,
        split: str,
        index: int,
        evaluation_id: str | int,
        results: Mapping[str, MetricResult],
    ) -> None:
        """Advance only monitors bound to this finalized split."""
        self.use_snapshots = True
        if self.enabled:
            self._observe(split, index, evaluation_id, results)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Support legacy reporting hooks when the trainer has no snapshots."""
        if not self.use_snapshots and self.enabled and logs and self.is_main_process():
            self._observe(None, epoch, epoch, logs)

    def _observe(
        self,
        split: str | None,
        index: int,
        evaluation_id: str | int,
        results: Mapping[str, Any],
    ) -> None:
        reason = None
        fresh = False
        for metric in self.metrics_config:
            key = metric["monitor"]
            monitor = self.monitors[key]
            if split is not None and monitor.split != split:
                continue
            if split is None and self.resolve_log_key(results, key) is None:
                continue
            previous_invalid = monitor.invalid_streak
            value = monitor.update(evaluation_id, results)
            if monitor.failed:
                reason = "monitoring_failure"
            if value is None:
                if monitor.invalid_streak <= previous_invalid:
                    continue
                self._ready.pop(key, None)
                if split is not None:
                    continue
                # Standalone legacy epoch callbacks historically counted NaNs.
                monitor.wait += 1
            fresh = True
            self._ready.pop(key, None)
            target = metric.get("target_value")
            if value is not None and target is not None and self._check_target_reached(
                value, target, metric.get("target_mode", "less_equal")
            ):
                self._ready[key] = "target_reached"
            elif monitor.wait > 0 and monitor.wait >= self.patience:
                self._ready[key] = "convergence"

        if reason is None and fresh and self._ready and (
            self.stop_condition == "any" or len(self._ready) == len(self.monitors)
        ):
            reason = "target_reached" if "target_reached" in self._ready.values() else "convergence"
        if reason is not None:
            self.stopped_epoch = index
            self.stop_reason = reason
            self.trainer.stop_training = True
            if getattr(self.trainer, "stop_reason", None) != "monitoring_failure":
                self.trainer.stop_reason = reason

    def get_state(self) -> dict[str, Any]:
        """Serialize per-key progress independently of callback ordering."""
        return {
            "metric_states": self.metric_states,
            "stopped_epoch": self.stopped_epoch,
            "stop_reason": self.stop_reason,
            "ready": dict(self._ready),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore keyed monitor history, including legacy epoch checkpoints."""
        states = state["metric_states"]
        if states.keys() != self.monitors.keys():
            raise ValueError("Early stopping monitor keys do not match")
        for key, saved in states.items():
            monitor = self.monitors[key]
            if "reference" in saved:
                monitor.load_state_dict(saved)
            else:
                monitor.best_value = monitor.reference = saved["best_value"]
                monitor.wait = saved["wait"]
        self.stopped_epoch = state.get("stopped_epoch")
        self.stop_reason = state.get("stop_reason")
        self._ready = dict(state.get("ready", {}))
