"""Checkpoint callback for saving model checkpoints based on monitored metrics."""

import math
from collections.abc import Mapping
from typing import Any, Dict, Optional

from dl_core.core.base_callback import Callback, MONITOR_FIELDS
from dl_core.core.config_metadata import config_field
from dl_core.core.registry import register_callback
from dl_core.execution.monitoring import MetricMonitor, MetricResult


@register_callback("checkpoint")
class CheckpointCallback(Callback):
    """
    Callback for saving model checkpoints based on monitored metrics.

    Saves checkpoints when the monitored metric improves and maintains
    a history of the best models.

    Config format (in callbacks list):
        callbacks:
          - name: checkpoint
            params:
              monitor: eer          # Metric to monitor
              mode: min             # 'min' or 'max'
            save_best_only: true  # Only save when metric improves
    """

    requires_all_ranks = True
    CONFIG_FIELDS = Callback.CONFIG_FIELDS + MONITOR_FIELDS + [
        config_field(
            "monitor",
            "str",
            "Metric key used to decide when checkpoints improve.",
            default="eer",
        ),
        config_field(
            "mode",
            "str",
            "Use 'min' when lower is better and 'max' when higher is better.",
            default="min",
        ),
        config_field(
            "save_best_only",
            "bool",
            "Only save improvements when using legacy epoch checkpoint hooks.",
            default=False,
        ),
    ]

    def __init__(
        self,
        monitor: str = "eer",
        mode: str = "min",
        save_best_only: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Initialize checkpoint callback.

        Args:
            monitor: Metric to monitor for checkpoint saving
            mode: 'min' if lower is better, 'max' if higher is better
            save_best_only: Only save when metric improves
            **kwargs: Additional parameters
        """
        super().__init__(**kwargs)
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.best_value = None
        self.best_epoch = None

        self.metric_monitor = MetricMonitor(
            monitor,
            mode,
            **{field["name"]: kwargs[field["name"]] for field in MONITOR_FIELDS
               if field["name"] in kwargs},
        )

    def on_snapshot(
        self,
        split: str,
        index: int,
        evaluation_id: str | int,
        results: Mapping[str, MetricResult],
    ) -> None:
        """Save the evaluated weights immediately on a qualifying improvement."""
        self.use_snapshots = True
        monitor = self.metric_monitor
        if not self.enabled or monitor.split != split:
            return
        value = monitor.update(evaluation_id, results)
        if monitor.failed:
            self.trainer.stop_training = True
            self.trainer.stop_reason = "monitoring_failure"
        if value is not None and monitor.improved:
            self.best_value = value
            self.best_epoch = index
            self.trainer.save_selected_weights(index, self.callback_id)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Check if current metrics warrant saving a checkpoint."""
        if self.use_snapshots or not self.enabled:
            return
        super().on_epoch_end(epoch, logs)
        unit = "iteration" if logs and "iteration" in logs else "epoch"

        if not logs:
            # Save anyway if not monitoring specific metric
            if not self.save_best_only:
                self.trainer.save_checkpoint(epoch)
            return

        resolved_monitor = self.resolve_log_key(logs, self.monitor)
        if resolved_monitor is None:
            if not self.save_best_only:
                self.trainer.save_checkpoint(epoch)
            return

        current_value = float(logs[resolved_monitor])
        if not math.isfinite(current_value):
            self.logger.warning(
                f"Skipping non-finite checkpoint metric {self.monitor}: "
                f"{current_value}"
            )
            if not self.save_best_only:
                self.trainer.save_checkpoint(epoch)
            return

        # Determine if this is a better value
        is_better = False
        if self.best_value is None:
            is_better = True
        elif self.mode == "min":
            is_better = current_value < self.best_value
        else:  # mode == "max"
            is_better = current_value > self.best_value

        if is_better:
            self.best_value = current_value
            self.best_epoch = epoch

            direction = "lower" if self.mode == "min" else "higher"
            self.logger.info(
                f"New best {self.monitor}: {current_value:.4f} "
                f"({direction} is better) at {unit} {epoch}"
            )

            # Trigger checkpoint save in trainer
            self.trainer.save_checkpoint(epoch)
            self.trainer.save_checkpoint(epoch, filename="best.pth")

        elif not self.save_best_only:
            # Save checkpoint even if not best
            self.trainer.save_checkpoint(epoch)

    def get_state(self) -> dict[str, Any]:
        """Return best-checkpoint state for exact resume."""

        return {
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "monitor": self.metric_monitor.state_dict(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore best-checkpoint state from a checkpoint."""

        self.best_value = state.get("best_value")
        self.best_epoch = state.get("best_epoch")
        if "monitor" in state:
            self.metric_monitor.load_state_dict(state["monitor"])
        else:
            self.metric_monitor.best_value = self.metric_monitor.reference = self.best_value
