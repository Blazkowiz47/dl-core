"""Callback that persists scalar metrics as per-metric JSONL streams."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import re
from typing import Any

import torch

from dl_core.core.base_callback import Callback
from dl_core.core.config_metadata import config_field
from dl_core.core.registry import register_callback
from dl_core.execution.monitoring import MetricResult


def _extract_scalars(logs: dict[str, Any] | None) -> dict[str, float]:
    """Extract scalar metrics from a callback log payload."""
    if not logs:
        return {}

    scalars: dict[str, float] = {}
    for key, value in logs.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            scalars[key] = float(value)
            continue
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            scalars[key] = float(value.item())
            continue
        if hasattr(value, "item") and callable(value.item):
            try:
                scalars[key] = float(value.item())
            except Exception:
                continue
    return scalars


def _sanitize_metric_filename(metric_name: str) -> str:
    """Convert a metric name into a stable JSONL filename."""
    sanitized = re.sub(r"[^0-9A-Za-z._-]+", "_", metric_name).strip("._-")
    return sanitized or "metric"


@register_callback("local_metric_tracker")
class LocalMetricTrackerCallback(Callback):
    """Append scalar metric values to per-metric JSONL files under run artifacts."""

    CONFIG_FIELDS = Callback.CONFIG_FIELDS + [
        config_field(
            "log_frequency",
            "int",
            "Persist metrics every N epochs, iteration windows, or RL events.",
            default=1,
        )
    ]

    def __init__(self, log_frequency: int = 1, **kwargs: Any) -> None:
        """
        Initialize the local metric tracker callback.

        Args:
            log_frequency: Persist metrics every N epochs
            **kwargs: Additional callback parameters
        """
        super().__init__(log_frequency=log_frequency, **kwargs)
        self.log_frequency = log_frequency
        self._snapshot_ids: dict[str, int | None] = {}
        self._opaque_ids: dict[str, set[str]] = {}

    def on_snapshot(
        self,
        split: str,
        index: int,
        evaluation_id: str | int,
        results: Mapping[str, MetricResult],
    ) -> None:
        """Write valid finalized values once, independently of reporting windows."""
        previous = self._snapshot_ids.get(split)
        if isinstance(evaluation_id, str):
            if evaluation_id in self._opaque_ids.get(split, ()):
                return
        elif previous is not None and evaluation_id <= previous:
            return
        self._append_scalars(
            index,
            {key.removeprefix(f"{split}/"): result.value for key, result in results.items()},
            phase=split,
            index_name=getattr(self.trainer, "PROGRESS_UNIT", "iteration"),
        )
        if isinstance(evaluation_id, str):
            self._opaque_ids.setdefault(split, set()).add(evaluation_id)
            self._snapshot_ids.setdefault(split, None)
        else:
            self._snapshot_ids[split] = evaluation_id

    def get_state(self) -> dict[str, Any] | None:
        """Keep published split identities across recovery."""
        if not self._snapshot_ids:
            return None
        return {
            "snapshot_ids": dict(self._snapshot_ids),
            "opaque_ids": {split: sorted(ids) for split, ids in self._opaque_ids.items()},
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore monotonic counters and every published opaque ID per split."""
        self._opaque_ids = {
            split: set(ids) for split, ids in state.get("opaque_ids", {}).items()
        }
        self._snapshot_ids.clear()
        for split, previous in state.get("snapshot_ids", {}).items():
            if isinstance(previous, str):
                # Older snapshots retained only the latest ID of either kind.
                self._opaque_ids.setdefault(split, set()).add(previous)
                previous = None
            self._snapshot_ids[split] = previous

    def _append_scalars(
        self,
        index: int,
        logs: dict[str, Any] | None,
        *,
        phase: str | None = None,
        index_name: str = "epoch",
        step: int | None = None,
    ) -> None:
        """Append scalar metrics to per-metric JSONL files."""
        if not self.enabled:
            return
        if not self.is_main_process():
            return
        if index % self.log_frequency != 0:
            return

        scalars = _extract_scalars(logs)
        if phase is None:
            scalars = {
                key: value
                for key, value in scalars.items()
                if not key.startswith(("train/", "validation/", "test/"))
            }
        else:
            scalars = {
                f"{phase}/{key}": value
                for key, value in scalars.items()
            }

        for metric_name, value in scalars.items():
            payload = {
                "metric": metric_name,
                "step": index if step is None else step,
                index_name: index,
                "value": value,
            }
            filename = f"{_sanitize_metric_filename(metric_name)}.jsonl"
            self.trainer.artifact_manager.append_final_jsonl(
                Path("metrics") / "series" / filename,
                payload,
            )

    def on_train_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Append train metrics at the end of a train epoch."""
        super().on_train_end(epoch, logs)
        if "train" not in self._snapshot_ids:
            self._append_scalars(epoch, logs, phase="train")

    def on_validation_end(
        self,
        epoch: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Append validation metrics at the end of a validation epoch."""
        super().on_validation_end(epoch, logs)
        if "validation" not in self._snapshot_ids:
            self._append_scalars(epoch, logs, phase="validation")

    def on_test_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Append test metrics at the end of a test epoch."""
        super().on_test_end(epoch, logs)
        if "test" not in self._snapshot_ids:
            self._append_scalars(epoch, logs, phase="test")

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Append non-phase epoch metrics after train/validation/test complete."""
        super().on_epoch_end(epoch, logs)
        self._append_scalars(
            epoch,
            logs,
            phase=None,
            index_name=("iteration" if logs and "iteration" in logs else "epoch"),
        )

    def on_episode_end(
        self,
        episode: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        if not self.is_main_process():
            return
        if logs and logs.get("phase") == "evaluation":
            return
        step = int(logs.get("global_step", episode)) if logs else episode
        self._append_scalars(
            episode,
            logs,
            index_name="episode",
            step=step,
        )

    def on_update_end(
        self,
        update: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        if not self.is_main_process():
            return
        step = int(logs.get("global_step", update)) if logs else update
        self._append_scalars(update, logs, index_name="update", step=step)

    def on_evaluation_end(
        self,
        step: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        if not self.is_main_process():
            return
        self._append_scalars(
            step,
            logs,
            index_name="global_step",
            step=step,
        )
