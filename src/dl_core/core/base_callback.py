"""
Base callback interface for training hooks.

This module provides the abstract base class for implementing training callbacks
that can be plugged into the training loop for extensibility.
"""

import logging
from abc import ABC
from collections.abc import Mapping
from typing import Any, Dict, Literal, Optional, TYPE_CHECKING

import torch
import torch.distributed as dist

from dl_core.core.config_metadata import config_field
from dl_core.execution.context import current_context, execution_scope
from dl_core.execution.monitoring import MetricResult, MetricStatus, resolve_metric_key

if TYPE_CHECKING:
    from dl_core.core.base_trainer import EpochTrainer
    from dl_core.core.iteration_trainer import IterationTrainer
    from dl_core.core.rl_trainer import RLTrainer

    Trainer = EpochTrainer | IterationTrainer | RLTrainer
else:
    Trainer = Any


MONITOR_FIELDS = [
    config_field("min_delta", "float", "Minimum absolute improvement.", default=0.0),
    config_field("relative_delta", "float", "Minimum improvement as a fraction of the reference magnitude.", default=0.0),
    config_field("min_count", "int", "Minimum sample count in a single observation.", default=1),
    config_field("min_observations", "int", "Number of valid observations required before comparison.", default=1),
    config_field("smoothing", "float | None", "Exponential mean weight of the newest value.", default=None),
    config_field("invalid_limit", "int | None", "Stop after this many consecutive invalid observations.", default=None),
]


class Callback(ABC):
    """
    Abstract base class for training callbacks.

    Callbacks provide hooks into the training loop for extensible functionality
    without modifying the core trainer code.
    """

    scope = "all_ranks"
    requires_all_ranks = False
    required_hooks: frozenset[str] = frozenset()
    use_snapshots = False
    CONFIG_FIELDS = [
        config_field(
            "enabled",
            "bool",
            "Enable or disable this callback without removing it from config.",
            default=True,
        ),
        config_field(
            "scope", "str", "Run on all_ranks, main_rank or per_rank.", default="all_ranks"
        ),
        config_field(
            "frequency", "int | dict | list | None",
            "Optional schedule for on_scheduled, independent of lifecycle hooks.",
            default=None,
        ),
    ]

    def __init__(self, **kwargs: Any) -> None:
        """
        Initialize callback.

        Args:
            **kwargs: Callback-specific parameters
        """
        self.params = kwargs
        self.enabled = kwargs.get("enabled", True)
        self.configure(
            callback_id=kwargs.get("callback_id", type(self).__name__),
            scope=kwargs.get("scope"),
            frequency=kwargs.get("frequency"),
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.trainer: Trainer

    def configure(
        self, callback_id: str, scope: str | None = None, frequency: Any = None
    ) -> None:
        """Bind the stable instance name and framework dispatch options."""
        if scope is None:
            scope = self.scope
        if scope not in ("all_ranks", "main_rank", "per_rank"):
            raise ValueError(f"Unknown callback scope {scope!r}")
        if self.requires_all_ranks and scope != "all_ranks":
            raise ValueError(f"{callback_id} requires scope all_ranks")
        self.callback_id = callback_id
        self.scope = scope
        self.frequency = frequency

    def set_trainer(self, trainer: Trainer) -> None:
        """
        Set reference to the trainer instance.

        Args:
            trainer: The trainer instance using this callback
        """
        self.trainer = trainer

    def is_main_process(self) -> bool:
        """
        Check if current process is the main process (rank 0).

        For multi-GPU training, only the main process should perform certain operations
        like logging to an external tracker, saving artifacts, or printing
        detailed logs.

        Returns:
            True if main process or single GPU, False otherwise
        """
        if getattr(self.trainer, "accelerator", None) is None:
            return True
        return self.trainer.accelerator.is_main_process()

    def gather_metric(self, value: float) -> float:
        """
        Gather and average a metric value across all processes in multi-GPU training.

        **IMPORTANT**: This method is provided for convenience but should generally
        NOT be used in callbacks. Metric synchronization should be handled by
        MetricManagers during their compute() phase to ensure all metrics are
        synchronized consistently at the source.

        Only use this if you need to synchronize custom values that aren't
        part of the regular metric pipeline.

        Args:
            value: Metric value to average (e.g., loss, accuracy)

        Returns:
            Averaged value across all processes, or original value if single GPU

        Example:
            # Only if you have a custom metric not from MetricManager
            avg_custom_value = self.gather_metric(custom_value)
        """
        if not hasattr(self.trainer, "accelerator") or self.trainer.accelerator is None:
            return value

        context = current_context()
        if self.scope != "all_ranks" or (
            context is not None and context.callback_scope in ("main_rank", "per_rank")
        ):
            raise RuntimeError("Collective metric gathering requires scope all_ranks")
        accelerator = self.trainer.accelerator
        if not hasattr(accelerator, "gather_for_metrics"):
            return value

        tensor = torch.tensor(value, dtype=torch.float32)
        averaged = accelerator.gather_for_metrics(tensor)
        return averaged.item()

    @staticmethod
    def resolve_log_key(logs: Mapping[str, Any], requested_key: str) -> str | None:
        """Resolve one requested metric key against available log keys."""

        return resolve_metric_key(logs, requested_key)

    def on_scheduled(self, event: Any) -> None:
        """Run when the callback's independent schedule becomes due."""

    def on_snapshot(
        self,
        split: str,
        index: int,
        evaluation_id: str | int,
        results: Mapping[str, MetricResult],
    ) -> None:
        """Consume finalized results with split-prefixed keys once per evaluation."""

    def on_training_start(self, logs: Optional[Dict[str, Any]] = None) -> None:
        """Run before the first training event."""

    def on_training_end(self, logs: Optional[Dict[str, Any]] = None) -> None:
        """Run at training completion, including failure cleanup."""

    def on_training_finalized(self, logs: Optional[Dict[str, Any]] = None) -> None:
        """Run after cleanup with finalized artifacts and no distributed collectives."""

    def on_train_start(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Run when the training phase begins."""

    def on_train_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Run after a training metric window closes."""

    def on_test_start(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Run before testing."""

    def on_test_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Run after testing with finalized scalar logs."""

    def on_validation_start(
        self, epoch: int, logs: Optional[Dict[str, Any]] = None
    ) -> None:
        """Run before validation."""

    def on_validation_end(
        self, epoch: int, logs: Optional[Dict[str, Any]] = None
    ) -> None:
        """Run after validation with finalized scalar logs."""

    def on_epoch_start(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Run at the beginning of a training epoch."""

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Run after an epoch or a legacy iteration reporting window."""

    def on_iteration_end(
        self,
        iteration: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Reuse the epoch-end policy for an iteration reporting window."""

        self.on_epoch_end(iteration, logs)

    def on_data_cycle_start(
        self,
        cycle: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Run before the cycle's train iterator is created.

        Callbacks run in config order. Prepare prefetched data before a
        dataset_refresh callback; inspect the new loader after it.
        """

    def on_data_cycle_end(
        self,
        cycle: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Run after exhaustion or the training budget ends.

        logs['completed'] distinguishes exhaustion from a partial final cycle.
        Accumulated gradients may still be pending at an exhaustion boundary.
        """

    def on_batch_start(
        self,
        batch: int,
        mode: Literal["train", "validation", "test"],
        batch_data: dict,
        **kwargs: Any,
    ) -> None:
        """Run before each batch. Validation and test hooks are local only."""

    def on_batch_end(
        self,
        batch: int,
        mode: Literal["train", "validation", "test"],
        batch_data: dict,
        **kwargs: Any,
    ) -> None:
        """Run after each batch. Validation and test hooks are local only."""

    def on_checkpoint(self, epoch: int, metrics: Dict[str, Dict[str, float]]) -> None:
        """Run after a checkpoint has been committed."""

    def on_early_stop(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Run when training stops early."""

    def on_episode_start(
        self,
        episode: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Run at the beginning of a reinforcement-learning episode.

        Override this public hook in custom callbacks.
        """
        if not self.is_main_process():
            return
        legacy_hook = getattr(self, "_on_episode_start", None)
        if callable(legacy_hook):
            raise RuntimeError(
                "_on_episode_start() is no longer an extension hook; rename "
                "it to on_episode_start()"
            )

    def on_episode_end(
        self,
        episode: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Run after an RL episode; override this public hook."""
        if not self.is_main_process():
            return
        legacy_hook = getattr(self, "_on_episode_end", None)
        if callable(legacy_hook):
            raise RuntimeError(
                "_on_episode_end() is no longer an extension hook; rename it "
                "to on_episode_end()"
            )

    def on_update_end(
        self,
        update: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Run after an RL update; override this public hook."""
        if not self.is_main_process():
            return
        legacy_hook = getattr(self, "_on_update_end", None)
        if callable(legacy_hook):
            raise RuntimeError(
                "_on_update_end() is no longer an extension hook; rename it "
                "to on_update_end()"
            )

    def on_evaluation_end(
        self,
        step: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Run after an RL evaluation group; override this public hook."""
        if not self.is_main_process():
            return
        legacy_hook = getattr(self, "_on_evaluation_end", None)
        if callable(legacy_hook):
            raise RuntimeError(
                "_on_evaluation_end() is no longer an extension hook; rename "
                "it to on_evaluation_end()"
            )

    def get_state(self) -> dict | None:
        """
        Get callback state for checkpoint saving.

        Override this method in callbacks that need to persist state across
        training sessions (e.g., tracker run IDs, best metric tracking).

        Returns:
            Dictionary of state to save, or None if no state to persist

        Example:
            def get_state(self) -> dict:
                return {
                    "run_id": self.run_id,
                    "best_metric": self.best_metric,
                }
        """
        return None

    def set_state(self, state: dict) -> None:
        """
        Restore callback state from checkpoint.

        Override this method in callbacks that need to persist state across
        training sessions.

        Args:
            state: Dictionary of state to restore (from get_state())

        Example:
            def set_state(self, state: dict) -> None:
                self.run_id = state.get("run_id")
                self.best_metric = state.get("best_metric")
        """
        pass


class CallbackList:
    """
    Container for managing multiple callbacks.

    Provides a unified interface to call all registered callbacks
    at the appropriate hooks.
    """

    def __init__(self, callbacks: Optional[list[Callback]] = None) -> None:
        """
        Initialize callback list.

        Args:
            callbacks: List of callback instances
        """
        self.callbacks: list[Callback] = callbacks or []
        self.trainer: Trainer
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    def set_trainer(self, trainer: Trainer) -> None:
        """
        Set trainer reference for all callbacks.

        Args:
            trainer: The trainer instance
        """
        self.trainer = trainer
        for callback in self.callbacks:
            callback.set_trainer(trainer)

    def append(self, callback: Callback) -> None:
        """
        Add a callback to the list.

        Args:
            callback: Callback instance to add
        """
        self.callbacks.append(callback)
        if hasattr(self, "trainer"):
            callback.set_trainer(self.trainer)

    def __len__(self) -> int:
        """
        Return the number of callbacks in the list.

        Returns:
            Number of callbacks
        """
        return len(self.callbacks)

    def _sync_callback_enabled(self, callback: Callback) -> None:
        """Keep callback enabled state consistent across distributed ranks."""
        if not dist.is_available() or not dist.is_initialized():
            return

        disabled_tensor = torch.tensor(
            0 if callback.enabled else 1,
            dtype=torch.int32,
            device=self.trainer.accelerator.get_device(),
        )
        dist.all_reduce(disabled_tensor, op=dist.ReduceOp.MAX)
        if disabled_tensor.item():
            callback.enabled = False

    def register_schedules(self, manager: Any) -> None:
        """Register independent callback schedules in configuration order."""
        self._scheduled: dict[str, Callback] = {}
        for callback in self.callbacks:
            callback.use_snapshots = True
            if callback.frequency is None or not callback.enabled:
                continue
            name = f"callback:{callback.callback_id}"
            if name in self._scheduled:
                raise ValueError(f"Duplicate callback schedule {name!r}")
            self._scheduled[name] = callback
            manager.register(name, callback.frequency)

    def on_scheduled(self, callback_id: str, event: Any) -> None:
        """Dispatch the single callback selected by the schedule manager."""
        name = callback_id if callback_id.startswith("callback:") else f"callback:{callback_id}"
        self._dispatch("on_scheduled", event, selected=self._scheduled[name], required=True)

    def on_snapshot(
        self,
        split: str,
        index: int,
        evaluation_id: str | int,
        results: Mapping[str, MetricResult],
    ) -> None:
        """Deliver one finalized snapshot before lifecycle logging or recovery."""
        for key, result in results.items():
            if result.status == MetricStatus.ERROR:
                raise RuntimeError(f"Metric {key} failed: {result.reason}")
        self._dispatch("on_snapshot", split, index, evaluation_id, results, required=True)

    def on_training_start(self, logs: Optional[Dict[str, Any]] = None) -> None:
        """Dispatch on_training_start in configured order."""
        self._dispatch("on_training_start", logs)

    def on_training_end(
        self,
        logs: Optional[Dict[str, Any]] = None,
        synchronize: bool = True,
    ) -> None:
        """Dispatch on_training_end in configured order."""
        self._dispatch("on_training_end", logs, local=not synchronize, synchronize=synchronize)

    def on_training_finalized(self, logs: Optional[Dict[str, Any]] = None) -> None:
        """Dispatch on_training_finalized in configured order."""
        self._dispatch("on_training_finalized", logs, local=True)

    def on_train_start(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Dispatch on_train_start in configured order."""
        self._dispatch("on_train_start", epoch, logs)

    def on_train_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Dispatch on_train_end in configured order."""
        self._dispatch("on_train_end", epoch, logs, synchronize=True)

    def on_test_start(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Dispatch on_test_start in configured order."""
        self._dispatch("on_test_start", epoch, logs)

    def on_test_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Dispatch on_test_end in configured order."""
        self._dispatch("on_test_end", epoch, logs, synchronize=True)

    def on_validation_start(
        self, epoch: int, logs: Optional[Dict[str, Any]] = None
    ) -> None:
        """Dispatch on_validation_start in configured order."""
        self._dispatch("on_validation_start", epoch, logs)

    def on_validation_end(
        self, epoch: int, logs: Optional[Dict[str, Any]] = None
    ) -> None:
        """Dispatch on_validation_end in configured order."""
        self._dispatch("on_validation_end", epoch, logs, synchronize=True)

    def on_epoch_start(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Dispatch on_epoch_start in configured order."""
        self.trainer.accelerator.wait_for_everyone()
        self._dispatch("on_epoch_start", epoch, logs, synchronize=True)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Dispatch on_epoch_end in configured order."""
        self._dispatch("on_epoch_end", epoch, logs, synchronize=True)

    def on_iteration_end(
        self,
        iteration: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Dispatch on_iteration_end in configured order."""
        self._dispatch("on_iteration_end", iteration, logs, synchronize=True)

    def on_data_cycle_start(
        self, cycle: int, logs: Optional[Dict[str, Any]] = None
    ) -> None:
        """Dispatch on_data_cycle_start in configured order."""
        self.trainer.accelerator.wait_for_everyone()
        self._dispatch("on_data_cycle_start", cycle, logs, synchronize=True, required=True)

    def on_data_cycle_end(
        self, cycle: int, logs: Optional[Dict[str, Any]] = None
    ) -> None:
        """Dispatch on_data_cycle_end in configured order."""
        self.trainer.accelerator.wait_for_everyone()
        self._dispatch("on_data_cycle_end", cycle, logs, synchronize=True, required=True)

    def on_batch_start(
        self,
        batch: int,
        mode: Literal["train", "validation", "test"],
        batch_data: dict,
        **kwargs: Any,
    ) -> None:
        """Dispatch on_batch_start in configured order."""
        self._dispatch("on_batch_start", batch, mode, batch_data, local=True, **kwargs)

    def on_batch_end(
        self,
        batch: int,
        mode: Literal["train", "validation", "test"],
        batch_data: dict,
        **kwargs: Any,
    ) -> None:
        """Dispatch on_batch_end in configured order."""
        self._dispatch("on_batch_end", batch, mode, batch_data, local=True, **kwargs)

    def on_checkpoint(self, epoch: int, metrics: Dict[str, Dict[str, float]]) -> None:
        """Dispatch on_checkpoint in configured order."""
        self._dispatch("on_checkpoint", epoch, metrics)

    def on_early_stop(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        """Dispatch on_early_stop in configured order."""
        self._dispatch("on_early_stop", epoch, logs)

    def on_episode_start(
        self,
        episode: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Dispatch on_episode_start in configured order."""
        self._dispatch("on_episode_start", episode, logs)

    def on_episode_end(
        self,
        episode: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Dispatch on_episode_end in configured order."""
        self._dispatch("on_episode_end", episode, logs)

    def on_update_end(
        self,
        update: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Dispatch on_update_end in configured order."""
        self._dispatch("on_update_end", update, logs)

    def on_evaluation_end(
        self,
        step: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Dispatch on_evaluation_end in configured order."""
        self._dispatch("on_evaluation_end", step, logs)

    def _dispatch(
        self,
        hook: str,
        *args: Any,
        selected: Callback | None = None,
        local: bool = False,
        synchronize: bool = False,
        required: bool = False,
        **kwargs: Any,
    ) -> None:
        """Keep collective participation independent of the hook's rank filter."""
        callbacks = (selected,) if selected is not None else self.callbacks
        # Uneven evaluation and failed teardown can leave ranks without a peer.
        local_only = local and (
            hook not in ("on_batch_start", "on_batch_end") or args[1] != "train"
        )
        for callback in callbacks:
            if local and getattr(getattr(callback, hook), "__func__", None) is getattr(Callback, hook):
                continue
            fail_on_error = required or hook in callback.required_hooks
            if not local and callback.scope != "per_rank":
                self._sync_callback_enabled(callback)
            execute = callback.enabled and (
                callback.scope != "main_rank" or callback.is_main_process()
            )
            local_error: Exception | None = None
            if execute:
                try:
                    method = getattr(callback, hook)
                    scope = "per_rank" if local_only else callback.scope
                    if current_context() is None and scope == "all_ranks":
                        method(*args, **kwargs)
                    else:
                        with execution_scope(
                            component_type="callback",
                            component_name=callback.callback_id,
                            callback_scope=scope,
                            stage_name=hook,
                        ):
                            method(*args, **kwargs)
                except Exception as error:
                    if fail_on_error:
                        local_error = error
                    else:
                        self._handle_callback_error(callback, hook, error)
            if fail_on_error:
                failed = local_error is not None
                if not local and dist.is_available() and dist.is_initialized():
                    failed_tensor = torch.tensor(
                        int(failed),
                        dtype=torch.int32,
                        device=self.trainer.accelerator.get_device(),
                    )
                    dist.all_reduce(failed_tensor, op=dist.ReduceOp.MAX)
                    failed = bool(failed_tensor.item())
                if failed:
                    detail = str(local_error) if local_error else "another rank failed"
                    raise RuntimeError(
                        f"Callback {callback.__class__.__name__}.{hook} failed: {detail}"
                    ) from local_error
            if synchronize and callback.scope != "per_rank":
                self.trainer.accelerator.wait_for_everyone()

    def _handle_callback_error(
        self, callback: Callback, hook_name: str, error: Exception
    ) -> None:
        """
        Handle callback errors gracefully.

        Args:
            callback: The callback that raised the error
            hook_name: Name of the hook that failed
            error: The exception that was raised
        """
        error_msg = (
            f"Callback {callback.__class__.__name__}.{hook_name} failed: {error}"
        )

        self.logger.warning(error_msg)
        self.logger.warning("Traceback: ", exc_info=True)

        # Optionally disable the problematic callback
        callback.enabled = False
