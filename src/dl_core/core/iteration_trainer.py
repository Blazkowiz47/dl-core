"""Ordinary training over shared data cycles with independent stopping rules."""

from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext
from types import MappingProxyType
from typing import Any, Iterator

import torch
import torch.distributed as dist
from torch.utils.data import IterableDataset, default_collate, default_convert
from tqdm import tqdm

from dl_core.core.config_metadata import config_field
from dl_core.diagnostics.distributed import collective_site
from dl_core.execution import execution_scope
from dl_core.execution.monitoring import MetricResult, MetricStatus
from dl_core.execution.scheduling import ScheduleManager
from dl_core.profiling import begin_batch, end_batch, mark_batch, observe_batch
from dl_core.utils import MeterTracker

from .base_trainer import BaseTrainer
from .training_budget import TrainingBudget

_EXHAUSTED = object()


class Trainer(BaseTrainer):
    """Drive one coordinated loop until the selected training limit is met."""

    REQUIRES_EPOCHS = False
    SUPPORTS_RECOVERY = True
    PROGRESS_UNIT = "iteration"
    PROGRESS_UNITS = "iterations"
    CONFIG_FIELDS = [
        field for field in BaseTrainer.CONFIG_FIELDS
        if field["name"] not in {
            "epochs", "show_progress", "test_frequency", "validation_frequency",
        }
    ] + [
        config_field("iterations", "int", "Number of training batches per rank."),
        config_field("epochs", "int", "Number of complete shared training cycles."),
        config_field("optimizer_steps", "int", "Number of successful named updates."),
        config_field("reference_optimizer", "str", "Optimizer counted by optimizer_steps."),
        config_field("steps_per_epoch", "int", "Explicit training batches per cycle for streams."),
        config_field("final_accumulation", "str", "Flush or drop partial gradients.", default="flush"),
        config_field("max_skipped_updates", "int", "Consecutive skipped update limit.", default=100),
        config_field("max_iterations_without_update", "int", "Reference optimizer stall limit.", default=10000),
        config_field("show_progress", "bool", "Enable the budget progress bar.", default=False),
    ] + [
        config_field(
            f"{operation}_frequency", "int | dict | list | None",
            f"Schedule for {operation}. Integer intervals count iterations.",
            default=1000 if operation == "log" else 0,
        )
        for operation in ("log", "checkpoint", "validation", "test")
    ]

    def __init__(self, config: dict[str, Any]) -> None:
        """Leave runtime-dependent budgets unbound until prepared data is available."""
        super().__init__(config)
        self.iterations = self.trainer_config.get("iterations", 0)
        self.log_frequency = self.trainer_config.get("log_frequency", 1000)
        self.checkpoint_frequency = self.trainer_config.get("checkpoint_frequency", 0)
        self.budget: TrainingBudget | None = None
        self.schedule_manager: ScheduleManager | None = None
        self.train_meters = MeterTracker()
        self.current_iteration = 0
        self.data_cycle = 0
        self.iteration_in_cycle = 0
        self._pending_checkpoint_filenames: list[str | None] = []
        self._data_iterator: Iterator[Any] | None = None
        self._next_batch: dict[str, Any] | None = None
        self._cycle_pass_complete = False
        self._cycle_has_batch = False
        self._resuming_data_cycle = False
        self._restored_dataset_cycle_state: dict[str, Any] | None = None
        self._restored_cycle_world_size: int | None = None

    def _resolve_budget(self) -> None:
        """Derive predictable totals only for a known update pattern."""
        from .components import component_specs

        specs = component_specs(self.config, "optimizers")
        names = self.optimizers or specs
        budget = TrainingBudget.from_config(self.trainer_config, names)
        self.budget = budget
        self.epochs = self.trainer_config.get("epochs", 0)
        self._optimizer_step_limit = (
            (budget.reference_optimizer, budget.limit) if budget.reference_optimizer else None
        )
        if budget.steps_per_epoch is not None:
            self.runtime["steps_per_epoch"] = budget.steps_per_epoch
        steps = self.runtime.get("steps_per_epoch")
        if budget.unit == "iterations":
            self.runtime["total_iterations"] = budget.limit
        elif budget.unit == "epochs" and steps is not None:
            self.runtime["total_iterations"] = budget.limit * steps
        self.iterations = self.runtime.get("total_iterations")

        default = getattr(self.accelerator, "gradient_accumulation_steps", 1)
        self._accumulation_targets = {
            name: specs.get(name, ("", {}))[1].get("gradient_accumulation_steps", default)
            for name in names
        }
        for name, target in self._accumulation_targets.items():
            if type(target) is not int or target <= 0:
                raise ValueError(f"optimizers.{name}.gradient_accumulation_steps must be positive")
        self._predictable = len(names) == 1 and type(self).train_step is BaseTrainer.train_step
        totals = {}
        if budget.reference_optimizer:
            totals[budget.reference_optimizer] = budget.limit
        elif self._predictable and "total_iterations" in self.runtime:
            name, target = next(iter(self._accumulation_targets.items()))
            updates, remainder = divmod(self.runtime["total_iterations"], target)
            totals[name] = updates + int(bool(remainder) and budget.final_accumulation == "flush")
        if totals:
            self.runtime["optimizer_steps"] = totals
            if len(names) == 1:
                self.runtime["total_optimizer_steps"] = next(iter(totals.values()))

    def _setup_schedules(self) -> None:
        """Bind schedules once after callback construction and before restore."""
        manager = ScheduleManager(optimizer_names=self.optimizers)
        for operation in ("log", "checkpoint", "validation", "test"):
            manager.register(operation, getattr(self, f"{operation}_frequency"), at_end=True)
        if hasattr(self.callbacks, "register_schedules"):
            self.callbacks.register_schedules(manager)
        self.schedule_manager = manager

    def _set_data_cycle(self, data_cycle: int) -> None:
        """Advance deterministic sampler and dataset state without an epoch hook."""

        self.data_cycle = data_cycle
        self.accelerator.set_sampler_epoch(data_cycle)
        self.dataset_wrapper.set_epoch(data_cycle)

    @contextmanager
    def _synchronize_cycle_errors(self, stage: str) -> Iterator[None]:
        """Stop all ranks when cycle setup, replay, or resume fails."""
        local_error: Exception | None = None
        try:
            with execution_scope(phase="train", stage_name=stage):
                yield
        except Exception as error:
            local_error = error
        if dist.is_available() and dist.is_initialized():
            failed = torch.tensor(
                dist.get_rank() + 1 if local_error is not None else 0,
                dtype=torch.int32,
                device=self.accelerator.get_device(),
            )
            with collective_site(f"train/{stage}"):
                dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            failed_rank = int(failed.item()) - 1
            if failed_rank >= 0 and local_error is None:
                raise RuntimeError(f"Data cycle {stage} failed on another rank (rank {failed_rank})")
        if local_error is not None:
            raise local_error

    def _close_data_iterator(self) -> None:
        """Finish workers before a refresh can release their cached files."""
        iterator = self._data_iterator
        self._data_iterator = None
        if iterator is None:
            return
        try:
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if shutdown is not None:
                shutdown()
            else:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()
        finally:
            loader = self.train_loader
            if loader is not None and getattr(loader, "_iterator", None) is iterator:
                loader._iterator = None

    def _start_data_cycle(self, cycle: int, *, initial: bool = False) -> None:
        """Set selection state, run callbacks, then create the prepared iterator."""
        with self._synchronize_cycle_errors("selection setup"):
            if initial and (self._resuming_data_cycle or self._restored_dataset_cycle_state is not None):
                world_size = (
                    dist.get_world_size()
                    if dist.is_available() and dist.is_initialized()
                    else 1
                )
                if self._restored_cycle_world_size not in {None, world_size}:
                    raise RuntimeError(
                        "Checkpoint data cycle requires the same world size"
                    )
                if self._restored_dataset_cycle_state is not None:
                    self.dataset_wrapper.restore_data_cycle_state(
                        self._restored_dataset_cycle_state
                    )
            self._set_data_cycle(cycle)

        if (
            self.SUPPORTS_RECOVERY and not self._resuming_data_cycle
            and hasattr(self.callbacks, "on_epoch_start")
        ):
            self.callbacks.on_epoch_start(cycle)
        self.callbacks.on_data_cycle_start(
            cycle,
            {
                "iteration": self.current_iteration,
                "iteration_in_cycle": self.iteration_in_cycle,
                "initial": initial,
                "resuming": initial and self._resuming_data_cycle,
            },
        )
        try:
            with self._synchronize_cycle_errors("loader setup"):
                if self.train_loader is None:
                    raise RuntimeError("Trainer requires a train data loader")
                if (
                    initial
                    and self._resuming_data_cycle
                    and self._restored_dataset_cycle_state is not None
                    and self.dataset_wrapper.get_data_cycle_state()
                    != self._restored_dataset_cycle_state
                ):
                    raise RuntimeError(
                        "Checkpoint data-cycle selection changed; restore the "
                        "original shard inventory or candidate pool"
                    )
                self.accelerator.set_sampler_epoch(cycle)
                self._cycle_pass_complete = False
                self._cycle_has_batch = False
                self._raw_cursor = 0
                self._cycle_length = None
                dataset = getattr(self.train_loader, "dataset", self.train_loader)
                if not isinstance(dataset, IterableDataset):
                    try:
                        self._cycle_length = len(self.train_loader)
                    except TypeError:
                        pass
                if (
                    self.budget and self.budget.unit == "epochs"
                    and self.budget.steps_per_epoch is None
                    and (
                        getattr(dataset, "is_resampled", False)
                        or self._cycle_length is None and getattr(dataset, "is_resampled", None) is not False
                    )
                ):
                    raise ValueError("Epoch budgets require a finite loader or explicit steps_per_epoch")
                collate = getattr(self.train_loader, "collate_fn", None)
                reliable = collate in (default_collate, default_convert) or getattr(
                    getattr(collate, "__self__", None), "_standard_collation", False
                )
                self._lookahead = self._cycle_length is None or not reliable
                if self.recovery is not None:
                    self.recovery.start_cycle()
                self._data_iterator = iter(self.train_loader)
            if self.budget and self.budget.unit == "epochs" and not self.budget.steps_per_epoch:
                if dist.is_available() and dist.is_initialized():
                    lookahead = torch.tensor(
                        int(self._lookahead), device=self.accelerator.get_device()
                    )
                    dist.all_reduce(lookahead, op=dist.ReduceOp.MAX)
                    self._lookahead = bool(lookahead.item())
            else:
                self._lookahead = False
        except Exception:
            self._close_data_iterator()
            raise

    def _read_training_batch(self) -> Any:
        """Skip empty collated results without counting them as training batches."""
        while True:
            with execution_scope(phase="train", component_type="data_wait", component_name="train"):
                batch = next(self._data_iterator, _EXHAUSTED)
            if batch is _EXHAUSTED:
                raise StopIteration
            self._raw_cursor += 1
            if batch is None or (isinstance(batch, dict) and not batch):
                continue
            self._cycle_has_batch = True
            return batch

    def _next_training_batch(self) -> Any:
        """Coordinate exhaustion before any rank enters a model forward."""
        load_error: Exception | None = None
        exhausted = False
        batch = None
        try:
            batch = self._read_training_batch()
        except StopIteration:
            exhausted = True
            self._cycle_pass_complete = True
            if not self._cycle_has_batch:
                load_error = RuntimeError(
                    "IterationTrainer cannot cycle an empty train data loader"
                )
        except Exception as error:
            load_error = error

        # MAX keeps the cycle open while any rank is still on its first pass.
        status = [
            not self._cycle_pass_complete, exhausted, load_error is not None,
        ]
        if dist.is_available() and dist.is_initialized():
            status_tensor = torch.tensor(
                status,
                dtype=torch.int32,
                device=self.accelerator.get_device(),
            )
            dist.all_reduce(status_tensor, op=dist.ReduceOp.MAX)
            status = status_tensor.tolist()
        if status[2]:
            if load_error is not None:
                raise load_error
            raise RuntimeError("Training data stream failed on another rank")
        if not status[0] and not (self.budget and self.budget.steps_per_epoch):
            # Discard a replay batch from a shorter rank at the shared end.
            return None
        if status[1]:
            # Every rank participates in the replay error check, including
            # ranks that already fetched their next first-pass batch.
            with self._synchronize_cycle_errors("replay"):
                if exhausted:
                    self._data_iterator = iter(self.train_loader)
                    try:
                        batch = self._read_training_batch()
                    except StopIteration as error:
                        raise RuntimeError(
                            "IterationTrainer cannot replay an empty train data loader"
                        ) from error
        return batch

    def _accumulation_pending(self) -> bool:
        """Return whether gradients are waiting for an optimizer boundary."""

        return any(self.state.accumulation_steps.values()) or getattr(
            self.accelerator, "accumulation_counter", 0
        ) > 0

    def _queue_checkpoint(self, filename: str | None) -> None:
        """Queue one checkpoint filename without duplicating pending requests."""

        if filename not in self._pending_checkpoint_filenames:
            self._pending_checkpoint_filenames.append(filename)

    def _flush_pending_checkpoints(self) -> bool:
        """Write queued checkpoints at a completed accumulation boundary."""

        if self._accumulation_pending():
            return False

        filenames = self._pending_checkpoint_filenames
        if dist.is_available() and dist.is_initialized():
            pending = torch.tensor(
                bool(filenames),
                dtype=torch.bool,
                device=self.accelerator.get_device(),
            )
            dist.all_reduce(pending, op=dist.ReduceOp.MAX)
            if not pending.item():
                return False
            requests: list[list[str | None]] = [
                [] for _ in range(dist.get_world_size())
            ]
            dist.all_gather_object(requests, filenames)
            filenames = list(
                dict.fromkeys(
                    filename
                    for rank_requests in requests
                    for filename in rank_requests
                )
            )
        self._pending_checkpoint_filenames = []
        if not filenames:
            return False

        self.accelerator.wait_for_everyone("before deferred checkpoint save")
        coordinated = getattr(self.accelerator, "use_distributed", False)
        with self._synchronize_cycle_errors("checkpoint write") if coordinated else nullcontext():
            for filename in filenames:
                super().save_checkpoint(self.current_iteration, filename=filename)
        self.callbacks.on_checkpoint(
            self.current_iteration,
            self.current_metrics,
        )
        self.accelerator.wait_for_everyone("after deferred checkpoint save")
        return True

    def save_checkpoint(
        self,
        epoch: int,
        filename: str | None = None,
    ) -> None:
        """Save a manual snapshot, preserving legacy deferral during accumulation."""

        if not self.SUPPORTS_RECOVERY and self._accumulation_pending():
            self._queue_checkpoint(filename)
            return
        super().save_checkpoint(epoch, filename=filename)

    def _perform_baseline_evaluation(self) -> None:
        """Use the ordinary evaluation path before the first update."""
        if not self.skip_baseline_eval and self.test_frequency is not None:
            if self._evaluate("test") is not None:
                self.log_metrics(0)

    def _restore_cursor(self) -> None:
        """Reconstruct first-pass and replay progress on each rank."""
        try:
            with self._synchronize_cycle_errors("resume"):
                for _ in range(self.iteration_in_cycle):
                    try:
                        self._read_training_batch()
                    except StopIteration:
                        self._cycle_pass_complete = True
                        self._data_iterator = iter(self.train_loader)
                        try:
                            self._read_training_batch()
                        except StopIteration as error:
                            raise RuntimeError(
                                "Checkpoint loader position is incompatible with "
                                "the current training loader"
                            ) from error
            if self.iteration_in_cycle:
                first_pass_pending = not self._cycle_pass_complete
                if dist.is_available() and dist.is_initialized():
                    pending = torch.tensor(
                        int(first_pass_pending),
                        dtype=torch.int32,
                        device=self.accelerator.get_device(),
                    )
                    dist.all_reduce(pending, op=dist.ReduceOp.MAX)
                    first_pass_pending = bool(pending.item())
                if not first_pass_pending and not self.budget.steps_per_epoch:
                    raise RuntimeError(
                        "Checkpoint loader position is incompatible with the "
                        "current training loader: cursor is past the shared cycle"
                    )
        except Exception:
            self._close_data_iterator()
            raise
        self._resuming_data_cycle = False
        self._restored_dataset_cycle_state = None

    def _close_train_window(self) -> None:
        """Publish only observations since the last training report."""
        iteration = self.current_iteration
        identity = f"train:{iteration}"
        local = {
            key: (meter.sum, meter.count, getattr(meter, "samples", meter.count))
            for key, meter in self.train_meters.meters.items()
        }
        pieces = [local]
        if dist.is_available() and dist.is_initialized():
            pieces = [{} for _ in range(dist.get_world_size())]
            dist.all_gather_object(pieces, local)
        totals: dict[str, tuple[float, float, int]] = {}
        for piece in pieces:
            for key, (value, weight, count) in piece.items():
                previous, denominator, size = totals.get(key, (0.0, 0.0, 0))
                totals[key] = (previous + value, denominator + weight, size + count)
        results = {
            key: MetricResult.wrap(value / denominator, evaluation_id=identity, count=count)
            for key, (value, denominator, count) in totals.items()
        }
        for name, manager in self.metric_managers.items():
            with self._synchronize_cycle_errors(f"{name} training metrics"):
                manager.set_epoch(iteration)
                outputs = (
                    manager.finalize("train", identity) if hasattr(manager, "finalize")
                    else manager.compute("train")
                )
            if not hasattr(manager, "finalize") and dist.is_available() and dist.is_initialized():
                shared = [outputs]
                dist.broadcast_object_list(shared, src=0)
                outputs = shared[0]
            with self._synchronize_cycle_errors(f"{name} training diagnostics"):
                for key, value in outputs.items():
                    if key in results:
                        raise ValueError(f"Duplicate train metric key {key!r} from {name}")
                    results[key] = MetricResult.wrap(value, evaluation_id=identity)
                if hasattr(manager, "compute_epoch_diagnostics"):
                    for key, value in manager.compute_epoch_diagnostics("train").items():
                        results[key] = MetricResult.wrap(value, evaluation_id=identity)
                if hasattr(manager, "generate_plots"):
                    manager.generate_plots(iteration, "train")
                for key, result in results.items():
                    if result.status == MetricStatus.ERROR:
                        raise RuntimeError(f"Metric train/{key} failed: {result.reason}")
        snapshot = MappingProxyType({f"train/{key}": value for key, value in results.items()})
        self.snapshots["train"] = snapshot
        metrics = {key: result.value for key, result in results.items() if result.value is not None}
        self.set_metrics("train", metrics)
        if hasattr(self.callbacks, "on_snapshot"):
            self.callbacks.on_snapshot("train", iteration, identity, snapshot)
        self.callbacks.on_train_end(iteration, metrics)

    def _service_schedules(self, final: bool, *, preempting: bool = False) -> None:
        """Dispatch coincident events once, then capture the updated state."""
        manager = self.schedule_manager
        state = self.state
        iteration = state.iteration
        due = manager.collect(state, final)
        if not self.SUPPORTS_RECOVERY and self._accumulation_pending():
            if final:
                raise RuntimeError(
                    "The final iteration left accumulated gradients pending. "
                    "train_step() must pass the trainer's finalization flag to "
                    "the accelerator optimizer step."
                )
            return

        # A snapshot may cross another schedule's threshold. A callback can
        # request a stop, making additional final-only operations due. Drain
        # both cases before publishing a single report and checkpoint.
        report = False
        reported = False
        train_closed = False
        while True:
            if "log" in due:
                self._close_train_window()
                manager.complete("log")
                train_closed = True
                report = True
            split = next((key for key in ("validation", "test") if key in due), None)
            if split is not None:
                report |= self._evaluate(split) is not None
                manager.complete(split)
                due = manager.collect(state, final)
                continue

            for name in due:
                if name.startswith("callback:"):
                    self.callbacks.on_scheduled(name, {
                        "name": name,
                        "requested_iteration": manager.pending[name],
                        "iteration": iteration,
                        "final": final,
                    })
                    manager.complete(name)
            if (report or due) and not final and not preempting:
                self.broadcast_stop_training()
                if self.stop_training:
                    final = True
                    due = manager.collect(state, final)
                    continue
            if report and not reported:
                general = self.generate_epoch_logs(iteration)
                general["state/data_cycle"] = float(self.data_cycle)
                general["state/iteration_in_cycle"] = float(self.iteration_in_cycle)
                general["state/samples_seen"] = float(state.samples_seen)
                self.set_metrics("general", general)
                self.callbacks.on_iteration_end(iteration, self.compile_epoch_logs())
                reported = True
            if reported:
                self.broadcast_stop_training()
            if not self.stop_training or final or preempting:
                break
            final = True
            due = manager.collect(state, final)
        if report:
            self.log_metrics(iteration)
        if train_closed:
            self.train_meters = MeterTracker()
            for metric_manager in self.metric_managers.values():
                metric_manager.reset_metrics("train")

        if "checkpoint" in manager.pending:
            manager.complete("checkpoint")
            if self.recovery is not None:
                self.recovery.request()
            else:
                self._queue_checkpoint("latest.pth")
        if self.recovery is not None:
            clean_in = 0
            if self._accumulation_pending():
                clean_in = None
                if self._predictable:
                    name, target = next(iter(self._accumulation_targets.items()))
                    clean_in = target - state.accumulation_steps.get(name, 0)
            self.recovery.progress(final=final or preempting, clean_in=clean_in)
        if not self.SUPPORTS_RECOVERY:
            self._flush_pending_checkpoints()

    def _run_batch(self, batch: dict[str, Any], budget: TrainingBudget) -> bool:
        """Train on one coordinated item and report whether its cycle is complete."""
        state = self.state
        batch_idx = state.iteration
        start = time.perf_counter()
        with self._synchronize_cycle_errors("batch preparation"):
            with execution_scope(phase="train", stage_name="prepare"):
                mark_batch()
                batch = self.preprocess_batch(batch, "train")
                mark_batch("preprocess_ns")
                batch = self.accelerator.to_device(batch)
                mark_batch("to_device_ns")  # Host submission only.
                if not isinstance(batch, dict):
                    raise TypeError("preprocess_batch must return a dict")
                size = self._get_batch_size(batch)
                if type(size) is not int or size <= 0:
                    raise ValueError("Logical batch size must be a positive integer")
                if hasattr(self.dataset_wrapper, "validate_batch"):
                    self.dataset_wrapper.validate_batch(batch, size)
        self._logical_batch_size = size
        observe_batch(batch, size)
        self.callbacks.on_batch_start(batch_idx, "train", batch)

        # Combine the observed sample total with reliable exhaustion
        # signals. Never use an IterableDataset length estimate.
        first_pass = not self._cycle_pass_complete and (
            self._cycle_length is None or self._raw_cursor < self._cycle_length
        )
        samples = size
        if dist.is_available() and dist.is_initialized():
            totals = torch.tensor(
                [size, int(first_pass)], dtype=torch.int64,
                device=self.accelerator.get_device(),
            )
            dist.all_reduce(totals)
            samples, first_pass = totals.tolist()
        if budget.steps_per_epoch is not None:
            cycle_end = self.iteration_in_cycle + 1 == budget.steps_per_epoch
        else:
            cycle_end = not first_pass
            if self._lookahead and not cycle_end:
                self._next_batch = self._next_training_batch()
                cycle_end = self._next_batch is None
        last_batch = (
            (budget.unit == "iterations" and batch_idx + 1 == budget.limit)
            or (budget.unit == "epochs" and cycle_end and state.epoch + 1 == budget.limit)
        )
        self._finalize_accumulation = last_batch and budget.final_accumulation == "flush"
        self.accelerator.finalize_accumulation = self._finalize_accumulation
        self._batch_validated = True
        try:
            metrics = self._train_batch(batch, batch_idx)
        finally:
            self._batch_validated = False
            self._finalize_accumulation = False
            self.accelerator.finalize_accumulation = False
        metrics["batch_time"] = time.perf_counter() - start
        self._update_step_meters(self.train_meters, metrics, size)
        state.samples_seen += samples
        state.iteration += 1
        state.cycle_cursor += 1
        self.current_iteration = self.global_step = self.current_epoch = state.iteration
        self.iteration_in_cycle = state.cycle_cursor
        self.callbacks.on_batch_end(batch_idx, "train", batch)
        if state.iteration % self.print_freq == 0:
            self.logger.info("Iteration %s %s", state.iteration, self.train_meters.get_averages())
        return cycle_end

    def _perform_training(self) -> None:
        """Advance one batch at a time until the selected counter reaches its limit."""
        if self.budget is None:
            self._resolve_budget()
        budget = self.budget
        if self.schedule_manager is None:
            self._setup_schedules()
        if self.SUPPORTS_RECOVERY and self.recovery is None and self.checkpoint_frequency is not None:
            from dl_core.recovery import RecoveryManager

            self.recovery = RecoveryManager(self)
            self.recovery.preflight()
        if self.print_freq <= 0:
            raise ValueError("print_freq must be positive")
        state = self.state
        ref = budget.reference_optimizer
        completed = budget.completed(state)
        cycle_length = self.runtime.get("steps_per_epoch")
        cycles = self.epochs or None
        if self.iterations and cycle_length:
            cycles = (self.iterations + cycle_length - 1) // cycle_length
        self.logger.info(
            "Training for %s %s, estimated cycles=%s, reference=%s, "
            "final_accumulation=%s, accumulation=%s, plan=%s",
            budget.limit, budget.unit, cycles, ref, budget.final_accumulation,
            self._accumulation_targets, self.runtime,
        )
        self.accelerator.wait_for_everyone("before on_training_start callbacks")
        restored = self.recovery is not None and self.recovery.restored
        if restored:
            self.callbacks.on_training_start({"resuming": True})
        else:
            self.callbacks.on_training_start()
        self.accelerator.wait_for_everyone("after on_training_start callbacks")
        self.broadcast_stop_training()
        if completed >= budget.limit or self.stop_training:
            return
        if state.iteration == 0:
            self.perform_baseline_evaluation()
        self.set_models_mode("train")
        if not restored:
            for optimizer in self.optimizers.values():
                optimizer.zero_grad()
            for manager in self.metric_managers.values():
                manager.reset_metrics("train")
        elif self.recovery.fresh_cycle:
            self.recovery.resume_rng()

        progress = tqdm(
            total=budget.limit, initial=completed, desc=budget.unit, leave=False,
            disable=not (self.show_progress and self.accelerator.is_main_process()),
        )
        try:
            self._start_data_cycle(self.data_cycle, initial=True)
            self._restore_cursor()
            # For a finite stream, exhaustion can only be known by asking for
            # the next valid item. Recreate this one-item lookahead on resume.
            if self._lookahead and self.iteration_in_cycle:
                self._next_batch = self._next_training_batch()
            if restored:
                self.recovery.resume_rng()
            while completed < budget.limit:
                summary = begin_batch("train", state.cycle_cursor, state)
                skipped = state.skipped_steps.get(ref, 0)
                if self._data_iterator is None:
                    self.iteration_in_cycle = 0
                    self._start_data_cycle(state.epoch)
                batch = self._next_training_batch() if self._next_batch is None else self._next_batch
                self._next_batch = None
                if batch is not None and not self.train_meters.meters:
                    self.callbacks.on_train_start(
                        state.iteration,
                        {"iteration": state.iteration, "data_cycle": self.data_cycle},
                    )
                trained = batch is not None
                cycle_end = not trained
                if trained:
                    cycle_end = self._run_batch(batch, budget)
                    del batch
                    if not progress.disable:
                        progress.set_postfix(self.train_meters.get_postfix(self.pbar_metrics["train"]))

                if cycle_end:
                    state.epoch += 1
                    state.cycle_cursor = 0
                    self.callbacks.on_data_cycle_end(self.data_cycle, {
                        "iteration": state.iteration,
                        "iteration_in_cycle": self.iteration_in_cycle,
                        "completed": True,
                        "reason": "exhausted",
                    })
                    with self._synchronize_cycle_errors("worker shutdown"):
                        self._close_data_iterator()

                current = budget.completed(state)
                if ref and trained:
                    if current > completed:
                        state.iterations_since_update = state.skipped_since_update = 0
                    else:
                        state.iterations_since_update += 1
                        state.skipped_since_update += state.skipped_steps.get(ref, 0) - skipped
                    if (
                        state.skipped_since_update >= budget.max_skipped_updates
                        or state.iterations_since_update >= budget.max_iterations_without_update
                    ):
                        raise RuntimeError(f"No successful optimizer update for {ref!r} within the configured limit")
                progress.update(current - completed)
                completed = current
                final = completed >= budget.limit
                if final and any(state.accumulation_steps.values()):
                    self.finalize_optimization(budget.final_accumulation, reference_optimizer=ref)
                if trained:
                    self.step_schedulers("iteration")
                if cycle_end:
                    self.step_schedulers("epoch")
                if self.SUPPORTS_RECOVERY or not self._accumulation_pending():
                    self.broadcast_stop_training()
                    final = final or self.stop_training
                urgent = False
                if self.stop_training and self.recovery is not None:
                    urgent = getattr(self, "stop_reason", None) == "preemption"
                    if dist.is_available() and dist.is_initialized():
                        signal = torch.tensor(int(urgent), device=self.accelerator.get_device())
                        dist.all_reduce(signal, op=dist.ReduceOp.MAX)
                        urgent = bool(signal.item())
                    if urgent:
                        self.stop_reason = "preemption"
                        self.recovery.request(urgent=True)
                        final = completed >= budget.limit
                # Leave evaluation, reporting and checkpoints out of batch timing.
                end_batch(summary, state, boundary=cycle_end)
                self._service_schedules(final, preempting=urgent)
                if final or (self.stop_training and (self.SUPPORTS_RECOVERY or not self._accumulation_pending())):
                    break
            if self._data_iterator is not None:
                self.callbacks.on_data_cycle_end(self.data_cycle, {
                    "iteration": state.iteration,
                    "iteration_in_cycle": self.iteration_in_cycle,
                    "completed": False,
                    "reason": "training_end",
                })
        finally:
            progress.close()
            self._next_batch = None
            self._close_data_iterator()
            for optimizer in self.optimizers.values():
                optimizer.zero_grad()
            self._finalize_accumulation = False
            self.accelerator.finalize_accumulation = False
        self.accelerator.wait_for_everyone("Training complete")
        self.logger.info("Training completed")

    def _build_checkpoint_payload(self, iteration: int) -> dict[str, Any]:
        """Build a checkpoint with exact iteration and loader-cycle progress."""

        payload = super()._build_checkpoint_payload(iteration)
        if not hasattr(self, "state"):
            return payload
        payload.update(
            {
                "epoch": self.data_cycle,
                "training_state": self.state.state_dict(),
                "iteration": iteration,
                "data_cycle": self.data_cycle,
                "iteration_in_cycle": self.iteration_in_cycle,
                "data_cycle_world_size": (
                    dist.get_world_size()
                    if dist.is_available() and dist.is_initialized()
                    else 1
                ),
                "dataset_cycle_state": self.dataset_wrapper.get_data_cycle_state(),
            }
        )
        return payload

    def restore_progress_state(self, checkpoint: dict[str, Any]) -> None:
        """Restore iteration count and the finite-loader resume cursor."""

        if not hasattr(self, "state"):
            super().restore_progress_state(checkpoint)
            return
        if "best_metric" in checkpoint:
            self.best_metric = checkpoint["best_metric"]
        if "epochs_no_improvement" in checkpoint:
            self.epochs_no_improvement = int(checkpoint["epochs_no_improvement"])
        self.global_step = int(checkpoint.get("global_step", 0))
        self.current_iteration = int(
            checkpoint.get("iteration", self.global_step)
        )
        self.global_step = self.current_iteration
        self.current_epoch = self.current_iteration
        self.data_cycle = int(
            checkpoint.get("data_cycle", checkpoint.get("epoch", 0))
        )
        self.iteration_in_cycle = int(checkpoint.get("iteration_in_cycle", 0))
        if self.data_cycle < 0 or self.iteration_in_cycle < 0:
            raise ValueError("Checkpoint data cycle and cursor must be nonnegative")
        if "training_state" in checkpoint:
            self.state.load_state_dict(checkpoint["training_state"])
        else:
            self.state.iteration = self.current_iteration
            self.state.epoch = self.data_cycle
            self.state.cycle_cursor = self.iteration_in_cycle
        self._resuming_data_cycle = self.state.epoch == self.data_cycle
        self._restored_dataset_cycle_state = checkpoint.get("dataset_cycle_state")
        if not self._resuming_data_cycle:
            self.data_cycle = self.state.epoch
            self.iteration_in_cycle = 0
        self._restored_cycle_world_size = checkpoint.get("data_cycle_world_size")
        self._set_data_cycle(self.data_cycle)
        for manager in self.metric_managers.values():
            manager.set_epoch(self.current_iteration)
        self.logger.info(
            f"Resuming from iteration {self.current_iteration}, "
            f"data cycle {self.data_cycle}, position {self.iteration_in_cycle}"
        )


class IterationTrainer(Trainer):
    """Compatibility entry point for projects using deferred latest.pth saves."""

    SUPPORTS_RECOVERY = False
    CONFIG_FIELDS = [
        field for field in Trainer.CONFIG_FIELDS
        if field["name"] not in {"epochs", "optimizer_steps", "reference_optimizer"}
    ]


__all__ = ["Trainer", "IterationTrainer"]
