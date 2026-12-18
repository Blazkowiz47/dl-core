"""Coordinate recovery decisions, protected writes and strict resumption."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch

from dl_core.diagnostics.distributed import collective_site
from dl_core.execution import current_context, execution_scope

from .staging import CheckpointWriter
from .state import RecoveryState, capture_rng, restore_rng
from .store import Generation, RecoveryStore

logger = logging.getLogger(__name__)


def _fingerprint(config: dict[str, Any]) -> str:
    """Exclude launch identity and persistence settings from training identity."""
    shared = dict(config)
    for name in ("_config_path", "auto_resume_local", "recovery"):
        shared.pop(name, None)
    for section in ("accelerator", "runtime"):
        options = dict(shared.get(section, {}))
        for key in ("rank", "global_rank", "local_rank", "device_id", "gpu_id", "attempt_id", "output_dir"):
            options.pop(key, None)
        shared[section] = options
    shared["trainer"] = {
        name: {key: value for key, value in options.items() if key != "continue_model"}
        for name, options in shared.get("trainer", {}).items()
    }
    # Preserve execution order, including which selection callback owns best.pth.
    sections = ("models", "criterions", "optimizers", "schedulers", "metric_managers", "callbacks")
    order = {name: list(shared[name]) for name in sections if isinstance(shared.get(name), dict)}
    payload = json.dumps([shared, order], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class _Request:
    iteration: int
    requested_at: float
    started: float
    urgent: bool
    deadline: float | None


class RecoveryManager:
    """One active writer and one coalesced request per ordinary training rank."""

    def __init__(self, trainer: Any) -> None:
        self.trainer = trainer
        config = trainer.config.get("recovery", {})
        self.max_iterations = config.get("max_delay_iterations", 4)
        self.max_seconds = config.get("max_delay_seconds", 10)
        keep = config.get("keep_last", 2)
        cpu = trainer.accelerator.get_device().type == "cpu"
        self.asynchronous = config.get("asynchronous", cpu)
        if (
            type(self.max_iterations) is not int or self.max_iterations < 0
            or type(self.max_seconds) not in (int, float)
            or not math.isfinite(self.max_seconds) or self.max_seconds < 0
            or type(keep) is not int or keep < 2 or type(self.asynchronous) is not bool
        ):
            raise ValueError("Invalid recovery delay, asynchronous flag or keep_last (minimum 2)")
        self.store = RecoveryStore(
            trainer.checkpoint_dir,
            run_id=trainer.execution.run_id,
            attempt_id=trainer.execution.attempt_id,
            rank=trainer.execution.global_rank,
            world_size=trainer.execution.world_size,
            config_fingerprint=_fingerprint(trainer.config),
            retain=keep,
        )
        self.writer = CheckpointWriter(asynchronous=self.asynchronous)
        self._pending: _Request | None = None
        self._active: Generation | None = None
        self._captured_metrics: dict[str, Any] = {}
        self._cycle_rng: dict[str, Any] | None = None
        self._resume_rng: dict[str, Any] | None = None
        self._raw_cursor: int | None = None
        self._extra: dict[str, Any] | None = None
        self._closed = False
        self.restored = False
        self.fresh_cycle = False
        self.metrics: dict[str, Any] = {}
        self.deadline: float | None = None
        self.latest_manifest: Path | None = None

    @contextmanager
    def _coordinated(self, operation: str) -> Iterator[None]:
        """Finish local-only work on every rank before advancing the protocol."""
        error = None
        try:
            with execution_scope(
                current_context() or self.trainer.execution, stage_name=f"recovery.{operation}",
                component_type="checkpoint", component_name="recovery",
            ):
                yield
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        with collective_site(f"recovery/{operation}"):
            errors = self.store.gather(error)
        for rank, failure in enumerate(errors):
            if failure is not None:
                raise RuntimeError(f"Recovery {operation} failed on rank {rank}: {failure}")

    def preflight(self) -> None:
        """Report strict eligibility before training without starting any workers."""
        with self._coordinated("preflight"):
            report = RecoveryState(self.trainer).capability()
            self.store.record_capability(report)
            if not report["strict"]:
                logger.warning("Strict recovery unavailable on rank %s: %s", self.store.rank, report["reasons"])

    def restore(self, path: str | Path) -> None:
        """Check all ranks before mutating trainer state, then defer final RNG setup."""
        shared, local, manifest = self.store.load(path)
        with self._coordinated("validation"):
            if self.trainer.schedule_manager is None:
                self.trainer._setup_schedules()
            registry = RecoveryState(self.trainer)
            registry.validate(shared, local, manifest["iteration"])
        progress = local["progress"]
        counters = dict(progress["training_state"])
        counters.pop("accumulation_weights")  # physical batch sizes may differ by rank
        cursor = (counters, progress["data_cycle"], progress["stop_training"])
        with collective_site("recovery/cursor"):
            if any(other != cursor for other in self.store.gather(cursor)):
                raise RuntimeError("Recovery counters or cursor disagree across ranks")
        with self._coordinated("restore"):
            registry.apply(shared, local)
            self.fresh_cycle = self.trainer.state.epoch > local["progress"]["data_cycle"]
            self._cycle_rng = None if self.fresh_cycle else local["cycle_rng"]
            self._resume_rng = local["rng"]
            self._raw_cursor = progress.get("raw_cursor")
            self._extra = local["extra"]
            self.restored = True

    def start_cycle(self) -> None:
        """Restore the original iterator seed just before replaying a saved cursor."""
        if self._resume_rng is not None and self._cycle_rng is not None:
            restore_rng(self.trainer, self._cycle_rng)
        else:
            self._cycle_rng = capture_rng(self.trainer)

    def resume_rng(self) -> None:
        """Finish restoring carry state and RNG after any data cursor replay."""
        if self._resume_rng is not None:
            with self._coordinated("resume_rng"):
                loader = self.trainer.train_loader
                if not self.fresh_cycle and loader.num_workers and self.trainer.state.cycle_cursor:
                    # A different number of filtered batches shifts worker assignment.
                    if self._raw_cursor is not None and self.trainer._raw_cursor != self._raw_cursor:
                        raise ValueError("Training replay consumed a different number of raw batches")
                    for key, source in (("loader", loader), ("sampler", loader.sampler)):
                        saved = self._resume_rng["generators"].get(f"train/{key}")
                        if saved is not None and not torch.equal(source.generator.get_state(), saved):
                            raise ValueError(f"Training {key} generator diverged during worker replay")
                if self._extra is not None:
                    self.trainer.load_recovery_state(self._extra)
                    self._extra = None
                restore_rng(self.trainer, self._resume_rng)
                self._resume_rng = None

    def request(self, *, urgent: bool = False, deadline: float | None = None) -> None:
        """Queue current work, optionally with a local monotonic preemption deadline."""
        if self._closed:
            raise RuntimeError("Recovery manager is closed")
        if self._pending is None:
            self._pending = _Request(
                self.trainer.state.iteration, time.time(), time.monotonic(), urgent, deadline
            )
        else:
            # Always capture the newest state without extending the first request's bound.
            self._pending.urgent |= urgent
            previous = self._pending.deadline
            if deadline is not None and (previous is None or deadline < previous):
                self._pending.deadline = deadline

    def progress(self, *, final: bool = False, clean_in: int | None = None) -> None:
        """Advance a common training-thread boundary. None means unpredictable."""
        now = time.monotonic()
        iteration = self.trainer.state.iteration
        pending = self._pending
        request = None
        if pending is not None:
            request = (
                pending.iteration, pending.requested_at, now - pending.started, pending.urgent,
                None if pending.deadline is None else pending.deadline - now,
            )
        policy = (
            iteration, self.max_iterations, self.max_seconds, self.asynchronous, self.store.retain,
            self.trainer.state.epoch, self.trainer.state.cycle_cursor, self.trainer.data_cycle,
            self._active.id if self._active else None,
        )
        with collective_site("recovery/progress"):
            reports = self.store.gather((self.writer.done(), final, clean_in, request, policy))
        if any(report[4] != policy for report in reports):
            raise RuntimeError("Recovery progress or policy disagrees across ranks")
        final = any(report[1] for report in reports)
        requests = [report[3] for report in reports if report[3] is not None]
        # Decide solely from exchanged observations. A fresh clock read could
        # straddle the deadline on two ranks and split their collective paths.
        elapsed = max((item[2] for item in requests), default=0.0)
        if requests:
            first = min(requests, key=lambda item: item[:2])
            remaining = [item[4] for item in requests if item[4] is not None]
            pending = self._pending = _Request(
                first[0], first[1], now - elapsed,
                any(item[3] for item in requests), now + min(remaining) if remaining else None,
            )
        force = final or bool(pending and (
            pending.urgent or iteration - pending.iteration >= self.max_iterations
            or elapsed >= self.max_seconds
        ))
        if self._active is not None:
            if not force and not all(report[0] for report in reports):
                return
            self._commit()
        if pending is None:
            return
        predictions = {report[2] for report in reports}
        if (
            not force and len(predictions) == 1 and clean_in is not None
            and 0 < clean_in <= self.max_iterations - (iteration - pending.iteration)
        ):
            return
        generation = self.store.begin(
            iteration, requested_iteration=pending.iteration, requested_at=pending.requested_at
        )
        with self._coordinated("capture"):
            shared, local = RecoveryState(self.trainer).capture(self._cycle_rng)
            if local["unsupported"]:
                logger.warning("Strict recovery unavailable: %s", local["unsupported"])
            store = self.store
            self._captured_metrics = deepcopy(self.trainer.current_metrics)
            self.writer.submit((shared, local), lambda state: store.write(generation, *state))
        self.deadline = pending.deadline
        self._active = generation
        self._pending = None
        if final or pending.urgent or not self.asynchronous:
            self._commit()

    def _commit(self) -> None:
        generation = self._active
        assert generation is not None
        receipt = error = None
        try:
            receipt = self.writer.wait()
        except Exception as exc:
            error = exc
        iteration = self.trainer.state.iteration
        self._active = None
        with execution_scope(
            current_context() or self.trainer.execution, stage_name="recovery.commit",
            component_type="checkpoint", component_name="recovery",
        ):
            self.latest_manifest = self.store.commit(
                generation, receipt, error=error, committed_iteration=iteration
            )
        with collective_site("recovery/writer_metrics"):
            reports = self.store.gather(self.writer.metrics)
        slowest = max(range(len(reports)), key=lambda rank: reports[rank]["write_seconds"])
        self.metrics = {
            **self.writer.metrics,
            "requested_iteration": generation.requested_iteration,
            "captured_iteration": generation.iteration,
            "committed_iteration": iteration,
            "delay_seconds": generation.captured_at - generation.requested_at,
            "slowest_rank": slowest,
            "slowest_write_seconds": reports[slowest]["write_seconds"],
            "deadline_missed": self.deadline is not None and time.monotonic() > self.deadline,
        }
        logger.info("Published %s: %s", self.latest_manifest, self.metrics)
        with self._coordinated("on_checkpoint"):
            self.trainer.callbacks.on_checkpoint(generation.iteration, self._captured_metrics)
        self._captured_metrics = {}
        self.deadline = None

    def close(self, *, abort: bool = False) -> None:
        """Drain on orderly exit. On failure, join local I/O without any collectives."""
        if self._closed:
            return
        try:
            if not abort:
                self.progress(final=True)
        finally:
            self._closed = True
            self.writer.close()
