"""Bind rank-local recording and collective observation to an execution scope."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import os
from pathlib import Path
import re
from time import monotonic_ns
from typing import Any

from dl_core.execution import ExecutionContext, execution_scope

from .distributed import observe_collectives
from .recorder import Recorder

_starts = ContextVar[tuple[int, ...]]("diagnostic_scope_starts", default=())


@contextmanager
def attempt_lock(attempt: Path, *, writing: bool) -> Iterator[None]:
    """Permit concurrent ranks and exclude offline maintenance on POSIX."""
    marker = attempt / ".dl-core-attempt"
    if marker.is_symlink():
        raise ValueError("Refusing a linked diagnostics marker")
    with marker.open("ab" if writing else "rb") as handle:
        if os.name == "posix":
            import fcntl

            mode = fcntl.LOCK_SH if writing else fcntl.LOCK_EX
            try:
                fcntl.flock(handle, mode | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Attempt in use: {attempt}") from error
        yield


@contextmanager
def Session(
    execution: ExecutionContext,
    directory: Path,
    *,
    profile: bool | dict[str, Any] = True,
    **options: Any,
) -> Iterator[ExecutionContext]:
    """Record one rank in a fresh attempt under a run's diagnostics directory."""
    attempt_id = execution.attempt_id or "0"
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", attempt_id):
        raise ValueError("Expected a single safe diagnostics attempt ID")
    rank = execution.global_rank
    if not 0 <= rank < execution.world_size:
        raise ValueError("Expected a global rank within the execution world")
    attempt = Path(directory) / "diagnostics" / f"attempt_{attempt_id}"
    ranks = attempt / "ranks"
    if any(path.is_symlink() for path in (attempt.parent, attempt, ranks)):
        raise ValueError("Refusing a symlink in the diagnostics path")
    rank_dir = ranks / f"rank_{rank}"
    identity = {
        "kind": "session", "rank": rank, "world_size": execution.world_size,
        "attempt_id": attempt_id, "run_id": execution.run_id,
    }
    attempt.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(attempt_lock(attempt, writing=True))
        rank_dir.mkdir(parents=True, exist_ok=False)
        recorder = Recorder(rank_dir, **options)
        stack.callback(recorder.close)
        recorder.record(dict(identity, status="begin"), critical=True)
        profiler = None
        if profile is not False:
            from dl_core.profiling import Profiler

            settings = profile if isinstance(profile, dict) else {}
            profiler = stack.enter_context(Profiler(rank_dir, **settings))
            profiler.recorder = recorder
        else:
            stack.callback(_starts.reset, _starts.set(()))

        def collective(event: dict, critical: bool) -> None:
            if event.get("status") == "error":
                recorder.record(event, critical=True)
            else:
                static = tuple(
                    (k, tuple(v) if isinstance(v, list) else v)
                    for k, v in event.items()
                    if k not in ("time_ns", "iteration", "invocation", "group_seq", "duration_ns")
                )
                recorder.compact(
                    event["kind"], static, (event["iteration"], event["invocation"],
                                           event["group_seq"], event.get("duration_ns", 0)),
                    event["time_ns"], critical,
                )
            if profiler is not None and "duration_ns" in event:
                profiler.collective(event)

        stack.enter_context(observe_collectives(collective, profiler))

        def record(status: str, ctx: ExecutionContext, error: BaseException | None) -> None:
            now = monotonic_ns()
            elapsed = 0
            if profiler is not None:
                if status != "begin":
                    elapsed = now - profiler.scope_start_ns
            else:
                starts = _starts.get()
                if status == "begin":
                    _starts.set((*starts, now))
                elif starts:
                    elapsed = now - starts[-1]
                    _starts.set(starts[:-1])
            if error is not None:
                recorder.record(dict(
                    kind="scope", status=status, time_ns=now, rank=rank,
                    phase=ctx.phase, stage=ctx.stage_name, iteration=ctx.iteration,
                    component_type=ctx.component_type, component_name=ctx.component_name,
                    invocation=ctx.invocation, batch_size=ctx.batch_size, duration_ns=elapsed,
                    error=f"{type(error).__name__}: {error}",
                ), critical=True)
            else:
                size = ctx.batch_size
                recorder.compact(
                    "scope", (status, rank, ctx.phase, ctx.stage_name, ctx.component_type,
                              ctx.component_name, size is not None),
                    (ctx.iteration, ctx.invocation, elapsed, 0) if size is None else
                    (ctx.iteration, ctx.invocation, size, elapsed),
                    now, status != "end",
                )
            if profiler is not None:
                profiler.record(status, ctx, error, now)
            if execution.sink is not None:
                execution.sink(status, ctx, error)

        try:
            with execution_scope(execution, sink=record) as active:
                yield active
        except BaseException as error:
            recorder.record(dict(identity, status="error", error=f"{type(error).__name__}: {error}"),
                            critical=True)
            raise
        else:
            recorder.record(dict(identity, status="end"), critical=True)
