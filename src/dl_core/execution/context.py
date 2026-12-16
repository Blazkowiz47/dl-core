"""Context-local identity and optional event reporting for ordinary training."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from itertools import count
from typing import Any

from .state import TrainingState


@dataclass(frozen=True, kw_only=True)
class ExecutionContext:
    """Identity of the active call, with a live view of trainer progress."""

    run_id: str = ""
    attempt_id: str = ""
    global_rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    phase: str = ""
    stage_name: str | None = None
    component_type: str | None = None
    component_name: str | None = None
    callback_scope: str | None = None
    invocation: int = 0
    batch_size: int | None = None
    state: TrainingState | None = field(default=None, repr=False, compare=False)
    sink: Callable[[str, ExecutionContext, BaseException | None], None] | None = field(
        default=None, repr=False, compare=False
    )
    _invocations: Iterator[int] = field(
        default_factory=lambda: count(1), repr=False, compare=False
    )
    _iteration: int = field(default=0, repr=False)

    @property
    def iteration(self) -> int:
        """Return the live iteration or the iteration captured for async work."""
        return self.state.iteration if self.state is not None else self._iteration

    def snapshot(self) -> ExecutionContext:
        """Capture call identity without retaining the trainer state or listener."""
        return replace(self, state=None, sink=None, _iteration=self.iteration)

    def stage(self, name: str) -> AbstractContextManager[ExecutionContext]:
        """Label a block while preserving this run's active phase and component."""
        active = current_context()
        if active is None or active._invocations is not self._invocations:
            active = self
        return execution_scope(active, stage_name=name)


_current: ContextVar[ExecutionContext | None] = ContextVar("dl_core_execution", default=None)


def current_context() -> ExecutionContext | None:
    """Return the innermost active execution context in this task."""
    return _current.get()


@contextmanager
def execution_scope(
    context: ExecutionContext | None = None, **changes: Any
) -> Iterator[ExecutionContext]:
    """Bind a run or override selected fields of the enclosing call."""
    active = context or _current.get() or ExecutionContext()
    if changes:
        inherited = vars(active)
        if not changes.keys() <= inherited.keys():
            raise TypeError(f"Unknown execution fields: {sorted(changes.keys() - inherited.keys())}")
        if "component_type" in changes and "invocation" not in changes:
            changes["invocation"] = next(active._invocations)
        # This hot path only copies fields. Avoid dataclasses.replace walking
        # every field and repeating frozen initialization at each boundary.
        active = object.__new__(ExecutionContext)
        object.__setattr__(active, "__dict__", inherited | changes)

    token = _current.set(active)
    sink = active.sink
    try:
        if sink is None:
            yield active
            return
        sink("begin", active, None)
        try:
            yield active
        except BaseException as error:
            try:
                sink("exception", active, error)
            except Exception as sink_error:
                raise error from sink_error
            raise
        else:
            sink("end", active, None)
    finally:
        _current.reset(token)
