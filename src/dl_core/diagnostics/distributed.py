"""Observe public torch.distributed boundaries without issuing collectives."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import inspect
import sys
from threading import Lock
from time import monotonic_ns
from typing import Any

import torch
import torch.distributed as dist

from dl_core.execution import ExecutionContext, current_context

_OPERATIONS = (
    "all_reduce", "reduce", "broadcast", "barrier", "monitored_barrier",
    "all_gather", "all_gather_into_tensor", "all_gather_single", "gather",
    "scatter", "reduce_scatter", "reduce_scatter_tensor", "reduce_scatter_single",
    "all_to_all", "all_to_all_single", "all_gather_object", "gather_object",
    "scatter_object_list", "broadcast_object_list",
)
_site = ContextVar[str]("collective_site", default="")
_fields = ContextVar[tuple]("metric_fields", default=())
_active = ContextVar("collective_observer", default=None)
_patch_lock = Lock()
_users = 0
_patches: dict[str, Callable] = {}


@contextmanager
def collective_site(
    name: str, *, fields: tuple[str, ...] = (), evaluation: int | str | None = None,
) -> Iterator[None]:
    """Identify a logical operation such as a manager's named metric output."""
    token = _site.set(name)
    marker = _fields.set((fields, evaluation) if fields else ())
    try:
        yield
    finally:
        _fields.reset(marker)
        _site.reset(token)


def _wrap(name: str, original: Callable) -> Callable:
    signature = inspect.signature(original)

    @wraps(original)
    def observe(*args: Any, **kwargs: Any) -> Any:
        observer = _active.get()
        if observer is None:
            return original(*args, **kwargs)

        # An object collective may call several public tensor operations.
        token = _active.set(None)
        try:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            caller = sys._getframe(1)
            source = f"{caller.f_globals.get('__name__')}.{caller.f_code.co_name}:{caller.f_lineno}"
            del caller
            event = observer.enter(name, source, bound.arguments)
            try:
                result = original(*args, **kwargs)
            except BaseException as error:
                observer.finish(event, "error", error)
                raise
            observer.finish(event, "return")
            if event["async_op"] and hasattr(result, "get_future"):
                def complete(future: Any) -> None:
                    try:
                        future.value()
                    except Exception as error:
                        observer.finish(event, "error", error)
                    else:
                        observer.finish(event, "complete")

                try:
                    result.get_future().then(complete)
                except (RuntimeError, NotImplementedError):
                    # Work.get_future is backend dependent. Never call wait().
                    pass
            return result
        finally:
            _active.reset(token)

    return observe


class _Observer:
    def __init__(self, record: Callable, profiler: Any = None) -> None:
        self.record = record
        self.profiler = profiler
        self.sequences: Counter[str] = Counter()
        self.lock = Lock()
        self.closed = False

    def enter(self, operation: str, source: str, args: dict) -> dict:
        context = current_context()
        if context is None:
            context = ExecutionContext(
                global_rank=dist.get_rank() if dist.is_initialized() else 0,
                world_size=dist.get_world_size() if dist.is_initialized() else 1,
            )
        group = args.get("group")
        if group is None or group is dist.group.WORLD:
            members = list(range(context.world_size))
            group_id = "world"
        else:
            try:
                members = dist.get_process_group_ranks(group)
                group_id = f"group:{group.group_name}"
            except (AttributeError, KeyError, RuntimeError, ValueError):
                members = []
                group_id = "unknown"
        self.sequences[group_id] += 1
        event = {
            "kind": "collective", "rank": context.global_rank,
            "group": group_id, "members": members,
            "group_seq": self.sequences[group_id], "operation": operation,
            "iteration": context.iteration, "invocation": context.invocation,
            "phase": context.phase, "stage": context.stage_name,
            "component_type": context.component_type,
            "component_name": context.component_name,
            "site": _site.get() or source, "source": source,
            "async_op": args.get("async_op", False),
        }
        if binding := _fields.get():
            event["metric_fields"], event["evaluation"] = binding
        if "op" in args:
            event["op"] = str(args["op"])
        for key in ("src", "dst", "group_src", "group_dst"):
            if args.get(key) is not None:
                event[key] = args[key]
        for key in ("tensor", "input_tensor", "input", "output"):
            tensor = args.get(key)
            if isinstance(tensor, torch.Tensor):
                event.update(shape=list(tensor.shape), dtype=str(tensor.dtype),
                             device=tensor.device.type)
                break
        event["time_ns"] = monotonic_ns()
        self.record({**event, "status": "enter"}, critical=True)
        if self.profiler is not None and self.profiler.step is not None:
            sources = self.profiler.step.collective(event, args)
            if sources:
                self.record({
                    "kind": "collective_input", "rank": context.global_rank,
                    "group": group_id, "group_seq": event["group_seq"], "site": event["site"],
                    "iteration": context.iteration, "invocation": context.invocation,
                    "sources": sources, "time_ns": monotonic_ns(),
                }, critical=True)
        return event

    def finish(self, event: dict, status: str, error: BaseException | None = None) -> None:
        # A future may resolve on a backend thread after scope exit.
        with self.lock:
            if self.closed:
                return
            now = monotonic_ns()
            # Put duration before static integer arguments so the four inline
            # counters hold duration, group sequence, iteration and invocation.
            fields = {"duration_ns": now - event["time_ns"], **event, "status": status}
            fields["time_ns"] = now
            if error is not None:
                fields["error"] = f"{type(error).__name__}: {error}"
            self.record(fields, critical=True)


@contextmanager
def observe_collectives(record: Callable, profiler: Any = None) -> Iterator[None]:
    """Install shared wrappers only while at least one recording scope is active."""
    global _users
    observer = _Observer(record, profiler)
    with _patch_lock:
        if not _users and dist.is_available():
            wrappers = {
                name: _wrap(name, getattr(dist, name))
                for name in _OPERATIONS if hasattr(dist, name)
            }
            for name, wrapper in wrappers.items():
                setattr(dist, name, wrapper)
            _patches.update(wrappers)
        _users += 1
    token = _active.set(observer)
    try:
        yield
    finally:
        _active.reset(token)
        with observer.lock:
            observer.closed = True
        with _patch_lock:
            _users -= 1
            if not _users:
                for name, wrapper in _patches.items():
                    if getattr(dist, name) is wrapper:
                        setattr(dist, name, wrapper.__wrapped__)
                _patches.clear()
