"""Temporary host detail for the few batches an investigation watches."""

from __future__ import annotations

import gc
import time
from typing import TYPE_CHECKING, Any

try:
    import resource
except ImportError:  # Windows
    resource = None

if TYPE_CHECKING:
    from .profiler import Profiler

_COUNTERS = (
    "thread_cpu_ns", "minor_faults", "major_faults",
    "voluntary_switches", "involuntary_switches",
)


def _read() -> tuple[int | None, ...]:
    """Read counters for this thread, using None where the platform lacks support."""
    cpu = None
    usage: tuple[int | None, ...] = (None,) * 4
    try:
        cpu = time.thread_time_ns()
    except (AttributeError, OSError):
        pass
    try:
        row = resource.getrusage(resource.RUSAGE_THREAD)
        usage = row.ru_minflt, row.ru_majflt, row.ru_nvcsw, row.ru_nivcsw
    except (AttributeError, OSError, ValueError):
        pass
    return cpu, *usage


def start_detail(profile: Profiler) -> None:
    """Watch the current thread and process-wide garbage collection."""
    row = {"gc_ns": 0, "gc_count": 0, "preprocess_ns": None, "to_device_ns": None}
    detail: dict[str, Any] = {
        "row": row, "mark": 0, "gc_start": None, "cuda": None, "counters": _read(),
    }

    def observe_gc(phase: str, info: dict[str, int]) -> None:
        now = time.monotonic_ns()
        if phase == "start":
            detail["gc_start"] = now
        elif detail["gc_start"] is not None:
            row["gc_ns"] += now - detail["gc_start"]
            row["gc_count"] += 1
            detail["gc_start"] = None

    detail["callback"] = observe_gc
    profile.detail = detail
    gc.callbacks.append(observe_gc)


def stop_detail(profile: Profiler) -> dict[str, int | None]:
    """Remove the global callback first, then return the differences."""
    detail = profile.detail
    profile.detail = None
    callback = detail.pop("callback")
    if callback in gc.callbacks:
        gc.callbacks.remove(callback)
    row = detail["row"]
    for name, start, end in zip(_COUNTERS, detail["counters"], _read()):
        row[name] = None if start is None or end is None else end - start
    return row
