"""Asynchronous timestamps on the current CUDA stream for watched batches.

Elapsed times lie between two points in one stream. They include launch gaps and
idle time, so they do not measure how long a kernel or the device was busy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from .incidents import publish_markers

if TYPE_CHECKING:
    from .profiler import Profiler

_PENDING = 32


def start_markers(profile: Profiler) -> dict[str, Any] | None:
    """Prepare one batch, or explain in its row why it cannot be measured."""
    if not profile.cuda_requested:
        return None
    row = {"status": "pending", "reason": None, "transfer_ms": None, "work_ms": None}
    # Diagnostics must not create a CUDA context for a CPU run.
    if not (profile.cuda and torch.cuda.is_initialized()):
        row.update(status="unsupported", reason="cuda_unavailable")
    elif len(profile.markers) >= _PENDING:
        row.update(status="incomplete", reason="pending_limit")
    return {"row": row, "stream": None, "events": []}


def mark_stream(markers: dict[str, Any]) -> None:
    """Record a timestamp, or give up if the batch has moved to another stream."""
    row = markers["row"]
    if row["status"] != "pending":
        return
    try:
        stream = torch.cuda.current_stream()
        if markers["stream"] is None:
            markers["stream"] = stream
        if stream != markers["stream"]:
            row.update(status="incomplete", reason="stream_changed")
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        markers["events"].append(event)
    except RuntimeError:
        row.update(status="incomplete", reason="cuda_error")


def finish_markers(profile: Profiler, summary: dict[str, Any], markers: dict[str, Any]) -> None:
    """Attach the row now and queue only its events and batch identity."""
    row = summary["detail"]["cuda"] = markers["row"]
    if row["status"] != "pending":
        return
    if len(markers["events"]) != 3:
        row.update(status="incomplete", reason="missing_marker")
        return
    profile.markers.append({
        "phase": summary["phase"], "iteration": summary["iteration"],
        "batch": summary["batch"], "start_ns": summary["start_ns"],
        "row": row, "events": markers["events"],
    })


def poll_markers(profile: Profiler, *, final: bool = False) -> None:
    """Collect completed timestamps. Never wait for the device, even at the end."""
    pending = []
    for item in profile.markers:
        row = item["row"]
        before, moved, end = item["events"]
        try:
            # All three events share a stream, so the last one completes last.
            if end.query():
                row.update(status="ready", transfer_ms=before.elapsed_time(moved),
                           work_ms=moved.elapsed_time(end))
            elif final:
                row.update(status="incomplete", reason="session_end")
            else:
                pending.append(item)
                continue
        except RuntimeError:
            row.update(status="incomplete", reason="cuda_error")
        publish_markers(profile, item)
    profile.markers = pending
