"""Opt-in summaries of recent batches, recorded only as evidence for an anomaly."""

from __future__ import annotations

from itertools import islice
from time import monotonic_ns
from typing import Any

from dl_core.execution import TrainingState

from .detail import start_detail, stop_detail
from .detector import check_batch
from .incidents import close_incident, handle_alert, observe_incident
from .markers import finish_markers, mark_stream, poll_markers, start_markers
from .profiler import _active


def begin_batch(phase: str, index: int, state: TrainingState) -> dict[str, Any] | None:
    """Open one loop pass, or return None unless anomaly summaries are enabled."""
    profile = _active.get()
    if profile is None or profile.summaries is None:
        return None
    if profile.detail is not None:
        stop_detail(profile)  # The previous batch was interrupted before closing.
    active = profile.incidents["active"]
    if active is not None and active["alert"]["phase"] != phase:
        close_incident(profile, "phase")
        active = None
    profile.open_batch = {
        "phase": phase, "iteration": state.iteration, "batch": index,
        "start_ns": monotonic_ns(), "wall_ns": 0,
        "data_wait_ns": 0, "lookahead_wait_ns": 0,
        "rows": None, "elements": None,
        # Holds the starting count until the batch closes with the difference.
        "updates": sum((*state.optimizer_steps.values(), *state.skipped_steps.values())),
        "boundary": index == 0, "traced": False,
    }
    if active is not None and active["armed"]:
        profile.open_batch["armed"] = True
        # Cycle starts are never compared. Skipping them also keeps newly forked
        # loader workers from inheriting the garbage collection callback.
        if index:
            start_detail(profile)
            profile.detail["cuda"] = start_markers(profile)
    return profile.open_batch


def mark_batch(name: str | None = None) -> None:
    """Charge host time since the previous mark to a stage of a watched batch."""
    profile = _active.get()
    if profile is None or profile.detail is None:
        return
    now = monotonic_ns()
    if name is not None:
        profile.detail["row"][name] = now - profile.detail["mark"]
        if profile.detail["cuda"] is not None:
            mark_stream(profile.detail["cuda"])
            now = monotonic_ns()  # Keep marker submission out of the next stage.
    profile.detail["mark"] = now


def observe_batch(batch: Any, rows: int) -> None:
    """Add size metadata. Later input waits in this pass belong to the next batch."""
    profile = _active.get()
    if profile is None or profile.open_batch is None:
        return
    from .lineage import _tensors

    profile.open_batch["rows"] = rows
    profile.open_batch["elements"] = sum(
        tensor.numel() for _, tensor in islice(_tensors(batch), 64)
    )


def end_batch(
    summary: dict[str, Any] | None, state: TrainingState, *, boundary: bool = False
) -> None:
    """Keep a completed batch. Drop empty passes and any interrupted by another phase."""
    if summary is None:
        return
    profile = _active.get()
    if profile is None or profile.open_batch is not summary:
        return
    profile.open_batch = None
    detail = markers = None
    if profile.detail is not None:
        markers = profile.detail["cuda"]
        if markers is not None and summary["rows"] is not None:
            mark_stream(markers)
        detail = stop_detail(profile)
    if summary["rows"] is None:
        return
    summary["wall_ns"] = monotonic_ns() - summary["start_ns"]
    if detail is not None:
        summary["detail"] = detail
        if markers is not None:
            finish_markers(profile, summary, markers)
    if profile.markers:
        poll_markers(profile)
    summary["boundary"] |= boundary
    # Count successful and skipped updates. Zero means gradients are pending,
    # None means that no optimizer activity was observed.
    updates = sum((*state.optimizer_steps.values(), *state.skipped_steps.values()))
    updates -= summary["updates"]
    pending = summary["phase"] == "train" and any(state.accumulation_steps.values())
    summary["updates"] = updates if updates or pending else None
    profile.summaries[summary["phase"]].append(summary)
    observe_incident(profile, summary)
    alert = check_batch(profile.detector, summary)
    if alert is not None:
        profile.alerts.append(alert)
        handle_alert(profile, alert)
