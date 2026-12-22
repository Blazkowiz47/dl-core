"""Opt-in summaries of recent batches, recorded only as evidence for an anomaly."""

from __future__ import annotations

from itertools import islice
from time import monotonic_ns
from typing import Any

from dl_core.execution import TrainingState

from .detector import check_batch
from .incidents import close_incident, handle_alert, observe_incident
from .profiler import _active


def begin_batch(phase: str, index: int, state: TrainingState) -> dict[str, Any] | None:
    """Open one loop pass, or return None unless anomaly summaries are enabled."""
    profile = _active.get()
    if profile is None or profile.summaries is None:
        return None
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
    return profile.open_batch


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
    if summary["rows"] is None:
        return
    summary["wall_ns"] = monotonic_ns() - summary["start_ns"]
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
