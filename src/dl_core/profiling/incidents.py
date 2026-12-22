"""Bounded anomaly evidence, recorded only after the detector raises an alert."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .detector import batch_group

if TYPE_CHECKING:
    from .profiler import Profiler

_BEFORE = 32
_ATTEMPTS = 32
_AFTER = 8
_COOLDOWN = 1000
_INVESTIGATIONS = 3
_SPIKES = 5


def new_incidents() -> dict[str, Any]:
    """Return empty investigation state for one rank and session."""
    return {
        "active": None, "opened": 0, "spikes": 0, "ready_at": 0, "suppressed": {},
        "awaiting": {},  # Captured batch start times whose CUDA results are pending.
    }


def _write(profile: Profiler, status: str, *, kind: str = "anomaly", **fields: Any) -> None:
    # Critical definitions reach the file immediately and survive a process crash.
    if profile.recorder is not None:
        profile.recorder.record(
            {"kind": kind, "status": status, "rank": profile.rank, **fields}, critical=True,
        )


def handle_alert(profile: Profiler, alert: dict[str, Any]) -> None:
    """Save a spike, open an investigation, or count why the alert was suppressed."""
    state = profile.incidents
    spike = alert["kind"] == "spike"
    reason = None
    if state["active"] is not None:
        reason = "active"
    elif spike and state["spikes"] == _SPIKES:
        reason = "spike_limit"
    elif not spike and state["opened"] == _INVESTIGATIONS:
        reason = "investigation_limit"
    elif not spike and alert["iteration"] < state["ready_at"]:
        reason = "cooldown"
    if reason is not None:
        state["suppressed"][reason] = state["suppressed"].get(reason, 0) + 1
        return

    # Ranks can compare a whole evaluation, but never its local batch indices.
    evaluation = None
    if profile.evaluation is not None and profile.evaluation["row"]["phase"] == alert["phase"]:
        evaluation = profile.evaluation["row"]["evaluation"]
    before = list(profile.summaries[alert["phase"]])[-_BEFORE:]
    if spike:
        state["spikes"] += 1
        _write(profile, "spike", evaluation=evaluation, alert=alert, before=before)
        return
    state["opened"] += 1
    state["active"] = {
        "id": state["opened"], "alert": alert, "armed": True, "attempts": 0,
        "steps": [], "after": [],
    }
    _write(profile, "open", id=state["opened"], evaluation=evaluation, alert=alert, before=before)


def observe_incident(profile: Profiler, summary: dict[str, Any]) -> None:
    """Advance the active investigation with a completed batch from its phase."""
    active = profile.incidents["active"]
    if active is None:
        return
    clean = not (summary["traced"] or summary["boundary"])
    if not active["armed"]:
        if clean:
            active["after"].append(summary)
            if len(active["after"]) == _AFTER:
                close_incident(profile)
        return

    alert = active["alert"]
    active["attempts"] += 1
    found = False
    if clean and batch_group(summary) == (alert["phase"], alert["updates"], alert["size"]):
        if alert["kind"] == "drift":
            active["steps"].append(summary)
            found = len(active["steps"]) == 2
        elif summary["wall_ns"] > alert["limit_ns"]:
            active["steps"].append(summary)
            found = True
        else:
            # Keep only the nearest normal batch for comparison.
            active["steps"] = [summary]
    if found or active["attempts"] == _ATTEMPTS:
        _disarm(profile, active, found)


def _disarm(profile: Profiler, active: dict[str, Any], found: bool) -> None:
    active["armed"] = False
    for step in active["steps"]:
        cuda = step.get("detail", {}).get("cuda")
        if cuda is not None and cuda["status"] == "pending":
            profile.incidents["awaiting"][step["start_ns"]] = active["id"]
    _write(profile, "captured", id=active["id"], attempts=active["attempts"],
           found=found, steps=active["steps"])


def publish_markers(profile: Profiler, item: dict[str, Any]) -> None:
    """Record a CUDA result that arrived after its batch was captured.

    Join on rank and ``start_ns``. Evaluation can repeat an iteration and batch.
    """
    incident = profile.incidents["awaiting"].pop(item["start_ns"], None)
    if incident is not None:
        _write(profile, "cuda", id=incident, phase=item["phase"], iteration=item["iteration"],
               batch=item["batch"], start_ns=item["start_ns"], cuda=item["row"])


def close_incident(profile: Profiler, reason: str | None = None) -> None:
    """Finish the active investigation. A reason marks its evidence as incomplete."""
    state = profile.incidents
    active = state["active"]
    if active is None:
        return
    if active["armed"]:
        _disarm(profile, active, False)
    state["active"] = None
    last = profile.summaries[active["alert"]["phase"]][-1]
    state["ready_at"] = last["iteration"] + _COOLDOWN
    _write(profile, "closed" if reason is None else "incomplete",
           id=active["id"], reason=reason, after=active["after"])


def write_evaluation(profile: Profiler, status: str, reason: str | None = None) -> None:
    """Record the open evaluation, which stays open only after its ``local`` totals."""
    row = profile.evaluation["row"]
    if status != "local":
        profile.evaluation = None
    _write(profile, status, kind="evaluation", reason=reason, **row)


def end_incidents(profile: Profiler, reason: str) -> None:
    """Close evidence at the end of a session and retain suppression counts."""
    close_incident(profile, reason)
    if profile.evaluation is not None:
        write_evaluation(profile, "incomplete", reason)
    if profile.incidents["suppressed"]:
        _write(profile, "suppressed", counts=profile.incidents["suppressed"])
