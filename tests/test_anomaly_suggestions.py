"""Advice from captured evidence, and the cases in which none may be given."""

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import pytest

from dl_core.diagnostics.anomalies import render
from dl_core.diagnostics.report import compare_ranks
from dl_core.performance import suggest_measurement

_MS = 10**6


def _step(
    iteration: int, wall: int, *, loader: int = 0, preprocess: int = 1, transfer: int = 1,
    gc: int = 0, cpu: int = 20, work: float | None = None,
) -> dict[str, Any]:
    """Build a captured batch from times in milliseconds."""
    detail: dict[str, Any] = {
        "preprocess_ns": preprocess * _MS, "to_device_ns": transfer * _MS,
        "gc_ns": gc * _MS, "thread_cpu_ns": cpu * _MS,
    }
    if work is not None:
        detail["cuda"] = {"status": "ready", "reason": None, "transfer_ms": 1.0, "work_ms": work}
    return {
        "iteration": iteration, "batch": iteration, "start_ns": iteration, "wall_ns": wall * _MS,
        "data_wait_ns": loader * _MS, "lookahead_wait_ns": 0, "detail": detail,
    }


def _evidence(*steps: dict, kind: str = "repeated", **changes: Any) -> tuple[dict, dict]:
    incident = {
        "rank": 0, "id": 1, "status": "closed", "found": True, "steps": list(steps),
        "alert": {"kind": kind, "phase": "train", "reference_ns": 100 * _MS,
                  "limit_ns": 150 * _MS},
        "possible_interference": [], "also_alerted": [], "records": [4, 5, 6], **changes,
    }
    # A peer's suppressed alerts do not affect this rank's evidence.
    return incident, {"uncertain_ranks": [], "suppressed": {"0": {}, "1": {"cooldown": 2}}}


@pytest.mark.parametrize(("normal", "slow", "measurement", "share", "confidence"), [
    ({}, {"loader": 190}, "loader", 0.95, "medium"),
    ({}, {"preprocess": 181}, "preprocessing", 0.9, "medium"),
    ({}, {"transfer": 121}, "transfer", 0.6, "low"),
    # Collection time is also part of the step, but it is the more specific cause.
    ({}, {"gc": 180, "cpu": 200}, "garbage_collection", 0.9, "medium"),
    ({"work": 80.0}, {"work": 270.0, "cpu": 220}, "device", 0.95, "medium"),
    ({"work": 80.0}, {"work": 80.0, "cpu": 200}, "cpu", 0.9, "medium"),
    ({"work": 80.0}, {"work": 80.0}, "waiting", 1, "medium"),
    # Without CUDA times, waiting for a GPU cannot be ruled out.
    ({}, {"cpu": 200}, "cpu", 0.9, "low"),
    ({}, {}, "waiting", 1, "low"),
])
def test_largest_part_of_the_added_time_selects_the_measurement(
    normal: dict, slow: dict, measurement: str, share: float, confidence: str,
) -> None:
    incident, anomalies = _evidence(_step(67, 100, **normal), _step(68, 300, **slow))
    before = deepcopy((incident, anomalies))
    result = suggest_measurement(incident, anomalies)
    assert (incident, anomalies) == before
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert (result["measurement"], result["confidence"]) == (measurement, confidence)
    assert result["reason"] is None and len(result["limitations"]) == 2
    source = result["source"]
    assert source["share"] == share and source["added_ns"] == 200 * _MS
    assert source["slow"] == [{"iteration": 68, "batch": 68}]
    assert source["normal"] == {"iteration": 67, "batch": 67}
    assert source["records"] == [4, 5, 6]


def test_alerts_on_other_ranks_lower_the_confidence() -> None:
    result = suggest_measurement(*_evidence(
        _step(67, 100), _step(68, 300, loader=190), also_alerted=[1],
    ))
    assert (result["measurement"], result["confidence"]) == ("loader", "low")
    assert "Other ranks" in result["limitations"][-1]


def test_drift_only_suggests_what_both_batches_can_explain() -> None:
    result = suggest_measurement(*_evidence(
        _step(51, 130, loader=25), _step(52, 130, loader=28), kind="drift",
    ))
    assert (result["measurement"], result["confidence"]) == ("loader", "low")
    assert result["source"]["normal"] is None and result["source"]["share"] == 0.833
    assert "No normal batch" in result["limitations"][0]
    # The training step has no baseline, so it is never blamed for drift.
    assert result["source"]["shares"].keys() == {"loader", "garbage_collection"}

    for walls, second, reason in (((130, 130), 5, "unclear"), ((130, 110), 25, "insufficient")):
        result = suggest_measurement(*_evidence(
            _step(51, walls[0], loader=25), _step(52, walls[1], loader=second), kind="drift",
        ))
        assert result["reason"] == reason


@pytest.mark.parametrize(("incident_changes", "anomaly_changes", "reason"), [
    ({"id": None, "status": "spike", "steps": []}, {}, "insufficient"),
    ({"found": False}, {}, "insufficient"),
    ({"steps": [_step(68, 300, loader=190)]}, {}, "insufficient"),
    ({"status": "incomplete"}, {}, "interrupted"),
    ({"status": "interrupted"}, {}, "interrupted"),
    ({"status": "unrecorded"}, {}, "interrupted"),
    ({}, {"suppressed": {"0": None}}, "interrupted"),
    # The local rank finished, but a peer's records stop early or are unusable.
    ({}, {"suppressed": {"0": {}, "1": None}}, "interrupted"),
    ({}, {"suppressed": {"0": {}, "1": "unknown"}}, "interrupted"),
    ({}, {"suppressed": {"1": {}}}, "interrupted"),
    ({}, {"suppressed": {"0": {"cooldown": 1}}}, "suppressed"),
    ({}, {"uncertain_ranks": [1]}, "missing_records"),
    ({"alert": None}, {}, "missing_records"),
    ({"possible_interference": [{"rank": 1, "id": 1, "end_known": True}]}, {}, "interference"),
    ({"possible_interference": None}, {}, "interference"),
    ({"steps": [_step(67, 100), _step(68, 300, loader=80, preprocess=41, transfer=41)]}, {},
     "unclear"),
])
def test_weak_evidence_gives_no_suggestion(
    incident_changes: dict, anomaly_changes: dict, reason: str,
) -> None:
    incident, anomalies = _evidence(
        _step(67, 100), _step(68, 300, loader=190), **incident_changes,
    )
    result = suggest_measurement(incident, anomalies | anomaly_changes)
    assert (result["measurement"], result["reason"]) == (None, reason)
    assert result["message"] and result["confidence"] is None and result["source"] is None


@pytest.mark.parametrize("damage", [
    {"wall_ns": "300"}, {"wall_ns": float("nan")}, {"wall_ns": 10**400}, {"wall_ns": None},
    {"wall_ns": 120 * _MS},  # Not slow, although it was captured as the slow batch.
    {"data_wait_ns": -1}, {"lookahead_wait_ns": True}, {"detail": None},
    {"detail": {"cuda": {"status": "ready", "work_ms": None}}},
])
def test_damaged_batches_are_reported_as_malformed(damage: dict) -> None:
    slow = _step(68, 300, loader=190) | damage
    result = suggest_measurement(*_evidence(_step(67, 100), slow))
    assert (result["measurement"], result["reason"]) == (None, "malformed")


def test_damaged_sections_are_reported_as_malformed() -> None:
    incident, anomalies = _evidence(_step(67, 100), _step(68, 300))
    for damaged in (
        (None, anomalies), ({}, anomalies), (incident, {}), (incident, None),
        (incident | {"steps": None}, anomalies),
        (incident | {"alert": incident["alert"] | {"kind": "other"}}, anomalies),
    ):
        assert suggest_measurement(*damaged)["reason"] == "malformed"


def _alert(iteration: int, kind: str = "repeated", **fields: Any) -> dict[str, Any]:
    return {
        "kind": kind, "phase": "train", "iteration": iteration, "batch": iteration, "updates": 1,
        "size": 8, "observed_ns": 300 * _MS, "reference_ns": 100 * _MS, "limit_ns": 150 * _MS,
        "slow": 3, "eligible": 40, "lost": 0.125, **fields,
    }


def _investigation(iteration: int, attempts: int, *steps: dict) -> list[dict[str, Any]]:
    return [{"kind": "anomaly", "id": 1, **event} for event in (
        {"status": "open", "alert": _alert(iteration, first_iteration=12)},
        {"status": "captured", "attempts": attempts, "found": True, "steps": list(steps)},
        {"status": "closed", "reason": None},
    )]


@pytest.mark.parametrize(("peer", "finished", "reason"), [
    ([{"kind": "anomaly", "status": "spike", "alert": _alert(51, "spike")}], True, None),
    ([{"kind": "anomaly", "status": "spike", "alert": _alert(51, "spike")}], False, "interrupted"),
    (_investigation(51, 17), True, "interference"),
    (_investigation(60, 10), True, "interference"),  # Armed later, during the capture.
    (_investigation(80, 10), True, None),
])
def test_peer_records_decide_whether_a_finished_rank_gets_a_suggestion(
    peer: list[dict], finished: bool, reason: str | None,
) -> None:
    end = {"kind": "session", "status": "end", "world_size": 2}
    local = _investigation(51, 17, _step(67, 100), _step(68, 300, loader=190))
    incident = compare_ranks({
        0: [*local, end], 1: [*peer, end] if finished else peer,
    })["anomalies"]["incidents"][0]
    advice = incident["suggestion"]
    assert advice["reason"] == reason
    if reason is None:
        # A spike collects no detail. It only lowers the confidence.
        assert advice["measurement"] == "loader"
        assert advice["confidence"] == ("low" if incident["also_alerted"] else "medium")
        assert incident["also_alerted"] == ([1] if peer[0]["status"] == "spike" else [])


@pytest.mark.parametrize("suppressed", [False, True])
def test_report_shows_the_suggestion_or_why_there_is_none(
    tmp_path: Path, suppressed: bool,
) -> None:
    events = _investigation(51, 17, _step(67, 100), _step(68, 300, loader=190))
    if suppressed:
        events.append({"kind": "anomaly", "status": "suppressed", "counts": {"cooldown": 1}})
    anomalies = compare_ranks({0: [
        *events, {"kind": "session", "status": "end", "world_size": 1},
    ]})["anomalies"]
    advice = anomalies["incidents"][0]["suggestion"]
    html = "".join(render(anomalies, tmp_path))
    if suppressed:
        assert advice["reason"] == "suppressed"
        assert "No measurement suggested (suppressed)." in html
    else:
        assert advice["measurement"] == "loader"
        assert "Suggested next measurement (loader, medium confidence)" in html
        assert "Based on iteration 68, batch 68, compared with iteration 67, batch 67." in html
        assert "can explain 95% of the added time" in html and advice["limitations"][0] in html
