"""Investigation evidence, limits and boundaries with a deterministic clock."""

from collections.abc import Iterable
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from dl_core.diagnostics import read_events
from dl_core.diagnostics.session import Session
from dl_core.execution import ExecutionContext, TrainingState
from dl_core.profiling import Profiler, begin_batch, end_batch, observe_batch
from dl_core.profiling.incidents import close_incident, handle_alert


class _Recorder:
    """Snapshot events as strict JSON, as the real recorder does."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def record(self, event: dict[str, Any], critical: bool = False) -> None:
        assert critical
        self.events.append(json.loads(json.dumps(event, allow_nan=False)))


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    now = [0]
    monkeypatch.setattr("dl_core.profiling.anomalies.monotonic_ns", lambda: now[0])
    return now


def _run(
    clock: list[int], state: TrainingState, walls: Iterable[int],
    phase: str = "train", traced: tuple[int, ...] = (),
) -> None:
    for wall in walls:
        index = state.iteration
        summary = begin_batch(phase, index, state)
        observe_batch({"x": torch.ones(4)}, 4)
        summary["traced"] = index in traced
        clock[0] += wall
        end_batch(summary, state)
        state.iteration += 1


def _periodic(count: int) -> list[int]:
    return [300 if index and index % 17 == 0 else 100 for index in range(count)]


def _statuses(recorder: _Recorder) -> list[str]:
    return [event["status"] for event in recorder.events]


def _iterations(rows: list[dict]) -> list[int]:
    return [row["iteration"] for row in rows]


def test_healthy_batches_write_nothing(tmp_path: Path, clock: list[int]) -> None:
    recorder = _Recorder()
    with Profiler(tmp_path, anomalies=True) as profile:
        profile.recorder = recorder
        _run(clock, TrainingState(), [100] * 300)
    assert recorder.events == []


def test_periodic_slowdown_captures_recurrence_and_neighbour(
    tmp_path: Path, clock: list[int],
) -> None:
    recorder, state = _Recorder(), TrainingState()
    walls = _periodic(200)
    with Profiler(tmp_path, anomalies=True) as profile:
        profile.recorder = recorder
        _run(clock, state, walls[:52])
        assert _statuses(recorder) == ["spike", "spike", "open"]
        _run(clock, state, walls[52:])
    first, _, opened, captured, closed, suppressed = recorder.events
    assert _iterations(first["before"]) == list(range(18))
    assert opened["alert"]["kind"] == "repeated"
    assert _iterations(opened["before"]) == list(range(20, 52))
    assert captured["found"] and captured["attempts"] == 17
    assert _iterations(captured["steps"]) == [67, 68]
    assert all(row["armed"] for row in captured["steps"])
    assert closed["status"] == "closed" and closed["reason"] is None
    assert _iterations(closed["after"]) == list(range(69, 77))
    assert not any("armed" in row for row in closed["after"])
    assert {event["id"] for event in (opened, captured, closed)} == {1}
    assert suppressed["status"] == "suppressed" and suppressed["counts"] == {"cooldown": 1}


def test_drift_captures_the_next_two_batches(tmp_path: Path, clock: list[int]) -> None:
    recorder = _Recorder()
    with Profiler(tmp_path, anomalies=True) as profile:
        profile.recorder = recorder
        _run(clock, TrainingState(), [100] * 40 + [130] * 60)
    opened, captured, closed = recorder.events
    assert opened["alert"]["kind"] == "drift" and opened["alert"]["iteration"] == 50
    assert _iterations(captured["steps"]) == [51, 52]
    assert closed["status"] == "closed"


def test_armed_and_traced_batches_do_not_change_baselines_or_match(
    tmp_path: Path, clock: list[int],
) -> None:
    recorder, state = _Recorder(), TrainingState()
    with Profiler(tmp_path, anomalies=True) as profile:
        profile.recorder = recorder
        _run(clock, state, _periodic(52))
        group, = profile.detector["groups"].values()
        count = group["count"]
        _run(clock, state, [300 if index == 60 else 100 for index in range(52, 84)], traced=(60,))
        assert group["count"] == count
        _run(clock, state, [100] * 8)
    captured, closed = recorder.events[-2:]
    assert not captured["found"] and captured["attempts"] == 32
    assert _iterations(captured["steps"]) == [83]
    assert closed["status"] == "closed"


@pytest.mark.parametrize("reason", ["phase", "session", "error"])
def test_boundaries_mark_evidence_incomplete(
    tmp_path: Path, clock: list[int], reason: str,
) -> None:
    recorder, state = _Recorder(), TrainingState()
    try:
        with Profiler(tmp_path, anomalies=True) as profile:
            profile.recorder = recorder
            _run(clock, state, _periodic(55))
            if reason == "phase":
                _run(clock, state, [100], phase="validation")
            if reason == "error":
                raise RuntimeError("stopped")
    except RuntimeError:
        assert reason == "error"
    captured, incomplete = recorder.events[-2:]
    assert not captured["found"] and _iterations(captured["steps"]) == [54]
    assert incomplete["status"] == "incomplete" and incomplete["reason"] == reason
    assert incomplete["after"] == [] and profile.incidents["active"] is None


def test_session_limits_count_suppressed_alerts(tmp_path: Path, clock: list[int]) -> None:
    recorder = _Recorder()

    def alert(kind: str, iteration: int) -> dict[str, Any]:
        return {"kind": kind, "phase": "train", "iteration": iteration}

    with Profiler(tmp_path, anomalies=True) as profile:
        profile.recorder = recorder
        _run(clock, TrainingState(), [100])
        for _ in range(7):
            handle_alert(profile, alert("spike", 0))
        for index in range(4):
            handle_alert(profile, alert("repeated", 2000 * index))
            if index == 0:
                handle_alert(profile, alert("drift", 0))
            close_incident(profile)
    statuses = _statuses(recorder)
    assert statuses.count("spike") == 5 and statuses.count("open") == 3
    assert recorder.events[-1]["counts"] == {
        "spike_limit": 2, "active": 1, "investigation_limit": 1,
    }


def test_opening_evidence_is_readable_before_the_session_closes(
    tmp_path: Path, clock: list[int],
) -> None:
    directory = tmp_path / "diagnostics/attempt_0/ranks/rank_0"
    with Session(ExecutionContext(), tmp_path, profile={"anomalies": True}):
        _run(clock, TrainingState(), _periodic(52))
        live = [event for event in read_events(directory) if event["kind"] == "anomaly"]
        assert [event["status"] for event in live] == ["spike", "spike", "open"]
        assert live[-1]["critical"] and len(live[-1]["before"]) == 32
    events = [event for event in read_events(directory) if event["kind"] == "anomaly"]
    assert [event["status"] for event in events[3:]] == ["captured", "incomplete"]
    assert events[-1]["reason"] == "session"
