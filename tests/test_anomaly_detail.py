"""Temporary host detail: values, platform gaps and guaranteed cleanup."""

from collections.abc import Iterator
import gc
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from dl_core.core import TRAINER_REGISTRY
from dl_core.execution import TrainingState
from dl_core.profiling import Profiler, begin_batch, end_batch, mark_batch, observe_batch
from dl_core.profiling import detail as host_detail
from dl_core.profiling.detail import start_detail, stop_detail
from dl_core.profiling.detector import batch_group
from dl_core.profiling.incidents import handle_alert

from test_training_workflows import workflow  # noqa: F401

_CLOCK = "dl_core.profiling.anomalies.monotonic_ns"


@pytest.fixture(autouse=True)
def no_leaked_callbacks() -> Iterator[None]:
    before = list(gc.callbacks)
    yield
    assert gc.callbacks == before


def _complete(index: int) -> dict[str, Any]:
    state = TrainingState(iteration=index)
    summary = begin_batch("train", index, state)
    observe_batch({"x": torch.ones(4)}, 4)
    end_batch(summary, state)
    return summary


def _alert(summary: dict[str, Any]) -> dict[str, Any]:
    phase, updates, size = batch_group(summary)
    return {
        "kind": "repeated", "phase": phase, "iteration": summary["iteration"],
        "updates": updates, "size": size, "limit_ns": 10**18,
    }


def _arm(profile: Profiler) -> None:
    handle_alert(profile, _alert(_complete(1)))


def test_counters_are_differences_and_gc_is_timed(monkeypatch: pytest.MonkeyPatch) -> None:
    readings = iter([(100, 1, 2, 3, 4), (150, 6, 2, 5, 14)])
    monkeypatch.setattr(host_detail, "_read", readings.__next__)
    enabled = gc.isenabled()
    gc.disable()
    try:
        profile = SimpleNamespace(detail=None)
        start_detail(profile)
        gc.collect()
        row = stop_detail(profile)
    finally:
        if enabled:
            gc.enable()
    assert row.pop("gc_ns") > 0
    assert row == {
        "gc_count": 1, "preprocess_ns": None, "to_device_ns": None, "thread_cpu_ns": 50,
        "minor_faults": 5, "major_faults": 0, "voluntary_switches": 2, "involuntary_switches": 10,
    }
    assert profile.detail is None


def _unsupported(kind: int) -> None:
    raise ValueError("unsupported")


@pytest.mark.parametrize("resource", [
    None, SimpleNamespace(), SimpleNamespace(RUSAGE_THREAD=1, getrusage=_unsupported),
])
def test_missing_platform_counters_are_none(monkeypatch: pytest.MonkeyPatch, resource: Any) -> None:
    monkeypatch.setattr(host_detail, "resource", resource)
    monkeypatch.setattr(host_detail, "time", SimpleNamespace(monotonic_ns=time.monotonic_ns))
    profile = SimpleNamespace(detail=None)
    start_detail(profile)
    row = stop_detail(profile)
    assert all(row[name] is None for name in host_detail._COUNTERS)


def test_only_watched_batches_collect_detail(tmp_path: Path) -> None:
    before = list(gc.callbacks)
    with Profiler(tmp_path, anomalies=True) as profile:
        _arm(profile)
        assert "detail" not in profile.summaries["train"][-1]
        start = _complete(0)
        assert start["armed"] and "detail" not in start
        watched = _complete(2)
        assert watched["armed"] and set(host_detail._COUNTERS) < watched["detail"].keys()
        assert gc.callbacks == before and profile.detail is None


def test_marks_split_preparation_only_while_watching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail() -> int:
        raise AssertionError("unwatched marks must not read the clock")

    monkeypatch.setattr(_CLOCK, fail)
    mark_batch("preprocess_ns")  # No active profiler.
    with Profiler(tmp_path / "off"):
        mark_batch("preprocess_ns")

    monkeypatch.setattr(_CLOCK, lambda: 0)
    with Profiler(tmp_path / "on", anomalies=True) as profile:
        _arm(profile)
        begin_batch("train", 2, TrainingState())
        monkeypatch.setattr(_CLOCK, iter([10, 40, 45]).__next__)
        mark_batch()
        mark_batch("preprocess_ns")
        mark_batch("to_device_ns")
        row = profile.detail["row"]
        assert (row["preprocess_ns"], row["to_device_ns"]) == (30, 5)


@pytest.mark.parametrize("ending", ["empty", "phase", "exit", "error"])
def test_unfinished_batches_remove_the_callback(tmp_path: Path, ending: str) -> None:
    before = list(gc.callbacks)
    state = TrainingState(iteration=2)
    try:
        with Profiler(tmp_path, anomalies=True) as profile:
            _arm(profile)
            summary = begin_batch("train", 2, state)
            assert len(gc.callbacks) == len(before) + 1
            if ending == "empty":
                end_batch(summary, state)
            elif ending == "phase":
                begin_batch("validation", 0, state)
                end_batch(summary, state)
            elif ending == "error":
                raise RuntimeError("stopped")
            if ending != "exit":
                assert gc.callbacks == before
    except RuntimeError:
        assert ending == "error"
    assert gc.callbacks == before and profile.detail is None


def test_trainer_times_preparation_in_training_and_evaluation(
    workflow: dict[str, Any], monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    profiles, fired = [], set()

    class Captured(Profiler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            profiles.append(self)

    def alert_once(detector: dict, summary: dict) -> dict | None:
        if summary["phase"] in fired:
            return None
        fired.add(summary["phase"])
        return _alert(summary)

    monkeypatch.setattr("dl_core.profiling.Profiler", Captured)
    monkeypatch.setattr("dl_core.profiling.anomalies.check_batch", alert_once)
    monkeypatch.setattr("dl_core.profiling.incidents._COOLDOWN", 0)
    workflow["diagnostics"] = {"profile": {"anomalies": True}}
    workflow["trainer"]["two_losses"]["validation_frequency"] = 0
    TRAINER_REGISTRY.get("two_losses", workflow).run()
    profile, = profiles
    watched = [
        row for phase in ("train", "validation") for row in profile.summaries[phase]
        if "detail" in row
    ]
    assert [(row["phase"], row["batch"]) for row in watched] == [
        ("train", 1), ("train", 2), ("validation", 1),
    ]
    for row in watched:
        spent = row["detail"]["preprocess_ns"] + row["detail"]["to_device_ns"]
        assert 0 < spent < row["wall_ns"]
