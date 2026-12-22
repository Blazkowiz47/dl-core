"""CUDA stream markers: late results, honest gaps and no synchronization."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from dl_core.execution import TrainingState
from dl_core.profiling import Profiler, begin_batch, end_batch, mark_batch, observe_batch
from dl_core.profiling.detector import batch_group
from dl_core.profiling.incidents import handle_alert
from dl_core.profiling.markers import poll_markers

from test_anomaly_incidents import _Recorder


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A stream clock controlled by the test. Any synchronization fails."""
    device = SimpleNamespace(now=0.0, done=False, stream="main", failed=False, events=0)

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            assert enable_timing
            device.events += 1

        def record(self) -> None:
            self.stamp = device.now

        def query(self) -> bool:
            if device.failed:
                raise RuntimeError("device lost")
            return device.done

        def elapsed_time(self, other: Any) -> float:
            assert device.done
            return other.stamp - self.stamp

        def synchronize(self) -> None:
            raise AssertionError("markers must not synchronize")

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: device.stream)
    monkeypatch.setattr(torch.cuda, "synchronize", Event.synchronize)
    return device


def _batch(
    gpu: SimpleNamespace, index: int, phase: str = "train", stream: str | None = None,
) -> dict[str, Any]:
    state = TrainingState(iteration=5)
    summary = begin_batch(phase, index, state)
    mark_batch()
    mark_batch("preprocess_ns")
    gpu.now += 2
    mark_batch("to_device_ns")
    observe_batch({"x": torch.ones(4)}, 4)
    gpu.stream = stream or gpu.stream
    gpu.now += 7
    end_batch(summary, state)
    return summary


def _arm(profile: Profiler, summary: dict[str, Any], kind: str = "repeated") -> None:
    phase, updates, size = batch_group(summary)
    handle_alert(profile, {
        "kind": kind, "phase": phase, "iteration": summary["iteration"],
        "updates": updates, "size": size, "limit_ns": 10**18,
    })


def test_late_results_join_repeated_evaluation_batches(
    tmp_path: Path, gpu: SimpleNamespace,
) -> None:
    recorder = _Recorder()
    with Profiler(tmp_path, anomalies=True, cuda=True) as profile:
        profile.recorder, profile.rank = recorder, 3
        _arm(profile, _batch(gpu, 1, "validation"), "drift")
        assert gpu.events == 0  # Only watched batches use markers.
        for _ in range(2):
            _batch(gpu, 1, "validation")
        captured = recorder.events[-1]
        assert captured["status"] == "captured"
        assert [step["detail"]["cuda"]["status"] for step in captured["steps"]] == ["pending"] * 2
        gpu.done = True
        _batch(gpu, 2, "validation")
        assert profile.markers == [] and profile.incidents["awaiting"] == {}
        assert gpu.events == 6
    late = [event for event in recorder.events if event["status"] == "cuda"]
    keys = ("rank", "id", "phase", "iteration", "batch")
    assert [tuple(event[key] for key in keys) for event in late] == [
        (3, 1, "validation", 5, 1), (3, 1, "validation", 5, 1),
    ]
    starts = [event["start_ns"] for event in late]
    assert starts == [step["start_ns"] for step in captured["steps"]]
    assert len(set(starts)) == 2
    assert late[0]["cuda"] == {
        "status": "ready", "reason": None, "transfer_ms": 2, "work_ms": 7,
    }


def test_ready_results_need_no_late_event(tmp_path: Path, gpu: SimpleNamespace) -> None:
    recorder = _Recorder()
    gpu.done = True
    with Profiler(tmp_path, anomalies=True, cuda=True) as profile:
        profile.recorder = recorder
        _arm(profile, _batch(gpu, 1), "drift")
        for index in (2, 3):
            assert _batch(gpu, index)["detail"]["cuda"]["status"] == "ready"
    assert [event["status"] for event in recorder.events] == ["open", "captured", "incomplete"]


def test_stream_change_discards_the_measurement(tmp_path: Path, gpu: SimpleNamespace) -> None:
    with Profiler(tmp_path, anomalies=True, cuda=True) as profile:
        _arm(profile, _batch(gpu, 1))
        row = _batch(gpu, 2, stream="other")["detail"]["cuda"]
        assert row == {
            "status": "incomplete", "reason": "stream_changed",
            "transfer_ms": None, "work_ms": None,
        }
        assert profile.markers == []
        assert _batch(gpu, 3)["detail"]["cuda"]["status"] == "pending"


@pytest.mark.parametrize("missing", ["is_available", "is_initialized"])
def test_unsupported_cuda_is_explicit(
    tmp_path: Path, gpu: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, missing: str,
) -> None:
    monkeypatch.setattr(torch.cuda, missing, lambda: False)
    with Profiler(tmp_path / "on", anomalies=True, cuda=True) as profile:
        _arm(profile, _batch(gpu, 1))
        row = _batch(gpu, 2)["detail"]["cuda"]
    assert (row["status"], row["reason"]) == ("unsupported", "cuda_unavailable")
    with Profiler(tmp_path / "off", anomalies=True) as profile:
        _arm(profile, _batch(gpu, 1))
        assert "cuda" not in _batch(gpu, 2)["detail"]
    assert gpu.events == 0


def test_pending_measurements_are_capped(
    tmp_path: Path, gpu: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("dl_core.profiling.markers._PENDING", 1)
    with Profiler(tmp_path, anomalies=True, cuda=True) as profile:
        _arm(profile, _batch(gpu, 1))
        _batch(gpu, 2)
        assert _batch(gpu, 3)["detail"]["cuda"]["reason"] == "pending_limit"
        assert len(profile.markers) == 1


def test_missing_marker_and_empty_pass_are_not_queued(
    tmp_path: Path, gpu: SimpleNamespace,
) -> None:
    state = TrainingState()
    with Profiler(tmp_path, anomalies=True, cuda=True) as profile:
        _arm(profile, _batch(gpu, 1))
        end_batch(begin_batch("train", 2, state), state)
        summary = begin_batch("train", 3, state)
        observe_batch({"x": torch.ones(4)}, 4)
        end_batch(summary, state)
        assert summary["detail"]["cuda"]["reason"] == "missing_marker"
        assert profile.markers == []


@pytest.mark.parametrize("failed, reason", [(False, "session_end"), (True, "cuda_error")])
def test_unfinished_results_are_reported_at_exit(
    tmp_path: Path, gpu: SimpleNamespace, failed: bool, reason: str,
) -> None:
    recorder = _Recorder()
    with Profiler(tmp_path, anomalies=True, cuda=True) as profile:
        profile.recorder = recorder
        _arm(profile, _batch(gpu, 1))
        _batch(gpu, 2)
        gpu.failed = failed
    statuses = [event["status"] for event in recorder.events]
    assert statuses == ["open", "captured", "incomplete", "cuda"]
    row = recorder.events[-1]["cuda"]
    assert (row["status"], row["reason"]) == ("incomplete", reason)
    assert profile.markers == []


def test_real_markers_on_a_nondefault_stream(tmp_path: Path) -> None:
    """Bracket both segments with independent events on the same stream."""
    if not torch.cuda.is_available():
        pytest.skip("requires one CUDA device")
    source = torch.ones(2048, 2048).pin_memory()
    state = TrainingState(iteration=2)
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.ones(8, device="cuda").sin_()  # Load the kernel before measuring it.
        outer_start, copy_start, copy_end, outer_middle, work_start, work_end, outer_end = (
            torch.cuda.Event(enable_timing=True) for _ in range(7)
        )
        with Profiler(tmp_path, anomalies=True, cuda=True) as profile:
            first = begin_batch("train", 1, state)
            observe_batch({"x": source}, 2048)
            end_batch(first, state)
            _arm(profile, first)

            summary = begin_batch("train", 2, state)
            mark_batch()
            outer_start.record()
            mark_batch("preprocess_ns")
            copy_start.record()
            x = source.to("cuda", non_blocking=True)
            copy_end.record()
            mark_batch("to_device_ns")
            outer_middle.record()
            observe_batch({"x": x}, 2048)
            work_start.record()
            for _ in range(16):
                x.sin_()
            work_end.record()
            end_batch(summary, state)
            outer_end.record()

            outer_end.synchronize()  # Only the test waits.
            poll_markers(profile)
            row = summary["detail"]["cuda"]
            assert row["status"] == "ready" and profile.markers == []
    # Allow one microsecond per interval for event resolution.
    copied = copy_start.elapsed_time(copy_end)
    worked = work_start.elapsed_time(work_end)
    assert copied > 0 and worked > 0
    assert copied - 0.001 <= row["transfer_ms"] <= outer_start.elapsed_time(outer_middle) + 0.001
    assert worked - 0.001 <= row["work_ms"]
    assert row["transfer_ms"] + row["work_ms"] <= outer_start.elapsed_time(outer_end) + 0.002
