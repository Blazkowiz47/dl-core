"""Offline collective comparison, live entry visibility and attempt maintenance."""

from contextvars import copy_context
from datetime import timedelta
import json
import os
from pathlib import Path
import tracemalloc

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dl_core.cli import main
from dl_core.diagnostics import Recorder, read_events
from dl_core.diagnostics.recorder import iter_events
from dl_core.diagnostics.distributed import collective_site
from dl_core.diagnostics.report import compare_ranks, maintain_attempt, report_attempt
from dl_core.diagnostics.session import Session
from dl_core.execution import ExecutionContext, TrainingState, current_context, execution_scope


def _gloo_rank(rank: int, directory: Path) -> None:
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, timeout=timedelta(seconds=12),
        init_method=(directory / "rendezvous").as_uri(),
    )
    try:
        subgroup = dist.new_group([0, 1], timeout=timedelta(seconds=12))
        context = ExecutionContext(global_rank=rank, world_size=2, attempt_id="metric")
        with Session(context, directory):
            # One rank does no local evaluation. It still joins finalization.
            for _ in range(rank):
                with execution_scope(phase="validation", component_type="model", component_name="model"):
                    pass
            dist.barrier(group=subgroup)
            values = torch.tensor([rank])
            with collective_site("validation/count"):
                work = dist.all_reduce(values, async_op=True)
                work.wait()
            assert values.item() == 1
            with collective_site("validation/accuracy" if rank == 0 else "validation/f1"):
                dist.all_reduce(values)
            objects = [None, None]
            dist.all_gather_object(objects, rank)
            assert objects == [0, 1]
        failed = ExecutionContext(global_rank=rank, world_size=2, attempt_id="failure")
        with pytest.raises(RuntimeError):
            with Session(failed, directory, profile=False):
                dist.barrier()
                if rank == 1:
                    raise RuntimeError("local metric failed")
                # The peer exits below. Gloo also has a bounded timeout.
                dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_two_ranks_distinguish_same_shape_metric_and_group_sequences(tmp_path: Path) -> None:
    mp.spawn(_gloo_rank, args=(tmp_path,), nprocs=2, join=True)
    attempt = tmp_path / "diagnostics/attempt_metric"
    result = report_attempt(attempt)
    performance = json.loads((attempt / "performance.json").read_text())
    assert performance["missing_ranks"] == []
    assert performance["slowest_by_component"]["communication:all_reduce"]["count"] == 2
    assert "execution_graph.html" in (attempt / "report.html").read_text()
    mismatch = result["first_divergence"]
    assert mismatch["group"] == "world"
    assert mismatch["group_seq"] == 2
    assert mismatch["fields"] == ["site"]
    assert result["slowest_component"]["rank"] == 1
    for rank in ("0", "1"):
        rows = json.loads((attempt / "timeline.json").read_text())[rank]
        calls = [row for row in rows if row["status"] == "enter"]
        assert [call["operation"] for call in calls] == [
            "barrier", "all_reduce", "all_reduce", "all_gather_object",
        ]
        assert [call["group_seq"] for call in calls] == [1, 1, 2, 3]
        assert calls[0]["group"] != "world" and calls[0]["members"] == [0, 1]
        assert result["ranks"][rank]["last_completed"]["operation"] == "all_gather_object"
        assert result["ranks"][rank]["status"] == "finished"
    failed = report_attempt(tmp_path / "diagnostics/attempt_failure")
    assert failed["first_divergence"]["group_seq"] == 2
    assert failed["first_divergence"]["missing"] == [1]
    assert failed["ranks"]["0"]["last_completed"]["group_seq"] == 1
    assert failed["ranks"]["0"]["last_entered"]["group_seq"] == 2
    assert failed["ranks"]["1"]["first_failure"]["error"] == "RuntimeError: local metric failed"
    assert all(rank["status"] == "failed" for rank in failed["ranks"].values())


def test_pre_entry_is_visible_without_teardown_and_hooks_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempt = tmp_path / "diagnostics/attempt_0"
    directory = attempt / "ranks/rank_0"
    calls = []

    def barrier() -> None:
        calls.append(1)
        live = compare_ranks({0: read_events(directory)})
        assert live["ranks"]["0"]["status"] == "waiting"
        assert live["ranks"]["1"]["status"] == "missing"
        assert live["first_divergence"]["missing"] == [1]
        assert live["ranks"]["0"]["last_entered"]["critical"]
        if os.name == "posix":
            with pytest.raises(ValueError, match="in use"):
                maintain_attempt(attempt, delete=True)
        raise RuntimeError("peer disappeared")

    monkeypatch.setattr(dist, "barrier", barrier)
    with pytest.raises(RuntimeError, match="peer disappeared"):
        with Session(ExecutionContext(world_size=2), tmp_path, profile=False):
            dist.barrier()
    assert calls == [1] and dist.barrier is barrier and current_context() is None
    rank = report_attempt(attempt)["ranks"]["0"]
    assert rank["status"] == "failed"
    assert rank["first_failure"]["error"] == "RuntimeError: peer disappeared"
    assert rank["first_failure"]["operation"] == "barrier"
    assert rank["last_completed"] is None


def test_async_return_and_delayed_completion_are_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    future = torch.futures.Future()

    class Pending:
        def get_future(self) -> torch.futures.Future:
            return future

    pending = Pending()

    def all_reduce(tensor: torch.Tensor, async_op: bool) -> Pending:
        assert async_op
        return pending

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    attempt = tmp_path / "diagnostics/attempt_0"
    directory = attempt / "ranks/rank_0"
    state = TrainingState(iteration=21)
    with Session(ExecutionContext(state=state), tmp_path, profile=False):
        with execution_scope(component_type="metric", component_name="accuracy") as call:
            assert dist.all_reduce(torch.ones(1), async_op=True) is pending
        state.iteration = 22
        rank = compare_ranks({0: read_events(directory)})["ranks"]["0"]
        assert rank["last_returned"]["async_op"] and rank["last_completed"] is None
        future.set_result(None)
    assert report_attempt(attempt)["ranks"]["0"]["last_completed"]["status"] == "complete"
    rows = [row for row in read_events(directory) if row["kind"] == "collective"]
    assert [row["status"] for row in rows] == ["enter", "return", "complete"]
    assert all(row["iteration"] == 21 and row["invocation"] == call.invocation for row in rows)


def test_wrong_group_order_skips_gaps_and_participation() -> None:
    entry = {
        "kind": "collective", "status": "enter", "group": "world",
        "members": [0, 1], "group_seq": 1, "operation": "barrier", "site": "sync",
    }
    subgroup = dict(entry, group="group:1", members=[0])
    assert compare_ranks({0: [subgroup, entry], 1: [entry]})["first_divergence"] is None
    other = dict(entry, group="group:2")
    wrong = compare_ranks({0: [entry], 1: [other]})
    assert wrong["first_divergence"]["fields"] == ["group"]
    swapped = compare_ranks({
        0: [entry, dict(entry, group_seq=2, operation="reduce")],
        1: [dict(entry, operation="reduce"), dict(entry, group_seq=2)],
    })
    assert swapped["first_divergence"]["group_seq"] == 1
    assert swapped["first_divergence"]["fields"] == ["operation"]
    skipped = compare_ranks({0: [entry], 1: [{"kind": "gap"}, {"kind": "failure"}]})
    assert skipped["first_divergence"]["reason"] == "missing_peer"
    assert skipped["ranks"]["1"]["status"] == "failed"
    assert skipped["ranks"]["1"]["gaps"]
    assert any("native DDP" in warning for warning in skipped["coverage"])


@pytest.mark.parametrize("profile", [False, True])
def test_interleaved_scopes_keep_independent_start_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: bool,
) -> None:
    ticks = iter([0, 10, 20, 40, 80, 90])
    monkeypatch.setattr("dl_core.diagnostics.session.monotonic_ns", ticks.__next__)
    with Session(ExecutionContext(), tmp_path, profile=profile):
        left, right = copy_context(), copy_context()
        first = execution_scope(component_type="metric", component_name="one")
        second = execution_scope(component_type="metric", component_name="two")
        left.run(first.__enter__)
        right.run(second.__enter__)
        left.run(first.__exit__, None, None, None)
        right.run(second.__exit__, None, None, None)
    events = read_events(tmp_path / "diagnostics/attempt_0/ranks/rank_0")
    assert [row["duration_ns"] for row in events if row.get("duration_ns")] == [30, 60, 90]


def test_lost_earlier_call_does_not_hide_verifiable_mismatch() -> None:
    barrier = {
        "kind": "collective", "status": "enter", "group": "world",
        "members": [0, 1], "group_seq": 1, "operation": "barrier", "site": "sync",
    }
    later = dict(barrier, group_seq=2)
    gap = {"kind": "gap", "seq": 1, "end_seq": 2}
    for prefix in ([gap], [gap, dict(barrier, status="return")]):
        result = compare_ranks({
            0: [barrier, later], 1: [*prefix, dict(later, operation="reduce")],
        })
        assert result["first_divergence"]["fields"] == ["operation"]
        assert result["first_divergence"]["group_seq"] == 2
        assert result["first_divergence"]["missing"] == []
    unknown = compare_ranks({0: [barrier], 1: [gap, dict(barrier, group="other")]})
    assert "group" not in unknown["first_divergence"]["fields"]


def test_handled_failure_preserves_later_rank_status() -> None:
    error = {"kind": "scope", "status": "exception", "error": "optional callback"}
    waiting = {
        "kind": "collective", "status": "enter", "group": "world",
        "members": [0, 1], "group_seq": 1, "operation": "barrier", "site": "sync",
    }
    ranks = compare_ranks({
        0: [error, {"kind": "session", "status": "end", "world_size": 2}],
        1: [error, waiting],
    })["ranks"]
    assert ranks["0"]["status"] == "finished"
    assert ranks["1"]["status"] == "waiting"
    assert all(rank["first_failure"] == error for rank in ranks.values())


def test_streaming_report_and_verified_archive_bound_python_memory(tmp_path: Path) -> None:
    attempt = tmp_path / "diagnostics/attempt_bounded"
    attempt.mkdir(parents=True)
    (attempt / ".dl-core-attempt").touch()
    count = 3000
    for rank in range(2):
        directory = attempt / f"ranks/rank_{rank}"
        writer = Recorder(directory, ring_size=4, block_size=64, policy="blocking")
        try:
            for n in range(1, count + 1):
                # Distinct sites also exercise eviction of unused ring definitions.
                writer.record({
                    "kind": "collective", "status": "enter", "group": "world",
                    "members": [0, 1], "group_seq": n, "operation": "all_reduce",
                    "site": f"metric/{n}" if n < count else f"key/{rank}", "rank": rank,
                }, critical=True)
        finally:
            writer.close()

    # Keep the test independent of an external profiler's previous peak.
    measure = not tracemalloc.is_tracing()
    if measure:
        tracemalloc.start()
    try:
        result = report_attempt(attempt)
        assert result["first_divergence"]["group_seq"] == count
        maintain_attempt(attempt)
        assert report_attempt(attempt) == result
        assert sum(1 for _ in iter_events(directory)) == count
        if measure:
            assert tracemalloc.get_traced_memory()[1] < 4 * 1024 * 1024
    finally:
        if measure:
            tracemalloc.stop()
    timeline = json.loads((attempt / "timeline.json").read_text())
    assert [len(rows) for rows in timeline.values()] == [count, count]


def test_cli_report_compact_delete_only_selected_attempt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for attempt_id in ("a", "b"):
        with Session(ExecutionContext(attempt_id=attempt_id), tmp_path, profile=False):
            with execution_scope(component_type="metric", component_name="<script>"):
                pass
    attempt = tmp_path / "diagnostics/attempt_a"
    keep = tmp_path / "diagnostics/attempt_b/ranks/rank_0"
    checkpoint = tmp_path / "checkpoints/latest.json"
    checkpoint.parent.mkdir()
    checkpoint.write_text("unchanged")
    assert main(["diagnostics", "report", str(attempt)]) == 0
    reported = json.loads(capsys.readouterr().out)
    assert reported["slowest_component"]["component_name"] == "<script>"
    assert "<script>" not in (attempt / "report.html").read_text()
    assert main(["diagnostics", "compact", str(attempt)]) == 0
    assert (attempt / "ranks/rank_0/events.json.gz").is_file()
    assert not (attempt / "ranks/rank_0/flight_recorder.bin").exists()
    assert report_attempt(attempt) == reported
    with pytest.raises(ValueError):
        maintain_attempt(checkpoint.parent, delete=True)
    linked = tmp_path / "diagnostics/attempt_link"
    linked.symlink_to(keep.parent.parent, target_is_directory=True)
    with pytest.raises(ValueError):
        maintain_attempt(linked, delete=True)
    assert main(["diagnostics", "delete", str(attempt)]) == 0
    assert not attempt.exists()
    assert read_events(keep)[-1]["status"] == "end"
    assert checkpoint.read_text() == "unchanged"
