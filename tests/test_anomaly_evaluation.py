"""Rank-local evaluation totals and their offline comparison across ranks."""

from datetime import timedelta
import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dl_core.core import TRAINER_REGISTRY
from dl_core.diagnostics import read_events
from dl_core.diagnostics.distributed import collective_site
from dl_core.diagnostics.report import compare_ranks, report_attempt
from dl_core.diagnostics.session import Session
from dl_core.execution import ExecutionContext, TrainingState
from dl_core.profiling import (
    Profiler, begin_batch, begin_evaluation, end_batch, end_evaluation, end_local_evaluation,
    mark_evaluation, observe_batch,
)

from test_anomaly_incidents import _Recorder, _periodic, _run, clock  # noqa: F401
from test_training_workflows import workflow  # noqa: F401

_END = {"kind": "session", "status": "end", "world_size": 3}


@pytest.mark.parametrize("enabled", [False, True])
def test_trainer_separates_local_work_from_metric_finalization(
    workflow: dict[str, Any], enabled: bool,  # noqa: F811
) -> None:
    workflow["diagnostics"] = {"profile": {"anomalies": enabled}}
    trainer = TRAINER_REGISTRY.get("two_losses", workflow)
    trainer.run()
    attempt, = (Path(trainer.artifact_manager.run_dir) / "diagnostics").glob("attempt_*")
    events = [row for row in read_events(attempt / "ranks/rank_0") if row["kind"] == "evaluation"]
    report = report_attempt(attempt)
    assert json.loads((attempt / "report.json").read_text()) == report
    if not enabled:
        assert events == [] and report["anomalies"] is None
        return

    assert [row["status"] for row in events] == ["local", "end"] * 4
    assert [row["evaluation"] for row in events[1::2]] == [1, 2, 3, 4]
    for local, end in zip(events[::2], events[1::2]):
        expected = (2, 3) if end["phase"] == "validation" else (1, 1)
        assert (local["batches"], local["samples"]) == expected
        assert (end["batches"], end["samples"]) == expected
        assert local["finalize_ns"] == {} and local["total_ns"] is None
        assert end["data_wait_ns"] > 0 and end["work_ns"] > 0
        assert end["data_wait_ns"] + end["work_ns"] <= end["elapsed_ns"]
        assert end["finalize_ns"].keys() == {"scores"}
        assert end["elapsed_ns"] + end["finalize_ns"]["scores"] <= end["total_ns"]
    evaluations = report["anomalies"]["evaluations"]
    assert [row["ranks"]["0"]["status"] for row in evaluations] == ["finished"] * 4
    assert not any(row["uneven"] or row["unrecorded"] for row in evaluations)


def test_same_split_evaluations_do_not_share_an_incident(
    tmp_path: Path, clock: list[int],  # noqa: F811
) -> None:
    recorder, state = _Recorder(), TrainingState(evaluation_id=4)
    with Profiler(tmp_path, anomalies=True) as profile:
        profile.recorder = recorder
        begin_evaluation("validation", state)
        _run(clock, state, _periodic(55), phase="validation")
        end_local_evaluation()
        clock[0] += 50  # Waiting for peers is neither batch work nor finalization.
        mark_evaluation()
        clock[0] += 7
        mark_evaluation("scores")
        end_evaluation()
        state.evaluation_id += 1
        first = len(recorder.events)
        begin_evaluation("validation", state)
        _run(clock, state, [100] * 300, phase="validation")
        end_local_evaluation()
        end_evaluation()
    assert [(row["kind"], row["status"]) for row in recorder.events[:first]] == [
        ("anomaly", "spike"), ("anomaly", "spike"), ("anomaly", "open"),
        ("anomaly", "captured"), ("anomaly", "incomplete"),
        ("evaluation", "local"), ("evaluation", "end"),
    ]
    assert [row["evaluation"] for row in recorder.events[:3]] == [5, 5, 5]
    assert recorder.events[4]["reason"] == "evaluation"
    end = recorder.events[first - 1]
    keys = ("batches", "samples", "armed", "data_wait_ns", "work_ns", "elapsed_ns", "total_ns")
    assert [end[key] for key in keys] == [55, 220, 3, 0, 6100, 6100, 6157]
    assert end["finalize_ns"] == {"scores": 7}
    # Healthy batches add no records of their own.
    assert [(row["status"], row["evaluation"], row["armed"]) for row in recorder.events[first:]] == [
        ("local", 6, 0), ("end", 6, 0),
    ]


def test_empty_shard_records_its_loader_wait(
    tmp_path: Path, clock: list[int],  # noqa: F811
) -> None:
    recorder, state = _Recorder(), TrainingState()
    wait = ExecutionContext(component_type="data_wait", component_name="validation")
    with Profiler(tmp_path, anomalies=True) as profile:
        profile.recorder = recorder
        begin_evaluation("validation", state)
        summary = begin_batch("validation", 0, state)
        profile.record("begin", wait, None, 110)
        profile.record("end", wait, None, 150)
        end_batch(summary, state)
        end_local_evaluation()
        end_evaluation()
    local, _ = recorder.events
    assert (local["batches"], local["data_wait_ns"], local["work_ns"]) == (0, 40, 0)


@pytest.mark.parametrize("reason", ["interrupted", "session", "error"])
def test_unfinished_evaluation_keeps_partial_totals(
    tmp_path: Path, clock: list[int], reason: str,  # noqa: F811
) -> None:
    recorder, state = _Recorder(), TrainingState()
    try:
        with Profiler(tmp_path, anomalies=True) as profile:
            profile.recorder = recorder
            begin_evaluation("test", state)
            _run(clock, state, [100, 100], phase="test")
            if reason == "interrupted":
                begin_evaluation("test", state)
                end_local_evaluation()
                end_evaluation()
            if reason == "error":
                raise RuntimeError("stopped")
    except RuntimeError:
        assert reason == "error"
    row = recorder.events[0]
    assert (row["status"], row["reason"], row["batches"]) == ("incomplete", reason, 2)
    assert row["elapsed_ns"] is None and profile.evaluation is None


def _gloo_rank(rank: int, directory: Path) -> None:
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, timeout=timedelta(seconds=30),
        init_method=(directory / "rendezvous").as_uri(),
    )
    try:
        state = TrainingState(iteration=3)
        context = ExecutionContext(global_rank=rank, world_size=2, phase="validation", state=state)
        with Session(context, directory, profile={"anomalies": True}):
            begin_evaluation("validation", state)
            for index in range(5 + rank):
                summary = begin_batch("validation", index, state)
                observe_batch({"x": torch.ones(2)}, 2)
                end_batch(summary, state)
            end_local_evaluation()
            with collective_site("validation/evaluation_errors"):
                dist.all_reduce(torch.zeros(1))
            end_evaluation()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_two_ranks_compare_uneven_shards_offline(tmp_path: Path) -> None:
    mp.spawn(_gloo_rank, args=(tmp_path,), nprocs=2, join=True)
    report = report_attempt(tmp_path / "diagnostics/attempt_0")
    assert report["first_divergence"] is None
    evaluation, = report["anomalies"]["evaluations"]
    assert evaluation["uneven"] and evaluation["iteration"] == 3
    assert {rank: row["batches"] for rank, row in evaluation["ranks"].items()} == {"0": 5, "1": 6}
    call, = evaluation["collectives"]
    assert (call["group"], call["group_seq"], call["status"]) == ("world", 1, "matched")
    assert call["site"] == "validation/evaluation_errors" and not call["submission_only"]
    assert all(duration > 0 for duration in call["duration_ns"].values())


def _alert(iteration: int, kind: str = "spike", phase: str = "train") -> dict[str, Any]:
    return {"kind": kind, "phase": phase, "iteration": iteration, "batch": 3, "eligible": 20}


def _anomaly(status: str, **fields: Any) -> dict[str, Any]:
    return {"kind": "anomaly", "status": status, **fields}


def _evaluation(status: str, rank: int, batches: int, **fields: Any) -> dict[str, Any]:
    return {
        "kind": "evaluation", "status": status, "rank": rank, "reason": None,
        "phase": "validation", "evaluation": 2, "iteration": 40, "start_ns": rank * 10**12,
        "batches": batches, "samples": 2 * batches, "data_wait_ns": 5, "work_ns": 50,
        "armed": 0, "traced": 0, "elapsed_ns": 60, "finalize_ns": {}, "total_ns": None, **fields,
    }


def _call(sequence: int, site: str, duration: int, **fields: Any) -> list[dict[str, Any]]:
    event = {
        "kind": "collective", "group": "world", "members": [0, 1, 2], "group_seq": sequence,
        "operation": "all_reduce", "site": site, "phase": "validation", "iteration": 40, **fields,
    }
    return [dict(event, status="enter"), dict(event, status="return", duration_ns=duration)]


def test_uneven_evaluations_match_finalization_but_not_batches() -> None:
    histories = {}
    for rank, batches in enumerate((5, 6, 5)):
        histories[rank] = [
            # The iteration equals the evaluation ID, but these are batch calls.
            *(event for index in range(batches) for event in _call(
                index + 1, "batch", 1, group=f"group:{rank}", members=[rank], iteration=2,
            )),
            _evaluation("local", rank, batches),
            *_call(1, "validation/evaluation_errors", 1 if rank == 1 else 30),
            *_call(2, "validation/step_meters", 3),
            _evaluation("end", rank, batches, finalize_ns={"scores": 7}, total_ns=100),
            _END,
        ]
    result = compare_ranks(histories)
    assert result["first_divergence"] is None
    anomalies = result["anomalies"]
    evaluation, = anomalies["evaluations"]
    assert evaluation["uneven"] and evaluation["unrecorded"] == []
    assert [row["batches"] for row in evaluation["ranks"].values()] == [5, 6, 5]
    assert evaluation["ranks"]["1"]["finalize_ns"] == {"scores": 7}
    errors, meters = evaluation["collectives"]
    assert errors["site"] == "validation/evaluation_errors" and errors["group_seq"] == 1
    assert errors["duration_ns"] == {"0": 30, "1": 1, "2": 30}
    assert meters["site"] == "validation/step_meters" and meters["status"] == "matched"
    assert anomalies["incidents"] == [] and anomalies["uncertain_ranks"] == []
    assert anomalies["suppressed"] == {"0": {}, "1": {}, "2": {}}
    assert "start_ns" not in json.dumps(anomalies)


def test_short_final_batch_can_make_shards_uneven_without_divergence() -> None:
    result = compare_ranks({
        0: [_evaluation("end", 0, 5, samples=10), _END],
        1: [_evaluation("end", 1, 5, samples=9), _END],
    })
    assert result["first_divergence"] is None
    assert result["anomalies"]["evaluations"][0]["uneven"]


def test_training_alerts_name_armed_peers_as_possible_interference() -> None:
    def reduce(duration: int) -> list[dict[str, Any]]:
        return _call(7, "gradient/main", duration, phase="train", iteration=52, device="cuda")

    result = compare_ranks({
        0: [
            _anomaly("open", id=1, alert=_alert(50, "drift")),
            _anomaly("captured", id=1, attempts=2, found=True), *reduce(200),
            _anomaly("closed", id=1, reason=None), _END,
        ],
        1: [
            _anomaly("spike", alert=_alert(52)), *reduce(180),
            _anomaly("open", id=1, alert=_alert(60, "repeated")),
        ],
        2: [
            *reduce(20), _anomaly("spike", alert=_alert(53)), _anomaly("spike", alert=_alert(70)),
            _anomaly("suppressed", counts={"cooldown": 3}), _END,
        ],
    })
    assert result["first_divergence"] is None
    anomalies = result["anomalies"]
    rows = {(row["rank"], row["alert"]["iteration"]): row for row in anomalies["incidents"]}
    known = {"rank": 0, "id": 1, "end_known": True}
    assert {key: row["possible_interference"] for key, row in rows.items()} == {
        (0, 50): [],
        (1, 52): [known],  # Rank 0 watched iterations 51 and 52.
        (1, 60): [known],  # These batches are part of the longer evidence window.
        (2, 53): [],
        (2, 70): [{"rank": 1, "id": 1, "end_known": False}],
    }
    assert rows[0, 50]["status"] == "closed" and rows[1, 60]["status"] == "interrupted"
    call, = rows[1, 52]["collectives"]
    assert call["duration_ns"] == {"0": 200, "1": 180, "2": 20} and call["submission_only"]
    assert rows[2, 53]["collectives"] == []
    assert anomalies["suppressed"] == {"0": {}, "1": None, "2": {"cooldown": 3}}


@pytest.mark.parametrize(("evidence", "overlaps"), [
    ({"compared": 16, "first_iteration": 53}, False),
    ({"compared": 16, "first_iteration": 52}, True),  # Similar batches can be far apart.
    ({"compared": 16}, True),  # Older records do not say where the evidence begins.
])
def test_alert_overlap_covers_the_whole_range_of_its_evidence(
    evidence: dict[str, int], overlaps: bool,
) -> None:
    incidents = compare_ranks({
        0: [
            _anomaly("open", id=1, alert=_alert(50, "repeated")),
            _anomaly("captured", id=1, attempts=2, found=True),  # Iterations 51 and 52.
            _anomaly("closed", id=1, reason=None), _END,
        ],
        1: [_anomaly("open", id=1, alert=_alert(120, "drift") | evidence), _END],
    })["anomalies"]["incidents"]
    drift, = (item for item in incidents if item["rank"] == 1)
    assert bool(drift["possible_interference"]) == overlaps


@pytest.mark.parametrize(("peer_alert", "attempts", "overlaps"), [
    (51, 17, True),  # Both ranks alerted together and watched the same batches.
    (63, 2, True),  # Armed later, between the two captured batches.
    (67, None, True),  # Armed later, and its end was never recorded.
    (52, 2, False),  # Finished before the first captured batch.
    (68, 2, False),  # Armed after the last captured batch.
])
def test_captured_batches_overlap_with_peers_that_arm_later(
    peer_alert: int, attempts: int | None, overlaps: bool,
) -> None:
    peer = [_anomaly("open", id=4, alert=_alert(peer_alert, "drift"))]
    if attempts is not None:
        peer += [_anomaly("captured", id=4, attempts=attempts, found=True),
                 _anomaly("closed", id=4, reason=None)]
    incidents = compare_ranks({
        0: [
            _anomaly("open", id=1, alert=_alert(51, "repeated") | {"first_iteration": 11}),
            _anomaly("captured", id=1, attempts=17, found=True,
                     steps=[{"iteration": 62}, {"iteration": 68}]),
            _anomaly("closed", id=1, reason=None), _END,
        ],
        1: [*peer, _END],
    })["anomalies"]["incidents"]
    assert incidents[0]["possible_interference"] == (
        [{"rank": 1, "id": 4, "end_known": attempts is not None}] if overlaps else []
    )


def test_evaluation_alerts_overlap_only_within_the_same_evaluation() -> None:
    def spike(evaluation: int | None) -> dict[str, Any]:
        return _anomaly("spike", evaluation=evaluation, alert=_alert(40, phase="validation"))

    incidents = compare_ranks({
        0: [
            _anomaly("open", id=1, evaluation=2, alert=_alert(40, "repeated", "validation")),
            _anomaly("captured", id=1, attempts=4, found=False),
            _anomaly("incomplete", id=1, reason="evaluation"),
        ],
        1: [spike(2)],
        # The same iteration and batch index do not identify the same evaluation.
        2: [spike(3), spike(None)],
    })["anomalies"]["incidents"]
    armed, same, other, unknown = incidents
    assert (armed["status"], armed["reason"]) == ("incomplete", "evaluation")
    assert armed["possible_interference"] == [] and armed["also_alerted"] == [1]
    assert same["possible_interference"] == [{"rank": 0, "id": 1, "end_known": True}]
    assert other["possible_interference"] == [] and other["also_alerted"] == []
    assert unknown["possible_interference"] is None and unknown["also_alerted"] is None


def test_interrupted_and_missing_records_stay_uncertain() -> None:
    enter, _ = _call(1, "validation/evaluation_errors", 0)
    result = compare_ranks({
        0: [_evaluation("local", 0, 5), enter],
        1: [{"kind": "gap", "seq": 1, "end_seq": 4}, _anomaly("open", id=1, alert=_alert(9)), _END],
    })
    divergence = result["first_divergence"]
    assert divergence["reason"] == "missing_peer" and divergence["missing"] == [1, 2]
    anomalies = result["anomalies"]
    evaluation, = anomalies["evaluations"]
    assert evaluation["ranks"]["0"]["status"] == "interrupted"
    assert evaluation["unrecorded"] == [1, 2] and not evaluation["uneven"]
    call, = evaluation["collectives"]
    assert call["status"] == "partial" and call["unrecorded"] == [1, 2]
    assert call["duration_ns"] == {"0": None}
    # Rank 1 exited normally, so its closing record was lost rather than never written.
    assert anomalies["incidents"][0]["status"] == "unrecorded"
    assert anomalies["uncertain_ranks"] == [1, 2]
    assert anomalies["suppressed"] == {"0": None, "1": None}


def test_report_bounds_evaluations_and_calls() -> None:
    events = []
    for number in range(1, 121):
        events.append(_evaluation("local", 0, 1, evaluation=number))
        if number == 3:
            events.append(_anomaly("spike", evaluation=3, alert=_alert(40, phase="validation")))
            for sequence in range(1, 11):
                events.extend(_call(sequence, "sync", sequence, members=[0]))
        events.append(_evaluation("end", 0, 1, evaluation=number))
    anomalies = compare_ranks({0: events})["anomalies"]
    numbers = [row["evaluation"] for row in anomalies["evaluations"]]
    assert numbers == [3, *range(21, 121)] and anomalies["omitted_evaluations"] == 19
    alerted = anomalies["evaluations"][0]
    assert [call["group_seq"] for call in alerted["collectives"]] == list(range(3, 11))
    assert alerted["omitted_collectives"] == 2
