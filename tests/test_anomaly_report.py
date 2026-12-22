"""Incident history in report.json and report.html, including incomplete evidence."""

import json
from pathlib import Path
from typing import Any

import pytest

from dl_core.diagnostics import Recorder
from dl_core.diagnostics.anomalies import render
from dl_core.diagnostics.report import compare_ranks, report_attempt
from dl_core.diagnostics.session import Session
from dl_core.execution import ExecutionContext, TrainingState

from test_anomaly_incidents import _periodic, _run, clock  # noqa: F401

_END = {"kind": "session", "status": "end", "world_size": 2}
_PENDING = {"status": "pending", "reason": None, "transfer_ms": None, "work_ms": None}


def _row(iteration: int, wall_ms: int = 100, **fields: Any) -> dict[str, Any]:
    return {
        "phase": "train", "iteration": iteration, "batch": iteration,
        "start_ns": iteration * 10**9, "wall_ns": wall_ms * 10**6,
        "data_wait_ns": 10**6, "lookahead_wait_ns": 0, "rows": 4, "elements": 4,
        "updates": 1, "boundary": False, "traced": False, **fields,
    }


def _alert(iteration: int, kind: str = "repeated") -> dict[str, Any]:
    return {
        "kind": kind, "phase": "train", "iteration": iteration, "batch": iteration,
        "updates": 1, "size": 8, "observed_ns": 300 * 10**6, "reference_ns": 100 * 10**6,
        "limit_ns": 150 * 10**6, "slow": 3, "eligible": 40, "lost": 0.125,
    }


def _anomaly(status: str, **fields: Any) -> dict[str, Any]:
    return {"kind": "anomaly", "status": status, **fields}


def test_recorded_session_reports_capture_and_follow_up(
    tmp_path: Path, clock: list[int],  # noqa: F811
) -> None:
    with Session(ExecutionContext(), tmp_path, profile={"anomalies": True}):
        _run(clock, TrainingState(), _periodic(90))
    attempt = tmp_path / "diagnostics/attempt_0"
    report = report_attempt(attempt)
    assert json.loads((attempt / "report.json").read_text()) == report
    first, second, incident = report["anomalies"]["incidents"]
    assert [row["alert"]["iteration"] for row in (first, second, incident)] == [17, 34, 51]
    assert first["steps"] == [] and first["after"] is None
    assert (incident["id"], incident["status"], incident["found"]) == (1, "closed", True)
    # The first recorded batch starts a cycle, so the detector never compares it.
    assert (first["before"]["recorded"], first["before"]["comparable"]) == (18, 17)
    assert incident["before"] == {
        "recorded": 32, "comparable": 32, "slow": 2,
        "median_wall_ns": 100, "median_data_wait_ns": 0,
    }
    assert incident["after"] == {
        "recorded": 8, "comparable": 8, "slow": 0,
        "median_wall_ns": 100, "median_data_wait_ns": 0,
    }
    assert [step["iteration"] for step in incident["steps"]] == [67, 68]
    assert all("gc_ns" in step["detail"] for step in incident["steps"])

    timeline = json.loads((attempt / "timeline.json").read_text())["0"]
    records = [row for row in timeline if row["seq"] in incident["records"]]
    assert [row["status"] for row in records] == ["open", "captured", "closed"]
    assert len(records[0]["before"]) == 32  # The timeline keeps the full rows.
    html = (attempt / "report.html").read_text()
    title = "Rank 0 · investigation 1 · repeated at train iteration 51, batch 51 · closed"
    assert title in html and "iteration 68, batch 68 (slow)" in html
    assert "Garbage collections" in html and "CUDA markers" not in html
    for link in ("report.json", "timeline.json", "performance.json", "execution_graph.html",
                 "ranks/rank_0/execution_graph.html"):
        assert f'href="{link}"' in html and (attempt / link).is_file()


def test_late_cuda_results_join_on_rank_incident_and_start() -> None:
    def ready(work_ms: float) -> dict[str, Any]:
        return {"status": "ready", "reason": None, "transfer_ms": 1.0, "work_ms": work_ms}

    def opened(number: int, *starts: int) -> list[dict[str, Any]]:
        # A repeated evaluation can reuse the same iteration and batch.
        steps = [_row(52, start_ns=start, detail={"gc_ns": 0, "cuda": dict(_PENDING)})
                 for start in starts]
        return [_anomaly("open", id=number, alert=_alert(51)),
                _anomaly("captured", id=number, attempts=2, found=True, steps=steps)]

    def late(number: int, start: int, work_ms: float) -> dict[str, Any]:
        return _anomaly("cuda", id=number, phase="train", iteration=52, batch=52,
                        start_ns=start, cuda=ready(work_ms))

    histories = {
        0: [*opened(1, 100, 200), late(1, 200, 22.0), late(1, 100, 11.0), late(1, 999, 99.0),
            *opened(2, 100), _END],
        1: [*opened(1, 100, 200), late(1, 100, 33.0), _END],
    }
    incidents = compare_ranks(histories)["anomalies"]["incidents"]
    joined = {
        (row["rank"], row["id"]): [step["detail"]["cuda"]["work_ms"] for step in row["steps"]]
        for row in incidents
    }
    assert joined == {(0, 1): [11.0, 22.0], (0, 2): [None], (1, 1): [33.0, None]}
    assert incidents[0]["steps"][0]["detail"]["gc_ns"] == 0
    assert [row["unmatched_cuda"] for row in incidents] == [1, 0, 0]
    assert incidents[2]["steps"][1]["detail"]["cuda"]["status"] == "pending"


def test_interrupted_history_is_escaped_without_raw_copies(tmp_path: Path) -> None:
    attempt = tmp_path / "diagnostics/attempt_stopped"
    attempt.mkdir(parents=True)
    (attempt / ".dl-core-attempt").touch()
    before = [_row(index, 300 if index == 51 else 100) for index in range(20, 52)]
    writer = Recorder(attempt / "ranks/rank_0", ring_size=64)
    try:
        for event in (
            {"kind": "session", "status": "begin", "rank": 0, "world_size": 2},
            _anomaly("incomplete", id=1, reason="<b>lost</b>", after=[_row(9)]),
            _anomaly("open", id=2, evaluation=None, alert=_alert(51), before=before),
            {
                "kind": "collective", "status": "enter", "rank": 0, "group": "world",
                "members": [0, 1], "group_seq": 1, "operation": "all_reduce",
                "site": "<img src=x onerror=alert(1)>", "phase": "train", "iteration": 51,
            },
        ):
            writer.record(event, critical=True)
    finally:
        writer.close()

    report = report_attempt(attempt)
    assert report["first_divergence"]["missing"] == [1]
    assert report["ranks"]["0"]["last_entered"]["group_seq"] == 1
    lost, stopped = report["anomalies"]["incidents"]
    assert lost["alert"] is None and lost["after"]["comparable"] == 0
    assert stopped["status"] == "interrupted" and stopped["before"]["slow"] == 1
    assert report["anomalies"]["uncertain_ranks"] == [0, 1]

    html = (attempt / "report.html").read_text()
    assert "<img" not in html and "<b>" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html and "&lt;b&gt;lost&lt;/b&gt;" in html
    assert "opening record missing · incomplete" in html
    assert "repeated at train iteration 51, batch 51 · interrupted" in html
    assert "No capture was recorded" in html and "No follow-up was recorded." in html
    assert "Missing call from ranks [1]" in html
    assert "Rank 1: missing records may hide alerts or armed batches." in html
    # Full batch rows stay in the timeline, even though the page shows recent records.
    assert "lookahead_wait_ns" not in html and "Full summary" not in html
    assert "lookahead_wait_ns" in (attempt / "timeline.json").read_text()


def test_page_summarizes_evaluations_and_bounds_incidents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def evaluation(status: str, rank: int, batches: int) -> dict[str, Any]:
        return {
            "kind": "evaluation", "status": status, "rank": rank, "reason": None,
            "phase": "validation", "evaluation": 2, "iteration": 40, "batches": batches,
            "samples": 2 * batches, "data_wait_ns": 10**6, "work_ns": 10**6, "armed": 0,
            "traced": 0, "elapsed_ns": batches * 10**6, "total_ns": None,
            "finalize_ns": {"scores": 7 * 10**6} if status == "end" else {},
        }

    monkeypatch.setattr("dl_core.diagnostics.anomalies._SHOWN", 1)
    spikes = [_anomaly("spike", alert=_alert(index, "spike")) for index in (7, 8)]
    anomalies = compare_ranks({
        0: [*spikes, evaluation("end", 0, 5), _anomaly("suppressed", counts={"cooldown": 3}), _END],
        1: [_anomaly("open", id=1, alert=_alert(9)), evaluation("local", 1, 6)],
    })["anomalies"]
    html = "".join(render(anomalies, tmp_path))
    assert "Rank 1 · investigation 1" in html and "spike at" not in html
    assert "2 more incidents are in report.json." in html
    assert "<td>validation 2</td><td>40</td><td>5 to 6</td><td>10 to 12</td>" in html
    # An unfinished rank does not contribute a misleading zero.
    assert "<td>5.000 to 6.000</td><td>7.000</td><td>rank 1 interrupted</td>" in html
    assert "<td>0</td><td>cooldown 3</td>" in html and "<td>1</td><td>unknown</td>" in html


def test_page_explains_absent_records(tmp_path: Path) -> None:
    with Session(ExecutionContext(), tmp_path, profile=False):
        pass
    attempt = tmp_path / "diagnostics/attempt_0"
    assert report_attempt(attempt)["anomalies"] is None
    assert "Detection may be off" in (attempt / "report.html").read_text()
