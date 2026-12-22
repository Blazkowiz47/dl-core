"""Checks for the anomaly benchmark that do not depend on machine speed."""

from pathlib import Path
from types import ModuleType

import pytest
import torch


@pytest.fixture
def benchmark(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "scripts")
    import benchmark_anomalies

    return benchmark_anomalies


def test_injected_slowdowns_are_scored(benchmark: ModuleType) -> None:
    rows = benchmark.accuracy(runs=2)
    # High jitter is measured, but a run can still raise a false alert or miss a small drift.
    noisy = {name: rows.pop(name) for name in list(rows) if name.endswith("20_percent_jitter")}
    assert len(noisy) == 3
    assert noisy["periodic_20_percent_jitter"]["alerts"]["repeated"] >= 2
    assert {name: row["correct"] for name, row in rows.items()} == dict.fromkeys(rows, 2)
    assert rows["isolated"]["alerts"] == {"spike": 2}
    assert rows["isolated"]["median_delay_batches"] == 0
    assert rows["periodic"]["median_delay_batches"] == 34  # The third slow batch.
    assert rows["drift"]["median_delay_batches"] <= 24


def test_false_alerts_and_missed_slowdowns_are_not_correct(
    benchmark: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(benchmark, "SCENARIOS", {
        "false": {"expected": None, "wall": lambda i: 5.0 if i == 40 else 1.0},
        "missed": {"expected": "drift", "onset": 40, "wall": lambda i: 1.0},
    })
    rows = benchmark.accuracy(runs=1, batches=100)
    assert (rows["false"]["correct"], rows["false"]["false_per_1000_batches"]) == (0, 10)
    assert (rows["missed"]["correct"], rows["missed"]["false_alerts"]) == (0, 0)


def test_crash_evidence_checks_pass(benchmark: ModuleType) -> None:
    result = benchmark.evidence()
    assert all(result.values()), result


def test_targets_need_the_whole_interval(benchmark: ModuleType) -> None:
    assert benchmark.interval(list(range(5))) is None
    assert benchmark.interval(list(range(6))) == [0, 5]
    assert benchmark.interval(list(range(8))) == [0, 7]
    assert benchmark.interval(list(range(12))) == [2, 9]
    assert benchmark.judge([-0.2, 0.9], 1.0) == "met"
    assert benchmark.judge([1.0, 1.4], 1.0) == "missed"
    assert benchmark.judge([0.4, 1.4], 1.0) == "unclear"
    assert benchmark.judge(None, 1.0) == "unclear"


def test_short_measurement_reports_an_unexercised_investigation(benchmark: ModuleType) -> None:
    rows, pairs = benchmark.measure(torch.ones(16), step_ms=0, batches=4, repeats=2)
    assert [row["comparison"] for row in rows] == ["noise", "healthy", "investigation"]
    assert [row["result"] for row in rows] == [None, "unclear", "not exercised"]
    assert all(row["added_percent"]["interval"] is None for row in rows)
    assert all(row["baseline_us"] > 0 for row in rows)
    assert {name: len(trials) for name, trials in pairs.items()} == {
        "noise": 2, "healthy": 2, "investigation": 2,
    }
