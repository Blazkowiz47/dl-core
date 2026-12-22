"""Deterministic timing patterns for the standalone batch detector."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch

from dl_core.execution import TrainingState
from dl_core.profiling import Profiler, begin_batch, end_batch, observe_batch
from dl_core.profiling.detector import check_batch, new_detector


def _batch(index: int, wall: int = 100, **changes: Any) -> dict[str, Any]:
    return {
        "phase": "train", "iteration": index, "batch": index, "wall_ns": wall,
        "elements": 1000, "updates": 1, "boundary": index == 0, "traced": False,
    } | changes


def _alerts(count: int, build: Callable[[int], dict]) -> list[dict]:
    detector = new_detector()
    found = (check_batch(detector, build(index)) for index in range(count))
    return [alert for alert in found if alert is not None]


def _kinds(alerts: list[dict]) -> list[tuple[str, int]]:
    return [(alert["kind"], alert["iteration"]) for alert in alerts]


def test_one_spike_is_reported_once_with_its_reference() -> None:
    alert, = _alerts(200, lambda i: _batch(i, 400 if i == 40 else 100))
    assert alert == {
        "kind": "spike", "phase": "train", "iteration": 40, "batch": 40,
        "updates": 1, "size": 40, "observed_ns": 400, "reference_ns": 100,
        "limit_ns": 150, "slow": 1, "eligible": 30, "lost": 300 / 3300,
    }


def test_every_seventeenth_batch_alerts_without_reusing_evidence() -> None:
    alerts = _alerts(120, lambda i: _batch(i, 300 if i and i % 17 == 0 else 100))
    assert _kinds(alerts) == [
        ("spike", 17), ("spike", 34), ("repeated", 51), ("repeated", 119),
    ]
    assert alerts[-1]["eligible"] == 64 and alerts[-1]["slow"] == 4
    assert alerts[-1]["lost"] == 800 / 7200


def test_regular_updates_and_size_changes_are_normal() -> None:
    def accumulate(index: int) -> dict:
        update = index % 8 == 7
        return _batch(index, 250 if update else 100, updates=int(update))

    assert _alerts(400, accumulate) == []
    assert _alerts(200, lambda i: _batch(i, 100 if i < 40 else 130,
                                         elements=1000 if i < 40 else 1300)) == []


def test_shift_at_the_same_size_is_drift() -> None:
    alert, = _alerts(300, lambda i: _batch(i, 100 if i < 40 else 130))
    assert (alert["kind"], alert["iteration"]) == ("drift", 50)
    assert (alert["observed_ns"], alert["reference_ns"], alert["slow"]) == (130, 100, 0)


def test_slow_drift_uses_the_fixed_reference() -> None:
    alerts = _alerts(200, lambda i: _batch(i, 100_000 + 200 * i))
    assert _kinds(alerts) == [("drift", 122)]
    assert alerts[0]["reference_ns"] == 102_200


def test_sustained_slowdown_is_not_reported_again_as_drift() -> None:
    assert _kinds(_alerts(300, lambda i: _batch(i, 100 if i < 40 else 160))) == [("repeated", 42)]


def test_noisy_group_widens_its_limit() -> None:
    # Alternating values have a large MAD, so 220 is within normal variation.
    assert _alerts(100, lambda i: _batch(i, 220 if i % 20 == 19 else (100, 140)[i % 2])) == []


@pytest.mark.parametrize(("spread", "shifted", "expected"), [
    (1, 130, [("drift", 50)]),
    (12, 130, []),  # 30 percent is within three deviations of 24.
    (12, 200, [("drift", 50)]),
])
def test_drift_must_exceed_the_noise(
    spread: int, shifted: int, expected: list[tuple[str, int]],
) -> None:
    # Every eight batches have the same median and a deviation of twice the spread.
    offsets = (-3, -2, -1, 0, 0, 1, 2, 3)
    assert _kinds(_alerts(200, lambda i: _batch(
        i, (100 if i < 40 else shifted) + spread * offsets[i % 8]
    ))) == expected


@pytest.mark.parametrize(("spread", "normal", "expected"), [
    (12, range(0), [("drift", 194)]),
    (12, range(300, 318), [("drift", 194)]),  # A short recovery does not repeat the alert.
    (12, range(152, 400), []),  # A slowdown of 32 batches does not last.
    (24, range(0), []),  # 30 percent is within one deviation of 48.
])
def test_longer_comparison_confirms_lasting_drift_in_noise(
    spread: int, normal: range, expected: list[tuple[str, int]],
) -> None:
    # The shift of 30 percent stays below the limit of the 16 batch comparison.
    offsets = (-3, -2, -1, 0, 0, 1, 2, 3)
    alerts = _alerts(400, lambda i: _batch(
        i, (100 if i < 120 or i in normal else 130) + spread * offsets[i % 8]
    ))
    assert _kinds(alerts) == expected
    for alert in alerts:
        assert (alert["observed_ns"], alert["reference_ns"], alert["compared"]) == (130, 100, 96)
        assert alert["first_iteration"] == 99


def test_alerts_record_where_their_evidence_begins() -> None:
    alerts = _alerts(120, lambda i: _batch(i, 300 if i and i % 17 == 0 else 100))
    # Spikes stand alone. The window starts at the first judged batch, then holds 64.
    assert [alert.get("first_iteration") for alert in alerts] == [None, None, 11, 56]

    def accumulate(index: int) -> dict:
        update = index % 8 == 7
        wall = 100 if not update else 250 if index < 320 else 325
        return _batch(index, wall, updates=int(update))

    # Only every eighth iteration updates. The first one in the window is 263.
    alert, = _alerts(400, accumulate)
    assert (alert["kind"], alert["iteration"], alert["compared"]) == ("drift", 383, 16)
    assert alert["first_iteration"] == 263

    # The training iteration is constant across validation batches.
    alert, = _alerts(100, lambda i: _batch(
        i, 100 if i < 40 else 130, phase="validation", iteration=200,
    ))
    assert alert["first_iteration"] == alert["iteration"] == 200


def test_severe_repeated_slowdowns_are_found_in_noise() -> None:
    offsets = (-3, -2, -1, 0, 0, 1, 2, 3)
    assert _kinds(_alerts(60, lambda i: _batch(
        i, 400 if i and i % 17 == 0 else 100 + 12 * offsets[i % 8]
    ))) == [("spike", 17), ("spike", 34), ("repeated", 51)]


@pytest.mark.parametrize("change", [{"traced": True}, {"boundary": True}, {"armed": True}])
def test_excluded_batches_neither_alert_nor_change_baselines(change: dict) -> None:
    detector = new_detector()
    for index in range(20):
        assert check_batch(detector, _batch(index)) is None
    before = deepcopy(detector["groups"]), deepcopy(detector["phases"]["train"]["window"])
    for index in range(20, 30):
        assert check_batch(detector, _batch(index, 5000, **change)) is None
    assert (detector["groups"], detector["phases"]["train"]["window"]) == before


def test_startup_and_learning_do_not_alert() -> None:
    assert _alerts(11, lambda i: _batch(i, 5000 if i in (1, 2, 5, 10) else 100)) == []


def test_state_is_bounded_and_phases_are_separate() -> None:
    detector = new_detector()
    for index in range(1000):
        check_batch(detector, _batch(index, elements=2 ** (index % 40 + 1)))
        check_batch(detector, _batch(index, 900, phase="validation", elements=2, updates=None))
    assert len(detector["groups"]) == 16
    assert all(len(group["times"]) <= 32 for group in detector["groups"].values())
    assert detector["phases"]["validation"]["slow"] == 0
    assert all(len(phase["window"]) <= 64 for phase in detector["phases"].values())


def test_completed_batches_reach_the_profiler_alerts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = [tick for i in range(30) for tick in (i * 1000, i * 1000 + (400 if i == 20 else 100))]
    monkeypatch.setattr("dl_core.profiling.anomalies.monotonic_ns", iter(ticks).__next__)
    state = TrainingState()
    with Profiler(tmp_path, anomalies=True) as profile:
        for index in range(30):
            state.iteration = index
            summary = begin_batch("train", index, state)
            observe_batch({"x": torch.ones(4)}, 4)
            end_batch(summary, state)
    assert _kinds(list(profile.alerts)) == [("spike", 20)]
    assert Profiler(tmp_path).detector is None
