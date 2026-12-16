"""Offline P08 traces for counter schedules, deferral and exact replay."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from dl_core.execution import Schedule, ScheduleManager, TrainingState


def test_overlapping_rules_follow_inclusive_ranges_and_original_offsets() -> None:
    manager = ScheduleManager()
    manager.register(
        "callback:plot",
        [4, {"every": 3, "start": 2, "end": 8}, Schedule(2, "epochs")],
    )
    calls = []
    for iteration in range(1, 13):
        state = TrainingState(iteration=iteration, epoch=iteration // 2)
        for name in manager.collect(state):
            calls.append(iteration)
            manager.complete(name)
        assert manager.collect(state) == ()
    assert calls == [2, 4, 5, 8, 12]
    assert manager.next_thresholds == {"callback:plot": [16, None, 8]}


def test_global_sample_jump_coalesces_even_when_it_crosses_the_inclusive_end() -> None:
    manager = ScheduleManager()
    manager.register("open", Schedule(50, "samples", start=10))
    manager.register("closed", Schedule(10, "samples", end=30))
    state = TrainingState(iteration=1, samples_seen=9)
    assert manager.collect(state) == ()
    state.iteration, state.samples_seen = 2, 115
    assert manager.collect(state) == ("open", "closed")
    assert manager.next_thresholds == {"open": [160], "closed": [None]}
    manager.complete("open")
    manager.complete("closed")
    state.iteration, state.samples_seen = 3, 159
    assert manager.collect(state) == ()
    state.iteration, state.samples_seen = 4, 160
    assert manager.collect(state) == ("open",)


def test_named_updates_remain_distinct_from_skips_and_other_optimizers() -> None:
    manager = ScheduleManager(optimizer_names=["generator", "discriminator"])
    manager.register("generate", Schedule(2, "optimizer_steps", "generator"))
    calls = []
    for iteration, updates in enumerate([0, 1, 2, 2, 2, 3, 4], 1):
        state = TrainingState(
            iteration=iteration,
            optimizer_steps={"generator": updates, "discriminator": iteration},
            skipped_steps={"generator": iteration - updates},
        )
        for name in manager.collect(state):
            manager.complete(name)
            calls.append(iteration)
    assert calls == [3, 7]
    sole = ScheduleManager(["generator"])
    sole.register("generate", {"every": 2, "unit": "optimizer_steps"})
    assert sole.collect(TrainingState(iteration=4, optimizer_steps={"generator": 2})) == (
        "generate",
    )


def test_evaluation_counters_recollect_without_duplicate_callbacks() -> None:
    manager = ScheduleManager()
    manager.register("validation", 3)
    manager.register("test", Schedule(1, "validations"))
    manager.register("callback:plot", [Schedule(1, "tests"), Schedule(1, "validations")])
    state = TrainingState(iteration=3)
    assert manager.collect(state) == ("validation",)
    state.validation_count += 1
    manager.complete("validation")
    assert manager.collect(state) == ("test", "callback:plot")
    manager.complete("callback:plot")
    state.test_count += 1
    manager.complete("test")
    assert manager.collect(state, final=True) == ()
    assert manager.next_thresholds["callback:plot"] == [2, 2]


@pytest.mark.parametrize("name", ["validation", "test", "checkpoint", "recovery"])
@pytest.mark.parametrize(
    ("frequency", "expected"),
    [
        (None, []),
        (0, [5]),
        (2, [2, 4, 5]),
        (5, [5]),
        ({"every": 2, "at_end": False}, [2, 4]),
    ],
)
def test_final_calls(name: str, frequency: object, expected: list[int]) -> None:
    manager = ScheduleManager()
    manager.register(name, frequency)
    calls = []
    for iteration in range(1, 6):
        state = TrainingState(iteration=iteration)
        for operation in manager.collect(state, final=iteration == 5):
            calls.append(iteration)
            manager.complete(operation)
    assert calls == expected
    assert manager.collect(TrainingState(iteration=5), final=True) == ()


def test_extra_final_callbacks_require_opt_in() -> None:
    manager = ScheduleManager()
    manager.register("periodic", 10)
    manager.register("opt_in", {"every": 10, "at_end": True})
    manager.register("log", 0)
    assert manager.collect(TrainingState(iteration=2), final=True) == ("opt_in", "log")


def test_pending_and_dispatch_order_are_stable_across_counters_and_resume() -> None:
    manager = ScheduleManager()
    manager.register("z", Schedule(1, "epochs"))
    manager.register("a", [1, Schedule(1, "epochs")])
    manager.register("m", 0)
    state = TrainingState(iteration=1, epoch=1)
    assert manager.collect(state, final=True) == ("z", "a", "m")
    assert tuple(manager.pending) == ("z", "a", "m")
    manager.complete("a")
    manager.load_state_dict(json.loads(json.dumps(manager.state_dict(), sort_keys=True)))
    assert manager.collect(state, final=True) == ("z", "m")
    with pytest.raises(ValueError, match="backwards"):
        manager.collect(TrainingState(iteration=0))


def test_deferred_recovery_survives_resume_before_pending_and_after_completion() -> None:
    manager = ScheduleManager()
    manager.register("checkpoint", 1000)
    for iteration in [999, 1000, 1002, 1999, 2000]:
        restored = ScheduleManager()
        restored.register("checkpoint", 1000)
        restored.load_state_dict(json.loads(json.dumps(manager.state_dict())))
        manager = restored
        state = TrainingState(iteration=iteration)
        due = manager.collect(state)
        if iteration in (999, 1999):
            assert due == ()
            continue
        assert due == ("checkpoint",)
        assert manager.pending == {"checkpoint": 1000 if iteration < 2000 else 2000}
        if iteration != 1000:
            manager.complete("checkpoint")
            replay = deepcopy(manager)
            replay.load_state_dict(manager.state_dict())
            assert replay.collect(state, final=True) == ()
        assert manager.next_thresholds["checkpoint"] == [2000 if iteration < 2000 else 3000]


def test_coalesced_requests_keep_first_request_and_last_cadence() -> None:
    manager = ScheduleManager()
    manager.register("checkpoint", 100)
    for iteration in [100, 200, 325]:
        assert manager.collect(TrainingState(iteration=iteration)) == ("checkpoint",)
    assert manager.pending["checkpoint"] == 100
    assert manager.next_thresholds["checkpoint"] == [400]
    manager.complete("checkpoint")
    with pytest.raises(ValueError, match="not pending"):
        manager.complete("checkpoint")


@pytest.mark.parametrize(
    "invalid",
    [
        True, -1, 2.0, "4", {}, [1, None], [[1]],
        {"every": 1, "unit": "minutes"},
        {"every": 1, "at_end": "yes"},
        {"every": 1, "unknown": 1},
        {"every": 0, "start": 1},
        {"every": 0, "at_end": False},
        {"every": 1, "start": 0},
        {"every": 1, "start": 3, "end": 2},
        {"every": 1, "optimizer": "a"},
        {"every": 1, "unit": "optimizer_steps"},
        {"every": 1, "unit": "optimizer_steps", "optimizer": "missing"},
    ],
)
def test_invalid_registration_is_atomic(invalid: object) -> None:
    manager = ScheduleManager(["a", "b"])
    with pytest.raises(ValueError):
        manager.register("log", invalid)
    manager.register("log", 2)
    with pytest.raises(ValueError, match="duplicate"):
        manager.register("log", 3)
    assert manager.next_thresholds == {"log": [2]}


@pytest.mark.parametrize("first,second", [("validation", "test"), ("test", "validation")])
def test_recursive_evaluation_is_rejected(first: str, second: str) -> None:
    manager = ScheduleManager()
    with pytest.raises(ValueError, match="Recursive"):
        manager.register(first, Schedule(1, f"{first}s"))
    manager.register(first, Schedule(1, f"{second}s"))
    with pytest.raises(ValueError, match="Recursive"):
        manager.register(second, [2, Schedule(1, f"{first}s")])


@pytest.mark.parametrize(
    "invalid",
    [
        {"next": {"validation": [3]}},
        {"next": {"validation": [2]}},
        {"next": {"validation": [None]}},
        {"pending": {"validation": 5}},
        {"pending": {"unknown": 2}},
        {"completed": {"validation": 2}},
        {"schedules": {}},
    ],
)
def test_corrupt_resume_leaves_pending_state_intact(invalid: dict[str, object]) -> None:
    manager = ScheduleManager()
    manager.register("validation", 2)
    manager.collect(TrainingState(iteration=2))
    before = manager.state_dict()
    with pytest.raises(ValueError):
        manager.load_state_dict({**before, **invalid})
    assert manager.state_dict() == before
