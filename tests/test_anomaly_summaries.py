"""Opt-in batch summaries: input waits, phase boundaries and the disabled path."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from dl_core.core import TRAINER_REGISTRY
from dl_core.execution import ExecutionContext, TrainingState, execution_scope
from dl_core.profiling import Profiler, begin_batch, end_batch, observe_batch

from test_iteration_trainer import _build_trainer
from test_training_workflows import workflow  # noqa: F401

_CLOCK = "dl_core.profiling.anomalies.monotonic_ns"


def _fail() -> int:
    raise AssertionError("disabled summaries must not read the clock")


def _complete(phase: str, index: int, state: TrainingState) -> None:
    summary = begin_batch(phase, index, state)
    observe_batch({"x": torch.ones(1)}, 1)
    end_batch(summary, state)


def test_disabled_summaries_do_no_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_CLOCK, _fail)
    state = TrainingState()
    _complete("train", 0, state)  # No active profiler.
    with Profiler(tmp_path) as profile:
        assert begin_batch("train", 0, state) is None
        _complete("train", 0, state)
    assert profile.summaries is None and profile.open_batch is None


@pytest.mark.parametrize("settings, message", [
    ({"anomalies": 1}, "boolean"),
    ({"anomalies": True, "mode": "direct"}, "adaptive"),
    ({"anomalies": True, "mode": "detailed"}, "adaptive"),
])
def test_invalid_opt_in_is_rejected(tmp_path: Path, settings: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Profiler(tmp_path, **settings)


def test_waits_reuse_scope_timestamps_and_separate_lookahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([100, 900])
    monkeypatch.setattr(_CLOCK, clock.__next__)
    state = TrainingState(iteration=7, optimizer_steps={"fit": 3})
    wait = ExecutionContext(component_type="data_wait", component_name="train")
    decode = replace(wait, stage_name="decode")
    with Profiler(tmp_path, anomalies=True) as profile:
        summary = begin_batch("train", 2, state)
        for status, ctx, now in (
            ("begin", wait, 110), ("begin", decode, 115), ("begin", wait, 120),
            ("end", wait, 130), ("end", decode, 140), ("end", wait, 150),
        ):
            profile.record(status, ctx, None, now)
        observe_batch({"x": torch.ones(2, 3), "more": [torch.ones(2)], "id": ["a", "b"]}, 2)
        profile.record("begin", wait, None, 200)
        profile.record("exception", wait, RuntimeError(), 205)
        state.optimizer_steps["fit"] += 1
        end_batch(summary, state, boundary=True)
    assert list(profile.summaries["train"]) == [{
        "phase": "train", "iteration": 7, "batch": 2, "start_ns": 100, "wall_ns": 800,
        "data_wait_ns": 40, "lookahead_wait_ns": 5, "rows": 2, "elements": 8,
        "updates": 1, "boundary": True, "traced": False,
    }]


@pytest.mark.parametrize("phase, change, expected", [
    ("train", {"optimizer_steps": {"a": 1, "b": 1}}, 2),
    ("train", {"skipped_steps": {"a": 1}}, 1),
    ("train", {"accumulation_steps": {"a": 1}}, 0),
    ("train", {}, None),
    ("validation", {"accumulation_steps": {"a": 1}}, None),
])
def test_updates_distinguish_accumulation_from_unknown(
    tmp_path: Path, phase: str, change: dict, expected: int | None,
) -> None:
    state = TrainingState()
    with Profiler(tmp_path, anomalies=True) as profile:
        summary = begin_batch(phase, 0, state)
        observe_batch({}, 1)
        for name, values in change.items():
            getattr(state, name).update(values)
        end_batch(summary, state)
    assert profile.summaries[phase][0]["updates"] == expected


def test_phases_are_bounded_isolated_and_drop_incomplete_batches(tmp_path: Path) -> None:
    state = TrainingState()
    with Profiler(tmp_path / "outer", anomalies=True) as outer:
        _complete("train", 0, state)
        for index in range(70):
            _complete("validation", index, state)
        with Profiler(tmp_path / "inner", anomalies=True) as inner:
            _complete("test", 0, state)

        end_batch(begin_batch("train", 1, state), state)  # Exhausted without a batch.
        interrupted = begin_batch("train", 1, state)
        observe_batch({}, 1)
        _complete("validation", 70, state)
        end_batch(interrupted, state)
        assert outer.open_batch is None
    assert {phase: len(rows) for phase, rows in outer.summaries.items()} == {
        "train": 1, "validation": 64, "test": 0,
    }
    assert [row["batch"] for row in outer.summaries["validation"]] == list(range(7, 71))
    assert {phase: len(rows) for phase, rows in inner.summaries.items()} == {
        "train": 0, "validation": 0, "test": 1,
    }


def test_epoch_lookahead_is_charged_to_the_pass_it_blocks(tmp_path: Path) -> None:
    trainer = _build_trainer()
    del trainer.trainer_config["iterations"]
    trainer.trainer_config["epochs"] = 1
    trainer._save_checkpoint = lambda iteration, filename=None: None
    with Profiler(tmp_path, anomalies=True) as profile:
        with execution_scope(trainer.execution, sink=profile.record):
            trainer.perform_training()
    first, last = profile.summaries["train"]
    assert first["data_wait_ns"] > 0 and first["lookahead_wait_ns"] > 0
    assert last["data_wait_ns"] == last["lookahead_wait_ns"] == 0
    assert (first["boundary"], last["boundary"]) == (True, True)


@pytest.mark.parametrize("enabled", [False, True])
def test_trainer_summarizes_each_phase_only_when_enabled(
    workflow: dict[str, Any], monkeypatch: pytest.MonkeyPatch, enabled: bool,  # noqa: F811
) -> None:
    profiles = []

    class Captured(Profiler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            profiles.append(self)

    monkeypatch.setattr("dl_core.profiling.Profiler", Captured)
    if enabled:
        workflow["diagnostics"] = {"profile": {"anomalies": True, "initial_steps": 1}}
    else:
        workflow["diagnostics"] = True
        monkeypatch.setattr(_CLOCK, _fail)
    trainer = TRAINER_REGISTRY.get("two_losses", workflow)
    trainer.run()
    profile, = profiles
    if not enabled:
        assert profile.summaries is None
        return

    train = list(profile.summaries["train"])
    keys = ("iteration", "batch", "rows", "updates", "boundary")
    assert [tuple(row[key] for key in keys) for row in train] == [
        (0, 0, 2, 0, True), (1, 1, 2, 1, False), (2, 2, 1, 1, True),
    ]
    assert train[0]["traced"]
    for row in train:
        assert 0 < row["data_wait_ns"] < row["wall_ns"]
        assert row["lookahead_wait_ns"] == 0 and row["elements"] >= row["rows"]
    validation = list(profile.summaries["validation"])
    assert [tuple(row[key] for key in keys) for row in validation] == [
        (iteration, batch, rows, None, batch == 0)
        for iteration in (1, 2, 3) for batch, rows in ((0, 2), (1, 1))
    ]
    assert [row["rows"] for row in profile.summaries["test"]] == [1]
