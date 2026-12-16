"""Evaluation identity, independent monitoring and scheduled callback dispatch."""

import json
from dataclasses import FrozenInstanceError
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest
import torch

from dl_core.accelerators.multi_gpu import _check_forward_scope
from dl_core.callbacks import CheckpointCallback, EarlyStoppingCallback, LocalMetricTrackerCallback
from dl_core.core.base_callback import Callback, CallbackList
from dl_core.core.optimization import Optimization
from dl_core.execution import TrainingState, current_context
from dl_core.execution.monitoring import MetricMonitor, MetricResult, MetricStatus
from dl_core.execution.scheduling import ScheduleManager


def test_metric_outputs_keep_sibling_validity_and_identity() -> None:
    outputs = {
        "accuracy": torch.tensor(0.5),
        "auc": MetricResult(status=MetricStatus.UNDEFINED, reason="one class"),
        "skipped": MetricResult(status=MetricStatus.SKIPPED, count=0),
        "loss": float("nan"),
        "absent": None,
    }
    results = {
        key: MetricResult.wrap(value, evaluation_id=7, count=12)
        for key, value in outputs.items()
    }
    assert results["accuracy"] == MetricResult(0.5, count=12, evaluation_id=7)
    assert results["auc"].reason == "one class"
    assert results["skipped"].count == 0
    assert results["loss"].status == MetricStatus.NON_FINITE
    assert results["absent"].status == MetricStatus.UNDEFINED
    assert results["absent"].reason and results["loss"].reason
    assert all(result.evaluation_id == 7 for result in results.values())
    with pytest.raises(FrozenInstanceError):
        results["accuracy"].value = 0.0
    with pytest.raises(ValueError, match="different evaluation"):
        MetricResult.wrap(results["accuracy"], evaluation_id=8)
    with pytest.raises(RuntimeError, match="broken metric"):
        CallbackList().on_snapshot(
            "validation", 1, 7,
            {"loss": MetricResult(status=MetricStatus.ERROR, reason="broken metric")},
        )


def test_monitor_threshold_and_smoothing_survive_resume() -> None:
    options = dict(
        min_delta=0.01, relative_delta=0.1, smoothing=0.5, min_observations=2,
        min_count=2, invalid_limit=2,
    )
    monitor = MetricMonitor("loss", **options)
    assert monitor.update("a", {"loss": MetricResult(1.0, count=1)}) is None
    assert monitor.invalid_streak == 1
    assert monitor.update("b", {"loss": MetricResult(1.0, count=3)}) is None
    assert monitor.best_value is None
    assert monitor.update("c", {"loss": MetricResult(0.8, count=3)}) == 0.9
    monitor.update("d", {"loss": MetricResult(0.8, count=3)})
    assert monitor.best_value == pytest.approx(0.85)
    assert monitor.reference == 0.9
    assert monitor.wait == 1
    resumed = MetricMonitor("loss", **options)
    resumed.load_state_dict(json.loads(json.dumps(monitor.state_dict())))
    assert resumed.update("c", {}) is None
    assert resumed.invalid_streak == 0
    assert resumed.update("e", {"loss": MetricResult(0.7, count=3)}) == pytest.approx(0.775)
    assert resumed.wait == 0 and resumed.improved
    resumed.update("f", {})
    resumed.update("g", {"loss": float("inf")})
    assert resumed.failed and resumed.wait == 0


def test_checkpoint_stop_and_lr_consume_each_evaluation_once() -> None:
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=0
    )
    key = "validation/accuracy"
    saves = []
    trainer = Optimization()
    trainer.state = TrainingState(scheduler_steps={"lr": 0})
    trainer.schedulers = {"lr": scheduler}
    trainer._scheduler_intervals = {"lr": "validation"}
    trainer.scheduler_monitors = {"lr": MetricMonitor(key, "max")}
    trainer.accelerator = SimpleNamespace(wait_for_everyone=lambda: None)
    trainer.stop_training = False
    trainer.save_selected_weights = lambda index, name: saves.append((index, name, parameter.item()))
    select = CheckpointCallback(monitor=key, mode="max", callback_id="select")
    stop = EarlyStoppingCallback(monitor=key, mode="max", patience=2, min_delta=0.1)
    callbacks = CallbackList([select, stop])
    callbacks.set_trainer(trainer)
    callbacks.register_schedules(ScheduleManager())
    for index, value in enumerate([0.7, 0.75, None, 0.74], 1):
        trainer.state.evaluation_id = index
        with torch.no_grad():
            parameter.fill_(index)
        results = MappingProxyType({key: MetricResult(value, evaluation_id=index)})
        for _ in range(2):
            callbacks.on_snapshot("validation", index, index, results)
            trainer.step_schedulers("validation", results=results)
        callbacks.on_iteration_end(index, {key: value})
        callbacks.on_snapshot("train", index, str(index), {})
        assert trainer.stop_training == (index == 4)
    assert saves == [(1, "select", 1), (2, "select", 2)]
    assert stop.stop_reason == "convergence"
    assert stop.monitors[key].wait == 2
    assert select.metric_monitor.wait == 1
    assert trainer.state.scheduler_steps["lr"] == 3
    assert optimizer.param_groups[0]["lr"] == 0.05


@pytest.mark.parametrize("policy, expected", [("any", True), ("all", False)])
def test_multi_target_partial_validity_and_invalid_limit(policy: str, expected: bool) -> None:
    metrics = [
        {"monitor": "loss", "target_value": 0.1},
        {"monitor": "auc", "mode": "max", "target_mode": "greater_equal", "target_value": 0.8},
    ]
    stop = EarlyStoppingCallback(metrics=metrics, invalid_limit=2, stop_condition=policy)
    trainer = SimpleNamespace(stop_training=False)
    stop.set_trainer(trainer)
    stop.on_snapshot("validation", 1, 1, {"validation/loss": MetricResult(0.1)})
    assert trainer.stop_training is expected
    assert stop.monitors["auc"].wait == 0
    if expected:
        assert stop.stop_reason == "target_reached"
        return
    saved = stop.get_state()
    stop.on_snapshot("validation", 2, 2, {})
    assert stop.stop_reason == "monitoring_failure"
    assert stop.monitors["auc"].best_value is None
    resumed = EarlyStoppingCallback(metrics=metrics, invalid_limit=2, stop_condition=policy)
    resumed.set_state(saved)
    resumed.set_trainer(SimpleNamespace(stop_training=False))
    resumed.on_snapshot("validation", 1, 1, {})
    assert not resumed.trainer.stop_training
    resumed.on_snapshot("validation", 2, 2, {
        "validation/loss": MetricResult(0.09), "validation/auc": MetricResult(0.9),
    })
    assert resumed.stop_reason == "target_reached"


@pytest.mark.parametrize("main", [True, False])
def test_callback_scope_and_independent_schedules(main: bool) -> None:
    events = []

    class Recorder(Callback):
        def on_training_start(self, logs: dict[str, Any] | None = None) -> None:
            events.append(("start", self.callback_id))

        def on_scheduled(self, event: Any) -> None:
            events.append((event, self.callback_id))
            if self.scope != "all_ranks":
                assert current_context().callback_scope == self.scope
                with pytest.raises(RuntimeError, match="all_ranks"):
                    self.gather_metric(0.5)

    scopes = ["all_ranks", "main_rank", "per_rank"]
    callbacks = CallbackList([
        Recorder(callback_id=scope, scope=scope, frequency=[2, {"every": 4}])
        for scope in scopes
    ])
    callbacks.set_trainer(SimpleNamespace(
        accelerator=SimpleNamespace(is_main_process=lambda: main)
    ))
    manager = ScheduleManager()
    callbacks.register_schedules(manager)
    callbacks.on_training_start()
    for name in manager.collect(TrainingState(iteration=4)):
        callbacks.on_scheduled(name, 4)
        manager.complete(name)
    assert not manager.collect(TrainingState(iteration=5), final=True)
    expected = scopes if main else ["all_ranks", "per_rank"]
    assert events == [(event, scope) for event in ("start", 4) for scope in expected]
    assert current_context() is None
    with pytest.raises(ValueError, match="scope"):
        Recorder(scope="host")


def test_uneven_batch_hooks_and_failure_cleanup_cannot_enter_collectives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class Probe(Callback):
        def on_batch_start(self, batch: int, mode: str, batch_data: dict) -> None:
            with pytest.raises(RuntimeError, match="all_ranks"):
                self.gather_metric(0.25)
            with pytest.raises(RuntimeError, match="all_ranks"):
                _check_forward_scope(torch.nn.Identity(), ())
            calls.append(mode)

        def on_training_end(self, logs: dict[str, Any] | None = None) -> None:
            calls.append("cleanup")

    callbacks = CallbackList([Probe()])
    callbacks.set_trainer(SimpleNamespace(accelerator=SimpleNamespace()))
    monkeypatch.setattr(
        callbacks, "_sync_callback_enabled", lambda _: pytest.fail("unexpected all_reduce")
    )
    for split in ("validation", "test"):
        callbacks.on_batch_start(0, split, {})
    callbacks.on_training_end(synchronize=False)
    assert calls == ["validation", "test", "cleanup"]


def test_reordered_callbacks_restore_their_own_monitor_history() -> None:
    high = CheckpointCallback(monitor="score", mode="max", callback_id="high")
    low = CheckpointCallback(monitor="score", mode="min", callback_id="low")
    initial = CallbackList([high, low])
    saves = []
    trainer = SimpleNamespace(
        save_selected_weights=lambda index, name: saves.append((index, name))
    )
    initial.set_trainer(trainer)
    for index in (1, 2):
        initial.on_snapshot("validation", index, index, {"score": MetricResult(index)})
    saved = {callback.callback_id: callback.get_state() for callback in initial.callbacks}
    restored = CallbackList([
        CheckpointCallback(monitor="score", mode="min", callback_id="low"),
        CheckpointCallback(monitor="score", mode="max", callback_id="high"),
    ])
    restored.set_trainer(trainer)
    for callback in restored.callbacks:
        callback.set_state(saved[callback.callback_id])
    restored.on_snapshot("validation", 2, 2, {"score": MetricResult(100)})
    restored.on_snapshot("validation", 3, 3, {"score": MetricResult(0)})
    assert saves == [(1, "high"), (1, "low"), (2, "high"), (3, "low")]


def test_required_checkpoint_failure_preserves_cleanup_hook() -> None:
    finalized = []

    class Publisher(Callback):
        required_hooks = frozenset({"on_checkpoint"})

        def on_checkpoint(self, epoch: int, metrics: dict[str, Any]) -> None:
            raise OSError("publication failed")

        def on_training_finalized(self, logs: dict[str, Any] | None = None) -> None:
            finalized.append(self.callback_id)

    callbacks = CallbackList([Publisher(callback_id="upload", scope="main_rank")])
    callbacks.set_trainer(SimpleNamespace(accelerator=None))
    with pytest.raises(RuntimeError, match="publication failed"):
        callbacks.on_checkpoint(7, {})
    callbacks.on_training_finalized()
    assert finalized == ["upload"]


@pytest.mark.parametrize("ids", [("a", "b"), (1, 2), ("a", 1, "b", 2)])
def test_tracker_and_monitor_ignore_nonconsecutive_duplicates_after_restore(
    ids: tuple[str | int, ...],
) -> None:
    records = []
    artifacts = SimpleNamespace(append_final_jsonl=lambda path, payload: records.append(payload))
    trainer = SimpleNamespace(artifact_manager=artifacts)
    tracker = LocalMetricTrackerCallback()
    tracker.set_trainer(trainer)
    monitor = MetricMonitor("test/accuracy", mode="max")
    results = {"test/accuracy": MetricResult(0.8), "test/loss": MetricResult(None)}
    for identity in ids:
        tracker.on_snapshot("test", 4, identity, results)
        assert monitor.update(identity, results) == 0.8
    tracker.on_snapshot("test", 4, ids[0], results)
    assert monitor.update(ids[0], results) is None
    tracker.on_test_end(4, {"accuracy": 0.8})
    restored = LocalMetricTrackerCallback()
    restored.set_trainer(trainer)
    restored.set_state(json.loads(json.dumps(tracker.get_state())))
    resumed = MetricMonitor("test/accuracy", mode="max")
    resumed.load_state_dict(json.loads(json.dumps(monitor.state_dict())))
    for identity in ids:
        restored.on_snapshot("test", 4, identity, results)
        assert resumed.update(identity, results) is None
    restored.on_iteration_end(4, {"test/accuracy": 0.8})
    assert resumed.observations == len(ids)
    assert resumed.wait == len(ids) - 1
    assert records == [{"metric": "test/accuracy", "step": 4, "iteration": 4, "value": 0.8}] * len(ids)
