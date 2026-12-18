"""Offline P11 checks for complete snapshots and the training-thread protocol."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, get_ident
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from dl_core.accelerators.cpu import CPUAccelerator
from dl_core.execution import ExecutionContext, ScheduleManager, TrainingState, execution_scope
from dl_core.execution.monitoring import MetricResult
from dl_core.recovery import RecoveryManager
from dl_core.utils.common import MeterTracker
from dl_core.utils.ema import ExponentialMovingAverage


class _Callback:
    callback_id = "monitor"
    count = 0

    def get_state(self) -> dict[str, int]:
        return {"count": self.count}

    def set_state(self, state: dict[str, int]) -> None:
        self.count = state["count"]


class _Trainer:
    """Small stand-in for a prepared ordinary trainer, without invoking any job."""

    def __init__(self, path: Path, rank: int = 0, world: int = 1, **settings: Any) -> None:
        self.config = {"trainer": {"toy": {"iterations": 10}}, "recovery": settings}
        self.checkpoint_dir = path
        self.execution = ExecutionContext(
            run_id="run", attempt_id="a", global_rank=rank, world_size=world
        )
        self.accelerator = CPUAccelerator({})
        self.state = TrainingState()
        self.schedule_manager = ScheduleManager()
        self.schedule_manager.register("validation", 2)
        self.train_meters = MeterTracker()
        self.train_loader = DataLoader(
            TensorDataset(torch.arange(20)), batch_size=2, shuffle=True,
            generator=torch.Generator().manual_seed(17),
        )
        self.data_loader = {"train": self.train_loader}
        self.dataset_wrapper = SimpleNamespace(
            get_data_cycle_state=lambda: {"split": "original"},
            recovery_capability=lambda: "replayable",
        )
        self.global_step = self.data_cycle = self.epochs_no_improvement = 0
        self.best_metric = None
        self.metrics_history = {"train": {}}
        self.current_metrics = {}
        self.metric_managers = {}
        self.carry = 0
        self.commits: list[int] = []
        self.callbacks = SimpleNamespace(
            callbacks=[_Callback()], on_checkpoint=lambda i, logs: self.commits.append(i)
        )
        model = torch.nn.Linear(2, 1)
        model.alias = model.weight
        model.register_buffer("local", torch.tensor(0), persistent=False)
        self.models = {"main": model}
        self.criterions = {"loss": torch.nn.Linear(1, 1)}
        optimizer = torch.optim.AdamW([*model.parameters(), *self.criterions["loss"].parameters()])
        self.optimizers = {"main": optimizer}
        self.schedulers = {"decay": torch.optim.lr_scheduler.StepLR(optimizer, 2)}
        self.ema = ExponentialMovingAverage(self.models)

    def restore_progress_state(self, progress: dict[str, Any]) -> None:
        self.state.load_state_dict(progress["training_state"])
        self.data_cycle = self.state.epoch

    def get_recovery_state(self) -> dict[str, int]:
        return {"carry": self.carry}

    def load_recovery_state(self, state: dict[str, int]) -> None:
        self.carry = state["carry"]
        torch.rand(4)  # emulate setup consuming RNG


@pytest.mark.parametrize("asynchronous", [False, True])
def test_pending_continuation_and_next_shuffled_batch(tmp_path: Path, asynchronous: bool) -> None:
    trainer = _Trainer(tmp_path, asynchronous=asynchronous)
    manager = RecoveryManager(trainer)
    manager.start_cycle()
    iterator = iter(trainer.train_loader)
    next(iterator)
    next(iterator)
    model = trainer.models["main"]
    model.weight.grad = torch.ones_like(model.weight)
    trainer.optimizers["main"].step()
    trainer.schedulers["decay"].step()
    trainer.ema.update()
    trainer.state.iteration = trainer.state.cycle_cursor = 2
    trainer.state.accumulation_steps["main"] = 1
    trainer.state.accumulation_weights["main"] = 2.5
    trainer.state.optimizer_steps["main"] = 1
    model.weight.grad.fill_(3.0)
    model.local.fill_(9)
    loss = trainer.criterions["loss"]
    loss.bias.grad = torch.zeros_like(loss.bias)
    trainer.train_meters.update({"loss": 2.5}, batch_size=3)
    trainer.snapshots = {"train": {"train/loss": MetricResult(value=2.5, evaluation_id=1)}}
    trainer.callbacks.callbacks[0].count = 3
    trainer.carry = 12
    trainer.schedule_manager.collect(trainer.state)
    manager.request()
    manager.progress(clean_in=None)
    manager.close()
    expected_batch = next(iterator)
    expected_rng = (random.random(), np.random.random(), torch.rand(3))
    assert trainer.commits == [2]
    assert trainer.state.accumulation_weights["main"] == 2.5

    restored = _Trainer(tmp_path)
    restored.config["trainer"]["toy"]["continue_model"] = "latest.json"
    restored.models["main"].bias.grad = torch.ones_like(model.bias)
    recovery = RecoveryManager(restored)
    recovery.restore(tmp_path / "latest.json")
    recovery.start_cycle()
    resumed = iter(restored.train_loader)
    for _ in range(restored.state.cycle_cursor):
        next(resumed)
    recovery.resume_rng()
    assert torch.equal(next(resumed)[0], expected_batch[0])
    assert random.random() == expected_rng[0]
    assert np.random.random() == expected_rng[1]
    assert torch.equal(torch.rand(3), expected_rng[2])
    actual = restored.models["main"]
    assert actual.alias is actual.weight and actual.bias.grad is None
    assert torch.equal(actual.weight.grad, model.weight.grad)
    assert torch.equal(restored.criterions["loss"].bias.grad, loss.bias.grad)
    assert actual.local.item() == 9
    assert restored.state == trainer.state
    assert restored.callbacks.callbacks[0].count == 3
    assert restored.carry == 12
    assert restored.train_meters.meters["loss"].count == 3
    assert restored.snapshots == trainer.snapshots
    assert restored.schedule_manager.pending == {"validation": 2}
    assert restored.schedulers["decay"].state_dict() == trainer.schedulers["decay"].state_dict()
    assert torch.equal(
        restored.ema.shadow_params["main"]["weight"], trainer.ema.shadow_params["main"]["weight"]
    )
    for participant in (trainer, restored):
        participant.optimizers["main"].step()
    torch.testing.assert_close(actual.weight, model.weight, rtol=0, atol=0)
    recovery.close()


@pytest.mark.parametrize("change, expected", [
    ("workers", "prefetched"), ("stream", "map-style"), ("capability", "best_effort"),
    ("alias", "topology"), ("dtype", "Incompatible tensor"), ("config", "config_fingerprint"),
    ("sampler", "topology"), ("unknown", "does not declare"), ("frozen", "topology"),
    ("eval", "validation .*best_effort"), ("lookahead", "unconsumed lookahead"),
    ("order", "config_fingerprint"),
])
def test_strict_rejection_precedes_mutation(tmp_path: Path, change: str, expected: str) -> None:
    source = _Trainer(tmp_path)
    source.state.iteration = 3
    if change == "order":
        source.config["callbacks"] = {"first": {}, "second": {}}
    manager = RecoveryManager(source)
    manager.request()
    manager.close()
    target = _Trainer(tmp_path)
    if change == "workers":
        target.train_loader.num_workers = 1
    elif change == "stream":
        target.train_loader = iter([])
    elif change == "capability":
        target.dataset_wrapper.recovery_capability = lambda: "best_effort"
    elif change == "unknown":
        del target.dataset_wrapper.recovery_capability
    elif change == "frozen":
        target.models["main"].weight.requires_grad_(False)
    elif change == "sampler":
        target.train_loader.sampler.replacement = True
    elif change == "eval":
        dataset = TensorDataset(torch.arange(4))
        dataset.recovery_capability = lambda: "best_effort"
        target.data_loader["validation"] = DataLoader(dataset)
    elif change == "lookahead":
        target._next_batch = torch.tensor([0])
    elif change == "alias":
        del target.models["main"].alias
    elif change == "dtype":
        target.criterions["loss"].double()
    elif change == "config":
        target.config["seed"] = 1
    elif change == "order":
        target.config["callbacks"] = {"second": {}, "first": {}}
    original = target.models["main"].weight.detach().clone()
    recovery = RecoveryManager(target)
    with pytest.raises(RuntimeError, match=expected):
        recovery.restore(tmp_path / "latest.json")
    assert target.state.iteration == 0
    assert torch.equal(target.models["main"].weight, original)
    recovery.close(abort=True)


def test_pending_ddp_buffer_sync_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A no_sync boundary must not introduce an extra broadcast on restart."""

    class Wrapped:
        def __init__(self, module: torch.nn.Module, sync: bool) -> None:
            self.module = module
            self.require_forward_param_sync = sync

    monkeypatch.setattr("dl_core.recovery.state.DistributedDataParallel", Wrapped)
    source = _Trainer(tmp_path)
    source.models = {"main": Wrapped(source.models["main"], False)}
    source.models["main"].module.local.fill_(19)
    recovery = RecoveryManager(source)
    recovery.request()
    recovery.close()
    target = _Trainer(tmp_path)
    target.models = {"main": Wrapped(target.models["main"], True)}
    restored = RecoveryManager(target)
    restored.restore(tmp_path / "latest.json")
    assert not target.models["main"].require_forward_param_sync
    assert target.models["main"].module.local.item() == 19
    restored.close()


def test_source_rejects_repeated_shuffle_using_model_rng(tmp_path: Path) -> None:
    trainer = _Trainer(tmp_path)
    trainer.train_loader.sampler.generator = None
    source = RecoveryManager(trainer)
    source.start_cycle()
    trainer.state.cycle_cursor = trainer.state.iteration = 12
    trainer._cycle_pass_complete = True
    source.request()
    source.close()
    target = _Trainer(tmp_path)
    target.train_loader.sampler.generator = None
    restored = RecoveryManager(target)
    with pytest.raises(RuntimeError, match="dedicated sampler generator"):
        restored.restore(tmp_path / "latest.json")
    restored.close(abort=True)


@pytest.mark.parametrize("reason, terminal", [("early_stopping", True), ("preemption", False)])
def test_stop_state_and_live_recorder(tmp_path: Path, reason: str, terminal: bool) -> None:
    source = _Trainer(tmp_path)
    source.stop_training = True
    source.stop_reason = reason
    recovery = RecoveryManager(source)
    events = []
    with execution_scope(
        source.execution, phase="train",
        sink=lambda kind, context, error: events.append((kind, context.phase, context.stage_name)),
    ):
        recovery.request()
        recovery.close()
    assert ("begin", "train", "recovery.capture") in events
    assert ("end", "train", "recovery.commit") in events
    target = _Trainer(tmp_path)
    restored = RecoveryManager(target)
    restored.restore(tmp_path / "latest.json")
    assert target.stop_training is terminal
    assert target.stop_reason == (reason if terminal else None)
    restored.close()


def test_request_bounds_and_urgency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = _Trainer(tmp_path, asynchronous=False, max_delay_iterations=2, max_delay_seconds=10)
    recovery = RecoveryManager(trainer)
    clock = [0.0]
    monkeypatch.setattr("dl_core.recovery.manager.time.monotonic", lambda: clock[0])
    trainer.state.iteration = 15
    recovery.request()
    recovery.progress(clean_in=2)
    assert trainer.commits == []
    trainer.state.iteration = 16
    recovery.request()
    clock[0] = 10.0
    recovery.progress(clean_in=1)
    assert recovery.metrics["requested_iteration"] == 15
    assert trainer.commits == [16]
    trainer.state.iteration = 21
    recovery.request()
    recovery.progress(clean_in=3)
    assert trainer.commits == [16, 21]
    trainer.state.iteration = 22
    recovery.request(urgent=True, deadline=9.9)
    recovery.progress(clean_in=2)
    assert recovery.metrics["deadline_missed"]
    trainer.state.iteration = 23
    recovery.request()
    recovery.progress(clean_in=1)
    trainer.state.iteration = 24
    recovery.progress(clean_in=0)
    recovery.close()
    assert trainer.commits == [16, 21, 22, 24]


def test_one_inflight_coalesces_newest_and_drains(tmp_path: Path) -> None:
    trainer = _Trainer(tmp_path)
    recovery = RecoveryManager(trainer)
    entered, release = Event(), Event()
    write = recovery.store.write
    owner = get_ident()
    received = []
    trainer.callbacks.on_checkpoint = lambda i, logs: received.append((i, logs["loss"]))

    def slow_write(*args: Any) -> dict[str, Any]:
        assert get_ident() != owner
        entered.set()
        assert release.wait(5)
        return write(*args)

    recovery.store.write = slow_write
    for iteration in [1, 2, 3]:
        trainer.state.iteration = iteration
        trainer.models["main"].local.fill_(iteration)
        trainer.current_metrics["loss"] = iteration
        recovery.request()
        recovery.progress(clean_in=0)
    assert entered.wait(5)
    assert not received
    release.set()
    recovery.close()
    assert received == [(1, 1), (3, 3)]
    assert recovery.store.load_latest()[1]["buffers"]["models/main"]["local"].item() == 3


def test_rank_local_gradients_joint_preemption_and_writer_failure(tmp_path: Path) -> None:
    barrier = Barrier(2, timeout=10)
    reports = [None, None]

    def run(rank: int) -> None:
        trainer = _Trainer(tmp_path, rank, 2)
        recovery = RecoveryManager(trainer)
        owner = get_ident()

        def gather(value: Any) -> list[Any]:
            assert get_ident() == owner
            reports[rank] = value
            barrier.wait()
            result = reports.copy()
            barrier.wait()
            return result

        recovery.store.gather = gather
        recovery.max_seconds += rank
        with pytest.raises(RuntimeError, match="policy disagrees"):
            recovery.progress()
        recovery.max_seconds -= rank
        model = trainer.models["main"]
        model.weight.grad = torch.full_like(model.weight, float(rank + 1))
        trainer.state.accumulation_steps["main"] = 1
        trainer.state.iteration = 15
        if rank == 1:
            recovery.request(urgent=True)
        recovery.progress(clean_in=1)
        model.weight.grad = None
        recovery.restore(tmp_path / "latest.json")
        assert torch.all(model.weight.grad == rank + 1)
        assert trainer.commits == [15]
        trainer.state.iteration = 16

        def fail(*args: Any) -> None:
            raise OSError("disk full")

        if rank:
            recovery.store.write = fail
        recovery.request()
        with pytest.raises(RuntimeError, match="rank 1 writer failed: disk full"):
            recovery.close()
        assert recovery.store.load_latest()[2]["iteration"] == 15

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run, (0, 1)))
