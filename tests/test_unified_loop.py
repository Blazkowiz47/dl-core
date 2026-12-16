"""Ordinary trainer budgets, reporting windows and successful update events."""

from __future__ import annotations

from itertools import repeat
from unittest.mock import Mock
from typing import Any

import pytest
import torch

from dl_core.accelerators.cpu import CPUAccelerator
from dl_core.core.base_callback import Callback, CallbackList
from dl_core.core.iteration_trainer import Trainer
from dl_core.core.training_budget import TrainingBudget
from dl_core.execution import ExecutionContext, current_context, execution_scope

from test_iteration_trainer import _DatasetStub


class _Trainer(Trainer):
    def setup_artifact_manager(self) -> None:
        """Keep these component-level tests in memory."""

    def forward_step(self, batch_data: dict[str, Any]) -> dict[str, Any]:
        assert current_context().batch_size == len(batch_data["image"])
        return {"loss": self.model(batch_data["image"]).mean()}


def _trainer(accumulation: int = 1, **options: Any) -> _Trainer:
    trainer = _Trainer({
        "trainer": {"example": {
            "skip_baseline_eval": True,
            "checkpoint_frequency": None,
            "validation_frequency": None,
            "test_frequency": None,
            **options,
        }},
    })
    trainer.accelerator = CPUAccelerator({"gradient_accumulation_steps": accumulation})
    trainer.dataset_wrapper = _DatasetStub()
    trainer.data_loader["train"] = [
        {"image": torch.ones(3, 1)},
        {"image": torch.ones(1, 1)},
    ]
    trainer.callbacks = CallbackList([])
    trainer.callbacks.set_trainer(trainer)
    trainer.models["net"] = torch.nn.Linear(1, 1, bias=False)
    trainer.model.weight.data.fill_(1)
    trainer.optimizers["net"] = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
    trainer._setup_optimization()
    return trainer


@pytest.mark.parametrize("config", [
    {}, {"iterations": 2, "epochs": 1}, {"iterations": False},
    {"epochs": 0}, {"optimizer_steps": 2},
    {"optimizer_steps": 2, "reference_optimizer": "missing"},
    {"iterations": 3, "final_accumulation": "unknown"},
    {"optimizer_steps": 2, "max_skipped_updates": None},
])
def test_invalid_budget(config: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TrainingBudget.from_config(config, ["a", "b"])


@pytest.mark.parametrize("policy,updates", [("flush", 3), ("drop", 2)])
def test_iteration_budget_carries_gradients_across_cycles(policy: str, updates: int) -> None:
    trainer = _trainer(accumulation=4, iterations=10, final_accumulation=policy)
    trainer.perform_training()
    assert trainer.state.iteration == 10
    assert trainer.state.epoch == 5
    assert trainer.state.samples_seen == 20
    assert trainer.state.cycle_cursor == 0
    assert trainer.runtime["total_optimizer_steps"] == updates
    assert trainer.state.optimizer_steps == {"net": updates}
    assert trainer.state.accumulation_steps == {"net": 0}
    assert trainer.model.weight.item() == pytest.approx(1 - updates * 0.1)
    assert trainer.dataset_wrapper.epochs == list(range(5))


def test_epoch_budget_counts_shared_cycles_and_skips_filtered_batches() -> None:
    trainer = _trainer(epochs=3, log_frequency={"unit": "epochs", "every": 2})
    trainer.data_loader["train"] = torch.utils.data.DataLoader(
        [*trainer.train_loader, None, {}], batch_size=1, collate_fn=lambda rows: rows[0],
    )
    trainer.perform_training()
    assert trainer.state.iteration == 6
    assert trainer.state.epoch == 3
    assert trainer.dataset_wrapper.epochs == [0, 1, 2]
    assert list(trainer.train_metrics) == [4, 6]
    assert trainer._data_iterator is None


def test_stream_epoch_budget_requires_explicit_boundary() -> None:
    trainer = _trainer(epochs=1)
    trainer.data_loader["train"] = repeat({"image": torch.ones(1, 1)})
    with pytest.raises(ValueError, match="steps_per_epoch"):
        trainer.perform_training()
    trainer = _trainer(epochs=2, steps_per_epoch=3)
    trainer.data_loader["train"] = repeat({"image": torch.ones(1, 1)})
    trainer.perform_training()
    assert trainer.state.iteration == 6
    assert trainer.state.epoch == 2
    assert trainer.runtime["total_iterations"] == 6


def test_finite_unsized_epoch_closes_before_final_snapshot() -> None:
    class Stream:
        is_resampled = False

        def __iter__(self) -> Any:
            yield {"image": torch.ones(1, 1)}

    trainer = _trainer(accumulation=2, epochs=1, validation_frequency=1)
    trainer.data_loader.update(train=Stream(), validation=[{}])
    trainer.validation_epoch = lambda: {"weight": trainer.model.weight.item()}
    errors: list[BaseException] = []
    context = ExecutionContext(
        state=trainer.state,
        sink=lambda _, ctx, exc: errors.append(exc) if exc is not None else None,
    )
    with execution_scope(context):
        trainer.perform_training()
    assert not errors
    assert trainer.state.validation_count == 1
    assert trainer.validation_metrics[1]["weight"] == pytest.approx(0.9)
    assert trainer.state.epoch == 1


def test_explicit_epoch_length_can_resume_in_replay() -> None:
    trainer = _trainer(epochs=1, steps_per_epoch=5)
    trainer.restore_progress_state({"iteration": 3, "iteration_in_cycle": 3})
    trainer.perform_training()
    assert trainer.state.iteration == 5
    assert trainer.state.epoch == 1
    assert trainer.state.optimizer_steps["net"] == 2
    assert trainer.runtime["total_iterations"] == 5


def test_cycle_errors_observed_before_propagation() -> None:
    trainer = _trainer(iterations=1)
    errors: list[str] = []
    context = ExecutionContext(
        sink=lambda _, ctx, exc: errors.append(ctx.stage_name) if exc else None,
    )
    with execution_scope(context), pytest.raises(ValueError, match="bad inventory"):
        with trainer._synchronize_cycle_errors("selection setup"):
            raise ValueError("bad inventory")
    assert errors == ["selection setup"]


def test_update_budget_waits_for_success_and_fires_each_callback_once() -> None:
    trainer = _trainer(accumulation=2, optimizer_steps=2)
    apply = trainer.accelerator.apply_gradients
    recorded: list[int] = []
    callback = Callback(frequency={"unit": "optimizer_steps", "every": 1})
    callback.on_scheduled = lambda event: recorded.append(event["iteration"])
    trainer.callbacks = CallbackList([callback])
    trainer.callbacks.set_trainer(trainer)

    def overflow_once(*args: Any, **kwargs: Any) -> bool:
        if trainer.state.iteration == 1:
            trainer.optimizer.zero_grad()
            return False
        return apply(*args, **kwargs)

    trainer.accelerator.apply_gradients = overflow_once
    trainer.perform_training()
    assert trainer.state.optimizer_steps == {"net": 2}
    assert trainer.state.skipped_steps == {"net": 1}
    assert recorded == [4, 6]
    assert trainer.state.iteration == 6
    assert "total_iterations" not in trainer.runtime


def test_stalled_optimizer_budget_fails_before_consuming_another_batch() -> None:
    trainer = _trainer(optimizer_steps=1, max_skipped_updates=3)
    trainer.accelerator.apply_gradients = lambda *args, **kwargs: False
    with pytest.raises(RuntimeError, match="No successful optimizer update"):
        trainer.perform_training()
    assert trainer.state.skipped_steps == {"net": 3}
    assert trainer.state.iteration == 3
    assert trainer._data_iterator is None


def test_extra_validation_preserves_gradients_and_training_window() -> None:
    trainer = _trainer(accumulation=4, iterations=5, log_frequency=4, validation_frequency=2)
    trainer.data_loader["validation"] = [{"image": torch.ones(2, 1)}]
    observed: list[int] = []

    def validation_epoch() -> dict[str, float]:
        observed.append(trainer.state.accumulation_steps["net"])
        return {"loss": 0.5}

    trainer.validation_epoch = validation_epoch
    trainer.perform_training()
    assert observed == [2, 0, 0]
    assert list(trainer.validation_metrics) == [2, 4, 5]
    assert list(trainer.train_metrics) == [4, 5]
    assert trainer.train_metrics[4]["loss"] == pytest.approx(1)
    assert trainer.state.validation_count == 3
    assert trainer.snapshots["train"]["train/loss"].count == 3
    assert trainer.model.weight.item() == pytest.approx(0.8)


def test_preemption_services_due_work_without_finishing_pending_updates() -> None:
    trainer = _trainer(accumulation=3, iterations=5, validation_frequency=2)
    trainer.data_loader["validation"] = [{}]
    trainer.validation_epoch = lambda: {"loss": 0.5}
    trainer.recovery = Mock(restored=False)

    def request_stop(index: int, split: str, batch: dict[str, Any]) -> None:
        if index == 1:
            trainer.stop_training = True
            trainer.stop_reason = "preemption"

    trainer.callbacks.on_batch_end = request_stop
    trainer.perform_training()
    assert trainer.state.iteration == 2
    assert trainer.state.optimizer_steps["net"] == 0
    assert trainer.state.validation_count == 1
    assert trainer.state.accumulation_steps["net"] == 2
    assert trainer.schedule_manager.next_thresholds["validation"] == [4]
    trainer.recovery.request.assert_called_once_with(urgent=True)
    trainer.recovery.progress.assert_called_with(final=True, clean_in=1)


def test_monitor_stop_with_extra_final_work_logs_once() -> None:
    trainer = _trainer(iterations=4, validation_frequency=1, test_frequency=0)
    trainer.data_loader.update(validation=[{}], test=[{}])
    trainer.validation_epoch = lambda: {"loss": 0.5}
    trainer.test_epoch = lambda: {"loss": 0.25}
    trainer.callbacks.on_validation_end = lambda *_: setattr(trainer, "stop_training", True)
    trainer.callbacks.on_iteration_end = Mock()
    trainer.log_metrics = Mock()
    trainer.perform_training()
    assert trainer.state.iteration == 1
    assert trainer.state.validation_count == trainer.state.test_count == 1
    assert list(trainer.train_metrics) == [1]
    trainer.callbacks.on_iteration_end.assert_called_once()
    assert {"validation/loss", "test/loss", "train/loss"} <= set(
        trainer.callbacks.on_iteration_end.call_args.args[1]
    )
    trainer.log_metrics.assert_called_once_with(1)
