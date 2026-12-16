"""Offline integration checks for staged setup and evaluation boundaries."""

import random
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader, IterableDataset

from dl_core.accelerators.cpu import CPUAccelerator
from dl_core.callbacks.checkpoint import CheckpointCallback
from dl_core.core import OPTIMIZER_REGISTRY, Trainer
from dl_core.core.base_callback import CallbackList
from dl_core.execution import current_context, execution_scope
from dl_core.execution.monitoring import MetricResult, MetricStatus
from dl_core.utils import MeterTracker


class _StagedTrainer(Trainer):
    """Exercise setup without enabling any recovery writer."""

    SUPPORTS_RECOVERY = False

    def setup_data(self) -> None:
        assert self.config["dataset"]["partitions"] == 1
        self.data_loader["train"] = DataLoader(range(5), batch_size=1)

    def setup_model(self) -> None:
        assert self.runtime["steps_per_epoch"] == 3
        assert self.config["models"]["head"]["width"] == 6
        self.models["head"] = torch.nn.Linear(1, 1)


def test_config_binds_after_preparing_loaders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(OPTIMIZER_REGISTRY._components, "sgd", torch.optim.SGD)
    trainer = _StagedTrainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"custom": {
            "type": "standard",
            "iterations": "${2 * runtime.steps_per_epoch}",
            "print_freq": "${runtime.steps_per_epoch}",
        }},
        "dataset": {"partitions": "${runtime.world_size}"},
        "models": {"head": {"width": "${runtime.total_iterations}"}},
        "accelerator": "cpu",
        "optimizers": {
            "head": {
                "type": "sgd",
                "lr": 0.1,
                "gradient_accumulation_steps": "${runtime.steps_per_epoch}",
            }
        },
    })
    monkeypatch.setattr(
        CPUAccelerator, "prepare_loaders",
        lambda self, loaders: {"train": DataLoader(loaders["train"].dataset, batch_size=2)},
    )
    assert trainer.config.deferred
    trainer.setup()
    assert not trainer.config.deferred
    assert trainer.trainer_config["iterations"] == 6
    assert trainer.print_freq == 3
    assert trainer.runtime["train_dataset_size"] == 5
    assert trainer.runtime["effective_batch_size"] == 6
    root = trainer.artifact_manager.run_dir
    resolved = yaml.safe_load((root / "resolved_config.yaml").read_text())
    assert resolved["models"]["head"]["width"] == 6
    assert (root / "config_sources.json").is_file()


def test_missing_length_and_config_cycles_stop_before_construction(tmp_path: Path) -> None:
    class _Stream(IterableDataset):
        def __iter__(self) -> Iterator[int]:
            return iter([1, 2])

        def __len__(self) -> int:
            return 99  # An inventory estimate must not bind the training budget.

    config = {
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"custom": {"iterations": "${runtime.steps_per_epoch}"}},
        "dataset": {"batch_size": "${runtime.steps_per_epoch}"},
    }
    with pytest.raises(ValueError, match="dataset.batch_size"):
        _StagedTrainer(config)
    config["dataset"]["batch_size"] = 1
    trainer = _StagedTrainer(config)
    trainer.data_loader["train"] = DataLoader(_Stream())
    trainer.runtime = {"world_size": 1}
    trainer.accelerator = CPUAccelerator({})
    with pytest.raises(ValueError, match="trainer.custom.iterations.*runtime.steps_per_epoch"):
        trainer._prepare_training_plan()
    assert "steps_per_epoch" not in trainer.runtime


def test_agreement_excludes_local_rank_and_uses_longest_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = Trainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"custom": {"iterations": "${runtime.steps_per_epoch}"}},
        "accelerator": {"local_rank": 1},
        "callbacks": {"early": {}, "late": {}},
    })
    trainer.accelerator = CPUAccelerator({})
    trainer.accelerator.use_distributed = True
    trainer.runtime = {"world_size": 2}
    trainer.data_loader = {"train": [1, 2], "validation": []}
    digests = []

    def gather(plans: list, local: tuple[str, int]) -> None:
        digests.append(local[0])
        plans[:] = [local, (digests[0], 5)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    trainer._prepare_training_plan()
    assert trainer.iterations == 5
    trainer.config["accelerator"]["local_rank"] = 0
    trainer.config["trainer"]["custom"]["iterations"] = "${runtime.steps_per_epoch}"
    trainer.runtime = {"world_size": 2}
    trainer.data_loader["validation"] = [1, 2]
    trainer._prepare_training_plan()
    trainer.config["trainer"]["custom"]["iterations"] = "${runtime.steps_per_epoch}"
    trainer.runtime = {"world_size": 2}
    trainer.config["callbacks"] = {"late": {}, "early": {}}
    with pytest.raises(ValueError, match="differs across ranks"):
        trainer._prepare_training_plan()


def test_sample_count_and_metric_dispatch_do_not_retain_predictions(tmp_path: Path) -> None:
    trainer = Trainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"custom": {"iterations": 1}},
    })
    observations = []
    batch = {"images": [torch.ones(32, 2), torch.ones(32, 2)]}
    trainer._logical_batch_size = trainer.get_batch_size(batch)
    assert trainer._logical_batch_size == 32
    trainer.dataset_wrapper = SimpleNamespace(
        validate_batch=lambda data, size: observations.append((size, current_context().phase))
    )
    trainer.train_step = lambda data, index: {
        "logits": data["images"][0], "loss": torch.tensor(3.0, requires_grad=True)
    }
    trainer.metric_managers["scores"] = SimpleNamespace(
        finalize=None,
        update=lambda split, outputs, data: observations.append(
            (current_context().component_name, outputs["logits"].shape)
        ),
    )
    assert trainer._train_batch(batch, 0) == {"loss": 3.0}
    assert observations == [(32, "train"), ("scores", (32, 2))]
    assert current_context() is None


def test_unequal_batches_share_one_snapshot_and_preserve_gradients(tmp_path: Path) -> None:
    trainer = Trainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"custom": {"iterations": 1}},
        "callbacks": {
            "retired": {"type": "checkpoint", "enabled": False},
            "primary": {"type": "checkpoint", "monitor": "validation/loss"},
            "secondary": {"type": "checkpoint", "monitor": "validation/loss"},
        },
        "ema": {"enabled": True, "eval_with_ema": True},
    })
    trainer.accelerator = CPUAccelerator({})
    trainer.models["head"] = torch.nn.Linear(1, 1, bias=False)
    trainer.model.weight.data.fill_(3)
    trainer.setup_ema()
    trainer.model.weight.data.fill_(4)
    trainer.model.weight.grad = torch.ones_like(trainer.model.weight)
    trainer.setup_callbacks()
    assert all(isinstance(cb, CheckpointCallback) for cb in trainer.callbacks.callbacks)
    trainer.data_loader["validation"] = [
        {"features": torch.tensor([1.0, 3.0])},
        None,
        {},
        {"features": torch.tensor([5.0])},
    ]
    def validation_step(batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        metrics = {"loss": batch["features"].mean(), "undefined": float("nan")}
        if len(batch["features"]) == 1:
            metrics["conditional"] = 1.0
        return metrics

    trainer.validation_step = validation_step
    trainer.metric_managers["scores"] = SimpleNamespace(
        reset_metrics=lambda split: None,
        update=lambda split, outputs, batch: None,
        finalize=lambda split, evaluation_id: {
            "score": MetricResult(None, MetricStatus.UNDEFINED, reason="missing class"),
        },
    )
    snapshot = trainer._evaluate("validation")
    assert snapshot is trainer.snapshots["validation"]
    assert snapshot["validation/loss"] == MetricResult(3.0, count=3, evaluation_id=1)
    assert snapshot["validation/score"].status == MetricStatus.UNDEFINED
    assert snapshot["validation/conditional"].count == 1
    assert snapshot["validation/undefined"].status == MetricStatus.NON_FINITE
    assert "undefined" not in trainer.validation_metrics[0]
    assert "score" not in trainer.validation_metrics[0]
    assert trainer.state.evaluation_id == trainer.state.validation_count == 1
    assert trainer.model.training
    assert trainer.model.weight.item() == 4
    assert trainer.model.weight.grad.item() == 1
    for name in ("best.pth", "best_secondary.pth"):
        payload = torch.load(Path(trainer.checkpoint_dir) / name, weights_only=False)
        assert payload["models_state_dict"]["head"]["weight"].item() == 3
    assert trainer._build_run_summary("completed", None)["selection_value"] == 3
    with pytest.raises(TypeError):
        snapshot["validation/loss"] = None


def test_failed_evaluation_restores_context_and_does_not_publish(tmp_path: Path) -> None:
    trainer = Trainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"custom": {"iterations": 1}},
    })
    trainer.accelerator = CPUAccelerator({})
    trainer.callbacks = CallbackList()
    trainer.models["main"] = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Dropout())
    trainer.model[1].eval()
    trainer.criterions["loss"] = torch.nn.MSELoss()
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    trainer.data_loader["test"] = [{"features": torch.ones(3, 2)}]

    def invalid_step(batch: dict[str, Any]) -> None:
        assert current_context().batch_size == 3
        assert not trainer.criterion.training
        random.random()
        np.random.rand()
        torch.rand(1)
        raise ValueError("malformed input")

    trainer.test_step = invalid_step
    with execution_scope(trainer.execution, phase="train") as outer:
        with pytest.raises(ValueError, match="malformed input"):
            trainer._evaluate("test")
        assert current_context() is outer
    assert trainer.model.training
    assert not trainer.model[1].training
    assert trainer.criterion.training
    assert random.getstate() == before[0]
    np.testing.assert_equal(np.random.get_state(), before[1])
    assert torch.equal(torch.get_rng_state(), before[2])
    assert not trainer.snapshots
    assert trainer.state.test_count == trainer.state.evaluation_id == 0


def test_distributed_identity_before_accelerator_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    trainer = Trainer({"runtime": {"output_dir": str(tmp_path)}})
    assert trainer.execution.global_rank == 1
    assert trainer.execution.world_size == 2
    assert not (trainer.artifact_manager.run_dir / "config.yaml").exists()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    main = Trainer({"runtime": {"output_dir": str(tmp_path)}})
    assert main.execution.attempt_id == trainer.execution.attempt_id


def test_loss_denominator_is_independent_of_metric_observations(tmp_path: Path) -> None:
    trainer = Trainer({"runtime": {"output_dir": str(tmp_path)}})
    trainer.accelerator = CPUAccelerator({})
    meters = MeterTracker()
    trainer._loss_weights = {"loss": 0.25}
    trainer._update_step_meters(meters, {"loss": 3.0}, 8)
    trainer._loss_weights = {"loss": 0.75}
    trainer._update_step_meters(meters, {"loss": 1.0}, 1)
    metrics = trainer._collect_eval_meters(meters, 9, "validation")
    assert metrics == {"loss": 1.5}
    assert trainer._eval_counts == {"loss": 9}


def test_ordinary_resume_rejects_unverifiable_legacy_progress(tmp_path: Path) -> None:
    trainer = Trainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"standard": {"iterations": 10, "continue_model": "legacy.pth"}},
    })
    with pytest.raises(ValueError, match="Strict recovery"):
        trainer.load_continue_model()
    trainer.accelerator = CPUAccelerator({})
    trainer.models["main"] = torch.nn.Linear(1, 1, bias=False)
    trainer.model.weight.data.fill_(4)
    legacy = tmp_path / "legacy.pth"
    torch.save({
        "training_state": {"accumulation_steps": {"main": 1}},
        "models_state_dict": {"main": {"weight": torch.zeros(1, 1)}},
    }, legacy)
    with pytest.raises(ValueError, match="pending gradients"):
        trainer.load_checkpoint(str(legacy))
    assert trainer.model.weight.item() == 4


@pytest.mark.parametrize("enabled", [False, True])
def test_attempt_scope_is_restored_after_setup_error(tmp_path: Path, enabled: bool) -> None:
    trainer = Trainer({
        "runtime": {"output_dir": str(tmp_path), "attempt_id": "failure"},
        "diagnostics": {"enabled": enabled, "profile": False},
    })
    original = trainer.execution

    def fail_setup() -> None:
        assert current_context().phase == "setup"
        assert current_context().state is trainer.state
        assert (current_context().sink is not None) == enabled
        raise ValueError("component setup failed")

    trainer.setup = fail_setup
    with execution_scope(phase="caller") as caller:
        with pytest.raises(ValueError, match="component setup failed"):
            trainer.run()
        assert current_context() is caller
    assert trainer.execution is original
    directory = trainer.artifact_manager.run_dir / "diagnostics" / "attempt_failure"
    assert directory.exists() == enabled


def test_fatal_metric_cannot_advance_monitor_or_scheduler(tmp_path: Path) -> None:
    trainer = Trainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"standard": {"iterations": 1}},
    })
    trainer.accelerator = CPUAccelerator({})
    trainer.callbacks = CallbackList()
    trainer.data_loader["validation"] = [{"x": torch.ones(1)}]
    trainer.validation_epoch = lambda: {
        "score": MetricResult(None, MetricStatus.ERROR, reason="malformed score"),
    }
    trainer.step_schedulers = lambda *args, **kwargs: pytest.fail("scheduler advanced")
    with pytest.raises(RuntimeError, match="malformed score"):
        trainer._evaluate("validation")
    assert not trainer.snapshots
    assert trainer.state.validation_count == 0


def test_custom_precision_scope_restores_cache_on_failure(tmp_path: Path) -> None:
    class _CustomTrainer(Trainer):
        def train_step(self, batch_data: dict, batch_idx: int) -> dict:
            assert torch.is_autocast_enabled("cpu")
            assert not torch.is_autocast_cache_enabled()
            raise ValueError("custom step")

    trainer = _CustomTrainer({"runtime": {"output_dir": str(tmp_path)}})
    trainer._logical_batch_size = 1
    trainer.accelerator = CPUAccelerator({"mixed_precision": "bf16"})
    trainer.accelerator.autocast_context = lambda: torch.autocast("cpu", dtype=torch.bfloat16)
    initial_cache = torch.is_autocast_cache_enabled()
    with pytest.raises(ValueError, match="custom step"):
        trainer._train_batch({"x": torch.zeros(1)}, 0)
    assert torch.is_autocast_cache_enabled() == initial_cache
    assert not torch.is_autocast_enabled("cpu")
