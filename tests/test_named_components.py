"""Named factories, default routing, and ordinary trainer specializations."""

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from dl_core.accelerators.cpu import CPUAccelerator
from dl_core.contracts import TensorInput
from dl_core.core.adaptive_computation_trainer import AdaptiveComputationTrainer
from dl_core.core.base_dataset import AdaptiveComputationDataset
from dl_core.core.components import component_specs, optimizer_groups, scheduler_owner
from dl_core.core.iteration_trainer import Trainer
from dl_core.core.registry import (
    CRITERION_REGISTRY,
    METRIC_MANAGER_REGISTRY,
    MODEL_REGISTRY,
    OPTIMIZER_REGISTRY,
    SCHEDULER_REGISTRY,
)
from dl_core.core.sequence_trainer import SequenceTrainer
from dl_core.criterions.bce_with_logits import BCEWithLogits
from dl_core.criterions.crossentropy import CrossEntropy
from dl_core.trainers.standard_trainer import StandardTrainer


class _Model(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))
        self.frozen = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"scores": batch["features"] * self.weight}


class _Objective(nn.Module):
    inputs = {"scores": None, "target": None}

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        assert inputs.keys() == self.inputs.keys()
        return {"loss": (inputs["scores"] + self.bias - inputs["target"]).square().mean()}


class _Recorder:
    def __init__(self, config: dict[str, Any], accelerator: Any, trainer: Trainer) -> None:
        self.events: list[str] = []

    def update(self, split: str, probabilities: torch.Tensor, batch: dict) -> None:
        self.events.append(split)


@pytest.fixture
def trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StandardTrainer:
    """Build a CPU-only trainer without setting up data or running a job."""
    for registry, implementation in (
        (MODEL_REGISTRY, _Model),
        (CRITERION_REGISTRY, _Objective),
        (METRIC_MANAGER_REGISTRY, _Recorder),
        (OPTIMIZER_REGISTRY, torch.optim.SGD),
        (SCHEDULER_REGISTRY, torch.optim.lr_scheduler.StepLR),
    ):
        monkeypatch.setitem(registry._components, "fixture", implementation)
    instance = StandardTrainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"standard": {"iterations": 1}},
        "models": {"encoder": {"type": "fixture"}},
        "criterions": {"objective": {"type": "fixture"}},
        "optimizers": {
            "fit": {
                "type": "fixture",
                "lr": 0.1,
                "gradient_accumulation_steps": 1,
                "param_groups": [
                    {"models": ["encoder"]},
                    {"criterions": ["objective"], "lr": 0.01},
                ],
            },
        },
        "schedulers": {
            "decay": {
                "type": "fixture", "step_size": 1, "optimizer": "fit",
                "interval": "optimizer_step",
            },
        },
    })
    instance.accelerator = CPUAccelerator({})
    return instance


def test_normalization_is_independent_and_accepts_legacy_names() -> None:
    params = {"type": "same", "nested": {"x": []}}
    config = {
        "models": {"left": params, "right": params},
        "optimizers": {"name": "sgd", "lr": 0.25},
        "schedulers": {"decay": {"name": "step"}},
        "criterions": {"crossentropy": None},
    }
    models = component_specs(config, "models")
    models["left"][1]["nested"]["x"].append(1)
    assert models["right"] == ("same", {"nested": {"x": []}})
    assert params["nested"] == {"x": []}
    assert component_specs(config, "optimizers") == {"sgd": ("sgd", {"lr": 0.25})}
    assert component_specs(config, "schedulers") == {"decay": ("step", {})}
    assert component_specs(config, "criterions") == {"crossentropy": ("crossentropy", {})}


def test_repeated_instances_are_independent(trainer: StandardTrainer) -> None:
    for section in ("models", "criterions", "optimizers", "schedulers", "metric_managers"):
        options = {"optimizers": {"lr": 0.1}, "schedulers": {"step_size": 1}}.get(section, {})
        trainer.config[section] = {k: {"type": "fixture", **options} for k in ("a", "b")}
    trainer.setup_model()
    trainer.setup_criterion()
    trainer.setup_optimizer()
    trainer.setup_scheduler()
    trainer.setup_metrics()
    for section in ("models", "criterions", "optimizers", "schedulers", "metric_managers"):
        instances = getattr(trainer, section)
        assert list(instances) == ["a", "b"]
        assert instances["a"] is not instances["b"]
    for key in ("a", "b"):
        assert trainer.models[key].instance_name == key
        assert trainer.criterions[key].instance_name == key
        assert trainer.optimizers[key].param_groups[0]["params"][0] is trainer.models[key].weight
        assert trainer.schedulers[key].optimizer is trainer.optimizers[key]
        assert trainer.metric_managers[key].instance_name == key
    with pytest.raises(ValueError, match="Override forward_step"):
        trainer.forward_step({})
    with pytest.raises(ValueError, match="Override train_step"):
        trainer.train_step({}, 0)


def test_default_steps_update_each_parameter_group_and_scheduler(trainer: StandardTrainer) -> None:
    trainer.setup_model()
    trainer.setup_criterion()
    trainer.setup_optimizer()
    trainer.setup_scheduler()
    batch = {"features": torch.tensor([2.0]), "target": torch.tensor([1.0])}
    expected = trainer.validation_step(batch)
    assert trainer.test_step(batch) == expected
    outputs = trainer.train_step(batch, 0)
    assert outputs["loss"].item() == expected["loss"].item() == 9
    assert trainer.model.weight.item() == pytest.approx(0.8)
    assert trainer.model.frozen.grad is None
    assert trainer.criterion.bias.item() == pytest.approx(-0.06)
    assert trainer.scheduler_owners == {"decay": "fit"}
    assert trainer.state.optimizer_steps == {"fit": 1}
    assert trainer.state.scheduler_steps == {"decay": 1}


def test_direct_and_managed_steps_dispatch_metrics_once(trainer: StandardTrainer) -> None:
    trainer.config["metric_managers"] = {"record": {"type": "fixture"}}
    trainer.setup_metrics()
    trainer.forward_step = lambda batch: {"probabilities": batch["scores"]}
    batch = {"scores": torch.tensor([[0.25, 0.75]])}
    trainer._logical_batch_size = 1
    trainer._step("validation", batch)
    trainer.test_step(batch)
    assert trainer.metric_managers["record"].events == ["validation", "test"]


def test_custom_forward_can_combine_two_objectives(trainer: StandardTrainer) -> None:
    class _TwoLoss(Trainer):
        def forward_step(self, batch_data: dict[str, Any]) -> dict[str, Any]:
            predictions = self.models["encoder"](batch_data)
            data = {**predictions, "target": batch_data["target"]}
            primary = self.criterions["objective"](data)["loss"]
            auxiliary = self.criterions["aux"](data)["loss"]
            return {"loss": primary + 0.5 * auxiliary}

    trainer.config["criterions"]["aux"] = {"type": "fixture"}
    trainer.config["optimizers"]["fit"]["param_groups"][1]["criterions"].append("aux")
    custom = _TwoLoss(trainer.config)
    custom.accelerator = trainer.accelerator
    custom.setup_model()
    custom.setup_criterion()
    custom.setup_optimizer()
    batch = {"features": torch.tensor([2.0]), "target": torch.tensor([1.0])}
    assert custom.train_step(batch, 0)["loss"].item() == 13.5
    assert custom.state.optimizer_steps == {"fit": 1}
    assert custom.criterions["aux"].bias.item() == pytest.approx(-0.03)


class _Classifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25))

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"logits": self.weight * batch["features"]}


@pytest.mark.parametrize("weights", [None, [0.1, 0.9]])
def test_default_accumulation_matches_weighted_cross_entropy(
    trainer: StandardTrainer, weights: list[float] | None
) -> None:
    trainer.models["encoder"] = _Classifier()
    trainer.criterions["objective"] = CrossEntropy({"class_weights": weights, "ignore_index": -1})
    trainer.config["optimizers"]["fit"] = {
        "type": "fixture", "lr": 0.1, "gradient_accumulation_steps": 2,
    }
    trainer.setup_optimizer()
    x = torch.tensor([[1.0, 0.0], [2.0, 3.0], [4.0, 0.0]])
    y = torch.tensor([0, -1, 1])
    reference = trainer.model.weight.detach().clone().requires_grad_()
    loss = nn.functional.cross_entropy(
        x * reference, y, ignore_index=-1, weight=torch.tensor(weights) if weights else None
    )
    loss.backward()

    for index, part in enumerate((slice(0, 2), slice(2, 3))):
        trainer._logical_batch_size = len(y[part])
        metrics = trainer._train_batch({"features": x[part], "label": y[part]}, index)
        trainer._update_step_meters(trainer.train_meters, metrics, len(y[part]))
    torch.testing.assert_close(trainer.model.weight, reference - 0.1 * reference.grad)
    trainer.setup_callbacks()
    trainer._close_train_window()
    metric = trainer.snapshots["train"]["train/loss"]
    assert metric.value == pytest.approx(loss.item())
    assert metric.count == 3


def test_default_steps_reject_undefined_denominators(trainer: StandardTrainer) -> None:
    trainer.models["encoder"] = _Classifier()
    trainer.criterions["objective"] = CrossEntropy({"ignore_index": -1})
    with pytest.raises(ValueError, match="denominator"):
        trainer.forward_step({"features": torch.ones(1, 2), "label": torch.tensor([-1])})
    trainer.criterions["objective"] = BCEWithLogits({"reduction": "sum"})
    with pytest.raises(ValueError, match="train_step"):
        trainer.forward_step({"features": torch.ones(1), "label": torch.ones(1)})


def test_default_route_rejects_ambiguous_inputs(trainer: StandardTrainer) -> None:
    trainer.setup_model()
    trainer.setup_criterion()
    with pytest.raises(ValueError, match="forward_step.*objective.scores"):
        trainer.forward_step({"features": torch.tensor([1.0]), "scores": torch.tensor([2.0])})
    trainer.criterion.inputs = TensorInput()
    with pytest.raises(ValueError, match="forward_step.*tensor"):
        trainer.forward_step({})


def test_ownership_errors_are_actionable(trainer: StandardTrainer) -> None:
    with pytest.raises(ValueError, match="optimizers.fit.models"):
        optimizer_groups("fit", {}, ["first", "second"], [])
    with pytest.raises(ValueError, match="unknown instance"):
        optimizer_groups("fit", {"criterions": ["missing"]}, ["first"], [])
    with pytest.raises(ValueError, match="schedulers.decay.optimizer"):
        scheduler_owner("decay", {}, ["first", "second"])
    trainer.setup_model()
    trainer.setup_criterion()
    trainer.config["optimizers"]["duplicate"] = {"type": "fixture", "lr": 0.1}
    with pytest.raises(ValueError, match="Shared parameter"):
        trainer.setup_optimizer()


def test_sequence_recovery_restores_retained_state(tmp_path: Path) -> None:
    assert issubclass(SequenceTrainer, Trainer)
    instance = SequenceTrainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"custom": {"iterations": 1}},
    })
    instance.accelerator = CPUAccelerator({})
    instance.carry_state = {"hidden": torch.tensor([1, 2])}
    state = instance.get_recovery_state()
    instance.carry_state = None
    instance.load_recovery_state(state)
    assert instance.carry_state["hidden"].tolist() == [1, 2]


def test_adaptive_recovery_restores_carry_and_class_stream(tmp_path: Path) -> None:
    class _Dataset(AdaptiveComputationDataset):
        file_extensions = []

        def get_file_list(self, split: str) -> list[dict[str, Any]]:
            return [{"path": name, "label": 1} for name in ("one", "two")]

        def transform(self, file_dict: dict[str, Any], split: str) -> dict[str, Any]:
            return file_dict

    assert issubclass(AdaptiveComputationTrainer, Trainer)
    instance = AdaptiveComputationTrainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"custom": {"iterations": 1}},
    })
    instance.accelerator = CPUAccelerator({})
    instance.dataset_wrapper = _Dataset({"dataset": {"class_stream_shuffle": False}})
    assert instance.get_next_class_sample(1, "train")["path"] == "one"
    carry = instance.initialize_carry_state({"label": torch.tensor([1, 1])}, "train")
    instance.carry_state = instance.step_carry_state(carry, halted=torch.tensor([True, False]))
    state = instance.get_recovery_state()
    instance.carry_state = None
    instance.dataset_wrapper.reset_class_stream("train")
    instance.load_recovery_state(state)
    assert instance.get_next_class_sample(1, "train")["path"] == "two"
    assert instance.carry_state.step == 1
    assert instance.carry_state.steps.tolist() == [0, 1]
    assert instance.carry_state.active_mask.tolist() == [False, True]
