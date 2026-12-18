"""Offline consumer workflows through the ordinary trainer's public entry point."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from dl_core import load_builtin_components
from dl_core.contracts import ClassLabelSpec, StringSpec, TensorInput, TensorSpec
from dl_core.core import (
    CRITERION_REGISTRY,
    DATASET_REGISTRY,
    MODEL_REGISTRY,
    TRAINER_REGISTRY,
    BaseCriterion,
    BaseModel,
    BaseWrapper,
    Trainer,
)
from dl_core.execution import current_context
from dl_core.smoke import main as smoke_main


class _Samples(BaseWrapper):
    """One partial batch per cycle, plus distinct validation and test sets."""

    file_extensions: list[str] = []
    outputs = {
        "data": TensorSpec(shape=(), dtype=torch.float32),
        "label": ClassLabelSpec(),
        "id": StringSpec(),
    }

    def recovery_capability(self) -> str:
        return "replayable"

    def get_file_list(self, split: str) -> list[dict]:
        rows = {
            "train": [(1, 1), (2, 1), (-1, 0), (1, 1), (-2, 0)],
            "validation": [(1, 1), (1, 0), (-1, 0)],
            "test": [(-1, 1)],
        }
        return [
            {"path": f"{split}/{index}", "x": x, "label": label}
            for index, (x, label) in enumerate(rows[split])
        ]

    def transform(self, file_dict: dict, split: str) -> dict[str, Any]:
        data = torch.tensor(float(file_dict["x"]))
        if split == "train" and self.config.get("jitter"):
            data += torch.rand(()) * 0.1
        return {
            "data": data,
            "label": file_dict["label"],
            "id": file_dict["path"],
        }


class _Projection(BaseModel):
    inputs = {"data": TensorSpec(shape=("B",))}
    outputs = {"logits": TensorSpec(shape=("B", 2)), "features": TensorSpec(shape=("B",))}

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def compute_forward(self, batch_data: dict) -> dict[str, torch.Tensor]:
        features = batch_data["data"] * self.weight
        return {"features": features, "logits": torch.stack((-features, features), dim=1)}


class _Penalty(BaseCriterion):
    inputs = TensorInput(rank=1)
    outputs = {"loss": TensorSpec(shape=())}

    def compute_loss(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"loss": features.square().mean()}


class _Classifier(Trainer):
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.seen: dict[str, list[str]] = {"train": [], "validation": [], "test": []}

    def preprocess_batch(self, batch_data: dict, split: str) -> dict:
        self.seen[split].extend(batch_data["id"])
        return batch_data

    def forward_step(self, batch_data: dict) -> dict:
        model = self.models["classifier"]
        assert model.training == torch.is_grad_enabled()
        outputs = model(batch_data)
        ce = self.criterions["classification"]({
            "logits": outputs["logits"], "label": batch_data["label"],
        })
        penalty = self.criterions["regularizer"](outputs["features"])
        return {
            **outputs,
            "classification_loss": ce["loss"],
            "regularization_loss": penalty["loss"],
            "loss": ce["loss"] + self.trainer_config["weight"] * penalty["loss"],
        }


class _Alternating(Trainer):
    def train_step(self, batch_data: dict, batch_idx: int) -> dict:
        generator, critic = self.models["generator"], self.models["critic"]
        with self.optimization_context("judge"):
            fake = generator(batch_data)["features"].detach()
            positive = critic(batch_data)["features"]
            negative = critic({"data": fake})["features"]
            loss = self.criterions["discrimination"]({
                "logits": torch.cat((positive, negative)),
                "label": torch.cat((torch.ones_like(positive), torch.zeros_like(negative))),
            })["loss"]
            self.backward(loss)

        updated = self.optimizer_step("judge")
        if updated and self.state.optimizer_steps["judge"] % 2 == 0:
            critic.requires_grad_(False)
            try:
                with self.optimization_context("synthesize"):
                    generated = generator(batch_data)["features"]
                    score = critic({"data": generated})["features"]
                    objective = self.criterions["generation"]({
                        "logits": score, "label": torch.ones_like(score),
                    })
                    self.backward(objective["loss"])
                self.optimizer_step("synthesize")
            finally:
                critic.requires_grad_(True)
        return {"loss": loss}


@pytest.fixture
def workflow(tmp_path: Path) -> Iterator[dict[str, Any]]:
    """Install only this project's components, with no external trackers."""
    load_builtin_components()
    components = (
        (DATASET_REGISTRY, "workflow_samples", _Samples),
        (MODEL_REGISTRY, "projection_example", _Projection),
        (CRITERION_REGISTRY, "feature_penalty", _Penalty),
        (TRAINER_REGISTRY, "two_losses", _Classifier),
        (TRAINER_REGISTRY, "alternating", _Alternating),
    )
    for registry, name, component in components:
        registry.register_class(name, component)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield {
            "runtime": {"output_dir": str(tmp_path), "name": "fixture"},
            "accelerator": {"type": "cpu"},
            "diagnostics": False,
            "dataset": {
                "name": "workflow_samples", "classes": ["a", "b"],
                "batch_size": 2, "num_workers": 0, "shuffle": False,
            },
            "models": {"classifier": {"type": "projection_example"}},
            "criterions": {
                "classification": {"type": "crossentropy"},
                "regularizer": {"type": "feature_penalty"},
            },
            "optimizers": {"fit": {
                "type": "sgd", "models": ["classifier"], "lr": 0.1,
                "gradient_accumulation_steps": 2,
            }},
            "schedulers": {"decay": {
                "type": "step", "optimizer": "fit", "step_size": 1, "gamma": 0.5,
            }},
            "trainer": {"two_losses": {
                "iterations": "${runtime.steps_per_epoch}", "weight": 0.25,
                "skip_baseline_eval": True, "validation_frequency": 1,
                "test_frequency": 0, "checkpoint_frequency": None,
            }},
            "metric_managers": {"scores": {"type": "generic", "metrics": ["accuracy"]}},
        }
    finally:
        torch.set_num_threads(threads)
        for registry, name, component in components:
            registry.unregister(name, expected_class=component)


def test_smoke_reuses_named_two_loss_steps(
    workflow: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Preflight and smoke should select the trainer type under its instance name."""
    settings = workflow["trainer"].pop("two_losses")
    workflow["trainer"]["experiment"] = {"type": "two_losses", **settings}
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(workflow))
    args = ["--config", str(config)]
    assert smoke_main([*args, "--synthetic"]) == 0
    output = capsys.readouterr().out
    assert "Source: synthetic" in output
    assert "Unobserved: none" in output
    assert "classification_loss" in output and "regularization_loss" in output
    assert smoke_main(args) == 0
    output = capsys.readouterr().out
    assert "Source: real" in output
    assert "train_step output" in output
    assert "validation_step output" not in output
    assert not (tmp_path / "runs").exists()


def test_two_losses_validation_and_instrumentation(workflow: dict) -> None:
    """Verify exact SGD gradients even when validation splits a pending window."""
    workflow["diagnostics"] = {"profile": True}
    trainer = TRAINER_REGISTRY.get("two_losses", workflow)
    trainer.run()

    assert trainer.seen == {
        "train": [f"train/{i}" for i in range(5)],
        "validation": ["validation/0", "validation/1", "validation/2"] * 3,
        "test": ["test/0"],
    }
    assert trainer.state.samples_seen == 5
    assert trainer.state.optimizer_steps == {"fit": 2}
    assert trainer.state.scheduler_steps == {"decay": 2}
    assert trainer.state.validation_count == 3
    assert trainer.snapshots["validation"]["validation/accuracy"].value == pytest.approx(2 / 3)
    assert trainer.snapshots["test"]["test/accuracy"].value == 0
    # For all training labels, CE(w) = log(1 + exp(-2 * w * abs(x))).
    weight = 0.5
    for lr, magnitudes in ((0.1, [1, 2, 1, 1]), (0.05, [2])):
        gradients = [
            -2 * x / (1 + math.exp(2 * weight * x)) + 0.5 * weight * x**2
            for x in magnitudes
        ]
        weight -= lr * sum(gradients) / len(gradients)
    assert trainer.models["classifier"].weight.item() == pytest.approx(weight)
    run = trainer.artifact_manager.run_dir
    graph = run / "diagnostics" / f"attempt_{trainer.execution.attempt_id}" / "execution_graph.json"
    steps = json.loads(graph.read_text())["ranks"][0]["steps"]
    validation = next(step for step in steps if step["phase"] == "validation")
    calls = {node["invocation"]: node["name"] for node in validation["nodes"]}
    edges = {
        (calls[edge["producer"]], edge["output"], calls[edge["consumer"]], edge["input"])
        for edge in validation["edges"]
    }
    assert {
        ("classifier", "features", "regularizer", "tensor"),
        ("classifier", "logits", "classification", "logits"),
        ("classifier", "logits", "scores", "outputs.logits"),
        ("classification", "loss", "scores", "outputs.loss"),
        ("regularizer", "loss", "scores", "outputs.loss"),
    } <= edges
    assert current_context() is None


def test_alternating_updates_flush_absent_generator(workflow: dict) -> None:
    """Only batch four contributes to the generator. Batch five must flush it."""
    workflow.update(
        models={name: {"type": "projection_example"} for name in ("generator", "critic")},
        criterions={name: {"type": "bce_with_logits"} for name in ("generation", "discrimination")},
        optimizers={
            name: {"type": "sgd", "models": [model], "lr": 0.1, "gradient_accumulation_steps": 2}
            for name, model in (("judge", "critic"), ("synthesize", "generator"))
        },
        schedulers={}, metric_managers={},
        trainer={"alternating": {
            "iterations": 5, "skip_baseline_eval": True, "validation_frequency": None,
            "test_frequency": None, "checkpoint_frequency": None,
        }},
    )
    trainer = TRAINER_REGISTRY.get("alternating", workflow)
    trainer.run()
    assert trainer.criterions["generation"] is not trainer.criterions["discrimination"]
    assert trainer.state.samples_seen == 9
    assert trainer.state.optimizer_steps == {"judge": 3, "synthesize": 1}
    # Differentiate the scalar BCE objectives directly for each effective batch.
    critic = generator = 0.5
    for step, xs in enumerate(([1, 2, -1, 1], [-2, 1, 2], [-1, 1]), 1):
        gradients = [
            -x / (1 + math.exp(critic * x))
            + generator * x / (1 + math.exp(-critic * generator * x))
            for x in xs
        ]
        critic -= 0.1 * sum(gradients) / (2 * len(xs))
        if step == 2:
            pending = sum(-critic * x / (1 + math.exp(critic * generator * x)) for x in [1, 2])
    generator -= 0.1 * pending / 2
    assert trainer.models["critic"].weight.requires_grad
    assert trainer.models["critic"].weight.item() == pytest.approx(critic)
    assert trainer.models["generator"].weight.item() == pytest.approx(generator)


@pytest.mark.parametrize("stop_at", [1, 3], ids=["inside-cycle", "end-of-cycle"])
@pytest.mark.parametrize(("workers", "accelerator"), [
    (0, "cpu"), (2, "cpu"),
    pytest.param(2, "single_gpu", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required",
    )),
])
def test_resume_replays_cursor_and_pending_gradient(
    workflow: dict, stop_at: int, tmp_path: Path, workers: int, accelerator: str
) -> None:
    """Compare a strict restart mid-window with uninterrupted shuffled batches."""
    settings = workflow["trainer"]["two_losses"]
    settings.update(iterations=5, checkpoint_frequency=1, log_frequency=3)
    workflow["dataset"].update(shuffle=True, jitter=True, num_workers=workers)
    workflow["accelerator"]["type"] = accelerator
    workflow["optimizers"]["fit"]["momentum"] = 0.9
    workflow["recovery"] = {"max_delay_iterations": 0, "asynchronous": False}
    reference_config = deepcopy(workflow)
    reference_config["runtime"]["name"] = "reference"
    reference_config["recovery"]["asynchronous"] = True
    reference = _Classifier(reference_config)
    reference.run()
    assert reference.recovery.metrics["committed_iteration"] == 5
    first = _Classifier(workflow)

    def interrupt(batch_data: dict, split: str) -> dict:
        if split == "train" and first.state.iteration == stop_at:
            raise RuntimeError("simulated interruption")
        return _Classifier.preprocess_batch(first, batch_data, split)

    first.preprocess_batch = interrupt
    with pytest.raises(RuntimeError, match="simulated interruption"):
        first.run()
    assert first.state.optimizer_steps == {"fit": stop_at // 2}
    assert first.state.accumulation_steps == {"fit": 1}
    latest = Path(first.checkpoint_dir) / "latest.json"
    assert latest.exists()
    session = {"tracker": "offline", "run_id": "original"}
    first.artifact_manager.save_tracking_session(session)
    run = first.artifact_manager.run_dir
    if stop_at == 1:
        settings["continue_model"] = str(latest)
    else:
        # Simulate an older consumer's experiment-grouped artifact root.
        grouped = tmp_path / first.artifact_manager.experiment_name / "fixture"
        grouped.parent.mkdir()
        run = run.rename(grouped)
        workflow["auto_resume_local"] = True
    resumed = _Classifier(workflow)
    resumed.run()
    assert resumed.artifact_manager.run_dir == run
    assert json.loads(resumed.artifact_manager.get_tracking_session_path().read_text()) == session
    assert first.execution.attempt_id != resumed.execution.attempt_id
    for split in reference.seen:
        assert first.seen[split] + resumed.seen[split] == reference.seen[split]
    assert resumed.state.state_dict() == reference.state.state_dict()
    assert resumed.model.weight.item() == reference.model.weight.item()
    assert resumed.optimizer.state_dict() == reference.optimizer.state_dict()
    assert resumed.scheduler.state_dict() == reference.scheduler.state_dict()
    assert resumed.train_metrics[3]["loss"] == reference.train_metrics[3]["loss"]


def test_legacy_consumer_matches_named_standard(workflow: dict) -> None:
    """Compare a flat optimizer and type-keyed model with their named equivalents."""
    workflow["trainer"] = {"standard": {
        "epochs": 1, "skip_baseline_eval": True, "checkpoint_frequency": None,
    }}
    workflow["criterions"].pop("regularizer")
    workflow["optimizers"]["fit"].pop("gradient_accumulation_steps")
    legacy = deepcopy(workflow)
    legacy.update(
        models={"projection_example": {}}, criterions={"crossentropy": {}},
        optimizers={"name": "sgd", "lr": 0.1},
        schedulers={"name": "step", "step_size": 1, "gamma": 0.5},
    )
    legacy["runtime"]["name"] = "legacy"
    old = TRAINER_REGISTRY.get("standard", legacy)
    old.run()
    migrated = TRAINER_REGISTRY.get("standard", workflow)
    migrated.run()
    assert list(migrated.models) == ["classifier"]
    assert list(migrated.optimizers) == ["fit"]
    assert old.model.weight.item() == migrated.model.weight.item()
    assert old.scheduler.state_dict() == migrated.scheduler.state_dict()
    for trainer in (old, migrated):
        summary = json.loads(trainer.artifact_manager.get_metrics_summary_path().read_text())
        assert summary["status"] == "completed"
        assert summary["run_name"] == trainer.config["runtime"]["name"]
        assert summary["final_metrics"]["validation/accuracy"] == pytest.approx(2 / 3)
