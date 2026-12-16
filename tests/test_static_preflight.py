"""Ordinary validation checks declared connections without loading real data."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from typing import Any

import pytest
import torch
import yaml

from dl_core import load_builtin_components, single_run
from dl_core.contracts import BatchDim, ClassLabelSpec, ConfigDim, TensorSpec
from dl_core.core import DATASET_REGISTRY, MODEL_REGISTRY, TRAINER_REGISTRY, BaseWrapper
from dl_core.core.iteration_trainer import Trainer
from dl_core.preflight import static_preflight
from dl_core.utils.config import resolve_config


class _Data(BaseWrapper):
    outputs = {"image": TensorSpec(shape=(3, 16, 16)), "label": ClassLabelSpec()}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("Dataset constructor ran")


class _Head:
    inputs = {"image": TensorSpec(shape=(BatchDim(), 3, 16, 16))}
    outputs = {"logits": TensorSpec(shape=(BatchDim(), ConfigDim("output_dim")))}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("Model constructor ran")


class _Custom(Trainer):
    def forward_step(self, batch_data: dict) -> dict:
        raise AssertionError("A static check tried to execute the custom step")


@pytest.fixture
def run_config(monkeypatch: pytest.MonkeyPatch) -> dict:
    load_builtin_components()
    monkeypatch.setitem(DATASET_REGISTRY._components, "static_data", _Data)
    monkeypatch.setitem(MODEL_REGISTRY._components, "static_model", _Head)
    monkeypatch.setitem(TRAINER_REGISTRY._components, "static_custom", _Custom)
    return {
        "accelerator": "cpu",
        "dataset": {"name": "static_data", "classes": ["a", "b", "c"]},
        "trainer": {"standard": {"iterations": 10}},
        "models": {"head": {"type": "static_model", "output_dim": 3}},
        "criterions": {"objective": {"type": "crossentropy"}},
        "optimizers": {"weights": {"type": "adam", "models": ["head"]}},
        "schedulers": {"anneal": {"type": "cosine", "optimizer": "weights", "T_max": 10}},
        "metric_managers": {"scores": {"type": "standard"}},
        "callbacks": {"best": {"type": "checkpoint", "monitor": "validation/accuracy"}},
    }


def test_cli_preflight_never_constructs_or_reads_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    run_config: dict,
) -> None:
    dataset = tmp_path / "unavailable"
    run_config["dataset"]["train_root"] = str(dataset)
    run_config["trainer"] = {"primary": {"type": "standard"}}
    run_config["runtime"] = {"output_dir": str(tmp_path / "artifacts"), "name": "debug"}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(run_config))
    path = tmp_path / "run.yaml"
    path.write_text(
        "extends: base.yaml\n"
        "models: {head: {output_dim: '${dataset.num_classes}'}}\n"
        "trainer: {primary: {iterations: '${runtime.steps_per_epoch * 3}'}}\n"
    )
    before = list(tmp_path.iterdir())
    stat = Path.stat

    def guarded_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        assert self != dataset, "Dataset path was accessed"
        return stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", guarded_stat)
    monkeypatch.setattr(sys, "argv", ["dl-run", "--config", str(path), "--validate-only"])
    assert single_run.main() == 0
    output = capsys.readouterr().out
    assert "Run name: debug" in output
    assert "Trainer: primary -> dl_core.trainers.standard_trainer.StandardTrainer" in output
    assert "models.head ->" in output
    assert "optimizers.weights ->" in output
    assert "schedulers.anneal ->" in output
    assert "Deferred checks" in output and "runtime.steps_per_epoch" in output
    assert list(tmp_path.iterdir()) == before


@pytest.mark.parametrize(("section", "field", "value", "match"), [
    ("models", "output_dim", 2, "dataset.num_classes=3.*models.head.output_dim=2"),
    ("models", "num_classes", 2, "dataset.num_classes=3.*models.head.num_classes=2"),
    ("models", "type", "unknown", "unknown"),
    ("schedulers", "optimizer", "unknown", "schedulers.anneal.optimizer"),
    ("optimizers", "models", ["unknown"], "optimizers.weights.models"),
    ("callbacks", "monitor", "validation/unknown", "callbacks.best.monitor"),
    ("trainer", "validation_frequency", None, "requires enabled validation"),
    ("trainer", "epochs", 3, "exactly one"),
    ("trainer", "continue_model", "checkpoint.pth", "Strict recovery"),
])
def test_reject_proven_conflict(
    run_config: dict, section: str, field: str, value: Any, match: str
) -> None:
    next(iter(run_config[section].values()))[field] = value
    with pytest.raises(ValueError, match=match):
        static_preflight(resolve_config(run_config))


@pytest.mark.parametrize(("inputs", "match"), [
    (["missing"], "missing input"),
    ({"image": TensorSpec(shape=(BatchDim(), 1, 16, 16))}, "dimension 1"),
    ({"label": TensorSpec(dtype=torch.float32)}, "dtype"),
])
def test_check_declared_batch_connections(
    run_config: dict, monkeypatch: pytest.MonkeyPatch, inputs: Any, match: str
) -> None:
    monkeypatch.setattr(_Head, "inputs", inputs)
    with pytest.raises(ValueError, match=match):
        static_preflight(resolve_config(run_config))


def test_binary_head_and_legacy_optimizer(run_config: dict) -> None:
    run_config["dataset"]["classes"] = ["no", "yes"]
    run_config["models"]["head"]["output_dim"] = 1
    run_config["criterions"] = {"bce_with_logits": None}
    run_config["optimizers"] = {"name": "adam"}
    run_config.pop("schedulers")
    resolved = resolve_config(run_config)
    before = deepcopy(resolved)
    assert static_preflight(resolved) == []
    assert resolved == before
    run_config["criterions"]["bce_with_logits"] = {"reduction": "sum"}
    with pytest.raises(ValueError, match="reduction='mean'"):
        static_preflight(resolve_config(run_config))


def test_custom_route_deferred_but_instances_still_checked(run_config: dict) -> None:
    run_config["trainer"] = {"static_custom": {"iterations": 1}}
    run_config["models"]["second"] = {"type": "static_model", "output_dim": 2}
    run_config["callbacks"]["best"]["monitor"] = "validation/custom"
    components = {}
    messages = static_preflight(resolve_config(run_config), components=components)
    assert components["models.head"] is components["models.second"] is _Head
    assert any("custom routing" in item for item in messages)
    assert any("validation/custom" in item for item in messages)
    run_config["trainer"] = {"standard": {"iterations": 1}}
    with pytest.raises(ValueError, match="Override forward_step"):
        static_preflight(resolve_config(run_config))


def test_only_unknown_split_routes_are_deferred(
    run_config: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _CustomValidation(Trainer):
        def validation_step(self, batch_data: dict) -> dict:
            return {"custom_score": 1}

    monkeypatch.setitem(TRAINER_REGISTRY._components, "custom_validation", _CustomValidation)
    run_config["trainer"] = {"custom_validation": {"iterations": 1}}
    run_config["callbacks"]["best"]["monitor"] = "validation/custom_score"
    messages = static_preflight(resolve_config(run_config))
    assert any("validation_step" in message for message in messages)
    run_config["callbacks"]["best"]["monitor"] = "test/custom_score"
    with pytest.raises(ValueError, match="test/custom_score"):
        static_preflight(resolve_config(run_config))


def test_deferred_dimensions_preserve_known_connections(
    run_config: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_Data, "outputs", {
        "image": TensorSpec(shape=(3, ConfigDim("height"), 16)), "label": ClassLabelSpec(),
    })
    run_config["dataset"]["height"] = "${runtime.world_size * 16}"
    run_config["models"]["head"]["output_dim"] = "${runtime.world_size * 3}"
    resolved = resolve_config(run_config)
    messages = static_preflight(resolved)
    assert any("dataset.height" in item for item in messages)
    assert any("models.head.output_dim" in item for item in messages)
    monkeypatch.setattr(_Head, "inputs", {"image": TensorSpec(shape=(BatchDim(), 1, 16, 16))})
    with pytest.raises(ValueError, match="dimension 1"):
        static_preflight(resolved)
    monkeypatch.setattr(_Head, "inputs", {"image": TensorSpec(shape=(ConfigDim("missing"),))})
    with pytest.raises(ValueError, match="models.head.*missing"):
        static_preflight(resolved)


def test_explicit_batch_contract_overrides_sample_collation(
    run_config: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_Data, "batch_outputs", ["views", "label"])
    with pytest.raises(ValueError, match="missing input 'image'"):
        static_preflight(resolve_config(run_config))


def test_generic_metric_aliases_and_multi_monitor_keys(run_config: dict) -> None:
    run_config["metric_managers"] = {
        "scores": {"type": "generic", "metrics": {"acc": {"type": "accuracy"}}},
    }
    run_config["callbacks"] = {
        "stop": {"type": "early_stopping", "metrics": [
            {"monitor": "validation/acc", "mode": "max"},
            {"monitor": "validation_loss", "mode": "min"},
        ]},
    }
    assert static_preflight(resolve_config(run_config)) == []
    run_config["schedulers"]["anneal"].update(interval="validation", monitor="accuracy")
    with pytest.raises(ValueError, match="schedulers.anneal.monitor"):
        static_preflight(resolve_config(run_config))


def test_invalid_launch_does_not_construct_executor(
    run_config: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_config["models"]["head"]["output_dim"] = 2
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(run_config))
    monkeypatch.setattr(sys, "argv", ["dl-run", "--config", str(path)])
    monkeypatch.setattr(single_run.EXECUTOR_REGISTRY, "get", pytest.fail)
    assert single_run.main() == 1
    assert "models.head.output_dim=2" in capsys.readouterr().out


def test_plateau_requires_monitor_or_manual_control(run_config: dict) -> None:
    scheduler = run_config["schedulers"]["anneal"] = {"type": "plateau"}
    with pytest.raises(ValueError, match="validation or manual"):
        static_preflight(resolve_config(run_config))
    scheduler["interval"] = "validation"
    with pytest.raises(ValueError, match="monitor"):
        static_preflight(resolve_config(run_config))
    scheduler["monitor"] = "test/loss"
    with pytest.raises(ValueError, match="requires a validation metric"):
        static_preflight(resolve_config(run_config))
    scheduler["monitor"] = "validation/loss"
    assert static_preflight(resolve_config(run_config)) == []
    scheduler["monitor_options"] = {"mode": "max"}
    with pytest.raises(ValueError, match="same mode"):
        static_preflight(resolve_config(run_config))


def test_train_monitor_requires_training_logs(run_config: dict) -> None:
    run_config["trainer"]["standard"]["log_frequency"] = None
    run_config["callbacks"]["best"]["monitor"] = "train/loss"
    with pytest.raises(ValueError, match="requires enabled train"):
        static_preflight(resolve_config(run_config))


def test_run_name_cannot_expose_secret(
    run_config: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_config["tracking"] = {"api_key": "redact-this"}
    path = tmp_path / "secret.yaml"
    path.write_text(yaml.safe_dump(run_config))
    monkeypatch.setattr(
        sys, "argv", ["dl-run", "-c", str(path), "--name", "${tracking.api_key}", "--validate-only"]
    )
    assert single_run.main() == 1
    output = capsys.readouterr().out
    assert "secret values" in output and "redact-this" not in output


def test_name_override_precedes_dependent_fields(
    run_config: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_config["runtime"] = {"name": "old", "output_dir": "runs/${runtime.name}"}
    path = tmp_path / "configured.yaml"
    path.write_text(yaml.safe_dump(run_config))
    monkeypatch.setattr(
        sys, "argv", ["dl-run", "-c", str(path), "--name", "head-${dataset.num_classes}", "--validate-only"],
    )
    assert single_run.main() == 0
    output = capsys.readouterr().out
    assert "Run name: head-3" in output and "Output dir: runs/head-3" in output
