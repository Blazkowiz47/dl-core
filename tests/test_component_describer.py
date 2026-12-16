"""Tests for CLI component description output."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from dl_core.cli import main as cli_main
from dl_core.component_describer import describe_component
from dl_core.contracts import ConfigDim, TensorInput, TensorSpec
from dl_core.core import DATASET_REGISTRY, MODEL_REGISTRY
from dl_core.init_experiment import create_experiment_scaffold


def test_cli_list_metric_managers_prints_registered_names(capsys) -> None:
    """The list command should print built-in metric manager names."""
    exit_code = cli_main(["list", "metric_manager"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Registered metric manager" in output
    assert "- standard" in output
    assert "- standard_act" in output


def test_cli_list_and_describe_episode_manager(capsys) -> None:
    """Episode managers should use the standard discovery commands."""
    exit_code = cli_main(["list", "episode_manager"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Registered episode manager" in output
    assert "- standard" in output

    exit_code = cli_main(["describe", "episode_manager", "standard"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Target type: episode_manager" in output
    assert "StandardEpisodeManager" in output
    assert "episode_managers:" in output


def test_cli_list_and_describe_environment(capsys) -> None:
    """Environment registrations should use the standard discovery commands."""
    exit_code = cli_main(["list", "environment"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Registered environment" in output
    assert "- gymnasium" in output

    exit_code = cli_main(["describe", "environment", "gymnasium"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Target type: environment" in output
    assert (
        "Resolved class: "
        "dl_core.environments.gymnasium_environment.GymnasiumEnvironment"
        in output
    )


def test_describe_static_and_dynamic_contracts_without_construction(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Inspect inherited declarations and defer computation that depends on config."""
    class Data:
        outputs = {"image": TensorSpec(shape=(ConfigDim("channels"),)), "label": None}

        def __init__(self) -> None:
            pytest.fail("describe attempted to scan files")

        @classmethod
        def batch_outputs(cls) -> dict[str, TensorSpec]:
            pytest.fail("describe evaluated a dynamic declaration")

    class LocalData(Data):
        pass

    class Encoder:
        inputs = TensorInput()

        def __init__(self) -> None:
            pytest.fail("describe attempted to build the model")

        @property
        def outputs(self) -> dict[str, TensorSpec]:
            pytest.fail("describe evaluated an instance property")

    monkeypatch.setitem(DATASET_REGISTRY._components, "describe_data", LocalData)
    monkeypatch.setitem(MODEL_REGISTRY._components, "describe_model", Encoder)
    assert cli_main(["describe", "dataset", "describe_data", "--json"]) == 0
    description = json.loads(capsys.readouterr().out)
    assert description["contracts"] == {
        "outputs": {"kind": "mapping", "keys": ["image", "label"]},
        "batch_outputs": {"kind": "dynamic"},
    }
    assert cli_main(["describe", "model", "describe_model"]) == 0
    text = capsys.readouterr().out
    assert "inputs: TensorInput" in text
    assert "outputs: dynamic" in text
    model = describe_component("model", "describe_model")
    assert model["contracts"]["inputs"] == {"kind": "tensor"}
    assert yaml.safe_load(model["config_example"])["models"]["classifier"]["type"] == "describe_model"


def test_describe_metric_states_lists_finalized_and_grouped_output_keys(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Group outputs augment finalized keys and hide private reduction buffers."""
    assert cli_main(["list", "metric-states", "--json"]) == 0
    assert "classification" in json.loads(capsys.readouterr().out)["metric_state"]
    assert cli_main(["describe", "metric_state", "classification", "--json"]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["contracts"]["inputs"]["keys"] == ["predictions", "labels"]
    assert state["contracts"]["outputs"]["keys"] == ["matrix", "tp", "fp", "fn"]
    manager = yaml.safe_load(state["config_example"])["metric_managers"]["classification"]
    assert manager["type"] == "generic"
    assert manager["states"]["classification"]["type"] == "classification"
    assert manager["metrics"] == ["accuracy", "f1"]
    imported = describe_component("class", state["qualified_name"])
    assert imported["contracts"] == state["contracts"]

    summed = describe_component("metricstate", "sum")["contracts"]
    assert summed["inputs"]["keys"] == ["values"]
    assert summed["outputs"]["keys"] == ["sum"]
    accuracy = describe_component("metric", "accuracy")["contracts"]
    assert accuracy["inputs"]["keys"] == ["matrix"]
    assert accuracy["outputs"]["keys"] == ["accuracy"]
    assert describe_component("metric", "halt_steps")["config_example"] is None
    assert describe_component("metric_manager", "generic")["contracts"]["outputs"] == {
        "kind": "dynamic"
    }


def test_describe_criterion_shows_contract_keys(capsys: pytest.CaptureFixture[str]) -> None:
    """Expose the default forward route without reading class source code."""
    assert cli_main(["describe", "criterion", "crossentropy"]) == 0
    text = capsys.readouterr().out
    assert "inputs: logits, label" in text
    assert "outputs: loss" in text


def test_describe_generates_named_component_examples() -> None:
    """Model, optimizer and scheduler ownership matches the generated config."""
    examples = {}
    for kind, name in (
        ("optimizer", "adamw"),
        ("scheduler", "cosinewithwarmup"),
        ("criterion", "crossentropy"),
        ("metric_manager", "generic"),
        ("callback", "checkpoint"),
        ("trainer", "standard"),
    ):
        examples.update(yaml.safe_load(describe_component(kind, name)["config_example"]))
    assert examples["optimizers"] == {"classifier": {"type": "adamw", "models": ["classifier"]}}
    scheduler = examples["schedulers"]["decay"]
    assert scheduler["type"] == "cosinewithwarmup" and scheduler["optimizer"] == "classifier"
    assert scheduler["num_training_steps"] == "<required>"
    assert examples["criterions"]["classification"]["type"] == "crossentropy"
    manager = examples["metric_managers"]["classification"]
    assert manager["type"] == "generic" and manager["metrics"] == ["accuracy", "f1"]
    assert examples["callbacks"]["checkpoint"]["type"] == "checkpoint"
    assert examples["trainer"]["standard"]["iterations"] > 0
    assert "epochs" not in examples["trainer"]["standard"]


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("steplr", {"type": "step", "step_size": 10}),
        ("cosineannealing", {"type": "cosine", "T_max": 50}),
        ("onecyclelr", {"max_lr": 0.001, "total_steps": "${runtime.total_optimizer_steps}"}),
        ("plateau", {"interval": "validation", "monitor": "validation/accuracy", "mode": "max"}),
    ],
)
def test_scheduler_examples_include_required_settings(
    alias: str, expected: dict[str, object]
) -> None:
    """Supply required constructor arguments and monitor settings for built-ins."""
    description = describe_component("scheduler", alias)
    scheduler = yaml.safe_load(description["config_example"])["schedulers"]["decay"]
    assert expected.items() <= scheduler.items()


def test_cli_list_supports_json_output(capsys) -> None:
    """Registry listings should be serializable for tooling and agents."""
    exit_code = cli_main(["list", "sampler", "--json"])

    assert exit_code == 0
    output = capsys.readouterr().out
    listing = json.loads(output)

    assert "sampler" in listing
    assert "label" in listing["sampler"]


def test_cli_describe_dataset_prints_registered_component_details(
    tmp_path: Path,
    capsys,
) -> None:
    """Dataset descriptions should include registry and class details."""
    target_dir = create_experiment_scaffold("describe-demo", root_dir=str(tmp_path))

    exit_code = cli_main(
        [
            "add",
            "dataset",
            "ExtraDataset",
            "--root-dir",
            str(target_dir),
        ]
    )
    assert exit_code == 0
    capsys.readouterr()

    exit_code = cli_main(
        [
            "describe",
            "dataset",
            "extradataset",
            "--root-dir",
            str(target_dir),
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Target type: dataset" in output
    assert "Requested name: extradataset" in output
    assert "Resolved class: datasets.extradataset.ExtraDatasetDataset" in output
    assert "Registered names: extradataset, ExtraDataset" in output
    assert "Constructor:" in output
    assert "config: dict" in output
    assert "get_file_list" in output
    assert "transform" in output


def test_cli_describe_class_prints_base_class_details(capsys) -> None:
    """Base classes should be describable through an import path."""
    exit_code = cli_main(["describe", "class", "dl_core.core.FrameWrapper"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Target type: class" in output
    assert "Requested name: dl_core.core.FrameWrapper" in output
    assert "Resolved class: dl_core.core.base_dataset.FrameWrapper" in output
    assert "Config fields:" in output
    assert "batch_size" in output
    assert "convert_groups_to_files" in output
    assert "get_video_groups" in output


def test_cli_describe_supports_json_output(tmp_path: Path, capsys) -> None:
    """Descriptions should be serializable for machine-readable tooling."""
    target_dir = create_experiment_scaffold("json-demo", root_dir=str(tmp_path))

    exit_code = cli_main(
        [
            "add",
            "dataset",
            "TextSet",
            "--base",
            "text_sequence",
            "--root-dir",
            str(target_dir),
        ]
    )
    assert exit_code == 0
    capsys.readouterr()

    exit_code = cli_main(
        [
            "describe",
            "dataset",
            "textset",
            "--root-dir",
            str(target_dir),
            "--json",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    description = json.loads(output)

    assert description["component_type"] == "dataset"
    assert description["requested_name"] == "textset"
    assert description["class_name"] == "TextSetDataset"
    assert description["registered_names"] == ["textset", "TextSet"]
    assert any(field["name"] == "batch_size" for field in description["config_fields"])
    assert any(method["name"] == "transform" for method in description["methods"])
