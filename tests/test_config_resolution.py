"""Offline P05 coverage for experiment composition, staging and snapshots."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from dl_core.utils.config import (
    ConfigResolutionError,
    ensure_launchable,
    load_composed,
    load_config,
    merge_configs,
    resolve_config,
    resolve_value,
    snapshot_config,
    write_config_snapshot,
)


def test_file_relative_composition_and_preset_precedence(tmp_path: Path) -> None:
    configs = tmp_path / "configs"
    configs.mkdir()
    (tmp_path / "presets.yaml").write_text("sizes:\n  small:\n    dataset.width: 16\n")
    (configs / "presets.yaml").write_text(
        "sizes:\n  small:\n    dataset.height: 24\n    dataset.width: 24\n"
    )
    (tmp_path / "defaults.yaml").write_text(
        "dataset:\n  labels: [a, b]\n  height: 8\n  width: 8\n  id: '007'\n"
        "optimizers:\n  opt:\n    lr: 1e-3\n    extra: true\n"
        "features: ${dataset.height * dataset.width}\n"
    )
    (configs / "base.yaml").write_text(
        "extends: ../defaults.yaml\npresets: [batching.small, sizes.small]\n"
        "dataset:\n  labels: [x]\n  height: 48\noptimizers:\n  opt:\n    extra: null\n"
    )
    experiment = configs / "experiment.yaml"
    experiment.write_text("extends: base.yaml\npresets: [batching.medium]\n")
    resolved = load_config(experiment)
    assert resolved["dataset"] == {
        "labels": ["x"], "id": "007", "height": 48, "width": 24,
        "batch_size": 32, "num_workers": 8,
    }
    assert resolved["optimizers"] == {"opt": {"lr": 0.001, "extra": None}}
    assert resolved["features"] == 48 * 24
    assert resolved.sources["features"]["source"].endswith("defaults.yaml")
    assert resolved.sources["dataset.width"]["source"].endswith("configs/presets.yaml#preset:sizes.small")
    template = {"sizes": {"small": {"dataset.width": 96}}}
    base = load_composed(experiment, template_presets=template)
    assert resolve_config(base)["features"] == 48 * 96
    base["features"] = 0
    base.mark_source("features", "grid")
    selected = resolve_config(base)
    assert selected["features"] == 0
    assert selected.sources["features"]["source"] == "grid"
    selected["dataset"]["labels"].append("new")
    assert base["dataset"]["labels"] == ["x"]
    assert yaml.safe_load(yaml.safe_dump(selected)) == selected


def test_merge_does_not_share_input_containers() -> None:
    base = {"data": {"labels": ["a"]}}
    override = {"data": {"tags": ["b"]}}
    merged = merge_configs(base, override)
    merged["data"]["labels"].clear()
    merged["data"]["tags"].clear()
    assert base["data"]["labels"] == ["a"]
    assert override["data"]["tags"] == ["b"]


def test_expression_types_indices_and_allowed_functions() -> None:
    config = resolve_config({
        "x": 7, "y": 2, "x-y": 3, "enabled": False, "empty": None,
        "aliases": [{"name": "first"}, {"name": "second"}],
        "copied": "${aliases}",
        "whole": "${enabled}", "null": "${empty}",
        "text": "pair-${aliases.0.name}-${copied[1].name}-${x-y}",
        "values": [
            "${x - y}", "${x-1}", "${x + -y * (+y + 1)}",
            "${x / y}", "${x // y}", "${x % y}", "${round(x / y)}",
            "${exact_div(x + 1, y)}", "${ceil_div(-x, y)}", "${ceil(x / y)}",
            "${max(floor(x / y), len(aliases))}", "${min(2, 1)}",
        ],
    })
    assert config["whole"] is False
    assert config["null"] is None
    assert config["values"] == [5, 6, 1, 3.5, 3, 1, 4, 4, -3, 4, 3, 1]
    assert config["text"] == "pair-first-second-3"
    config["copied"][1]["name"] = "edited"
    assert config["aliases"][1]["name"] == "second"


def test_cycles_report_files_and_expression_paths(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: b.yaml")
    (tmp_path / "b.yaml").write_text("extends: ./a.yaml")
    with pytest.raises(ValueError, match=r"a.yaml.*b.yaml.*a.yaml"):
        load_config(tmp_path / "a.yaml")
    with pytest.raises(ValueError, match=r"variables.x -> model.depth -> variables.x"):
        resolve_config({"variables": {"x": "${model.depth}"}, "model": {"depth": "${variables.x}"}})


@pytest.mark.parametrize("bad", [
    "x / 0", "x // 0", "1e308 * 1e308", "exact_div(x, 2)", "ceil_div(1.2, 1)",
    "len(x)", "enabled + 1", "text * 2", "x ** 3", "x.__class__", "x[0]",
    "unknown", "runtime.unknown", "runtime.optimizer_steps.missing", "labels[-1]",
    "open('/etc/passwd')", "__import__('os')", "(lambda: 1)()", "eval(x)", "",
])
def test_invalid_arithmetic_and_injection(bad: str) -> None:
    with pytest.raises(ValueError, match="result"):
        resolve_config({"x": 3, "text": "abc", "enabled": True, "labels": [0], "result": "${" + bad + "}"})


def test_invalid_scalar_substitution_and_fractional_counts() -> None:
    with pytest.raises(ValueError, match="scalar"):
        resolve_config({"labels": ["a"], "name": "prefix-${labels}"})
    with pytest.raises(ValueError, match="integer"):
        resolve_config({"dataset": {"batch_size": "${3 / 2}"}})
    with pytest.raises(ValueError, match="non-finite"):
        resolve_config({"lr": float("nan")})


def test_invalid_dependency_retains_the_declaration(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text("trainer:\n  fit:\n    iterations: ${runtime.steps_per_epoch / 0}\n")
    child = tmp_path / "child.yaml"
    child.write_text("extends: base.yaml\n")
    with pytest.raises(ConfigResolutionError) as error:
        load_config(child)
    assert error.value.status == "INVALID"
    assert error.value.path == "trainer.fit.iterations"
    assert error.value.source == str(base)


def test_named_remote_arguments_are_owned_by_the_executor() -> None:
    result = resolve_config({
        "seed": 10,
        "executor": {"command": "run --seed ${seed} --input ${{inputs.data}}"},
    })
    assert result["executor"]["command"] == "run --seed 10 --input ${{inputs.data}}"
    with pytest.raises(ValueError, match="malformed"):
        resolve_config({"bad": "${{inputs.data}}"})


def test_semantic_count_defaults_are_referenceable() -> None:
    config = resolve_config({
        "criterion_type": "bce_with_logits",
        "dataset": {"class_order": ["cat", "dog"]},
        "models": {"head": {"output_dim": 1}},
        "trainer": {"standard": {}},
        "criterions": {"binary": {"type": "${criterion_type}"}},
        "metric_managers": {"report": {"type": "standard"}},
        "count": "${models.head.num_classes}",
    })
    assert config["count"] == config["metric_managers"]["report"]["num_classes"] == 2
    assert config["models"]["head"]["output_dim"] == 1
    assert config.sources["dataset.num_classes"]["dependencies"] == ["dataset.classes"]
    with pytest.raises(ValueError, match=r"dataset.num_classes.*dataset.classes"):
        resolve_config({"dataset": {"classes": ["cat", "dog"], "num_classes": 1}})


def test_group_sources_include_nested_lists_and_maps(tmp_path: Path) -> None:
    path = tmp_path / "train.yaml"
    path.write_text("optimizers:\n  main:\n    param_groups:\n      - models: [encoder]\n        lr: 1e-4")
    config = load_config(path)
    for key in ("models.0", "lr"):
        assert config.sources[f"optimizers.main.param_groups.0.{key}"]["source"] == str(path)


def test_registered_defaults_do_not_require_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    from dl_core.core.config_metadata import config_field
    from dl_core.core.registry import CRITERION_REGISTRY, MODEL_REGISTRY

    class Metadata:
        CONFIG_FIELDS = [
            config_field("num_classes", "int", "Semantic classes", default=3),
            config_field("ignore_index", "int", "Missing target", default=-100),
        ]

        def __init__(self) -> None:
            raise AssertionError("Static resolution must not construct a model or loss")

    monkeypatch.setitem(MODEL_REGISTRY._components, "head", Metadata)
    monkeypatch.setitem(CRITERION_REGISTRY._components, "crossentropy", Metadata)
    config = resolve_config({
        "dataset": {"classes": ["a", "b"]},
        "models": {"head": {}},
        "trainer": {"standard": {}},
        "criterions": {"loss": {"type": "crossentropy"}},
        "ignore": "${criterions.loss.ignore_index}",
    })
    assert config["ignore"] == config["criterions"]["loss"]["ignore_index"] == -100
    assert config["models"]["head"]["num_classes"] == 3
    assert "CONFIG_FIELDS" in config.sources["models.head.num_classes"]["source"]


def test_resolve_only_selected_dependencies() -> None:
    base = {"width": 3, "overridden": "${missing}"}
    assert resolve_value(base, "${2 * width}") == 6
    with pytest.raises(ValueError, match="runtime.world_size"):
        resolve_value(base, "${runtime.world_size}")


def test_runtime_stages_preserve_provenance_and_do_not_drift(tmp_path: Path) -> None:
    launch = resolve_config({
        "variables": {"scale": "${runtime.world_size * 2}"},
        "dataset": {"batch_size": "${variables.scale}"},
        "trainer": {"train": {"iterations": "${runtime.steps_per_epoch * variables.scale}"}},
        "optimizers": {"gen": {"type": "adamw"}},
        "schedulers": {"cos": {"horizon": "${runtime.optimizer_steps.gen}"}},
        "_config_path": "private/path",
    })
    assert launch.deferred["dataset.batch_size"] == ["runtime.world_size"]
    write_config_snapshot(launch, tmp_path)
    with pytest.raises(ValueError, match="unresolved"):
        write_config_snapshot(launch, tmp_path, resolved=True)
    device = resolve_config(launch, {"world_size": 2})
    assert device["dataset"]["batch_size"] == 4
    assert device.deferred["trainer.train.iterations"] == ["runtime.steps_per_epoch"]
    prepared = resolve_config(device, {"steps_per_epoch": 10})
    assert prepared["trainer"]["train"]["iterations"] == 40
    with pytest.raises(ValueError, match="runtime.optimizer_steps.gen"):
        resolve_config(prepared, final=True)
    ready = resolve_config(prepared, {"optimizer_steps": {"gen": 20}}, final=True)
    assert ready["schedulers"]["cos"]["horizon"] == 20
    assert not ready.deferred
    write_config_snapshot(ready, tmp_path, resolved=True)
    original = yaml.safe_load((tmp_path / "launch_config.yaml").read_text())
    assert original["dataset"]["batch_size"] == "${variables.scale}"
    effective = yaml.safe_load((tmp_path / "resolved_config.yaml").read_text())
    assert effective["runtime"]["world_size"] == 2
    assert "_config_path" not in original and "_config_path" not in effective
    sources = json.loads((tmp_path / "config_sources.json").read_text())
    assert sources["variables.scale"]["dependencies"] == ["runtime.world_size"]
    assert sources["runtime.world_size"]["source"] == "runtime"
    assert sources["runtime.world_size"]["status"] == "RESOLVED"


@pytest.mark.parametrize("fragment", [
    {"dataset": {"batch_size": "${variables.steps}"}},
    {"accelerator": {"devices": "${variables.steps}"}},
    {"executor": {"size": "${variables.steps}"}},
    {"models": {"net": {"type": "${variables.steps}"}}},
    {"seed": "${variables.steps}"},
    {"deterministic": "${runtime.world_size}"},
    {"auto_resume_local": "${runtime.world_size}"},
    {"trainer": {"standard": {"continue_model": "checkpoint_${variables.steps}"}}},
    {"optimizers": {"main": {"gradient_accumulation_steps": "${runtime.effective_batch_size}"}}},
    {"runtime": {"name": "run-${variables.steps}"}},
    {"trainer": {"main": {"iterations": "${runtime.total_iterations}"}}},
])
def test_dispatch_and_initialization_cycles(fragment: dict) -> None:
    with pytest.raises(ValueError, match=r"runtime\..*before"):
        resolve_config({"variables": {"steps": "${runtime.steps_per_epoch}"}, **fragment})


def test_ambiguous_optimizer_total() -> None:
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_config({
            "optimizers": {"gen": {}, "dis": {}},
            "horizon": "${runtime.total_optimizer_steps}",
        })


def test_snapshots_redact_transitive_secrets_and_preserve_tokens(tmp_path: Path) -> None:
    config = resolve_config({
        "credentials": {"password": "example-not-for-publication"},
        "token": 3, "token_ids": [1, 2],
        "alias": "${credentials.password}",
        "description": "foo-${alias}",
    })
    assert snapshot_config(config)["description"] == "[REDACTED]"
    assert snapshot_config(config)["token_ids"] == [1, 2]
    assert snapshot_config(config)["token"] == 3
    write_config_snapshot(config, tmp_path)
    for file in tmp_path.iterdir():
        assert "example-not-for-publication" not in file.read_text()
    with pytest.raises(ValueError, match="credentials"):
        ensure_launchable(config)
    with pytest.raises(ValueError, match="credentials"):
        ensure_launchable(snapshot_config(config))
    with pytest.raises(ValueError, match="secret"):
        resolve_config({"api_key": "secret", "runtime": {"name": "${api_key}"}})
    with pytest.raises(ValueError, match="secret"):
        resolve_config({"api_key": "secret", "runtime": {"output_dir": "${api_key}"}})


def test_credential_sources_and_yaml_aliases_are_also_redacted() -> None:
    raw = yaml.safe_load(
        "variables:\n  key: &source opaque-value\n  alias: ${variables.key}\n"
        "tracking:\n  api_key: ${variables.alias}\n"
        "other: *source\nmessage: 'contains ${variables.key}'\n"
    )
    resolved = resolve_config(raw)
    for published in (
        snapshot_config(resolved),
        snapshot_config(raw, sources=resolved.sources),
    ):
        assert "opaque-value" not in yaml.safe_dump(published)
    raw["models"] = {"net": {"type": "${variables.key}"}}
    with pytest.raises(ValueError, match="models.net.type") as error:
        resolve_config(raw)
    assert "opaque-value" not in str(error.value)
