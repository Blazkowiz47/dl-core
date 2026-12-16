"""Offline P05 coverage of sweep composition, preflight and launch snapshots."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dl_core.sweep import runner
from dl_core.core import DATASET_REGISTRY, MODEL_REGISTRY
from dl_core.sweep.config import ConfigBuilder
from dl_core.sweep.template import load_user_sweep
from dl_core.utils.config import load_composed, load_yaml
from dl_core.utils.sweep_tracker import SweepTracker


def test_matrix_composes_template_and_user_before_resolution(tmp_path: Path) -> None:
    configs = tmp_path / "configs"
    configs.mkdir()
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    (tmp_path / "presets.yaml").write_text(
        "batching:\n  small:\n    dataset.batch_size: 7\n    dataset.labels: [x, y]\n"
    )
    (experiments / "presets.yaml").write_text(
        "batching:\n  small:\n    dataset.batch_size: 8\n    dataset.labels: [z]\n"
    )
    (tmp_path / "defaults.yaml").write_text(
        "variables:\n  encoder: 1\n  id: '007'\n"
        "dataset:\n  width: ${dataset.height}\n  height: ${bad.reference}\n"
        "models:\n  decoder:\n    in_features: ${variables.encoder * dataset.width}\n"
        "trainer:\n  train:\n    iterations: ${runtime.steps_per_epoch * 2}\n"
    )
    (configs / "base.yaml").write_text(
        "extends: ../defaults.yaml\npresets: [batching.small]\n"
        "dataset:\n  optional: true\n  height: 32\n"
    )
    (configs / "template.yaml").write_text(
        "base_config: base.yaml\ntemplate_name: matrix\nseeds: [41, 42]\n"
        "fixed:\n  accelerator: preset:accelerators.cpu\n  dataset.height: 20\n"
        "preset_configs:\n  batching:\n    small:\n      dataset.batch_size: 9\n"
        "default_grid:\n  variables.encoder: [2, 4, 8]\n  variables.lr: [1e-2]\n"
        "tracking:\n  run_name_template: 'd${variables.encoder}_h${dataset.width}_lr${variables.lr}_s${seed}'\n"
    )
    sweep = experiments / "matrix.yaml"
    sweep.write_text(
        "extends_template: ../configs/template.yaml\n"
        "fixed:\n  preset: preset:batching.small\n  dataset: {optional: null, height: 10}\n"
        "accelerator: {type: single_gpu}\n"
        "grid:\n  variables.lr: [1e-3, 1e-4]\n  dataset.height: [16, 32]\n"
        "parameter_constraints:\n  - if: {dataset.width: 16}\n"
        "    then: {accelerator.type: cpu, seed: 0}\n"
    )
    spec = load_user_sweep(sweep)
    builder = ConfigBuilder(spec)
    base = load_composed(spec["base_config"], template_presets=builder.template_presets)
    runs = builder.generate_run_configs(base)
    prepared = builder.prepare_configs(runs)
    expected = set(itertools.product((2, 4, 8), (16, 32), (0.001, 0.0001), (41, 42)))
    assert len(prepared) == 24
    for _, run, name in prepared:
        width = run["dataset"]["width"]
        encoder = run["variables"]["encoder"]
        lr, seed = run["variables"]["lr"], run["seed"]
        expected.remove((encoder, width, lr, seed))
        assert run["variables"]["id"] == "007"
        assert run["dataset"]["optional"] is None
        assert run["dataset"]["labels"] == ["z"]
        assert run["dataset"]["batch_size"] == 9
        assert run["dataset"]["num_workers"] == 4
        assert run["models"]["decoder"]["in_features"] == encoder * width
        assert run["accelerator"]["type"] == ("cpu" if width == 16 else "single_gpu")
        assert run.deferred["trainer.train.iterations"] == ["runtime.steps_per_epoch"]
        assert run.sources["dataset.height"]["source"] == "grid"
        assert run.sources["dataset.width"]["dependencies"] == ["dataset.height"]
        assert name == f"d{encoder}_h{width}_lr{lr}_s{seed}" == run["runtime"]["name"]
        run["dataset"]["labels"].clear()
    assert not expected
    assert base["dataset"]["width"] == "${dataset.height}"
    assert runs[0]["dataset"]["labels"] == ["z"]


def test_constraints_filter_and_override_invalid_expressions() -> None:
    builder = ConfigBuilder({
        "grid": {"x": [1, 2, 3, 4], "y": ["${2 * x}"]},
        "parameter_constraints": [
            {"allow_only": [{"x": 1}, {"x": 2}, {"x": 3}]},
            {"skip_if": {"y": 4}},
            {"if": {"x": 1}, "then": {"z": 2}},
            {"if": {"x": 3}, "then": {"z": "${y + 1}"}},
        ],
        "seeds": ["${x + 3}"],
    })
    runs = builder.generate_run_configs({"z": "${missing}"})
    assert [(r["y"], r["z"], r["seed"]) for r in runs] == [(2, 2, 4), (6, 7, 6)]


@pytest.mark.parametrize("spec", [
    {"grid": {"variables.steps": ["${runtime.steps_per_epoch}"]}},
    {"parameter_constraints": [{"skip_if": {"steps": 2}}]},
    {"tracking": {"run_name_template": "step-${steps}"}},
    {"executor": {"compute_target": "${steps}"}},
])
def test_deferred_selection_rejected_before_dispatch(spec: dict) -> None:
    with pytest.raises(ValueError, match="steps"):
        ConfigBuilder(spec).generate_run_configs({"steps": "${runtime.steps_per_epoch}"})


def test_aggregates_every_invalid_combination() -> None:
    checked = []

    def preflight(config: dict) -> None:
        checked.append(config["x"])
        raise ValueError("incompatible output count")

    builder = ConfigBuilder({"grid": {"x": [1, 0, 3]}, "seeds": [1, 2]})
    with pytest.raises(ValueError) as error:
        builder.generate_run_configs({"y": "${1 / x}"}, preflight=preflight)
    assert checked == [1, 1, 3, 3]
    assert "[0, 1, 4, 5]: incompatible output count" in str(error.value)
    assert "[2, 3]" in str(error.value) and "division by zero" in str(error.value)


def test_static_preflight_blocks_invalid_rows_even_when_filtered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class MetadataOnly:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("Static preflight constructed an experiment component")

    monkeypatch.setitem(DATASET_REGISTRY._components, "offline", MetadataOnly)
    monkeypatch.setitem(MODEL_REGISTRY._components, "offline", MetadataOnly)
    monkeypatch.setattr(runner, "setup_logging", lambda level: None)
    (tmp_path / "base.yaml").write_text(
        "executor: {name: local}\naccelerator: {type: cpu}\n"
        "dataset: {name: offline, classes: [a, b, c]}\n"
        "models: {head: {type: offline}}\ntrainer: {standard: {iterations: 1}}\n"
        "criterions: {objective: {type: crossentropy}}\n"
        "optimizers: {weights: {type: adam, models: [head]}}\n"
    )
    sweep = tmp_path / "compare.yaml"
    sweep.write_text(
        "base_config: base.yaml\nseeds: [1, 2]\ngrid: {models.head.output_dim: [3, 2]}\n"
    )
    monkeypatch.setattr("sys.argv", ["dl-sweep", str(sweep), "--dry-run", "--only", "*_3_*"])
    assert runner.main() == 1
    output = capsys.readouterr().out
    assert "[2, 3]" in output and "models.head.output_dim=2" in output
    assert not (tmp_path / "compare").exists()


def test_names_and_grid_sources_are_static_and_safe() -> None:
    with pytest.raises(ValueError, match="secret"):
        ConfigBuilder({
            "fixed": {"tracking.token": "dummy"},
            "grid": {"x": "from_config:tracking.token"},
        }).generate_run_configs({})
    with pytest.raises(ValueError, match="models.encoder.width"):
        ConfigBuilder({"grid": {"models.*.width": ["${runtime.world_size}"]}}).generate_run_configs(
            {"models": {"encoder": {}}}
        )
    builder = ConfigBuilder({
        "grid": {"label": [" dog", "dog"]}, "tracking": {"run_name_template": "${label}"},
    })
    with pytest.raises(ValueError, match="Duplicate sweep run name"):
        builder.prepare_configs(builder.generate_run_configs({}))


def test_preview_dry_run_and_retry_after_preset_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sweep = tmp_path / "series.yaml"
    sweep.write_text(
        "base_config: base.yaml\ngrid:\n  x: [2, 3]\nseeds: [7]\n"
        "fixed:\n  size: preset:size.small\n"
        "tracking:\n  run_name_template: 'width-${output}'\n"
    )
    presets = tmp_path / "presets.yaml"
    presets.write_text("size:\n  small:\n    variables.size: 8\n")
    (tmp_path / "base.yaml").write_text(
        "output: ${variables.size * x}\nexecutor: {name: local}\n"
    )
    calls = []
    tracker = SweepTracker(sweep, "demo", "temp")

    def recording_executor(
        name: str, spec: dict, experiment_name: str, sweep_id: str, **options: Any
    ) -> SimpleNamespace:
        def record(paths: list[tuple[int, Path]], max_workers: int) -> dict:
            assert [index for index, _ in paths] == [1]
            if not options["resume"]:
                tracker.sweep_id = sweep_id
                tracker.initialize_sweep(
                    spec["_grid_total_runs"], user="test",
                    selected_run_indices=spec["_selected_run_indices"],
                    selected_run_names=spec["_selected_run_names"],
                )
            calls.append(load_yaml(paths[0][1]))
            return {"completed": 0}
        return SimpleNamespace(run_sweep=record)

    monkeypatch.setattr(runner, "setup_logging", lambda level: None)
    monkeypatch.setattr(runner, "load_builtin_components", lambda: None)
    monkeypatch.setattr(runner, "load_local_components", lambda path: None)
    monkeypatch.setattr(runner.EXECUTOR_REGISTRY, "get", recording_executor)
    command = ["dl-sweep", str(sweep)]
    selection = ["--only", "width-24*"]
    monkeypatch.setattr("sys.argv", [*command, "--preview", *selection])
    assert runner.main() == 0
    assert "width-24_seed_7" in capsys.readouterr().out
    assert not tracker.json_path.parent.exists()
    monkeypatch.setattr("sys.argv", [*command, "--dry-run", *selection])
    assert runner.main() == 0
    generated = tracker.json_path.parent / "width-24_seed_7.yaml"
    dry_run = load_yaml(generated)
    assert dry_run["output"] == 24
    assert not tracker.json_path.exists() and not calls
    sources = json.loads(generated.with_suffix(".sources.json").read_text())
    assert sources["output"]["dependencies"] == ["variables.size", "x"]
    monkeypatch.setattr("sys.argv", [*command, *selection])
    assert runner.main() == 0
    presets.write_text("size:\n  small:\n    variables.size: 99\n")
    generated.write_text("output: 999\n")
    monkeypatch.setattr("sys.argv", [*command, "--resume"])
    assert runner.main() == 0
    assert calls == [dry_run, dry_run]
    assert json.loads(generated.with_suffix(".sources.json").read_text())["output"] == sources["output"]
