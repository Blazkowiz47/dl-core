"""Tests for experiment scaffold generation."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import pytest
from pytest import MonkeyPatch
import torch
import yaml

from dl_core import load_local_components
from dl_core.core import CRITERION_REGISTRY, MODEL_REGISTRY, TRAINER_REGISTRY, Trainer
from dl_core.init_extensions import InitExtension, ScaffoldContext
from dl_core.init_experiment import create_experiment_scaffold, main as init_main
from dl_core.utils.config import load_config


class FakePromptExtension(InitExtension):
    """Small init extension for interactive prompt tests."""

    name = "wandb"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Register a tri-state flag pair for the fake extension."""
        group = parser.add_mutually_exclusive_group()
        group.add_argument(
            "--with-wandb",
            dest="with_wandb",
            action="store_true",
            default=None,
        )
        group.add_argument(
            "--without-wandb",
            dest="with_wandb",
            action="store_false",
            default=None,
        )

    def apply(self, context: ScaffoldContext) -> None:
        """Write a marker file into the scaffold."""
        context.set_file("wandb.txt", "enabled\n")


class FakeTrackingExtension(InitExtension):
    """Exercise safe extension patching without an external package."""

    def __init__(self, name: str, backend: str, priority: int = 1) -> None:
        self.name = name
        self.tracking_backend = backend
        self.tracking_priority = priority

    def apply(self, context: ScaffoldContext) -> None:
        if context.tracking_backend in {None, self.tracking_backend}:
            context.set_tracking(self.tracking_backend)
        context.set_file(f"{self.name}.txt", "enabled\n")


def test_scaffold_rejects_conflicting_tracking_extensions_before_writing(
    tmp_path: Path,
) -> None:
    """Two selected backends cannot create a duplicate YAML tracking key."""
    extensions = {
        "first": FakeTrackingExtension("first", "mlflow"),
        "second": FakeTrackingExtension("second", "wandb"),
    }

    with pytest.raises(ValueError, match="conflicting sweep tracking"):
        create_experiment_scaffold(
            "demo",
            root_dir=str(tmp_path),
            enabled_extensions=set(extensions),
            discovered_extensions=extensions,
        )

    assert not (tmp_path / "demo").exists()


def test_explicit_tracker_overrides_lower_priority_executor_default(
    tmp_path: Path,
) -> None:
    """An Azure-like executor and explicit tracker can share a scaffold."""
    extensions = {
        "azure": FakeTrackingExtension("azure", "azure_mlflow", priority=0),
        "wandb": FakeTrackingExtension("wandb", "wandb"),
    }

    target = create_experiment_scaffold(
        "demo",
        root_dir=str(tmp_path),
        enabled_extensions=set(extensions),
        discovered_extensions=extensions,
    )

    sweep = (target / "configs" / "base_sweep.yaml").read_text(encoding="utf-8")
    assert sweep.count("  backend:") == 1
    assert "backend: wandb" in sweep
    assert (target / "azure.txt").exists()
    assert (target / "wandb.txt").exists()


def test_scaffold_missing_extension_anchor_writes_nothing(tmp_path: Path) -> None:
    """A template drift error must surface before any scaffold file is saved."""

    class MissingAnchorExtension(InitExtension):
        name = "broken"

        def apply(self, context: ScaffoldContext) -> None:
            context.set_file("broken.txt", "created\n")
            context.replace_in_file("configs/base_sweep.yaml", "missing-anchor", "x")

    with pytest.raises(ValueError, match="Scaffold anchor not found"):
        create_experiment_scaffold(
            "demo",
            root_dir=str(tmp_path),
            enabled_extensions={"broken"},
            discovered_extensions={"broken": MissingAnchorExtension()},
        )

    assert not (tmp_path / "demo").exists()


def test_in_place_extension_patches_existing_config(tmp_path: Path) -> None:
    """Re-init applies extension wiring while keeping user config content."""
    target = tmp_path / "demo"
    target.mkdir()
    create_experiment_scaffold(root_dir=str(target))
    sweep_path = target / "configs" / "base_sweep.yaml"
    before = sweep_path.read_text(encoding="utf-8")
    sweep_path.write_text(before + "\n# keep custom note\n", encoding="utf-8")
    extension = FakeTrackingExtension("tracker", "mlflow")

    create_experiment_scaffold(
        root_dir=str(target),
        enabled_extensions={"tracker"},
        discovered_extensions={"tracker": extension},
    )

    rendered = sweep_path.read_text(encoding="utf-8")
    assert "backend: mlflow" in rendered
    assert "# keep custom note" in rendered
    assert (target / "tracker.txt").read_text(encoding="utf-8") == "enabled\n"


def test_in_place_extension_refuses_component_overwrite(tmp_path: Path) -> None:
    """A project-owned component collision aborts before writing any files."""
    target = tmp_path / "demo"
    target.mkdir()
    create_experiment_scaffold(root_dir=str(target))
    component_path = target / "src" / "datasets" / "demo.py"
    before = component_path.read_text(encoding="utf-8")

    class OverwritingExtension(FakeTrackingExtension):
        def apply(self, context: ScaffoldContext) -> None:
            super().apply(context)
            context.set_file("src/datasets/demo.py", "overwrite\n")

    extension = OverwritingExtension("tracker", "mlflow")

    with pytest.raises(FileExistsError, match="No files were written"):
        create_experiment_scaffold(
            root_dir=str(target),
            enabled_extensions={"tracker"},
            discovered_extensions={"tracker": extension},
        )

    assert component_path.read_text(encoding="utf-8") == before
    assert "backend: mlflow" not in (
        target / "configs" / "base_sweep.yaml"
    ).read_text(encoding="utf-8")
    assert not (target / "tracker.txt").exists()


def test_in_place_extension_supports_uv_init_pyproject(tmp_path: Path) -> None:
    """Existing uv project metadata accepts a selected extension dependency."""
    target = tmp_path / "demo"
    target.mkdir()
    pyproject = target / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n'
        'dependencies = []\n',
        encoding="utf-8",
    )

    class DependencyExtension(InitExtension):
        name = "dependency"

        def apply(self, context: ScaffoldContext) -> None:
            context.add_dependency("deep-learning-wandb")

    extension = DependencyExtension()
    create_experiment_scaffold(
        root_dir=str(target),
        enabled_extensions={"dependency"},
        discovered_extensions={"dependency": extension},
    )

    assert '"deep-learning-wandb",' in pyproject.read_text(encoding="utf-8")


def test_extension_dependency_is_added_only_to_project_table(tmp_path: Path) -> None:
    """A preceding tool table must not capture the project dependency."""
    target = tmp_path / "demo"
    target.mkdir()
    pyproject = target / "pyproject.toml"
    pyproject.write_text(
        '[tool.uv]\ndependencies = [\n    "tool-only",\n]\n\n'
        '[project]\nname = "demo"\nversion = "0.1.0"\n'
        'dependencies = [\n    "deep-learning-core",\n]\n',
        encoding="utf-8",
    )

    class DependencyExtension(InitExtension):
        name = "dependency"

        def apply(self, context: ScaffoldContext) -> None:
            context.add_dependency("deep-learning-wandb")

    create_experiment_scaffold(
        root_dir=str(target),
        enabled_extensions={"dependency"},
        discovered_extensions={"dependency": DependencyExtension()},
    )

    rendered = pyproject.read_text(encoding="utf-8")
    assert '"deep-learning-wandb"' not in rendered.split("[project]", 1)[0]
    assert '"deep-learning-wandb"' in rendered.split("[project]", 1)[1]


def test_in_place_scaffold_rejects_ambiguous_anchor_without_writing(
    tmp_path: Path,
) -> None:
    """Repeated anchors should fail before changing an existing file."""
    target = tmp_path / "demo"
    target.mkdir()
    readme = target / "README.md"
    readme.write_text("anchor\nanchor\n", encoding="utf-8")

    class AmbiguousExtension(InitExtension):
        name = "ambiguous"

        def apply(self, context: ScaffoldContext) -> None:
            context.replace_in_file("README.md", "anchor", "replacement")

    with pytest.raises(ValueError, match="Expected one scaffold anchor"):
        create_experiment_scaffold(
            root_dir=str(target),
            enabled_extensions={"ambiguous"},
            discovered_extensions={"ambiguous": AmbiguousExtension()},
        )

    assert readme.read_text(encoding="utf-8") == "anchor\nanchor\n"


def test_scaffold_uses_project_named_dataset_and_trainer(tmp_path: Path) -> None:
    """Generated wrapper files and base config should use the expected names."""
    target_dir = create_experiment_scaffold("named-demo", root_dir=str(tmp_path))
    component_name = "named_demo"

    assert (target_dir / "src" / "datasets" / "named_demo.py").exists()
    assert (target_dir / "src" / "models" / "resnet_example.py").exists()
    assert (target_dir / "src" / "trainers" / "named_demo.py").exists()
    assert (target_dir / "src" / "criterions" / "project_cross_entropy.py").is_file()
    debug = yaml.safe_load((target_dir / "experiments" / "debug.yaml").read_text())
    assert debug["extends"] == "../configs/base.yaml"
    assert "models" not in debug
    assert not (target_dir / "src" / "optimizers").exists()
    assert not (target_dir / "src" / "schedulers").exists()
    assert not (target_dir / "presets.yaml").exists()
    assert (target_dir / "configs" / "presets.yaml").exists()
    assert (target_dir / "configs" / "base_sweep.yaml").exists()
    assert (target_dir / "experiments" / "lr_sweep.yaml").exists()
    assert (target_dir / "experiments" / "experiments.log").exists()
    assert (target_dir / "AGENTS.md").exists()
    assert (target_dir / "CLAUDE.md").exists()
    assert (target_dir / "pyrightconfig.json").exists()
    assert (target_dir / "scripts" / "temporary" / "README.md").exists()
    assert (target_dir / "scripts" / "temporary" / "test_dataset.py").exists()
    assert (
        target_dir / "scripts" / "temporary" / "preview_augmentations.py"
    ).exists()
    assert (target_dir / "scripts" / "temporary" / "test_model.py").exists()
    assert not (target_dir / "configs" / "sweeps").exists()

    config = yaml.safe_load((target_dir / "configs" / "base.yaml").read_text())
    base_text = (target_dir / "configs" / "base.yaml").read_text()
    presets = yaml.safe_load((target_dir / "configs" / "presets.yaml").read_text())
    readme_text = (target_dir / "README.md").read_text()
    pyproject_text = (target_dir / "pyproject.toml").read_text()
    model_text = (
        target_dir / "src" / "models" / "resnet_example.py"
    ).read_text()
    helper_readme_text = (
        target_dir / "scripts" / "temporary" / "README.md"
    ).read_text()
    gitignore_text = (target_dir / ".gitignore").read_text()
    assert list(config["models"]) == ["classifier"]
    assert config["models"]["classifier"]["type"] == "resnet_example"
    assert config["optimizers"]["classifier"]["models"] == ["classifier"]
    assert config["optimizers"]["classifier"]["type"] == "adamw"
    assert "from dl_core.models" not in model_text
    assert "from torchvision.models import" in model_text
    assert "# 1. Retrieve and prepare inputs." in model_text
    assert "# 2. Run the model elements in execution order." in model_text
    assert "# 3. Build and return the final output dictionary." in model_text
    assert '"torchvision"' in pyproject_text
    assert config["dataset"]["name"] == component_name
    assert list(config["trainer"].keys()) == [component_name]
    assert "name" not in config["trainer"][component_name]
    assert config["trainer"][component_name]["iterations"] == 100
    assert "epochs" not in config["trainer"][component_name]
    assert config["criterions"]["classification"]["type"] == "project_cross_entropy"
    assert config["metric_managers"]["classification"] == {
        "type": "generic", "metrics": ["accuracy", "f1"],
    }
    for name, callback in config["callbacks"].items():
        assert callback["type"] == name
    assert "name" not in config["runtime"]
    assert "name" not in config["experiment"]
    assert config["deterministic"] is True
    assert "# name: named-demo" in base_text
    assert "# ema:" in base_text
    assert "#   models: [classifier]" in base_text
    assert list(presets["accelerators"].keys()) == [
        "cpu",
        "single_gpu",
        "multi_gpu_ddp_2",
        "multi_gpu_ddp_4",
        "multi_gpu_ddp_8",
    ]
    assert presets["accelerators"]["multi_gpu_ddp_4"]["accelerator.devices"] == [
        0,
        1,
        2,
        3,
    ]

    sweep_config = yaml.safe_load(
        (target_dir / "configs" / "base_sweep.yaml").read_text()
    )
    base_sweep_text = (target_dir / "configs" / "base_sweep.yaml").read_text()
    assert list(sweep_config["fixed"]["trainer"].keys()) == [component_name]
    assert "name" not in sweep_config["fixed"]["trainer"][component_name]
    assert sweep_config["fixed"]["trainer"][component_name]["iterations"] == 20
    assert sweep_config["default_grid"] == {}
    assert "# experiment_name: my_project" in base_sweep_text
    assert "Defaults to experiment.name or the" in base_sweep_text
    assert "# sweep_name: my_custom_sweep" in base_sweep_text
    assert "Optional sweep grouping override. Defaults to the sweep filename." in (
        base_sweep_text
    )

    lr_sweep_text = (target_dir / "experiments" / "lr_sweep.yaml").read_text()
    lr_sweep = yaml.safe_load(lr_sweep_text)
    experiments_log = (target_dir / "experiments" / "experiments.log").read_text()
    agents_text = (target_dir / "AGENTS.md").read_text()
    claude_text = (target_dir / "CLAUDE.md").read_text()
    assert 'extends_template: "../configs/base_sweep.yaml"' in lr_sweep_text
    assert lr_sweep["fixed"]["accelerators"] == "preset:accelerators.cpu"
    assert lr_sweep["fixed"]["executors"] == "preset:executors.local"
    assert lr_sweep["tracking"]["run_name_template"] == "lr_${optimizers.classifier.lr}"
    assert set(lr_sweep["grid"]) == {"optimizers.classifier.lr"}
    assert "sweep=experiments/lr_sweep.yaml" in experiments_log
    assert "kind=new" in experiments_log
    assert "# named-demo Experiment Repository Guidelines" in agents_text
    assert "## Project flow" in agents_text
    assert "## Strict recovery" in agents_text
    assert "recovery_capability_rank_*.json" in agents_text
    assert "super().initialize_worker(worker_id, seed)" in agents_text
    assert "## Configs and checks" in agents_text
    assert "## Implementation" in agents_text
    assert "## Safety and maintenance" in agents_text
    assert "Move any inline loss out of the model or trainer" in agents_text
    assert 'self.criterions["regularizer"]' in agents_text
    assert "alternating GAN" in agents_text
    assert "## Preflight checklist" in agents_text
    assert "Ask the user before implementing an architectural departure" in agents_text
    assert "dl-smoke --synthetic" in agents_text
    assert "Reuse `experiments/debug.yaml`" in agents_text
    assert "editing the same file instead of creating a YAML for every check" in agents_text
    assert "`iterations` counts consumed" in agents_text
    assert "preview_augmentations.py" in agents_text
    assert "--refresh-agents --root-dir ." in agents_text
    assert "Extract a helper only when reused more than twice" in agents_text
    assert "Keep loss, metrics, logging, and optimizer work outside it" in agents_text
    assert "latest stable PyTorch release" in agents_text
    assert "`CLAUDE.md` as `@AGENTS.md`" in agents_text
    assert "Treat `experiments/<sweep_name>/` as sweep state" in agents_text
    assert "Do not start training, sweeps" in agents_text
    assert "<agent_spec>" not in agents_text
    assert claude_text == "@AGENTS.md\n"
    assert "`CLAUDE.md`: Claude-compatible pointer to `AGENTS.md`" in readme_text
    assert "concrete single-run and sweep experiment configs" in readme_text
    assert '"deep-learning-core>=0.1.17,<0.2"' in pyproject_text
    assert "   - `CLAUDE.md`" in readme_text
    assert "scripts/temporary/test_dataset.py" in readme_text
    assert "scripts/temporary/preview_augmentations.py" in readme_text
    assert "scripts/temporary/test_model.py" in readme_text
    assert "preview_augmentations.py" in helper_readme_text
    assert "--config experiments/debug.yaml" in helper_readme_text
    assert ".env\n" in gitignore_text
    assert "!.env.example" in gitignore_text
    assert "mlruns/" in gitignore_text
    assert "wandb/" in gitignore_text
    assert "outputs/" in gitignore_text
    assert "scripts/temporary/previews/" in gitignore_text

    load_local_components(str(target_dir / "configs" / "base.yaml"))
    trainer_class = TRAINER_REGISTRY.get_class(component_name)
    assert trainer_class.__bases__ == (Trainer,)
    assert trainer_class._perform_training is Trainer._perform_training
    for step in ("forward_step", "train_step", "validation_step", "test_step"):
        assert step in vars(trainer_class)
    criterion = CRITERION_REGISTRY.get("project_cross_entropy", {})
    logits = torch.tensor([[0.0, 1.0], [2.0, -1.0]], requires_grad=True)
    labels = torch.tensor([1, 0])
    loss = criterion({"logits": logits, "label": labels})["loss"]
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits, labels))
    loss.backward()
    assert logits.grad is not None


def test_project_presets_target_named_components(tmp_path: Path) -> None:
    """Resolve project budgets and bundled presets without extra components."""
    target = create_experiment_scaffold("demo-project", root_dir=str(tmp_path))
    experiment = target / "experiments" / "quick.yaml"
    experiment.write_text(
        "extends: ../configs/base.yaml\n"
        "presets: [training.quick, optimizers.conservative, schedulers.cosine]\n"
    )
    config = load_config(experiment)
    assert list(config["trainer"]) == ["demo_project"]
    assert config["trainer"]["demo_project"]["iterations"] == 5
    assert config["optimizers"]["classifier"]["lr"] == 1.0e-5
    assert config["schedulers"]["decay"]["optimizer"] == "classifier"


def test_scaffold_model_helper_executes_name_less_binary_model(
    tmp_path: Path,
) -> None:
    """Generated model tooling should resolve config keys and binary outputs."""
    target_dir = create_experiment_scaffold(
        "binary-model-demo",
        root_dir=str(tmp_path),
    )
    config_path = target_dir / "configs" / "base.yaml"
    config = yaml.safe_load(config_path.read_text())
    assert len(config["dataset"]["classes"]) == 2
    config["models"]["classifier"]["output_dim"] = 1
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    result = subprocess.run(
        [
            sys.executable,
            "scripts/temporary/test_model.py",
            "--config",
            "configs/base.yaml",
            "--batch-size",
            "2",
        ],
        cwd=target_dir,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Model key: classifier" in result.stdout
    assert "probabilities: tensor(shape=[2, 1]" in result.stdout

    load_local_components(str(config_path))
    model = MODEL_REGISTRY.get(
        "resnet_example",
        config["models"]["classifier"],
    )
    model.eval()
    with torch.no_grad():
        model.module.fc.weight.zero_()
        model.module.fc.bias.zero_()
        outputs = model({"image": torch.zeros(2, 3, 64, 64)})
    assert torch.equal(
        outputs["probabilities"],
        torch.full((2, 1), 0.5),
    )


def test_scaffold_dataset_helpers_accept_iterable_images(tmp_path: Path) -> None:
    """Generated sample checks must not require indexing or a loader length."""
    target_dir = create_experiment_scaffold("stream-preview", root_dir=str(tmp_path))
    dataset_path = target_dir / "src" / "datasets" / "stream_preview.py"
    dataset_path.write_text(
        '''"""Tiny iterable image source for generated helper tests."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, IterableDataset

from dl_core.core import register_dataset


class _Samples(IterableDataset):
    def __iter__(self):
        for index in range(3):
            yield {
                "image": torch.full((3, 8, 8), index / 3),
                "label": index % 2,
                "path": f"sample-{index}",
            }


@register_dataset("stream_preview")
class StreamPreviewDataset:
    def __init__(self, config):
        self.config = config

    def get_split(self, split):
        return DataLoader(_Samples(), batch_size=2)

    def get_stats(self, split):
        return []
''',
        encoding="utf-8",
    )
    config_path = target_dir / "configs" / "base.yaml"

    dataset_result = subprocess.run(
        [sys.executable, "scripts/temporary/test_dataset.py"],
        cwd=target_dir,
        check=False,
        capture_output=True,
        text=True,
    )
    assert dataset_result.returncode == 0, dataset_result.stderr
    assert "Dataset length: unknown" in dataset_result.stdout
    assert "Num batches: unknown" in dataset_result.stdout
    assert "Sample summary:" in dataset_result.stdout

    preview_result = subprocess.run(
        [
            sys.executable,
            "scripts/temporary/preview_augmentations.py",
            "--config",
            str(config_path),
            "--count",
            "3",
        ],
        cwd=target_dir,
        check=False,
        capture_output=True,
        text=True,
    )
    assert preview_result.returncode == 0, preview_result.stderr
    assert "Sample 2:" in preview_result.stdout
    assert "Saved 3 train images" in preview_result.stdout
    assert (target_dir / "scripts" / "temporary" / "previews" / "train.png").is_file()


def test_scaffold_without_name_initializes_root_dir_in_place(tmp_path: Path) -> None:
    """Omitting --name should initialize the provided directory in place."""
    target_dir = tmp_path / "custom_test"
    target_dir.mkdir()

    created_dir = create_experiment_scaffold(root_dir=str(target_dir))

    assert created_dir == target_dir.resolve()
    assert (created_dir / "configs" / "base.yaml").exists()
    assert (created_dir / "src" / "datasets" / "custom_test.py").exists()
    assert (created_dir / "src" / "bootstrap.py").exists()

    base_text = (created_dir / "configs" / "base.yaml").read_text()
    config = yaml.safe_load(base_text)
    assert "name" not in config["experiment"]
    assert "# name: custom-test" in base_text
    assert "name" not in config["runtime"]
    assert config["dataset"]["name"] == "custom_test"


def test_cli_allows_missing_name_with_root_dir(tmp_path: Path) -> None:
    """CLI should accept --root-dir without requiring --name."""
    target_dir = tmp_path / "cli_target"
    target_dir.mkdir()

    exit_code = init_main(["--root-dir", str(target_dir)])

    assert exit_code == 0
    assert (target_dir / "pyproject.toml").exists()


def test_cli_prompts_for_discovered_extensions_in_interactive_mode(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Interactive dl-init should prompt for installed extensions."""
    target_dir = tmp_path / "cli_prompt_target"
    target_dir.mkdir()
    monkeypatch.setattr(
        "dl_core.init_experiment.discover_init_extensions",
        lambda: {"wandb": FakePromptExtension()},
    )
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "wandb")

    exit_code = init_main(["--root-dir", str(target_dir)])

    assert exit_code == 0
    assert (target_dir / "wandb.txt").read_text(encoding="utf-8") == "enabled\n"


def test_cli_skips_prompt_when_extension_flag_is_explicit(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Explicit extension flags should bypass the interactive prompt."""
    target_dir = tmp_path / "cli_explicit_target"
    target_dir.mkdir()
    monkeypatch.setattr(
        "dl_core.init_experiment.discover_init_extensions",
        lambda: {"wandb": FakePromptExtension()},
    )
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    def fail_input(_: str) -> str:
        raise AssertionError("input() should not be called for explicit flags")

    monkeypatch.setattr("builtins.input", fail_input)

    exit_code = init_main(
        ["--root-dir", str(target_dir), "--without-wandb"]
    )

    assert exit_code == 0
    assert not (target_dir / "wandb.txt").exists()


def test_scaffold_allows_uv_init_bootstrap_files(tmp_path: Path) -> None:
    """In-place init should preserve existing bootstrap files by default."""
    target_dir = tmp_path / "custom_test"
    target_dir.mkdir()
    (target_dir / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    (target_dir / ".python-version").write_text("3.11\n", encoding="utf-8")
    (target_dir / "README.md").write_text("# temp\n", encoding="utf-8")
    (target_dir / "main.py").write_text("print('hello')\n", encoding="utf-8")
    (target_dir / "pyproject.toml").write_text(
        "[project]\nname='temp'\n",
        encoding="utf-8",
    )
    (target_dir / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    created_dir = create_experiment_scaffold(root_dir=str(target_dir))

    assert created_dir == target_dir.resolve()
    assert (created_dir / "main.py").read_text(encoding="utf-8") == "print('hello')\n"
    assert (created_dir / "uv.lock").read_text(encoding="utf-8") == "version = 1\n"
    assert (created_dir / "pyproject.toml").read_text(encoding="utf-8") == (
        "[project]\nname='temp'\n"
    )
    assert (created_dir / "README.md").read_text(encoding="utf-8") == "# temp\n"
    assert (created_dir / "configs" / "base.yaml").exists()


def test_scaffold_allows_existing_agents_and_pyright_files(tmp_path: Path) -> None:
    """In-place init should preserve existing scaffold-owned helper files."""
    target_dir = tmp_path / "custom_test"
    target_dir.mkdir()
    (target_dir / "AGENTS.md").write_text("temp\n", encoding="utf-8")
    (target_dir / "CLAUDE.md").write_text("custom claude\n", encoding="utf-8")
    (target_dir / "pyrightconfig.json").write_text("{}", encoding="utf-8")

    created_dir = create_experiment_scaffold(root_dir=str(target_dir))

    assert created_dir == target_dir.resolve()
    assert (created_dir / "AGENTS.md").read_text(encoding="utf-8") == "temp\n"
    assert (created_dir / "CLAUDE.md").read_text(encoding="utf-8") == (
        "custom claude\n"
    )
    assert (created_dir / "pyrightconfig.json").read_text(encoding="utf-8") == "{}"
    assert (created_dir / "configs" / "base.yaml").exists()


def test_refresh_agents_previews_before_noninteractive_replace(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target_dir = create_experiment_scaffold("refresh-demo", root_dir=str(tmp_path))
    agents_path = target_dir / "AGENTS.md"
    agents_path.write_text("# Custom guidance\n\n## Azure Notes\nKeep this.\n")
    base_config = (target_dir / "configs" / "base.yaml").read_text()
    monkeypatch.setattr("dl_core.init_experiment.discover_init_extensions", lambda: {})
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    result = init_main(["--root-dir", str(target_dir), "--refresh-agents"])

    assert result == 1
    preview = capsys.readouterr().out
    assert "--- AGENTS.md (current)" in preview
    assert "## Azure Notes" in preview
    assert agents_path.read_text() == "# Custom guidance\n\n## Azure Notes\nKeep this.\n"
    assert (target_dir / "configs" / "base.yaml").read_text() == base_config

    result = init_main(["--root-dir", str(target_dir), "--refresh-agents", "--yes"])

    assert result == 0
    assert "Reuse `experiments/debug.yaml`" in agents_path.read_text()
    assert (target_dir / "configs" / "base.yaml").read_text() == base_config


def test_refresh_agents_interactive_decline_and_noop(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target_dir = create_experiment_scaffold("refresh-demo", root_dir=str(tmp_path))
    agents_path = target_dir / "AGENTS.md"
    agents_path.write_text("# Custom guidance\n")
    monkeypatch.setattr("dl_core.init_experiment.discover_init_extensions", lambda: {})
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "n")

    assert init_main(["--root-dir", str(target_dir), "--refresh-agents"]) == 0
    assert agents_path.read_text() == "# Custom guidance\n"

    monkeypatch.setattr("builtins.input", lambda _: "yes")
    assert init_main(["--root-dir", str(target_dir), "--refresh-agents"]) == 0
    updated = agents_path.read_text()
    assert "Reuse `experiments/debug.yaml`" in updated

    assert init_main(["--root-dir", str(target_dir), "--refresh-agents"]) == 0
    assert "already up to date" in capsys.readouterr().out
    assert agents_path.read_text() == updated


def test_refresh_agents_only_creates_missing_guidance(tmp_path: Path) -> None:
    target_dir = create_experiment_scaffold("existing-project", root_dir=str(tmp_path))
    (target_dir / "AGENTS.md").unlink()
    (target_dir / "notes.txt").write_text("keep\n")

    assert init_main(["--root-dir", str(target_dir), "--refresh-agents"]) == 0
    assert (target_dir / "AGENTS.md").is_file()
    assert (target_dir / "notes.txt").read_text() == "keep\n"


def test_refresh_agents_rejects_non_experiment_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires an experiment project"):
        init_main(["--root-dir", str(tmp_path), "--refresh-agents", "--yes"])


def test_refresh_agents_rejects_new_project_name(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="2"):
        init_main(
            ["--root-dir", str(tmp_path), "--name", "demo", "--refresh-agents"]
        )


def test_scaffold_allows_existing_scripts_and_azure_config(tmp_path: Path) -> None:
    """In-place init should tolerate helper scripts and Azure config files."""
    target_dir = tmp_path / "custom_test"
    target_dir.mkdir()
    (target_dir / "scripts").mkdir()
    (target_dir / "scripts" / "test.py").write_text("print('ok')\n", encoding="utf-8")
    (target_dir / "azure-config.json").write_text(
        '{"workspace_name": "existing-workspace"}\n',
        encoding="utf-8",
    )
    (target_dir / "pyproject.toml").write_text(
        "[project]\nname='temp'\n",
        encoding="utf-8",
    )

    created_dir = create_experiment_scaffold(root_dir=str(target_dir))

    assert created_dir == target_dir.resolve()
    assert (created_dir / "scripts" / "test.py").exists()
    assert (created_dir / "azure-config.json").exists()
    assert (created_dir / "configs" / "base.yaml").exists()


def test_scaffold_preserves_existing_tool_uv_config(tmp_path: Path) -> None:
    """In-place init should leave an existing pyproject untouched by default."""
    target_dir = tmp_path / "consumer_repo"
    target_dir.mkdir()
    (target_dir / "pyproject.toml").write_text(
        "\n".join(
            [
                "[project]",
                'name = "consumer-repo"',
                'version = "0.1.0"',
                "",
                "[tool.uv.sources]",
                '"deep-learning-core" = { index = "testpypi" }',
                "",
                "[[tool.uv.index]]",
                'name = "testpypi"',
                'url = "https://test.pypi.org/simple/"',
                "explicit = true",
                "",
            ]
        ),
        encoding="utf-8",
    )

    created_dir = create_experiment_scaffold(root_dir=str(target_dir))
    pyproject_text = (created_dir / "pyproject.toml").read_text(encoding="utf-8")

    assert '[tool.uv.sources]' in pyproject_text
    assert '"deep-learning-core" = { index = "testpypi" }' in pyproject_text
    assert '[[tool.uv.index]]' in pyproject_text
    assert 'url = "https://test.pypi.org/simple/"' in pyproject_text


def test_scaffold_allows_unrelated_existing_files(tmp_path: Path) -> None:
    """In-place init should add missing scaffold files without rejecting extras."""
    target_dir = tmp_path / "custom_test"
    target_dir.mkdir()
    (target_dir / "notes.txt").write_text("keep me\n", encoding="utf-8")

    created_dir = create_experiment_scaffold(root_dir=str(target_dir))

    assert created_dir == target_dir.resolve()
    assert (created_dir / "notes.txt").read_text(encoding="utf-8") == "keep me\n"
    assert (created_dir / "configs" / "base.yaml").exists()
