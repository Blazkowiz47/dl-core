"""Offline tests for the local dispatch and worker configuration boundary."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from dl_core import worker
from dl_core.core import Trainer
from dl_core.executors.local import LocalExecutor
from dl_core.recovery.store import RecoveryStore
from dl_core.utils.artifact_manager import ArtifactManager, load_launch_config
from dl_core.utils.config import Config, resolve_config, write_config_snapshot


def test_single_dispatch_preserves_source_and_freezes_worker_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        "variables: {devices: [0, 1], epochs: 3}\n"
        "accelerator: {type: multi_gpu, devices: '${variables.devices}'}\n"
        "trainer:\n  primary:\n    type: standard\n"
        "    iterations: ${variables.epochs * runtime.steps_per_epoch}\n"
        "models: {model: {width: '${variables.epochs * 4}'}}\n"
    )
    source = tmp_path / "child.yaml"
    declaration = (
        "extends: base.yaml\nruntime:\n  name: child\n"
        f"  output_dir: {tmp_path}/${{runtime.name}}\n"
    )
    source.write_text(declaration)
    executor = LocalExecutor({}, "experiment", "single", dry_run=True)
    commands: list[list[str]] = []

    def prepare(index: int, path: Path) -> dict[str, Any]:
        command, metadata = executor._prepare_run(index, path)
        commands.append(command)
        return {**metadata, "success": True}

    monkeypatch.setattr(executor, "execute_run", prepare)
    assert executor.run(str(source), run_name="custom")
    assert source.read_text() == declaration
    directory = tmp_path / "custom" / "runs" / "custom"
    launch = directory / "launch_config.yaml"
    assert yaml.safe_load((directory / "config.yaml").read_text()) == yaml.safe_load(declaration)
    assert not (directory / "resolved_config.yaml").exists()
    command, = commands
    assert command[command.index("-c") + 1] == str(launch)
    assert "--nproc_per_node=2" in command

    # The project can change after dispatch without changing the worker inputs.
    base.write_text("variables: {epochs: 9}\n")
    source.write_text("extends: missing.yaml\n")
    captured: list[tuple[str, Config]] = []
    projects: list[str] = []

    def make_trainer(name: str, config: Config) -> SimpleNamespace:
        captured.append((name, config))
        return SimpleNamespace(
            artifact_manager=SimpleNamespace(get_logs_dir=lambda: tmp_path),
            run=lambda: None,
        )

    monkeypatch.setattr(sys, "argv", command[command.index("dl_core.worker"):])
    monkeypatch.setattr(worker, "load_builtin_components", lambda: None)
    monkeypatch.setattr(worker, "load_local_components", projects.append)
    monkeypatch.setattr(worker, "setup_logging", lambda *args: None)
    monkeypatch.setattr(worker, "_configure_torch_sharing_strategy", lambda logger: None)
    monkeypatch.setattr(worker, "_install_signal_handlers", lambda logger, trainer: None)
    monkeypatch.setattr(worker.TRAINER_REGISTRY, "get", make_trainer)
    assert worker.main() == 0
    assert projects == [str(source)]
    (kind, config), = captured
    assert kind == "standard"
    assert config["models"]["model"]["width"] == 12
    assert config["runtime"]["name"] == config["tracking"]["run_name"] == "custom"
    assert "trainer.primary.iterations" in config.deferred
    assert config.sources["models.model.width"]["source"] == str(base)
    assert config.sources["models.model.width"]["dependencies"] == ["variables.epochs"]

    frozen = launch.read_bytes()
    resolved = resolve_config(config, {"steps_per_epoch": 5}, final=True)
    manager = ArtifactManager("custom", run_dir=directory)
    manager.save_config(resolved)
    write_config_snapshot(resolved, directory, resolved=True)
    effective = yaml.safe_load((directory / "resolved_config.yaml").read_text())
    assert effective["trainer"]["primary"]["iterations"] == 15
    assert effective["runtime"]["steps_per_epoch"] == 5
    assert "_config_path" not in effective
    assert launch.read_bytes() == frozen
    assert yaml.safe_load((directory / "config.yaml").read_text()) == yaml.safe_load(declaration)


def test_launch_name_is_bound_before_dependent_references(tmp_path: Path) -> None:
    source = tmp_path / "child.yaml"
    source.write_text(
        "runtime:\n  output_dir: artifacts/${runtime.name}\n"
        "variables: {suffix: blue, value: sensitive-value}\n"
        "tracking: {api_key: '${variables.value}'}\n"
    )
    config = load_launch_config(source, run_name="demo-${variables.suffix}")
    assert config["runtime"]["output_dir"] == "artifacts/demo-blue"
    assert config.sources["runtime.name"]["dependencies"] == ["variables.suffix"]
    with pytest.raises(ValueError, match="secret"):
        load_launch_config(source, run_name="${tracking.api_key}")
    with pytest.raises(ValueError, match="secret"):
        load_launch_config(source, run_name="demo-${variables.value}")


@pytest.mark.parametrize("old_layout", [False, True])
@pytest.mark.parametrize("checkpoint", ["legacy", "latest", "previous"])
def test_local_resume_reuses_original_static_inputs(
    tmp_path: Path, checkpoint: str, old_layout: bool,
) -> None:
    source = tmp_path / "child.yaml"
    source.write_text(
        f"runtime: {{output_dir: {tmp_path}}}\n"
        "accelerator: {type: multi_gpu, devices: [0, 1]}\nseed: 5\n"
    )
    executor = LocalExecutor({}, "experiment", "run", dry_run=True)
    _, metadata = executor._prepare_run(0, source)
    directory = Path(metadata["artifact_dir"])
    if old_layout:
        old = tmp_path / "experiment" / "child"
        old.parent.mkdir()
        directory = directory.rename(old)
    checkpoint_dir = directory / "final" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    if checkpoint == "legacy":
        (checkpoint_dir / "latest.pth").touch()
    else:
        store = RecoveryStore(
            checkpoint_dir, run_id="child", attempt_id="one", config_fingerprint="abc"
        )
        store.save(10, {}, {})
        if checkpoint == "previous":
            store.save(11, {}, {})
            (checkpoint_dir / "latest.json").unlink()
            assert store.load_latest()[2]["iteration"] == 10
    source.write_text(f"runtime: {{output_dir: {tmp_path}}}\nseed: 9\n")
    command, metadata = executor._prepare_run(0, source)
    assert Path(metadata["artifact_dir"]) == directory
    assert "--nproc_per_node=2" in command
    assert load_launch_config(directory / "launch_config.yaml")["seed"] == 5
    assert yaml.safe_load((directory / "config.yaml").read_text())["seed"] == 5


@pytest.mark.parametrize("credential", [
    "tracking: {api_key: very-sensitive-value}",
    "variables: {value: very-sensitive-value}\ntracking: {api_key: '${variables.value}'}",
])
def test_dry_run_redacts_credentials_and_real_dispatch_refuses_them(
    tmp_path: Path, credential: str,
) -> None:
    source = tmp_path / "sensitive.yaml"
    source.write_text(
        f"runtime: {{output_dir: {tmp_path}}}\n"
        f"{credential}\n"
        "alias: ${tracking.api_key}\n"
    )
    executor = LocalExecutor({}, "experiment", "run", dry_run=True)
    _, metadata = executor._prepare_run(0, source)
    directory = Path(metadata["artifact_dir"])
    for artifact in directory.iterdir():
        assert "very-sensitive-value" not in artifact.read_text()
    assert yaml.safe_load((directory / "launch_config.yaml").read_text())["alias"] == "[REDACTED]"
    executor.dry_run = False
    with pytest.raises(ValueError, match="credentials"):
        executor._prepare_run(0, source)


def test_sweep_source_sidecar_reaches_artifact_root(tmp_path: Path) -> None:
    path = tmp_path / "one.yaml"
    path.write_text(f"runtime: {{output_dir: {tmp_path}}}\nseed: 123\n")
    path.with_suffix(".sources.json").write_text(json.dumps({"seed": {"source": "grid"}}))
    executor = LocalExecutor({"sweep_file": str(tmp_path / "sweep.yaml")}, "demo", "s1")
    _, metadata = executor._prepare_run(0, path)
    directory = Path(metadata["artifact_dir"])
    config = load_launch_config(directory / "launch_config.yaml")
    assert config.sources["seed"]["source"] == "grid"
    assert config["sweep_file"] == str(tmp_path / "sweep.yaml")
    assert "sweep_file" not in yaml.safe_load(path.read_text())


def test_replaying_a_snapshot_preserves_input_bytes(tmp_path: Path) -> None:
    source = tmp_path / "child.yaml"
    source.write_text(f"runtime: {{output_dir: {tmp_path}}}\n")
    executor = LocalExecutor({}, "experiment", "run", dry_run=True)
    _, metadata = executor._prepare_run(0, source)
    launch = Path(metadata["artifact_dir"]) / "launch_config.yaml"
    declaration = "# replay this launch\n" + launch.read_text()
    launch.write_text(declaration)
    executor._prepare_run(0, launch)
    assert launch.read_text() == declaration


def test_distributed_launch_assigns_one_fresh_attempt_outside_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "job.yaml"
    source.write_text(
        f"runtime: {{output_dir: {tmp_path}}}\n"
        "accelerator: {type: multi_gpu, devices: [0, 1]}\n"
    )
    executor = LocalExecutor({}, "demo", "single")
    environments: list[dict[str, str]] = []

    def capture(command: list[str], *, env: dict[str, str], **kwargs: Any) -> None:
        assert "torch.distributed.run" in command
        environments.append(env)
        raise OSError("stopped before spawning")

    monkeypatch.setattr("dl_core.executors.local_supervisor.subprocess.Popen", capture)
    monkeypatch.delenv("DL_CORE_ATTEMPT_ID", raising=False)
    monkeypatch.delenv("DL_CORE_AUTO_ATTEMPT_ID", raising=False)
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "reused")
    result = executor.execute_run(0, source)
    assert result["error_message"] == "stopped before spawning"
    launch = Path(result["artifact_dir"]) / "launch_config.yaml"
    frozen = launch.read_bytes()
    executor.execute_run(0, launch)
    first, second = environments
    assert first["DL_CORE_ATTEMPT_ID"] != second["DL_CORE_ATTEMPT_ID"]
    assert first["DL_CORE_ATTEMPT_ID"] == first["DL_CORE_AUTO_ATTEMPT_ID"]
    assert "DL_CORE_ATTEMPT_ID" not in os.environ
    assert "attempt_id" not in yaml.safe_load(frozen)["runtime"]
    monkeypatch.setenv("DL_CORE_ATTEMPT_ID", "explicit")
    executor.execute_run(0, launch)
    assert environments[-1]["DL_CORE_ATTEMPT_ID"] == "explicit"
    assert "DL_CORE_AUTO_ATTEMPT_ID" not in environments[-1]
    assert launch.read_bytes() == frozen


def test_elastic_restarts_distinguish_generated_attempts_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = {"runtime": {"output_dir": str(tmp_path)}}
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("DL_CORE_ATTEMPT_ID", "generated")
    monkeypatch.setenv("DL_CORE_AUTO_ATTEMPT_ID", "generated")
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    assert Trainer(config).execution.attempt_id == "generated"
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "1")
    for rank in ("0", "1"):
        monkeypatch.setenv("RANK", rank)
        assert Trainer(config).execution.attempt_id == "generated-restart-1"
    monkeypatch.setenv("DL_CORE_ATTEMPT_ID", "explicit")
    assert Trainer(config).execution.attempt_id == "explicit"
    config["runtime"]["attempt_id"] = "configured"
    assert Trainer(config).execution.attempt_id == "configured"
