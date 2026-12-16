"""Tests for init extension discovery and scaffold application."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
from pytest import MonkeyPatch
import yaml

from dl_core.core import CALLBACK_REGISTRY
from dl_core.init_experiment import create_experiment_scaffold, main as init_main
from dl_core.init_extensions import (
    ENTRY_POINT_GROUP,
    InitExtension,
    ScaffoldContext,
    discover_init_extensions,
    resolve_enabled_extensions,
)


class FakeEntryPoint:
    """Small entry-point test double."""

    def __init__(self, name: str, target: object) -> None:
        self.name = name
        self.group = ENTRY_POINT_GROUP
        self.value = f"{name}_package:InitExtension"
        self._target = target

    def load(self) -> object:
        """Return the configured target."""
        return self._target


class FakeEntryPoints:
    """Entry-point selection container for tests."""

    def __init__(self, values: list[FakeEntryPoint]) -> None:
        self.values = values

    def select(self, *, group: str) -> list[FakeEntryPoint]:
        """Return the fake entry points for the requested group."""
        return [value for value in self.values if value.group == group]


class FakeWandbExtension(InitExtension):
    """Test init extension used to validate dynamic discovery."""

    name = "wandb"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Register a test W&B flag."""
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

    def is_enabled(
        self,
        args: argparse.Namespace,
        discovered_extensions: dict[str, InitExtension],
    ) -> bool:
        """Enable W&B when the test flag is present."""
        del discovered_extensions
        return self.selection_state(args) is True

    def apply(self, context: ScaffoldContext) -> None:
        """Write a small marker file into the scaffold."""
        context.set_file(
            Path("configs") / "wandb.yaml",
            "tracking:\n  backend: wandb\n",
        )
        context.append_readme_note("This scaffold includes test W&B wiring.")


def test_discover_init_extensions_returns_empty_without_entry_points(
    monkeypatch: MonkeyPatch,
) -> None:
    """Plain dl-core should not ship vendor-specific init extensions."""
    monkeypatch.setattr(
        "dl_core.init_extensions.entry_points",
        lambda: FakeEntryPoints([]),
    )

    discovered = discover_init_extensions(include_builtin=False)

    assert discovered == {}


def test_discover_init_extensions_loads_entry_points(
    monkeypatch: MonkeyPatch,
) -> None:
    """Installed entry points should be exposed through the discovery helper."""
    monkeypatch.setattr(
        "dl_core.init_extensions.entry_points",
        lambda: FakeEntryPoints([FakeEntryPoint("wandb", FakeWandbExtension)]),
    )

    discovered = discover_init_extensions(include_builtin=False)
    parser = argparse.ArgumentParser(add_help=False)
    for extension in discovered.values():
        extension.add_arguments(parser)

    args = parser.parse_args(["--with-wandb"])

    assert "wandb" in discovered
    assert resolve_enabled_extensions(args, discovered) == {"wandb"}


def test_broken_init_extension_does_not_break_help_or_leave_registrations(
    monkeypatch: MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A broken optional init package should not block dl-init help."""

    class PartialCallback:
        pass

    class BrokenEntryPoint(FakeEntryPoint):
        def load(self) -> object:
            CALLBACK_REGISTRY.register_class("partial_init_callback", PartialCallback)
            raise ImportError("missing optional SDK")

    monkeypatch.setattr(
        "dl_core.init_extensions.entry_points",
        lambda: FakeEntryPoints([BrokenEntryPoint("broken", None)]),
    )

    with pytest.raises(SystemExit) as exit_info:
        init_main(["--help"])

    assert exit_info.value.code == 0
    assert not CALLBACK_REGISTRY.is_registered("partial_init_callback")
    assert "Skipping init extension 'broken'" in caplog.text


def test_scaffold_applies_selected_init_extension(tmp_path: Path) -> None:
    """Selected init extensions should be able to add generated files."""
    target_dir = create_experiment_scaffold(
        "wandb-demo",
        root_dir=str(tmp_path),
        enabled_extensions={"wandb"},
        discovered_extensions={"wandb": FakeWandbExtension()},
    )

    assert (target_dir / "configs" / "wandb.yaml").exists()
    assert "test W&B wiring" in (target_dir / "README.md").read_text()


class NamedExtension(InitExtension):
    """Compose structured defaults with a project-owned config."""

    name = "example"

    def apply(self, context: ScaffoldContext) -> None:
        context.add_callback("audit", "observer", interval=5, enabled=True)
        context.set_tracking("example", project="demo")
        context.merge_config(
            "configs/presets.yaml",
            {"executors": {"remote": {"executor.name": "remote"}}, "seed": 42},
        )


@pytest.mark.parametrize(
    "base_yaml",
    [
        "seed: 42\n",
        "seed: 42\ncallbacks: {}\n",
        "seed: 42\ncallbacks:\n",
        "seed: 42\ncallbacks:\n    audit: {type: observer, interval: 2}\n",
        "{seed: 42, callbacks: {custom: {type: observer}}}",
    ],
)
def test_named_defaults_preserve_values_comments_and_order(tmp_path: Path, base_yaml: str) -> None:
    target = create_experiment_scaffold("demo", root_dir=str(tmp_path))
    base = target / "configs/base.yaml"
    sweep = target / "configs/base_sweep.yaml"
    presets = target / "configs/presets.yaml"
    base.write_text("# project note\n" + base_yaml)
    sweep.write_text("tracking: {backend: null, project: mine}  # important\n")
    presets.write_text("executors:\n    local: {executor.name: local}")
    initial = yaml.safe_load(base_yaml).get("callbacks") or {}
    first = None
    for _ in range(2):
        create_experiment_scaffold(
            root_dir=str(target),
            enabled_extensions={"example"},
            discovered_extensions={"example": NamedExtension()},
        )
        rendered = [path.read_text() for path in (base, sweep, presets)]
        if first is None:
            first = rendered
        assert rendered == first
    assert "# project note" in rendered[0]
    assert "# important" in rendered[1]
    callbacks = yaml.safe_load(rendered[0])["callbacks"]
    assert list(callbacks) == list(dict.fromkeys([*initial, "audit"]))
    assert callbacks["audit"] == {
        "type": "observer", "interval": 2 if "audit" in initial else 5, "enabled": True,
    }
    assert yaml.safe_load(rendered[1])["tracking"] == {"backend": "example", "project": "mine"}
    assert yaml.safe_load(rendered[2]) == {
        "executors": {"local": {"executor.name": "local"}, "remote": {"executor.name": "remote"}},
        "seed": 42,
    }


@pytest.mark.parametrize(
    ("file", "content", "message"),
    [
        ("base.yaml", "callbacks: {audit: {type: other}}", "Conflicting callback type"),
        ("base.yaml", "callbacks: [other]", "Expected a mapping"),
        ("base_sweep.yaml", "tracking: {backend: other}", "already configured"),
        ("base_sweep.yaml", "tracking: {}\ntracking: {}", "Duplicate keys"),
    ],
)
def test_structured_conflict_aborts_before_writes(
    tmp_path: Path, file: str, content: str, message: str
) -> None:
    target = create_experiment_scaffold("demo", root_dir=str(tmp_path))
    (target / "configs" / file).write_text(content)
    before = {path: path.read_bytes() for path in (target / "configs").iterdir()}
    with pytest.raises(ValueError, match=message):
        create_experiment_scaffold(
            root_dir=str(target),
            enabled_extensions={"example"},
            discovered_extensions={"example": NamedExtension()},
        )
    for path, data in before.items():
        assert path.read_bytes() == data


def test_extension_cannot_write_outside_scaffold(tmp_path: Path) -> None:
    """Reject writes outside the target before committing any generated files."""
    class EscapingExtension(InitExtension):
        def apply(self, context: ScaffoldContext) -> None:
            context.set_file("../unrelated.txt", "replacement")

    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("keep")
    with pytest.raises(ValueError, match="escapes project"):
        create_experiment_scaffold(
            "demo", root_dir=str(tmp_path),
            enabled_extensions={"bad"},
            discovered_extensions={"bad": EscapingExtension()},
        )
    assert unrelated.read_text() == "keep"
    assert not (tmp_path / "demo").exists()
