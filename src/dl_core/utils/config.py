"""File-relative experiment composition and shared configuration utilities."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .config_resolver import (
    Config,
    ConfigResolutionError as ConfigResolutionError,
    ensure_launchable as ensure_launchable,
    resolve_config as resolve_config,
    resolve_value as resolve_value,
    snapshot_config as snapshot_config,
)


class _Loader(yaml.SafeLoader):
    """Recognize plain scientific notation without changing quoted strings."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)


def load_yaml(path: str | Path) -> dict:
    """Read a YAML mapping using the same scalar rules for runs and sweeps."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as stream:
        config = yaml.load(stream, Loader=_Loader)
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def _merge(config: Config, values: dict, source: str) -> None:
    """Overlay one declaration, retaining the origins of untouched siblings."""
    def overlay(target: dict, layer: dict, prefix: str) -> None:
        for key, value in layer.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                if not isinstance(target.get(key), dict):
                    target[key] = {}
                config.sources[path] = {"source": source}
                overlay(target[key], value, path)
            else:
                target[key] = copy.deepcopy(value)
                config.mark_source(path, source)

    overlay(config, values, "")


def preset_definitions(
    path: str | Path | None = None, template_presets: dict | None = None
) -> Config:
    """Layer bundled, repository, experiment and template preset definitions."""
    files = [Path(__file__).parents[1] / "templates" / "presets.yaml"]
    if path:
        parents = Path(path).resolve().parents
        files.extend(parent / "presets.yaml" for parent in reversed(parents))
        for parent in parents:
            if (parent / "pyproject.toml").is_file() and (parent / "src").is_dir():
                files.append(parent / "configs" / "presets.yaml")
                break

    presets = Config()
    for file in dict.fromkeys(files):
        if file.is_file():
            _merge(presets, load_yaml(file), str(file))
    if template_presets:
        _merge(presets, template_presets, "template")
    return presets


def load_composed(path: str | Path, *, template_presets: dict | None = None) -> Config:
    """Compose declarations, leaving expressions intact until after overrides."""
    config = Config()
    stack: list[Path] = []

    def apply_file(file: Path) -> None:
        file = file.resolve()
        if file in stack:
            chain = " -> ".join(map(str, [*stack, file]))
            raise ValueError(f"Config inheritance cycle: {chain}")
        stack.append(file)
        values = load_yaml(file)
        bases = values.pop("extends", [])
        if isinstance(bases, str):
            bases = [bases]
        if not isinstance(bases, list) or not all(isinstance(b, str) for b in bases):
            raise ValueError(f"{file}: extends must be a file path or list of paths")
        for base in bases:
            apply_file(file.parent / base)

        selected = values.pop("presets", [])
        if isinstance(selected, str):
            selected = [selected]
        if not isinstance(selected, list) or not all(isinstance(p, str) for p in selected):
            raise ValueError(f"{file}: presets must be a list of preset names")
        if selected:
            presets = preset_definitions(file, template_presets)
            for name in selected:
                name = name.removeprefix("preset:")
                try:
                    settings = deep_get(presets, name)
                except KeyError as exc:
                    raise ValueError(f"{file}: unknown preset {name!r}") from exc
                if not isinstance(settings, dict):
                    raise ValueError(f"{file}: preset {name!r} must be a mapping")
                for key, value in settings.items():
                    origin = presets.sources[f"{name}.{key}"]["source"]
                    expanded = {}
                    deep_set(expanded, key, value)
                    _merge(config, expanded, f"{origin}#preset:{name}")

        _merge(config, values, str(file))
        stack.pop()

    apply_file(Path(path))
    return config


def load_config(path: str | Path) -> Config:
    """Load an experiment and resolve everything available before dispatch."""
    return resolve_config(load_composed(path))


def write_config_snapshot(
    config: dict, directory: str | Path, *, resolved: bool = False
) -> None:
    """Persist effective, redacted settings and source metadata in a run directory."""
    if resolved and getattr(config, "deferred", {}):
        raise ValueError("Cannot snapshot unresolved runtime dependencies as resolved")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = "resolved_config.yaml" if resolved else "launch_config.yaml"
    snapshot = snapshot_config(config)
    if resolved and getattr(config, "runtime_values", {}):
        snapshot.setdefault("runtime", {}).update(snapshot_config(config.runtime_values))
    (directory / name).write_text(
        yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8"
    )
    (directory / "config_sources.json").write_text(
        json.dumps(getattr(config, "sources", {}), indent=2), encoding="utf-8"
    )


def merge_configs(
    base: Dict[str, Any], override: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Recursively merge two config dicts. Values in override take precedence.
    """
    return deep_update(base, override)


def validate_config(config: Dict[str, Any], required_keys: Optional[list] = None) -> None:
    """
    Optionally validate that required keys exist in the config.
    """
    if required_keys:
        missing = [k for k in required_keys if k not in config]
        if missing:
            raise ValueError(f"Missing required config keys: {missing}")


def deep_get(config: dict, dotted_key: str) -> Any:
    """Get value from nested dict using dotted key notation."""
    cur = config
    parts = dotted_key.split(".")
    for part in parts:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                raise KeyError(f"List index {idx} out of range for key {dotted_key}")
        else:
            raise KeyError(f"Key {dotted_key} not found in config")
    return cur


def deep_set(config: dict, dotted_key: str, value: Any) -> None:
    """Set value in nested dict using dotted key notation."""
    cur = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        if part.isdigit():
            # Handle list indices
            idx = int(part)
            if isinstance(cur, list):
                while len(cur) <= idx:
                    cur.append({})
                if not isinstance(cur[idx], dict):
                    cur[idx] = {}
                cur = cur[idx]
            else:
                raise ValueError(f"Cannot index non-list with {part}")
        else:
            # Handle dict keys
            if part not in cur:
                cur[part] = {}
            elif not isinstance(cur[part], (dict, list)):
                cur[part] = {}
            cur = cur[part]

    final_key = parts[-1]
    if final_key.isdigit() and isinstance(cur, list):
        idx = int(final_key)
        while len(cur) <= idx:
            cur.append(None)
        cur[idx] = value
    else:
        # If both existing value and new value are dicts, merge them
        if (
            final_key in cur
            and isinstance(cur[final_key], dict)
            and isinstance(value, dict)
        ):
            cur[final_key] = deep_update(cur[final_key], value)
        else:
            cur[final_key] = value


def deep_update(base: dict, upd: dict | None) -> dict:
    """Deep merge two dictionaries."""
    # Handle None/empty base case
    if base is None:
        base = {}

    # Handle None/empty update case
    if upd is None:
        upd = {}

    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
