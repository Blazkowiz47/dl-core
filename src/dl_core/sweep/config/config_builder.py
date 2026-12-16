"""
Configuration builder class.

Main class for building run configurations from sweep specifications.
Handles grid expansion, preset resolution, constraint validation, and config generation.
"""

from __future__ import annotations

import copy
import itertools
import json
import re
import yaml
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from dl_core.utils.config import (
    Config,
    preset_definitions,
    resolve_config,
    resolve_value,
    snapshot_config,
)
from .config_utils import (
    deep_get,
    deep_set,
    resolve_conditional_values,
    resolve_preset_references,
)


class ConfigBuilder:
    """
    Builds run configurations from sweep specifications.

    This class handles:
    - Parameter grid expansion
    - Preset resolution
    - Constraint validation
    - Run name generation
    - Config saving

    Example:
        >>> builder = ConfigBuilder(sweep_config)
        >>> run_configs = builder.generate_run_configs(base_config)
        >>> prepared = builder.prepare_configs(run_configs)
        >>> config_paths = builder.save_configs(prepared, output_dir)
    """

    def __init__(
        self,
        sweep_config: Dict[str, Any],
        template_presets: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Build a sweep from raw declarations and the shared preset catalog."""
        self.sweep_config = sweep_config
        self.template_presets = template_presets or sweep_config.get("preset_configs")
        self.full_presets = preset_definitions(
            sweep_config.get("sweep_file"), self.template_presets
        )
        self.grid = sweep_config.get("grid") or {}
        self.grid_paths = tuple(self.grid)
        self.fixed_params = sweep_config.get("fixed") or {}
        self.constraints = sweep_config.get("parameter_constraints") or []
        self.tracking_config = sweep_config.get("tracking") or {}

    def generate_run_configs(
        self,
        base_config: Dict[str, Any],
        seeds: Optional[List[int]] = None,
        *,
        preflight: Optional[Callable[[dict], Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Compose each run before resolving expressions and report all invalid rows."""
        if seeds is None:
            seeds = self.sweep_config.get("seeds", [base_config.get("seed", 42)])

        defaults = copy.deepcopy(base_config)
        if not isinstance(defaults, Config):
            defaults = Config(defaults)
        self._apply_parameters(
            defaults, self.sweep_config.get("_template_fixed", {}), "template.fixed"
        )
        self._apply_parameters(defaults, self.fixed_params, "fixed")
        for component in ("accelerator", "executor"):
            if component in self.sweep_config:
                self._apply_parameters(
                    defaults, {component: self.sweep_config[component]}, "sweep"
                )
        grid = resolve_conditional_values(self.grid, defaults)
        all_configs = []
        errors: dict[str, list[int]] = {}
        choices = [value if isinstance(value, list) else [value] for value in grid.values()]
        grid_paths: dict[str, None] = {}
        for index, selection in enumerate(itertools.product(*choices, seeds)):
            try:
                run = copy.deepcopy(defaults)
                combo, seed = dict(zip(grid, selection[:-1])), selection[-1]
                axes = self._apply_parameters(run, combo, "grid")
                grid_paths.update(dict.fromkeys(axes))
                keep, assignments = self._validate_constraints(run, self.constraints)
                if not keep:
                    continue
                for assignment in assignments:
                    self._apply_parameters(run, assignment, "parameter_constraints.then")
                self._apply_parameters(run, {"seed": seed}, "seeds")
                self._apply_parameters(
                    run, self.sweep_config.get("_cli_overrides", {}), "CLI"
                )
                template = self.tracking_config.get("run_name_template")
                if template:
                    self._apply_parameters(
                        run, {"runtime.name": self._name_expression(template, seed)},
                        "tracking.run_name_template",
                    )

                resolved = resolve_config(run)
                if type(resolved["seed"]) is not int:
                    raise ValueError("Sweep seed must resolve to an integer")
                for path in resolved.deferred:
                    if any(path == key or path.startswith(key + ".") for key in axes):
                        raise ValueError(f"Sweep grid value {path} must be available before dispatch")
                if preflight is not None:
                    preflight(resolved)
                all_configs.append(resolved)
            except (ValueError, KeyError, TypeError) as error:
                errors.setdefault(str(error), []).append(index)

        if errors:
            raise ValueError("\n".join(
                f"Grid indices {indices}: {message}" for message, indices in errors.items()
            ))
        self.grid_paths = tuple(grid_paths)
        return all_configs

    def save_configs(
        self,
        prepared_configs: List[Tuple[int, Dict[str, Any], str]],
        output_dir: Path,
    ) -> List[Tuple[int, Dict[str, Any], Path]]:
        """
        Save prepared run configs without changing their names or indices.

        Args:
            prepared_configs: Indexed configs from prepare_configs
            output_dir: Directory to save config files

        Returns:
            List of tuples (run_index, run_config, config_path)
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        config_paths = []

        for run_index, run_config, run_name in prepared_configs:
            if not run_name.strip() or any(c in run_name for c in "/\\\x00\r\n"):
                raise ValueError("Sweep run name must be a single non-empty filename")
            config_file = f"{run_name}.yaml"
            config_path = output_dir / config_file

            with open(config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(snapshot_config(run_config), f, sort_keys=False)
            with config_path.with_suffix(".sources.json").open("w", encoding="utf-8") as stream:
                json.dump(getattr(run_config, "sources", {}), stream, indent=2)

            config_paths.append((run_index, run_config, config_path))

        return config_paths

    def prepare_configs(
        self,
        run_configs: List[Dict[str, Any]],
    ) -> List[Tuple[int, Dict[str, Any], str]]:
        """Attach runtime names to expanded configs without saving them."""
        run_name_template = self.tracking_config.get("run_name_template")
        prepared_configs = []
        seen_names: Dict[str, int] = {}
        errors: dict[str, list[int]] = {}

        for idx, run_config in enumerate(run_configs):
            prepared_config = copy.deepcopy(run_config)
            run_index = prepared_config.get("_sweep_run_index", idx)
            sources = getattr(prepared_config, "sources", {})

            try:
                if sources.get("runtime.name", {}).get("source") == "tracking.run_name_template":
                    value = prepared_config["runtime"]["name"]
                    if value is None or isinstance(value, (dict, list)):
                        raise ValueError("Sweep run name must resolve to a scalar")
                    run_name = str(value)
                elif run_name_template:
                    run_name = self._generate_run_name_from_template(
                        prepared_config, run_name_template
                    )
                else:
                    run_name = self._generate_run_name_from_grid(
                        snapshot_config(prepared_config), run_index
                    )
                run_name = run_name.strip()
                if "[REDACTED]" in run_name:
                    raise ValueError("Sweep run names cannot reference secrets")
                if not run_name.strip() or any(c in run_name for c in "/\\\x00\r\n"):
                    raise ValueError("Sweep run name must be a single non-empty filename")
            except (ValueError, TypeError) as error:
                errors.setdefault(str(error), []).append(run_index)
                continue
            if run_name in seen_names:
                errors.setdefault(
                    f"Duplicate sweep run name '{run_name}'", [seen_names[run_name]]
                ).append(run_index)
                continue
            seen_names[run_name] = run_index

            runtime_config = prepared_config.setdefault("runtime", {})
            runtime_config["name"] = run_name
            if not run_name_template:
                sources["runtime.name"] = {
                    "source": "sweep",
                    "dependencies": [*self.grid_paths, "seed"],
                    "status": "RESOLVED",
                }

            tracking_config = prepared_config.get("tracking")
            if isinstance(tracking_config, dict):
                tracking_config["run_name"] = run_name
                sources["tracking.run_name"] = {
                    "source": "sweep", "dependencies": ["runtime.name"], "status": "RESOLVED"
                }

            prepared_configs.append((run_index, prepared_config, run_name))

        if errors:
            raise ValueError("\n".join(
                f"Grid indices {indices}: {message}" for message, indices in errors.items()
            ))
        return prepared_configs

    def _validate_constraints(
        self, config: dict, constraints: list[dict]
    ) -> tuple[bool, list[dict]]:
        """Evaluate just the referenced fields before applying matched assignments."""
        def matches(pattern: dict) -> bool:
            for key, expected in pattern.items():
                if not key.startswith("runtime."):
                    try:
                        deep_get(config, key)
                    except KeyError:
                        return False
                actual = resolve_value(config, "${" + key + "}")
                if actual != resolve_value(config, expected):
                    return False
            return True

        assignments = []
        for constraint in constraints:
            if "if" in constraint and "then" in constraint:
                if matches(constraint["if"]):
                    assignments.append(constraint["then"])
            elif "allow_only" in constraint:
                if not any(matches(pattern) for pattern in constraint["allow_only"]):
                    return False, []
            elif "skip_if" in constraint:
                if matches(constraint["skip_if"]):
                    return False, []
            else:
                raise ValueError("Expected if/then, allow_only or skip_if in parameter_constraints")
        return True, assignments

    def _apply_parameters(
        self, config: Config, parameters: dict, source: str
    ) -> list[str]:
        """Apply dotted or nested parameters and retain the source of each leaf."""
        paths = []
        for key, value in resolve_preset_references(parameters, self.full_presets).items():
            original = parameters[key]
            parts = key.split(".")
            if "*" in parts:
                index = parts.index("*")
                parent = deep_get(config, ".".join(parts[:index])) if index else config
                if not isinstance(parent, dict) or not parent:
                    raise ValueError(f"Wildcard in {key} requires a non-empty mapping")
                expanded = {
                    ".".join([*parts[:index], name, *parts[index + 1:]]): original
                    for name in parent
                }
                paths.extend(self._apply_parameters(config, expanded, source))
                continue
            preset = isinstance(original, str) and original.startswith("preset:")
            if isinstance(value, dict) and value:
                # A selected preset can assign multiple fields at the root.
                if preset:
                    name = original.removeprefix("preset:")
                    for field, setting in value.items():
                        info = self.full_presets.sources.get(f"{name}.{field}", {})
                        location = info.get("source", source)
                        paths.extend(self._apply_parameters(
                            config, {field: setting}, f"{location}#{original}"
                        ))
                else:
                    if not any("." in str(k) for k in value):
                        value = {f"{key}.{k}": v for k, v in value.items()}
                    paths.extend(self._apply_parameters(config, value, source))
                continue
            if value == {}:
                try:
                    if isinstance(deep_get(config, key), dict):
                        continue
                except KeyError:
                    pass
            deep_set(config, key, value)
            config.mark_source(key, f"{source}#{original}" if preset else source)
            paths.append(key)
        return paths

    @staticmethod
    def _name_expression(template: str, seed: Any) -> str:
        """Translate legacy {path} placeholders and include the seed once."""
        template = re.sub(r"(?<!\$)\{([^{}]+)\}", r"${\1}", template)
        if not re.search(r"\$\{\s*seed\s*\}", template) and seed is not None:
            template += "_seed_${seed}"
        return template

    def _generate_run_name_from_template(
        self, config: Dict[str, Any], template: str
    ) -> str:
        """Interpolate static values, accepting the previous {path} syntax too."""
        value = resolve_value(config, self._name_expression(template, config.get("seed")))
        if isinstance(value, (dict, list)) or value is None:
            raise ValueError("Sweep run name must resolve to a scalar")
        return str(value)

    def _generate_run_name_from_grid(
        self, config: Dict[str, Any], run_index: int
    ) -> str:
        """Generate run name from grid parameters (fallback)."""
        if not self.grid:
            if not self.sweep_config.get("_legacy_run_names"):
                seed = config.get("seed")
                if seed is not None:
                    return f"run_{run_index:03d}_seed_{seed}"
            return f"run_{run_index:03d}"

        parts = []
        for param_path in self.grid_paths:
            try:
                value = deep_get(config, param_path)
                param_name = param_path.split(".")[-1]
                if isinstance(value, float):
                    value_text = (
                        f"{value:.1e}"
                        if self.sweep_config.get("_legacy_run_names")
                        else repr(value)
                    )
                    parts.append(f"{param_name}_{value_text}")
                else:
                    parts.append(f"{param_name}_{value}")
            except (KeyError, IndexError, TypeError, ValueError):
                continue

        # Add seed
        seed = config.get("seed")
        if seed is not None:
            parts.append(f"seed_{seed}")

        return "_".join(parts) if parts else f"run_{run_index:03d}"
