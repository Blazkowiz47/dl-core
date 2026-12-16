"""
Template merging and sweep processing.

This module handles:
- Merging user sweeps with templates
- Resolving preset references
- Loading user sweep files
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import List, Optional, Union

import yaml

from dl_core.utils.config import load_yaml
from ..config import deep_update
from ..config.config_utils import resolve_preset_references as resolve_preset_references
from .template_loader import SweepTemplate, TemplateError, load_template
from .template_validator import validate_sweep_config


def merge_sweep_with_template(
    sweep_config: dict,
    template: SweepTemplate,
    sweep_path: Optional[Union[str, Path]] = None,
) -> dict:
    """Compose a sweep while retaining the two ordered fixed parameter layers."""
    merged = deep_update(
        {
            "template_name": template.name,
            "base_config": template.base_config,
            "tracking": template.tracking,
            "preset_configs": template.preset_configs or {},
            **{
                key: template.template_data[key]
                for key in ("executor", "accelerator", "seeds", "parameter_constraints")
                if key in template.template_data
            },
        },
        sweep_config,
    )
    # Applying the layers separately preserves order even if one uses nested
    # mappings while the other uses a dotted key or preset alias.
    merged["_template_fixed"] = copy.deepcopy(template.fixed_params or {})
    user_grid = sweep_config.get("grid") or {}
    merged["grid"] = {
        key: copy.deepcopy(value)
        for key, value in (template.default_grid or {}).items()
        if not any(
            key == other or key.startswith(other + ".") or other.startswith(key + ".")
            for other in user_grid
        )
    }
    merged["grid"].update(copy.deepcopy(user_grid))
    if sweep_path:
        merged["sweep_file"] = str(sweep_path)
    return merged


def load_user_sweep(
    sweep_path: Union[str, Path], template_dirs: Optional[List[Union[str, Path]]] = None
) -> dict:
    """Load the sweep structure, leaving selections for per-run composition."""
    sweep_path = Path(sweep_path)
    try:
        sweep_config = load_yaml(sweep_path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise TemplateError(f"Cannot load sweep file {sweep_path}: {error}") from error
    if not isinstance(sweep_config, dict):
        raise TemplateError(f"Sweep configuration must be a dictionary: {sweep_path}")

    if "extends_template" in sweep_config:
        template = load_template(sweep_config["extends_template"], template_dirs, sweep_path)
        sweep_config = merge_sweep_with_template(sweep_config, template, sweep_path)
    if not sweep_config.get("base_config"):
        raise TemplateError(f"Missing base_config in {sweep_path}")
    sweep_config["sweep_file"] = str(sweep_path)
    sweep_config["base_config"] = str(
        (sweep_path.parent / sweep_config["base_config"]).resolve()
    )
    errors = validate_sweep_config(sweep_config)
    if errors:
        raise TemplateError(f"Invalid sweep configuration: {errors}")
    return sweep_config
