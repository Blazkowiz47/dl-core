"""Named component factories and the single-objective trainer steps."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from contextlib import nullcontext
from copy import deepcopy
from math import isfinite
from typing import Any

import torch

from dl_core.contracts import TensorInput

from .registry import (
    CRITERION_REGISTRY,
    METRIC_MANAGER_REGISTRY,
    MODEL_REGISTRY,
    OPTIMIZER_REGISTRY,
    SCHEDULER_REGISTRY,
)


def component_specs(
    config: Mapping[str, Any], section: str
) -> dict[str, tuple[str, dict[str, Any]]]:
    """Resolve instance keys to registry types and independent constructor options."""
    entries = config.get(section)
    if entries is None:
        return {}
    if not isinstance(entries, Mapping):
        raise TypeError(f"{section} must be a mapping")
    if section in {"optimizers", "schedulers"} and isinstance(entries.get("name"), str):
        # Older projects used a flat {name: adamw, lr: ...} configuration.
        entries = {entries["name"]: entries}

    specs = {}
    for name, entry in entries.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{section} instance names must be nonempty strings")
        if entry is not None and not isinstance(entry, Mapping):
            raise TypeError(f"{section}.{name} must be a mapping")
        options = deepcopy(dict(entry or {}))
        legacy_type = options.pop("name", name)
        kind = options.pop("type", legacy_type)
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError(f"{section}.{name}.type must be a nonempty string")
        specs[name] = kind, options
    return specs


def optimizer_groups(
    name: str,
    options: Mapping[str, Any],
    models: Collection[str],
    criterions: Collection[str],
) -> list[dict[str, Any]]:
    """Resolve parameter group membership without constructing any components."""
    path = f"optimizers.{name}"
    selectors = {k: options[k] for k in ("models", "criterions") if k in options}
    if "param_groups" in options:
        groups = options["param_groups"]
        if selectors:
            raise ValueError(f"{path} cannot combine param_groups and top-level owners")
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"{path}.param_groups must be a nonempty list")
    else:
        if not selectors:
            if name in models:
                selectors["models"] = [name]
            elif len(models) == 1:
                selectors["models"] = list(models)
            else:
                raise ValueError(f"Specify {path}.models to identify the parameter owner")
        groups = [selectors]

    resolved = []
    for index, group in enumerate(groups):
        location = f"{path}.param_groups[{index}]" if "param_groups" in options else path
        if not isinstance(group, Mapping) or "params" in group:
            raise ValueError(f"{location} must select named models or criterions")
        group = dict(group)
        for key, available in (("models", models), ("criterions", criterions)):
            names = group.setdefault(key, [])
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                raise ValueError(f"{location}.{key} must be a list of instance names")
            for owner in names:
                if owner not in available:
                    raise ValueError(f"{location}.{key} refers to unknown instance {owner!r}")
        if not group["models"] and not group["criterions"]:
            raise ValueError(f"{location} must select named models or criterions")
        resolved.append(group)
    return resolved


def scheduler_owner(
    name: str, options: Mapping[str, Any], optimizers: Collection[str]
) -> str:
    """Bind a scheduler to an explicit, matching, or sole optimizer."""
    owner = options.get("optimizer")
    if owner is None:
        if name in optimizers:
            return name
        if len(optimizers) == 1:
            return next(iter(optimizers))
        raise ValueError(f"Specify schedulers.{name}.optimizer to identify the owner")
    if not isinstance(owner, str) or owner not in optimizers:
        raise ValueError(f"schedulers.{name}.optimizer refers to unknown instance {owner!r}")
    return owner


class ComponentDefaults:
    """Default setup and computation shared by ordinary trainers."""

    def setup_model(self) -> None:
        """Construct each model under its configured instance key."""
        for name, (kind, options) in component_specs(self.config, "models").items():
            model = MODEL_REGISTRY.get(kind, options)
            model.instance_name = name
            self.models[name] = model

    def setup_criterion(self) -> None:
        """Construct each objective independently, even for repeated types."""
        for name, (kind, options) in component_specs(self.config, "criterions").items():
            criterion = CRITERION_REGISTRY.get(kind, options)
            criterion.instance_name = name
            self.criterions[name] = criterion

    def setup_optimizer(self) -> None:
        """Bind disjoint trainable parameters to their configured optimizers."""
        owners: dict[torch.nn.Parameter, str] = {}
        for name, (kind, options) in component_specs(self.config, "optimizers").items():
            groups = optimizer_groups(name, options, self.models, self.criterions)
            for index, group in enumerate(groups):
                owner = f"optimizers.{name}.param_groups[{index}]"
                modules = [self.models[key] for key in group.pop("models")]
                modules.extend(self.criterions[key] for key in group.pop("criterions"))
                params = [p for module in modules for p in module.parameters() if p.requires_grad]
                if not params:
                    raise ValueError(f"Optimizer {name!r} group {index} has no trainable parameters")
                for parameter in params:
                    if parameter in owners:
                        raise ValueError(f"Shared parameter in {owners[parameter]} and {owner}")
                    owners[parameter] = owner
                group["params"] = params
            explicit_groups = "param_groups" in options
            for key in (
                "models", "criterions", "param_groups", "gradient_accumulation_steps",
                "max_grad_norm",
            ):
                options.pop(key, None)
            self.optimizers[name] = OPTIMIZER_REGISTRY.get(
                kind, groups if explicit_groups else groups[0]["params"], **options
            )

    def setup_scheduler(self) -> None:
        """Construct schedulers without forwarding lifecycle options to PyTorch."""
        self.scheduler_owners: dict[str, str] = {}
        for name, (kind, options) in component_specs(self.config, "schedulers").items():
            owner = scheduler_owner(name, options, self.optimizers)
            for key in ("optimizer", "interval", "monitor", "monitor_options"):
                options.pop(key, None)
            self.schedulers[name] = SCHEDULER_REGISTRY.get(
                kind, self.optimizers[owner], **options
            )
            self.scheduler_owners[name] = owner

    def setup_metrics(self) -> None:
        """Construct managers with their own options and trainer context."""
        specs = component_specs(self.config, "metric_managers")
        for name, (kind, options) in specs.items():
            manager = METRIC_MANAGER_REGISTRY.get(kind, options, self.accelerator, self)
            manager.instance_name = name
            self.metric_managers[name] = manager

    def forward_step(self, batch_data: dict[str, Any]) -> dict[str, Any]:
        """Route one model and objective through their declared input keys."""
        if len(self.models) != 1 or len(self.criterions) != 1:
            raise ValueError(
                "Default forward_step requires exactly one model and one criterion. "
                "Override forward_step to route models and compose losses explicitly."
            )
        model_name, model = next(iter(self.models.items()))
        model_module = getattr(model, "module", model)
        if isinstance(getattr(model_module, "inputs", None), TensorInput):
            raise ValueError(f"Override forward_step to select the tensor for models.{model_name}")
        name, criterion = next(iter(self.criterions.items()))
        module = getattr(criterion, "module", criterion)
        fields = getattr(module, "inputs", None)
        if isinstance(fields, TensorInput):
            raise ValueError(f"Override forward_step to select the tensor for criterions.{name}")
        predictions = model(batch_data)
        if not isinstance(predictions, dict):
            raise TypeError("Default forward_step requires dictionary model outputs")
        inputs = {}
        for key in fields if fields is not None else ("logits", "label"):
            if (key in predictions) == (key in batch_data):
                raise ValueError(
                    f"Override forward_step to route criterions.{name}.{key}: "
                    "expected exactly one source in the batch or model outputs"
                )
            inputs[key] = predictions[key] if key in predictions else batch_data[key]
        self._loss_weights = {}
        if hasattr(module, "normalization_weight"):
            weight = float(module.normalization_weight(inputs))
            if not isfinite(weight) or weight <= 0:
                raise ValueError(
                    f"criterions.{name} has no positive finite loss denominator. "
                    "Override forward_step to handle batches with no valid targets."
                )
            self._loss_weights = {"loss": weight, f"{name}_loss": weight}
        if fields is None:
            losses = criterion(inputs["logits"], inputs["label"])
        else:
            losses = criterion(inputs)
        loss = losses.get("loss") if isinstance(losses, dict) else None
        if not torch.is_tensor(loss) or loss.ndim != 0:
            raise ValueError(f"criterions.{name} must return a dictionary with a scalar tensor 'loss'")
        if predictions.keys() & losses.keys():
            raise ValueError("Override forward_step to resolve duplicate model and criterion outputs")
        outputs = {**predictions, **losses}
        outputs.setdefault(f"{name}_loss", loss)
        return outputs

    def _step_outputs(
        self, split: str, batch_data: dict[str, Any], outputs: dict[str, Any]
    ) -> dict[str, Any]:
        """Preserve direct step calls while leaving managed dispatch to the loop."""
        if not isinstance(outputs, dict):
            raise TypeError(f"{split}_step must return a dictionary")
        if not getattr(self, "_dispatch_in_loop", False):
            self._dispatch_metrics(split, batch_data, outputs)
        return outputs

    def train_step(self, batch_data: dict[str, Any], batch_idx: int) -> dict[str, Any]:
        """Compute one objective and request an update for its sole optimizer."""
        if len(self.optimizers) != 1:
            raise ValueError(
                "Default train_step requires exactly one optimizer. "
                "Override train_step to route optimizer updates explicitly."
            )
        name = next(iter(self.optimizers))
        with self.optimization_context(name):
            self._loss_weights = {}
            # A rank with no valid targets must stop its peers before DDP backward.
            agreement = nullcontext()
            if self.accelerator.use_distributed:
                synchronize = getattr(self, "_synchronize_cycle_errors", self._synchronize_eval_errors)
                agreement = synchronize("forward_step")
            with agreement:
                outputs = self.forward_step(batch_data)
                loss = outputs.get("loss") if isinstance(outputs, dict) else None
                if not torch.is_tensor(loss) or loss.ndim != 0:
                    raise ValueError("forward_step must return a dictionary with a scalar tensor 'loss'")
            self.backward(loss, weight=self._loss_weights.get("loss"))
        self.optimizer_step(name)
        return self._step_outputs("train", batch_data, outputs)

    def validation_step(self, batch_data: dict[str, Any]) -> dict[str, Any]:
        """Reuse the forward path for validation."""
        return self._step_outputs("validation", batch_data, self.forward_step(batch_data))

    def test_step(self, batch_data: dict[str, Any]) -> dict[str, Any]:
        """Reuse the forward path for testing."""
        return self._step_outputs("test", batch_data, self.forward_step(batch_data))
