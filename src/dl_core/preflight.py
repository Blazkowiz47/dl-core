"""Static checks for an ordinary training run, shared by single runs and sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.optim.lr_scheduler import ReduceLROnPlateau

from dl_core.contracts import (
    Field, TensorInput, TensorSpec, ValueSpec, batch_contract, resolve_contract,
)
from dl_core.core import BaseWrapper, RLTrainer
from dl_core.core.base_callback import MONITOR_FIELDS
from dl_core.core.base_trainer import BaseTrainer
from dl_core.core.components import (
    ComponentDefaults, component_specs, optimizer_groups, scheduler_owner,
)
from dl_core.core.optimization import validation_scheduler_monitor
from dl_core.core.registry import (
    ACCELERATOR_REGISTRY,
    AUGMENTATION_REGISTRY,
    CALLBACK_REGISTRY,
    CRITERION_REGISTRY,
    DATASET_REGISTRY,
    METRIC_MANAGER_REGISTRY,
    MODEL_REGISTRY,
    OPTIMIZER_REGISTRY,
    SAMPLER_REGISTRY,
    SCHEDULER_REGISTRY,
    TRAINER_REGISTRY,
)
from dl_core.core.training_budget import TrainingBudget
from dl_core.execution import ScheduleManager
from dl_core.execution.monitoring import MetricMonitor, resolve_metric_key


_REGISTRIES = {
    "models": MODEL_REGISTRY,
    "criterions": CRITERION_REGISTRY,
    "optimizers": OPTIMIZER_REGISTRY,
    "schedulers": SCHEDULER_REGISTRY,
    "metric_managers": METRIC_MANAGER_REGISTRY,
    "callbacks": CALLBACK_REGISTRY,
}


def trainer_spec(config: dict) -> tuple[str, str, dict]:
    """Return the trainer instance, registered type and its own options."""
    trainers = component_specs(config, "trainer")
    if len(trainers) > 1:
        raise ValueError("Configure exactly one named trainer")
    name, (kind, settings) = next(iter(trainers.items()), ("standard", ("standard", {})))
    return name, kind, settings


def _check_field(route: str, source: Field, target: Field) -> None:
    """Reject contradictory metadata, leaving symbolic sizes for live calls."""
    if source is None or target is None:
        return
    if isinstance(source, TensorSpec) and isinstance(target, TensorSpec):
        if source.dtype and target.dtype and source.dtype != target.dtype:
            raise ValueError(f"{route}: dtype {source.dtype} conflicts with {target.dtype}")
        left = source.rank if source.shape is None else len(source.shape)
        right = target.rank if target.shape is None else len(target.shape)
        if left is not None and right is not None and left != right:
            raise ValueError(f"{route}: rank {left} conflicts with {right}")
        for index, (a, b) in enumerate(zip(source.shape or (), target.shape or ())):
            if isinstance(a, int) and isinstance(b, int) and a != b:
                raise ValueError(f"{route}: dimension {index} conflicts ({a} vs {b})")
    elif isinstance(source, ValueSpec) and isinstance(target, ValueSpec):
        if source.value_type and target.value_type and not issubclass(
            source.value_type, target.value_type
        ):
            raise ValueError(f"{route}: incompatible value types")
    if (
        source.min_value is not None and target.max_value is not None
        and source.min_value > target.max_value
    ) or (
        source.max_value is not None and target.min_value is not None
        and source.max_value < target.min_value
    ):
        raise ValueError(f"{route}: disjoint value bounds")


def _check_default_route(
    specs: dict, declarations: dict, config: dict, deferred: list[str]
) -> None:
    """Check only connections made by ComponentDefaults.forward_step."""
    if len(specs["models"]) != 1 or len(specs["criterions"]) != 1:
        raise ValueError(
            "Default forward_step requires exactly one model and one criterion. "
            "Override forward_step to route models and compose losses explicitly."
        )
    model, (_, options) = next(iter(specs["models"].items()))
    criterion, (kind, params) = next(iter(specs["criterions"].items()))
    model_path, criterion_path = f"models.{model}", f"criterions.{criterion}"
    batch = declarations["dataset"]
    inputs, predictions = declarations[model_path]
    required, losses = declarations[criterion_path]
    if isinstance(inputs, TensorInput) or isinstance(required, TensorInput):
        raise ValueError("Override forward_step to select a direct TensorInput")
    if inputs is None or batch is None:
        deferred.append(f"dataset -> {model_path} input keys and dimensions")
    else:
        for key, field in inputs.items():
            if key not in batch:
                raise ValueError(f"dataset -> {model_path}: missing input {key!r}")
            _check_field(f"dataset.{key} -> {model_path}.{key}", batch[key], field)

    if losses is not None:
        if "loss" not in losses:
            raise ValueError(f"{criterion_path} must return a dictionary with 'loss'")
        _check_field(f"{criterion_path}.loss", losses["loss"], TensorSpec(shape=()))
        if predictions and predictions.keys() & losses.keys():
            raise ValueError(f"{model_path} and {criterion_path} have duplicate outputs")
    else:
        deferred.append(f"{criterion_path} scalar loss")
    if predictions is None or batch is None:
        deferred.append(f"batch and {model_path} -> {criterion_path} input sources")
    else:
        if required is None:
            required = {"logits": None, "label": None}
        for key, field in required.items():
            if (key in predictions) == (key in batch):
                raise ValueError(
                    f"{criterion_path}.{key} requires exactly one source "
                    f"in dataset or {model_path} outputs"
                )
            source = model_path if key in predictions else "dataset"
            _check_field(
                f"{source}.{key} -> {criterion_path}.{key}",
                predictions.get(key, batch.get(key)), field,
            )

    # Only a directly connected classification loss establishes this relationship.
    if kind not in {"crossentropy", "bce_with_logits"}:
        return
    if (
        kind == "bce_with_logits" and params.get("reduction", "mean") != "mean"
        and f"{criterion_path}.reduction" not in getattr(config, "deferred", {})
    ):
        raise ValueError(f"Default forward_step requires {criterion_path}.reduction='mean'")
    if batch is not None and "label" not in batch:
        deferred.append(f"{criterion_path} uses a separate label source")
        return
    count = config["dataset"].get("num_classes")
    if not isinstance(count, int):
        deferred.append(f"dataset class count -> {criterion_path}")
        return
    checks = {f"{model_path}.num_classes": options.get("num_classes")}
    for name, (manager, manager_options) in specs["metric_managers"].items():
        if manager in {"standard", "standard_act", "generic"}:
            checks[f"metric_managers.{name}.num_classes"] = manager_options.get("num_classes")
    if kind == "crossentropy":
        checks[f"{model_path}.output_dim"] = options.get("output_dim")
        logits = (predictions or {}).get("logits")
        if isinstance(logits, TensorSpec) and logits.shape and len(logits.shape) >= 2:
            checks[f"{model_path}.outputs.logits.shape[1]"] = logits.shape[1]
        if isinstance(params.get("class_weights"), list):
            checks[f"{criterion_path}.class_weights length"] = len(params["class_weights"])
    sources = getattr(config, "sources", {})
    for path, size in checks.items():
        if isinstance(size, int) and size != count:
            origin = sources.get(path, {}).get("source", model_path)
            dataset_origin = sources.get("dataset.num_classes", {}).get("source", "dataset")
            raise ValueError(
                f"dataset.num_classes={count} ({dataset_origin}) conflicts with "
                f"{path}={size} ({origin}) on the route to {criterion_path} ({kind})"
            )


def _check_monitors(
    specs: dict, classes: dict, trainer: dict, known_splits: set[str],
    declarations: dict, deferred: list[str],
) -> None:
    """Compare requested monitors with the known metric namespace."""
    keys = {"loss"}
    if known_splits:
        for name in specs["criterions"]:
            keys.add(f"{name}_loss")
        for section in ("models", "criterions"):
            for name in specs[section]:
                outputs = declarations[f"{section}.{name}"][1]
                for key, spec in (outputs or {}).items():
                    if isinstance(spec, TensorSpec) and (spec.rank or spec.shape):
                        continue
                    keys.add(key)
    for name, (kind, options) in specs["metric_managers"].items():
        manager = classes[f"metric_managers.{name}"]
        if kind in {"standard", "standard_act"}:
            produced = {"accuracy", "auc", "f1"}
            if kind == "standard_act":
                produced.add("halt_steps")
        elif kind == "generic":
            produced = set(manager.output_keys(options))
        else:
            known_splits.clear()
            continue
        if not produced.isdisjoint(keys):
            raise ValueError(
                f"Duplicate metric outputs for metric_managers.{name}: {sorted(produced & keys)}"
            )
        keys.update(produced)
    available = {
        f"{split}/{key}": None
        for key in keys for split in ("train", "validation", "test")
    }
    monitors: list[tuple[str, MetricMonitor]] = []
    for name, (_, options) in specs["schedulers"].items():
        if options.get("interval") == "validation" and "${" not in str(options.get("monitor")):
            path = f"schedulers.{name}"
            monitors.append((path, validation_scheduler_monitor(name, options, classes[path])))
    for name, (kind, options) in specs["callbacks"].items():
        if kind not in {"checkpoint", "early_stopping"} or not options.get("enabled", True):
            continue
        if kind == "checkpoint" and "monitor" not in options:
            continue
        path = f"callbacks.{name}"
        targets = options.get("metrics")
        if targets is None:
            targets = [options]
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"{path}.metrics must be a nonempty list")
        seen = set()
        for target in targets:
            if not isinstance(target, dict):
                raise ValueError(f"{path}.metrics must contain monitor mappings")
            key = target.get("monitor")
            if isinstance(key, str) and "${" in key:
                continue
            settings = {**options, **target}
            monitor = MetricMonitor(
                key, target.get("mode", "min"),
                **{
                    field["name"]: settings[field["name"]] for field in MONITOR_FIELDS
                    if field["name"] in settings and "${" not in str(settings[field["name"]])
                },
            )
            if key in seen:
                raise ValueError(f"Duplicate {path} monitor {key!r}")
            seen.add(key)
            monitors.append((path, monitor))

    for path, monitor in monitors:
        key = monitor.monitor
        event = "log" if monitor.split == "train" else monitor.split
        if trainer.get(f"{event}_frequency", 1) is None:
            raise ValueError(f"{path}.monitor={key!r} requires enabled {monitor.split}")
        if resolve_metric_key(available, key) or resolve_metric_key(
            available, f"{monitor.split}/{key}"
        ):
            continue
        if monitor.split in known_splits:
            raise ValueError(
                f"{path}.monitor={key!r} is not produced by the configured metrics {sorted(keys)}"
            )
        deferred.append(f"{path}.monitor={key!r} depends on custom outputs")


def static_preflight(config: dict[str, Any], *, components: dict | None = None) -> list[str]:
    """Validate a resolved run against registered classes and return deferred checks."""
    classes = {} if components is None else components
    try:
        name, trainer_type, settings = trainer_spec(config)
        trainer = TRAINER_REGISTRY.get_class(trainer_type)
        if issubclass(trainer, RLTrainer):
            return []
        accelerator = config.get("accelerator")
        if isinstance(accelerator, dict):
            accelerator = accelerator.get("type")
        ACCELERATOR_REGISTRY.get_class(accelerator)
        dataset = config.get("dataset")
        if not isinstance(dataset, dict) or not isinstance(dataset.get("name"), str):
            raise ValueError("dataset.name is required for preflight")
        wrapper = classes["dataset"] = DATASET_REGISTRY.get_class(dataset["name"])
        for field in getattr(wrapper, "CONFIG_FIELDS", ()):
            if field.get("required") and dataset.get(field["name"]) is None:
                raise ValueError(f"dataset.{field['name']} is required")
        if issubclass(wrapper, BaseWrapper):
            sampler = dataset.get("sampler", {})
            choices = {"dataset.augmentation": (AUGMENTATION_REGISTRY, dataset.get("augmentation"))}
            if isinstance(sampler, dict) and {"train", "validation", "test"} & sampler.keys():
                for split, selection in sampler.items():
                    choices[f"dataset.sampler.{split}"] = (SAMPLER_REGISTRY, selection)
            else:
                choices["dataset.sampler"] = (SAMPLER_REGISTRY, sampler)
            for path, (registry, selection) in choices.items():
                if not selection:
                    continue
                if not isinstance(selection, dict) or len(selection) != 1:
                    raise ValueError(f"{path} must contain one registered component")
                classes[path] = registry.get_class(next(iter(selection)))
        specs = {section: component_specs(config, section) for section in _REGISTRIES}
        for section, registry in _REGISTRIES.items():
            for instance, (kind, params) in specs[section].items():
                path = f"{section}.{instance}"
                component = classes[path] = registry.get_class(kind)
                for field in getattr(component, "CONFIG_FIELDS", ()):
                    if field.get("required") and params.get(field["name"]) is None:
                        raise ValueError(f"{path}.{field['name']} is required")
    except (NotImplementedError, TypeError) as exc:
        raise ValueError(str(exc)) from exc

    pending = getattr(config, "deferred", {})
    deferred = [f"{path} awaits {', '.join(keys)}" for path, keys in pending.items()]
    checkpoint = settings.get("continue_model")
    if checkpoint and getattr(trainer, "SUPPORTS_RECOVERY", False) and (
        f"trainer.{name}.continue_model" not in pending
        and Path(checkpoint).name not in {"latest.json", "manifest.json"}
    ):
        raise ValueError(
            "Strict recovery requires latest.json or manifest.json. "
            "For a new history load weights with load_model_states() after model setup."
        )
    optimizers = specs["optimizers"]
    if not optimizers or not specs["models"]:
        raise ValueError("Ordinary training requires models and optimizers")
    default_step = getattr(trainer, "train_step", None) is ComponentDefaults.train_step
    if default_step and len(optimizers) != 1:
        raise ValueError("Override train_step to route multiple optimizer updates")
    for instance, (_, options) in optimizers.items():
        optimizer_groups(instance, options, specs["models"], specs["criterions"])
    for instance, (_, options) in specs["schedulers"].items():
        scheduler_owner(instance, options, optimizers)
        interval = options.get("interval", "optimizer_step")
        if issubclass(classes[f"schedulers.{instance}"], ReduceLROnPlateau) and interval not in (
            "validation", "manual",
        ):
            raise ValueError(f"schedulers.{instance} requires validation or manual interval")
        if interval not in ("optimizer_step", "iteration", "epoch", "validation", "manual"):
            raise ValueError(f"Invalid schedulers.{instance}.interval: {interval!r}")

    budget = dict(settings)
    for field in ("iterations", "epochs", "optimizer_steps", "steps_per_epoch"):
        if f"trainer.{name}.{field}" in pending:
            # Check exclusivity and ownership while the actual limit is deferred.
            budget[field] = 1
    if config.get("trainer"):
        TrainingBudget.from_config(budget, optimizers)
    schedules = ScheduleManager(optimizers)
    for event in ("validation", "test", "log", "checkpoint"):
        key = f"{event}_frequency"
        if key in settings and not any(p.startswith(f"trainer.{name}.{key}") for p in pending):
            schedules.register(event, settings[key])
    for instance, (_, options) in specs["callbacks"].items():
        callback = classes[f"callbacks.{instance}"]
        scope = options.get("scope") or getattr(callback, "scope", "all_ranks")
        if scope not in ("all_ranks", "main_rank", "per_rank"):
            raise ValueError(f"Unknown callbacks.{instance}.scope {scope!r}")
        if scope != "all_ranks" and getattr(callback, "requires_all_ranks", False):
            raise ValueError(f"callbacks.{instance} requires scope all_ranks")
        if "frequency" in options and not any(
            p.startswith(f"callbacks.{instance}.frequency") for p in pending
        ):
            schedules.register(f"callback:{instance}", options["frequency"])

    declarations: dict[str, Any] = {"dataset": None}
    dataset_pending = {p.removeprefix("dataset.") for p in pending if p.startswith("dataset.")}
    if getattr(wrapper, "batch_outputs", None) is not None:
        batch = resolve_contract(wrapper.batch_outputs, dataset, pending=dataset_pending)
        if isinstance(batch, TensorInput):
            raise ValueError("dataset.batch_outputs must be a dictionary contract")
        declarations["dataset"] = batch
    elif getattr(wrapper, "outputs", None) is not None:
        if getattr(wrapper, "collate_fn", BaseWrapper.collate_fn) is BaseWrapper.collate_fn:
            declarations["dataset"] = batch_contract(
                wrapper.outputs, dataset, pending=dataset_pending,
            )
        else:
            deferred.append("dataset custom collation has no declared batch_outputs")
    for section in ("models", "criterions"):
        for instance, (_, options) in specs[section].items():
            path = f"{section}.{instance}"
            component = classes[path]
            waiting = {p.removeprefix(f"{path}.") for p in pending if p.startswith(f"{path}.")}
            try:
                inputs = resolve_contract(
                    getattr(component, "inputs", None), options, pending=waiting,
                )
                outputs = resolve_contract(
                    getattr(component, "outputs", None), options, pending=waiting,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
            if isinstance(outputs, TensorInput):
                raise ValueError(f"{path}.outputs must be a dictionary contract")
            declarations[path] = (inputs, outputs)

    known_route = (
        default_step
        and getattr(trainer, "forward_step", None) is ComponentDefaults.forward_step
        and getattr(trainer, "preprocess_batch", None) is BaseTrainer.preprocess_batch
    )
    known_splits = set()
    if known_route:
        _check_default_route(specs, declarations, config, deferred)
        known_splits.add("train")
        for split in ("validation", "test"):
            method = f"{split}_step"
            if getattr(trainer, method, None) is getattr(ComponentDefaults, method):
                known_splits.add(split)
            elif settings.get(f"{split}_frequency", 0) is not None:
                deferred.append(f"trainer.{name}.{method} custom routing requires observed steps")
    else:
        deferred.append(f"trainer.{name} custom routing requires observed steps")
    try:
        _check_monitors(specs, classes, settings, known_splits, declarations, deferred)
    except (NotImplementedError, TypeError) as exc:
        raise ValueError(str(exc)) from exc
    return deferred
