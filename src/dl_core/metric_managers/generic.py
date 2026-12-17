"""Configuration-driven split-local metric windows and shared finalization."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import torch

from dl_core.core.base_metric_manager import BaseMetricManager
from dl_core.core.components import component_specs
from dl_core.core.config_metadata import config_field
from dl_core.core.registry import (
    METRIC_REGISTRY,
    METRIC_STATE_REGISTRY,
    register_metric_manager,
)
from dl_core.execution.context import execution_scope
from dl_core.execution.monitoring import MetricResult, MetricStatus
from dl_core.metric_states import MetricState
from dl_core.metrics import BaseMetric
from dl_core.profiling import observe_inputs
from dl_core.profiling.profiler import observe_metric_update, observe_metric_window
from .sync import MetricSyncCoordinator


def _source(data: dict[str, Any], path: str) -> Any:
    value = data
    for key in path.split("."):
        if not isinstance(value, Mapping) or key not in value:
            raise ValueError(f"Missing metric input {path!r}")
        value = value[key]
    return value


def _metric_specs(config: Mapping[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    metrics = config.get("metrics")
    if not metrics:
        raise ValueError("Generic manager requires nonempty metrics")
    if isinstance(metrics, (list, tuple)):
        if not all(isinstance(name, str) for name in metrics):
            raise ValueError("Specify a list of metric names or a mapping of metric instances")
        if len(set(metrics)) != len(metrics):
            raise ValueError("Duplicate metric names")
        metrics = dict.fromkeys(metrics)
    return component_specs({"metrics": metrics}, "metrics")


@register_metric_manager("generic")
class GenericMetricManager(BaseMetricManager):
    """Share prepared inputs and named states across independent pure metrics."""

    CONFIG_FIELDS = [
        config_field("metrics", "list | dict", "Metric names or named configurations.", required=True),
        config_field("states", "dict", "Explicitly named state definitions.", default={}),
        config_field("shared", "dict", "Shared input names mapped to outputs or batch paths.", default={}),
        config_field("num_classes", "int", "Expected classification width, normally from dataset.classes."),
        config_field("chunk_bytes", "int", "Scratch budget for variable gathers.", default=4194304),
        config_field("best_metric_key", "str", "Primary key for legacy consumers."),
    ]

    @staticmethod
    def output_keys(config: Mapping[str, Any]) -> tuple[str, ...]:
        """Validate and enumerate public output names without constructing metrics."""
        keys = []
        for name, (kind, options) in _metric_specs(config).items():
            if kind in ("auc", "auroc") and "bins" in options:
                if type(options["bins"]) is not int or options["bins"] < 2:
                    raise ValueError("Histogram AUROC requires an integer bins count of at least 2")
            outputs = METRIC_REGISTRY.get_class(kind).outputs
            if not outputs or isinstance(outputs, str) or not all(
                isinstance(key, str) and key for key in outputs
            ):
                raise ValueError(f"Metric {name} must declare named outputs")
            keys.extend([name] if tuple(outputs) == (kind,) else outputs)
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate metric outputs: {keys}")
        return tuple(keys)

    def __init__(
        self, config: dict[str, Any], accelerator: Any = None, trainer: Any = None
    ) -> None:
        self.coordinator = MetricSyncCoordinator(
            accelerator, chunk_bytes=config.get("chunk_bytes", 4 * 1024 * 1024)
        )
        self.states: dict[str, dict[str, MetricState]] = {}
        self.counts: dict[str, int] = {}
        self.errors: dict[str, Exception] = {}
        self.snapshots: dict[str, Mapping[str, MetricResult]] = {}
        self.evaluation_ids: dict[str, str | int] = {}
        self.instance_name = "generic"
        super().__init__(config, accelerator, trainer)
        self.name = "generic"

    def setup_metrics(self) -> None:
        """Resolve dependencies and bind each distinct requested state once per split."""
        keys = self.output_keys(self.config)
        self.best_metric_key = self.config.get("best_metric_key", keys[0])
        classes = getattr(self.trainer, "config", {}).get("dataset", {}).get("classes")
        self.num_classes = self.config.get("num_classes", len(classes) if classes else None)
        self.shared = dict(self.config.get("shared", {}))
        if any(not path.startswith(("outputs.", "batch.")) for path in self.shared.values()):
            raise ValueError("Shared metric inputs must reference outputs or batch")
        explicit = component_specs(self.config, "states")
        self.bindings: dict[str, dict[str, tuple[str, str]]] = {}
        self.inputs: dict[str, dict[str, str]] = {}
        self.requested: dict[str, set[str]] = {}
        self.output_names: dict[str, dict[str, str]] = {}
        metrics: dict[str, BaseMetric] = {}
        definitions = {}
        for name, (kind, options) in _metric_specs(self.config).items():
            overrides = options.pop("bindings", {})
            inputs = options.pop("inputs", {})
            metric = METRIC_REGISTRY.get(kind, options)
            metrics[name] = metric
            self.output_names[name] = {
                key: name if tuple(metric.outputs) == (kind,) else key for key in metric.outputs
            }
            if set(overrides) - metric.bindings.keys() or not metric.bindings:
                raise ValueError(f"Invalid bindings for metric {name}")
            self.bindings[name] = {}
            for parameter, path in {**metric.bindings, **overrides}.items():
                state_name, _, field = path.partition(".")
                if not field or "." in field:
                    raise ValueError(f"Expected state.output binding, got {path!r}")
                state_type, params = explicit.get(state_name, (state_name, {}))
                params = dict(params)
                state_cls = METRIC_STATE_REGISTRY.get_class(state_type)
                sources = {**state_cls.bindings, **params.pop("inputs", {}), **inputs}
                if sources.keys() != state_cls.bindings.keys() or any(
                    not source.startswith(("shared.", "outputs.", "batch."))
                    for source in sources.values()
                ):
                    raise ValueError(f"Invalid input bindings for metric state {state_name}")
                classes = options.get("num_classes", self.num_classes)
                if state_type == "roc_histogram":
                    params.setdefault("bins", options.get("bins", 100))
                if state_type in ("classification", "roc", "roc_histogram") and classes is not None:
                    params.setdefault("num_classes", classes)
                    if type(params["num_classes"]) is not int or params["num_classes"] < 2:
                        raise ValueError("num_classes must be an integer of at least 2")
                definition = (state_type, params, sources)
                if state_name in explicit:
                    if state_name in definitions and definitions[state_name] != definition:
                        raise ValueError(f"Conflicting bindings for named state {state_name}")
                else:
                    state_name = next(
                        (k for k, spec in definitions.items() if k not in explicit and spec == definition),
                        state_name if state_name not in definitions else f"{state_name}:{name}",
                    )
                definitions[state_name] = definition
                self.inputs[state_name] = sources
                self.requested.setdefault(state_name, set()).add(field)
                self.bindings[name][parameter] = (state_name, field)
        for split in ("train", "validation", "test"):
            self.metrics[split] = metrics
            self.states[split] = {}
            self.counts[split] = 0
            for name, (kind, options, _) in definitions.items():
                state = METRIC_STATE_REGISTRY.get(kind, options)
                unknown = self.requested[name] - state.keys
                if unknown:
                    raise ValueError(f"Unknown outputs for state {name}: {sorted(unknown)}")
                self.states[split][name] = state
        self.shared_keys = {
            path.split(".", 1)[1] for inputs in self.inputs.values()
            for path in inputs.values() if path.startswith("shared.")
        }

    def prepare(self, outputs: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any]:
        """Prepare requested shared features once, on the source device."""
        raw = {"outputs": outputs, "batch": batch}
        shared = {name: _source(raw, path) for name, path in self.shared.items()}
        if not self.shared_keys.intersection({"labels", "predictions", "scores", "probabilities"}):
            return shared
        if "labels" in self.shared_keys:
            labels = shared.get("labels", batch.get("labels", batch.get("label")))
            if labels is None:
                raise ValueError("Missing metric input batch.label or batch.labels")
            shared["labels"] = labels.squeeze(1) if labels.ndim == 2 and labels.size(1) == 1 else labels
        logits = shared.get("logits", outputs.get("logits"))
        probabilities = outputs.get("probabilities", outputs.get("probabilities_tensor"))
        if logits is not None:
            if logits.ndim == 2 and logits.size(1) == 1:
                logits = logits.squeeze(1)
            if logits.dtype not in (torch.float32, torch.float64):
                logits = logits.float()
            # Sigmoid and softmax can round distinct high scores to the same
            # probability. Binary ranking needs only the untransformed margin.
            if logits.ndim == 1:
                shared.setdefault("scores", logits)
                finite = torch.isfinite(logits)
                if "predictions" in self.shared_keys:
                    shared.setdefault("predictions", torch.where(finite, (logits >= 0).float(), logits))
                if "probabilities" in self.shared_keys:
                    probabilities = logits.sigmoid().masked_fill(~finite, torch.nan)
            elif logits.ndim == 2:
                shared.setdefault("predictions", logits)
                if logits.size(1) == 2 and "scores" in self.shared_keys:
                    shared.setdefault("scores", logits[:, 1] - logits[:, 0])
                needs_scores = "scores" in self.shared_keys and "scores" not in shared
                if needs_scores or "probabilities" in self.shared_keys:
                    finite = torch.isfinite(logits).all(dim=1, keepdim=True)
                    probabilities = logits.softmax(dim=1).masked_fill(~finite, torch.nan)
        if probabilities is not None:
            if not probabilities.is_floating_point():
                probabilities = probabilities.float()
            if probabilities.ndim == 2 and probabilities.size(1) == 1:
                probabilities = probabilities.squeeze(1)
            shared.setdefault("probabilities", probabilities)
            shared.setdefault("scores", probabilities)
            shared.setdefault("predictions", probabilities)
        return shared

    @torch.no_grad()
    def update(self, split: str, outputs: dict[str, Any], batch: dict[str, Any]) -> None:
        """Retain detached local contributions, deferring errors to synchronization."""
        if split in self.errors:
            return
        self.snapshots.pop(split, None)
        self.results_cache.pop(split, None)
        try:
            data = {"outputs": outputs, "batch": batch, "shared": self.prepare(outputs, batch)}
            count = None
            for name, state in self.states[split].items():
                with execution_scope(component_type="metric_state", component_name=name):
                    inputs = {k: _source(data, path) for k, path in self.inputs[name].items()}
                    observe_inputs(inputs)
                    for value in inputs.values():
                        if isinstance(value, (list, tuple)) or (torch.is_tensor(value) and value.ndim):
                            if count is not None and count != len(value):
                                raise ValueError(f"Unaligned observations in metric state {name}")
                            count = len(value)
                    if count != 0:
                        state.update(inputs)
                        observe_metric_update(split, self.instance_name, name)
            self.counts[split] += count if count is not None else 1
        except Exception as exc:
            self.errors[split] = exc.with_traceback(None)

    def compute_metrics(self, split: str, finalized: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Run pure metrics once and reject undeclared or missing outputs."""
        results = {}
        for name, metric in self.metrics[split].items():
            with execution_scope(component_type="metric", component_name=name):
                inputs = {
                    key: finalized[state][field]
                    for key, (state, field) in self.bindings[name].items()
                }
                observe_inputs(inputs)
                result = metric.compute(inputs)
                if not isinstance(result, dict) or result.keys() != self.output_names[name].keys():
                    raise ValueError(f"Metric {name} must return keys {metric.outputs}")
                results.update({self.output_names[name][k]: v for k, v in result.items()})
        return results

    def postprocess(self, split: str, results: dict[str, Any]) -> dict[str, Any]:
        """Customize scalar results before publishing the immutable snapshot."""
        return results

    def finalize(self, split: str, evaluation_id: str | int) -> Mapping[str, MetricResult]:
        """Synchronize all requested states once and cache the current evaluation."""
        if split in self.snapshots and self.evaluation_ids[split] == evaluation_id:
            return self.snapshots[split]
        states = self.states[split]
        fields = {}
        try:
            for name, state in states.items():
                local = state.contributions()
                for key, op in state.reductions.items():
                    fields[f"{name}.{key}"] = (op, local.get(key))
        except Exception as exc:
            self.errors[split] = exc.with_traceback(None)

        def finish(values: dict[str, Any], total: int) -> dict[str, MetricResult]:
            finalized = {
                name: state.resolve(
                    {key: values[f"{name}.{key}"] for key in state.reductions},
                    self.requested[name],
                )
                for name, state in states.items()
            }
            results = self.postprocess(split, self.compute_metrics(split, finalized))
            return {
                key: MetricResult.wrap(value, evaluation_id=evaluation_id, count=total)
                for key, value in results.items()
            }

        plan = {
            "name": self.instance_name, "config": self.config, "split": split,
            "evaluation_id": evaluation_id, "num_classes": self.num_classes,
            "bindings": self.bindings, "inputs": self.inputs, "outputs": self.output_names,
        }
        observe_metric_window(plan, fields, self.counts[split])
        result = self.coordinator.compute(
            plan, self.counts[split], fields, finish, error=self.errors.get(split)
        )
        self.evaluation_ids[split] = evaluation_id
        self.snapshots[split] = MappingProxyType(result)
        self.results_cache[split] = {
            k: v.value for k, v in result.items() if v.status == MetricStatus.VALID
        }
        return self.snapshots[split]

    def compute(self, split: str) -> dict[str, float]:
        """Return valid scalars for legacy logging consumers."""
        if split not in self.snapshots:
            self.finalize(split, self.current_epoch)
        return self.results_cache[split].copy()

    def reset_metrics(self, split: str) -> None:
        """Clear only the selected split at its window boundary."""
        super().reset_metrics(split)
        for name, state in self.states[split].items():
            observe_metric_update(split, self.instance_name, name, reset=True)
            state.reset()
        self.counts[split] = 0
        self.errors.pop(split, None)
        self.snapshots.pop(split, None)
        self.evaluation_ids.pop(split, None)

    def state_dict(self) -> dict[str, Any]:
        """Save active local windows independently of published results."""
        if self.errors:
            raise RuntimeError("Cannot save an invalid metric window") from next(iter(self.errors.values()))
        return {
            split: {
                "count": self.counts[split],
                "states": {key: state.state_dict() for key, state in states.items()},
            }
            for split, states in self.states.items()
        }

    def load_state_dict(self, windows: dict[str, Any]) -> None:
        """Restore local state and invalidate cached results."""
        if windows.keys() != self.states.keys() or any(
            window["states"].keys() != self.states[split].keys() for split, window in windows.items()
        ):
            raise ValueError("Metric state names changed")
        for split, window in windows.items():
            self.reset_metrics(split)
            self.counts[split] = window["count"]
            for key, values in window["states"].items():
                self.states[split][key].load_state_dict(values)

    def get_best_metric_key(self) -> str:
        """Return the configured primary key for legacy consumers."""
        return self.best_metric_key

    def get_logs(self, split: str) -> dict[str, float]:
        """Return cached split-prefixed scalars without recomputation."""
        return {f"{split}_{k}": v for k, v in self.results_cache.get(split, {}).items()}

    def print_logs(self, split: str) -> None:
        """Log the same cached scalars consumed by summaries."""
        self.log.info("%s metrics: %s", split, self.results_cache.get(split, {}))
