"""Named optimization windows and learning-rate events for ordinary trainers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from math import isfinite
from typing import Any

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

from dl_core.execution.context import execution_scope
from dl_core.execution.monitoring import MetricMonitor, MetricResult
from dl_core.profiling import observe_inputs

from .base_accelerator import BaseAccelerator
from .components import component_specs, scheduler_owner


def validation_scheduler_monitor(
    name: str, options: Mapping[str, Any], scheduler_cls: type
) -> MetricMonitor:
    """Validate and share the plateau comparison policy with its monitor."""
    settings = dict(options.get("monitor_options", {}))
    if issubclass(scheduler_cls, ReduceLROnPlateau):
        mode = options.get("mode", "min")
        if settings.setdefault("mode", mode) != mode:
            raise ValueError(f"schedulers.{name} and its monitor must use the same mode")
        if not {"min_delta", "relative_delta"}.intersection(settings):
            key = "min_delta" if options.get("threshold_mode") == "abs" else "relative_delta"
            settings[key] = options.get("threshold", 1e-4)
        elif "threshold" in options or "threshold_mode" in options:
            raise ValueError(f"schedulers.{name}: specify a threshold or a monitor delta once")
        if settings.get("min_delta") and settings.get("relative_delta"):
            raise ValueError(f"schedulers.{name}: plateau supports only one delta")
    monitor = MetricMonitor(options.get("monitor"), **settings)
    if monitor.split != "validation":
        raise ValueError(f"schedulers.{name} requires a validation metric")
    return monitor


class Optimization:
    """Own one independent contribution count and normalization weight per optimizer."""

    _active_optimizer: str | None = None
    _optimization_weight: float = 1
    _optimizer_step_limit: tuple[str, int] | None = None

    def _setup_optimization(self) -> None:
        """Validate ownership, precision and scheduler routing after construction."""
        self._targets: dict[str, int] = {}
        self._max_norms: dict[str, float | None] = {}
        self._parameters: dict[str, list[nn.Parameter]] = {}
        self._optimizer_models: dict[str, nn.Module | None] = {}
        self._manual_sync: set[str] = set()
        specs = component_specs(self.config, "optimizers")
        owners: dict[nn.Parameter, str] = {}
        for name, optimizer in self.optimizers.items():
            options = specs.get(name, (name, {}))[1]
            target = options.get(
                "gradient_accumulation_steps",
                getattr(self.accelerator, "gradient_accumulation_steps", 1),
            )
            if type(target) is not int or target < 1:
                raise ValueError(f"optimizers.{name}.gradient_accumulation_steps must be positive")
            norm = options.get("max_grad_norm", getattr(self.accelerator, "max_grad_norm", None))
            if norm is not None and (not isfinite(norm) or norm <= 0):
                raise ValueError(f"optimizers.{name}.max_grad_norm must be positive")
            self._targets[name] = target
            self._max_norms[name] = norm
            params = [p for group in optimizer.param_groups for p in group["params"]]
            for p in params:
                if p in owners:
                    raise ValueError(
                        f"Overlapping optimizer ownership: {owners[p]!r} and {name!r}. "
                        "Use one optimizer with parameter groups or disjoint parameters."
                    )
                owners[p] = name
            self._parameters[name] = params
            owned = set(params)
            matches = [m for m in self.models.values() if owned.intersection(m.parameters())]
            model = matches[0] if len(matches) == 1 else None
            self._optimizer_models[name] = model
            # Native DDP can finish a complete window for one fully owned model.
            # Other routes may also include trainable criterions or split models.
            if (
                not isinstance(model, DistributedDataParallel)
                or model.find_unused_parameters
                or owned != {p for p in model.parameters() if p.requires_grad}
            ):
                self._manual_sync.add(name)
            self.state.optimizer_steps.setdefault(name, 0)
            self.state.skipped_steps.setdefault(name, 0)
            self.state.accumulation_steps.setdefault(name, 0)
            self.state.accumulation_weights.setdefault(name, 0.0)
        if isinstance(self.accelerator, BaseAccelerator):
            self.accelerator.prepare_scalers(self.optimizers)

        self.scheduler_monitors: dict[str, MetricMonitor] = {}
        self._scheduler_intervals: dict[str, str] = {}
        self.scheduler_owners = getattr(self, "scheduler_owners", {})
        specs = component_specs(self.config, "schedulers")
        for name, scheduler in self.schedulers.items():
            options = specs.get(name, (name, {}))[1]
            if name not in self.scheduler_owners:
                self.scheduler_owners[name] = scheduler_owner(name, options, self.optimizers)
            interval = options.get("interval", "optimizer_step")
            if isinstance(scheduler, ReduceLROnPlateau) and interval not in (
                "validation", "manual"
            ):
                raise ValueError(f"schedulers.{name} requires validation or manual interval")
            if interval == "validation":
                monitor = validation_scheduler_monitor(name, options, type(scheduler))
                self.scheduler_monitors[name] = monitor
                if isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.threshold_mode = "rel" if monitor.relative_delta else "abs"
                    scheduler.threshold = monitor.relative_delta or monitor.min_delta
            elif interval not in ("optimizer_step", "iteration", "epoch", "manual"):
                raise ValueError(f"Invalid schedulers.{name}.interval: {interval!r}")
            self._scheduler_intervals[name] = interval
            self.state.scheduler_steps.setdefault(name, 0)

    def _optimizer_name(self, name: str | None) -> str:
        if not hasattr(self, "_targets"):
            self._setup_optimization()
        if name is None:
            name = self._active_optimizer
        if name is None and len(self.optimizers) == 1:
            name = next(iter(self.optimizers))
        if not isinstance(name, str) or name not in self.optimizers:
            raise ValueError(f"Specify one optimizer from {list(self.optimizers)}, got {name!r}")
        if self._active_optimizer is not None and self._active_optimizer != name:
            raise ValueError(f"Active optimization context belongs to {self._active_optimizer!r}")
        return name

    @contextmanager
    def optimization_context(self, name: str) -> Iterator[None]:
        """Select precision and DDP synchronization before the forward pass."""
        if self._active_optimizer is not None:
            raise RuntimeError("Nested optimization contexts are unsupported")
        name = self._optimizer_name(name)
        with ExitStack() as stack:
            ready = self.state.accumulation_steps[name] + 1 == self._targets[name]
            for model in self.models.values():
                if not isinstance(model, DistributedDataParallel):
                    continue
                if not ready or name in self._manual_sync or model is not self._optimizer_models[name]:
                    stack.enter_context(model.no_sync())
            stack.enter_context(self.accelerator.autocast_context())
            self._active_optimizer = name
            self._context_contributed = False
            try:
                yield
            finally:
                self._active_optimizer = None

    def backward(
        self, loss: torch.Tensor, optimizer: str | None = None, *, weight: float | None = None
    ) -> None:
        """Accumulate one mean loss weighted by sample count or an explicit weight."""
        name = self._optimizer_name(optimizer)
        if self._active_optimizer and self._context_contributed:
            raise RuntimeError("Combine loss terms into one backward per optimization context")
        if self.state.accumulation_steps[name] >= self._targets[name]:
            raise RuntimeError(f"Call optimizer_step({name!r}) before another contribution")
        weight = float(self._optimization_weight if weight is None else weight)
        if not isfinite(weight) or weight <= 0:
            raise ValueError("Contribution weight must be positive and finite")
        if not isinstance(loss, torch.Tensor) or loss.ndim:
            raise ValueError("backward requires one scalar loss tensor")

        with execution_scope(component_type="backward", component_name=name):
            observe_inputs({"loss": loss})
            if weight != 1:
                loss = loss * weight
            scaler = getattr(self.accelerator, "optimizer_scalers", {}).get(name)
            if scaler is not None:
                loss = scaler.scale(loss)
            if self._active_optimizer is None and self.accelerator.use_distributed:
                # A custom forward may have armed multiple native DDP reducers.
                # Let every hook run, isolating the other owners' pending grads.
                saved = {
                    p: p.grad for other, params in self._parameters.items()
                    if other != name for p in params
                }
                for p in saved:
                    p.grad = None
                try:
                    loss.backward()
                finally:
                    for p, grad in saved.items():
                        p.grad = grad
            else:
                params = [p for p in self._parameters[name] if p.requires_grad]
                # Under explicit reduction a branch may be locally inactive.
                # The shared presence mask decides which gradients to fill.
                if (
                    (params and loss.requires_grad)
                    or not self.accelerator.use_distributed
                    or name not in self._manual_sync
                ):
                    loss.backward(inputs=params)
            if self._active_optimizer:
                self._context_contributed = True
        self.state.accumulation_steps[name] += 1
        self.state.accumulation_weights[name] += weight

    def optimizer_step(self, name: str, *, finalize: bool = False) -> bool:
        """Commit a ready window and return true only after an actual update."""
        name = self._optimizer_name(name)
        count = self.state.accumulation_steps[name]
        if not count or (not finalize and count < self._targets[name]):
            return False
        limit = self._optimizer_step_limit
        if limit and name == limit[0] and self.state.optimizer_steps[name] >= limit[1]:
            return False

        optimizer = self.optimizers[name]
        model = self._optimizer_models[name]
        weight = self.state.accumulation_weights[name]
        with execution_scope(component_type="optimizer", component_name=name):
            if isinstance(self.accelerator, BaseAccelerator):
                updated = self.accelerator.apply_gradients(
                    name, optimizer, self._parameters[name], weight, self._max_norms[name],
                    synchronize=name in self._manual_sync or count < self._targets[name],
                )
            else:
                # Retain compatibility with simple external local accelerators.
                for param in self._parameters[name]:
                    if param.grad is not None:
                        param.grad.div_(weight)
                updated = self.accelerator.optimizer_step(optimizer, model)
            self.state.accumulation_steps[name] = 0
            self.state.accumulation_weights[name] = 0.0
            if not updated:
                self.state.skipped_steps[name] += 1
                return False
            self.state.optimizer_steps[name] += 1
            if isinstance(self.accelerator, BaseAccelerator):
                self.accelerator.on_optimizer_step(optimizer, model, name=name)
            self.step_schedulers("optimizer_step", optimizer=name)
        return True

    def finalize_optimization(
        self, policy: str = "flush", reference_optimizer: str | None = None
    ) -> None:
        """Close all pending windows without adding a reference-budget update."""
        if policy not in ("flush", "drop"):
            raise ValueError("Final accumulation policy must be flush or drop")
        for name, optimizer in self.optimizers.items():
            if not self.state.accumulation_steps.get(name):
                continue
            if policy == "drop" or name == reference_optimizer:
                optimizer.zero_grad(set_to_none=True)
                self.state.accumulation_steps[name] = 0
                self.state.accumulation_weights[name] = 0.0
            else:
                self.optimizer_step(name, finalize=True)

    def step_schedulers(
        self,
        event: str,
        *,
        optimizer: str | None = None,
        results: Mapping[str, MetricResult | float] | None = None,
    ) -> None:
        """Dispatch matching LR policies, deduplicating monitored evaluations."""
        if self.schedulers and not hasattr(self, "_scheduler_intervals"):
            self._setup_optimization()
        for name, scheduler in self.schedulers.items():
            if self._scheduler_intervals[name] != event:
                continue
            if optimizer is not None and self.scheduler_owners[name] != optimizer:
                continue
            if event == "validation":
                monitor = self.scheduler_monitors[name]
                value = monitor.update(self.state.evaluation_id, results or {})
                if monitor.failed:
                    self.stop_training = True
                    self.stop_reason = "monitoring_failure"
                    continue
                if value is None:
                    continue
                if isinstance(scheduler, LRScheduler) and not isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step()
                else:
                    scheduler.step(value)
            else:
                scheduler.step()
            self.state.scheduler_steps[name] += 1
