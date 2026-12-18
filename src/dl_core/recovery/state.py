"""Versioned ordinary-trainer state and strict same-topology recovery."""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from multiprocessing import get_start_method
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    DistributedSampler,
    IterableDataset,
    RandomSampler,
    SequentialSampler,
)

from dl_core.execution import TrainingState
from dl_core.execution.monitoring import MetricResult
from dl_core.utils.common import WORKER_RANK_SEED_STRIDE, AverageMeter, seed_worker


def _type_name(component: Any) -> str:
    cls = type(component)
    return f"{cls.__module__}.{cls.__qualname__}"


def _generators(trainer: Any) -> dict[str, torch.Generator]:
    generators = {}
    for split, loader in trainer.data_loader.items():
        for key, source in (("loader", loader), ("sampler", getattr(loader, "sampler", None))):
            generator = getattr(source, "generator", None)
            if isinstance(generator, torch.Generator):
                generators[f"{split}/{key}"] = generator
    return generators


def capture_rng(trainer: Any) -> dict[str, Any]:
    """Record process and loader RNG streams without retaining live generators."""
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if trainer.accelerator.get_device().type == "cuda" else [],
        "generators": {key: gen.get_state() for key, gen in _generators(trainer).items()},
        "epochs": {
            split: loader.sampler.epoch for split, loader in trainer.data_loader.items()
            if isinstance(getattr(loader, "sampler", None), DistributedSampler)
        },
    }


def restore_rng(trainer: Any, state: dict[str, Any]) -> None:
    """Restore randomness after iterator construction and cursor replay."""
    for key, gen in _generators(trainer).items():
        gen.set_state(state["generators"][key])
    for split, epoch in state["epochs"].items():
        trainer.data_loader[split].sampler.set_epoch(epoch)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _worker_topology(loader: DataLoader, rank: int) -> dict[str, Any]:
    """Describe worker behavior using stable values, never process-local object IDs."""
    init = loader.worker_init_fn
    offset = None
    if (
        isinstance(init, partial) and init.func is seed_worker and not init.args
        and init.keywords == {"base_seed": rank * WORKER_RANK_SEED_STRIDE}
    ):
        offset = init.keywords["base_seed"]
        init = init.func
    context = loader.multiprocessing_context
    result = {
        "num_workers": loader.num_workers,
        "persistent_workers": loader.persistent_workers,
        "prefetch_factor": loader.prefetch_factor,
        "in_order": getattr(loader, "in_order", True),
        "start_method": context.get_start_method() if context else get_start_method(),
        "worker_init": "seed_worker.v1" if init is seed_worker else "unsupported",
        "seed_offset": offset,
    }
    for name, fn in (
        ("initialize_worker", getattr(loader.dataset, "initialize_worker", None)),
        ("collate_fn", loader.collate_fn),
    ):
        result[name] = (
            f"{fn.__module__}.{fn.__qualname__}" if hasattr(fn, "__qualname__") else _type_name(fn)
        )
    return result


class RecoveryState:
    """Resolve current component IDs, parameter aliases and replay capabilities."""

    VERSION = 1

    def __init__(self, trainer: Any) -> None:
        self.trainer = trainer
        self.reasons: list[str] = []
        self.modules = {}
        self.ddp = {}
        self.replicated = set()
        self.parameters: dict[str, torch.nn.Parameter] = {}
        aliases = {}
        canonical = {}
        for kind in ("models", "criterions"):
            for name, wrapped in sorted(getattr(trainer, kind).items()):
                key = f"{kind}/{name}"
                module = wrapped
                if isinstance(wrapped, DistributedDataParallel):
                    self.ddp[key] = wrapped
                    module = wrapped.module
                    custom_state = any(
                        type(layer).get_extra_state is not torch.nn.Module.get_extra_state
                        for layer in module.modules()
                    )
                    if not custom_state and not getattr(wrapped, "parameters_to_ignore", None):
                        self.replicated.add(key)
                elif trainer.execution.world_size == 1:
                    self.replicated.add(key)
                self.modules[key] = module
                for path, parameter in module.named_parameters(remove_duplicate=False):
                    identifier = f"{key}/{path}"
                    aliases[identifier] = canonical.setdefault(id(parameter), identifier)
                    self.parameters[canonical[id(parameter)]] = parameter

        callbacks = {}
        for callback in trainer.callbacks.callbacks:
            key = callback.callback_id
            if not key or key in callbacks:
                raise ValueError(f"Missing or duplicate recovery callback ID {key!r}")
            callbacks[key] = callback
        self.callbacks = callbacks
        self.components = {
            "optimizers": trainer.optimizers,
            "schedulers": trainer.schedulers,
            "monitors": getattr(trainer, "scheduler_monitors", {}),
            "metrics": trainer.metric_managers,
            "ema": {"ema": trainer.ema} if trainer.ema is not None else {},
        }
        for kind, group in self.components.items():
            for key, component in group.items():
                if not hasattr(component, "state_dict") or not hasattr(component, "load_state_dict"):
                    self.reasons.append(f"{kind}/{key} lacks state_dict/load_state_dict")

        wrapper = trainer.dataset_wrapper
        if not hasattr(wrapper, "recovery_capability"):
            self.reasons.append("dataset wrapper does not declare recovery_capability")
        participants = [("", item) for item in (
            trainer, trainer.accelerator, wrapper, getattr(wrapper, "augmentation", None),
            *self.modules.values(), *callbacks.values(),
        )]
        loaders = {}
        streams = _generators(trainer)
        self.replay: dict[str, Any] = {}
        for split, loader in {**trainer.data_loader, "train": trainer.train_loader}.items():
            if loader is None and split != "train":
                continue
            self.replay[split] = {"num_workers": getattr(loader, "num_workers", 0)}
            if not isinstance(loader, DataLoader) or isinstance(loader.dataset, IterableDataset):
                self.reasons.append(f"{split} requires a rewindable map-style DataLoader")
                continue
            sampler, batch = loader.sampler, loader.batch_sampler
            participants.extend(
                (f"{split} ", component)
                for component in (loader, loader.dataset, sampler, batch, loader.collate_fn)
            )
            if loader.num_workers:
                workers = _worker_topology(loader, trainer.execution.global_rank)
                self.replay[split] = workers
                if trainer.data_loader.get(split) is not loader:
                    self.reasons.append(f"{split} loader is missing from the prepared loader registry")
                if workers["persistent_workers"]:
                    self.reasons.append(f"{split} requires persistent_workers=False")
                if not workers["in_order"]:
                    self.reasons.append(f"{split} requires in_order=True")
                if workers["worker_init"] == "unsupported":
                    self.reasons.append(f"{split} prefetched batches require seed_worker")
                required = ["loader"] + (["sampler"] if isinstance(sampler, RandomSampler) else [])
                for key in required:
                    generator = streams.get(f"{split}/{key}")
                    if generator is None or generator is torch.default_generator or any(
                        other is generator and not name.startswith(f"{split}/")
                        for name, other in streams.items()
                    ):
                        self.reasons.append(f"{split} requires a dedicated {key} generator")
            if type(sampler) not in (SequentialSampler, RandomSampler, DistributedSampler, range):
                self.reasons.append(f"unsupported {split} sampler for strict cursor replay")
                continue
            if (
                split == "train" and isinstance(sampler, RandomSampler) and sampler.generator is None
                and getattr(trainer, "_cycle_pass_complete", False) and trainer.state.cycle_cursor
            ):
                # A repeated pass draws another permutation after model RNG use.
                # Cursor replay does not execute these intervening model calls.
                self.reasons.append("repeated shuffles require a dedicated sampler generator")
            if batch is not None and (type(batch) is not BatchSampler or batch.sampler is not sampler):
                self.reasons.append(f"unsupported {split} batch sampler for strict cursor replay")
                continue
            try:
                samples = len(loader.dataset)
            except TypeError:
                self.reasons.append(f"strict cursor replay requires a sized {split} dataset")
                continue
            options = (
                "rank", "num_replicas", "seed", "shuffle", "drop_last", "replacement",
                "num_samples", "start", "stop", "step",
            )
            loaders[split] = {
                "dataset": _type_name(loader.dataset),
                "sampler": _type_name(sampler),
                "sampler_options": {key: getattr(sampler, key) for key in options if hasattr(sampler, key)},
                "samples": samples,
                "batch_size": getattr(batch, "batch_size", None),
                "drop_last": getattr(batch, "drop_last", None),
            }
            if loader.num_workers:
                loaders[split]["workers"] = workers
        for group in self.components.values():
            participants.extend(("", item) for item in group.values())
        for prefix, component in participants:
            if hasattr(component, "recovery_capability"):
                capability = component.recovery_capability()
                if capability not in ("exact", "replayable"):
                    self.reasons.append(f"{prefix}{_type_name(component)}: {capability}")
        if getattr(trainer, "_next_batch", None) is not None:
            self.reasons.append("an unconsumed lookahead batch cannot be replayed")

        generators = {}
        device = trainer.accelerator.get_device()
        self.topology = {
            "version": self.VERSION,
            "rank": trainer.execution.global_rank,
            "world_size": trainer.execution.world_size,
            "device": str(device),
            "cuda_states": torch.cuda.device_count() if device.type == "cuda" else 0,
            "trainer": _type_name(trainer),
            "accelerator": _type_name(trainer.accelerator),
            "wrapper": _type_name(wrapper),
            "loaders": loaders,
            "generators": {
                name: generators.setdefault(id(gen), name)
                for name, gen in sorted(streams.items())
            },
            "modules": {key: _type_name(module) for key, module in self.modules.items()},
            "ddp": sorted(self.ddp),
            "replicated": sorted(self.replicated),
            "aliases": aliases,
            "requires_grad": {key: p.requires_grad for key, p in self.parameters.items()},
            "scalers": sorted(getattr(trainer.accelerator, "optimizer_scalers", {})),
            "manual_sync": sorted(getattr(trainer, "_manual_sync", ())),
            "accumulation_targets": getattr(trainer, "_targets", {}),
            "optimizer_parameters": {
                name: [[canonical[id(p)] for p in group["params"]] for group in optimizer.param_groups]
                for name, optimizer in trainer.optimizers.items()
            },
            "callbacks": [(key, _type_name(cb)) for key, cb in callbacks.items()],
            "components": {
                kind: {key: _type_name(obj) for key, obj in group.items()}
                for kind, group in self.components.items()
            },
        }

    def capability(self) -> dict[str, Any]:
        """Report replay eligibility for the prepared loaders on this rank."""
        return {"strict": not self.reasons, "reasons": list(self.reasons), "loaders": self.replay}

    def capture(self, cycle_rng: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
        """Collect live references for immediate protected staging on this thread."""
        trainer = self.trainer
        state = trainer.state.state_dict()
        reason = getattr(trainer, "stop_reason", None)
        if state["cycle_cursor"] and cycle_rng is None:
            self.reasons.append("missing RNG for the start of this data cycle")
        shared = {
            "version": self.VERSION,
            "iteration": state["iteration"],
            "modules": {
                key: module.state_dict() for key, module in self.modules.items()
                if key in self.replicated and trainer.execution.global_rank == 0
            },
        }
        local = {
            "topology": self.topology,
            "unsupported": self.reasons,
            "capability": self.capability(),
            "modules": {
                key: module.state_dict() for key, module in self.modules.items()
                if key not in self.replicated
            },
            # DDP buffers may diverge after forward, even when weights are identical.
            "buffers": {key: dict(module.named_buffers()) for key, module in self.modules.items()},
            # A no_sync forward suppresses the next DDP buffer broadcast.
            "forward_sync": {key: ddp.require_forward_param_sync for key, ddp in self.ddp.items()},
            "gradients": {key: parameter.grad for key, parameter in self.parameters.items()},
            "components": {
                kind: {
                    key: obj.state_dict() for key, obj in group.items()
                    if hasattr(obj, "state_dict") and hasattr(obj, "load_state_dict")
                }
                for kind, group in self.components.items()
            },
            "accelerator": trainer.accelerator.get_accelerator_state(),
            "progress": {
                "training_state": state,
                "iteration": state["iteration"],
                "global_step": trainer.global_step,
                "data_cycle": trainer.data_cycle,
                "iteration_in_cycle": state["cycle_cursor"],
                "raw_cursor": getattr(trainer, "_raw_cursor", None),
                "data_cycle_world_size": trainer.execution.world_size,
                "dataset_cycle_state": trainer.dataset_wrapper.get_data_cycle_state(),
                "best_metric": trainer.best_metric,
                "epochs_no_improvement": trainer.epochs_no_improvement,
                "stop_training": getattr(trainer, "stop_training", False) and reason != "preemption",
                "stop_reason": None if reason == "preemption" else reason,
            },
            "callbacks": {
                key: (getattr(cb, "enabled", True), cb.get_state()) for key, cb in self.callbacks.items()
            },
            "schedules": trainer.schedule_manager.state_dict(),
            "meters": {key: vars(meter) for key, meter in trainer.train_meters.meters.items()},
            "history": trainer.metrics_history,
            "snapshots": {
                split: {key: {**asdict(value), "status": value.status.value} for key, value in results.items()}
                for split, results in getattr(trainer, "snapshots", {}).items()
            },
            "extra": trainer.get_recovery_state() if hasattr(trainer, "get_recovery_state") else None,
            "cycle_rng": cycle_rng,
            "rng": capture_rng(trainer),
        }
        return shared, local

    def validate(self, shared: dict[str, Any], local: dict[str, Any], iteration: int) -> None:
        """Reject unsupported data, incompatible participants and malformed counters."""
        reasons = self.reasons + local["unsupported"]
        if reasons:
            raise ValueError(f"Strict recovery unavailable: {', '.join(dict.fromkeys(reasons))}")
        for split, loader in self.topology["loaders"].items():
            saved = local["topology"]["loaders"].get(split, {}).get("workers", {})
            live = loader.get("workers", {})
            if saved != live:
                changed = sorted(k for k in saved.keys() | live.keys() if saved.get(k) != live.get(k))
                raise ValueError(f"Recovery {split} worker topology differs: {', '.join(changed)}")
        if shared["version"] != self.VERSION or local["topology"] != self.topology:
            raise ValueError("Recovery topology or component identity differs from checkpoint")
        for key in ("rng", "cycle_rng"):
            if local[key] is None and key == "cycle_rng":
                continue
            streams = local[key]["generators"]
            if streams.keys() != self.topology["generators"].keys():
                raise ValueError(f"Incompatible loader generators in {key}")
            for name, alias in self.topology["generators"].items():
                if not torch.equal(streams[name], streams[alias]):
                    raise ValueError(f"Inconsistent generator alias for {name} in {key}")
                torch.Generator().set_state(streams[name])
        progress = local["progress"]
        state = TrainingState()
        state.load_state_dict(progress["training_state"])
        if (
            state.iteration != iteration or shared["iteration"] != iteration
            or progress["iteration"] != iteration
            or progress["iteration_in_cycle"] != state.cycle_cursor
            or progress["data_cycle_world_size"] != self.topology["world_size"]
            or (state.cycle_cursor and local["cycle_rng"] is None)
        ):
            raise ValueError("Incompatible recovery counters or cursor")
        deepcopy(self.trainer.schedule_manager).load_state_dict(local["schedules"])
        if local["extra"] is not None and not hasattr(self.trainer, "load_recovery_state"):
            raise ValueError("Trainer lacks load_recovery_state")
        if local["callbacks"].keys() != self.callbacks.keys():
            raise ValueError("Recovery callback IDs differ")
        if local["forward_sync"].keys() != self.ddp.keys() or any(
            type(flag) is not bool for flag in local["forward_sync"].values()
        ):
            raise ValueError("Incompatible DDP forward synchronization state")
        for kind, group in self.components.items():
            if local["components"][kind].keys() != group.keys():
                raise ValueError(f"Recovery {kind} IDs differ")
        if local["gradients"].keys() != self.parameters.keys():
            raise ValueError("Recovery parameter IDs differ")
        for key, parameter in self.parameters.items():
            gradient = local["gradients"][key]
            if gradient is not None and (
                gradient.shape != parameter.shape or gradient.dtype != parameter.dtype
            ):
                raise ValueError(f"Incompatible gradient for {key}")
        for key, module in self.modules.items():
            source = shared if key in self.replicated else local
            for live, saved in (
                (module.state_dict(), source["modules"][key]),
                (dict(module.named_buffers()), local["buffers"][key]),
            ):
                if saved.keys() != live.keys():
                    raise ValueError(f"Incompatible module keys for {key}")
                for name, value in live.items():
                    if torch.is_tensor(value) and (
                        saved[name].shape != value.shape or saved[name].dtype != value.dtype
                    ):
                        raise ValueError(f"Incompatible tensor for {key}/{name}")

    @torch.no_grad()
    def apply(self, shared: dict[str, Any], local: dict[str, Any]) -> None:
        """Apply a validated snapshot without stepping or zeroing any optimizer."""
        trainer = self.trainer
        for key, module in self.modules.items():
            source = shared if key in self.replicated else local
            module.load_state_dict(source["modules"][key])
            for name, buffer in module.named_buffers():
                buffer.copy_(local["buffers"][key][name])
        for key, ddp in self.ddp.items():
            ddp.require_forward_param_sync = local["forward_sync"][key]
        for kind, group in self.components.items():
            for key, component in group.items():
                component.load_state_dict(local["components"][kind][key])
        trainer.accelerator.load_accelerator_state(local["accelerator"])
        for key, parameter in self.parameters.items():
            gradient = local["gradients"][key]
            parameter.grad = None if gradient is None else gradient.to(parameter.device)
        trainer.restore_progress_state(local["progress"])
        trainer.stop_training = local["progress"]["stop_training"]
        trainer.stop_reason = local["progress"]["stop_reason"]
        trainer.schedule_manager.load_state_dict(local["schedules"])
        trainer.metrics_history = local["history"]
        trainer.snapshots = {
            split: MappingProxyType({key: MetricResult(**result) for key, result in results.items()})
            for split, results in local["snapshots"].items()
        }
        trainer.train_meters.meters.clear()
        for key, values in local["meters"].items():
            meter = AverageMeter(key)
            vars(meter).update(values)
            trainer.train_meters.meters[key] = meter
        for key, callback in self.callbacks.items():
            enabled, state = local["callbacks"][key]
            if hasattr(callback, "enabled"):
                callback.enabled = enabled
            if state is not None:
                callback.set_state(state)
