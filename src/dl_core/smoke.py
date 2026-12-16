"""Run disposable trainer steps on real or contract-generated batches."""

from __future__ import annotations

import argparse
import random
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch

from dl_core import load_builtin_components, load_local_components
from dl_core.core import MODEL_REGISTRY, TRAINER_REGISTRY
from dl_core.core.components import component_specs
from dl_core.dataset_inspect import _LOCAL_RUNTIME, _SPLITS, _inspection_dataset, _print_mapping
from dl_core.execution import ExecutionContext, execution_scope
from dl_core.preflight import static_preflight, trainer_spec
from dl_core.utils.config import Config, load_composed, resolve_config


def _run_smoke(config: Config, synthetic: bool, split: str | None) -> None:
    """Exercise one batch per selected phase without launching the training loop."""
    model_only = not any(config.get(k) for k in ("trainer", "criterions", "optimizers"))
    splits = _SPLITS if synthetic and not model_only and not split else (split or "train",)
    if not model_only:
        for message in static_preflight(config):
            print(f"Deferred: {message}")

    dataset = _inspection_dataset(config, synthetic)
    print(f"Dataset: {config['dataset']['name']}")
    print(f"Source: {'synthetic' if synthetic else 'real'}")
    loaders = {}
    if not synthetic:
        loader = dataset.get_split(splits[0])
        if loader is None:
            raise ValueError(f"No DataLoader available for split: {splits[0]}")
        loaders[splits[0]] = loader

    def batch_for(phase: str) -> dict[str, Any]:
        print(f"Split: {phase}")
        batch = dataset.batch(phase) if synthetic else next(iter(loaders[phase]), None)
        if batch is None:
            raise ValueError(f"No batch available for split: {phase}")
        _print_mapping("Batch", batch)
        return batch

    if model_only:
        models = component_specs(config, "models")
        if len(models) != 1:
            raise ValueError("Model-only smoke requires exactly one model or explicit trainer routing")
        key, (kind, options) = next(iter(models.items()))
        batch = batch_for(splits[0])
        model = MODEL_REGISTRY.get(kind, options)
        model.eval()
        print(f"Model: {key} -> {kind}")
        size = dataset.get_batch_size(batch)
        with torch.no_grad(), execution_scope(phase=splits[0], batch_size=size):
            _print_mapping("Forward output", model(batch))
        return

    trainer_name, trainer_type, _ = trainer_spec(config)
    print(f"Trainer: {trainer_name} -> {trainer_type}")
    trainer = TRAINER_REGISTRY.get(trainer_type, config)
    trainer._inject_seed_into_configs()
    trainer.setup_accelerator()
    trainer.runtime = dict(config.runtime_values)
    trainer.dataset_wrapper = dataset
    if not synthetic:
        loaders = trainer.accelerator.prepare_loaders(loaders)
        trainer.data_loader = loaders
        if "train" in loaders:
            trainer._prepare_training_plan()

    # Only a real prepared loader may supply training-plan values. Unresolved
    # schedules and budgets need no invented horizon for a standalone step.
    for path, dependencies in trainer.config.deferred.items():
        if path.startswith(("models.", "criterions.", "optimizers.", "metric_managers.")):
            raise ValueError(f"{path} requires unavailable runtime values {dependencies}")
        if path.startswith("schedulers."):
            schedules = trainer.config["schedulers"]
            if isinstance(schedules.get("name"), str):
                schedules.clear()
            else:
                schedules.pop(path.split(".")[1], None)
        print(f"Unobserved dependency: {path} requires {', '.join(dependencies)}")

    trainer._setup_components()
    declared = {f"{phase}_step" for phase in _SPLITS}
    for section in ("models", "criterions", "optimizers", "metric_managers", "schedulers"):
        declared.update(f"{section}.{name}" for name in component_specs(config, section))
    observed: set[str] = set()

    def observe(event: str, context: ExecutionContext, error: BaseException | None) -> None:
        if event == "end" and context.component_type in {"model", "criterion", "metric_manager"}:
            observed.add(f"{context.component_type}s.{context.component_name}")

    trainer.execution = replace(trainer.execution, sink=observe)
    for phase in splits:
        if not callable(getattr(trainer, f"{phase}_step", None)):
            if split or phase == "train":
                raise ValueError(f"trainer.{trainer_name} has no {phase}_step")
            continue
        train = phase == "train"
        trainer.set_models_mode("train" if train else "eval")
        parameters = nullcontext() if train else trainer._get_eval_param_context()
        with (
            parameters,
            torch.set_grad_enabled(train),
            execution_scope(trainer.execution, phase=phase),
        ):
            batch = trainer.preprocess_batch(batch_for(phase), phase)
            batch = trainer.accelerator.to_device(batch)
            trainer._logical_batch_size = trainer.get_batch_size(batch)
            outputs = trainer._step(phase, batch, batch_idx=0)
            observed.add(f"{phase}_step")
            _print_mapping(f"{phase}_step output", outputs)
            if train:
                trainer.finalize_optimization("flush")
            for name, manager in trainer.metric_managers.items():
                if hasattr(manager, "finalize"):
                    results = manager.finalize(phase, evaluation_id=phase)
                    metrics = {
                        key: result.value if result.value is not None else result.status.value
                        for key, result in results.items()
                    }
                else:
                    metrics = manager.compute(phase)
                _print_mapping(f"{phase} metrics ({name})", metrics)

    for section, counts in (
        ("optimizers", trainer.state.optimizer_steps),
        ("schedulers", trainer.state.scheduler_steps),
    ):
        observed.update(f"{section}.{name}" for name, count in counts.items() if count)
    print(f"Declared: {', '.join(sorted(declared))}")
    print(f"Observed: {', '.join(sorted(observed))}")
    print(f"Unobserved: {', '.join(sorted(declared - observed)) or 'none'}")
    print("Only exercised routes were checked. Conditional branches may remain unobserved.")


def main(argv: list[str] | None = None) -> int:
    """Run isolated CPU smoke checks for one experiment config."""
    parser = argparse.ArgumentParser(prog="dl-smoke", description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml", help="Experiment config file.")
    parser.add_argument(
        "--split", choices=_SPLITS,
        help="Run only this split (default train for real data, all steps for synthetic).",
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Use four contract-generated samples without constructing the dataset.",
    )
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        parser.error(f"Config file not found: {config_path}")

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with TemporaryDirectory(prefix="dl-smoke-") as output, torch.random.fork_rng(devices=[]):
            load_builtin_components()
            load_local_components(config_path)
            config = resolve_config(load_composed(config_path), runtime=_LOCAL_RUNTIME)
            print(f"Config: {config_path}")
            seed = config.get("seed", 42)
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.random.default_generator.manual_seed(seed)
            config.setdefault("runtime", {}).update(output_dir=output, name="smoke")
            accelerator = config.get("accelerator") or {}
            config["accelerator"] = {"type": "cpu"}
            for key in ("gradient_accumulation_steps", "max_grad_norm"):
                if key in accelerator:
                    config["accelerator"][key] = accelerator[key]
            config["auto_resume_local"] = False
            config["callbacks"] = {}
            config["tracking"] = {}
            _run_smoke(config, args.synthetic, args.split)
    except (ValueError, NotImplementedError) as exc:
        parser.error(str(exc))
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
