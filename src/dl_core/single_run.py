#!/usr/bin/env python3
"""
Entry point for single training runs (orchestration).

This file handles orchestration and dispatches work through an executor.
For sweep orchestration, use `dl-sweep` instead.
"""

import argparse
from copy import deepcopy
import sys
from tempfile import TemporaryDirectory
import time
from pathlib import Path
from typing import Any

from dl_core import load_builtin_components, load_local_components
from dl_core.core import (
    ACCELERATOR_REGISTRY,
    EXECUTOR_REGISTRY,
    RLTrainer,
    TRAINER_REGISTRY,
)
from dl_core.core.registry import print_registry_info
from dl_core.preflight import static_preflight, trainer_spec
from dl_core.sweep.template import ensure_tracking_experiment_name
from dl_core.utils.artifact_manager import load_launch_config as _load_run_config
from dl_core.utils.config_names import resolve_config_run_name
from dl_core.utils.config_validator import validate_config
from dl_core.utils.logging import setup_logging


def _component_path(component_class: type[Any]) -> str:
    """Return a fully qualified class path."""
    return f"{component_class.__module__}.{component_class.__name__}"


def _print_component_list(title: str, entries: list[str]) -> None:
    """Print a component list when entries are present."""
    if not entries:
        return

    print(f"   {title}:")
    for entry in entries:
        print(f"     - {entry}")


def _run_preflight(
    config: dict[str, Any],
    *,
    config_path: Path,
    mode: str,
    run_name: str,
) -> None:
    """Inspect ordinary components statically or run the existing RL setup check."""
    tracking_config = config.get("tracking", {})
    if not isinstance(tracking_config, dict):
        tracking_config = {}

    experiment_name = ensure_tracking_experiment_name(
        {
            "tracking": dict(tracking_config),
            "experiment": config.get("experiment", {}),
        },
        config_path=config_path,
    )
    runtime_config = config.get("runtime", {})
    if not isinstance(runtime_config, dict):
        raise ValueError("'runtime' must be a mapping")
    output_dir = runtime_config.get("output_dir", "artifacts")
    trainer_name, trainer_type, _ = trainer_spec(config)

    trainer_class = TRAINER_REGISTRY.get_class(trainer_type)
    executor_class = EXECUTOR_REGISTRY.get_class(mode)
    accelerator_config = config.get("accelerator", {"type": "cpu"})
    accelerator_type = (
        accelerator_config
        if isinstance(accelerator_config, str)
        else str(accelerator_config.get("type", "cpu"))
    )
    accelerator_class = ACCELERATOR_REGISTRY.get_class(accelerator_type)

    if issubclass(trainer_class, RLTrainer):
        preflight_config = deepcopy(config)
        preflight_config["runtime"] = dict(runtime_config)
        trainer_section = dict(preflight_config.get("trainer", {}))
        trainer_config = dict(trainer_section.get(trainer_name, {}))
        trainer_config["continue_model"] = None
        trainer_section[trainer_name] = trainer_config
        preflight_config["trainer"] = trainer_section

        with TemporaryDirectory(prefix="dl-core-rl-preflight-") as temp_dir:
            preflight_config["runtime"]["output_dir"] = temp_dir
            trainer = TRAINER_REGISTRY.get(trainer_type, preflight_config)
            try:
                trainer.setup()
                environment_entry = (
                    f"{preflight_config['environment']['name']} -> "
                    f"{_component_path(type(trainer.environment))} "
                    f"(observation={trainer.environment.observation_space}, "
                    f"action={trainer.environment.action_space})"
                )
                model_entries = [
                    (
                        f"{name} -> {_component_path(type(model))} "
                        f"({sum(parameter.numel() for parameter in model.parameters()):,} "
                        "params)"
                    )
                    for name, model in trainer.models.items()
                ]
                optimizer_entries = [
                    f"{name} -> {_component_path(type(optimizer))}"
                    for name, optimizer in trainer.optimizers.items()
                ]
                callback_entries = [
                    _component_path(type(callback))
                    for callback in trainer.callbacks.callbacks
                ]
            finally:
                try:
                    trainer.close()
                finally:
                    accelerator = getattr(trainer, "accelerator", None)
                    if accelerator is not None:
                        accelerator.cleanup()

        print("\n✓ RL preflight complete")
        print(f"   Config: {config_path}")
        print(f"   Mode: {mode}")
        print(f"   Run name: {run_name}")
        print(f"   Experiment: {experiment_name}")
        print(f"   Output dir: {output_dir}")
        print(f"   Executor: {mode} -> {_component_path(executor_class)}")
        print(
            f"   Accelerator: {accelerator_type} -> "
            f"{_component_path(accelerator_class)}"
        )
        print(f"   Trainer: {trainer_name} -> {_component_path(trainer_class)}")
        print(f"   Environment: {environment_entry}")
        _print_component_list("Models", model_entries)
        _print_component_list("Optimizers", optimizer_entries)
        _print_component_list("Callbacks", callback_entries)
        print("   No environment steps or training updates were run.")
        return

    components: dict[str, type] = {}
    deferred = static_preflight(config, components=components)

    print("\n✓ Preflight complete")
    print(f"   Config: {config_path}")
    print(f"   Mode: {mode}")
    print(f"   Run name: {run_name}")
    print(f"   Experiment: {experiment_name}")
    print(f"   Output dir: {output_dir}")
    print(f"   Executor: {mode} -> {_component_path(executor_class)}")
    print(f"   Accelerator: {accelerator_type} -> {_component_path(accelerator_class)}")
    print(f"   Trainer: {trainer_name} -> {_component_path(trainer_class)}")
    for path, component in components.items():
        print(f"   {path} -> {_component_path(component)}")
    _print_component_list("Deferred checks", deferred)
    print("   Static checks only. No components were constructed or training started.")


def main() -> int:
    """Main orchestration function for single runs."""
    parser = argparse.ArgumentParser(
        description="Run one training configuration through the configured executor.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run the scaffolded base config
  dl-run --config configs/base.yaml

  # Run with a custom runtime name
  dl-run --config configs/base.yaml --name baseline_debug

  # Validate config and resolve components without starting training
  dl-run --config configs/base.yaml --validate-only

  # Dry-run (show what would be executed)
  dl-run --config configs/base.yaml --dry-run

  # Show registered components
  dl-run --show-registry

Typical first use:
  1. Run dl-init
  2. Implement your dataset wrapper under src/datasets/
  3. Update configs/base.yaml
  4. Run dl-run --config configs/base.yaml --validate-only
  5. Run dl-run --config configs/base.yaml
        """,
    )

    parser.add_argument("-c", "--config", type=str, help="Path to config YAML file")

    parser.add_argument(
        "--name",
        type=str,
        help="Run name (default: runtime.name or config filename without extension)",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["local"],
        default="local",
        help="Execution mode (default: local).",
    )

    # Azure-specific args
    parser.add_argument(
        "--compute",
        type=str,
        help="Executor-specific compute target override when supported.",
    )

    parser.add_argument(
        "--environment",
        type=str,
        default="dl_lab",
        help="Executor-specific environment override (default: dl_lab).",
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate config, resolve components, and exit",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be executed without running",
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    parser.add_argument(
        "--show-registry",
        action="store_true",
        help="Show registered components and exit",
    )

    args = parser.parse_args()
    setup_logging(args.log_level)
    load_builtin_components()
    load_local_components(args.config)

    # Show registry if requested
    if args.show_registry:
        print_registry_info()
        return 0

    # Config required for all other operations
    if not args.config:
        parser.print_help()
        print("\nError: --config is required (unless using --show-registry)")
        return 1

    # Validate config file exists
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        return 1

    # Validate config
    print("Validating configuration...")
    try:
        run_config = (
            _load_run_config(config_path, run_name=args.name)
            if args.name else _load_run_config(config_path)
        )
        run_config["_config_path"] = str(config_path)
    except Exception as exc:
        print(f"✗ Config validation failed: {exc}")
        return 1
    is_valid = validate_config(run_config, verbose=True)

    if not is_valid:
        print("✗ Config validation failed. Aborting.")
        return 1

    try:
        run_name = resolve_config_run_name(run_config, config_path=config_path)
        if not isinstance(run_name, str) or not run_name.strip():
            raise ValueError("Run name must resolve to a nonempty string")
        if args.validate_only:
            _run_preflight(
                run_config,
                config_path=config_path,
                mode=args.mode,
                run_name=run_name,
            )
            return 0
        if "dataset" in run_config:
            static_preflight(run_config)
    except Exception as exc:
        print(f"✗ Preflight failed: {exc}")
        return 1

    # Config log level takes priority over default CLI arg
    # Explicit CLI arg still overrides config
    config_log_level = run_config.get("runtime", {}).get("log_level")
    effective_log_level = config_log_level or args.log_level

    setup_logging(effective_log_level)
    if config_log_level:
        print(f"   Log level: {effective_log_level} (from config)")
    else:
        print(f"   Log level: {effective_log_level} (from CLI)")

    print("\n🚀 Training Run")
    print(f"   Config: {config_path}")
    print(f"   Mode: {args.mode}")
    print(f"   Run name: {run_name}")

    tracking_config = run_config.get("tracking", {})
    if not isinstance(tracking_config, dict):
        tracking_config = {}
    tracking_payload = dict(tracking_config)
    single_run_tracking = {
        "tracking": tracking_payload,
        "experiment": run_config.get("experiment", {}),
    }
    experiment_name = ensure_tracking_experiment_name(
        single_run_tracking,
        config_path=config_path,
    )

    # Create minimal sweep config for executor initialization
    # (executors expect sweep_config even for single runs)
    sweep_config = {
        "tracking": tracking_payload,
        "executor": {"mode": args.mode},
        "accelerator": run_config.get("accelerator", {}),
        "grid": {},  # Empty grid for single run
    }

    # Create executor
    run_id = f"run_{int(time.time())}"

    executor = EXECUTOR_REGISTRY.get(
        args.mode,
        sweep_config,
        experiment_name,
        run_id,
        dry_run=args.dry_run,
        max_workers=1,
        compute_target=args.compute,
        environment_name=args.environment,
    )

    # Execute run
    try:
        success = executor.run(str(config_path), run_name=run_name)

        if success:
            print(f"\n✓ Run '{run_name}' completed successfully")
            return 0
        else:
            print(f"\n✗ Run '{run_name}' failed")
            return 1

    except KeyboardInterrupt:
        if args.mode != "local":
            raise
        print(f"\nRun '{run_name}' stopped")
        return 130
    except Exception as e:
        print(f"\n✗ Execution failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
