"""Main sweep runner with pluggable executors."""

import argparse
import csv
import fnmatch
import json
import sys
import time
import yaml
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dl_core import load_builtin_components, load_local_components
from dl_core.core import EXECUTOR_REGISTRY
from dl_core.utils.config import (
    Config,
    ensure_launchable,
    load_composed,
    load_yaml,
    resolve_config,
    resolve_value,
    snapshot_config,
)
from dl_core.utils.logging import setup_logging
from dl_core.utils.sweep_tracker import SweepTracker
from .config import ConfigBuilder
from .config.config_utils import deep_get
from .template import (
    TemplateError,
    ensure_tracking_experiment_name,
    load_user_sweep,
)


def _validate_run(config: dict) -> None:
    """Check dispatch settings and preflight training configs without building them."""
    executor = config.get("executor") or {}
    if not isinstance(executor, dict):
        raise ValueError("executor must be a mapping")
    workers = executor.get("max_workers", 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("executor.max_workers must be a positive integer")
    name = executor.get("name")
    if name is not None and not isinstance(name, str):
        raise ValueError("executor.name must be a string")
    if name and EXECUTOR_REGISTRY.is_registered(name):
        validate_resources = getattr(EXECUTOR_REGISTRY.get_class(name), "validate_resources", None)
        if validate_resources is not None:
            validate_resources(config)
    if not executor.get("command") and ("models" in config or "dataset" in config):
        from dl_core.preflight import static_preflight
        from dl_core.utils.config_validator import ConfigValidator

        validator = ConfigValidator("<sweep>")
        if not validator.validate(config):
            raise ValueError("\n".join(validator.errors))
        static_preflight(config)


def generate_all_run_configs(
    sweep_config: Dict[str, Any], base_config: Dict[str, Any]
) -> Tuple[ConfigBuilder, List[Dict[str, Any]]]:
    """
    Generate all run configs from sweep config.

    Args:
        sweep_config: Sweep configuration
        base_config: Base training configuration

    Returns:
        Tuple of ConfigBuilder and list of complete run configurations
    """
    builder = ConfigBuilder(sweep_config)
    configs = builder.generate_run_configs(base_config, preflight=_validate_run)
    return builder, configs


def get_config_output_dir(sweep_config: Dict[str, Any], sweep_id: str) -> Path:
    """Determine directory for storing generated run configs."""
    sweep_file = sweep_config.get("sweep_file", "")
    if sweep_file:
        sweep_path = Path(sweep_file)
        return sweep_path.parent / sweep_path.stem
    return Path("sweep_configs") / sweep_id


def _build_preview_rows(
    builder: ConfigBuilder,
    prepared_configs: List[Tuple[int, Dict[str, Any], str]],
) -> list[dict[str, Any]]:
    """Build preview rows from expanded run configs."""
    rows: list[dict[str, Any]] = []

    for run_index, run_config, run_name in prepared_configs:
        run_config = snapshot_config(run_config)
        row: dict[str, Any] = {
            "index": run_index,
            "run_name": run_name,
            "seed": run_config.get("seed"),
        }
        for column in builder.grid_paths:
            try:
                row[column] = deep_get(run_config, column)
            except KeyError:
                row[column] = None
        rows.append(row)

    return rows


def _stringify_preview_value(value: Any) -> str:
    """Return a compact string form for one preview value."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _render_preview_table(rows: list[dict[str, Any]]) -> str:
    """Render preview rows as a simple text table."""
    if not rows:
        return "No sweep runs were generated."

    columns = list(rows[0].keys())
    widths = {column: len(column) for column in columns}
    for row in rows:
        for column in columns:
            widths[column] = max(
                widths[column],
                len(_stringify_preview_value(row[column])),
            )

    header = " | ".join(column.ljust(widths[column]) for column in columns)
    separator = "-+-".join("-" * widths[column] for column in columns)
    body = [
        " | ".join(
            _stringify_preview_value(row[column]).ljust(widths[column])
            for column in columns
        )
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _export_preview_rows(output_path: Path, rows: list[dict[str, Any]]) -> None:
    """Write preview rows to CSV or JSON based on file extension."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".json":
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
        return

    if output_path.suffix != ".csv":
        raise ValueError("Preview export path must end with .csv or .json")

    fieldnames = list(rows[0].keys()) if rows else ["index", "run_name", "seed"]
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: _stringify_preview_value(value)
                    for key, value in row.items()
                }
            )


def _filter_prepared_configs(
    prepared_configs: List[Tuple[int, Dict[str, Any], str]],
    only_patterns: list[str],
    skip_patterns: list[str],
) -> List[Tuple[int, Dict[str, Any], str]]:
    """Filter prepared configs by run-name glob patterns."""
    filtered_configs = []
    for prepared_config in prepared_configs:
        _, _, run_name = prepared_config
        if only_patterns and not any(
            fnmatch.fnmatch(run_name, pattern) for pattern in only_patterns
        ):
            continue
        if skip_patterns and any(
            fnmatch.fnmatch(run_name, pattern) for pattern in skip_patterns
        ):
            continue
        filtered_configs.append(prepared_config)
    return filtered_configs


def main() -> int:
    """Main sweep runner entry point."""
    parser = argparse.ArgumentParser(
        description="Generate run configs from a sweep file and execute them.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  dl-sweep experiments/lr_sweep.yaml\n"
            "  dl-sweep experiments/lr_sweep.yaml --preview\n"
            "  dl-sweep experiments/lr_sweep.yaml --export sweep_preview.csv\n"
            "  dl-sweep experiments/lr_sweep.yaml --only '*seed_2025*'\n"
            "  dl-sweep experiments/lr_sweep.yaml --dry-run\n"
            "  dl-sweep experiments/lr_sweep.yaml --resume\n"
            "  dl-sweep experiments/lr_sweep.yaml --resume-failed\n"
            "  dl-sweep experiments/lr_sweep.yaml --resume-stopped\n"
            "  dl-sweep experiments/lr_sweep.yaml --resume-all\n"
            "  dl-sweep --sweep experiments/lr_sweep.yaml  # compatibility alias\n\n"
            "The sweep file normally lives under experiments/ and points at\n"
            "configs/base.yaml via base_config.\n\n"
            "Azure note:\n"
            "  Set executor.command in the sweep config when Azure should run\n"
            "  a custom script instead of the default dl_core.worker command."
        ),
    )

    parser.add_argument(
        "sweep_path",
        nargs="?",
        help="Path to sweep YAML file",
    )
    parser.add_argument(
        "--sweep",
        dest="sweep_flag",
        type=str,
        help="Path to sweep YAML file (backward-compatible alias)",
    )

    parser.add_argument(
        "--executor",
        type=str,
        choices=["local"],
        help="Execution executor (overrides executor.name in the sweep config).",
    )

    # Azure-specific args (override executor config)
    parser.add_argument(
        "--compute",
        type=str,
        help="Executor-specific compute target override when supported.",
    )

    parser.add_argument(
        "--environment",
        type=str,
        help="Executor-specific environment override when supported.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be run without executing",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Print the expanded sweep matrix and exit without executing",
    )
    parser.add_argument(
        "--export",
        type=str,
        help="Write the expanded sweep matrix to a .csv or .json file and exit",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Keep only run names matching this glob pattern. Repeatable.",
    )
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        help="Skip run names matching this glob pattern. Repeatable.",
    )

    parser.add_argument(
        "--max-workers",
        type=int,
        help="Maximum parallel workers (defaults to executor.max_workers or 1)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    resume_flags = parser.add_mutually_exclusive_group()
    resume_flags.add_argument(
        "--resume",
        dest="resume_statuses",
        action="store_const",
        const=("pending",),
        help="Resume pending local runs (other executors retain failed + pending)",
    )
    for flag, statuses, help_text in (
        ("--resume-failed", ("failed",), "Resume failed local runs only"),
        ("--resume-stopped", ("stopped",), "Resume stopped local runs only"),
        ("--resume-all", ("pending", "failed", "stopped"), "Resume pending, failed and stopped local runs"),
    ):
        resume_flags.add_argument(
            flag, dest="resume_statuses", action="store_const", const=statuses,
            help=help_text,
        )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing sweep data without prompting (fresh sweeps only)",
    )

    args = parser.parse_args()
    is_resume = args.resume_statuses is not None
    if is_resume and args.overwrite:
        parser.error("--overwrite cannot be used with a resume flag")
    if args.sweep_path and args.sweep_flag and args.sweep_path != args.sweep_flag:
        parser.error("Pass the sweep file either positionally or with --sweep.")
    sweep_arg = args.sweep_flag or args.sweep_path
    if not sweep_arg:
        parser.error("Provide a sweep file as a positional argument or with --sweep.")

    setup_logging(args.log_level)
    load_builtin_components()
    load_local_components(sweep_arg)

    # Load sweep config
    sweep_path = Path(sweep_arg)
    if not sweep_path.exists():
        print(f"Error: Sweep file not found: {sweep_path}")
        return 1

    launch = None
    sweep_id = f"sweep_v2_{time.time_ns()}"
    try:
        sweep_config = load_user_sweep(sweep_path)
        sweep_config["sweep_file"] = str(sweep_path)
        sweep_config["_cli_overrides"] = {
            key: value
            for key, value in (
                ("executor.name", args.executor),
                ("executor.compute_target", args.compute),
                ("executor.environment_name", args.environment),
                ("executor.max_workers", args.max_workers),
            )
            if value is not None
        }
        experiment_name = ensure_tracking_experiment_name(
            sweep_config, config_path=sweep_path
        )
        if is_resume:
            temp_tracker = SweepTracker(sweep_path, experiment_name, "temp")
            if not temp_tracker.json_path.exists():
                print(f"Error: Cannot resume - sweep tracking file not found: {temp_tracker.json_path}")
                return 1
            # Tracker writes use atomic replacement. Read a single consistent
            # snapshot without creating a lock file in preview mode.
            sweep_data = json.loads(temp_tracker.json_path.read_text(encoding="utf-8"))
            if not sweep_data:
                print("Error: Cannot resume - sweep tracking data is empty")
                return 1
            original_id = sweep_data.get("sweep_id", "")
            if original_id.startswith("sweep_v2_"):
                if not original_id.removeprefix("sweep_v2_").isdigit():
                    raise ValueError("Invalid original sweep identifier")
                sweep_id = original_id
                launch = load_yaml(temp_tracker.json_path.parent / "launch" / f"{original_id}.yaml")
                names = {
                    str(index): name
                    for index, name in launch["sweep"]["_selected_run_names"].items()
                }
                if (
                    names != sweep_data.get("selected_run_names")
                    or set(names.values()) != set(launch["runs"])
                ):
                    raise ValueError("Cannot resume - selected runs differ from the launch snapshot")
                # Keep the previous safety check for explicit changes to the grid.
                # Editing a preset or base definition must never change a retry.
                if sweep_config.get("grid") != launch["sweep"].get("grid"):
                    base = load_composed(
                        sweep_config["base_config"],
                        template_presets=sweep_config.get("preset_configs"),
                    )
                    builder, current = generate_all_run_configs(sweep_config, base)
                    names = {name for _, _, name in builder.prepare_configs(current)}
                    if set(launch["runs"]) - names:
                        raise ValueError("Cannot resume - selected run names changed")
                sweep_config = launch["sweep"]
                sweep_config["sweep_file"] = str(sweep_path)
                experiment_name = sweep_data["experiment_name"]

        if launch is None:
            base_config = load_composed(
                sweep_config["base_config"],
                template_presets=sweep_config.get("preset_configs"),
            )
            builder, all_configs = generate_all_run_configs(sweep_config, base_config)
            total_runs = len(all_configs)
            tracking = sweep_config.get("tracking") or {}
            for field in ("experiment_name", "sweep_name"):
                template = tracking.get(field)
                if isinstance(template, str) and "${" in template and all_configs:
                    names = {resolve_value(config, template) for config in all_configs}
                    if len(names) != 1 or not isinstance(next(iter(names)), str):
                        raise ValueError(f"tracking.{field} must be one static name for the sweep")
                    tracking[field] = names.pop()
            experiment_name = tracking.get("experiment_name", experiment_name)
        else:
            builder = ConfigBuilder({"grid": dict.fromkeys(launch["columns"])})
            all_configs = []
            for name, values in launch["runs"].items():
                run = Config(values)
                run.sources = launch["sources"][name]
                if run["runtime"]["name"] != name:
                    raise ValueError("Launch snapshot and run name disagree")
                resolved = resolve_config(run)
                _validate_run(resolved)
                all_configs.append(resolved)
            total_runs = sweep_config["_grid_total_runs"]

        if all_configs:
            config_log_level = (all_configs[0].get("runtime") or {}).get("log_level")
            if config_log_level:
                setup_logging(config_log_level)
                print(f"   Log level: {config_log_level} (from config)")
    except (KeyError, TypeError, ValueError, OSError, TemplateError, yaml.YAMLError) as error:
        print(f"Error: {error}")
        return 1

    # Resume policy depends on the expanded executor, including CLI overrides.
    executor_name = args.executor or (
        (all_configs[0].get("executor") or {}).get("name") if all_configs else None
    )
    if not args.executor and any(
        (config.get("executor") or {}).get("name") != executor_name
        for config in all_configs
    ):
        parser.error(
            "Sweep contains mixed executor names; use --executor local to "
            "select one executor for all runs."
        )
    local_execution = executor_name == "local"
    if is_resume and not local_execution and args.resume_statuses != ("pending",):
        parser.error("--resume-failed, --resume-stopped and --resume-all require a local executor")
    resume_statuses = (
        args.resume_statuses if local_execution else ("failed", "pending")
    )
    if is_resume and local_execution:
        sweep_config["_resume_statuses"] = resume_statuses

    # All resume flags preserve existing tracking and the original selection.
    resume_tracking_context = None
    if is_resume:
        # Extract tracking context from existing sweep
        resume_tracking_context = sweep_data.get("tracking_context")
        if resume_tracking_context:
            print(
                f"   Resuming under existing tracking context: "
                f"{resume_tracking_context}"
            )

        # A different count can mean an older filtered sweep renumbered its runs.
        # Never guess which configuration belongs to a tracked index.
        tracked_total = sweep_data.get("total_runs")
        if tracked_total is not None and tracked_total != total_runs:
            print(
                f"Error: Cannot resume - sweep has {total_runs} runs but tracking "
                f"file has {tracked_total}. Check for an older filtered sweep "
                "or a changed sweep configuration."
            )
            return 1

        selected_indices = sweep_data.get("selected_run_indices")
        if selected_indices is None:
            selected_indices = list(range(total_runs))
        if (
            not isinstance(selected_indices, list)
            or any(
                type(index) is not int or index < 0 or index >= total_runs
                for index in selected_indices
            )
            or len(selected_indices) != len(set(selected_indices))
        ):
            print("Error: Cannot resume - tracking file has invalid selected run indices")
            return 1
        selected_set = set(selected_indices)
        selected_names = sweep_data.get("selected_run_names")
        prepared_by_name = None
        if selected_names is None:
            # Existing trackers still refer to the pre-release run filenames.
            sweep_config["_legacy_run_names"] = True
        if selected_names is not None:
            expected_keys = {str(index) for index in selected_indices}
            if (
                not isinstance(selected_names, dict)
                or set(selected_names) != expected_keys
                or any(not isinstance(name, str) or not name for name in selected_names.values())
                or len(set(selected_names.values())) != len(selected_names)
            ):
                print("Error: Cannot resume - tracking file has invalid run names")
                return 1
            if launch is not None:
                prepared_by_name = {config["runtime"]["name"]: config for config in all_configs}
            else:
                try:
                    prepared_by_name = {
                        name: config for _, config, name in builder.prepare_configs(all_configs)
                    }
                except ValueError as error:
                    print(f"Error: Cannot resume - {error}")
                    return 1
            missing_names = set(selected_names.values()) - set(prepared_by_name)
            if missing_names:
                print(
                    "Error: Cannot resume - selected run names changed: "
                    f"{', '.join(sorted(missing_names))}. Start a fresh sweep instead."
                )
                return 1

        # Only the original selection may be retried. Missing unselected rows
        # are not pending runs, even though they belong to the full grid.
        rows = sweep_data.get("runs", {})
        failed_runs = [
            index for index in selected_indices
            if rows.get(str(index), {}).get("status") == "failed"
        ]
        pending_runs = [
            index for index in selected_indices
            if rows.get(str(index), {}).get("status", "pending") == "pending"
        ]
        stopped_runs = [
            int(index) for index, run in sweep_data.get("runs", {}).items()
            if int(index) in selected_set and run.get("status") == "stopped"
        ]
        runs_by_status = {
            "pending": pending_runs, "failed": failed_runs, "stopped": stopped_runs,
        }
        resume_runs = sorted(
            index for status in resume_statuses for index in runs_by_status[status]
        )
        resume_label = ", ".join(resume_statuses) if local_execution else "failed or pending"

        if not resume_runs:
            statuses = [
                run.get("status")
                for index, run in sweep_data.get("runs", {}).items()
                if int(index) in selected_set
            ]
            running = statuses.count("running")
            unknown = statuses.count("unknown")
            if running or unknown:
                unresolved_indices = [
                    index
                    for index, run in sweep_data.get("runs", {}).items()
                    if int(index) in selected_set
                    and run.get("status") in {"running", "unknown"}
                ]
                print(
                    f"No {resume_label} runs to resume. "
                    f"{running} running and {unknown} unknown run(s) remain; "
                    f"check runs {unresolved_indices} in {temp_tracker.json_path} "
                    "and reconcile them before retrying."
                )
                return 3 if unknown and not local_execution else 0
            print(
                f"No {resume_label} runs to resume."
                + (" All runs are completed!" if not local_execution else "")
            )
            return 0

        # A run may have moved within the grid, but its tracker row stays put.
        if prepared_by_name is not None:
            prepared_configs = []
            for index in resume_runs:
                name = selected_names[str(index)]
                config = prepared_by_name[name]
                if launch is None:
                    config["_sweep_run_index"] = index
                prepared_configs.append((index, config, name))
            all_configs = [config for _, config, _ in prepared_configs]
        else:
            # Older unfiltered trackers have no run-name map.
            filtered_configs = []
            for idx, cfg in enumerate(all_configs):
                if idx in resume_runs:
                    cfg["_sweep_run_index"] = idx
                    filtered_configs.append(cfg)
            all_configs = filtered_configs
            prepared_configs = None

        print(f"\n🔄 Resuming Sweep: {sweep_path.name}")
        for status in resume_statuses:
            indices = runs_by_status[status]
            print(f"   {status.capitalize()} runs: {len(indices)} {indices}")
        print(f"   Total to run: {len(resume_runs)}")
    else:
        print(f"\n🚀 Sweep: {sweep_path.name}")
        print(f"   Total runs: {total_runs}")

    if not is_resume or prepared_configs is None:
        try:
            prepared_configs = builder.prepare_configs(all_configs)
        except ValueError as error:
            print(f"Error: {error}")
            return 1
    prepared_configs = _filter_prepared_configs(
        prepared_configs,
        args.only,
        args.skip,
    )
    if not prepared_configs:
        print("No sweep runs matched the requested filters.")
        return 0 if local_execution or not is_resume else 1

    if args.only or args.skip:
        print(f"   Filtered runs: {len(prepared_configs)}/{len(all_configs)}")
    all_configs = [run_config for _, run_config, _ in prepared_configs]

    if args.preview or args.export:
        preview_rows = _build_preview_rows(builder, prepared_configs)
        if args.preview:
            print("\n📋 Sweep Preview")
            print(_render_preview_table(preview_rows))
        if args.export:
            export_path = Path(args.export)
            _export_preview_rows(export_path, preview_rows)
            print(f"   Exported preview: {export_path}")
        return 0

    if not args.dry_run:
        try:
            ensure_launchable(sweep_config)
            for config in all_configs:
                ensure_launchable(config)
        except ValueError as error:
            print(f"Error: {error}")
            return 1

    if not is_resume:
        tracker_path = SweepTracker(sweep_path, experiment_name, sweep_id).json_path
        if tracker_path.exists() and not args.overwrite:
            if not sys.stdin.isatty():
                print(
                    f"Existing sweep data at {tracker_path}; run interactively "
                    "to confirm overwrite, or use --resume."
                )
                return 1
            try:
                answer = input(
                    f"Existing sweep data at {tracker_path} will be overwritten. "
                    "Continue? [y/N] "
                ).strip().lower()
            except EOFError:
                answer = ""
            if answer not in {"y", "yes"}:
                print("Sweep overwrite cancelled.")
                return 1
        sweep_config["_grid_total_runs"] = total_runs
        sweep_config["_selected_run_indices"] = [
            index for index, _, _ in prepared_configs
        ]
        sweep_config["_selected_run_names"] = {
            index: name for index, _, name in prepared_configs
        }

    # Use selected-run options with the executor name resolved before filtering.
    run_executor_config = dict(all_configs[0].get("executor") or {})
    if not run_executor_config:
        print("Error: Executor config not found in generated run configurations")
        print("Ensure your sweep config includes executor configuration")
        return 1

    if not executor_name:
        print(
            "Error: Executor name not specified (use --executor or include in sweep config)"
        )
        return 1

    # Apply CLI overrides (CLI takes precedence).
    run_executor_config["name"] = executor_name
    if args.compute is not None:
        run_executor_config["compute_target"] = args.compute
    if args.environment is not None:
        run_executor_config["environment_name"] = args.environment
    max_workers = (
        args.max_workers
        if args.max_workers is not None
        else run_executor_config.get("max_workers", 1)
    )
    if type(max_workers) is not int or max_workers < 1:
        print("Error: executor.max_workers must be a positive integer")
        return 1
    run_executor_config["max_workers"] = max_workers
    compute_target = run_executor_config.get("compute_target")
    environment_name = run_executor_config.get("environment_name", "dl_lab")

    # Display executor info
    print(f"   executor: {executor_name}")

    # Update sweep_config with expanded executor config from generated run configs
    # This ensures the executor receives the full expanded config (e.g., datastore_name)
    # rather than unexpanded preset references
    sweep_config["executor"] = run_executor_config

    config_output_dir = get_config_output_dir(sweep_config, sweep_id)
    saved = builder.save_configs(prepared_configs, config_output_dir)
    config_paths = [(index, path) for index, _, path in saved]
    print(f"   Generated configs in: {config_output_dir}")
    if args.dry_run:
        return 0

    if not is_resume:
        # Executors may inject tracking context into the working YAML files.
        # Persist the exact selected inputs separately, keyed to this tracker.
        launch_dir = config_output_dir / "launch"
        launch_dir.mkdir(parents=True, exist_ok=True)
        launch = {
            "columns": list(getattr(builder, "grid_paths", ())),
            "sweep": snapshot_config(sweep_config),
            "runs": {name: snapshot_config(config) for _, config, name in prepared_configs},
            "sources": {
                name: getattr(config, "sources", {}) for _, config, name in prepared_configs
            },
        }
        with (launch_dir / f"{sweep_id}.yaml").open("x", encoding="utf-8") as stream:
            yaml.safe_dump(launch, stream, sort_keys=False)

    # Instantiate executor with determined config
    executor = EXECUTOR_REGISTRY.get(
        executor_name,
        sweep_config,
        experiment_name,
        sweep_id,
        dry_run=args.dry_run,
        max_workers=max_workers,
        compute_target=compute_target,
        environment_name=environment_name,
        tracking_context=resume_tracking_context,
        resume=is_resume,
    )

    # Run sweep using executor - now passing only config paths
    try:
        progress = executor.run_sweep(config_paths, max_workers=max_workers)
        skipped = progress.get("skipped", 0)
        skipped_text = f" ({skipped} already claimed/skipped)" if skipped else ""
        failed = progress.get("failed", 0)
        running = progress.get("running", 0)
        unknown = progress.get("unknown", 0)
        stopped_text = f", {progress.get('stopped', 0)} stopped" if local_execution else ""
        print(
            f"\nSweep finished: {progress['completed']} completed, {failed} failed, "
            f"{running} running, {unknown} unknown{stopped_text}{skipped_text}"
        )
        if is_resume and not args.dry_run:
            sweep_data = temp_tracker.get_sweep_data()
            if not sweep_data:
                raise RuntimeError(
                    f"Sweep tracking data disappeared: {temp_tracker.json_path}"
                )
            statuses = [
                run.get("status")
                for index, run in sweep_data.get("runs", {}).items()
                if int(index) in selected_set
            ]
            if local_execution:
                counts = {status: statuses.count(status) for status in (
                    "pending", "running", "completed", "failed", "stopped", "unknown"
                )}
                print("Sweep history: " + ", ".join(
                    f"{count} {status}" for status, count in counts.items()
                ))
            else:
                failed = statuses.count("failed")
                unknown = statuses.count("unknown")
        if failed:
            return 1
        if unknown:
            return 3
        return 0

    except KeyboardInterrupt:
        if not local_execution:
            raise
        progress = executor.get_progress()
        print(
            f"\nLocal sweep stopped: {progress['completed']} completed, "
            f"{progress['failed']} failed, {progress.get('stopped', 0)} stopped, "
            f"{progress.get('unknown', 0)} unknown"
        )
        return 130
    except Exception as e:
        print(f"\n✗ Sweep failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
