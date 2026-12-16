"""Base class for sweep execution backends."""

from importlib import import_module
import logging
import shutil
import sys
import traceback
import yaml
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dl_core.core.base_tracker import BaseTracker
from dl_core.core.registry import TRACKER_REGISTRY
from dl_core.utils.config import load_config, snapshot_config
from dl_core.utils.config_names import resolve_config_run_name
from dl_core.utils.sweep_tracker import SweepTracker


class BaseExecutor(ABC):
    """
    Abstract base class for sweep executors.

    Executors handle the actual execution of sweep runs,
    while sharing config generation logic.
    """

    _finalize_on_exit: bool = False

    def __init__(
        self,
        sweep_config: Dict[str, Any],
        experiment_name: str,
        sweep_id: str,
        dry_run: bool = False,
        tracking_context: Optional[str] = None,
        resume: bool = False,
        **kwargs: Any,
    ):
        """
        Initialize executor.

        Args:
            sweep_config: Full sweep configuration
            experiment_name: Experiment name for this sweep
            sweep_id: Unique identifier for this sweep
            dry_run: If True, print what would be done without executing
            tracking_context: Existing tracker-specific context when resuming
            resume: True if this is resuming an existing sweep
            **kwargs: Legacy runner options accepted for existing executors
        """
        unexpected = set(kwargs) - {"max_workers", "compute_target", "environment_name"}
        if unexpected:
            raise TypeError(f"Unexpected executor options: {', '.join(sorted(unexpected))}")
        self.sweep_config = sweep_config
        self.experiment_name = experiment_name
        self.sweep_id = sweep_id
        self.dry_run = dry_run
        self.tracking_context = tracking_context
        self.resume = resume
        self.completed_runs = []
        self.failed_runs = []
        self.stopped_runs: List[int] = []
        self.claimed_runs: List[int] = []
        self.skipped_runs = []
        self.submitted_runs = []
        self.unknown_runs = []  # Jobs with indeterminate status due to connection issues
        self.logger = logging.getLogger(self.__class__.__name__)
        self.tracking_uri: Optional[str] = None
        self._single_run_name: str | None = None

        # Extract common configs from sweep config (available to all executors)
        self.executor_config = sweep_config.get("executor", {})
        self.run_tracker = self._build_run_tracker()

        # Initialize sweep tracker if sweep_file provided
        self.tracker = None
        if "sweep_file" in sweep_config:
            sweep_path = Path(sweep_config["sweep_file"])
            self.tracker = SweepTracker(
                sweep_path=sweep_path,
                experiment_name=experiment_name,
                sweep_id=sweep_id,
            )

        if self.dry_run:
            self.logger.info("[DRY RUN] Executor initialized in dry-run mode")

    def _build_run_tracker(self) -> BaseTracker:
        """
        Instantiate the configured tracker backend.

        Returns:
            Tracker backend instance for run metadata injection.
        """
        tracking_config = self.sweep_config.get("tracking", {})
        if not isinstance(tracking_config, dict):
            tracking_config = {}

        backend_name = tracking_config.get("backend", "local")
        if not isinstance(backend_name, str) or not backend_name:
            backend_name = "local"

        if not TRACKER_REGISTRY.is_registered(backend_name):
            import_module("dl_core.trackers")

        return TRACKER_REGISTRY.get(backend_name, tracking_config)

    @abstractmethod
    def setup(self, total_runs: int) -> None:
        """
        Setup before running sweep.

        Args:
            total_runs: Total number of runs in sweep
        """
        pass

    @abstractmethod
    def execute_run(
        self,
        run_index: int,
        config_path: Path,
    ) -> Dict[str, Any]:
        """
        Execute a single run.

        Args:
            run_index: Index of this run in sweep
            config_path: Path to the saved config file

        Returns:
            Dictionary with execution results:
            - "success" (bool): True if run succeeded, False otherwise
            - "tracking_run_id" (Optional[str]): External tracker run ID
            - "tracking_run_name" (Optional[str]): External tracker run name
        """
        pass

    def execute_runs_parallel(
        self,
        run_descriptors: List[Tuple[int, Path]],
        max_workers: int,
    ) -> None:
        """
        Execute multiple runs in parallel using ProcessPoolExecutor.

        Standard pattern for all executors:
        1. Each worker reads config from the provided path
        2. Use ProcessPoolExecutor to execute runs in parallel

        Args:
            run_descriptors: List of tuples (run_index, config_path)
            max_workers: Maximum number of parallel workers (default: 4)
        """
        total_runs = len(run_descriptors)

        self.logger.info(
            f"Running {total_runs} runs in parallel (max_workers={max_workers})"
        )

        pool = ProcessPoolExecutor(max_workers=max_workers)
        run_iterator = iter(run_descriptors)
        futures = {}
        aborted = False
        try:
            for _ in range(max_workers):
                try:
                    run_index, config_path = next(run_iterator)
                except StopIteration:
                    break
                future = pool.submit(
                    self._execute_single_run_wrapper, run_index, config_path
                )
                futures[future] = (run_index, config_path)

            while futures:
                future = next(as_completed(futures))
                run_index, config_path = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    self.failed_runs.append(run_index)
                    self._update_tracker(
                        run_index,
                        "failed",
                        config_path,
                        error_message=str(error),
                    )
                    self.logger.error(
                        f"Run {run_index + 1}/{total_runs} failed with exception: {error}"
                    )
                else:
                    if result.get("skipped", False):
                        self.skipped_runs.append(run_index)
                        self.logger.info(f"Run {run_index + 1}/{total_runs} skipped")
                    else:
                        status = self._classify_run_result(result)
                        if status == "completed":
                            self.completed_runs.append(run_index)
                            self.logger.info(
                                f"Run {run_index + 1}/{total_runs} completed successfully"
                            )
                        elif status == "running":
                            self.submitted_runs.append(run_index)
                            self.logger.info(f"Run {run_index + 1}/{total_runs} submitted")
                        elif status == "unknown":
                            self.unknown_runs.append(run_index)
                            self.logger.warning(
                                f"Run {run_index + 1}/{total_runs} status unknown"
                            )
                        elif status == "stopped":
                            self.stopped_runs.append(run_index)
                            self.logger.info(f"Run {run_index + 1}/{total_runs} stopped")
                        else:
                            self.failed_runs.append(run_index)
                            status = "failed"
                            self.logger.error(f"Run {run_index + 1}/{total_runs} failed")
                        self._update_tracker(
                            run_index,
                            status,
                            config_path,
                            result=result,
                        )

                del futures[future]
                try:
                    next_index, next_path = next(run_iterator)
                except StopIteration:
                    continue
                next_future = pool.submit(
                    self._execute_single_run_wrapper, next_index, next_path
                )
                futures[next_future] = (next_index, next_path)
        except KeyboardInterrupt:
            aborted = True
            for future in futures:
                future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            for future, (run_index, config_path) in futures.items():
                if future.cancelled():
                    continue
                if future.done():
                    try:
                        result = future.result()
                    except BaseException as error:
                        status = (
                            self._classify_run_result({"unknown": True})
                            if isinstance(error, KeyboardInterrupt)
                            else "failed"
                        )
                        self._update_tracker(
                            run_index, status, config_path, error_message=str(error)
                        )
                        continue
                    if result.get("skipped", False):
                        continue
                    status = self._classify_run_result(result)
                    self._update_tracker(run_index, status, config_path, result=result)
                else:
                    status = self._classify_run_result({"unknown": True})
                    self._update_tracker(
                        run_index,
                        status,
                        config_path,
                        error_message="Interrupted while run may still be active",
                    )
            raise
        except Exception:
            aborted = True
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            if not aborted:
                pool.shutdown(wait=True)

    def _execute_single_run_wrapper(
        self, run_index: int, config_path: Path
    ) -> Dict[str, Any]:
        """
        Wrapper for executing a single run in parallel mode.

        Subclasses should override the public execute_run method for custom
        execution behavior.

        Args:
            run_index: Run index
            config_path: Path to the saved config file

        Returns:
            Dictionary with execution results (see execute_run for details)
        """
        if not self._claim_run_for_execution(run_index, config_path):
            return {"success": True, "skipped": True}

        # Call execute_run with the config path
        return self.execute_run(run_index, config_path)

    def _claim_run_for_execution(self, run_index: int, config_path: Path) -> bool:
        """
        Claim one sweep run immediately before execution.

        Returns:
            True when execution should proceed, False when another process has
            already claimed or finished the run.
        """
        if self.tracker is None or self.dry_run:
            if not self.dry_run:
                self.claimed_runs.append(run_index)
            return True

        claimed = self.tracker.try_claim_run(
            run_index,
            config_path=str(config_path.resolve()),
            claimable_statuses=tuple(
                self.sweep_config.get("_resume_statuses", ("pending", "failed"))
            ),
        )
        if claimed:
            self.claimed_runs.append(run_index)
        return claimed

    def _update_tracker(
        self,
        run_index: int,
        status: str,
        config_path: Path,
        result: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """
        Persist run status and local artifact metadata to the sweep tracker.

        Args:
            run_index: Sweep run index
            status: Run status
            config_path: Concrete run configuration path
            result: Optional executor result payload
            error_message: Optional failure message
        """
        if self.tracker is None or self.dry_run:
            return

        result = result or {}
        tracking_run_ref = self.run_tracker.build_run_reference(
            result=result,
            run_name=result.get("tracking_run_name"),
            tracking_context=self.tracking_context,
            tracking_uri=self.tracking_uri,
        )
        self.tracker.update_run_status(
            run_index,
            status,
            tracking_run_id=result.get("tracking_run_id"),
            tracking_run_name=result.get("tracking_run_name"),
            tracking_run_ref=tracking_run_ref,
            error_message=error_message,
            config_path=str(config_path.resolve()),
            artifact_dir=result.get("artifact_dir"),
            metrics_summary_path=result.get("metrics_summary_path"),
            metrics_history_path=result.get("metrics_history_path"),
        )

    @abstractmethod
    def teardown(self) -> None:
        """Cleanup after sweep completes."""
        pass

    def get_progress(self) -> Dict[str, int]:
        """Get sweep progress."""
        progress = {
            "completed": len(self.completed_runs),
            "failed": len(self.failed_runs),
            "skipped": len(self.skipped_runs),
            "running": len(self.submitted_runs),
            "unknown": len(self.unknown_runs),
            "total": (
                len(self.completed_runs)
                + len(self.failed_runs)
                + len(self.submitted_runs)
                + len(self.unknown_runs)
                + len(self.stopped_runs)
            ),
        }
        if self.stopped_runs:
            progress["stopped"] = len(self.stopped_runs)
        return progress

    def _classify_run_result(self, result: Dict[str, Any]) -> str:
        """Map one execution result to a sweep-tracker status."""
        if result.get("stopped", False):
            return "stopped"
        return "completed" if result.get("success", False) else "failed"

    def _after_run_execution(
        self, run_descriptors: List[Tuple[int, Path]]
    ) -> None:
        """Allow an executor to finish run-level work before sweep teardown."""
        pass

    # High-level execution methods

    def _execute_runs(
        self, run_descriptors: List[Tuple[int, Path]], max_workers: int
    ) -> None:
        """Dispatch runs; local executors override this with process supervision."""
        if max_workers > 1:
            self.execute_runs_parallel(run_descriptors, max_workers)
            return

        for run_index, config_path in run_descriptors:
            if not self._claim_run_for_execution(run_index, config_path):
                self.skipped_runs.append(run_index)
                self.logger.info(f"Run {run_index + 1}/{len(run_descriptors)} skipped")
                continue
            try:
                result = self.execute_run(run_index, config_path)
            except KeyboardInterrupt:
                status = self._classify_run_result({"unknown": True})
                self._update_tracker(
                    run_index, status, config_path,
                    error_message="Interrupted before the run completed",
                )
                if status == "unknown":
                    self.unknown_runs.append(run_index)
                else:
                    self.failed_runs.append(run_index)
                raise
            except Exception as error:
                self.failed_runs.append(run_index)
                self._update_tracker(
                    run_index, "failed", config_path, error_message=str(error)
                )
                self.logger.error(
                    f"Run {run_index + 1}/{len(run_descriptors)} failed with exception: {error}"
                )
                continue
            status = self._classify_run_result(result)
            if status == "completed":
                self.completed_runs.append(run_index)
            elif status == "running":
                self.submitted_runs.append(run_index)
            elif status == "unknown":
                self.unknown_runs.append(run_index)
            elif status == "stopped":
                self.stopped_runs.append(run_index)
            else:
                self.failed_runs.append(run_index)
                status = "failed"
            try:
                self._update_tracker(run_index, status, config_path, result=result)
            except Exception:
                self.logger.exception(
                    f"Could not record run {run_index} with tracking ID "
                    f"{result.get('tracking_run_id')}; aborting without retry"
                )
                raise

    def run_sweep(
        self, run_descriptors: List[Tuple[int, Path]], max_workers: int = 1
    ) -> Dict[str, int]:
        """
        Execute a complete sweep with multiple run configurations.

        This is the main entry point for sweep execution. It handles:
        - Setup
        - Parallel or sequential execution based on max_workers
        - Teardown
        - Progress tracking

        Args:
            run_descriptors: List of tuples (run_index, config_path)
            max_workers: Maximum number of parallel workers (default: 1, sequential)

        Returns:
            Counts for completed, failed, skipped, running, unknown, and total runs

        Example:
            executor = LocalExecutor(sweep_config, "experiment", "sweep_123", dry_run=False)
            config_paths = [(0, Path("config_0.yaml")), (1, Path("config_1.yaml"))]
            result = executor.run_sweep(config_paths, max_workers=4)
            print(f"Completed: {result['completed']}/{result['total']}")
        """
        total_runs = len(run_descriptors)

        if self.dry_run:
            self.logger.info(f"[DRY RUN] Would execute {total_runs} runs")
            self.logger.info(
                f"[DRY RUN] Execution mode: {'parallel' if max_workers > 1 else 'sequential'}"
            )
            if max_workers > 1:
                self.logger.info(f"[DRY RUN] Max workers: {max_workers}")

        executor_finalized = False
        tracker_finalized = False
        try:
            # Setup executor
            self.setup(total_runs)

            if not self.dry_run:
                tracker_state = self.run_tracker.setup_sweep(
                    experiment_name=self.experiment_name,
                    sweep_id=self.sweep_id,
                    sweep_config=self.sweep_config,
                    total_runs=total_runs,
                    tracking_context=self.tracking_context,
                    tracking_uri=self.tracking_uri,
                    resume=self.resume,
                )
                self.tracking_context = tracker_state.get(
                    "tracking_context",
                    self.tracking_context,
                )
                self.tracking_uri = tracker_state.get("tracking_uri", self.tracking_uri)

            # Initialize sweep tracker (only if not resuming - avoid overwriting existing data)
            if self.tracker and not self.dry_run and not self.resume:
                selected_indices = self.sweep_config.get(
                    "_selected_run_indices",
                    [run_index for run_index, _ in run_descriptors],
                )
                grid_total = self.sweep_config.get(
                    "_grid_total_runs", max(selected_indices, default=-1) + 1
                )
                self.tracker.initialize_sweep(
                    total_runs=grid_total,
                    user=self.sweep_config.get("user", "unknown"),
                    tracking_context=self.tracking_context,
                    tracking_uri=self.tracking_uri,
                    tracking_backend=self.run_tracker.get_backend_name(),
                    metrics_source_backend=self.run_tracker.get_metrics_source_name(),
                    metadata={
                        "base_config": self.sweep_config.get("base_config"),
                        "executor": self.__class__.__name__,
                    },
                    selected_run_indices=selected_indices,
                    selected_run_names=self.sweep_config.get("_selected_run_names"),
                )

            self._execute_runs(run_descriptors, max_workers)

            self._after_run_execution(run_descriptors)

            # Teardown
            executor_finalized = True
            self.teardown()
            if not self.dry_run:
                tracker_finalized = True
                self.run_tracker.teardown_sweep()

            # Return progress
            return self.get_progress()

        except Exception as e:
            self.logger.error(f"Sweep execution failed: {e}")
            traceback.print_exc()
            if not self.dry_run and not tracker_finalized:
                tracker_finalized = True
                self.run_tracker.teardown_sweep()
            raise
        finally:
            try:
                if self._finalize_on_exit:
                    try:
                        if not executor_finalized:
                            self.teardown()
                    finally:
                        if not self.dry_run and not tracker_finalized:
                            self.run_tracker.teardown_sweep()
            finally:
                if self.tracker is not None:
                    self.tracker.cleanup_lock_file()

    def run(self, config_path: str, run_name: Optional[str] = None) -> bool:
        """
        Execute a single run configuration (non-sweep mode).

        This is useful for:
        - Testing a single configuration
        - Debugging
        - Running a specific experiment without sweep setup

        Args:
            config_path: Path to the configuration YAML file
            run_name: Optional name for the run (default: config filename without extension)

        Returns:
            True if run succeeded, False otherwise

        Example:
            executor = LocalExecutor({}, "experiment", "run_001", dry_run=False)
            success = executor.run("path/to/config.yaml", run_name="test_run")
        """
        executor_finalized = False
        try:
            # Load config from file
            config_file = Path(config_path)
            if not config_file.exists():
                self.logger.error(f"Config file not found: {config_path}")
                return False

            run_name = run_name or resolve_config_run_name(
                load_config(config_file), config_path=config_file
            )
            self._single_run_name = run_name

            if self.dry_run:
                self.logger.info(f"[DRY RUN] Would execute single run: {run_name}")
                self.logger.info(f"[DRY RUN] Config file: {config_path}")

            # Setup for single run
            self.setup(total_runs=1)

            # Execute single run
            run_index = 0

            if not self.dry_run:
                self.logger.info(f"Executing single run: {run_name}")
                self.logger.info(f"Config file: {config_path}")

            # Execute (pass the config path)
            result = self.execute_run(run_index, config_file)
            success = result.get("success", False)

            # Teardown
            executor_finalized = True
            self.teardown()

            if success:
                if self.dry_run:
                    self.logger.info(f"[DRY RUN] Would complete run '{run_name}'")
                else:
                    self.logger.info(f"✓ Run '{run_name}' completed successfully")
            else:
                if self.dry_run:
                    self.logger.info(f"[DRY RUN] Simulated run '{run_name}'")
                else:
                    self.logger.error(f"✗ Run '{run_name}' failed")

            return success

        except Exception as e:
            self.logger.error(f"Single run execution failed: {e}")
            traceback.print_exc()
            return False
        finally:
            self._single_run_name = None
            if self._finalize_on_exit and not executor_finalized:
                self.teardown()

    # Common helper methods for config management

    def create_sweep_config_directory(self) -> Path:
        """
        Create sweep-specific directory for storing run configs.

        Returns:
            Path to the config directory

        Example:
            If sweep_file = "experiments/lr_sweep.yaml"
            Returns: "experiments/lr_sweep/"
        """
        sweep_file = self.sweep_config.get("sweep_file", "")
        if sweep_file:
            sweep_path = Path(sweep_file)
            # Create directory with sweep name (without .yaml extension)
            config_dir = sweep_path.parent / sweep_path.stem
        else:
            # Fallback to generic sweep_configs directory
            config_dir = Path("sweep_configs") / self.sweep_id

        if self.dry_run:
            self.logger.info(f"[DRY RUN] Would create directory: {config_dir}")
        else:
            config_dir.mkdir(parents=True, exist_ok=True)

        return config_dir

    def save_run_config(
        self,
        config: Dict[str, Any],
        run_index: int,
        config_dir: Optional[Path] = None,
        run_name: Optional[str] = None,
    ) -> Path:
        """
        Save run configuration to a file.

        Note: For parallel execution, use grid_utils.generate_and_save_run_configs().
        This method is mainly used for sequential execution and custom executors.

        Args:
            config: Run configuration to save
            run_index: Index of the run
            config_dir: Directory to save config (created if None)
            run_name: Optional run name to use for filename (defaults to run_{index})

        Returns:
            Path to the saved config file
        """
        if config_dir is None:
            config_dir = self.create_sweep_config_directory()

        # Use run_name if provided, otherwise use run_index
        if run_name:
            config_file = f"{run_name}.yaml"
        else:
            config_file = f"run_{run_index:03d}.yaml"

        config_path = config_dir / config_file

        if self.dry_run:
            self.logger.debug(f"[DRY RUN] Would save config to: {config_path}")
        else:
            with open(config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(snapshot_config(config), f, sort_keys=False)

        return config_path

    def cleanup_config_directory(self, config_dir: Path) -> None:
        """
        Clean up generated config directory.

        Args:
            config_dir: Directory to remove
        """
        if config_dir.exists():
            try:
                shutil.rmtree(config_dir)
                self.logger.info(f"Cleaned up {config_dir}/")
            except Exception as e:
                self.logger.warning(f"Failed to clean up config files: {e}")

    def generate_run_name(self, run_config: Dict[str, Any], run_index: int) -> str:
        """
        Generate a descriptive run name from the grid parameters.

        Note: For parallel execution, use grid_utils.generate_and_save_run_configs().
        This method is mainly used for sequential execution and custom executors.

        Args:
            run_config: Complete run configuration
            run_index: Run index

        Returns:
            Descriptive run name showing what varies in this run
        """
        tracking_config = self.sweep_config.get("tracking", {})
        run_name_template = tracking_config.get("run_name_template")

        if run_name_template:
            # Use ConfigBuilder to generate run name from template
            # Import here to avoid circular dependency at module load time
            from dl_core.sweep.config import ConfigBuilder

            builder: ConfigBuilder = ConfigBuilder(self.sweep_config)
            run_name = builder._generate_run_name_from_template(
                run_config, run_name_template
            )
            return run_name

        # Default behavior: generate from grid parameters
        grid = self.sweep_config.get("grid", {})
        if not grid:
            return f"run_{run_index:03d}"

        # Extract values for grid parameters from config
        parts = []
        for param_path in grid.keys():
            # Navigate config to get the value
            keys = param_path.split(".")
            value: Any = run_config
            try:
                for key in keys:
                    if isinstance(value, list):
                        # Handle list indexing (e.g., "model.0.name")
                        value = value[int(key)]  # type: ignore
                    else:
                        value = value[key]  # type: ignore

                # Format the parameter name and value
                param_name = keys[-1]  # Last part of the path
                if isinstance(value, float):
                    parts.append(f"{param_name}_{value:.1e}")
                else:
                    parts.append(f"{param_name}_{value}")
            except (KeyError, IndexError, TypeError, ValueError):
                continue

        # Add seed if present
        seed = run_config.get("seed")
        if seed is not None:
            parts.append(f"seed_{seed}")

        return "_".join(parts) if parts else f"run_{run_index:03d}"

    def build_command(
        self, config_path: str, run_config: Optional[Dict[str, Any]] = None
    ) -> list[str]:
        """
        Build command to execute a run based on accelerator configuration.

        If run_config is not provided, reads it from config_path to determine accelerator settings.
        The sweep runner copies sweep-level accelerator into each run config.

        Args:
            config_path: Path to the saved config file
            run_config: Optional run configuration (if not provided, will be loaded from config_path)

        Returns:
            Command as list of strings (e.g., ["python", "-m", "dl_core.worker", ...])

        Note:
            For multi-GPU training, uses torchrun with --nproc_per_node based on devices.
            Subclasses can override this method for custom command building (e.g., Azure returns string).
        """
        # Load config if not provided
        if run_config is None:
            run_config = load_config(config_path)

        # Read accelerator from top-level (accelerator is a standalone component now)
        accelerator_config = run_config.get("accelerator", {}) if run_config else {}
        if isinstance(accelerator_config, str):
            accelerator_config = {"type": accelerator_config}
        accelerator_type = accelerator_config.get("type", "cpu")

        # Get log level from runtime config
        log_level = (
            run_config.get("runtime", {}).get("log_level", "INFO")
            if run_config
            else "INFO"
        )

        if accelerator_type == "multi_gpu":
            # Get number of GPUs from devices list
            devices = accelerator_config.get("devices", [0])
            if isinstance(devices, list):
                nproc = len(devices)
            else:
                nproc = 1

            # Use torchrun for multi-GPU training
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc_per_node={nproc}",
                "--standalone",
                "-m",
                "dl_core.worker",
                "-c",
                config_path,
                "--log-level",
                log_level,
            ]
        else:
            # Single GPU or CPU - use regular python
            cmd = [
                sys.executable,
                "-m",
                "dl_core.worker",
                "-c",
                config_path,
                "--log-level",
                log_level,
            ]

        if run_config.get("_config_path"):
            # Keep project discovery independent of the artifact output location.
            cmd.extend(["--source-config", str(run_config["_config_path"])])
        return cmd

    def inject_tracking_params(
        self,
        config: Dict[str, Any],
        tracking_context: Optional[str] = None,
        tracking_uri: Optional[str] = None,
        run_name: Optional[str] = None,
    ) -> None:
        """
        Inject generic tracking metadata into config.

        Args:
            config: Configuration to modify (modified in-place)
            tracking_context: Tracker-specific sweep or parent identifier
            tracking_uri: Tracker endpoint or workspace URI
            run_name: Name for the run
        """
        self.run_tracker.inject_tracking_config(
            config,
            run_name=run_name,
            tracking_context=tracking_context,
            tracking_uri=tracking_uri,
        )

        # Inject sweep_file for artifact directory structure
        if "sweep_file" in self.sweep_config:
            config["sweep_file"] = self.sweep_config["sweep_file"]
        else:
            config.pop("sweep_file", None)
