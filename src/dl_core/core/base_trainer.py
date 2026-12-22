"""Shared ordinary training setup, evaluation, diagnostics and artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import traceback
import uuid
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from itertools import islice
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

from dl_core.core import BaseAccelerator, BaseCriterion, BaseModel, BaseWrapper
from dl_core.core.base_callback import Callback, CallbackList
from dl_core.core.config_metadata import config_field
from dl_core.core.base_metric_manager import BaseMetricManager
from dl_core.diagnostics.distributed import collective_site
from dl_core.execution import ExecutionContext, TrainingState, current_context, execution_scope
from dl_core.execution.monitoring import MetricResult, MetricStatus
from dl_core.profiling import (
    begin_batch, begin_evaluation, end_batch, end_evaluation, end_local_evaluation,
    mark_batch, mark_evaluation, observe_batch, observe_inputs, trace_step,
)
from dl_core.utils.config import resolve_config, snapshot_config, write_config_snapshot
from dl_core.utils import (
    MeterTracker,
    set_seeds,
    ArtifactManager,
    ExponentialMovingAverage,
)
from dl_core.utils.config_names import (
    resolve_config_experiment_name,
    resolve_config_run_name,
)
from dl_core.utils.checkpoint_utils import (
    atomic_torch_save,
    find_checkpoint_candidates_local,
)
from dl_core.utils.artifact_manager import select_auto_resume_run_dir

from .components import ComponentDefaults, component_specs
from .optimization import Optimization
from .registry import (
    ACCELERATOR_REGISTRY,
    CALLBACK_REGISTRY,
    DATASET_REGISTRY,
)


class _CheckpointReadError(RuntimeError):
    """Raised when rank zero cannot deserialize a checkpoint payload."""


# Module-level logger
logger = logging.getLogger(__name__)


_INTERRUPT_ENV_KEY = "DL_CORE_INTERRUPT_REASON"


class BaseTrainer(ComponentDefaults, Optimization):
    """Own experiment components and shared operations for ordinary trainers."""

    REQUIRES_EPOCHS = True
    PROGRESS_UNIT = "epoch"
    PROGRESS_UNITS = "epochs"

    CONFIG_FIELDS = [
        config_field(
            "epochs",
            "int",
            "Total number of training epochs to run.",
            required=True,
        ),
        config_field(
            "show_progress",
            "bool",
            "Enable per-epoch tqdm progress bars.",
            default=False,
        ),
        config_field(
            "print_freq",
            "int",
            "How often to log batch-level training updates.",
            default=100,
        ),
        config_field(
            "continue_model",
            "str | None",
            "Checkpoint path to resume full training state from.",
            default=None,
        ),
        config_field(
            "skip_baseline_eval",
            "bool",
            "Skip the pre-training baseline evaluation pass.",
            default=False,
        ),
        config_field(
            "test_frequency",
            "int",
            "Run the test split every N epochs.",
            default=1,
        ),
        config_field(
            "validation_frequency",
            "int",
            "Run the validation split every N epochs.",
            default=1,
        ),
        config_field(
            "log_weights",
            "bool",
            "Log model weights or weight summaries when supported.",
            default=False,
        ),
        config_field(
            "overfit_single_batch",
            "bool",
            "Repeatedly train on a tiny fixed subset for debugging.",
            default=False,
        ),
        config_field(
            "overfit_iterations",
            "int",
            "Number of debug iterations when overfitting a tiny subset.",
            default=1000,
        ),
        config_field(
            "overfit_num_batches",
            "int",
            "Number of batches to keep when overfit debugging is enabled.",
            default=8,
        ),
        config_field(
            "pbar_metrics",
            "list[str] | dict[str, list[str]]",
            "Metrics shown in progress bars for train/validation/test loops.",
            default=["loss"],
        ),
    ]

    def __init__(self, config: dict[str, Any]):
        """
        Initialize the base trainer.

        Args:
            config: Configuration dictionary
        """

        self.model_not_initialised_error = ValueError(
            "Model is not initialized. Call setup_model() first."
        )
        self.optimizer_not_initialised_error = ValueError(
            "Optimizer is not initialized. Call setup_optimizer() first."
        )
        self.criterion_not_initialised_error = ValueError(
            "Criterion is not initialized. Call setup_criterion() first."
        )
        self.dataset_not_initialised_error = ValueError(
            "Dataset is not initialized. Call setup_dataset() first."
        )

        self.config = config = resolve_config(config)
        self.state = TrainingState()
        self.runtime: dict[str, Any] = {}
        self.snapshots: dict[str, Mapping[str, MetricResult]] = {}
        self.recovery = None
        self._dispatch_in_loop = False
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.seed = config.get("seed", 42)
        self.deterministic = config.get("deterministic", True)

        self.accelerator: BaseAccelerator
        self.dataset_wrapper: BaseWrapper
        self.artifact_manager: ArtifactManager
        self.callbacks: CallbackList

        self.models: dict[str, BaseModel] = {}
        self.criterions: dict[str, BaseCriterion] = {}
        self.optimizers: dict[str, Optimizer] = {}
        self.schedulers: dict[str, LRScheduler] = {}
        self.data_loader: dict[str, DataLoader | None] = {}
        self.metric_managers: dict[str, BaseMetricManager] = {}
        self.ema: ExponentialMovingAverage | None = None
        self.use_ema_for_eval = False
        self._finalize_accumulation = False

        self.metrics_history: dict[str, dict[int, dict[str, float]]] = {
            "train": {},
            "validation": {},
            "test": {},
            "general": {},
        }

        # Initialize training parameters
        trainer_config = config.get("trainer", {})
        if len(trainer_config) > 1:
            raise ValueError("Configure exactly one named trainer")
        if trainer_config:
            trainer_name, trainer_config = next(iter(trainer_config.items()))
        else:
            trainer_name = "standard"
            trainer_config = {"epochs": 10} if self.REQUIRES_EPOCHS else {"iterations": 10}
            self.config["trainer"] = {trainer_name: trainer_config}

        self.trainer_name = trainer_name
        self.trainer_config = trainer_config
        self.logger.info(f"Using trainer: {trainer_name}")
        self.epochs = 0
        if self.REQUIRES_EPOCHS and not self.config.deferred:
            self.epochs = int(trainer_config["epochs"])
        self._configure_trainer_options()

        # Training state
        self.current_epoch: int = 0
        self.best_metric: float | None = None
        self.epochs_no_improvement: int = 0
        self.global_step: int = 0

        self.stop_training = False  # For early stopping
        self.selected_checkpoint_path: Path | None = None

        self.logger.info(f"Initialized {self.__class__.__name__}")

        self.setup_artifact_manager()
        self.logger.info("Artifact manager is set up")

        runtime = config.get("runtime", {})
        if dist.is_initialized():
            world_size = dist.get_world_size()
            global_rank = dist.get_rank()
        else:
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            global_rank = int(os.environ.get("RANK", 0))
        attempt = runtime.get("attempt_id") or os.getenv("DL_CORE_ATTEMPT_ID")
        restart = os.getenv("TORCHELASTIC_RESTART_COUNT", "0")
        if (
            attempt and not runtime.get("attempt_id")
            and attempt == os.getenv("DL_CORE_AUTO_ATTEMPT_ID")
            and restart.isdecimal() and int(restart) > 0
        ):
            # Elastic restarts inherit the launcher environment across worker groups.
            attempt = f"{attempt}-restart-{restart}"
        if attempt is None and world_size > 1:
            # All ranks share launcher identity even before the process group exists.
            launch = [os.getenv(key) for key in (
                "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT",
                "MASTER_ADDR", "MASTER_PORT",
            )]
            attempt = hashlib.sha256(json.dumps(launch).encode()).hexdigest()[:16]
        run_name = getattr(getattr(self, "artifact_manager", None), "run_name", trainer_name)
        self.execution = ExecutionContext(
            state=self.state,
            run_id=str(run_name),
            attempt_id=str(attempt or uuid.uuid4().hex),
            global_rank=global_rank,
            local_rank=int(os.environ.get("LOCAL_RANK", 0)),
            world_size=world_size,
        )

    # =======================================================================
    # Internal methods
    # ======================================================================
    def _configure_trainer_options(self) -> None:
        """Refresh trainer settings once deferred configuration is bound."""
        trainer_config = self.trainer_config
        self.show_progress = trainer_config.get("show_progress", False)
        self.print_freq = trainer_config.get("print_freq", 100)
        self.continue_model = trainer_config.get("continue_model")
        self.skip_baseline_eval = trainer_config.get("skip_baseline_eval", False)
        default_frequency = 1 if self.REQUIRES_EPOCHS else 0
        self.test_frequency = trainer_config.get("test_frequency", default_frequency)
        self.validation_frequency = trainer_config.get("validation_frequency", default_frequency)
        self.log_weights = trainer_config.get(
            "log_weights",
            trainer_config.get("log-weights", False),
        )
        self.overfit_single_batch_enabled = trainer_config.get(
            "overfit_single_batch", False
        )
        self.overfit_iterations = trainer_config.get("overfit_iterations", 1000)
        self.overfit_num_batches = trainer_config.get("overfit_num_batches", 8)
        self.pbar_metrics: dict[str, list[str]] = trainer_config.get("pbar_metrics")
        if self.pbar_metrics is None:
            self.pbar_metrics = {
                "train": ["loss"],
                "validation": ["loss"],
                "test": ["loss"],
            }
        elif isinstance(self.pbar_metrics, list):
            self.pbar_metrics = {
                "train": self.pbar_metrics,
                "validation": self.pbar_metrics,
                "test": self.pbar_metrics,
            }

        for option in ("log_frequency", "checkpoint_frequency"):
            if option in trainer_config:
                setattr(self, option, trainer_config[option])

    def _checkpoint_dir_cleanup(self) -> None:
        """Remove stale checkpoint temp files without deleting failure artifacts."""

        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None and not accelerator.is_main_process():
            return

        artifact_manager = getattr(self, "artifact_manager", None)
        if artifact_manager is None:
            return
        for temporary_path in artifact_manager.run_dir.rglob(".*.pt*.tmp"):
            try:
                temporary_path.unlink()
            except OSError as error:
                self.logger.warning(
                    f"Could not remove stale checkpoint temp file "
                    f"{temporary_path}: {error}"
                )

    def _consume_interrupt_reason(self) -> str | None:
        """Return and clear any pending process-level interrupt reason."""

        return os.environ.pop(_INTERRUPT_ENV_KEY, None)

    def _load_continue_model(self) -> None:
        # Load checkpoint if specified in trainer config (resume training)
        # This is different from loading pretrained weights - it restores full training state
        if not self.continue_model:
            return

        self.logger.info(f"Resuming training from checkpoint: {self.continue_model}")
        if Path(self.continue_model).name in {"latest.json", "manifest.json"}:
            if self.recovery is None:
                raise ValueError("Manifest restore requires a trainer with recovery support")
            self.recovery.restore(Path(self.continue_model))
        elif getattr(self, "SUPPORTS_RECOVERY", False) and hasattr(self, "state"):
            raise ValueError(
                "Strict recovery requires latest.json or manifest.json. "
                "For a new history load weights with load_model_states() after model setup."
            )
        else:
            self.load_checkpoint(self.continue_model)
        self.accelerator.wait_for_everyone("after loading checkpoint")

    def _load_auto_resume_model(self) -> None:
        """Load the newest readable local checkpoint after rank setup."""

        config = getattr(self, "config", {})
        if getattr(self, "continue_model", None) or not config.get(
            "auto_resume_local", False
        ):
            return

        candidate_paths: list[str] = []
        discovery_error: str | None = None
        if self.accelerator.is_main_process():
            try:
                checkpoint_dir = getattr(self, "checkpoint_dir", None)
                if checkpoint_dir is not None:
                    latest = Path(checkpoint_dir) / "latest.json"
                    if getattr(self, "recovery", None) is not None:
                        if latest.exists() or latest.with_name("previous.json").exists():
                            candidate_paths.append(str(latest))
                    else:
                        candidate_paths.extend(find_checkpoint_candidates_local(checkpoint_dir))
            except Exception as error:
                discovery_error = f"{type(error).__name__}: {error}"

        if dist.is_initialized():
            discovery_state = [candidate_paths, discovery_error]
            dist.broadcast_object_list(discovery_state, src=0)
            candidate_paths, discovery_error = discovery_state

        if discovery_error is not None:
            raise RuntimeError(
                f"Could not inspect local checkpoints: {discovery_error}"
            )
        if not candidate_paths:
            self.logger.info("Auto-resume found no local checkpoints")
            return

        load_errors: list[str] = []
        for checkpoint_path in candidate_paths:
            try:
                if Path(checkpoint_path).name == "latest.json":
                    self.recovery.restore(Path(checkpoint_path))
                else:
                    self.load_checkpoint(checkpoint_path)
            except _CheckpointReadError as error:
                load_errors.append(str(error))
                continue
            self.continue_model = checkpoint_path
            self.trainer_config["continue_model"] = checkpoint_path
            artifact_manager = getattr(self, "artifact_manager", None)
            if self.accelerator.is_main_process() and artifact_manager is not None:
                try:
                    write_config_snapshot(config, artifact_manager.run_dir, resolved=True)
                except Exception as error:
                    self.logger.warning(
                        f"Failed to persist auto-resume checkpoint path: {error}"
                    )
            self.logger.info(f"Auto-resuming from local checkpoint: {checkpoint_path}")
            self.accelerator.wait_for_everyone("after loading auto-resume checkpoint")
            return

        error_details = "; ".join(load_errors)
        raise RuntimeError(
            "Auto-resume found checkpoint artifacts, but none could be loaded: "
            f"{error_details}"
        )

    def _run(self) -> None:
        """
        Main training loop entry point.
        """
        run_status = "completed"
        error_message: str | None = None
        pending_error: BaseException | None = None
        phase = "setup"
        try:
            with execution_scope(phase="setup"):
                self.setup()
            self.logger.info("Setup complete, starting training")

            self.setup_current_epoch(0)

            if getattr(self, "continue_model", None):
                self.load_continue_model()
            else:
                self._load_auto_resume_model()

            self.accelerator.wait_for_everyone("before training start")
            phase = "training"

            if self.overfit_single_batch_enabled:
                self.logger.info(
                    f"=== OVERFIT SINGLE BATCH MODE === "
                    f"(iterations={self.overfit_iterations})"
                )
                self.overfit_single_batch()
            else:
                with execution_scope(phase="train"):
                    self.perform_training()
            if getattr(self, "recovery", None) is not None:
                self.recovery.close()
            phase = "post_training"
            self.selected_checkpoint_path = self.select_checkpoint()
            self.post_training(self.selected_checkpoint_path)
        except KeyboardInterrupt as e:
            run_status = "interrupted"
            interrupt_reason = self._consume_interrupt_reason()
            if str(e):
                error_message = str(e)
            elif interrupt_reason:
                error_message = f"Received {interrupt_reason}"
            else:
                error_message = "Training interrupted by user"
            pending_error = e
            self.logger.warning(error_message)
            self._checkpoint_dir_cleanup()
        except Exception as e:
            interrupt_reason = self._consume_interrupt_reason()
            if interrupt_reason:
                run_status = "interrupted"
                error_message = f"Received {interrupt_reason}"
                self.logger.warning(
                    "Treating exception during %s as interrupt after %s: %s",
                    phase,
                    interrupt_reason,
                    e,
                )
            else:
                run_status = "failed"
                error_message = str(e)
                self.logger.error(f"{phase.capitalize()} failed: {e}")
                traceback.print_exc()
            pending_error = e
            self._checkpoint_dir_cleanup()

        finally:
            if run_status != "completed" and getattr(self, "recovery", None) is not None:
                try:
                    self.recovery.close(abort=True)
                except Exception:
                    self.logger.exception("Failed to close recovery after a training error")
            synchronize_finalization = (
                run_status == "completed" and hasattr(self, "accelerator")
            )
            if synchronize_finalization:
                try:
                    self.accelerator.wait_for_everyone(
                        "before on_training_end callbacks"
                    )
                except Exception as barrier_error:
                    synchronize_finalization = False
                    self.logger.warning(
                        "Skipping synchronized teardown after barrier failure: "
                        f"{barrier_error}"
                    )
            progress_unit = self.PROGRESS_UNIT
            progress_units = self.PROGRESS_UNITS
            final_logs = {
                f"final_{progress_unit}": getattr(
                    self,
                    f"current_{progress_unit}",
                    0,
                ),
                f"total_{progress_units}": getattr(self, progress_units, 0),
                "status": run_status,
            }
            if getattr(self, "overfit_single_batch_enabled", False):
                final_logs["overfit_iterations"] = self.overfit_iterations
                final_logs["test_type"] = "single_batch_overfit"
            if hasattr(self, "data_cycle"):
                final_logs["data_cycle"] = self.data_cycle
            if error_message is not None:
                final_logs["error_message"] = error_message
            selected_checkpoint_path = getattr(self, "selected_checkpoint_path", None)
            if selected_checkpoint_path is not None:
                final_logs["selected_checkpoint_path"] = str(selected_checkpoint_path)
            try:
                self.persist_run_analysis(
                    status=run_status,
                    error_message=error_message,
                )
            except Exception as analysis_error:
                self.logger.warning(
                    f"Failed to persist run analysis artifacts: {analysis_error}"
                )
            try:
                callbacks = getattr(self, "callbacks", None)
                if callbacks is not None:
                    callbacks.on_training_end(
                        final_logs,
                        synchronize=synchronize_finalization,
                    )
            except Exception as upload_error:
                self.logger.error(
                    f"Failed to upload artifacts after training failure: {upload_error}"
                )
            self.finalize_training(synchronize=synchronize_finalization)
            try:
                callbacks = getattr(self, "callbacks", None)
                if callbacks is not None:
                    callbacks.on_training_finalized(final_logs)
            except Exception as upload_error:
                self.logger.error(
                    "Failed to upload finalized artifacts after training "
                    f"failure: {upload_error}"
                )
        if pending_error is not None:
            raise pending_error

    def _inject_seed_into_configs(self) -> None:
        # Trainer configs
        trainer_config = self.config.get("trainer", {})
        if isinstance(trainer_config, dict):
            named_trainer_config = trainer_config.get(self.trainer_name)
            if isinstance(named_trainer_config, dict):
                named_trainer_config["seed"] = self.seed
        # Dataset config - check if single dataset (has 'name' key) or multiple datasets
        dataset = self.config.setdefault("dataset", {})
        dataset["seed"] = self.seed
        dataset["deterministic"] = self.deterministic
        for model in self.config.get("models", {}).values():
            if model is not None:
                model.setdefault("seed", self.seed)
        accelerator = self.config.get("accelerator")
        if accelerator is None:
            accelerator = self.config.get("runtime", {}).get("accelerator", {})
        if isinstance(accelerator, str):
            accelerator = {"type": accelerator}
        self.config["accelerator"] = accelerator
        accelerator.setdefault("seed", self.seed)

    def _setup_accelerator(self) -> None:
        # Create accelerator FIRST (before other components)
        accelerator_config = self.config.get("accelerator", {})
        if not accelerator_config:
            # Fallback for legacy configs that have accelerator in runtime
            accelerator_config = self.config.get("runtime", {}).get("accelerator", {})

        if isinstance(accelerator_config, str):
            accelerator_config = {"type": accelerator_config}
        accelerator_config = accelerator_config.copy()
        self.accelerator = ACCELERATOR_REGISTRY.get(
            accelerator_config.get("type", "cpu"),
            accelerator_config,
        )
        self.logger.info(f"Using accelerator: {self.accelerator.__class__.__name__}")
        self.accelerator.wait_for_everyone()
        self.logger.info("All ranks synchronized after accelerator setup")

    def _resolve_budget(self) -> None:
        """Bind the legacy epoch limit after loader preparation."""
        if self.REQUIRES_EPOCHS:
            self.epochs = int(self.trainer_config["epochs"])
            if "steps_per_epoch" in self.runtime:
                self.runtime["total_iterations"] = self.epochs * self.runtime["steps_per_epoch"]

    def _prepare_training_plan(self) -> None:
        """Agree on a common cycle length and resolve the remaining dependencies."""
        loader = self.data_loader.get("train")
        dataset = getattr(loader, "dataset", None)
        steps = None
        if loader is not None and not isinstance(dataset, IterableDataset):
            try:
                steps = len(loader)
            except TypeError:
                pass
            try:
                self.runtime["train_dataset_size"] = len(dataset)
            except TypeError:
                pass

        batch_size = getattr(loader, "batch_size", None)
        if batch_size is not None:
            self.runtime["batch_size_per_device"] = batch_size
            global_batch = batch_size * self.runtime["world_size"]
            self.runtime["global_batch_size"] = global_batch

        if getattr(self.accelerator, "use_distributed", False):
            # Local device ordinals and evaluation lengths can legitimately differ.
            shared = dict(self.config)
            shared.pop("_config_path", None)
            for section in ("accelerator", "runtime"):
                options = dict(shared.get(section, {}))
                for key in ("rank", "global_rank", "local_rank", "device_id", "gpu_id"):
                    options.pop(key, None)
                shared[section] = options
            fingerprint = hashlib.sha256(
                # Order is significant for model broadcasts and callback dispatch.
                json.dumps([shared, self.runtime], default=str).encode()
            ).hexdigest()
            plans = [None] * self.runtime["world_size"]
            dist.all_gather_object(plans, (fingerprint, steps))
            if any(other != fingerprint for other, _ in plans):
                raise ValueError("Shared training configuration differs across ranks")
            lengths = [length for _, length in plans]
            if 0 in lengths:
                raise ValueError("Empty training loader on at least one rank")
            if None not in lengths:
                steps = max(lengths)
            else:
                steps = None
        steps = self.trainer_config.get("steps_per_epoch", steps)
        if isinstance(steps, int):
            self.runtime["steps_per_epoch"] = steps

        self.config = resolve_config(self.config, runtime=self.runtime)
        if batch_size is not None:
            accumulation = getattr(self.accelerator, "gradient_accumulation_steps", 1)
            targets = {
                options.get("gradient_accumulation_steps", accumulation)
                for _, options in component_specs(self.config, "optimizers").values()
            } or {accumulation}
            if len(targets) == 1:
                target = next(iter(targets))
                if isinstance(target, int):
                    self.runtime["effective_batch_size"] = global_batch * target
            self.config = resolve_config(self.config, runtime=self.runtime)
        self.trainer_config = self.config["trainer"][self.trainer_name]
        for path, missing in self.config.deferred.items():
            if path.startswith(f"trainer.{self.trainer_name}.") and path.split(".")[2] in {
                "epochs", "iterations", "optimizer_steps", "budget"
            }:
                raise ValueError(f"{path} requires unavailable runtime values {missing}")
        if hasattr(self, "state"):
            self._resolve_budget()
        self.config = resolve_config(self.config, runtime=self.runtime, final=True)
        self.trainer_config = self.config["trainer"][self.trainer_name]
        self._configure_trainer_options()
        if self.accelerator.is_main_process() and hasattr(self, "artifact_manager"):
            write_config_snapshot(self.config, self.artifact_manager.run_dir, resolved=True)

    def _setup(self) -> None:
        """Prepare data before constructing anything that consumes the training plan."""
        set_seeds(self.seed, self.deterministic)
        self._inject_seed_into_configs()
        self.setup_accelerator()
        self.runtime = {
            "world_size": getattr(self.accelerator, "world_size", 1),
            "device_type": self.accelerator.get_device().type,
            "distributed_mode": "ddp" if getattr(self.accelerator, "use_distributed", False) else "none",
        }
        self.config = resolve_config(self.config, runtime=self.runtime)
        self.trainer_config = self.config["trainer"][self.trainer_name]
        self.setup_data()
        if hasattr(self.accelerator, "prepare_loaders"):
            self.data_loader = self.accelerator.prepare_loaders(self.data_loader)
        self._prepare_training_plan()

        self._setup_components()
        self.setup_callbacks()
        if hasattr(self, "state") and hasattr(self, "_setup_schedules"):
            self._setup_schedules()
        if getattr(self, "SUPPORTS_RECOVERY", False) and hasattr(self, "state"):
            from dl_core.recovery import RecoveryManager

            self.recovery = RecoveryManager(self)
            self.recovery.preflight()
        self.logger.info("Training setup completed")

    def _setup_components(self) -> None:
        """Construct and prepare the computational route shared with smoke tests."""
        self.setup_model()
        self.setup_criterion()
        for component in (*self.models.values(), *self.criterions.values()):
            if isinstance(component, nn.Module):
                component.to(self.accelerator.get_device())
        self.setup_optimizer()
        self.setup_scheduler()
        self.setup_metrics()
        if hasattr(self.accelerator, "prepare_components"):
            self.models, self.optimizers, self.criterions, self.schedulers = (
                self.accelerator.prepare_components(
                    self.models, self.optimizers, self.criterions, self.schedulers
                )
            )
            self._setup_optimization()
        else:
            # Compatibility for project accelerators that still expose only prepare().
            (self.models, self.optimizers, self.criterions, self.schedulers,
             self.data_loader) = self.accelerator.prepare(
                models=self.models, optimizers=self.optimizers,
                criterions=self.criterions, schedulers=self.schedulers,
                dataloaders=self.data_loader,
            )
        self.setup_ema()

    def _setup_ema(self) -> None:
        """Setup optional EMA manager and attach it to accelerator."""
        ema_config = self.config.get("ema", {})
        if not isinstance(ema_config, dict):
            self.logger.warning("EMA config must be a dict; disabling EMA")
            self.accelerator.set_ema_manager(None)
            return

        if not ema_config.get("enabled", False):
            self.accelerator.set_ema_manager(None)
            return

        model_keys = ema_config.get("models")
        if model_keys is None:
            selected_keys = list(self.models.keys())
        elif isinstance(model_keys, list) and all(
            isinstance(item, str) for item in model_keys
        ):
            selected_keys = model_keys
        else:
            self.logger.warning(
                "EMA config key 'models' must be a list[str]; using all models"
            )
            selected_keys = list(self.models.keys())

        missing_keys = [key for key in selected_keys if key not in self.models]
        if missing_keys:
            raise ValueError(f"EMA references unknown model keys: {missing_keys}")

        unwrapped_models = {
            key: self.accelerator.unwrap_model(self.models[key])
            for key in selected_keys
        }
        self.ema = ExponentialMovingAverage(
            models=unwrapped_models,
            decay=float(ema_config.get("decay", 0.9999)),
            update_after_step=int(ema_config.get("update_after_step", 0)),
            update_every=int(ema_config.get("update_every", 1)),
            save_in_checkpoint=bool(ema_config.get("save_in_checkpoint", True)),
        )
        self.use_ema_for_eval = bool(ema_config.get("eval_with_ema", False))
        self.accelerator.set_ema_manager(self.ema)
        self.logger.info(
            "EMA enabled for models=%s, decay=%s, update_after_step=%s, "
            "update_every=%s, eval_with_ema=%s",
            selected_keys,
            ema_config.get("decay", 0.9999),
            ema_config.get("update_after_step", 0),
            ema_config.get("update_every", 1),
            self.use_ema_for_eval,
        )

    @contextmanager
    def _get_eval_param_context(self) -> Iterator[None]:
        """Apply EMA and use local replicas without per-batch DDP collectives."""

        ema_context = (
            self.ema.average_parameters()
            if self.ema is not None and self.use_ema_for_eval
            else nullcontext()
        )
        with ema_context:
            wrapped_models = self.models.copy()
            try:
                self.models.update(
                    self.accelerator.prepare_eval_models(wrapped_models)
                )
                yield
            finally:
                self.models.update(wrapped_models)

    def _eval_loader_available(self, split: str) -> bool:
        """Make the decision to enter evaluation identical on every rank."""

        available = self.data_loader.get(split) is not None
        if not getattr(self.accelerator, "use_distributed", False):
            return available

        count = torch.tensor(
            int(available), dtype=torch.int32, device=self.accelerator.get_device()
        )
        with collective_site(f"{split}/loader_availability"):
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        if 0 < count.item() < dist.get_world_size():
            raise RuntimeError(f"{split} loader is missing on some ranks")
        return bool(count.item())

    def _setup_data(self) -> None:
        """Setup data loaders."""
        self.logger.debug("Setting data")
        self.dataset_wrapper = DATASET_REGISTRY.get(
            self.config["dataset"]["name"], self.config["dataset"]
        )
        if self.dataset_wrapper.auto_split:
            self.dataset_wrapper.auto_generate_partitions()

        loader_info = ""
        for split in ["train", "validation", "test"]:
            self.data_loader[split] = self.dataset_wrapper.get_split(split)
            if self.data_loader[split] is None:
                self.logger.warning(f"No data loader for split: {split}")
                continue

            capitalized_split = split.capitalize()
            stats = self.dataset_wrapper.get_stats(split)
            self.logger.info(f"{capitalized_split} dataset statistics:")
            for stat in stats:
                self.logger.info(f"  {stat}")
            dataloader = self.data_loader[split]
            if dataloader is not None:
                if isinstance(dataloader.dataset, IterableDataset):
                    batch_count = "unknown"
                else:
                    try:
                        batch_count = len(dataloader)
                    except TypeError:
                        batch_count = "unknown"
                loader_info = f"{capitalized_split}: {batch_count} batches"

        self.logger.info(f"Setup data loaders - {loader_info}")

    def _setup_artifact_manager(self) -> None:
        runtime_config = self.config.get("runtime", {})
        output_dir = runtime_config.get("output_dir", "artifacts")
        config_path = self.config.get("_config_path")
        experiment_name = resolve_config_experiment_name(
            self.config,
            config_path=config_path,
        )
        run_name = resolve_config_run_name(
            self.config,
            config_path=config_path,
            fallback=self.__class__.__name__,
        )
        sweep_file = self.config.get("sweep_file")
        sweep_name = Path(sweep_file).stem if sweep_file else None

        run_dir = None
        if self.config.get("auto_resume_local", False) and not self.continue_model:
            run_dir = select_auto_resume_run_dir(
                run_name, output_dir, experiment_name, sweep_name, config_path,
                preserve_yml_name=True,
                sweep_file=sweep_file,
            )

        self.artifact_manager = ArtifactManager(
            run_name=run_name,
            output_dir=output_dir,
            experiment_name=experiment_name,
            sweep_name=sweep_name,
            run_dir=run_dir,
        )
        self.checkpoint_dir = str(self.artifact_manager.get_checkpoints_dir())
        self.visualization_dir = str(self.artifact_manager.get_plots_dir())

        rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))
        if rank == 0:
            self.artifact_manager.save_config(self.config)

    def _setup_callbacks(self) -> None:
        """Preserve declared instance names and ordering across restarts."""
        instances = []
        for name, (kind, options) in component_specs(self.config, "callbacks").items():
            scope = options.pop("scope", None)
            frequency = options.pop("frequency", None)
            callback = CALLBACK_REGISTRY.get(kind, **options)
            callback.configure(callback_id=name, scope=scope, frequency=frequency)
            instances.append(callback)
        self._configured_callbacks = {callback.callback_id for callback in instances}
        self.callbacks = CallbackList(instances)
        self.callbacks.set_trainer(self)

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load model checkpoint with support for multiple optimizers and schedulers.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        if not self.models:
            raise RuntimeError("Model must be setup before loading checkpoint")

        try:
            load_error: str | None = None
            if self.accelerator.is_main_process():
                try:
                    checkpoint = torch.load(
                        checkpoint_path,
                        map_location=self.accelerator.get_device(),
                        weights_only=False,
                    )
                except Exception as exc:
                    checkpoint = None
                    load_error = f"{type(exc).__name__}: {exc}"
            else:
                checkpoint = None

            if dist.is_initialized():
                checkpoint_list = [checkpoint, load_error]
                dist.broadcast_object_list(checkpoint_list, src=0)
                checkpoint, load_error = checkpoint_list

            if load_error is not None:
                raise _CheckpointReadError(
                    f"Could not load checkpoint {checkpoint_path}: {load_error}"
                )

            if checkpoint is None:
                raise _CheckpointReadError(
                    "Failed to load checkpoint: checkpoint is None"
                )

            pending = checkpoint.get("training_state", {}).get("accumulation_steps", {})
            if any(pending.values()):
                raise ValueError(
                    "Legacy checkpoints lack pending gradients. Restore a committed "
                    "manifest or call load_model_states() for a fresh history."
                )

            # Load model states (allows subclasses to handle multiple models)
            self.load_model_states(checkpoint)

            # Load optimizer states
            for name, optimizer in self.optimizers.items():
                state_key = f"optimizer_{name}_state_dict"
                if state_key in checkpoint and checkpoint[state_key] is not None:
                    optimizer.load_state_dict(checkpoint[state_key])
                    self.logger.info(f"Loaded optimizer state for: {name}")

            # Load scheduler states
            for name, scheduler in self.schedulers.items():
                state_key = f"scheduler_{name}_state_dict"
                if state_key in checkpoint and checkpoint[state_key] is not None:
                    scheduler.load_state_dict(checkpoint[state_key])
                    self.logger.info(f"Loaded scheduler state for: {name}")

            for name, criterion in self.criterions.items():
                state_key = f"criterion_{name}_state_dict"
                if state_key in checkpoint and checkpoint[state_key] is not None:
                    criterion.load_state_dict(checkpoint[state_key])
                    self.logger.info(f"Loaded criterion state for: {name}")

            # Restore accelerator state (scaler, etc.)
            self.accelerator.load_accelerator_state(checkpoint)

            # Load other training state for resuming training
            self.restore_progress_state(checkpoint)
            if "callback_states" in checkpoint:
                for i, callback in enumerate(self.callbacks.callbacks):
                    key = getattr(callback, "callback_id", None)
                    if key not in checkpoint["callback_states"]:
                        key = f"callback_{i}_{callback.__class__.__name__}"
                    if key in checkpoint["callback_states"]:
                        callback.set_state(checkpoint["callback_states"][key])
                        self.logger.info(
                            f"Restored state for {callback.__class__.__name__}"
                        )
            self.logger.info(f"Loaded checkpoint from {checkpoint_path}")
            self.logger.info(
                f"Training state restored: epoch={self.current_epoch}, "
                f"best_metric={self.best_metric}, global_step={self.global_step}"
            )

        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}")
            raise

    def _set_models_mode(self, mode: str) -> None:
        """
        Set all models in self.models to train or eval mode.

        Args:
            mode: Either 'train' or 'eval'

        Raises:
            ValueError: If mode is not 'train' or 'eval'
        """
        self.logger.info(f"Setting models to {mode} mode")
        for model in self.models.values():
            if mode == "train":
                model.train()
            elif mode == "eval":
                model.eval()
            else:
                raise ValueError(f"Invalid mode: {mode}")

    def _build_checkpoint_payload(self, epoch: int) -> dict[str, Any]:
        """
        Build the checkpoint payload for one epoch.

        Args:
            epoch: Current epoch number
        """
        # Prepare criterion state dicts
        criterion_states = {}
        for name, criterion in self.criterions.items():
            if hasattr(criterion, "state_dict"):
                criterion_states[f"criterion_{name}_state_dict"] = (
                    criterion.state_dict()
                )

        # Prepare optimizer state dicts
        optimizer_states = {}
        for name, optimizer in self.optimizers.items():
            optimizer_states[f"optimizer_{name}_state_dict"] = optimizer.state_dict()

        # Prepare scheduler state dicts
        scheduler_states = {}
        for name, scheduler in self.schedulers.items():
            scheduler_states[f"scheduler_{name}_state_dict"] = scheduler.state_dict()

        # Create comprehensive checkpoint dict
        checkpoint_dict = {
            "epoch": epoch,
            "train_metrics": self.train_metrics.get(epoch, {}),
            "test_metrics": self.test_metrics.get(epoch, {}),
            "config": snapshot_config(self.config),
            "best_metric": self.best_metric,
            "epochs_no_improvement": self.epochs_no_improvement,
            "global_step": self.global_step,
        }

        # Add criterion, optimizer and scheduler states
        checkpoint_dict.update(criterion_states)
        checkpoint_dict.update(optimizer_states)
        checkpoint_dict.update(scheduler_states)

        # Save callback states
        callback_states = {}
        for i, callback in enumerate(self.callbacks.callbacks):
            state = callback.get_state()
            if state:  # Only save non-empty states
                key = getattr(callback, "callback_id", None)
                if key not in getattr(self, "_configured_callbacks", ()):
                    key = f"callback_{i}_{callback.__class__.__name__}"
                callback_states[key] = state
        if callback_states:
            checkpoint_dict["callback_states"] = callback_states

        # Allow trainers to register their model states
        self.register_model_states(checkpoint_dict)

        # Add accelerator state (scaler, etc.)
        accelerator_state = self.accelerator.get_accelerator_state()
        if accelerator_state:
            checkpoint_dict.update(accelerator_state)

        return checkpoint_dict

    def _save_checkpoint(self, epoch: int, filename: str | None = None) -> None:
        """
        Save model checkpoint with simplified approach.

        Args:
            epoch: Current epoch number
            filename: Optional checkpoint filename override
        """
        # Only save on main process (for DDP)
        if not self.accelerator.is_main_process():
            return

        checkpoint_dict = self._build_checkpoint_payload(epoch)
        if filename is None:
            checkpoint_path = getattr(
                self.artifact_manager,
                f"get_{self.PROGRESS_UNIT}_checkpoint_path",
            )(epoch)
        else:
            checkpoint_path = self.artifact_manager.get_final_checkpoint_path(
                filename
            )

        atomic_torch_save(checkpoint_dict, checkpoint_path)

        self.logger.debug(
            f"Saved checkpoint for {self.PROGRESS_UNIT} {epoch}: {checkpoint_path}"
        )

    def _finalize_training(self, synchronize: bool = True) -> None:
        """
        Finalize training (cleanup, final logging, etc.).
        """
        accelerator = getattr(self, "accelerator", None)
        if accelerator is None:
            return

        if synchronize:
            try:
                accelerator.wait_for_everyone("before accelerator cleanup")
            except Exception as barrier_error:
                self.logger.warning(
                    "Skipping synchronized accelerator cleanup after barrier "
                    f"failure: {barrier_error}"
                )
        try:
            accelerator.cleanup()
            self.logger.info("Cleaned up accelerator resources")
        except Exception as e:
            self.logger.warning(f"Failed to cleanup accelerator: {e}")

    def _broadcast_stop_training(self) -> None:
        if dist.is_initialized():
            stop_tensor = torch.tensor(
                self.stop_training,
                dtype=torch.bool,
                device=self.accelerator.get_device(),
            )
            if getattr(self, "recovery", None) is not None:
                dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
            else:
                dist.broadcast(stop_tensor, src=0)
            self.stop_training = stop_tensor.item()

    def _perform_training(self) -> None:
        """The public Trainer supplies the ordinary data-cycle lifecycle."""
        raise NotImplementedError("Use Trainer to execute an ordinary training budget")

    # =======================================================================
    # Overfit single batch mode
    # =======================================================================
    def _overfit_single_batch(self) -> dict[str, float]:
        """
        Overfit multiple batches to verify architecture can learn.

        This is a diagnostic tool to verify the model architecture and
        training loop are sound before full training. The model should
        be able to drive loss to near zero on the batches.

        Returns:
            Dictionary with final loss and other metrics

        Raises:
            RuntimeError: If overfitting fails (indicates
                fundamental architecture or gradient issues)
        """
        self.logger.info(
            f"Starting overfit test on {self.overfit_num_batches} batches "
            f"({self.overfit_iterations} iterations)"
        )

        # Get train loader
        train_loader = self.data_loader.get("train")
        if train_loader is None:
            raise RuntimeError("No train loader available for overfit test")

        # Get test loader
        test_loader = self.data_loader.get("test")
        if test_loader is None:
            raise RuntimeError("No test loader available for overfit test")

        # Extract N batches from train loader
        train_batches = []
        for i, batch in enumerate(train_loader):
            if i >= self.overfit_num_batches:
                break
            batch = self.preprocess_batch(batch, "train")
            batch = self.accelerator.to_device(batch)
            train_batches.append(batch)

        # Extract N batches from test loader
        test_batches = []
        for i, batch in enumerate(test_loader):
            if i >= self.overfit_num_batches:
                break
            batch = self.preprocess_batch(batch, "test")
            batch = self.accelerator.to_device(batch)
            test_batches.append(batch)

        if len(train_batches) < self.overfit_num_batches:
            self.logger.warning(
                f"Only found {len(train_batches)} train batches, "
                f"requested {self.overfit_num_batches}"
            )
        if len(test_batches) < self.overfit_num_batches:
            self.logger.warning(
                f"Only found {len(test_batches)} test batches, "
                f"requested {self.overfit_num_batches}"
            )

        total_train_samples = sum(self._get_batch_size(b) for b in train_batches)
        total_test_samples = sum(self._get_batch_size(b) for b in test_batches)
        self.logger.info(
            f"Using {len(train_batches)} train batches with {total_train_samples} total samples"
        )
        self.logger.info(
            f"Using {len(test_batches)} test batches with {total_test_samples} total samples"
        )

        # Helper function to average metrics across batches
        def average_dicts(dicts: list[dict]) -> dict:
            """Average numeric values across list of dicts."""
            if not dicts:
                return {}
            result = {}
            for key in dicts[0].keys():
                if key == "stop":  # Skip stop signal
                    continue
                values = [
                    d[key]
                    for d in dicts
                    if key in d and isinstance(d[key], (int, float))
                ]
                if values:
                    result[key] = sum(values) / len(values)
            return result

        # Tracking
        meters = MeterTracker()
        initial_metrics: dict[str, float] = {}
        final_metrics: dict[str, float] = {}
        log_freq = max(1, self.overfit_iterations // 10)

        # Training loop on multiple batches
        show_progress = self.show_progress and self.accelerator.is_main_process()
        pbar = tqdm(
            range(self.overfit_iterations),
            desc=f"Overfitting {len(train_batches)} batches",
            disable=not show_progress,
        )

        for iteration in pbar:
            # Process all batches for this iteration
            batch_metrics = []
            for batch_idx, (train_batch, test_batch) in enumerate(
                zip(train_batches, test_batches)
            ):
                metrics = self.overfit_step(
                    train_batch, test_batch, iteration, batch_idx
                )
                # Remove stop signal from individual batch (we compute it from average)
                metrics.pop("stop", None)
                batch_metrics.append(metrics)

            # Average metrics across all batches
            averaged_metrics = average_dicts(batch_metrics)

            # Track averaged metrics
            avg_batch_size = (
                total_train_samples // len(train_batches) if train_batches else 1
            )
            meters.update(averaged_metrics, avg_batch_size)

            # Store initial and final metrics
            if not initial_metrics:
                initial_metrics = averaged_metrics.copy()
                # Log initial state
                metric_str = ", ".join(
                    [f"{k}={v:.6f}" for k, v in initial_metrics.items()]
                )
                self.logger.info(f"Initial averaged metrics: {metric_str}")

            final_metrics = averaged_metrics.copy()

            # Early stopping: both train_acc AND test_acc >= 1.0
            train_acc = averaged_metrics.get("train_acc", 0.0)
            test_acc = averaged_metrics.get("test_acc", 0.0)
            should_stop = (train_acc >= 1.0) and (test_acc >= 1.0)

            # Log progress
            if iteration % log_freq == 0 or iteration == self.overfit_iterations - 1:
                metric_str = ", ".join(
                    [f"{k}={v:.6f}" for k, v in averaged_metrics.items()]
                )
                self.logger.info(
                    f"Iteration {iteration}/{self.overfit_iterations}: {metric_str}"
                )
                # Update progress bar with all metrics
                pbar_dict = {k: f"{v:.6f}" for k, v in averaged_metrics.items()}
                pbar.set_postfix(pbar_dict)

            # Early stopping
            if should_stop:
                self.logger.info(
                    f"Early stopping at iteration {iteration}: "
                    f"train_acc={train_acc:.4f} and test_acc={test_acc:.4f} "
                    f"(both >= 1.0 averaged across {len(train_batches)} batches)"
                )
                break

            self.global_step += 1

        # Compute final metrics averages
        averaged_final_metrics: dict[str, float] = meters.get_averages()

        # Log final summary
        self.logger.info(f"Overfit test complete on {len(train_batches)} batches:")
        self.logger.info(f"  Initial: {initial_metrics}")
        self.logger.info(f"  Final: {final_metrics}")
        self.logger.info(f"  Averaged: {averaged_final_metrics}")

        self.set_metrics("train", averaged_final_metrics)
        self.logger.info("Overfit test completed")

        return averaged_final_metrics

    def overfit_single_batch(self) -> dict[str, float]:
        """
        Public wrapper for single batch overfit test.

        This diagnostic test verifies the model can learn by repeatedly
        training on a single batch. The loss should decrease to near zero.

        If this test fails (loss doesn't approach zero), it indicates:
        - Gradient flow issues (vanishing/exploding gradients)
        - Architecture bugs (disconnected computation graph)
        - Learning rate problems (too high or too low)
        - Implementation errors in train_step()

        Returns:
            Dictionary with final training metrics

        Example:
            Config usage:
            ```yaml
            trainer:
              my_trainer:
                overfit_single_batch: true
                overfit_iterations: 1000  # default: 1000
            ```
        """
        # Trigger training start callbacks
        self.callbacks.on_training_start()
        self.accelerator.wait_for_everyone("after on_train_start for overfit")

        # Run the overfit test
        metrics = self._overfit_single_batch()

        return metrics

    def _perform_baseline_evaluation(self) -> None:
        if self.skip_baseline_eval:
            self.logger.info("Skipping baseline evaluation as per configuration")
            return

        # Run baseline test evaluation first
        self.logger.info("=== BASELINE EVALUATION ===")

        self.accelerator.wait_for_everyone("before on_test_start for baseline")
        self.callbacks.on_test_start(self.current_epoch)
        self.accelerator.wait_for_everyone("after on_test_start for baseline")

        baseline_metrics = self.test_epoch()

        self.accelerator.wait_for_everyone("before on_test_end for baseline")
        self.callbacks.on_test_end(self.current_epoch, baseline_metrics)
        self.accelerator.wait_for_everyone("after on_test_end for baseline")

        self.set_metrics("test", baseline_metrics)
        epoch_level_logs = self.generate_epoch_logs(
            0
        )  # Generate epoch-level logs (weight norms, etc.)
        self.set_metrics("general", epoch_level_logs)
        self.log_metrics(self.current_epoch)

    def _setup_current_epoch(self, epoch: int) -> None:
        """
        Set current epoch and update epoch-dependent components.

        Updates self.current_epoch and propagates the epoch number to:
        - Metric managers (for logging)
        - Distributed samplers (for data shuffling)
        - Dataset wrapper (for epoch-specific sampling)

        Args:
            epoch: Epoch number to set
        """
        self.current_epoch = epoch
        self.logger.debug(f"Setting metric_managers epoch to {epoch}")
        for manager in self.metric_managers.values():
            manager.set_epoch(epoch)

        self.logger.debug(f"Setting distributed sampler epoch to {epoch}")
        self.accelerator.set_sampler_epoch(epoch)
        self.logger.debug(f"Setting dataset epoch to {epoch}")
        self.dataset_wrapper.set_epoch(epoch)

    def _set_metrics(self, split, metrics: dict[str, float]) -> None:
        """
        Set metrics for the given split and current epoch.

        Args:
            split: Data split ('train', 'validation', 'test')
            metrics: Dictionary of metrics to set
        """
        if not self.accelerator.is_main_process():
            return

        if split not in self.metrics_history:
            raise ValueError(f"Invalid split: {split}")

        if self.current_epoch not in self.metrics_history[split]:
            self.metrics_history[split][self.current_epoch] = {}

        self.metrics_history[split][self.current_epoch].update(metrics)

    def generate_epoch_logs(self, epoch: int) -> dict[str, float]:
        """
        Generate epoch-level logs (model stats, weight norms, etc.).

        Called once per epoch to compute metrics that aren't tied to a specific
        split (train/validation/test). Subclasses can override to add custom metrics.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary of epoch-level metrics

        Example:
            {
                "model_name/weights/total_norm": 45.3,
                "model_name/gradients/layer1": 2.1,
                "model_name/layers/encoder": 12.5
            }
        """
        if callable(getattr(self, "_generate_epoch_logs", None)):
            raise RuntimeError(
                "_generate_epoch_logs() is no longer an extension hook; "
                "rename the override to generate_epoch_logs() and call "
                "super().generate_epoch_logs(epoch) to retain built-in metrics"
            )
        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None and not accelerator.is_main_process():
            return {}

        epoch_logs: dict[str, float] = {}

        # Training-state signals useful for debugging convergence and scheduling.
        epoch_logs["state/global_step"] = float(self.global_step)
        epoch_logs["state/epochs_no_improvement"] = float(self.epochs_no_improvement)
        if self.best_metric is not None:
            epoch_logs["state/best_metric"] = float(self.best_metric)

        # Optimizer-level and param-group-level hyperparameters.
        for optimizer_name, optimizer in self.optimizers.items():
            for group_idx, group in enumerate(optimizer.param_groups):
                group_name = str(group.get("name", f"group_{group_idx}"))
                safe_group_name = group_name.replace(".", "_").replace("/", "_")
                prefix = f"optimizers/{optimizer_name}/{safe_group_name}"
                lr_value = group.get("lr")
                weight_decay_value = group.get("weight_decay")
                momentum_value = group.get("momentum")

                if lr_value is not None:
                    epoch_logs[f"{prefix}/lr"] = float(lr_value)
                if weight_decay_value is not None:
                    epoch_logs[f"{prefix}/weight_decay"] = float(weight_decay_value)
                if momentum_value is not None:
                    epoch_logs[f"{prefix}/momentum"] = float(momentum_value)

        # Scheduler state and per-group current LR values.
        for scheduler_name, scheduler in self.schedulers.items():
            last_epoch = getattr(scheduler, "last_epoch", None)
            if last_epoch is not None:
                epoch_logs[f"schedulers/{scheduler_name}/last_epoch"] = float(
                    last_epoch
                )

            get_last_lr = getattr(scheduler, "get_last_lr", None)
            if callable(get_last_lr):
                try:
                    lrs = get_last_lr()
                except Exception:
                    lrs = []
                for group_idx, lr_value in enumerate(lrs):
                    epoch_logs[f"schedulers/{scheduler_name}/group_{group_idx}/lr"] = (
                        float(lr_value)
                    )

        # Model weight and layer norms are opt-in because they add a lot of log noise.
        if self.models:
            for model_name, model in self.models.items():
                trainable_params = sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                )
                frozen_params = sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if not parameter.requires_grad
                )
                total_params = trainable_params + frozen_params
                epoch_logs[f"{model_name}/params/trainable"] = float(trainable_params)
                epoch_logs[f"{model_name}/params/frozen"] = float(frozen_params)
                epoch_logs[f"{model_name}/params/total"] = float(total_params)
                if total_params > 0:
                    epoch_logs[f"{model_name}/params/trainable_ratio"] = float(
                        trainable_params / total_params
                    )

                if self.log_weights:
                    weight_norms = self.compute_model_weight_norms(model)
                    epoch_logs.update(
                        {f"{model_name}/{k}": v for k, v in weight_norms.items()}
                    )

        return epoch_logs

    def _compile_epoch_logs(self) -> dict:
        """
        Compile epoch logs into flattened dictionary for callbacks.

        Converts nested metrics_history structure into flat dict with
        "split/metric_name" keys for easy logging to external trackers.

        Returns:
            Flattened dict like {"train/loss": 0.5, "validation/acc": 0.9, "epoch": 10}
            Only returns data on rank 0; empty dict on other processes.
        """
        return self._compile_epoch_logs_for_epoch(self.current_epoch)

    def _compile_epoch_logs_for_epoch(self, epoch: int) -> dict[str, float]:
        """
        Compile flattened metrics for a specific epoch.

        Args:
            epoch: Epoch to flatten

        Returns:
            Flattened metrics for the requested epoch.
        """
        if not self.accelerator.is_main_process():
            return {}

        checkpoint_logs: dict[str, float] = {
            self.PROGRESS_UNIT: float(epoch)
        }
        for split, metrics in self.metrics_history.items():
            epoch_metrics = metrics.get(epoch, {})
            for k, v in epoch_metrics.items():
                checkpoint_logs[f"{split}/{k}"] = float(v)

        return checkpoint_logs

    def _get_selection_metric_config(self) -> tuple[str | None, str | None]:
        """
        Resolve the default metric used to rank runs.

        Returns:
            Tuple of metric key and optimization mode.
        """
        callbacks_config = self.config.get("callbacks", {})
        if not isinstance(callbacks_config, dict):
            return None, None

        checkpoint_config = next(
            (
                options for kind, options in component_specs(self.config, "callbacks").values()
                if kind == "checkpoint" and options.get("enabled", True)
            ),
            None,
        )
        if not isinstance(checkpoint_config, dict):
            return None, None

        monitor = checkpoint_config.get("monitor")
        mode = checkpoint_config.get("mode", "min")
        if not isinstance(monitor, str):
            return None, None
        if mode not in {"min", "max"}:
            mode = "min"

        return monitor, mode

    def _get_recorded_epochs(self) -> list[int]:
        """Return sorted epochs that contain any recorded metrics."""
        recorded_epochs: set[int] = set()
        for split_metrics in self.metrics_history.values():
            recorded_epochs.update(split_metrics.keys())
        return sorted(recorded_epochs)

    def _select_best_epoch(
        self,
        selection_metric: str | None,
        selection_mode: str | None,
        recorded_epochs: list[int],
    ) -> tuple[int | None, float | None]:
        """
        Resolve the best epoch for the configured selection metric.

        Args:
            selection_metric: Metric key to evaluate
            selection_mode: Optimization direction, either ``min`` or ``max``
            recorded_epochs: Epochs with recorded metrics

        Returns:
            Tuple of best epoch and best metric value.
        """
        if not recorded_epochs:
            return None, None

        if selection_metric is None or selection_mode is None:
            return recorded_epochs[-1], None

        best_epoch: int | None = None
        best_value: float | None = None
        for epoch in recorded_epochs:
            epoch_logs = self._compile_epoch_logs_for_epoch(epoch)
            resolved_metric = Callback.resolve_log_key(epoch_logs, selection_metric)
            if resolved_metric is None:
                continue

            metric_value = float(epoch_logs[resolved_metric])
            if not np.isfinite(metric_value):
                continue
            if best_value is None:
                best_epoch = epoch
                best_value = metric_value
                continue

            is_better = (
                metric_value < best_value
                if selection_mode == "min"
                else metric_value > best_value
            )
            if is_better:
                best_epoch = epoch
                best_value = metric_value

        if best_epoch is None:
            return recorded_epochs[-1], None

        return best_epoch, best_value

    def _serialize_metrics_history(
        self,
    ) -> dict[str, dict[str, dict[str, float]]]:
        """
        Convert metrics history into a JSON-serializable structure.

        Returns:
            Metrics history with stringified epoch keys.
        """
        history: dict[str, dict[str, dict[str, float]]] = {}
        for split, split_metrics in self.metrics_history.items():
            history[split] = {
                str(epoch): {
                    metric_name: float(metric_value)
                    for metric_name, metric_value in epoch_metrics.items()
                }
                for epoch, epoch_metrics in sorted(split_metrics.items())
            }
        return history

    def _build_run_summary(
        self,
        status: str,
        error_message: str | None,
    ) -> dict[str, Any]:
        """
        Build the normalized run summary used by local sweep analysis.

        Args:
            status: Final run status
            error_message: Optional failure message

        Returns:
            Run summary dictionary.
        """
        selection_metric, selection_mode = self._get_selection_metric_config()
        recorded_epochs = self._get_recorded_epochs()
        best_epoch, selection_value = self._select_best_epoch(
            selection_metric,
            selection_mode,
            recorded_epochs,
        )

        # The selected history entry must obey monitor smoothing and count limits.
        for callback in getattr(getattr(self, "callbacks", None), "callbacks", []):
            if (
                getattr(callback, "use_snapshots", False)
                and callback.enabled
                and hasattr(callback, "best_epoch")
                and getattr(callback, "monitor", None) == selection_metric
            ):
                best_epoch, selection_value = callback.best_epoch, callback.best_value
                break

        final_epoch = recorded_epochs[-1] if recorded_epochs else self.current_epoch
        final_metrics = self._compile_epoch_logs_for_epoch(final_epoch)
        best_metrics = (
            self._compile_epoch_logs_for_epoch(best_epoch)
            if best_epoch is not None
            else {}
        )
        selected_checkpoint_path = getattr(self, "selected_checkpoint_path", None)

        summary = {
            "status": status,
            "error_message": error_message,
            "run_name": self.artifact_manager.run_name,
            "experiment_name": self.artifact_manager.experiment_name,
            "sweep_name": self.artifact_manager.sweep_name,
            "artifact_dir": str(self.artifact_manager.run_dir),
            "selection_metric": selection_metric,
            "selection_mode": selection_mode,
            "selection_value": selection_value,
            "selected_checkpoint_path": (
                str(selected_checkpoint_path)
                if selected_checkpoint_path is not None
                else None
            ),
            "final_metrics": final_metrics,
            "best_metrics": best_metrics,
        }
        progress_unit = self.PROGRESS_UNIT
        progress_units = self.PROGRESS_UNITS
        summary.update(
            {
                f"recorded_{progress_units}": recorded_epochs,
                f"final_{progress_unit}": final_epoch,
                f"total_{progress_units}": getattr(self, progress_units),
                f"best_{progress_unit}": best_epoch,
            }
        )
        if hasattr(self, "data_cycle"):
            summary["data_cycle"] = self.data_cycle
        if getattr(self, "stop_reason", None):
            summary["stop_reason"] = self.stop_reason
        return summary

    def _persist_run_analysis(
        self,
        status: str,
        error_message: str | None = None,
    ) -> None:
        """
        Persist normalized run artifacts used by local analysis tools.

        Args:
            status: Final run status
            error_message: Optional failure message
        """
        if not self.accelerator.is_main_process():
            return

        summary = self._build_run_summary(status, error_message)
        history = self._serialize_metrics_history()
        run_info = {
            "status": status,
            "error_message": error_message,
            "run_name": self.artifact_manager.run_name,
            "experiment_name": self.artifact_manager.experiment_name,
            "sweep_name": self.artifact_manager.sweep_name,
            "artifact_dir": str(self.artifact_manager.run_dir),
            "config_path": str(self.artifact_manager.run_dir / "config.yaml"),
            "metrics_summary_path": str(self.artifact_manager.get_metrics_summary_path()),
            "metrics_history_path": str(self.artifact_manager.get_metrics_history_path()),
            "selected_checkpoint_path": (
                str(summary["selected_checkpoint_path"])
                if summary.get("selected_checkpoint_path") is not None
                else None
            ),
        }
        progress_unit = self.PROGRESS_UNIT
        progress_units = self.PROGRESS_UNITS
        run_info.update(
            {
                f"current_{progress_unit}": getattr(
                    self,
                    f"current_{progress_unit}",
                ),
                f"total_{progress_units}": getattr(self, progress_units),
            }
        )
        if hasattr(self, "data_cycle"):
            run_info["data_cycle"] = self.data_cycle

        self.artifact_manager.save_metrics(summary, filename="summary.json")
        self.artifact_manager.save_metrics(history, filename="history.json")
        self.artifact_manager.save_run_info(run_info)

    def persist_run_analysis(
        self,
        status: str = "completed",
        error_message: str | None = None,
    ) -> None:
        """
        Persist normalized run artifacts used by analysis tools.

        Args:
            status: Final run status
            error_message: Optional failure message
        """
        self._persist_run_analysis(status=status, error_message=error_message)

    def _log_metrics(self, epoch: int) -> None:
        """Log this reporting boundary once from the finalized metric history."""
        if not self.accelerator.is_main_process():
            return
        for split, history in self.metrics_history.items():
            if epoch not in history:
                continue
            self.logger.info(
                "%s %s - %s: %s", self.PROGRESS_UNIT, epoch, split, history[epoch]
            )

    def _get_batch_size(self, batch_data: dict[str, Any]) -> int:
        return self.get_batch_size(batch_data)

    def get_batch_size(self, batch_data: dict[str, Any]) -> int:
        """Return the logical sample count, independent of views and tensor layout."""
        wrapper = getattr(self, "dataset_wrapper", None)
        if hasattr(wrapper, "get_batch_size"):
            return wrapper.get_batch_size(batch_data)
        return BaseWrapper.get_batch_size(wrapper, batch_data)

    def _dispatch_metrics(
        self, split: str, batch_data: dict[str, Any], outputs: dict[str, Any]
    ) -> None:
        """Route named outputs or legacy probabilities once per manager."""
        probabilities = outputs.get("probabilities", outputs.get("probabilities_tensor"))
        for name, manager in self.metric_managers.items():
            predictions = outputs if hasattr(manager, "finalize") else probabilities
            if predictions is None:
                continue
            with execution_scope(
                component_type="metric_manager", component_name=name, phase=split
            ), torch.no_grad():
                observe_inputs({"outputs": predictions, "batch": batch_data},
                               critical_inputs=getattr(manager, "critical_inputs", None))
                manager.update(split, predictions, batch_data)

    def _step(
        self, split: str, batch_data: dict[str, Any], batch_idx: int = 0
    ) -> dict[str, float]:
        """Run a prepared batch. Keep predictions available only through dispatch."""
        size = self._logical_batch_size
        if type(size) is not int or size <= 0:
            raise ValueError("Logical batch size must be a positive integer")
        train = split == "train"
        with execution_scope(
            current_context() or self.execution, phase=split, batch_size=size,
            component_type="trainer", component_name=f"{split}_step",
        ):
            wrapper = getattr(self, "dataset_wrapper", None)
            if hasattr(wrapper, "validate_batch") and not (
                train and getattr(self, "_batch_validated", False)
            ):
                wrapper.validate_batch(batch_data, size)
            self._loss_weights: dict[str, float] = {}
            self._dispatch_in_loop = True
            try:
                with trace_step(batch_data):
                    if train:
                        self._optimization_weight = size
                        if (
                            type(self).train_step is ComponentDefaults.train_step
                            or not getattr(self.accelerator, "mixed_precision", None)
                        ):
                            outputs = self.train_step(batch_data, batch_idx)
                        else:
                            # Custom steps may mutate parameters between forwards.
                            cache = torch.is_autocast_cache_enabled()
                            try:
                                with self.accelerator.autocast_context():
                                    torch.set_autocast_cache_enabled(False)
                                    outputs = self.train_step(batch_data, batch_idx)
                            finally:
                                torch.set_autocast_cache_enabled(cache)
                    else:
                        with torch.no_grad(), self.accelerator.autocast_context():
                            outputs = getattr(self, f"{split}_step")(batch_data)
                    if not isinstance(outputs, dict):
                        raise TypeError(f"{split}_step must return a dictionary")
                    self._dispatch_metrics(split, batch_data, outputs)
            finally:
                self._dispatch_in_loop = False
                self._optimization_weight = 1
            metrics = self.compute_probability_diagnostics(dict(outputs), batch_data)
            return {
                name: float(value.detach() if torch.is_tensor(value) else value)
                for name, value in metrics.items()
                if isinstance(value, (float, int, np.number))
                or (torch.is_tensor(value) and value.ndim == 0)
            }

    def _update_step_meters(
        self, meters: MeterTracker, metrics: dict[str, float], size: int
    ) -> None:
        """Use an objective's declared denominator independently of sample count."""
        if not self._loss_weights and not any(
            hasattr(meter, "samples") for meter in meters.meters.values()
        ):
            meters.update(metrics, size)
            return
        for key, value in metrics.items():
            weight = self._loss_weights.get(key, size)
            if weight > 0:
                meter = meters.meters.get(key)
                seen = getattr(meter, "samples", getattr(meter, "count", 0))
                meters.update({key: value}, weight)
                meters.meters[key].samples = seen + size

    def _train_batch(self, batch_data: dict[str, Any], batch_idx: int) -> dict[str, float]:
        """Execute a prepared training batch within its logical sample scope."""
        return self._step("train", batch_data, batch_idx)

    def compute_probability_diagnostics(
        self,
        step_metrics: dict[str, Any],
        batch_data: dict[str, Any],
    ) -> dict[str, float]:
        """
        Add probability-distribution diagnostics when step outputs include probabilities.

        This is model-agnostic and only activates if the step metrics dictionary
        contains a probability tensor under ``probabilities_tensor`` or
        ``probabilities``.

        Added metrics:
            - ``prob_entropy_mean``
            - ``prob_confidence_mean``
            - ``prob_margin_mean`` when at least two classes are present
            - ``prob_true_class_mean`` when valid labels are present

        Args:
            step_metrics: Step metrics returned by trainer step function.
            batch_data: Original batch containing labels.

        Returns:
            Step metrics with optional diagnostics added and non-scalar tensors removed.
        """
        prob_key = None
        if "probabilities_tensor" in step_metrics:
            prob_key = "probabilities_tensor"
        elif "probabilities" in step_metrics and torch.is_tensor(
            step_metrics["probabilities"]
        ):
            prob_key = "probabilities"

        if prob_key is None:
            return step_metrics

        probabilities = step_metrics.pop(prob_key)
        if not torch.is_tensor(probabilities):
            return step_metrics

        probabilities = probabilities.detach().float()
        if probabilities.ndim == 1:
            probabilities = probabilities.unsqueeze(0)

        if probabilities.ndim != 2 or probabilities.shape[0] == 0:
            return step_metrics

        if probabilities.shape[1] == 1:
            positive = probabilities.clamp(1e-8, 1.0 - 1e-8)
            probabilities = torch.cat((1.0 - positive, positive), dim=1)

        probs = probabilities.clamp(1e-8, 1.0)
        entropy = -(probs * probs.log()).sum(dim=1)
        step_metrics["prob_entropy_mean"] = entropy.mean().item()
        step_metrics["prob_confidence_mean"] = probs.max(dim=1).values.mean().item()
        if probs.shape[1] > 1:
            top_two = probs.topk(k=2, dim=1).values
            step_metrics["prob_margin_mean"] = (
                top_two[:, 0] - top_two[:, 1]
            ).mean().item()

        labels = batch_data.get("label")
        if not torch.is_tensor(labels):
            return step_metrics
        if labels.dtype not in {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }:
            return step_metrics
        labels = labels.detach().view(-1)
        if labels.numel() != probs.shape[0]:
            return step_metrics
        labels = labels.to(device=probs.device, dtype=torch.long)
        if (labels < 0).any() or (labels >= probs.shape[1]).any():
            return step_metrics
        step_metrics["prob_true_class_mean"] = (
            probs.gather(1, labels.unsqueeze(1)).mean().item()
        )

        return step_metrics

    def _iter_unsized_train_batches(
        self, data_loader: DataLoader
    ) -> Iterator[tuple[int, dict[str, Any], bool]]:
        """Stop all ranks at the shortest finite stream before a DDP forward."""

        iterator = iter(data_loader)
        current_batch: dict[str, Any] | None = None
        has_current = False
        batch_idx = 0
        while True:
            load_error: Exception | None = None
            try:
                next_batch = next(iterator)
                local_status = 1
            except StopIteration:
                next_batch = None
                local_status = 0
            except Exception as error:
                next_batch = None
                local_status = -1
                load_error = error

            status = local_status
            if self.accelerator.use_distributed:
                status_tensor = torch.tensor(
                    local_status,
                    dtype=torch.int32,
                    device=self.accelerator.get_device(),
                )
                dist.all_reduce(status_tensor, op=dist.ReduceOp.MIN)
                status = int(status_tensor.item())

            if status < 0:
                if load_error is not None:
                    raise load_error
                raise RuntimeError("Training data stream failed on another rank")
            if has_current:
                assert current_batch is not None
                yield batch_idx, current_batch, status == 0
                batch_idx += 1
            if status == 0:
                self.logger.info(
                    f"Streaming epoch stopped after {batch_idx} shared batches"
                )
                return
            current_batch = next_batch
            has_current = True

    def _train_epoch(self) -> dict[str, float]:
        """
        Training loop for one epoch.

        Returns:
            Dictionary of training metrics for this epoch
        """
        # Note: Metric managers are optional for self-supervised learning
        # Only warn if none are configured, don't fail
        if not self.metric_managers:
            self.logger.warning(
                "No metric managers configured - metrics will not be tracked"
            )

        self.set_models_mode("train")
        split_text = "train"
        if self.train_loader is None:
            self.logger.warning(
                f"No validation data loader available - skipping {split_text} epoch"
            )
            return {}

        # Metrics tracking
        meters = MeterTracker()

        # Reset metrics for new epoch
        for manager in self.metric_managers.values():
            manager.reset_metrics(split_text)

        data_loader = self.data_loader[split_text]
        if data_loader is None:
            self.logger.warning(
                f"No data loader for split: {split_text} - skipping epoch"
            )
            return {}
        dataset = getattr(data_loader, "dataset", None)
        if getattr(dataset, "is_resampled", False):
            raise ValueError(
                "EpochTrainer needs a finite training stream; use "
                "IterationTrainer for resampled data"
            )

        self.logger.debug(f"Starting training epoch {self.current_epoch}")

        if isinstance(dataset, IterableDataset):
            local_batch_count = None
        else:
            try:
                local_batch_count = len(data_loader)
            except TypeError:
                local_batch_count = None

        if local_batch_count is None:
            batches = self._iter_unsized_train_batches(data_loader)
            total_batches = None
        else:
            min_batch_count = local_batch_count
            if self.accelerator.use_distributed:
                batch_count_tensor = torch.tensor(
                    local_batch_count,
                    dtype=torch.int64,
                    device=self.accelerator.get_device(),
                )
                batch_counts = [
                    torch.zeros_like(batch_count_tensor)
                    for _ in range(dist.get_world_size())
                ]
                dist.all_gather(batch_counts, batch_count_tensor)
                min_batch_count = min(bc.item() for bc in batch_counts)
                if local_batch_count != min_batch_count:
                    self.logger.info(
                        f"Adjusting batch count from {local_batch_count} to "
                        f"{min_batch_count} for consistency across ranks"
                    )
            total_batches = min_batch_count
            batches = (
                (batch_idx, batch_data, batch_idx + 1 == min_batch_count)
                for batch_idx, batch_data in islice(
                    enumerate(data_loader), min_batch_count
                )
            )

        show_progress = self.show_progress and self.accelerator.is_main_process()
        pbar = tqdm(
            batches,
            total=total_batches,
            desc=f"Epoch {self.current_epoch} [{split_text.capitalize()}]",
            leave=False,
            disable=not show_progress,
        )

        for name, optimizer in self.optimizers.items():
            if not self.state.accumulation_steps.get(name):
                optimizer.zero_grad()

        processed_batches = 0
        for batch_idx, batch_data, is_final in pbar:
            self._finalize_accumulation = is_final
            # Move batch to device
            start = time.time()
            batch_data = self.preprocess_batch(batch_data, split_text)
            batch_data = self.accelerator.to_device(batch_data)
            assert isinstance(batch_data, dict), "preprocess_batch must return a dict"
            self.callbacks.on_batch_start(
                batch_idx,
                split_text,
                batch_data,
            )
            # Perform training step
            self.accelerator.finalize_accumulation = self._finalize_accumulation
            try:
                self._logical_batch_size = self._get_batch_size(batch_data)
                step_metrics = self._train_batch(batch_data, batch_idx)
            finally:
                self.accelerator.finalize_accumulation = False
            step_metrics["batch_time"] = time.time() - start
            self.callbacks.on_batch_end(batch_idx, split_text, batch_data)
            batch_size = self._logical_batch_size
            self._update_step_meters(meters, step_metrics, batch_size)
            pbar.set_postfix(meters.get_postfix(self.pbar_metrics[split_text]))

            # Logging (reduced frequency since we have progress bar)
            if batch_idx % self.print_freq == 0 and batch_idx > 0:
                total_text = total_batches if total_batches is not None else "?"
                text = f"Epoch {self.current_epoch} [{batch_idx}/{total_text}] "
                for key, meter in meters.get_averages().items():
                    text += f"{key.capitalize()}: {meter:.4f}  "
                self.logger.info(text)

            self.global_step += 1
            self.state.iteration = self.global_step
            self.state.samples_seen += batch_size
            processed_batches += 1
            self.state.cycle_cursor = processed_batches

        if processed_batches == 0:
            raise RuntimeError("No shared training batches were available this epoch")

        self.finalize_optimization(self.trainer_config.get("final_accumulation", "flush"))
        self.state.epoch += 1
        self.state.cycle_cursor = 0
        self._finalize_accumulation = False
        # CRITICAL: Synchronize all processes after training epoch
        self.accelerator.wait_for_everyone(f"after {split_text} epoch completion")

        # Compute epoch metrics using all metric managers
        epoch_metrics: dict[str, float] = meters.get_averages()
        for manager_name, manager in self.metric_managers.items():
            manager_metrics = manager.compute(split_text)
            self.accelerator.wait_for_everyone(
                f"after computing {split_text} metrics for {manager_name}"
            )
            epoch_metrics.update(manager_metrics)
            epoch_metrics.update(manager.compute_epoch_diagnostics(split_text))
            # Generate plots
            manager.generate_plots(self.current_epoch, split_text)
            self.accelerator.wait_for_everyone(
                f"after generating {split_text} plots for {manager_name}"
            )

        return epoch_metrics

    @contextmanager
    def _synchronize_eval_errors(self, split: str) -> Iterator[None]:
        """Propagate local stream or step failures before the final barrier."""

        local_error: Exception | None = None
        try:
            with execution_scope(stage_name=f"{split}.local"):
                yield
        except Exception as error:
            local_error = error

        if self.accelerator.use_distributed:
            failed = torch.tensor(
                int(local_error is not None),
                dtype=torch.int32,
                device=self.accelerator.get_device(),
            )
            with collective_site(f"{split}/evaluation_errors"):
                dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if failed.item() and local_error is None:
                raise RuntimeError(f"{split} evaluation failed on another rank")
        if local_error is not None:
            raise local_error

    def _collect_eval_meters(
        self, meters: MeterTracker, local_samples: int, split: str
    ) -> dict[str, float]:
        """Combine sample-weighted step metrics after all local eval batches."""

        local_state = (
            local_samples,
            {
                name: (meter.sum, meter.count, getattr(meter, "samples", meter.count))
                for name, meter in meters.meters.items()
            },
        )
        gathered_states = [local_state]
        if self.accelerator.use_distributed:
            gathered_states = [None] * dist.get_world_size()
            with collective_site(f"{split}/step_meters"):
                dist.all_gather_object(gathered_states, local_state)

        sample_counts = [state[0] for state in gathered_states]
        if sum(sample_counts) == 0:
            raise RuntimeError(f"No valid {split} samples were evaluated")
        if len(set(sample_counts)) > 1 and any(
            getattr(manager, "mode", None) == "average" for manager in self.metric_managers.values()
        ):
            raise RuntimeError(
                f"Uneven {split} streams require metric manager mode='gather'"
            )

        totals: dict[str, tuple[float, float]] = {}
        self._eval_counts = {}
        for _, rank_meters in gathered_states:
            for name, (value_sum, count, samples) in rank_meters.items():
                previous_sum, previous_count = totals.get(name, (0.0, 0))
                totals[name] = (previous_sum + value_sum, previous_count + count)
                self._eval_counts[name] = self._eval_counts.get(name, 0) + samples
        self._eval_sample_count = sum(sample_counts)
        return {
            name: value_sum / count
            for name, (value_sum, count) in totals.items()
            if count
        }

    def _evaluation_epoch(self, split: str) -> dict[str, float]:
        """Consume the local shard without per-batch communication, then finalize."""
        self.set_models_mode("eval")
        meters = MeterTracker()
        local_samples = 0
        show_progress = self.show_progress and self.accelerator.is_main_process()
        begin_evaluation(split, self.state)
        with self._synchronize_eval_errors(split), torch.no_grad():
            for manager in self.metric_managers.values():
                manager.reset_metrics(split)
            loader = iter(self.data_loader[split])
            exhausted = object()
            with tqdm(desc=split, leave=False, disable=not show_progress) as pbar:
                batch_idx = 0
                summary = begin_batch(split, batch_idx, self.state)
                while True:
                    with execution_scope(component_type="data_wait", component_name=split):
                        batch = next(loader, exhausted)
                    if batch is exhausted:
                        break
                    if batch is None or (isinstance(batch, dict) and not batch):
                        continue
                    mark_batch()
                    batch = self.preprocess_batch(batch, split)
                    mark_batch("preprocess_ns")
                    batch = self.accelerator.to_device(batch)
                    mark_batch("to_device_ns")  # Host submission only.
                    self._logical_batch_size = self._get_batch_size(batch)
                    observe_batch(batch, self._logical_batch_size)
                    self.callbacks.on_batch_start(batch_idx, split, batch)
                    start = time.monotonic()
                    values = self._step(split, batch, batch_idx)
                    values["batch_time"] = time.monotonic() - start
                    self.callbacks.on_batch_end(batch_idx, split, batch)
                    self._update_step_meters(meters, values, self._logical_batch_size)
                    local_samples += self._logical_batch_size
                    if show_progress:
                        pbar.update()
                        pbar.set_postfix(meters.get_postfix(self.pbar_metrics.get(split, [])))
                    batch_idx += 1
                    end_batch(summary, self.state)
                    summary = begin_batch(split, batch_idx, self.state)
                # Discard the final exhaustion check, which has no batch.
                end_batch(summary, self.state)
            end_local_evaluation()

        values = self._collect_eval_meters(meters, local_samples, split)
        evaluation_id = self.state.evaluation_id + 1
        results = {}
        for name, manager in self.metric_managers.items():
            with execution_scope(component_type="metric_manager", component_name=name):
                with self._synchronize_eval_errors(split):
                    mark_evaluation()
                    if hasattr(manager, "finalize"):
                        metrics = manager.finalize(split, evaluation_id)
                    else:
                        metrics = manager.compute(split)
                    mark_evaluation(name)
                    for key, value in metrics.items():
                        if key in results:
                            raise ValueError(f"Duplicate {split} metric key {key!r} from {name}")
                        results[key] = MetricResult.wrap(
                            value, evaluation_id=evaluation_id, count=self._eval_sample_count
                        )
                    if hasattr(manager, "compute_epoch_diagnostics"):
                        values.update(manager.compute_epoch_diagnostics(split))
                    if hasattr(manager, "generate_plots"):
                        manager.generate_plots(self.current_epoch, split)
        if self.accelerator.use_distributed and any(
            not hasattr(manager, "finalize") for manager in self.metric_managers.values()
        ):
            # Legacy gather managers compute only on rank zero. Decisions must agree.
            shared = [results, values]
            dist.broadcast_object_list(shared, src=0)
            results, values = shared
        end_evaluation()
        self._eval_results = results
        for key, result in results.items():
            if result.status == MetricStatus.VALID:
                values[key] = result.value
            else:
                values.pop(key, None)
        return values

    def _evaluate(self, split: str) -> Mapping[str, MetricResult] | None:
        """Publish one snapshot and evaluate monitors while selected weights are live."""
        if split not in {"validation", "test"}:
            raise ValueError(f"Unsupported evaluation split {split!r}")
        if not self._eval_loader_available(split):
            return None

        index = self.current_epoch
        from dl_core.recovery.state import capture_rng, restore_rng

        rng = capture_rng(self)
        modes = {
            module: module.training
            for root in (*self.models.values(), *self.criterions.values())
            if isinstance(root, nn.Module)
            for module in root.modules()
        }
        # Evaluation broadcasts buffers once. A pending no_sync window may need
        # each rank's previous buffers for the very next training forward.
        local_buffers = [
            (buffer, buffer.detach().clone())
            for model in self.models.values()
            if isinstance(model, torch.nn.parallel.DistributedDataParallel)
            for buffer in model.module.buffers()
        ]
        self._eval_sample_count = None
        self._eval_counts = {}
        self._eval_results = {}
        with execution_scope(current_context() or self.execution, phase=split):
            try:
                getattr(self.callbacks, f"on_{split}_start")(index)
                for criterion in self.criterions.values():
                    if isinstance(criterion, nn.Module):
                        criterion.eval()
                with self._get_eval_param_context():
                    self._evaluating = True
                    values = getattr(self, f"{split}_epoch")()
                    evaluation_id = self.state.evaluation_id + 1
                    results = {
                        f"{split}/{key}": MetricResult.wrap(
                            value, evaluation_id=evaluation_id,
                            count=self._eval_counts.get(key, self._eval_sample_count),
                        )
                        for key, value in {**values, **self._eval_results}.items()
                    }
                    for key, result in results.items():
                        if result.status == MetricStatus.ERROR:
                            raise RuntimeError(f"Metric {key} failed: {result.reason}")
                    self.state.evaluation_id = evaluation_id
                    if split == "validation":
                        self.state.validation_count += 1
                    else:
                        self.state.test_count += 1
                    snapshot = self.snapshots[split] = MappingProxyType(results)
                    values = {
                        key.removeprefix(f"{split}/"): result.value
                        for key, result in results.items()
                        if result.status == MetricStatus.VALID
                    }
                    self.metrics_history[split].pop(index, None)
                    self.set_metrics(split, values)
                    if split == "validation":
                        self.step_schedulers("validation", results=snapshot)
                    if hasattr(self.callbacks, "on_snapshot"):
                        self.callbacks.on_snapshot(split, index, evaluation_id, snapshot)
                    getattr(self.callbacks, f"on_{split}_end")(index, values)
                    return snapshot
            finally:
                self._evaluating = False
                with torch.no_grad():
                    for buffer, saved in local_buffers:
                        buffer.copy_(saved)
                for module, training in modes.items():
                    module.training = training
                restore_rng(self, rng)

    # =======================================================================
    # Methods that can be overridden by subclasses
    # ======================================================================
    def run(self) -> None:
        """Run one attempt, restoring the caller's execution context on exit."""
        diagnostics = self.config.get("diagnostics", True)
        if not isinstance(diagnostics, (bool, Mapping)):
            raise TypeError("diagnostics must be a boolean or mapping")
        options = dict(diagnostics) if isinstance(diagnostics, Mapping) else {}
        enabled = diagnostics is not False and options.pop("enabled", True)
        if enabled and hasattr(self, "artifact_manager"):
            from dl_core.diagnostics.session import Session

            scope = Session(self.execution, self.artifact_manager.run_dir, **options)
        else:
            scope = execution_scope(self.execution)
        original = self.execution
        with scope as self.execution:
            try:
                self._run()
            finally:
                self.execution = original

    def setup(self) -> None:
        """Prepare the accelerator, loaders, runtime configuration and components."""
        self._setup()

    def setup_accelerator(self) -> None:
        """
        Setup accelerator.
        Calls the internal _setup_accelerator method.
        """
        self._setup_accelerator()

    def setup_artifact_manager(self) -> None:
        """
        Setup artifact manager.
        Calls the internal _setup_artifact_manager method.
        """
        self._setup_artifact_manager()

    def setup_data(self) -> None:
        """
        Setup data loaders.
        """
        self._setup_data()

    def setup_ema(self) -> None:
        """Setup optional EMA manager."""
        self._setup_ema()

    def setup_callbacks(self) -> None:
        """
        Setup callbacks.
        """
        self._setup_callbacks()

    def load_continue_model(self) -> None:
        """
        Load checkpoint if resuming training.
        Calls the internal _load_continue_model method.
        """
        self._load_continue_model()

    def set_models_mode(self, mode: str) -> None:
        """
        Set all models to train or eval mode.
        Calls the internal _set_models_mode method.

        Args:
            mode: 'train' or 'eval'
        """
        self._set_models_mode(mode)

    def preprocess_batch(self, batch_data: dict, split: str) -> dict:
        """
        Preprocess batch data before feeding into the model.

        Args:
            batch_data: Input batch data
            split: Data split ('train', 'validation', 'test')

        Returns:
            Preprocessed batch data
        """
        return batch_data

    def setup_current_epoch(self, epoch: int) -> None:
        """
        Setup operations at the start of each epoch.

        Args:
            epoch: Current epoch number
        """
        self._setup_current_epoch(epoch)

    def set_metrics(self, split, metrics: dict[str, float]) -> None:
        """
        Set metrics for the given split and current epoch.

        Args:
            split: Data split ('train', 'validation', 'test')
            metrics: Dictionary of metrics to set
        """
        self._set_metrics(split, metrics)

    def compile_epoch_logs(self) -> dict:
        """
        Compile epoch-level logs for checkpointing and callbacks.
        Called at the end of each epoch to gather all metrics into a single
        dictionary for easy access.

        Args:
            None
        Returns:
            Dictionary of compiled epoch-level logs
        """
        return self._compile_epoch_logs()

    def broadcast_stop_training(self) -> None:
        """
        Broadcast early stopping decision to all ranks.
        Calls the internal _broadcast_stop_training method.
        """
        self._broadcast_stop_training()

    # =======================================================================
    # Main training loop
    # =======================================================================
    def perform_training(self) -> None:
        """
        Main training loop.
        """
        self._perform_training()

    def perform_baseline_evaluation(self) -> None:
        """
        Perform baseline evaluation before training.
        """
        self._perform_baseline_evaluation()

    def test(self) -> dict[str, float]:
        """
        Standalone testing/evaluation method.

        Runs model evaluation on test set without training.

        Returns:
            Dictionary of test metrics
        """
        self.logger.info("Starting standalone testing/evaluation")

        if not self.metric_managers:
            raise RuntimeError(
                "At least one metric manager must be setup before testing"
            )

        # Update metric managers epoch (use current_epoch or 0)
        test_epoch = max(self.current_epoch, 1)
        for manager in self.metric_managers.values():
            manager.set_epoch(test_epoch)

        # Run test evaluation
        test_metrics = self.test_epoch()

        # Log final test results
        self.logger.info("=== FINAL TEST RESULTS ===")

        # Use metric managers for detailed logging
        for name, manager in self.metric_managers.items():
            manager.print_logs("test")

        self.logger.info("Testing completed")
        return test_metrics

    def train_epoch(self) -> dict[str, float]:
        """
        Execute one training epoch.

        Runs training loop for all batches in train_loader, computes metrics,
        and returns aggregated results. Calls _train_epoch() internally.

        The internal method handles:
        - Setting models to train mode
        - Batch preprocessing and device placement
        - Calling train_step() for each batch
        - Metric aggregation via MeterTracker
        - Synchronization across distributed processes

        Returns:
            Dictionary of epoch-level training metrics (loss, accuracy, etc.)

        Note:
            Override train_step() to customize per-batch training logic,
            not this method.
        """
        return self._train_epoch()

    def test_epoch(self) -> dict[str, float]:
        """
        Test loop for one epoch.

        Returns:
            Dictionary of test metrics for this epoch
        """
        if getattr(self, "_evaluating", False):
            return self._evaluation_epoch("test")
        if not self._eval_loader_available("test"):
            return {}
        with self._get_eval_param_context():
            return self._evaluation_epoch("test")

    def validation_epoch(self) -> dict[str, float]:
        """
        Validation loop for one epoch.

        Returns:
            Dictionary of validation metrics for this epoch
        """
        if getattr(self, "_evaluating", False):
            return self._evaluation_epoch("validation")
        if not self._eval_loader_available("validation"):
            return {}
        with self._get_eval_param_context():
            return self._evaluation_epoch("validation")

    def overfit_step(
        self,
        train_batch: dict[str, torch.Tensor],
        test_batch: dict[str, torch.Tensor],
        iteration: int,
        batch_idx: int = 0,
    ) -> dict[str, Any]:
        """
        Perform one overfitting iteration with train and test evaluation.

        This method is called by _overfit_single_batch for each iteration.
        Trainers should override this to implement trainer-specific logic
        for computing losses and accuracies on both train and test batches.

        The trainer is responsible for:
        - Setting model mode (train/eval) as needed
        - Running forward/backward on train batch
        - Running forward (no gradients) on test batch
        - Computing all relevant metrics
        - Determining early stopping condition

        Args:
            train_batch: Single batch from train loader (already preprocessed)
            test_batch: Single batch from test loader (already preprocessed)
            iteration: Current iteration number
            batch_idx: Index of the batch (0 to overfit_num_batches-1)

        Returns:
            Dictionary with metrics. All keys are logged and displayed in progress bar
            except for 'stop' which controls early stopping:

            Required keys:
                - train_loss (float): Loss on train batch
                - test_loss (float): Loss on test batch
                - train_accuracy (float): Accuracy on train batch
                - test_accuracy (float): Accuracy on test batch
                - stop (bool): Ignored in multi-batch mode (base trainer computes stop)

            Optional keys:
                Any additional metrics (e.g., spatial_loss, temporal_loss) will be
                logged and displayed in the progress bar.

        Example:
            return {
                "train_loss": 0.4,
                "test_loss": 0.5,
                "train_accuracy": 0.95,
                "test_accuracy": 1.0,
                "spatial_loss": 0.3,  # Optional trainer-specific metric
                "temporal_loss": 0.5,  # Optional trainer-specific metric
                "stop": True  # Ignored - stop computed from averaged metrics
            }
        """
        # Default implementation for standard trainers
        # Subclasses with special logic (e.g., video models) should override this

        # ===== TRAIN STEP =====
        self.set_models_mode("train")
        train_metrics = self.train_step(train_batch, iteration)
        train_loss = train_metrics.get("loss", 0.0)

        # Calculate train accuracy
        with torch.no_grad():
            model_output = self.model(train_batch)
            probs = model_output.get("probabilities")
            if probs is None:
                logits = model_output.get("logits")
                if logits is not None:
                    probs = torch.nn.functional.softmax(logits, dim=-1)

            if probs is not None:
                preds = probs.argmax(dim=-1)
                labels = train_batch["label"]
                train_accuracy = (preds == labels).float().mean().item()
            else:
                train_accuracy = 0.0

        # ===== TEST STEP (EVAL MODE) =====
        self.set_models_mode("eval")

        with torch.no_grad():
            # Forward on test batch
            test_output = self.model(test_batch)

            # Calculate test loss
            test_loss_value = 0.0
            labels = test_batch["label"]
            for name, criterion in self.criterions.items():
                logits = test_output.get("logits")
                loss_output = criterion(logits, labels)

                if isinstance(loss_output, dict):
                    test_loss_value = loss_output["loss"].item()
                else:
                    test_loss_value = loss_output.item()
                break  # Use first criterion

            # Calculate test accuracy
            probs = test_output.get("probabilities")
            if probs is None:
                logits = test_output.get("logits")
                if logits is not None:
                    probs = torch.nn.functional.softmax(logits, dim=-1)

            if probs is not None:
                preds = probs.argmax(dim=-1)
                test_accuracy = (preds == labels).float().mean().item()
            else:
                test_accuracy = 0.0

        # Early stopping condition: test accuracy reaches 1.0
        should_stop = test_accuracy >= 1.0

        return {
            "train_loss": train_loss,
            "test_loss": test_loss_value,
            "train_acc": train_accuracy,
            "test_acc": test_accuracy,
            "stop": should_stop,
        }

    def log_metrics(self, epoch: int) -> None:
        """
        Log metrics for an epoch.
        Calls the internal _log_metrics method.

        Args:
            epoch: Epoch number
            epoch_logs: Nested dict with structure:
                {
                    "train": {"loss": 0.5, "accuracy": 0.95},
                    "validation": {"loss": 0.6, "accuracy": 0.93},
                    "test": {"eer": 0.03, "accuracy": 0.97},
                    "epoch": {"weights/total_norm": 45.3, "gradients/layer1": 2.1}
                }
        """
        self._log_metrics(epoch)

    def save_checkpoint(self, epoch: int, filename: str | None = None) -> None:
        """
        Save model checkpoint with simplified approach.
        It saves models states, optimizers, schedulers, criterions, callback states,
        config, best_metric, epoch, train/test metrics, global_step.

        Args:
            epoch: Current epoch number
            filename: Optional checkpoint filename override
        """
        self._save_checkpoint(epoch, filename=filename)

    def save_selected_weights(self, index: int, callback_id: str) -> None:
        """Persist the exact evaluated parameters without flushing pending gradients."""
        if not self.accelerator.is_main_process():
            return
        selected = [
            name for name, (kind, options) in component_specs(self.config, "callbacks").items()
            if kind == "checkpoint" and options.get("enabled", True)
        ]
        filename = "best.pth"
        if selected and callback_id != selected[0]:
            if Path(callback_id).name != callback_id or "\\" in callback_id:
                raise ValueError("Checkpoint callback IDs must be safe filenames")
            filename = f"best_{callback_id}.pth"
        evaluation_id = self.state.evaluation_id
        for callback in self.callbacks.callbacks:
            if callback.callback_id == callback_id:
                if getattr(getattr(callback, "metric_monitor", None), "split", None) == "train":
                    evaluation_id = f"train:{index}"
                break
        payload = {
            self.PROGRESS_UNIT: index,
            "evaluation_id": evaluation_id,
            "callback_id": callback_id,
            "config": snapshot_config(self.config),
            "models_state_dict": {
                name: self.accelerator.unwrap_model(model).state_dict()
                for name, model in self.models.items()
            },
        }
        atomic_torch_save(payload, self.artifact_manager.get_final_checkpoint_path(filename))

    def select_checkpoint(self) -> Path | None:
        """
        Return the checkpoint path used by post-training work.

        The default keeps existing checkpoint-callback behavior authoritative by
        preferring the callback-managed ``best.pth`` alias, then falling back to
        the trainer-managed ``latest.pth`` alias. Override this method to choose
        a checkpoint with custom single- or multi-metric logic.
        """
        artifact_manager = getattr(self, "artifact_manager", None)
        if artifact_manager is None:
            return None

        for checkpoint_name in ("best.pth", "latest.pth"):
            checkpoint_path = artifact_manager.get_final_checkpoint_path(
                checkpoint_name
            )
            if checkpoint_path.exists():
                return checkpoint_path

        return None

    def post_training(self, checkpoint_path: Path | None) -> None:
        """
        Run optional completed-training work after the main training loop.

        Override this hook to evaluate or export a selected checkpoint after
        training succeeds. The hook runs before run-analysis artifacts are
        persisted and before tracking callbacks upload finalized artifacts.

        Args:
            checkpoint_path: Path returned by :meth:`select_checkpoint`, or
                ``None`` when no checkpoint is available.
        """

    def register_model_states(self, checkpoint_dict: dict) -> None:
        """
        Register model states in checkpoint dict. Override in subclasses if needed.

        Default implementation handles single model case.
        Uses accelerator.unwrap_model() to handle DDP unwrapping. When EMA is
        enabled and checkpoint export is allowed, the payload includes both the
        EMA resume metadata and a full drop-in ``ema_models_state_dict`` for
        evaluator-side loading.

        Args:
            checkpoint_dict: Dictionary to add model states to

        Example for multi-model trainers:
        ```python
        def register_model_states(self, checkpoint_dict: dict) -> None:
            # Unwrap models before saving (handles DDP)
            teacher_unwrapped = self.accelerator.unwrap_model(self.teacher)
            student_unwrapped = self.accelerator.unwrap_model(self.student)
            model_unwrapped = self.accelerator.unwrap_model(self.model)

            checkpoint_dict["teacher_state_dict"] = teacher_unwrapped.state_dict()
            checkpoint_dict["student_state_dict"] = student_unwrapped.state_dict()
            checkpoint_dict["model_state_dict"] = model_unwrapped.state_dict()
        ```
        """
        # Unwrap model (handles DDP)
        checkpoint_dict["models_state_dict"] = {}
        for name, model in self.models.items():
            unwrapped_model = self.accelerator.unwrap_model(model)
            checkpoint_dict["models_state_dict"][name] = unwrapped_model.state_dict()
        if self.ema is not None and self.ema.save_in_checkpoint:
            checkpoint_dict["ema_state_dict"] = self.ema.state_dict()
            checkpoint_dict["ema_models_state_dict"] = self.ema.model_state_dicts()

    def load_model_states(self, checkpoint: dict) -> None:
        """
        Load model states from checkpoint. Override in subclasses if needed.

        Args:
            checkpoint: Checkpoint dictionary containing model states

        Example for multi-model trainers:
        ```python
        def load_model_states(self, checkpoint: dict) -> None:
            if "teacher_state_dict" in checkpoint:
                self.teacher.load_state_dict(checkpoint["teacher_state_dict"])
            if "student_state_dict" in checkpoint:
                self.student.load_state_dict(checkpoint["student_state_dict"])
            if "model_state_dict" in checkpoint and self.model is not None:
                self.model.load_state_dict(checkpoint["model_state_dict"])
        ```
        """
        # Default implementation loads single model if it exists
        if "models_state_dict" not in checkpoint:
            self.logger.warning("No model states found in checkpoint to load")
            return

        # Unwrap model to handle DDP wrapping (removes 'module.' prefix)
        for name, model in self.models.items():
            unwrapped_model = self.accelerator.unwrap_model(model)
            unwrapped_model.load_state_dict(checkpoint["models_state_dict"][name])
            self.logger.info(f"Loaded {name} model state")

        if self.ema is not None and "ema_state_dict" in checkpoint:
            self.ema.load_state_dict(checkpoint["ema_state_dict"])
            self.logger.info("Loaded EMA state")
        elif self.ema is not None:
            self.logger.warning(
                "EMA is enabled but checkpoint has no ema_state_dict; starting fresh EMA"
            )

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load model checkpoint with support for multiple optimizers and schedulers.
        Calls internal method to load model states.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        self._load_checkpoint(checkpoint_path)

    def restore_progress_state(self, checkpoint: dict[str, Any]) -> None:
        """Restore epoch and batch progress from a checkpoint payload."""

        if "best_metric" in checkpoint:
            self.best_metric = checkpoint["best_metric"]
        if "epochs_no_improvement" in checkpoint:
            self.epochs_no_improvement = int(checkpoint["epochs_no_improvement"])
        if "global_step" in checkpoint:
            self.global_step = int(checkpoint["global_step"])
        if "epoch" in checkpoint:
            self.setup_current_epoch(int(checkpoint["epoch"]))
            self.logger.info(f"Resuming from epoch {self.current_epoch}")

    def finalize_training(self, synchronize: bool = True) -> None:
        self._finalize_training(synchronize=synchronize)

    # =======================================================================
    # Additional utility methods
    # =======================================================================

    def get_trainer_info(self) -> dict[str, Any]:
        """
        Get information about this trainer.

        Returns:
            Dictionary containing trainer metadata
        """
        progress_unit = self.PROGRESS_UNIT
        progress_units = self.PROGRESS_UNITS
        info = {
            "name": self.__class__.__name__,
            "models": [x.name for x in self.models.values()],
            "config": self.config,
            f"current_{progress_unit}": getattr(
                self,
                f"current_{progress_unit}",
            ),
            f"total_{progress_units}": getattr(self, progress_units),
            "global_step": self.global_step,
            "callbacks": [x.__class__.__name__ for x in self.callbacks.callbacks],
            "dataloaders": {},
        }
        if hasattr(self, "data_cycle"):
            info["data_cycle"] = self.data_cycle

        for split, loader in (
            ("train", self.train_loader),
            ("validation", self.validation_loader),
            ("test", self.test_loader),
        ):
            if loader is None:
                info["dataloaders"][split] = 0
                continue
            try:
                info["dataloaders"][split] = len(loader)
            except TypeError:
                info["dataloaders"][split] = None

        # Add metric managers info
        if self.metric_managers:
            info["metric_managers"] = {}
            for name, manager in self.metric_managers.items():
                info["metric_managers"][name] = manager.get_metric_info()

        return info

    @classmethod
    def compute_model_weight_norms(cls, model: nn.Module) -> dict[str, float]:
        """
        Compute norms of model weights for monitoring gradient flow and weight changes.

        Returns:
            Dictionary of weight norms by layer/parameter type
        """

        weight_norms = {}

        try:
            # Overall model weight norm
            total_norm = 0.0
            total_params = 0

            for name, param in model.named_parameters():
                if param.requires_grad:
                    # Parameter weight norm
                    param_norm = param.data.norm().item()
                    weight_norms[f"weights/{name.replace('.', '_')}"] = param_norm

                    if param.grad is not None:
                        # Gradient norm
                        grad_norm = param.grad.data.norm().item()
                        weight_norms[f"gradients/{name.replace('.', '_')}"] = grad_norm

                    total_norm += param_norm**2
                    total_params += param.numel()

            # Overall norms
            weight_norms["weights/total_norm"] = total_norm**0.5
            weight_norms["weights/mean_norm"] = (
                total_norm / max(total_params, 1)
            ) ** 0.5

            weight_norms["weights/total_paras"] = total_params
            # Layer-wise statistics
            layer_norms = {}
            for name, module in model.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d, nn.BatchNorm2d)):
                    layer_weights = []
                    for param_name, param in module.named_parameters():
                        if param.requires_grad:
                            layer_weights.append(param.data.norm().item())

                    if layer_weights:
                        layer_key = (
                            f"layers/{name.replace('.', '_')}"
                            if name
                            else "layers/root"
                        )
                        layer_norms[layer_key] = np.mean(layer_weights)

            weight_norms.update(layer_norms)

        except Exception as e:
            logger.warning(f"Failed to compute weight norms: {e}")

        return weight_norms

    # =======================================================================
    # Properties for easy access
    # ======================================================================

    @property
    def train_loader(self) -> DataLoader | None:
        return self.data_loader["train"]

    @property
    def validation_loader(self) -> DataLoader | None:
        return self.data_loader["validation"]

    @property
    def test_loader(self) -> DataLoader | None:
        return self.data_loader["test"]

    @property
    def model(self) -> BaseModel:
        if len(self.models) != 1:
            raise AttributeError(
                "Multiple models found. Please access the specific model from the 'models' dict."
            )
        return next(iter(self.models.values()))

    @property
    def criterion(self) -> BaseCriterion:
        if len(self.criterions) != 1:
            raise AttributeError(
                "Multiple models found. Please access the specific model from the 'models' dict."
            )
        return next(iter(self.criterions.values()))

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        if len(self.optimizers) != 1:
            raise AttributeError(
                "Multiple optimizers found. Please access the specific optimizer from the 'optimizers' dict."
            )
        return next(iter(self.optimizers.values()))

    @property
    def scheduler(self) -> torch.optim.lr_scheduler.LRScheduler:
        if len(self.schedulers) != 1:
            raise AttributeError(
                "Multiple schedulers found. Please access the specific scheduler from the 'schedulers' dict."
            )
        return next(iter(self.schedulers.values()))

    @property
    def train_metrics(self) -> dict[int, dict[str, float]]:
        """Get training metrics history."""
        if not self.accelerator.is_main_process():
            self.logger.warning(
                "Accessing train_metrics on non-main process may return incomplete data"
                "Metrics history is only fully populated on main process."
            )
        return self.metrics_history["train"]

    @property
    def validation_metrics(self) -> dict[int, dict[str, float]]:
        """Get validation metrics history."""
        if not self.accelerator.is_main_process():
            self.logger.warning(
                "Accessing validation_metrics on non-main process may return incomplete data"
                "Metrics history is only fully populated on main process."
            )
        return self.metrics_history["validation"]

    @property
    def test_metrics(self) -> dict[int, dict[str, float]]:
        """Get test metrics history."""
        if not self.accelerator.is_main_process():
            self.logger.warning(
                "Accessing test_metrics on non-main process may return incomplete data"
                "Metrics history is only fully populated on main process."
            )
        return self.metrics_history["test"]

    @property
    def current_metrics(self) -> dict[str, dict[str, float]]:
        """
        Get metrics for current epoch across all splits.

        Returns:
            {
                "train": {"loss": 0.5, "acc": 0.9},
                "validation": {"loss": 0.6, "acc": 0.88},
                "test": {"loss": 0.55, "acc": 0.89}
            }
        """
        epoch = self.current_epoch
        return {
            split: self.metrics_history[split].get(epoch, {})
            for split in ["train", "validation", "test"]
        }


def __getattr__(name: str) -> type[BaseTrainer]:
    """Resolve legacy imports without introducing a second lifecycle."""
    if name == "EpochTrainer":
        from .iteration_trainer import Trainer

        return Trainer
    raise AttributeError(name)
