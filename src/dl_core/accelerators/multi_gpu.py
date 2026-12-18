"""Multi-GPU accelerator with DistributedDataParallel support."""

import os
from contextlib import nullcontext
from functools import partial
from typing import Any, ContextManager, Dict, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.amp import GradScaler  # pyright: ignore[reportPrivateImportUsage]
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer
from torch.utils.data import DataLoader, IterableDataset, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from dl_core.core.base_accelerator import BaseAccelerator
from dl_core.core.config_metadata import config_field
from dl_core.core.registry import register_accelerator
from dl_core.diagnostics.distributed import collective_site
from dl_core.execution.context import current_context
from dl_core.utils.common import WORKER_RANK_SEED_STRIDE, seed_worker


def _check_forward_scope(model: nn.Module, inputs: tuple[Any, ...]) -> None:
    """Reject callback forwards that could leave other ranks waiting in DDP."""
    context = current_context()
    if context is not None and context.callback_scope in ("main_rank", "per_rank"):
        raise RuntimeError("DDP forward requires an all_ranks callback")


@register_accelerator("multi_gpu")
class MultiGPUAccelerator(BaseAccelerator):
    """
    Multi-GPU accelerator using DistributedDataParallel.

    Features:
    - DDP for multi-GPU training
    - Distributed sampler for dataloaders
    - FP16 mixed precision support
    - Gradient accumulation
    - Process synchronization
    - Rank-aware logging

    Usage:
        Launch with: torchrun --nproc_per_node=N train.py
    """

    CONFIG_FIELDS = BaseAccelerator.CONFIG_FIELDS + [
        config_field(
            "backend",
            "str",
            "Distributed backend to initialize, typically 'nccl' or 'gloo'.",
            default="nccl",
        ),
        config_field(
            "find_unused_parameters",
            "bool",
            "Enable DDP unused-parameter detection for dynamic graphs.",
            default=False,
        ),
    ]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        # Initialize distributed (works for both single and multi-GPU)
        self._init_distributed()

        # Get local rank from environment
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        # Set device
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.use_distributed = True

        # Mixed precision setup
        # Only FP16 requires GradScaler; BF16 does not need it
        if self.mixed_precision == "fp16" and self.device.type == "cuda":
            self.scaler = GradScaler("cuda")
            self.logger.info("Mixed precision: FP16 with GradScaler")
        elif self.mixed_precision == "bf16":
            self.logger.info("Mixed precision: BF16 (no GradScaler needed)")

        # Store samplers for epoch setting
        self.samplers = {}

    def autocast_context(self) -> ContextManager:
        """
        Return autocast context manager for mixed precision forward/backward pass.

        Supports both FP16 and BF16 mixed precision training.
        FP16 uses GradScaler for loss scaling, BF16 does not require it.

        Returns:
            torch.autocast context if mixed precision enabled, nullcontext otherwise
        """
        if self._autocast_dtype is not None and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=self._autocast_dtype)
        return nullcontext()

    def _init_distributed(self) -> None:
        """Initialize distributed process group for single or multi-GPU."""
        if not dist.is_initialized():
            # Check if we're in a torchrun/distributed environment
            if "RANK" not in os.environ:
                # Not launched with torchrun - set up for single GPU mode
                os.environ["RANK"] = "0"
                os.environ["WORLD_SIZE"] = "1"
                os.environ["LOCAL_RANK"] = "0"
                os.environ["MASTER_ADDR"] = "localhost"
                os.environ["MASTER_PORT"] = "12355"

            # Get backend from config or default to nccl
            backend = self.config.get("backend", "nccl")

            # Try to initialize process group with specified backend
            try:
                dist.init_process_group(backend=backend)
            except Exception as e:
                # If NCCL fails, try gloo as fallback
                if backend == "nccl":
                    self.logger.warning(f"Failed to initialize NCCL backend: {e}")
                    self.logger.warning("Falling back to gloo backend")
                    dist.init_process_group(backend="gloo")
                else:
                    raise

    def prepare(
        self,
        models: Dict[str, Any] | None = None,
        optimizers: Dict[str, Optimizer] | None = None,
        criterions: Dict[str, Any] | None = None,
        schedulers: Dict[str, Any] | None = None,
        dataloaders: Dict[str, DataLoader | None] | None = None,
    ) -> Tuple[Dict, Dict, Dict, Dict, Dict]:
        """
        Prepare components for DDP training.

        - Wraps model with DDP for distributed training
        - Moves criterions to device
        - Partitions loaders separately from component construction
        - Optimizers and schedulers returned unchanged
        """
        prepared_models = {}
        for name, model in (models or {}).items():
            model = model.to(self.device)
            if any(p.requires_grad for p in model.parameters()):
                model = DDP(
                    model,
                    device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                    find_unused_parameters=self.config.get("find_unused_parameters", False),
                )
                model.register_forward_pre_hook(_check_forward_scope)
            else:
                for tensor in (*model.parameters(), *model.buffers()):
                    dist.broadcast(tensor.detach(), src=0)
            prepared_models[name] = model

        prepared_criterions = {}
        for name, criterion in (criterions or {}).items():
            if isinstance(criterion, nn.Module):
                criterion = criterion.to(self.device)
                # Criterion APIs remain unwrapped. Named optimization reduces
                # owned criterion gradients explicitly at each update.
                for tensor in (*criterion.parameters(), *criterion.buffers()):
                    dist.broadcast(tensor.detach(), src=0)
            prepared_criterions[name] = criterion
        return (
            prepared_models,
            optimizers or {},
            prepared_criterions,
            schedulers or {},
            self.prepare_loaders(dataloaders or {}),
        )

    def prepare_loaders(
        self, dataloaders: dict[str, DataLoader | None]
    ) -> dict[str, DataLoader | None]:
        """Shard training data and evaluate each sample exactly once."""
        prepared = dict(dataloaders)
        for name, loader in dataloaders.items():
            if loader is None:
                continue
            if getattr(loader.batch_sampler, "is_distributed", False):
                self.samplers[name] = loader.batch_sampler
                continue
            if isinstance(loader.dataset, IterableDataset):
                continue
            if loader.batch_size is None and loader.batch_sampler is not None:
                if self.world_size == 1:
                    continue
                raise ValueError(
                    f"Custom {name} batch_sampler cannot be repartitioned automatically. "
                    "Return a rank-aware sampler with is_distributed=True from build_batch_sampler."
                )
            if name == "train":
                sampler = DistributedSampler(
                    loader.dataset,
                    num_replicas=self.world_size,
                    rank=self.global_rank,
                    shuffle=not isinstance(loader.sampler, SequentialSampler),
                    seed=self.seed,
                )
                self.samplers[name] = sampler
            else:
                # DistributedSampler pads uneven splits by repeating samples.
                sampler = range(self.global_rank, len(loader.dataset), self.world_size)
            init_worker = loader.worker_init_fn
            if init_worker is None or init_worker is seed_worker:
                init_worker = partial(seed_worker, base_seed=self.global_rank * WORKER_RANK_SEED_STRIDE)
            prepared[name] = DataLoader(
                loader.dataset,
                batch_size=loader.batch_size,
                sampler=sampler,
                num_workers=loader.num_workers,
                pin_memory=loader.pin_memory,
                drop_last=loader.drop_last if name == "train" else False,
                collate_fn=loader.collate_fn,
                prefetch_factor=loader.prefetch_factor,
                persistent_workers=loader.persistent_workers,
                worker_init_fn=init_worker,
                generator=loader.generator,
                timeout=loader.timeout,
                multiprocessing_context=loader.multiprocessing_context,
                **({"in_order": loader.in_order} if hasattr(loader, "in_order") else {}),
            )
        return prepared

    def backward(
        self,
        loss: torch.Tensor,
        model: nn.Module | None = None,
        finalize: bool = False,
    ) -> None:
        """Synchronize normally when the forward ran outside a named scope."""
        del finalize
        if not isinstance(model, DDP):
            raise ValueError("Model must be a DDP instance for MultiGPUAccelerator")
        loss = loss / self.gradient_accumulation_steps
        if self.scaler is not None:
            loss = self.scaler.scale(loss)
        loss.backward()

    def get_device(self) -> torch.device:
        """Return local GPU device."""
        return self.device

    def unwrap_model(self, model: nn.Module) -> nn.Module:
        """
        Unwrap DDP model to get raw model.

        DDP wraps the model and adds 'module.' prefix to state dict keys.
        This method returns the underlying model without the wrapper.

        Args:
            model: Potentially DDP-wrapped model

        Returns:
            Raw model without DDP wrapper
        """
        if isinstance(model, DDP):
            return model.module
        return model

    def prepare_eval_models(
        self, models: Dict[str, nn.Module]
    ) -> Dict[str, nn.Module]:
        """Sync buffers once, then avoid DDP collectives in uneven eval loops."""

        prepared = {}
        for name, model in models.items():
            if any(getattr(m, "requires_eval_collectives", False) for m in model.modules()):
                raise ValueError(
                    f"Model {name!r} requires collectives during uneven evaluation"
                )
            if isinstance(model, DDP):
                for buffer in model.module.buffers():
                    dist.broadcast(buffer, src=0)
                prepared[name] = model.module
            else:
                prepared[name] = model
        return prepared

    def is_main_process(self) -> bool:
        """Check if current process is rank 0."""
        return self.global_rank == 0

    def wait_for_everyone(self, message: str = "") -> None:
        """Synchronize all processes."""
        if message:
            self.logger.debug(f"Waiting for all processes: {message}")
        with collective_site(message):
            dist.barrier()
        if message:
            self.logger.debug(f"All processes synchronized: {message}")

    def gather_for_metrics(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Gather and average tensor across all processes for metrics.

        This is used to compute accurate metrics across all GPUs by averaging
        the values from each process. Typically used for loss and accuracy metrics.

        Args:
            tensor: Tensor to gather and average (should be scalar or will be averaged)

        Returns:
            Averaged tensor (only valid on rank 0, others return original)
        """
        if not dist.is_initialized():
            return tensor

        # Ensure tensor is on the correct device and is a float
        tensor = tensor.detach().clone().to(self.device)
        if tensor.dim() == 0:
            tensor = tensor.unsqueeze(0)

        # All-reduce to sum across processes
        dist.all_reduce(tensor, op=dist.ReduceOp.AVG)

        # Return scalar if original was scalar
        return tensor.squeeze()

    def set_sampler_epoch(self, epoch: int) -> None:
        """
        Set epoch for all distributed samplers.

        This ensures different shuffling for each epoch while maintaining
        reproducibility across runs with the same seed.

        Args:
            epoch: Current epoch number
        """
        for name, sampler in self.samplers.items():
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

    def cleanup(self) -> None:
        """
        Cleanup distributed resources.

        Properly destroys the process group to avoid resource leaks.
        Should be called at the end of training.
        """
        if dist.is_initialized():
            dist.destroy_process_group()
