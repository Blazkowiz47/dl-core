"""Independent optimization references for P07."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

from dl_core.accelerators.cpu import CPUAccelerator
from dl_core.accelerators.multi_gpu import MultiGPUAccelerator
from dl_core.accelerators.single_gpu import SingleGPUAccelerator
from dl_core.core.base_callback import CallbackList
from dl_core.core.iteration_trainer import Trainer
from dl_core.core.optimization import Optimization
from dl_core.core.registry import SCHEDULER_REGISTRY
from dl_core.criterions.crossentropy import CrossEntropy
from dl_core.execution import TrainingState, execution_scope
from dl_core.schedulers import ReduceLROnPlateau
from dl_core.utils import seed_worker
from dl_core.utils.ema import ExponentialMovingAverage


class _Fixture(Optimization):
    def __init__(self, **targets: int) -> None:
        self.config = {
            "optimizers": {
                name: {"gradient_accumulation_steps": target} for name, target in targets.items()
            }
        }
        self.state = TrainingState()
        self.accelerator = CPUAccelerator({})
        self.models = {name: nn.Linear(1, 1, bias=False) for name in targets}
        for model in self.models.values():
            nn.init.constant_(model.weight, 0.25)
        self.optimizers = {
            name: SGD(model.parameters(), lr=0.1) for name, model in self.models.items()
        }
        self.schedulers = {
            name: StepLR(opt, step_size=1, gamma=1) for name, opt in self.optimizers.items()
        }
        self.ema = ExponentialMovingAverage(self.models, decay=0.5)
        self.accelerator.set_ema_manager(self.ema)

    def contribute(self, name: str, data: list[float]) -> bool:
        with self.optimization_context(name):
            output = self.models[name](torch.tensor(data).view(-1, 1))
            self.backward((output - 1).square().mean(), weight=len(data))
        return self.optimizer_step(name)


@pytest.mark.parametrize(("policy", "updates"), [("flush", 3), ("drop", 2)])
def test_weighted_reference_and_partial_policy(policy: str, updates: int) -> None:
    trainer = _Fixture(main=4)
    reference = nn.Parameter(torch.tensor(0.25))
    optimizer = SGD([reference], lr=0.1)
    samples = []
    for i in range(10):
        data = [float(i + 1) / 10] * (1 + i % 3)
        samples.extend(data)
        trainer.contribute("main", data)
        if i % 4 == 3 or (i == 9 and policy == "flush"):
            ((reference * torch.tensor(samples)) - 1).square().mean().backward()
            optimizer.step()
            optimizer.zero_grad()
            samples.clear()
    trainer.finalize_optimization(policy)
    assert trainer.models["main"].weight.item() == pytest.approx(reference.item())
    assert trainer.state.optimizer_steps == trainer.state.scheduler_steps == {"main": updates}
    assert trainer.ema.step_count == updates
    assert trainer.state.accumulation_steps == {"main": 0}
    assert trainer.state.accumulation_weights == {"main": 0.0}
    assert trainer.models["main"].weight.grad is None


def test_alternating_owners_and_inactive_final_window() -> None:
    trainer = _Fixture(discriminator=4, generator=2, inactive=3)
    trainer.contribute("inactive", [1.0])
    for _ in range(40):
        if trainer.contribute("discriminator", [1.0]):
            if trainer.state.optimizer_steps["discriminator"] % 5 == 0:
                trainer.contribute("generator", [1.0])
    assert trainer.ema.optimizer_steps == {"discriminator": 10, "generator": 1}
    trainer.finalize_optimization()
    expected = {"discriminator": 10, "generator": 1, "inactive": 1}
    assert trainer.state.optimizer_steps == trainer.state.scheduler_steps == expected
    assert trainer.ema.optimizer_steps == expected
    assert trainer.models["inactive"].weight.item() == pytest.approx(0.4)
    assert trainer.ema.shadow_params["inactive"]["weight"].item() == pytest.approx(0.325)


def test_scales_clip_and_update_events_are_owner_local() -> None:
    trainer = _Fixture(a=2, b=1)
    trainer.accelerator.scaler = torch.amp.GradScaler("cpu", init_scale=8, growth_interval=1)
    trainer.config["optimizers"]["b"]["max_grad_norm"] = 0.25
    events = []
    trainer.accelerator.register_optimizer_step_handler(lambda opt, model: events.append(model))
    trainer.contribute("a", [1.0])
    a, b = trainer.models.values()
    pending = a.weight.grad.clone()
    trainer.backward(b.weight.sum() * float("inf"), optimizer="b")
    assert not trainer.optimizer_step("b")
    assert trainer.state.skipped_steps == {"a": 0, "b": 1}
    assert trainer.state.optimizer_steps == trainer.state.scheduler_steps == {"a": 0, "b": 0}
    assert trainer.ema.step_count == 0 and not events
    assert b.weight.item() == 0.25
    assert trainer.accelerator.optimizer_scalers["b"].get_scale() == 4
    assert trainer.accelerator.optimizer_scalers["a"].get_scale() == 8
    trainer.backward((b.weight * a.weight * 10).sum(), optimizer="b")
    assert trainer.optimizer_step("b")
    assert b.weight.item() == pytest.approx(0.225)
    torch.testing.assert_close(a.weight.grad, pending)
    trainer.contribute("a", [1.0])
    assert a.weight.item() == pytest.approx(0.4)
    assert events == [b, a]
    assert trainer.ema.optimizer_steps == {"b": 1, "a": 1}
    saved = trainer.accelerator.get_accelerator_state()
    trainer.accelerator.prepare_scalers(trainer.optimizers)
    trainer.accelerator.load_accelerator_state(saved)
    assert trainer.accelerator.optimizer_scalers["a"].get_scale() == 16


def test_ambiguous_routes_overlap_and_reference_limit() -> None:
    trainer = _Fixture(a=1, b=2)
    with pytest.raises(ValueError, match="Specify one optimizer"):
        trainer.backward(trainer.models["a"].weight.sum())
    trainer._optimizer_step_limit = ("a", 1)
    assert trainer.contribute("a", [1.0])
    assert not trainer.contribute("a", [1.0])
    trainer.contribute("b", [1.0])
    trainer.finalize_optimization(reference_optimizer="a")
    assert trainer.state.optimizer_steps == {"a": 1, "b": 1}
    trainer.optimizers["b"] = SGD(trainer.models["a"].parameters(), lr=0.1)
    with pytest.raises(ValueError, match="Overlapping"):
        trainer._setup_optimization()


@pytest.mark.parametrize("alias", ["plateau", "reducelronplateau"])
def test_lr_event_routing_and_duplicate_evaluations(alias: str) -> None:
    trainer = _Fixture(a=1)
    opt = trainer.optimizers["a"]
    trainer.config["schedulers"] = {
        "plateau": {"interval": "validation", "monitor": "validation/loss"},
        "cycle": {"interval": "epoch"},
        "manual": {"interval": "manual"},
        "iteration": {"interval": "iteration"},
    }
    plateau = SCHEDULER_REGISTRY.get(alias, opt, patience=0)
    assert isinstance(plateau, ReduceLROnPlateau)
    trainer.schedulers.update(
        plateau=plateau, cycle=StepLR(opt, 1), manual=StepLR(opt, 1), iteration=StepLR(opt, 1)
    )
    trainer.contribute("a", [1.0])
    trainer.step_schedulers("epoch")
    trainer.step_schedulers("iteration")
    for evaluation in (1, 1, 2):
        trainer.state.evaluation_id = evaluation
        trainer.step_schedulers("validation", results={"validation/loss": float(evaluation)})
    assert plateau.last_epoch == 2
    assert trainer.state.scheduler_steps == {
        "a": 1, "plateau": 2, "manual": 0, "cycle": 1, "iteration": 1
    }


def test_uneven_loader_partition_has_no_padding_or_drop() -> None:
    accelerator = object.__new__(MultiGPUAccelerator)
    accelerator.world_size = 4
    loader = DataLoader(range(3), batch_size=2, drop_last=True)
    shards = []
    for rank in range(4):
        accelerator.global_rank = rank
        split = accelerator.prepare_loaders({"validation": loader})["validation"]
        shards.append([int(item) for batch in split for item in batch])
    assert shards == [[0], [1], [2], []]
    sampler = BatchSampler(SequentialSampler(range(3)), 2, False)
    custom = DataLoader(range(3), batch_sampler=sampler)
    with pytest.raises(ValueError, match="is_distributed=True"):
        accelerator.prepare_loaders({"train": custom})
    accelerator.seed = 42
    accelerator.samplers = {}
    loader = DataLoader(range(8), shuffle=False, worker_init_fn=seed_worker)
    prepared = accelerator.prepare_loaders({"train": loader})["train"]
    assert list(prepared.sampler) == [3, 7]
    assert prepared.worker_init_fn.keywords["base_seed"] == 300_000


def test_validation_scheduler_monitor_alignment() -> None:
    trainer = _Fixture(a=1)
    settings = {
        "interval": "validation", "monitor": "test/accuracy", "mode": "max",
        "monitor_options": {"min_delta": 0.05},
    }
    trainer.config["schedulers"] = {"a": settings}
    scheduler = ReduceLROnPlateau(trainer.optimizers["a"], mode="max", patience=0)
    trainer.schedulers["a"] = scheduler
    with pytest.raises(ValueError, match="validation metric"):
        trainer._setup_optimization()
    settings["monitor"] = "validation/accuracy"
    trainer._setup_optimization()
    assert trainer.scheduler_monitors["a"].mode == "max"
    for index, accuracy in enumerate((0.7, 0.72), 1):
        trainer.state.evaluation_id = index
        trainer.step_schedulers("validation", results={"validation/accuracy": accuracy})
    assert trainer.optimizers["a"].param_groups[0]["lr"] == pytest.approx(0.01)


def test_fractional_weight_overflow_after_unscale() -> None:
    trainer = _Fixture(a=1)
    trainer.accelerator.scaler = torch.amp.GradScaler("cpu", init_scale=1)
    parameter = trainer.models["a"].weight
    trainer.backward((parameter * 1e38 * 10).sum(), weight=0.01)
    assert torch.isfinite(parameter.grad).all()
    assert not trainer.optimizer_step("a")
    assert parameter.item() == 0.25
    assert trainer.state.skipped_steps == {"a": 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("precision", "atol"), [(None, 1e-7), ("fp16", 1e-4), ("bf16", 1e-3)]
)
def test_single_gpu_weighted_precision(precision: str | None, atol: float) -> None:
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16 support")
    trainer = _Fixture(a=2)
    trainer.accelerator = SingleGPUAccelerator({"mixed_precision": precision})
    if precision == "fp16":
        trainer.accelerator.scaler = torch.amp.GradScaler("cuda", init_scale=32)
    model = trainer.models["a"].cuda()
    trainer.optimizers["a"] = SGD(model.parameters(), lr=0.1)
    trainer.schedulers["a"] = StepLR(trainer.optimizers["a"], step_size=1)
    trainer.ema = ExponentialMovingAverage(trainer.models)
    trainer.accelerator.set_ema_manager(trainer.ema)
    values = torch.tensor([[0.1], [0.3], [0.8]])
    reference = nn.Parameter(torch.tensor(0.25))
    (values * reference - 1).square().mean().backward()
    expected = (reference - 0.1 * reference.grad).item()
    for batch in values.split(2):
        with trainer.optimization_context("a"):
            output = model(batch.cuda())
            assert output.dtype == {
                None: torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16
            }[precision]
            trainer.backward((output.float() - 1).square().mean(), weight=len(batch))
        trainer.optimizer_step("a")
    actual = model.weight.item()
    print(f"{precision or 'fp32'} abs_error={abs(actual - expected):.9g} atol={atol}")
    assert actual == pytest.approx(expected, abs=atol)
    if precision == "fp16":
        with trainer.optimization_context("a"):
            trainer.backward(model(values.cuda()).sum() * float("inf"))
        trainer.finalize_optimization()
        assert trainer.accelerator.optimizer_scalers["a"].get_scale() == 16
        assert trainer.state.skipped_steps == {"a": 1}
        assert model.weight.item() == actual
    assert trainer.state.optimizer_steps == trainer.state.scheduler_steps == {"a": 1}
    assert trainer.ema.step_count == 1


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_ddp_forward_scope_fallback_and_partial_flush(tmp_path: Path) -> None:
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1
    )
    try:
        trainer = _Fixture(a=2)
        trainer.accelerator.use_distributed = True
        model = torch.nn.parallel.DistributedDataParallel(trainer.models["a"])
        trainer.models["a"] = model
        scopes = []
        model.register_forward_pre_hook(
            lambda module, args: scopes.append(module.require_backward_grad_sync)
        )
        trainer.contribute("a", [1.0])
        trainer.contribute("a", [1.0])
        trainer.backward(model(torch.ones(1, 1)).sum())
        trainer.optimizer_step("a")
        trainer.finalize_optimization()
        assert scopes == [False, True, True]
        assert model.module.weight.item() == pytest.approx(0.3)
        trainer.contribute("a", [1.0])
        trainer.finalize_optimization()
        assert model.module.weight.item() == pytest.approx(0.44)
        accelerator = object.__new__(MultiGPUAccelerator)
        accelerator.device = torch.device("cpu")
        accelerator.config = {}
        prepared, *_ = accelerator.prepare(models={"a": nn.Linear(1, 1)})
        with execution_scope(callback_scope="main_rank"):
            with pytest.raises(RuntimeError, match="DDP forward"):
                prepared["a"](torch.ones(1, 1))
    finally:
        dist.destroy_process_group()


def _weighted_rank(rank: int, store: Path) -> None:
    dist.init_process_group(
        "gloo", init_method=store.as_uri(), rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        trainer = _Fixture(a=2)
        trainer.accelerator.use_distributed = True
        trainer.accelerator.scaler = torch.amp.GradScaler("cpu", init_scale=8)
        model = torch.nn.parallel.DistributedDataParallel(trainer.models["a"])
        trainer.models["a"] = model
        reference = nn.Parameter(torch.tensor(0.25))
        optimizer = SGD([reference], lr=0.1)
        for window in (2, 1):
            for _ in range(window):
                trainer.contribute("a", [1.0] if rank == 0 else [2.0, 3.0])
            trainer.finalize_optimization()
            inputs = torch.tensor([1.0, 2.0, 3.0] * window)
            (reference * inputs - 1).square().mean().backward()
            optimizer.step()
            optimizer.zero_grad()
            assert model.module.weight.item() == pytest.approx(reference.item())

        # Overflow on one rank in an unsynchronized short window must skip both.
        trainer.contribute("a", [float("inf")] if rank else [1.0])
        trainer.finalize_optimization()
        assert model.module.weight.item() == pytest.approx(reference.item())
        assert trainer.state.skipped_steps == {"a": 1}
        assert trainer.state.optimizer_steps == trainer.state.scheduler_steps == {"a": 2}
        assert trainer.accelerator.optimizer_scalers["a"].get_scale() == 4

        # A second DDP module participates in the forward, but its pending
        # gradients belong to a different window and must survive both paths.
        trainer = _Fixture(a=2, b=1)
        trainer.accelerator.use_distributed = True
        trainer.models = {
            name: torch.nn.parallel.DistributedDataParallel(module)
            for name, module in trainer.models.items()
        }
        a, b = trainer.models.values()
        trainer.contribute("a", [float(rank + 1)])
        pending = a.module.weight.grad.clone()
        inputs = torch.tensor([[float(rank + 1)]])
        with trainer.optimization_context("b"):
            trainer.backward(a(b(inputs)).sum())
        assert trainer.optimizer_step("b")
        torch.testing.assert_close(a.module.weight.grad, pending)
        trainer.backward(a(b(inputs)).sum(), optimizer="b")
        assert trainer.optimizer_step("b")
        torch.testing.assert_close(a.module.weight.grad, pending)
        assert b.module.weight.item() == pytest.approx(0.175)
        trainer.finalize_optimization()
        assert a.module.weight.item() == pytest.approx(0.425)

        # With dynamic branches, one rank can have no local gradient.
        trainer = _Fixture(x=1)
        trainer.accelerator.use_distributed = True
        x = torch.nn.parallel.DistributedDataParallel(
            trainer.models["x"], find_unused_parameters=True
        )
        trainer.models["x"] = x
        with trainer.optimization_context("x"):
            output = x(torch.ones(1, 1))
            trainer.backward(output.sum() if rank else output.detach().sum())
        assert trainer.optimizer_step("x")
        assert x.module.weight.item() == pytest.approx(0.2)

        class _Classifier(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(2, 2)

            def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                return {"logits": self.linear(batch["features"])}

        instance = Trainer({
            "trainer": {"standard": {"iterations": 1}},
            "runtime": {"output_dir": str(store.parent)},
        })
        instance.accelerator = trainer.accelerator
        instance.models["encoder"] = torch.nn.parallel.DistributedDataParallel(_Classifier())
        instance.criterions["objective"] = CrossEntropy({"ignore_index": -1})
        instance.optimizers["fit"] = SGD(instance.model.parameters(), lr=0.1)
        batch = {"features": torch.ones(1, 2), "label": torch.tensor([-1 if rank == 0 else 0])}
        with pytest.raises(
            ValueError if rank == 0 else RuntimeError,
            match="denominator" if rank == 0 else "failed on another rank",
        ):
            instance.train_step(batch, 0)

        # Scheduled evaluation shares rank-zero buffers for the snapshot but
        # must not alter local training state inside an accumulation window.
        accelerator = object.__new__(MultiGPUAccelerator)
        accelerator.use_distributed = True
        accelerator.device = torch.device("cpu")
        accelerator.global_rank = rank
        accelerator.world_size = 2
        instance.accelerator = accelerator
        instance.callbacks = CallbackList()
        instance.data_loader["validation"] = DataLoader(range(1))
        replica = torch.nn.parallel.DistributedDataParallel(nn.BatchNorm1d(2))
        instance.models["encoder"] = replica
        replica.module.running_mean.fill_(rank)

        def evaluate_buffers() -> dict[str, float]:
            assert not instance.model.running_mean.any()
            return {"loss": 0.0}

        instance.validation_epoch = evaluate_buffers
        instance._evaluate("validation")
        assert torch.all(replica.module.running_mean == rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_global_weighted_reference_and_rank_local_overflow(tmp_path: Path) -> None:
    mp.spawn(_weighted_rank, args=(tmp_path / "weighted",), nprocs=2)
