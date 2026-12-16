"""CPU/Gloo checks for packed metric synchronization and uneven forwards."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sklearn.metrics import roc_auc_score
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from dl_core.accelerators.multi_gpu import MultiGPUAccelerator
from dl_core.diagnostics.distributed import observe_collectives
from dl_core.execution import ExecutionContext, execution_scope
from dl_core.execution.monitoring import MetricResult, MetricStatus
from dl_core.metric_managers import GenericMetricManager
from dl_core.metric_managers.sync import MetricSyncCoordinator


def test_local_coordinator_detaches_and_validates() -> None:
    sync = MetricSyncCoordinator()
    scores = torch.tensor([1.0, 2.0], requires_grad=True)
    values = sync.compute(
        {}, 2, {"scores": ("cat", scores), "ids": ("collect", ["a", "b"])},
        lambda values, n: values,
    )
    assert not values["scores"].requires_grad
    assert values["ids"] == ["a", "b"]
    with pytest.raises(ValueError, match="observation"):
        sync.compute({}, 1, {"scores": ("cat", scores)}, lambda *_: None)
    with pytest.raises(RuntimeError, match="No global samples"):
        sync.compute({}, 0, {}, lambda *_: None)


def _run_rank(rank: int, rendezvous: Path) -> None:
    dist.init_process_group(
        "gloo", init_method=rendezvous.as_uri(), rank=rank, world_size=3,
        timeout=timedelta(seconds=30),
    )
    try:
        accelerator = MultiGPUAccelerator.__new__(MultiGPUAccelerator)
        accelerator.use_distributed = True
        accelerator.global_rank = rank
        accelerator.world_size = 3
        accelerator.samplers = {}
        loader = DataLoader(range(7), batch_size=2, drop_last=True)
        sharded = accelerator.prepare_loaders({"validation": loader})["validation"]
        assert torch.cat(list(sharded)).tolist() == list(range(rank, 7, 3))

        model = DistributedDataParallel(torch.nn.BatchNorm1d(2)).eval()
        model.module.running_mean.fill_(rank)
        forward = accelerator.prepare_eval_models({"model": model})["model"]
        assert forward is model.module
        assert not forward.running_mean.any()
        for _ in range(rank):
            forward(torch.ones(1, 2))
        forward.requires_eval_collectives = True
        with pytest.raises(ValueError, match="requires collectives"):
            accelerator.prepare_eval_models({"model": model})

        sync = MetricSyncCoordinator(accelerator, chunk_bytes=36)
        plan = {"name": "binary", "split": "validation", "evaluation_id": 4}
        observations = torch.tensor([0.9, 0.9, 0.1, 0.4, 0.4, 0.8, 0.2])
        labels = torch.tensor([1, 0, 0, 0, 1, 1, 0])
        indices = [[], [0, 1], [2, 3, 4, 5, 6]][rank]
        local = observations[indices]
        fields = {
            "scores": ("cat", torch.stack([1 - local, local], dim=1)),
            "target": ("cat", labels[indices]),
            "ids": ("collect", indices),
            "count": ("sum", torch.tensor(len(local))),
            "histogram": ("sum", labels[indices].bincount(minlength=2)),
            "total": ("sum", local.sum()),
            "min": ("min", local.min() if indices else None),
            "max": ("max", (-local).max() if indices else None),
        }
        if not indices:
            fields = {key: (op, None) for key, (op, _) in fields.items()}
        calls = []

        def finalize(values: dict[str, Any], count: int) -> float:
            assert rank == 0
            calls.append(count)
            assert count == values["count"] == 7
            assert values["ids"] == list(range(count))
            torch.testing.assert_close(values["histogram"], labels.bincount())
            torch.testing.assert_close(values["total"], observations.sum())
            torch.testing.assert_close(values["min"], observations.min())
            torch.testing.assert_close(values["max"], (-observations).max())
            torch.testing.assert_close(values["scores"][:, 1], observations)
            torch.testing.assert_close(values["target"], labels)
            return roc_auc_score(values["target"], values["scores"][:, 1])

        events = []
        with (
            torch.inference_mode(),
            execution_scope(ExecutionContext(global_rank=rank, world_size=3)),
            observe_collectives(lambda e, **kw: events.append(e)),
        ):
            result = sync.compute(plan, len(local), fields, finalize)
        assert result == pytest.approx(roc_auc_score(labels, observations))
        assert calls == ([7] if rank == 0 else [])
        starts = [event for event in events if event["status"] == "enter"]
        reductions = [event for event in starts if event["operation"] == "all_reduce"]
        assert len(reductions) == 4
        assert any(e["site"].endswith("sum/count,histogram") for e in reductions)
        chunks = [event for event in starts if event["site"].endswith("gather/scores")]
        assert len(chunks) == 4
        assert all(event["shape"] == [3] for event in chunks)

        # Each extremum must preserve NaNs in either rank order, without
        # invalidating finite siblings or treating an empty rank as invalid.
        extrema = torch.tensor([
            float("nan") if rank == 0 else 1.0,
            float("nan") if rank == 1 else 1.0,
            float(rank),
        ]) if rank < 2 else None
        reduced = sync.compute(
            plan, int(rank < 2), {"lo": ("min", extrema), "hi": ("max", extrema)},
            lambda values, n: {
                key: [MetricResult.wrap(v, evaluation_id=4, count=n) for v in value]
                for key, value in values.items()
            },
        )
        for key, expected in (("lo", 0.0), ("hi", 1.0)):
            first, second, sibling = reduced[key]
            assert first.status == second.status == MetricStatus.NON_FINITE
            assert sibling.status == MetricStatus.VALID and sibling.value == expected

        manager = GenericMetricManager(
            {"metrics": ["accuracy", "auroc"], "chunk_bytes": 36}, accelerator
        )
        if indices:
            manager.update("validation", {"probabilities": local}, {"label": labels[indices]})
        snapshot = manager.finalize("validation", evaluation_id=4)
        assert snapshot["auroc"].value == result
        assert snapshot["accuracy"].value == pytest.approx(5 / 7)
        assert snapshot["accuracy"].count == 7
        events.clear()
        with (
            execution_scope(global_rank=rank, world_size=3),
            observe_collectives(lambda e, **kw: events.append(e)),
        ):
            assert manager.finalize("validation", 4) is snapshot
            assert manager.compute("validation")["auroc"] == result
            assert manager.get_logs("validation")["validation_auroc"] == result
            manager.generate_plots(4, "validation")
            manager.compute_epoch_diagnostics("validation")
        assert not events
        manager.reset_metrics("validation")
        if indices:
            manager.update("validation", {"probabilities": local}, {"label": labels[indices] * 0})
        partial = manager.finalize("validation", 5)
        assert partial["auroc"].status == MetricStatus.UNDEFINED
        assert partial["accuracy"].status == MetricStatus.VALID
        manager.reset_metrics("validation")
        if rank == 2:
            manager.update("validation", {"probabilities": local}, {})
        with pytest.raises(RuntimeError, match="rank 2.*Missing metric input"):
            manager.finalize("validation", 6)

        with pytest.raises(RuntimeError, match="No global samples"):
            sync.compute(plan, 0, {}, finalize)
        with pytest.raises(RuntimeError, match="Conflicting metric plans"):
            sync.compute({**plan, "evaluation_id": rank}, 1, {}, finalize)
        alias = f"accuracy_{rank}"
        events.clear()
        with (
            execution_scope(global_rank=rank, world_size=3),
            observe_collectives(lambda e, **kw: events.append(e)),
            pytest.raises(RuntimeError, match="Conflicting metric plans"),
        ):
            sync.compute(
                {**plan, "outputs": {"score": {"accuracy": alias}}},
                1, {"matrix": ("sum", torch.ones(2, 2))}, finalize,
            )
        assert alias in events[0]["site"]
        assert "matrix" in events[0]["site"]
        with pytest.raises(RuntimeError, match="Conflicting metric plans"):
            sync.compute(plan, 1, {f"k{rank}": ("sum", torch.ones(1))}, finalize)
        with pytest.raises(RuntimeError, match="Conflicting metric shape"):
            sync.compute(plan, 1, {"k": ("sum", torch.ones(rank + 1))}, finalize)
        with pytest.raises(RuntimeError, match="rank 2.*local failure"):
            error = ValueError("local failure") if rank == 2 else None
            sync.compute(plan, 1, {}, finalize, error=error)
        with pytest.raises(RuntimeError, match="rank 1.*observation"):
            sync.compute(plan, 1, {"x": ("cat", torch.ones(1 + (rank == 1)))}, finalize)

        def fail(*args: Any) -> None:
            raise ValueError("root failure")

        with pytest.raises(RuntimeError, match="rank 0.*root failure"):
            sync.compute(plan, 1, {}, fail)
        with pytest.raises(RuntimeError, match="finalization failed"):
            sync.compute(plan, 1, {}, lambda *_: fail)

        # A subgroup's main process need not be world rank zero.
        group = dist.new_group([1, 2])
        if rank:
            subgroup = MetricSyncCoordinator(group=group)
            assert subgroup.compute(
                plan, 1, {"ids": ("cat", torch.tensor([rank]))},
                lambda values, n: (rank, n, values["ids"].tolist()),
            ) == (1, 2, [1, 2])
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_uneven_exact_metrics_and_coherent_failures(tmp_path: Path) -> None:
    mp.spawn(_run_rank, args=(tmp_path / "metric-sync",), nprocs=3)
