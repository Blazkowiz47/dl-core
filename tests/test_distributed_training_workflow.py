"""Two-rank CPU recovery through the public trainer and registered components."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path
from time import monotonic
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dl_core import load_builtin_components
from dl_core.core import (
    CALLBACK_REGISTRY,
    DATASET_REGISTRY,
    MODEL_REGISTRY,
    Callback,
    Trainer,
)
from dl_core.execution.monitoring import MetricResult, MetricStatus
from test_training_workflows import _Projection, _Samples


class _Shards(_Samples):
    def transform(self, file_dict: dict, split: str) -> dict[str, Any]:
        if split == "train" and os.getenv("DL_TEST_REPLAY_FAILURE") == "1":
            raise RuntimeError("rank one transform failed during replay")
        return super().transform(file_dict, split)

    def get_file_list(self, split: str) -> list[dict]:
        # The unpadded evaluation sampler gives rank one no validation batches.
        source = {"train": "train", "validation": "test", "test": "validation"}[split]
        rows = super().get_file_list(source)
        for index, row in enumerate(rows):
            row["path"] = f"{split}/{index}"
        return rows


class _BufferedProjection(_Projection):
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        # A wrapped evaluation forward would broadcast this buffer once per batch.
        self.register_buffer("offset", torch.zeros(()))


class _History(Callback):
    """Keep the local batch sequence and globally finalized evaluation trajectory."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
        self.weights: list[float] = []
        self.events: list[tuple] = []
        self.restored_gradient: float | None = None

    def on_training_start(self, logs: dict | None = None) -> None:
        if self.trainer.state.iteration:
            self.restored_gradient = self.trainer.model.module.weight.grad.item()

    def on_batch_start(self, batch: int, mode: str, batch_data: dict, **kwargs: Any) -> None:
        self.ids[mode].extend(batch_data["id"])

    def on_snapshot(
        self, split: str, index: int, evaluation_id: str | int, results: Mapping[str, MetricResult]
    ) -> None:
        if split == "train":
            return
        accuracy = results[f"{split}/accuracy"]
        self.events.append((split, index, evaluation_id, accuracy.count, accuracy.value))
        if split == "validation":
            self.weights.append(self.trainer.model.weight.item())

    def get_state(self) -> dict:
        return {"ids": self.ids, "weights": self.weights, "events": self.events}

    def set_state(self, state: dict) -> None:
        self.ids, self.weights, self.events = state["ids"], state["weights"], state["events"]


class _InterruptedTrainer(Trainer):
    interrupt = False

    def preprocess_batch(self, batch_data: dict, split: str) -> dict:
        if self.interrupt and split == "train" and self.state.iteration == 1:
            raise RuntimeError("interrupt after first committed snapshot")
        return batch_data


def _rank(rank: int, root: Path, workers: int) -> None:
    if workers:
        # Use the CPU fork context for this many short evaluation iterators.
        mp.set_start_method("fork", force=True)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    torch.set_num_threads(1)
    load_builtin_components()
    DATASET_REGISTRY.register_class("shards", _Shards)
    MODEL_REGISTRY.register_class("buffered_projection", _BufferedProjection)
    CALLBACK_REGISTRY.register_class("history_fixture", _History)
    settings = {
        "iterations": 4, "skip_baseline_eval": True, "checkpoint_frequency": 1,
        "validation_frequency": 1, "test_frequency": 0, "log_frequency": 4,
    }
    config = {
        "seed": 42,
        "diagnostics": {"profile": False},
        "accelerator": {"type": "multi_gpu", "backend": "gloo"},
        "dataset": {"name": "shards", "classes": ["a", "b"], "batch_size": 1, "num_workers": workers},
        "models": {"classifier": {"type": "buffered_projection"}},
        "criterions": {"objective": {"type": "crossentropy"}},
        "optimizers": {"fit": {"type": "sgd", "lr": 0.1, "gradient_accumulation_steps": 2}},
        "metric_managers": {"scores": {"type": "generic", "metrics": ["accuracy", "auroc"]}},
        "callbacks": {"history": {"type": "history_fixture"}},
        "trainer": {"classifier": settings},
        "recovery": {"max_delay_iterations": 0, "asynchronous": False},
    }
    runs = {}
    attempts = ["continuous", "interrupted", "resumed"]
    if workers:
        attempts.insert(2, "failure")
    for attempt in attempts:
        dist.init_process_group(
            "gloo", init_method=(root / attempt).as_uri(), rank=rank,
            world_size=2, timeout=timedelta(seconds=30),
        )
        try:
            config["runtime"] = {
                "name": "reference" if attempt == "continuous" else "restart",
                "output_dir": str(root), "attempt_id": attempt,
            }
            config["recovery"]["asynchronous"] = attempt == "continuous"
            if attempt in ("failure", "resumed"):
                checkpoint = Path(runs["interrupted"].checkpoint_dir) / "latest.json"
                settings["continue_model"] = str(checkpoint)
            trainer = runs[attempt] = _InterruptedTrainer(config)
            if attempt == "interrupted":
                trainer.interrupt = True
                with pytest.raises(RuntimeError, match="interrupt after first committed"):
                    trainer.run()
                assert trainer.state.accumulation_steps == {"fit": 1}
                assert trainer.state.optimizer_steps == {"fit": 0}
                manifest = json.loads(trainer.recovery.latest_manifest.read_text())
                assert manifest["capability"]["strict"]
                reports = manifest["capability"]["ranks"]
                assert len(reports) == 2
                if workers:
                    assert [r["loaders"]["train"]["seed_offset"] for r in reports] == [0, 100_000]
            elif attempt == "failure":
                os.environ["DL_TEST_REPLAY_FAILURE"] = str(rank)
                expected = "rank one transform failed" if rank else "resume failed on another rank .*rank 1"
                with pytest.raises(RuntimeError, match=expected):
                    trainer.run()
                assert trainer._data_iterator is None
                del os.environ["DL_TEST_REPLAY_FAILURE"]
            else:
                trainer.run()
            assert not dist.is_initialized()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()

    resumed, reference = runs["resumed"], runs["continuous"]
    assert resumed.state.state_dict() == reference.state.state_dict()
    assert resumed.state.optimizer_steps == {"fit": 2}
    assert resumed.state.samples_seen == 8
    assert resumed.snapshots["train"]["train/loss"] == reference.snapshots["train"]["train/loss"]
    if rank == 0:
        assert resumed.train_metrics[4]["loss"] == reference.train_metrics[4]["loss"]
    history = resumed.callbacks.callbacks[0]
    # Distinct first samples produce different unsynchronized gradients.
    x = [1, 2][rank]
    expected = -2 * x / (1 + math.exp(x))
    assert history.restored_gradient == pytest.approx(expected)
    assert history.get_state() == reference.callbacks.callbacks[0].get_state()
    assert history.ids["validation"] == (["validation/0"] * 4 if rank == 0 else [])
    assert history.ids["test"] == [f"test/{i}" for i in range(rank, 3, 2)]
    assert history.events == [
        ("validation", i, i, 1, 0.0) for i in range(1, 5)
    ] + [("test", 4, 5, 3, pytest.approx(2 / 3))]
    assert resumed.snapshots["validation"]["validation/auroc"].status == MetricStatus.UNDEFINED
    assert resumed.snapshots["test"]["test/auroc"].value == pytest.approx(0.75)

    # Rebuild the two padded training permutations and differentiate CE directly.
    indices = []
    for seed in (42, 43):
        shuffled = torch.randperm(5, generator=torch.Generator().manual_seed(seed)).tolist()
        indices.extend(shuffled + shuffled[:1])
    assert history.ids["train"] == [f"train/{i}" for i in indices[rank:8:2]]
    weight = 0.5
    trajectory = []
    for start in (0, 4):
        trajectory.append(weight)
        magnitudes = [[1, 2, 1, 1, 2][i] for i in indices[start:start + 4]]
        gradient = sum(-2 * x / (1 + math.exp(2 * weight * x)) for x in magnitudes) / 4
        weight -= 0.1 * gradient
        trajectory.append(weight)
    assert history.weights == pytest.approx(trajectory)
    assert resumed.model.module.weight.item() == pytest.approx(weight)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
@pytest.mark.parametrize("workers", [0, pytest.param(2, marks=pytest.mark.skipif(
    "fork" not in mp.get_all_start_methods(), reason="requires CPU fork workers",
))])
def test_pending_ddp_restart_and_uneven_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """A restarted pair of ranks must reproduce a continuous pair and scalar SGD."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    ranks = mp.spawn(_rank, args=(tmp_path, workers), nprocs=2, join=False)
    deadline = monotonic() + 120
    try:
        while not ranks.join(timeout=max(0, deadline - monotonic())):
            if monotonic() >= deadline:
                pytest.fail("Two-rank trainer did not finish within 120 seconds")
    finally:
        for process in ranks.processes:
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
