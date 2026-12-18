"""Stochastic worker replay and strict eligibility tests."""

from __future__ import annotations

import json
import random
from functools import partial
from pathlib import Path

import albumentations as A
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from dl_core.core.base_transform import BaseTransform
from dl_core.recovery import RecoveryManager
from dl_core.recovery.state import RecoveryState
from dl_core.utils import seed_worker
from test_recovery_state import _Trainer
from test_training_workflows import _Samples


class _Crop(BaseTransform):
    def create_train_transforms(self) -> A.Compose:
        return A.Compose([A.RandomCrop(3, 3), A.HorizontalFlip()])

    def create_test_transforms(self) -> A.Compose:
        return A.Compose([A.RandomCrop(3, 3)])


class _Augmented(_Samples):
    def initialize_worker(self, worker_id: int, seed: int) -> None:
        super().initialize_worker(worker_id, seed)
        self.private = np.random.default_rng(seed)
        self.worker_id = worker_id

    def transform(self, file_dict: dict, split: str) -> dict[str, torch.Tensor]:
        image = np.arange(100, dtype=np.uint8).reshape(10, 10)
        return {
            "crop": torch.from_numpy(self.augmentation(image, split)),
            "row": torch.tensor([
                file_dict["index"], self.worker_id, self.private.random(),
                random.random(), np.random.random(), torch.rand(()).item(),
            ], dtype=torch.float64),
        }


def test_spawn_serializes_split_generators() -> None:
    wrapper = _Samples({"auto_split": False, "classes": ["a", "b"], "num_workers": 1})
    loader = wrapper.get_split("train")
    loader.multiprocessing_context = "spawn"
    batches = list(loader)
    assert sum(len(batch["id"]) for batch in batches) == 5


@pytest.mark.parametrize("change", ["raw batches", "generator"])
def test_resume_detects_worker_cursor_divergence(tmp_path: Path, change: str) -> None:
    trainer = _Trainer(tmp_path)
    trainer.data_loader["train"] = trainer.train_loader = DataLoader(
        range(12), num_workers=1, worker_init_fn=seed_worker, generator=torch.Generator(),
    )
    manager = RecoveryManager(trainer)
    manager.start_cycle()
    trainer._raw_cursor = trainer.state.iteration = trainer.state.cycle_cursor = 1
    manager.request()
    manager.close()
    recovery = RecoveryManager(trainer)
    recovery.restore(tmp_path / "latest.json")
    recovery.start_cycle()
    if change == "raw batches":
        trainer._raw_cursor += 1
    else:
        trainer.train_loader.generator.manual_seed(42)
    with pytest.raises(RuntimeError, match=change):
        recovery.resume_rng()
    recovery.close()


@pytest.mark.parametrize(("workers", "prefetch", "cursor", "shuffle"), [
    (1, 1, 1, False), (2, 4, 11, True), (4, 2, 18, True),
])
def test_augmented_worker_suffix_and_next_cycle(
    tmp_path: Path, workers: int, prefetch: int, cursor: int, shuffle: bool,
) -> None:
    def create(seed: int) -> _Trainer:
        trainer = _Trainer(tmp_path, asynchronous=True)
        wrapper = _Augmented({"auto_split": False, "classes": ["a", "b"]})
        wrapper.augmentation = _Crop()
        trainer.dataset_wrapper = wrapper
        trainer.data_loader["train"] = trainer.train_loader = DataLoader(
            wrapper.build_dataset([{"index": i} for i in range(39)], "train"),
            batch_size=2, shuffle=shuffle, num_workers=workers, prefetch_factor=prefetch,
            generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
        )
        return trainer

    source = create(7)
    manager = RecoveryManager(source)
    manager.preflight()
    report = json.loads((tmp_path / "recovery_capability_rank_0.json").read_text())
    assert report["strict"] and report["loaders"]["train"]["num_workers"] == workers
    manager.start_cycle()
    iterator = iter(source.train_loader)
    for _ in range(cursor):
        next(iterator)
    source.state.iteration = source.state.cycle_cursor = cursor
    manager.request()
    manager.progress()
    manager.close()
    expected = list(iterator) + list(source.train_loader)
    target = create(888)
    recovery = RecoveryManager(target)
    recovery.restore(tmp_path / "latest.json")
    recovery.start_cycle()
    iterator = iter(target.train_loader)
    for _ in range(target.state.cycle_cursor):
        next(iterator)
    recovery.resume_rng()
    actual = list(iterator) + list(target.train_loader)
    recovery.close()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert {int(batch["row"][0, 1]) for batch in actual} == set(range(workers))


@pytest.mark.parametrize(("change", "reason"), [
    ("persistent", "persistent_workers"), ("unordered", "in_order"),
    ("custom", "seed_worker"), ("wrong_rank", "seed_worker"),
    ("missing", "dedicated loader"), ("global", "dedicated loader"),
    ("shared", "dedicated loader"), ("sampler", "dedicated sampler"),
])
def test_unsupported_worker_metadata(tmp_path: Path, change: str, reason: str) -> None:
    trainer = _Trainer(tmp_path)
    loader = DataLoader(
        range(10), shuffle=True, num_workers=2, worker_init_fn=seed_worker,
        generator=torch.Generator(), persistent_workers=change == "persistent",
    )
    trainer.data_loader["validation"] = loader
    if change == "unordered":
        loader.in_order = False
    elif change == "custom":
        loader.worker_init_fn = random.seed
    elif change == "wrong_rank":
        loader.worker_init_fn = partial(seed_worker, base_seed=100_000)
    elif change == "missing":
        loader.generator = None
    elif change == "global":
        loader.generator = torch.default_generator
    elif change == "shared":
        loader.generator = trainer.train_loader.generator
    elif change == "sampler":
        loader.sampler.generator = None
    manager = RecoveryManager(trainer)
    manager.preflight()
    manager.request()
    manager.close()
    capability = json.loads(manager.latest_manifest.read_text())["capability"]
    assert not capability["strict"]
    assert any("validation" in item and reason in item for item in capability["ranks"][0]["reasons"])
    with pytest.raises(ValueError, match=reason):
        RecoveryState(trainer).validate({}, {"unsupported": []}, 0)


@pytest.mark.parametrize("change", ["num_workers", "prefetch_factor", "worker_init", "legacy", "rng"])
def test_worker_mismatch_before_restore(tmp_path: Path, change: str) -> None:
    trainer = _Trainer(tmp_path)
    loader = DataLoader(range(12), num_workers=2, worker_init_fn=seed_worker, generator=torch.Generator())
    trainer.data_loader["train"] = trainer.train_loader = loader
    state = RecoveryState(trainer)
    shared, local = state.capture(None)
    if change == "legacy":
        local["unsupported"] = ["prefetched samples require num_workers=0"]
    elif change == "rng":
        local["rng"]["generators"].clear()
    elif change == "worker_init":
        loader.worker_init_fn = partial(seed_worker, base_seed=0)
    else:
        setattr(loader, change, 3)
    expected = {"legacy": "prefetched", "rng": "generators", "worker_init": "seed_offset"}
    with pytest.raises(ValueError, match=expected.get(change, change)):
        RecoveryState(trainer).validate(shared, local, 0)
