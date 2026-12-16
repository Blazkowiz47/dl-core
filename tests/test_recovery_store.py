"""Bounded recovery publication and restart failures on a local filesystem."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest
import torch

from dl_core.recovery.store import RecoveryStore, committed_files
from dl_core.utils.checkpoint_utils import find_checkpoint_candidates_local


def _store(directory: Path, **kwargs: Any) -> RecoveryStore:
    options = dict(run_id="experiment", attempt_id="a", config_fingerprint="abc")
    return RecoveryStore(directory, **{**options, **kwargs})


def test_commit_counters_retention_and_explicit_restore(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.load_latest() is None
    first = store.save(12, {}, {})
    generation = store.begin(17, requested_iteration=15, requested_at=1.5)
    receipt = store.write(generation, {"model": torch.tensor([3])}, {"cursor": 17})
    assert store.load_latest()[2]["iteration"] == 12
    with pytest.raises(FileExistsError):
        store.write(generation, {}, {})
    second = store.commit(generation, receipt, committed_iteration=18)
    third = store.save(21, {}, {})
    assert not first.parent.exists()
    assert third.exists()
    assert find_checkpoint_candidates_local(str(tmp_path)) == []
    unrelated = second.parent / "secret.txt"
    unrelated.write_text("exclude from uploads")
    assert set(committed_files(second)) == {
        second.parent / "shared.pth",
        second.parent / "ranks/rank_0.pth",
        second,
    }
    restored = _store(tmp_path / "different", attempt_id="b")
    shared, local, manifest = restored.load(second)
    assert shared["model"].item() == 3 and local == {"cursor": 17}
    assert manifest["attempt_id"] == "a"
    assert manifest["requested_at"] == 1.5
    assert manifest["requested_iteration"] == 15
    assert manifest["iteration"] == 17
    assert manifest["committed_iteration"] == 18
    assert restored.load(tmp_path / "latest.json")[2]["iteration"] == 21


@pytest.mark.parametrize("target", ["manifest.json", "previous.json", "latest.json"])
def test_interrupted_replace_never_exposes_orphan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    store = _store(tmp_path)
    store.save(12, {}, {})
    pointer = tmp_path / "latest.json"
    previous = pointer.read_bytes()
    generation = store.begin(15)
    receipt = store.write(generation, {}, {})
    replace = os.replace

    def interrupt(source: Path, destination: Path) -> None:
        if destination.name == target:
            raise OSError("interrupted")
        replace(source, destination)

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        store.commit(generation, receipt)
    assert pointer.read_bytes() == previous
    assert _store(tmp_path).load_latest()[2]["iteration"] == 12
    orphan = tmp_path / f"recovery_{generation.id}" / "manifest.json"
    with pytest.raises(ValueError, match="Uncommitted"):
        committed_files(orphan)
    with pytest.raises(RuntimeError, match="Uncommitted"):
        store.load(orphan)


@pytest.mark.parametrize("target", ["latest.json", "manifest.json", "shared.pth", "ranks/rank_0.pth"])
def test_corruption_falls_back_and_preserves_last_good(
    tmp_path: Path, target: str
) -> None:
    store = _store(tmp_path)
    good = store.save(12, {}, {})
    damaged = store.save(15, {}, {})
    path = (tmp_path if target == "latest.json" else damaged.parent) / target
    data = path.read_bytes()
    path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    assert store.load_latest()[2]["iteration"] == 12
    new = store.save(14, {}, {})
    assert good.exists()
    (new.parent / "shared.pth").unlink()
    assert store.load_latest()[2]["iteration"] == 12
    good.unlink()
    with pytest.raises(RuntimeError, match="No valid committed recovery"):
        store.load_latest()


def test_reject_stale_receipts_writers_and_damaged_capture(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pending = store.begin(15)
    receipt = store.write(pending, {}, {})
    store.save(21, {}, {})
    with pytest.raises(RuntimeError, match="Stale recovery generation"):
        store.commit(pending, receipt)
    with pytest.raises(RuntimeError, match="Stale recovery iteration"):
        store.save(12, {}, {})
    capture = store.begin(24)
    with pytest.raises(RuntimeError, match="Stale recovery receipt"):
        store.commit(capture, receipt)
    current = store.write(capture, {}, {})
    (tmp_path / f"recovery_{capture.id}" / "shared.pth").write_bytes(b"partial")
    with pytest.raises(RuntimeError, match="checksum"):
        store.commit(capture, current)
    with pytest.raises(RuntimeError, match="writer failed"):
        store.save(25, {"unsupported": Path("file")}, {})
    assert store.load_latest()[2]["iteration"] == 21


def test_counters_and_attempt_are_bound_to_written_files(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(RuntimeError, match="Invalid recovery counters"):
        store.begin(12, requested_iteration=13)
    generation = store.begin(15)
    receipt = store.write(generation, {}, {})
    with pytest.raises(RuntimeError, match="commit counter"):
        store.commit(generation, receipt, committed_iteration=14)
    with pytest.raises(RuntimeError, match="Stale recovery receipt"):
        store.commit(replace(generation, iteration=21), receipt)
    with pytest.raises(RuntimeError, match="generation identity"):
        _store(tmp_path, attempt_id="next").commit(generation, receipt)
    assert store.load_latest() is None


@pytest.mark.parametrize("key", ["run_id", "config_fingerprint"])
def test_reject_incompatible_history(tmp_path: Path, key: str) -> None:
    store = _store(tmp_path)
    store.save(12, {}, {})
    other = _store(tmp_path, **{key: "different"})
    with pytest.raises(RuntimeError, match=key):
        other.load_latest()
    with pytest.raises(RuntimeError, match="Incompatible recovery history"):
        other.save(15, {}, {})
    assert store.load_latest()[2]["iteration"] == 12


def test_collective_commit_failure_and_joint_fallback(tmp_path: Path) -> None:
    """Run two rank controls with a bounded in-memory collective double."""
    barrier = Barrier(2, timeout=5)
    slots: list[Any] = [None, None]

    class LocalRank(RecoveryStore):
        def gather(self, value: Any) -> list[Any]:
            slots[self.rank] = value
            barrier.wait()
            result = slots.copy()
            barrier.wait()
            return result

    def run(rank: int) -> None:
        store = LocalRank(
            tmp_path, run_id="experiment", attempt_id="a", config_fingerprint="abc",
            world_size=2, rank=rank,
        )
        with pytest.raises(RuntimeError, match="disagrees"):
            store.begin(10 + rank)
        local = {"gradient": None if rank == 0 else torch.zeros(2)}
        store.save(12, {"owner": rank}, local)
        capture = store.begin(15)
        receipt = store.write(capture, {}, {}) if rank == 0 else None
        with pytest.raises(RuntimeError, match="rank 1 writer failed: disk full"):
            store.commit(capture, receipt, error="disk full" if rank == 1 else None)
        assert store.load_latest()[2]["iteration"] == 12
        manifest = store.save(21, {}, {})
        if rank == 1:
            (manifest.parent / "ranks/rank_1.pth").unlink()
        barrier.wait()
        shared, restored, metadata = store.load_latest()
        assert metadata["iteration"] == 12
        assert shared["owner"] == 0
        if rank == 0:
            assert restored["gradient"] is None
        else:
            assert torch.equal(restored["gradient"], torch.zeros(2))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, (0, 1)))
    with pytest.raises(RuntimeError, match="world_size"):
        _store(tmp_path).load_latest()


def test_writer_is_local_and_missing_participant_cannot_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path, world_size=2)
    monkeypatch.setattr(store, "gather", lambda value: [value, (1, *value[1:])])
    generation = store.begin(15)
    monkeypatch.setattr(store, "gather", lambda _: pytest.fail("collective from writer"))
    receipt = store.write(generation, {}, {})
    monkeypatch.setattr(store, "gather", lambda value: [value])
    with pytest.raises(RuntimeError, match="Missing recovery participants"):
        store.commit(generation, receipt)
    assert not (tmp_path / "latest.json").exists()


def test_manifest_path_must_stay_under_generation(tmp_path: Path) -> None:
    store = _store(tmp_path)
    manifest = store.save(12, {}, {})
    pointer = tmp_path / "latest.json"
    payload = json.loads(pointer.read_text())
    payload["generations"][0]["id"] = "../escape"
    pointer.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="Invalid recovery reference"):
        store.load_latest()
    with pytest.raises(ValueError, match="Invalid recovery reference"):
        committed_files(manifest)


def test_duplicate_reference_cannot_expire_a_retained_generation(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first = store.save(12, {}, {})
    pointer = tmp_path / "latest.json"
    payload = json.loads(pointer.read_text())
    duplicate = {**payload["generations"][0], "sha256": "0" * 64}
    payload["generations"].append(duplicate)
    pointer.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="Duplicate recovery ID"):
        store.save(15, {}, {})
    assert first.exists()
    assert (first.parent / "shared.pth").exists()
