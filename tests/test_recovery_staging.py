"""Ownership, back pressure and failure checks for local checkpoint writes."""

from collections import OrderedDict
from pathlib import Path
from threading import Event, get_ident
from typing import Any

import pytest
import torch

from dl_core.recovery.staging import CheckpointWriter


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("protected", [True, False])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_delayed_save_detects_live_input_corruption(
    tmp_path: Path, protected: bool, device: str
) -> None:
    writer = CheckpointWriter(asynchronous=True)
    path = tmp_path / "checkpoint.pt"
    entered, release = Event(), Event()
    weights = torch.arange(12.0, device=device).reshape(3, 4)
    state = OrderedDict(weights=weights, tied=weights, view=weights.t()[1:])
    state._metadata = {"layer": {"version": 1}}
    state["counters"] = ({"pending": [1, None]},)
    original = weights.to("cpu", copy=True)
    caller = get_ident()

    def save(snapshot: Any) -> int:
        assert get_ident() != caller
        entered.set()
        assert release.wait(10)
        # Negative control deliberately bypasses the owned snapshot.
        torch.save(snapshot if protected else state, path)
        return 42

    try:
        writer.submit(state, save)
        assert entered.wait(10)
        assert not writer.done()
        with pytest.raises(RuntimeError, match="wait"):
            writer.submit(state, save)
        weights.zero_()
        state._metadata["layer"]["version"] += 1
        state["counters"][0]["pending"][0] += 1
        release.set()
        assert writer.wait() == 42
        assert writer.done()
        assert writer.metrics["strategy"] == ("cpu_copy" if device == "cpu" else "cuda_pinned")
        assert writer.metrics["host_bytes"] == original.nbytes
    finally:
        release.set()
        writer.close()

    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert torch.equal(saved["weights"], original) is protected
    assert torch.equal(saved["view"], original.t()[1:]) is protected
    assert saved["weights"] is saved["tied"]
    assert saved["view"].untyped_storage() is saved["weights"].untyped_storage()
    assert saved._metadata["layer"]["version"] == (1 if protected else 2)
    assert saved["counters"][0]["pending"] == [1 if protected else 2, None]


def test_parameter_and_nonleaf_tensor_keep_grad_flags_without_graph(tmp_path: Path) -> None:
    writer = CheckpointWriter(asynchronous=True)
    path = tmp_path / "grad.pt"
    parameter = torch.nn.Parameter(torch.ones(3))

    def save(snapshot: tuple[torch.Tensor, torch.Tensor]) -> None:
        assert snapshot[1].grad_fn is None
        torch.save(snapshot, path)

    writer.submit((parameter, parameter * 2), save)
    writer.close()
    saved, derived = torch.load(path, weights_only=True)
    assert isinstance(saved, torch.nn.Parameter)
    assert saved.requires_grad and derived.requires_grad
    assert torch.equal(derived, parameter * 2)


@pytest.mark.parametrize("asynchronous", [True, False])
@pytest.mark.parametrize("join", ["wait", "close"])
def test_writer_failure_surfaces_on_join(asynchronous: bool, join: str) -> None:
    writer = CheckpointWriter(asynchronous=asynchronous)
    caller = get_ident()

    def fail(snapshot: Any) -> None:
        assert (get_ident() != caller) is asynchronous
        raise OSError("simulated fsync failure")

    try:
        writer.submit({"iteration": 1}, fail)
        with pytest.raises(OSError, match="fsync"):
            getattr(writer, join)()
        assert writer.done()
        assert writer.metrics["write_seconds"] >= 0
    finally:
        writer.close()
    with pytest.raises(RuntimeError, match="closed"):
        writer.submit({}, fail)


def test_close_drains_even_if_caller_does_not_wait(tmp_path: Path) -> None:
    writer = CheckpointWriter(asynchronous=True)
    path = tmp_path / "checkpoint.pt"
    writer.submit({"step": 7}, lambda snapshot: torch.save(snapshot, path))
    writer.close()
    assert torch.load(path, weights_only=True) == {"step": 7}


def test_unsupported_state_persists_on_caller_thread() -> None:
    writer = CheckpointWriter(asynchronous=True)
    state = {"opaque": bytearray(b"abc")}
    writer.submit(state, lambda snapshot: (get_ident(), bytes(snapshot["opaque"])))
    state["opaque"].clear()
    assert writer.wait() == (get_ident(), b"abc")
    assert writer.metrics["strategy"] == "synchronous"
    assert "bytearray" in writer.metrics["fallback_reason"]
    writer.close()


@requires_cuda
def test_cuda_multi_stream_protected_pool() -> None:
    producer, mutator = torch.cuda.Stream(), torch.cuda.Stream()
    writer = CheckpointWriter(asynchronous=True)
    entered, release = Event(), Event()

    def save(snapshot: torch.Tensor) -> tuple[int, bool]:
        assert snapshot.is_pinned()
        entered.set()
        assert release.wait(10)
        return snapshot.data_ptr(), bool(torch.all(snapshot == 7))

    try:
        with torch.cuda.stream(producer):
            live = torch.empty(1 << 20, device="cuda")
            torch.cuda._sleep(5_000_000)
            live.fill_(7)
        with torch.inference_mode():
            writer.submit(live, save)
        with torch.cuda.stream(mutator):
            live.zero_()
        mutator.synchronize()
        assert entered.wait(10)
        with pytest.raises(RuntimeError, match="wait"):
            writer.submit(live, save)
        release.set()
        address, correct = writer.wait()
        assert correct
        assert writer.metrics["strategy"] == "cuda_pinned"
        assert writer.metrics["pinned_bytes"] == live.nbytes
        writer.submit(live, save)
        assert writer.wait() == (address, False)
        writer.submit(live[:10].double(), lambda snapshot: snapshot.dtype)
        assert writer.wait() == torch.float64
        assert writer.metrics["pinned_bytes"] == 10 * 8
    finally:
        release.set()
        writer.close()


def test_pinned_cpu_snapshot_fences_all_possible_producers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = CheckpointWriter(asynchronous=True)
    host = torch.ones(3)
    fences = []
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "synchronize", fences.append)
    writer.submit(host, lambda snapshot: snapshot.sum().item())
    writer.close()
    assert set(fences) == {torch.device("cuda:0"), torch.device("cuda:1")}


@requires_cuda
def test_cpu_snapshot_waits_for_incoming_transfer() -> None:
    writer = CheckpointWriter(asynchronous=True)
    host = torch.zeros(32, pin_memory=True)
    producer = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
    with torch.cuda.stream(torch.cuda.Stream(device=producer)):
        source = torch.ones_like(host, device=torch.device("cuda", producer))
        torch.cuda._sleep(10_000_000)
        host.copy_(source, non_blocking=True)
    try:
        writer.submit(host, lambda snapshot: snapshot.sum().item())
        assert writer.wait() == 32
        assert writer.metrics["strategy"] == "cpu_copy"
    finally:
        writer.close()


@requires_cuda
def test_partial_pinned_allocation_failure_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    writer = CheckpointWriter(asynchronous=True)
    state = [torch.ones(1024, device="cuda"), torch.ones(32, device="cuda")]
    allocate = torch.empty
    attempts = 0

    def fail_second(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal attempts
        if kwargs.get("pin_memory"):
            attempts += 1
            if attempts == 2:
                raise torch.cuda.OutOfMemoryError("injected OOM")
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_second)
    try:
        writer.submit(state, lambda tensors: (get_ident(), tensors[0].sum().item()))
        state[0].zero_()
        assert writer.wait() == (get_ident(), 1024)
        assert writer.metrics["strategy"] == "synchronous"
        assert "injected OOM" in writer.metrics["fallback_reason"]
        writer.submit(state, lambda tensors: tensors[0].sum().item())
        assert writer.wait() == 0
        assert writer.metrics["strategy"] == "cuda_pinned"
    finally:
        writer.close()
