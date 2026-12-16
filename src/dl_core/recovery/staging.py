"""Single-producer checkpoint staging and local persistence."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from time import perf_counter
from typing import Any, Callable

import torch


class _SynchronousOnly(Exception):
    """The payload cannot safely be handed to another thread."""


class CheckpointWriter:
    """Own one snapshot until a local writer finishes and the caller joins it.

    The training thread submits at a quiescent boundary and calls wait before
    submitting again. The callback must finish using the payload before it
    returns, return only a receipt and never perform training collectives.
    """

    def __init__(self, asynchronous: bool = False) -> None:
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
            if asynchronous else None
        )
        self._pending: Future[Any] | None = None
        self._closed = False
        self._pool: list[torch.Tensor] = []
        self.metrics: dict[str, Any] = {}

    def _reserve_pinned(self, index: int, source: torch.Tensor) -> torch.Tensor:
        """Reuse a matching slot after wait, dropping a stale shape or dtype."""
        if index < len(self._pool):
            buffer = self._pool[index]
            if buffer.shape == source.shape and buffer.dtype == source.dtype:
                return buffer
            del self._pool[index:]
        try:
            # Evaluation can request the first capture in inference mode. The
            # same slot must remain writable after returning to training.
            with torch.inference_mode(False):
                buffer = torch.empty(
                    source.shape, dtype=source.dtype, device="cpu", pin_memory=True
                )
        except RuntimeError as error:
            raise _SynchronousOnly(f"pinned allocation: {error}") from error
        self._pool.append(buffer)
        return buffer

    def _snapshot(self, state: Any) -> Any:
        """Copy tensors by storage and freeze ordinary Python state by value."""
        tensors: dict[int, torch.Tensor] = {}
        stack = [state]
        visited: set[int] = set()
        unsupported = None
        devices = set()
        pinned_input = False
        while stack:
            value = stack.pop()
            if type(value) in (
                type(None), bool, int, float, complex, str, bytes,
                torch.dtype, torch.device, torch.Size,
            ) or id(value) in visited:
                continue
            visited.add(id(value))
            if type(value) in (dict, OrderedDict):
                stack.extend(value.keys())
                stack.extend(value.values())
                if type(value) is OrderedDict:
                    stack.extend(vars(value).values())
            elif type(value) in (list, tuple):
                stack.extend(value)
            elif type(value) in (torch.Tensor, torch.nn.Parameter):
                if value.is_cuda:
                    devices.add(value.device)
                elif (
                    value.device.type == "cpu" and torch.cuda.is_initialized()
                    and value.layout == torch.strided and not value.is_nested
                ):
                    pinned_input |= value.is_pinned()
                if (
                    value.device.type not in ("cpu", "cuda")
                    or value.layout != torch.strided
                    or value.is_quantized or value.is_nested
                    or value.is_conj() or value.is_neg()
                    or vars(value)
                ):
                    unsupported = f"unsupported tensor on {value.device}"
                elif self._executor is not None:
                    tensors[id(value)] = value
            else:
                unsupported = f"unsupported metadata {type(value).__name__}"

        # The framework cannot enumerate arbitrary user producer or mutation
        # streams. Fence producers once per device, then wait for a single D2H
        # completion event per device before allowing any subsequent mutation.
        producers = devices.copy()
        if pinned_input:
            # A pinned CPU destination does not identify the GPU filling it.
            producers.update(torch.device("cuda", i) for i in range(torch.cuda.device_count()))
        elif unsupported and torch.cuda.is_initialized():
            producers.add(torch.device("cuda", torch.cuda.current_device()))
        for device in producers:
            torch.cuda.synchronize(device)
        if self._executor is None:
            return state
        if unsupported:
            raise _SynchronousOnly(unsupported)

        copies: dict[torch.UntypedStorage, torch.Tensor] = {}
        memo: dict[int, Any] = {}
        pinned = 0
        try:
            for key, tensor in tensors.items():
                storage = tensor.untyped_storage()
                if storage not in copies:
                    count = storage.nbytes() // tensor.element_size()
                    source = tensor.detach().as_strided((count,), (1,), 0)
                    if tensor.is_cuda:
                        target = self._reserve_pinned(pinned, source)
                        pinned += 1
                        target.copy_(source, non_blocking=True)
                        self.metrics["pinned_bytes"] += storage.nbytes()
                    else:
                        try:
                            target = source.clone()
                        except RuntimeError as error:
                            raise _SynchronousOnly(f"CPU copy: {error}") from error
                    self.metrics["host_bytes"] += storage.nbytes()
                    copies[storage] = target
                base = copies[storage]
                if base.dtype != tensor.dtype:
                    raise _SynchronousOnly("shared storage with mixed dtypes")
                view = base.as_strided(
                    tensor.size(), tensor.stride(), tensor.storage_offset()
                )
                if isinstance(tensor, torch.nn.Parameter):
                    memo[key] = torch.nn.Parameter(view, requires_grad=tensor.requires_grad)
                else:
                    memo[key] = view.requires_grad_(tensor.requires_grad)
        finally:
            # Even a partial capture can have outstanding DMA into the pool.
            for device in devices:
                torch.cuda.current_stream(device).record_event().synchronize()
        del self._pool[pinned:]
        self.metrics["strategy"] = "cuda_pinned" if pinned else "cpu_copy"
        return deepcopy(state, memo)

    def submit(self, state: Any, write: Callable[[Any], Any]) -> None:
        """Capture state now and persist it locally, synchronously by default."""
        if self._closed:
            raise RuntimeError("Checkpoint writer is closed")
        if self._pending is not None:
            raise RuntimeError("Call wait() before submitting another checkpoint")
        started = perf_counter()
        self.metrics = {
            "strategy": "synchronous", "fallback_reason": None,
            "host_bytes": 0, "pinned_bytes": 0, "wait_seconds": 0.0,
        }
        executor = self._executor
        try:
            state = self._snapshot(state)
        except (_SynchronousOnly, MemoryError, torch.cuda.OutOfMemoryError) as error:
            self._pool.clear()
            executor = None
            self.metrics["strategy"] = "synchronous"
            self.metrics["fallback_reason"] = f"{type(error).__name__}: {error}"
        queued = perf_counter()
        self.metrics["staging_seconds"] = queued - started

        def persist(payload: Any) -> Any:
            writing = perf_counter()
            self.metrics["queue_seconds"] = writing - queued
            try:
                return write(payload)
            finally:
                self.metrics["write_seconds"] = perf_counter() - writing

        if executor is not None:
            self._pending = executor.submit(persist, state)
        else:
            self._pending = Future()
            try:
                self._pending.set_result(persist(state))
            except Exception as error:
                self._pending.set_exception(error)

    def done(self) -> bool:
        """Return whether local persistence has finished, including failures."""
        return self._pending is None or self._pending.done()

    def wait(self) -> Any:
        """Join the outstanding save and return its receipt or raise its error."""
        if self._pending is None:
            return None
        started = perf_counter()
        try:
            return self._pending.result()
        finally:
            self.metrics["wait_seconds"] = perf_counter() - started
            if self._pending.done():
                self._pending = None

    def close(self) -> None:
        """Drain outstanding work, surface failures and release host buffers."""
        self._closed = True
        try:
            self.wait()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
            self._pool.clear()
