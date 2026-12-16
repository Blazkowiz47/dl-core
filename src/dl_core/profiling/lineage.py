"""Step-scoped producer identity and optional trainer-side ATen propagation."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from dl_core.execution import ExecutionContext, current_context


def _tensors(value: Any, path: str = "") -> Iterator[tuple[str, torch.Tensor]]:
    if isinstance(value, torch.Tensor):
        yield path or "tensor", value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _tensors(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _tensors(item, f"{path}[{index}]")


def _version(tensor: torch.Tensor) -> int | None:
    try:
        return tensor._version
    except RuntimeError:
        return None  # Inference tensors do not have version counters.


@dataclass
class _Source:
    ref: weakref.ReferenceType[torch.Tensor]
    origins: set[tuple[int, str]]
    version: int | None
    kind: str
    operation: str | None = None


class Step(TorchDispatchMode):
    """Keep tensor identities local to one step, persisting only plain metadata."""

    def __init__(self, ctx: ExecutionContext, batch: Any, reason: str | None, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.trainer = ctx.invocation
        self.sources: dict[int, _Source] = {}
        self.calls: dict[int, dict] = {}
        self.graph = {
            "phase": ctx.phase, "iteration": ctx.iteration, "invocation": ctx.invocation,
            "sample": reason, "coverage": "extended" if reason else "partial",
            "nodes": [], "edges": [], "scalar_conversions": 0, "failed": False,
        }
        self.calls[0] = {"type": "batch", "name": "batch", "invocation": 0}
        self.graph["nodes"].append(self.calls[0])
        if mode != "route":
            self._register(0, batch)

    def enter(self, ctx: ExecutionContext, now: int) -> None:
        """Correlate component invocations with the recorder's monotonic timeline."""
        if ctx.invocation == self.trainer or ctx.invocation in self.calls:
            return
        node = {
            "invocation": ctx.invocation, "type": ctx.component_type,
            "name": ctx.component_name, "stage": ctx.stage_name, "start_ns": now,
        }
        self.calls[ctx.invocation] = node
        self.graph["nodes"].append(node)

    def exit(self, ctx: ExecutionContext, elapsed: int, status: str) -> None:
        """Add host duration without retaining the exception or context."""
        if ctx.invocation in self.calls:
            self.calls[ctx.invocation].update(duration_ns=elapsed, status=status)

    def _lookup(self, tensor: torch.Tensor) -> _Source | None:
        # A freed Python object's address can be reused during this same step.
        source = self.sources.get(id(tensor))
        if source is None or source.ref() is not tensor:
            return None
        if source.version != _version(tensor):
            source.kind = "mutated"
        return source

    def _register(self, invocation: int, outputs: Any) -> None:
        keys = self.calls[invocation].setdefault("outputs", {})
        for key, tensor in _tensors(outputs):
            keys[key] = {
                "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                "device": str(tensor.device),
            }
            previous = self._lookup(tensor)
            origins = {(invocation, key)}
            kind = "direct"
            if previous is not None:
                if any(call != invocation for call, _ in previous.origins):
                    keys[key]["aliases_input"] = True
                origins.update(previous.origins)
                kind = "ambiguous"
            self.sources[id(tensor)] = _Source(weakref.ref(tensor), origins, _version(tensor), kind)

    def outputs(self, outputs: Any) -> None:
        """Attribute repeated references to all possible output keys."""
        ctx = current_context()
        if self.mode != "route" and ctx is not None and ctx.invocation in self.calls:
            self._register(ctx.invocation, outputs)

    def inputs(self, inputs: Any) -> None:
        """Emit explicit unknowns where no live producer identity is available."""
        ctx = current_context()
        if self.mode == "route" or ctx is None or ctx.invocation not in self.calls:
            return
        for key, tensor in _tensors(inputs):
            source = self._lookup(tensor)
            origins = sorted(source.origins) if source else [(None, None)]
            for invocation, output in origins:
                self.graph["edges"].append({
                    "producer": invocation, "output": output,
                    "consumer": ctx.invocation, "input": key,
                    "kind": source.kind if source else "unknown",
                    "operation": source.operation if source else None,
                })

    def __torch_dispatch__(
        self, func: Any, types: tuple, args: tuple = (), kwargs: dict | None = None,
    ) -> Any:
        ctx = current_context()
        kwargs = kwargs or {}
        if ctx is None or ctx.invocation != self.trainer:
            return func(*args, **kwargs)
        origins = set()
        kinds = set()
        for _, tensor in _tensors((args, kwargs)):
            source = self._lookup(tensor)
            if source:
                origins.update(source.origins)
                kinds.add(source.kind)
            else:
                kinds.add("unknown")
        result = func(*args, **kwargs)
        if not origins:
            return result
        if func is torch.ops.aten._local_scalar_dense.default:
            self.graph["scalar_conversions"] += 1
            return result
        if func._schema.is_mutable or "mutated" in kinds:
            kind = "mutated"
        elif "ambiguous" in kinds or "unknown" in kinds:
            kind = "ambiguous"
        elif any(value.alias_info is not None for value in func._schema.returns):
            kind = "alias"
        else:
            kind = "derived"
        for _, tensor in _tensors(result):
            self.sources[id(tensor)] = _Source(
                weakref.ref(tensor), origins, _version(tensor), kind, str(func),
            )
        return result

    def fingerprint(self, direct: bool = False) -> tuple:
        """Normalize global invocation numbers without conflating repeated calls."""
        indexes = {invocation: i for i, invocation in enumerate(self.calls)}
        route = tuple((n["type"], n["name"], n.get("stage")) for n in self.calls.values())
        edges = []
        for edge in self.graph["edges"]:
            consumer = (indexes[edge["consumer"]], edge["input"])
            if direct and edge["operation"] and edge["kind"] != "mutated":
                handoff = (None, None, *consumer)
            else:
                handoff = (indexes.get(edge["producer"]), edge["output"], *consumer)
            if not edges or edges[-1] != handoff:
                edges.append(handoff)
        return self.graph["phase"], route, tuple(edges)
