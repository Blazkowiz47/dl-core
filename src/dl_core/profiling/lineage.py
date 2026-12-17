"""Step-scoped producer identity and optional trainer-side ATen propagation."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode

from dl_core.execution import ExecutionContext, current_context
from .critical import CriticalPaths


def _tensors(value: Any, path: str = "") -> Iterator[tuple[str, torch.Tensor]]:
    if type(value) is dict and not path:
        # Most component boundaries are flat dictionaries of plain tensors.
        for key, item in value.items():
            if type(item) is torch.Tensor:
                yield str(key) or "tensor", item
            else:
                yield from _tensors(item, str(key))
    elif isinstance(value, torch.Tensor):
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


@lru_cache(maxsize=1024)
def _operation(func: Any) -> tuple[str, bool, bool, bool]:
    """Cache immutable operator metadata without retaining operands."""
    schema = func._schema
    returns = schema.returns
    alias = any(v.alias_info is not None for v in returns)
    pure_tensor = (not schema.is_mutable and not alias and len(returns) == 1
                   and returns[0].type.kind() == "TensorType")
    return str(func), schema.is_mutable, alias, pure_tensor


@dataclass(slots=True)
class _Source:
    ref: weakref.ReferenceType[torch.Tensor]
    origins: set[tuple[int, str]]
    version: int | None
    kind: str
    operation: str | None = None
    regions: frozenset[tuple] = frozenset()


class Step(TorchDispatchMode):
    """Keep tensor identities local to one step, persisting only plain metadata."""

    def __init__(
        self, ctx: ExecutionContext, batch: Any, reason: str | None, mode: str,
        policy: CriticalPaths | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.trainer = ctx.invocation
        self.evaluation = (ctx.state.evaluation_id + 1 if ctx.state is not None
                           and ctx.phase in ("validation", "test") else 0)
        self.policy = policy
        self.region: tuple | None = None
        self.parents: list[tuple[ExecutionContext, tuple | None]] = []
        self.parent = ctx
        self.before: list[tuple | None] = []
        self.selected: set[int] = set()
        self.dependencies: list[frozenset[tuple]] = []
        self.active = self.installed = False
        self.outer = _get_current_dispatch_mode() if policy is not None else None
        self.sources: dict[int, _Source] = {}
        self.calls: dict[int, dict] = {}
        self.graph = {
            "phase": ctx.phase, "iteration": ctx.iteration, "invocation": ctx.invocation,
            "evaluation": self.evaluation,
            "sample": reason, "coverage": "extended" if reason else "partial",
            "nodes": [], "edges": [], "scalar_conversions": 0, "failed": False,
        }
        self.calls[0] = {"type": "batch", "name": "batch", "invocation": 0}
        self.graph["nodes"].append(self.calls[0])
        if mode != "route":
            self._register(0, batch)

    def switch(self, region: tuple | None = None) -> None:
        """Install dispatch only in selected gaps. Never pop a user-owned mode."""
        self.region = region
        enabled = False
        if region is not None and self.policy is not None:
            policy = self.policy
            policy.visits += 1
            new = region not in policy.regions and len(policy.regions) < 4096
            if new:
                policy.regions.add(region)
            override = policy.override(*region[1:4])
            probe = policy.watch.get(region)
            if probe and policy.step >= probe[0]:
                # A branch may disappear before its next probe.
                policy.watch[region] = policy.step + policy.rng.randint(9, 17), probe[1], probe[2]
            enabled = override == "continuous" or (override != "direct" and (
                bool(self.graph["sample"]) or region in policy.pinned or new
                or bool(probe and (policy.step >= probe[0] or policy.step <= probe[1]))
            ))
        if self.installed != enabled:
            top = _get_current_dispatch_mode()
            if self.installed and top is self:
                self.__exit__(None, None, None)
                self.installed = False
            elif enabled and top is self.outer:
                self.__enter__()
                self.installed = True
            elif enabled:
                self.graph["dispatch_skipped"] = True
        self.active = enabled and self.installed
        if self.active:
            self.policy.traced += 1

    def resume(self, previous: tuple = ()) -> None:
        """Use the preceding call and its ordinal, known before the next operation."""
        ctx = self.parent
        if ctx.invocation == self.trainer or ctx.component_type == "metric_manager":
            self.switch((ctx.phase, ctx.component_type, ctx.component_name, ctx.stage_name,
                         len(self.calls), previous))
        else:
            self.switch()

    def enter(self, ctx: ExecutionContext, now: int) -> None:
        """Correlate component invocations with the recorder's monotonic timeline."""
        if self.policy is not None:
            self.parents.append((self.parent, self.region))
            self.parent = ctx
            self.resume()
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
        if self.policy is not None:
            self.parent, _ = self.parents.pop()
            self.resume((ctx.component_type, ctx.component_name, ctx.stage_name))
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

    def _infer_view(self, tensor: torch.Tensor) -> _Source | None:
        """Allow one live, unchanged, covering producer. Never compare raw pointers."""
        if tensor.layout != torch.strided or not tensor.numel() or tensor.is_meta:
            return None
        try:
            storage = tensor.untyped_storage()
            candidate = None
            for source in self.sources.values():
                original = source.ref()
                if (original is None or original.layout != torch.strided
                        or original.untyped_storage() is not storage):
                    continue
                if (candidate or source.kind != "direct" or original.dtype != tensor.dtype
                        or not original.is_contiguous() or source.version is None
                        or _version(original) != source.version):
                    return None
                lo = tensor.storage_offset()
                hi = lo + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
                start = original.storage_offset()
                if lo < start or hi >= start + original.numel():
                    return None
                candidate = source
            if candidate:
                return _Source(weakref.ref(tensor), candidate.origins, _version(tensor), "inferred")
        except (RuntimeError, NotImplementedError):
            return None
        return None

    def inputs(self, inputs: Any, critical_inputs: set[str] | None = None) -> None:
        """Emit explicit unknowns where no live producer identity is available."""
        ctx = current_context()
        if self.mode == "route" or ctx is None or ctx.invocation not in self.calls:
            return
        before = self.parents[-1][1] if self.parents else self.region
        self._connect(ctx.invocation, inputs, before, critical_inputs)

    def collective(self, event: dict, args: dict) -> tuple:
        """Attach only tensor operands, after the critical entry is visible."""
        if self.mode == "route":
            return ()
        operands = {k: v for k, v in args.items() if k in (
            "input", "input_tensor", "input_list", "input_tensor_list", "scatter_list",
        )}
        if "tensor" in args and event["operation"] != "scatter":
            operands["tensor"] = args["tensor"]
        if not operands:
            return ()
        invocation = -len(self.calls)
        node = {
            "type": "collective", "name": event["site"], "invocation": invocation,
            "stage": event["stage"], "group": event["group"], "group_seq": event["group_seq"],
            "operation": event["operation"],
        }
        self.calls[invocation] = node
        self.graph["nodes"].append(node)
        start = len(self.before)
        self._connect(invocation, operands, self.region, None)
        # A blocked call may never reach step finalization. Use local ordinals
        # so a repeated call reuses one definition across the entire run.
        positions = {call: i for i, call in enumerate(self.calls)}
        return tuple(
            (e["input"], positions.get(e["producer"]), e["output"], e["kind"], e["operation"],
             self.calls.get(e["producer"], {}).get("name"))
            for e in self.graph["edges"][start:]
        )

    def _connect(
        self, consumer: int, inputs: Any, before: tuple | None, critical_inputs: set[str] | None,
    ) -> None:
        for key, tensor in _tensors(inputs):
            source = self._lookup(tensor)
            if source is None and self.policy is not None:
                source = self._infer_view(tensor)
            origins = sorted(source.origins) if source else [(None, None)]
            for invocation, output in origins:
                if critical_inputs and (key in critical_inputs or
                                        key.removeprefix("outputs.") in critical_inputs):
                    self.selected.add(len(self.before))
                self.before.append(before)
                self.dependencies.append(source.regions if source else frozenset())
                self.graph["edges"].append({
                    "producer": invocation, "output": output,
                    "consumer": consumer, "input": key,
                    "kind": source.kind if source else "unknown",
                    "operation": source.operation if source else None,
                })

    def __torch_dispatch__(
        self, func: Any, types: tuple, args: tuple = (), kwargs: dict | None = None,
    ) -> Any:
        if not self.active or current_context() is None:
            return func(*args, **(kwargs or {}))
        # Only reuse provenance for pure operations on known inputs. The
        # generic path handles views, mutations, subclasses and structured I/O.
        other = args[1] if len(args) == 2 else None
        if (not kwargs and len(args) in (1, 2) and type(args[0]) is torch.Tensor
                and type(other) in (torch.Tensor, int, float, bool, type(None))):
            left = self._lookup(args[0])
            right = self._lookup(other) if type(other) is torch.Tensor else left
            known = ("direct", "derived", "alias")
            if left and right and left.kind in known and right.kind in known:
                operation, _, _, pure_tensor = _operation(func)
                if pure_tensor:
                    origins = left.origins
                    regions = left.regions
                    if right is not left:
                        origins = origins | right.origins
                        regions = regions | right.regions
                    if self.region and self.region not in regions:
                        regions = regions.union((self.region,))
                    result = func(*args)
                    self.sources[id(result)] = _Source(
                        weakref.ref(result), origins, _version(result), "derived",
                        operation, regions,
                    )
                    return result

        kwargs = kwargs or {}
        origins = set()
        kinds = set()
        regions = {self.region} if self.region else set()
        # Most trainer operations are unary or binary with scalar options.
        # Reserve recursive dictionary and sequence walking for structured calls.
        if not kwargs and len(args) <= 2 and all(
            isinstance(arg, torch.Tensor) or type(arg) in (int, float, bool, type(None))
            for arg in args
        ):
            tensors = (arg for arg in args if isinstance(arg, torch.Tensor))
        else:
            tensors = (tensor for _, tensor in _tensors((args, kwargs)))
        for tensor in tensors:
            source = self._lookup(tensor)
            if source:
                origins.update(source.origins)
                kinds.add(source.kind)
                regions.update(source.regions)
            else:
                kinds.add("unknown")
        result = func(*args, **kwargs)
        if not origins:
            return result
        if func is torch.ops.aten._local_scalar_dense.default:
            self.graph["scalar_conversions"] += 1
            return result
        operation, mutable, alias, _ = _operation(func)
        if mutable or "mutated" in kinds:
            kind = "mutated"
        elif "ambiguous" in kinds or "unknown" in kinds:
            kind = "ambiguous"
        elif alias:
            kind = "alias"
        else:
            kind = "derived"
        results = (result,) if isinstance(result, torch.Tensor) else (
            tensor for _, tensor in _tensors(result)
        )
        for tensor in results:
            self.sources[id(tensor)] = _Source(
                weakref.ref(tensor), origins, _version(tensor), kind, operation, frozenset(regions),
            )
        return result

    def fingerprint(self, direct: bool = False) -> tuple:
        """Normalize global invocation numbers without conflating repeated calls."""
        indexes = {invocation: i for i, invocation in enumerate(self.calls)}
        route = tuple(
            (n["type"], n["name"], n.get("stage"), n["group"], n["operation"])
            if n["type"] == "collective" and "group" in n else
            (n["type"], n["name"], n.get("stage"))
            for n in self.calls.values()
        )
        edges = []
        for edge in self.graph["edges"]:
            consumer = (indexes[edge["consumer"]], edge["input"])
            if direct and edge["operation"] and edge["kind"] != "mutated":
                handoff = (None, None, *consumer)
            else:
                handoff = (indexes.get(edge["producer"]), edge["output"], *consumer)
            if not direct or not edges or edges[-1] != handoff:
                edges.append(handoff)
        return self.graph["phase"], route, tuple(edges)
