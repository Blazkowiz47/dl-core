"""End-of-window coordination for named metric states."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from hashlib import sha256
import json
import math
import pickle
from typing import Any, TypeVar

import torch
import torch.distributed as dist

from dl_core.diagnostics.distributed import collective_site


T = TypeVar("T")
Value = torch.Tensor | list[Any]
_OPS = {"sum": dist.ReduceOp.SUM, "min": dist.ReduceOp.MIN, "max": dist.ReduceOp.MAX}


class MetricSyncCoordinator:
    """Pack one manager's reductions and gather exact samples on group rank zero."""

    def __init__(
        self,
        accelerator: Any = None,
        *,
        group: dist.ProcessGroup | None = None,
        chunk_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self.accelerator = accelerator
        self.group = group
        self.chunk_bytes = chunk_bytes

    @torch.inference_mode(False)
    @torch.no_grad()
    def compute(
        self,
        plan: Mapping[str, Any],
        count: int,
        fields: Mapping[str, tuple[str, Value | None]],
        finalize: Callable[[dict[str, Value], int], T],
        *,
        error: Exception | None = None,
    ) -> T:
        """Agree on a plan, then publish a small result or the same failure.

        All ranks supply the same semantic plan and field names, including
        empty ranks (which supply None for their values). Operations are sum,
        min, max, cat along the sample axis and collect for trusted Python lists.
        Pass local preparation failures via error so peers can exit together.
        """
        group = self.group
        distributed = group is not None or getattr(
            self.accelerator, "use_distributed", dist.is_initialized()
        )
        world = dist.get_world_size(group) if distributed else 1
        rank = dist.get_rank(group) if distributed else 0
        root = dist.get_global_rank(group, 0) if group is not None else 0
        nccl = distributed and dist.get_backend(group) == "nccl"
        site = f"{plan.get('name', 'metrics')}/{plan.get('split', '')}"
        plan_site = f"{site}/plan"
        tensors: dict[str, torch.Tensor] = {}
        values: dict[str, Value] = {}
        specs = {}
        try:
            if error is not None:
                raise error
            if type(count) is not int or count < 0:
                raise ValueError("Metric count must be a nonnegative integer")
            if type(self.chunk_bytes) is not int or self.chunk_bytes < 1:
                raise ValueError("Metric chunk_bytes must be a positive integer")
            operations = {name: fields[name][0] for name in sorted(fields)}
            for name, op in operations.items():
                value = fields[name][1]
                if op not in _OPS and op not in ("cat", "collect"):
                    raise ValueError(f"Unknown metric operation {op!r} for {name}")
                if not count:
                    continue
                if op == "collect":
                    if not isinstance(value, list):
                        raise TypeError(f"{name} requires a list")
                    if world == 1:
                        values[name] = value
                        continue
                    payload = bytearray(pickle.dumps(value, protocol=5))
                    value = torch.frombuffer(payload, dtype=torch.uint8)
                if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
                    raise TypeError(f"{name} requires a dense tensor")
                if value.is_quantized or value.is_meta or (value.is_complex() and op in ("min", "max")):
                    raise TypeError(f"Unsupported tensor for {op} on {name}")
                if op == "cat" and (not value.ndim or len(value) != count):
                    raise ValueError(f"{name} must have one row per observation")
                value = value.detach()
                if world == 1:
                    values[name] = value
                    continue
                if nccl:
                    value = value.cuda()
                tensors[name] = value
                shape = tuple(value.shape[1:] if op in ("cat", "collect") else value.shape)
                specs[name] = (shape, value.dtype, value.device.type, value.numel())
            if world == 1:
                if not count:
                    raise RuntimeError("No global samples for metric evaluation")
                return finalize(values, count)

            # Share only metadata, never the full config or accumulated samples.
            digest = sha256(json.dumps(plan, sort_keys=True, default=str).encode()).digest()
            plan_site += f"/{digest.hex()[:12]}"
            if plan.get("outputs"):
                plan_site += "/" + json.dumps(plan["outputs"], sort_keys=True, separators=(",", ":"))
            local = (None, (digest, operations, self.chunk_bytes), count, specs)
        except Exception as exc:
            if world == 1:
                raise
            local = (f"{type(exc).__name__}: {exc}", None, 0, {})

        peers: list[Any] = [None] * world
        with collective_site(f"{plan_site}/{','.join(sorted(map(str, fields)))}"):
            dist.all_gather_object(peers, local, group=group)
        for peer, (failure, signature, _, _) in enumerate(peers):
            if failure:
                raise RuntimeError(f"Metric preparation failed on rank {peer}: {failure}")
            if signature != peers[0][1]:
                raise RuntimeError(f"Conflicting metric plans on ranks 0 and {peer}")
        total = sum(peer[2] for peer in peers)
        if not total:
            raise RuntimeError("No global samples for metric evaluation")

        packs = {}
        gathers = {}
        for name, op in operations.items():
            descriptions = {s[name][:3] for _, _, n, s in peers if n}
            if len(descriptions) != 1:
                raise RuntimeError(f"Conflicting metric shape, dtype or device for {name}")
            shape, dtype, device = descriptions.pop()
            if op in ("cat", "collect"):
                sizes = [s[name][3] if n else 0 for _, _, n, s in peers]
                gathers[name] = (sizes, shape, dtype, device)
                continue
            if not count:
                neutral = 0
                if op != "sum":
                    if dtype.is_floating_point:
                        neutral = math.inf if op == "min" else -math.inf
                    elif dtype == torch.bool:
                        neutral = op == "min"
                    else:
                        limits = torch.iinfo(dtype)
                        neutral = limits.max if op == "min" else limits.min
                tensors[name] = torch.full(shape, neutral, dtype=dtype, device=device)
            packs.setdefault((op, dtype, device), []).append(name)

        for (op, dtype, _), names in packs.items():
            packed = torch.cat([tensors[name].reshape(-1) for name in names])
            track_nan = op in ("min", "max") and dtype.is_floating_point
            if track_nan:
                # Distributed extrema may discard NaN depending on rank order.
                # A signed flag wins the same reduction in either direction.
                flags = packed.isnan().to(dtype)
                packed = torch.stack((packed, -flags if op == "min" else flags))
            with collective_site(
                f"{site}/{op}/{','.join(names)}",
                fields=tuple(names), evaluation=plan.get("evaluation_id"),
            ):
                dist.all_reduce(packed, op=_OPS[op], group=group)
            if rank == 0:
                if track_nan:
                    packed = packed[0].masked_fill_(packed[1].bool(), math.nan)
                pieces = packed.split([tensors[name].numel() for name in names])
                for name, piece in zip(names, pieces):
                    values[name] = piece.view_as(tensors[name])

        # Bound scratch even for a single wide row. Only rank zero retains
        # complete tensors. Never expose padding or interleave chunk boundaries.
        for name, (sizes, shape, dtype, device) in gathers.items():
            flat = (
                tensors[name].reshape(-1) if count
                else torch.empty(0, dtype=dtype, device=device)
            )
            width = min(max(sizes), max(1, self.chunk_bytes // world // flat.element_size()))
            send = flat.new_empty(width)
            receive = [torch.empty_like(send) for _ in peers] if rank == 0 or nccl else None
            if rank == 0:
                output = flat.new_empty(sum(sizes))
                slices = output.split(sizes)
                values[name] = output.view(total, *shape) if operations[name] == "cat" else output
            for offset in range(0, max(sizes), width or 1):
                part = flat[offset : offset + width]
                send.zero_()
                send[: part.numel()].copy_(part)
                with collective_site(
                    f"{site}/gather/{name}", fields=(name,), evaluation=plan.get("evaluation_id"),
                ):
                    if nccl:
                        # Older NCCL backends lack gather-to-root.
                        dist.all_gather(receive, send, group=group)
                    else:
                        dist.gather(send, receive, dst=root, group=group)
                if rank == 0:
                    for target, source in zip(slices, receive):
                        segment = target[offset : offset + width]
                        segment.copy_(source[: segment.numel()])

        message: list[Any] = [None]
        if rank == 0:
            try:
                for name, (sizes, *_) in gathers.items():
                    if operations[name] == "collect":
                        items = []
                        for blob in values[name].cpu().split(sizes):
                            if blob.numel():
                                items.extend(pickle.loads(blob.numpy().tobytes()))
                        values[name] = items
                # Pre-serialize so even a bad result cannot strand a peer.
                message[0] = (None, pickle.dumps(finalize(values, total)))
            except Exception as exc:
                message[0] = (f"{type(exc).__name__}: {exc}", None)
        with collective_site(f"{site}/result"):
            dist.broadcast_object_list(message, src=root, group=group)
        failure, result = message[0]
        if failure:
            raise RuntimeError(f"Metric finalization failed on rank 0: {failure}")
        return pickle.loads(result)
