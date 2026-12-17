"""Per-invocation metadata checks for component calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, NoReturn

import torch

from dl_core.execution import current_context

from .dimensions import Dim, Dimension, resolve_dimension
from .specs import (
    ClassLabelSpec,
    Declaration,
    Field,
    ListSpec,
    TensorInput,
    TensorSpec,
    _Fields,
    resolve_contract,
)


class ContractError(ValueError):
    """An observed value did not meet a component contract."""

    def __init__(
        self,
        message: str,
        *,
        phase: str | None = None,
        rank: int | None = None,
        invocation: int | None = None,
    ) -> None:
        context = current_context()
        self.phase = phase or (context.phase if context else "") or "standalone"
        self.rank = (
            rank if rank is not None else (context.global_rank if context else 0)
        )
        self.invocation = (
            invocation
            if invocation is not None
            else (context.invocation if context else 0)
        )
        super().__init__(
            f"{message} [phase={self.phase}, rank={self.rank}, invocation={self.invocation}]"
        )


@dataclass(slots=True)
class _Invocation:
    """Transient state shared across checks at this boundary."""

    config: Mapping[str, Any] | None
    bindings: dict[str, int]
    batch_size: int | None
    phase: str | None
    rank: int | None
    invocation: int | None
    scan: bool | None

    def fail(self, location: str, expected: Any, observed: Any) -> NoReturn:
        raise ContractError(
            f"{location}: expected {expected}, observed {observed}",
            phase=self.phase,
            rank=self.rank,
            invocation=self.invocation,
        )

    def dimension(
        self, location: str, dim: Dimension | str | int | None, actual: int
    ) -> None:
        if dim is None or dim == actual:
            return
        if isinstance(dim, (Dim, str)):
            name = dim.name if isinstance(dim, Dim) else dim
            self.bindings.setdefault(name, actual)
        try:
            expected = resolve_dimension(
                dim, self.bindings, config=self.config, batch_size=self.batch_size
            )
        except ValueError as error:
            self.fail(location, error, actual)
        if actual != expected:
            self.fail(location, f"{dim} = {expected}", actual)

    def check(self, location: str, spec: Field, item: Any) -> None:
        if spec is None:
            return
        if isinstance(spec, TensorSpec):
            if (
                isinstance(spec, ClassLabelSpec)
                and type(item) is int
                and spec.shape == ()
                and spec.dtype == torch.long
                and spec.device is None
            ):
                if spec.min_value is not None and item < spec.min_value:
                    self.fail(location, f">= {spec.min_value}", item)
                if spec.max_value is not None and item > spec.max_value:
                    self.fail(location, f"<= {spec.max_value}", item)
                return
            if not isinstance(item, torch.Tensor):
                self.fail(location, "tensor", type(item).__name__)
            if spec.dtype is not None and item.dtype != spec.dtype:
                self.fail(f"{location}.dtype", spec.dtype, item.dtype)
            if spec.device is not None:
                device = torch.device(spec.device)
                if item.device.type != device.type or (
                    device.index is not None and item.device.index != device.index
                ):
                    self.fail(f"{location}.device", device, item.device)
            rank = len(spec.shape) if spec.shape is not None else spec.rank
            if rank is not None and item.ndim != rank:
                self.fail(f"{location}.rank", rank, item.ndim)
            if spec.shape is not None:
                for index, (dim, actual) in enumerate(zip(spec.shape, item.shape)):
                    if dim is not None and dim != actual:
                        self.dimension(f"{location}.shape[{index}]", dim, actual)
            full_scan = self.scan if self.scan is not None else spec.scan
            if full_scan is False or (
                spec.min_value is None and spec.max_value is None
            ):
                return
            if not item.numel():
                return
            sample = item.detach()
            if not full_scan and sample.numel() > 256:
                if sample.is_contiguous():
                    sample = sample.view(-1)[:: (sample.numel() + 255) // 256]
                else:
                    while sample.numel() > 256:
                        sample = sample.select(
                            max(range(sample.ndim), key=sample.size), 0
                        )
            low, high = torch.aminmax(sample)
            if spec.min_value is not None and not low.item() >= spec.min_value:
                self.fail(location, f"values >= {spec.min_value}", low.item())
            if spec.max_value is not None and not high.item() <= spec.max_value:
                self.fail(location, f"values <= {spec.max_value}", high.item())
            return
        if spec.value_type is not None and not isinstance(item, spec.value_type):
            self.fail(location, spec.value_type.__name__, type(item).__name__)
        if isinstance(spec, ListSpec):
            self.dimension(f"{location}.length", spec.length, len(item))
            if spec.item is not None:
                for index, element in enumerate(item):
                    self.check(f"{location}[{index}]", spec.item, element)
        if spec.min_value is not None and not item >= spec.min_value:
            self.fail(location, f">= {spec.min_value}", item)
        if spec.max_value is not None and not item <= spec.max_value:
            self.fail(location, f"<= {spec.max_value}", item)


def validate_contract(
    declaration: Declaration,
    value: Any,
    *,
    config: Mapping[str, Any] | None = None,
    path: str = "contract",
    batch_size: int | None = None,
    bindings: dict[str, int] | None = None,
    phase: str | None = None,
    rank: int | None = None,
    invocation: int | None = None,
    scan: bool | None = None,
) -> dict[str, int]:
    """Check a boundary, returning symbolic bindings to share with its outputs.

    The default checks a bounded sample of tensor values. Use scan=True for
    exhaustive bounds checks, or scan=False for metadata only.
    """
    # Plain key contracts need no invocation state. Fall through for rich
    # error context on missing keys and for any field with a specification.
    if type(declaration) is _Fields and type(value) is dict:
        for key, spec in declaration.items():
            if spec is not None or key not in value:
                break
        else:
            return {} if bindings is None else bindings

    context = current_context()
    if batch_size is None and context is not None:
        batch_size = context.batch_size
    if bindings is None:
        bindings = {}

    state = _Invocation(config, bindings, batch_size, phase, rank, invocation, scan)
    try:
        if isinstance(declaration, TensorInput) and config is None:
            fields = declaration
        else:
            fields = resolve_contract(declaration, config)
    except ValueError as error:
        state.fail(path, "a resolvable declaration", error)
    if isinstance(fields, TensorInput):
        state.check(path, fields, value)
    elif fields is not None:
        if not isinstance(value, dict):
            state.fail(path, "dictionary", type(value).__name__)
        for key, spec in fields.items():
            if key not in value:
                state.fail(f"{path}.{key}", "required key", f"keys {list(value)}")
            if spec is not None:
                state.check(f"{path}.{key}", spec, value[key])
    return bindings
