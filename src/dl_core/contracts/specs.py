"""Computational boundary declarations and standard collation rules."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Collection, Mapping

import torch

from .dimensions import BatchDim, ConfigDim, DerivedDim, Dimension, resolve_dimension

Shape = tuple[int | str | Dimension | None, ...]


@dataclass(frozen=True)
class TensorSpec:
    """Required tensor with optional metadata and inclusive element bounds."""

    shape: Shape | None = None
    dtype: torch.dtype | None = None
    rank: int | None = None
    device: str | torch.device | None = None
    min_value: int | float | None = None
    max_value: int | float | None = None
    scan: bool | None = None

    def __post_init__(self) -> None:
        if self.rank is not None:
            if type(self.rank) is not int or self.rank < 0:
                raise ValueError(f"Invalid rank {self.rank!r}")
            if self.shape is not None and len(self.shape) != self.rank:
                raise ValueError(f"Rank {self.rank} conflicts with shape {self.shape}")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(f"Inconsistent element bounds for {self}")


@dataclass(frozen=True)
class TensorInput(TensorSpec):
    """Declare a direct tensor argument instead of a dictionary."""


@dataclass(frozen=True)
class ImageSpec(TensorSpec):
    """A channels-first floating image, optionally sized by image_size."""

    dtype: torch.dtype | None = torch.float32


@dataclass(frozen=True)
class ClassLabelSpec(TensorSpec):
    """A zero-based class index. Samples can also use Python integers."""

    shape: Shape | None = ()
    dtype: torch.dtype | None = torch.long
    min_value: int | None = 0


@dataclass(frozen=True)
class TokenSpec(TensorSpec):
    """Non-negative token IDs, optionally constrained by vocab_size."""

    dtype: torch.dtype | None = torch.long
    min_value: int | None = 0


@dataclass(frozen=True)
class MaskSpec(TensorSpec):
    """Boolean mask with a configurable shape."""

    dtype: torch.dtype | None = torch.bool


@dataclass(frozen=True)
class ValueSpec:
    """A Python value with an optional type and inclusive bounds."""

    value_type: type | None = None
    min_value: int | float | None = None
    max_value: int | float | None = None


@dataclass(frozen=True)
class StringSpec(ValueSpec):
    """A Python string."""

    value_type: type = str


@dataclass(frozen=True)
class ListSpec(ValueSpec):
    """A list with optional item and length constraints."""

    value_type: type = list
    item: TensorSpec | ValueSpec | None = None
    length: int | Dimension | str | None = None


Field = TensorSpec | ValueSpec | None
Declaration = (
    Mapping[str, Field] | list[str] | tuple[str, ...] | set[str] | TensorInput | None
)


class _Fields(dict[str, Field]):
    """Resolved declarations reused across calls."""


def _static_dimension(
    dim: int | str | Dimension | None,
    config: Mapping[str, Any],
    pending: Collection[str],
) -> int | str | Dimension | None:
    source = dim
    while isinstance(source, DerivedDim):
        source = source.source
    if isinstance(source, ConfigDim) and source.name in pending:
        return None
    if isinstance(source, ConfigDim) or isinstance(dim, int):
        return resolve_dimension(dim, {}, config=config)
    if dim is not None and not isinstance(dim, (str, Dimension)):
        raise ValueError(f"Invalid dimension {dim!r}")
    return dim


def _resolve_spec(
    spec: Field, config: Mapping[str, Any], pending: Collection[str]
) -> Field:
    if isinstance(spec, ListSpec):
        return replace(
            spec,
            item=_resolve_spec(spec.item, config, pending),
            length=_static_dimension(spec.length, config, pending),
        )
    if spec is None or isinstance(spec, ValueSpec):
        return spec
    if not isinstance(spec, TensorSpec):
        raise ValueError(f"Expected a tensor or value specification, got {spec!r}")

    shape, maximum = spec.shape, spec.max_value
    if isinstance(spec, ImageSpec) and shape is None:
        size = config.get("image_size")
        spatial = tuple(size) if isinstance(size, (tuple, list)) else (size, size)
        if len(spatial) != 2:
            raise ValueError(f"Invalid image_size {size!r}")
        shape = (config.get("channels", config.get("in_channels", 3)), *spatial)
        if spec.rank == 4:
            shape = (BatchDim(), *shape)
    if isinstance(spec, ClassLabelSpec) and maximum is None:
        count = len(config.get("classes") or []) or config.get("num_classes")
        if count is not None:
            maximum = count - 1
    if (
        isinstance(spec, TokenSpec)
        and maximum is None
        and config.get("vocab_size") is not None
    ):
        maximum = config["vocab_size"] - 1
    if shape is not None:
        shape = tuple(_static_dimension(dim, config, pending) for dim in shape)
    return replace(spec, shape=shape, max_value=maximum)


def resolve_contract(
    declaration: Declaration,
    config: Mapping[str, Any] | None = None,
    *,
    pending: Collection[str] = (),
) -> dict[str, Field] | TensorInput | None:
    """Resolve a declaration. Static preflight may defer component-relative paths."""
    if declaration is None or isinstance(declaration, _Fields):
        return declaration
    config = config or {}
    if pending:
        config = {**config, **dict.fromkeys(pending)}
    if isinstance(declaration, TensorInput):
        return _resolve_spec(declaration, config, pending)
    if isinstance(declaration, (set, list, tuple)):
        declaration = dict.fromkeys(declaration)
    if not isinstance(declaration, Mapping):
        raise ValueError(
            f"Expected a dictionary contract or TensorInput, got {declaration!r}"
        )
    fields = _Fields()
    for key, spec in declaration.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Invalid contract key {key!r}")
        try:
            fields[key] = _resolve_spec(spec, config, pending)
        except ValueError as error:
            raise ValueError(f"{key}: {error}") from error
    return fields


def batch_contract(
    samples: Declaration,
    config: Mapping[str, Any] | None = None,
    *,
    pending: Collection[str] = (),
) -> dict[str, Field]:
    """Derive dictionary fields after BaseWrapper's standard collation."""
    fields = resolve_contract(samples, config, pending=pending)
    if isinstance(fields, TensorInput):
        raise ValueError("Sample outputs must be dictionaries")
    batch = _Fields()
    for key, spec in (fields or {}).items():
        if isinstance(spec, TensorSpec):
            shape = spec.shape
            if shape is None and spec.rank is not None:
                shape = (None,) * spec.rank
            if shape is not None:
                shape = (BatchDim(), *shape)
            rank = None if spec.rank is None else spec.rank + 1
            batch[key] = replace(spec, shape=shape, rank=rank)
        elif isinstance(spec, ListSpec) and isinstance(spec.item, TensorSpec):
            batch[key] = replace(
                spec,
                item=batch_contract({"view": spec.item}, config, pending=pending)[
                    "view"
                ],
            )
        elif isinstance(spec, ValueSpec) and spec.value_type in (int, float, bool):
            dtype = {
                int: torch.long,
                float: torch.get_default_dtype(),
                bool: torch.bool,
            }
            batch[key] = TensorSpec(
                shape=(BatchDim(),),
                dtype=dtype[spec.value_type],
                min_value=spec.min_value,
                max_value=spec.max_value,
            )
        elif isinstance(spec, ValueSpec) and spec.value_type is not None:
            batch[key] = ListSpec(item=spec, length=BatchDim())
        else:
            batch[key] = None
    return batch
