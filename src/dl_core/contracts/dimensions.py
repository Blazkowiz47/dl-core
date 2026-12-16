"""Integer dimensions bound by component inputs, configuration or execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


class Dimension:
    """Base for symbolic dimensions and their integer expressions."""

    def __mul__(self, factor: int) -> DerivedDim:
        return DerivedDim(self, "*", factor)

    __rmul__ = __mul__

    def __floordiv__(self, divisor: int) -> DerivedDim:
        return DerivedDim(self, "//", divisor)

    def ceil_div(self, divisor: int) -> DerivedDim:
        """Divide and round up."""
        return DerivedDim(self, "ceil", divisor)

    def exact_div(self, divisor: int) -> DerivedDim:
        """Divide only when the remainder is zero."""
        return DerivedDim(self, "exact", divisor)


@dataclass(frozen=True)
class Dim(Dimension):
    """An invocation-local symbol with optional inclusive bounds and stride."""

    name: str
    min: int = 0
    max: int | None = None
    multiple_of: int = 1

    def __post_init__(self) -> None:
        if not self.name or self.min < 0 or self.multiple_of <= 0:
            raise ValueError(f"Invalid symbolic dimension {self}")
        if self.max is not None and self.min > self.max:
            raise ValueError(f"Invalid bounds for {self.name}")


@dataclass(frozen=True)
class ConfigDim(Dimension):
    """An integer read from a dotted component configuration path."""

    name: str


@dataclass(frozen=True)
class BatchDim(Dimension):
    """The logical sample count supplied by the trainer."""


@dataclass(frozen=True)
class DerivedDim(Dimension):
    """A consuming expression. Derived dimensions never bind symbols."""

    source: Dimension
    operation: str
    operand: int

    def __post_init__(self) -> None:
        if type(self.operand) is not int or self.operand <= 0:
            raise ValueError(f"Expected a positive integer operand, got {self.operand}")
        if self.operation not in {"*", "//", "ceil", "exact"}:
            raise ValueError(f"Unknown dimension operation {self.operation}")


def resolve_dimension(
    dim: Dimension | int | str,
    bindings: Mapping[str, int],
    *,
    config: Mapping[str, Any] | None = None,
    batch_size: int | None = None,
) -> int:
    """Evaluate a dimension using already known values, without solving equations."""
    if isinstance(dim, DerivedDim):
        value = resolve_dimension(
            dim.source, bindings, config=config, batch_size=batch_size
        )
        if dim.operation == "*":
            return value * dim.operand
        if dim.operation == "ceil":
            return -(-value // dim.operand)
        if dim.operation == "exact" and value % dim.operand:
            raise ValueError(f"Expected exact division of {value} by {dim.operand}")
        return value // dim.operand
    if isinstance(dim, ConfigDim):
        value = config
        for part in dim.name.split("."):
            if not isinstance(value, Mapping) or part not in value:
                raise ValueError(f"Unresolved config dimension {dim.name}")
            value = value[part]
    elif isinstance(dim, BatchDim):
        if batch_size is None:
            raise ValueError("BatchDim requires a logical batch_size")
        value = batch_size
    elif isinstance(dim, (Dim, str)):
        name = dim.name if isinstance(dim, Dim) else dim
        if name not in bindings:
            raise ValueError(f"Unbound dimension {name}")
        value = bindings[name]
        if isinstance(dim, Dim) and (
            value < dim.min
            or (dim.max is not None and value > dim.max)
            or value % dim.multiple_of
        ):
            raise ValueError(f"Dimension {value} violates {dim}")
    else:
        value = dim
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected a non-negative integer for {dim}, got {value!r}")
    return value
