"""Local, mergeable contributions and lazy outputs over synchronized values."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any

import torch


def state_outputs(*names: str) -> Callable:
    """Declare a group of derived keys computed together on demand."""
    if not names or len(set(names)) != len(names) or not all(names):
        raise ValueError("state_outputs requires distinct nonempty names")

    def decorate(method: Callable) -> Callable:
        method.state_outputs = names
        return method

    return decorate


def _detached(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _detached(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_detached(item) for item in value)
    return deepcopy(value)


class MetricState(ABC):
    """Describe a split-local accumulator by its input paths and reduction fields.

    Implement accumulate(inputs) to return one batch's contributions. Override
    finalize(values) to transform the synchronized fields. Declare outputs if
    finalization changes their names. Grouped outputs receive finalized values.
    """

    bindings: dict[str, str] = {"values": "outputs.values"}
    reductions: dict[str, str] = {}
    outputs: tuple[str, ...] = ()

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.values: dict[str, Any] = {}
        self.keys = set(self.outputs or self.reductions)
        self.groups: dict[str, tuple[str, ...]] = {}
        for name in dir(type(self)):
            keys = getattr(getattr(type(self), name), "state_outputs", ())
            if keys:
                if self.keys.intersection(keys):
                    raise ValueError(f"Duplicate state outputs in {name}: {keys}")
                self.keys.update(keys)
                self.groups[name] = keys

    @abstractmethod
    def accumulate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Produce one named contribution per reduction field."""

    @torch.no_grad()
    def update(self, inputs: dict[str, Any]) -> None:
        """Accumulate a batch without retaining the computation graph."""
        self._combine(self.accumulate(inputs))

    def _combine(self, values: dict[str, Any]) -> None:
        if self.reductions.keys() != values.keys():
            raise ValueError(f"Expected contributions {list(self.reductions)}, got {list(values)}")
        for key, op in self.reductions.items():
            value = values[key]
            if op == "collect":
                self.values.setdefault(key, []).extend(_detached(value))
            elif op == "cat":
                chunks = self.values.setdefault(key, [])
                if chunks and chunks[0].device != value.device:
                    # Checkpoints load on CPU. Restore each field to the device
                    # of its first new observation, including CPU-only labels.
                    chunks[:] = [item.to(value.device) for item in chunks]
                chunks.append(value.detach().clone())
            else:
                combine = {"sum": torch.add, "min": torch.minimum, "max": torch.maximum}[op]
                tensor = torch.as_tensor(value).detach()
                if key not in self.values:
                    self.values[key] = tensor.clone()
                elif self.values[key].shape != tensor.shape:
                    raise ValueError(f"Shape changed for metric contribution {key}")
                else:
                    self.values[key] = combine(self.values[key].to(tensor.device), tensor)

    def contributions(self) -> dict[str, Any]:
        """Materialize variable-length tensors once, at synchronization time."""
        return {
            key: torch.cat(value) if self.reductions[key] == "cat" else value
            for key, value in self.values.items()
        }

    def merge(self, other: MetricState) -> None:
        """Merge a compatible independent partial window."""
        if type(other) is not type(self) or other.config != self.config:
            raise ValueError("Cannot merge incompatible metric states")
        if other.values:
            self._combine(other.contributions())

    def finalize(self, values: dict[str, Any]) -> dict[str, Any]:
        """Transform synchronized contributions into named metric inputs."""
        return values

    def resolve(
        self, values: dict[str, Any], requested: set[str]
    ) -> dict[str, Any]:
        """Compute each requested output group once and validate all keys."""
        if not requested <= self.keys:
            raise ValueError(f"Unknown metric state outputs: {requested - self.keys}")
        result = self.finalize(values)
        if set(result) != set(self.outputs or self.reductions):
            raise ValueError(f"Unexpected finalized state keys: {list(result)}")
        resolved = dict(result)
        for method, keys in self.groups.items():
            if requested.intersection(keys):
                group = getattr(self, method)(result)
                if set(group) != set(keys):
                    raise ValueError(f"{method} must return {keys}, got {list(group)}")
                resolved.update(group)
        return {key: resolved[key] for key in requested}

    def reset(self) -> None:
        """Start an empty local window."""
        self.values.clear()

    def state_dict(self) -> dict[str, Any]:
        """Copy local state for independent recovery."""
        return _detached(self.values)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a local window."""
        if state and state.keys() != self.reductions.keys():
            raise ValueError(f"Unexpected metric state fields: {list(state)}")
        self.values = _detached(dict(state))
