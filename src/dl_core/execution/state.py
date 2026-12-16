"""Persistent progress owned by the ordinary trainer."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from math import isfinite
from typing import Any


@dataclass(slots=True)
class TrainingState:
    """Completed work, the current data cursor and pending contributions."""

    iteration: int = 0
    epoch: int = 0
    cycle_cursor: int = 0
    samples_seen: int = 0
    optimizer_steps: dict[str, int] = field(default_factory=dict)
    skipped_steps: dict[str, int] = field(default_factory=dict)
    accumulation_steps: dict[str, int] = field(default_factory=dict)
    accumulation_weights: dict[str, float] = field(default_factory=dict)
    scheduler_steps: dict[str, int] = field(default_factory=dict)
    validation_count: int = 0
    test_count: int = 0
    evaluation_id: int = 0
    skipped_since_update: int = 0
    iterations_since_update: int = 0

    def state_dict(self) -> dict[str, Any]:
        """Copy counters into an independent, JSON-compatible checkpoint."""
        result: dict[str, Any] = {}
        for counter in fields(self):
            value = getattr(self, counter.name)
            if counter.default_factory is dict:
                if not isinstance(value, Mapping):
                    raise ValueError(f"{counter.name} must map names to progress values")
                for name, amount in value.items():
                    valid = type(amount) is int
                    if counter.name == "accumulation_weights" and type(amount) is float:
                        valid = isfinite(amount)
                    if type(name) is not str or not valid or amount < 0:
                        raise ValueError(f"Invalid progress in {counter.name}")
                value = dict(value)
            elif type(value) is not int or value < 0:
                raise ValueError(f"{counter.name} must be a non-negative integer")
            result[counter.name] = value
        return result

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate the entire checkpoint before updating any live counters."""
        expected = {counter.name for counter in fields(self)}
        if not isinstance(state, Mapping):
            raise ValueError("Expected a mapping of training counters")
        if state.keys() != expected:
            raise ValueError(f"Unexpected or missing training counters: {expected ^ state.keys()}")
        restored = TrainingState(**state).state_dict()
        for name, value in restored.items():
            if isinstance(value, dict):
                live = getattr(self, name)
                live.clear()
                live.update(value)
            else:
                setattr(self, name, value)
