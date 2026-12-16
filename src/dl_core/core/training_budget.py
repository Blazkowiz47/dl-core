"""Stopping conditions and validation shared by ordinary training and preflight."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from dl_core.execution import TrainingState


@dataclass(frozen=True)
class TrainingBudget:
    """One training limit expressed in a single completed-work counter."""

    unit: str
    limit: int
    reference_optimizer: str | None = None
    final_accumulation: str = "flush"
    steps_per_epoch: int | None = None
    max_skipped_updates: int = 100
    max_iterations_without_update: int = 10000

    @classmethod
    def from_config(
        cls, trainer_config: Mapping[str, Any], optimizer_names: Iterable[str]
    ) -> TrainingBudget:
        """Bind an optimizer reference only after component names are available."""
        units = [
            key for key in ("iterations", "epochs", "optimizer_steps")
            if trainer_config.get(key) is not None
        ]
        if len(units) != 1:
            raise ValueError("Specify exactly one of iterations, epochs or optimizer_steps")
        unit = units[0]
        for key in (unit, "steps_per_epoch", "max_skipped_updates", "max_iterations_without_update"):
            value = trainer_config.get(key)
            if value is None and (key == "steps_per_epoch" or key not in trainer_config):
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"trainer.{key} must be a positive integer")
        policy = trainer_config.get("final_accumulation", "flush")
        if policy not in ("flush", "drop"):
            raise ValueError("final_accumulation must be flush or drop")
        reference = trainer_config.get("reference_optimizer")
        if unit == "optimizer_steps":
            names = tuple(optimizer_names)
            if reference is None and len(names) == 1:
                reference = names[0]
            if reference is None or reference not in names:
                raise ValueError(f"reference_optimizer must identify one of {names}")
        elif reference is not None:
            raise ValueError("reference_optimizer requires an optimizer_steps budget")
        return cls(
            unit=unit,
            limit=trainer_config[unit],
            reference_optimizer=reference,
            final_accumulation=policy,
            steps_per_epoch=trainer_config.get("steps_per_epoch"),
            max_skipped_updates=trainer_config.get("max_skipped_updates", 100),
            max_iterations_without_update=trainer_config.get("max_iterations_without_update", 10000),
        )

    def completed(self, state: TrainingState) -> int:
        """Read the counter that governs this run."""
        if self.reference_optimizer is not None:
            return state.optimizer_steps.get(self.reference_optimizer, 0)
        return state.epoch if self.unit == "epochs" else state.iteration
