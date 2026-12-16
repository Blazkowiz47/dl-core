"""Threshold schedules for completed training and evaluation events."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from typing import Any

from .state import TrainingState

_COUNTERS = {
    "iterations": "iteration",
    "epochs": "epoch",
    "samples": "samples_seen",
    "validations": "validation_count",
    "tests": "test_count",
}
_FINAL = {"validation", "test", "checkpoint", "recovery"}
_Group = tuple[str, str | None]
_Queue = list[tuple[int, str, int]]


@dataclass(frozen=True, slots=True)
class Schedule:
    """An inclusive periodic range. A zero interval requests only the final call."""

    every: int
    unit: str = "iterations"
    optimizer: str | None = None
    start: int | None = None
    end: int | None = None
    at_end: bool | None = None

    def __post_init__(self) -> None:
        if type(self.every) is not int or self.every < 0:
            raise ValueError("Schedule every must be a non-negative integer")
        if self.at_end is not None and type(self.at_end) is not bool:
            raise ValueError("Schedule at_end must be a boolean")
        if self.unit not in (*_COUNTERS, "optimizer_steps"):
            raise ValueError(f"Unknown schedule unit {self.unit!r}")
        if self.optimizer is not None and (
            self.unit != "optimizer_steps"
            or not isinstance(self.optimizer, str)
            or not self.optimizer.strip()
        ):
            raise ValueError("Only optimizer_steps accepts a named optimizer")
        if not self.every and (
            self.start is not None or self.end is not None or self.at_end is False
        ):
            raise ValueError("A zero frequency is final only and has no start or end")
        for field in ("start", "end"):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"Schedule {field} must be a positive integer")
        if self.end is not None and self.end < (self.start or self.every):
            raise ValueError("Schedule end precedes the first trigger")


class ScheduleManager:
    """Collect work by counter and keep it pending until explicitly completed."""

    def __init__(self, optimizer_names: Iterable[str] = ()) -> None:
        self._optimizers = tuple(optimizer_names)
        self._schedules: dict[str, tuple[Schedule, ...]] = {}
        self._queues: dict[_Group, _Queue] = {}
        self._final: set[str] = set()
        self._completed: dict[str, int] = {}
        self._iteration = 0
        self.pending: dict[str, int] = {}

    def register(self, name: str, frequency: Any, *, at_end: bool | None = None) -> None:
        """Register an integer, mapping, Schedule or list. None disables the operation."""
        if not isinstance(name, str) or not name.strip() or name in self._schedules:
            raise ValueError(f"Invalid or duplicate schedule name {name!r}")
        if frequency is None:
            self._schedules[name] = ()
            return
        if at_end is None:
            at_end = name in _FINAL
        entries = frequency if isinstance(frequency, list) else [frequency]
        rules: list[Schedule] = []
        for entry in entries:
            if isinstance(entry, Schedule):
                options = asdict(entry)
            elif isinstance(entry, Mapping):
                options = dict(entry)
            else:
                options = {"every": entry}
            if options.get("at_end") is None:
                options["at_end"] = options.get("every") == 0 or at_end
            if options.get("unit") == "optimizer_steps":
                if options.get("optimizer") is None and len(self._optimizers) == 1:
                    options["optimizer"] = self._optimizers[0]
                if options.get("optimizer") not in self._optimizers:
                    raise ValueError(f"{name} requires a known optimizer for optimizer_steps")
            try:
                rule = Schedule(**options)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid {name} frequency: {error}") from error
            if name in ("validation", "test"):
                other = "test" if name == "validation" else "validation"
                if rule.unit == f"{name}s" or (
                    rule.unit == f"{other}s"
                    and any(r.unit == f"{name}s" for r in self._schedules.get(other, ()))
                ):
                    raise ValueError(f"Recursive {name} schedule")
            rules.append(rule)

        self._schedules[name] = tuple(rules)
        for index, rule in enumerate(rules):
            if rule.at_end:
                self._final.add(name)
            if rule.every:
                queue = self._queues.setdefault((rule.unit, rule.optimizer), [])
                heappush(queue, (rule.start or rule.every, name, index))

    def collect(self, state: TrainingState, final: bool = False) -> tuple[str, ...]:
        """Advance crossed thresholds and return outstanding work in registration order."""
        if state.iteration < self._iteration:
            raise ValueError("Schedule iteration moved backwards without restoring state")
        self._iteration = state.iteration
        due = self._final.copy() if final else set()
        for (unit, optimizer), queue in self._queues.items():
            count = (
                state.optimizer_steps.get(optimizer, 0)
                if optimizer is not None
                else getattr(state, _COUNTERS[unit])
            )
            while queue and queue[0][0] <= count:
                threshold, name, index = heappop(queue)
                due.add(name)
                rule = self._schedules[name][index]
                threshold += ((count - threshold) // rule.every + 1) * rule.every
                if rule.end is None or threshold <= rule.end:
                    heappush(queue, (threshold, name, index))
        if not due and not self.pending:
            return ()
        outstanding = []
        for name in self._schedules:
            if name in due and self._completed.get(name) != state.iteration:
                self.pending.setdefault(name, state.iteration)
            if name in self.pending:
                outstanding.append(name)
        return tuple(outstanding)

    def complete(self, name: str) -> None:
        """Acknowledge execution at the latest collected iteration."""
        if name not in self.pending:
            raise ValueError(f"Schedule {name!r} is not pending")
        del self.pending[name]
        self._completed[name] = self._iteration

    @property
    def next_thresholds(self) -> dict[str, list[int | None]]:
        """Return the next count for each rule, or None for exhausted ranges."""
        result: dict[str, list[int | None]] = {
            name: [None] * len(rules) for name, rules in self._schedules.items()
        }
        for queue in self._queues.values():
            for threshold, name, index in queue:
                result[name][index] = threshold
        return result

    def state_dict(self) -> dict[str, Any]:
        """Snapshot thresholds, original requests and completed event identities."""
        return {
            "schedules": {
                name: [asdict(rule) for rule in rules]
                for name, rules in self._schedules.items()
            },
            "iteration": self._iteration,
            "next": self.next_thresholds,
            "pending": self.pending.copy(),
            "completed": self._completed.copy(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate and restore a checkpoint against the registered operations."""
        expected = self.state_dict()
        if (
            not isinstance(state, Mapping)
            or state.keys() != expected.keys()
            or state["schedules"] != expected["schedules"]
        ):
            raise ValueError("Schedule configuration differs from checkpoint")
        iteration = state["iteration"]
        if type(iteration) is not int or iteration < 0:
            raise ValueError("Invalid schedule iteration")
        for key in ("pending", "completed"):
            if not isinstance(state[key], Mapping) or any(
                not self._schedules.get(name)
                or type(count) is not int
                or not 0 <= count <= iteration
                for name, count in state[key].items()
            ):
                raise ValueError(f"Invalid {key} schedule events")
        for name, request in state["pending"].items():
            if request <= state["completed"].get(name, -1):
                raise ValueError(f"Already completed pending schedule {name}")
        thresholds = state["next"]
        if not isinstance(thresholds, Mapping) or thresholds.keys() != self._schedules.keys():
            raise ValueError("Invalid schedule thresholds")
        queues: dict[_Group, _Queue] = {}
        for name, rules in self._schedules.items():
            values = thresholds[name]
            if not isinstance(values, list) or len(values) != len(rules):
                raise ValueError(f"Invalid {name} threshold count")
            for index, (rule, value) in enumerate(zip(rules, values)):
                if value is None and (rule.every == 0 or rule.end is not None):
                    continue
                first = rule.start or rule.every
                if (
                    type(value) is not int
                    or rule.every == 0
                    or value < first
                    or (rule.unit == "iterations" and value <= iteration)
                    or (value - first) % rule.every
                    or (rule.end is not None and value > rule.end)
                ):
                    raise ValueError(f"Invalid {name} threshold")
                queue = queues.setdefault((rule.unit, rule.optimizer), [])
                heappush(queue, (value, name, index))
        self._queues = queues
        self._iteration = iteration
        self.pending = {
            name: state["pending"][name] for name in self._schedules if name in state["pending"]
        }
        self._completed = dict(state["completed"])
