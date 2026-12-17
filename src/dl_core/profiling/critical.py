"""Learn which inter-component operations feed critical consumers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from random import Random
from typing import Any

_ROOTS = {
    "distributed": "collective", "metric_states": "metric_state",
    "backward": "backward", "criterions": "criterion",
}
_SELECTORS = {
    "model": "models", "criterion": "criterions", "metric_manager": "metric_managers",
    "metric_state": "metric_states", "backward": "optimizers", "trainer": "trainers",
}
_LIMIT = 4096


class CriticalPaths:
    """Bounded, rank-local policy. Keys contain only normalized call metadata."""

    def __init__(self, settings: dict | None, overrides: dict | None) -> None:
        if settings is None:
            settings = {}
        if not isinstance(settings, Mapping) or any(
            key not in {*_ROOTS, "enabled"} or type(value) is not bool
            for key, value in settings.items()
        ):
            raise ValueError("Expected boolean critical_paths options")
        self.roots = {value for key, value in _ROOTS.items() if settings.get(key, True)}
        if not settings.get("enabled", True):
            self.roots.clear()
        self.overrides: dict[str, str] = {}
        if overrides is not None:
            if not isinstance(overrides, Mapping):
                raise ValueError("Expected profiling overrides mapping")
            for name, options in overrides.items():
                if (not isinstance(name, str) or name.partition(".")[0] not in
                        {*_SELECTORS.values(), "stages"} or not name.partition(".")[2]
                        or not isinstance(options, Mapping) or set(options) != {"mode"}
                        or options["mode"] not in ("direct", "continuous", "adaptive")):
                    raise ValueError(f"Invalid profiling override {name!r}")
                self.overrides[name] = options["mode"]
        self.pinned: set[tuple] = set()
        self.learned: set[tuple] = set()
        self.regions: set[tuple] = set()
        self.watch: dict[tuple, tuple[int, int, tuple]] = {}
        self.rng = Random(2)
        self.step = 0
        self.evidence: Counter[str] = Counter()
        self.traced = self.visits = self.overflow = 0

    def override(self, kind: str, name: str, stage: str | None) -> str | None:
        """A named stage takes precedence over the enclosing component."""
        if not self.overrides:
            return None
        return self.overrides.get(f"stages.{stage}") or self.overrides.get(
            f"{_SELECTORS.get(kind)}.{name}"
        )

    def learn(self, step: Any, signature: tuple) -> None:
        """Walk observed dependencies once per distinct route and evidence pattern."""
        edges = step.graph["edges"]
        self.evidence.update(e["kind"] for e in edges)
        # Probe allocating transformations outside the critical set. A change
        # extends observation long enough to catch a recurring alternation.
        observed: dict[tuple, list] = {}
        for edge, deps in zip(signature[2], step.dependencies):
            for region in deps:
                if region not in self.pinned and region in self.regions:
                    observed.setdefault(region, []).append(edge[:4])
        for region, handoffs in observed.items():
            due, until, last = self.watch.get(region, (0, 0, ()))
            current = tuple(handoffs)
            if last and last != current:
                until = self.step + 16
            if self.step >= due:
                due = self.step + self.rng.randint(9, 17)
            self.watch[region] = due, until, current
        if not self.roots and not self.overrides:
            return
        if signature in self.learned:
            return
        if len(self.learned) < _LIMIT:
            self.learned.add(signature)
        incoming: dict[int, list[int]] = {}
        todo = []
        for i, edge in enumerate(edges):
            node = step.calls[edge["consumer"]]
            mode = self.override(node["type"], node["name"], node.get("stage"))
            if mode == "direct":
                continue
            incoming.setdefault(edge["consumer"], []).append(i)
            if (mode == "continuous" or node["type"] in self.roots or
                    ("metric_state" in self.roots and i in step.selected)):
                todo.append(i)

        visited = set()
        while todo:
            i = todo.pop()
            if i in visited:
                continue
            visited.add(i)
            edge = edges[i]
            node = step.calls[edge["consumer"]]
            mode = self.override(node["type"], node["name"], node.get("stage"))
            if mode != "adaptive":
                regions = step.dependencies[i]
                if not regions and (mode == "continuous" or edge["kind"] in
                                    ("unknown", "ambiguous", "inferred", "mutated")):
                    regions = (step.before[i],)
                for region in regions:
                    if region is None or region in self.pinned:
                        continue
                    if len(self.pinned) < _LIMIT:
                        self.pinned.add(region)
                        self.watch.pop(region, None)
                    else:
                        self.overflow += 1
            todo.extend(incoming.get(edge["producer"], ()))

    def summary(self) -> dict:
        return {
            "evidence": dict(self.evidence), "regions": len(self.regions),
            "continuous": len(self.pinned), "visits": self.visits,
            "adaptive": len(self.watch),
            "traced": self.traced, "overflow": self.overflow,
        }
