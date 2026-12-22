"""Bounded timing rules over batch summaries, usable without a running profiler."""

from __future__ import annotations

from collections import deque
from math import log2
from statistics import median_high
from typing import Any

_STARTUP = 3
_GROUPS = 16
_WINDOW = 64


def new_detector() -> dict[str, Any]:
    """Return empty state for one rank and session."""
    return {"groups": {}, "phases": {}}


def batch_group(summary: dict[str, Any]) -> tuple[str, int | None, int | None]:
    """Identify comparable batches by phase, optimizer updates and input size."""
    # Quarter-octave buckets separate size changes of about 20 percent.
    elements = summary["elements"]
    size = round(4 * log2(elements)) if elements else None
    return summary["phase"], summary["updates"], size


def check_batch(detector: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any] | None:
    """Judge a batch against earlier similar batches, then add it to their history.

    Return at most one alert: ``repeated`` slow batches, ``drift`` from the group's
    first batches, or an isolated ``spike``. After a repeated or drift alert, the
    phase stays quiet until its whole window has been replaced.
    """
    name = summary["phase"]
    phase = detector["phases"].get(name)
    if phase is None:
        phase = detector["phases"][name] = {
            "seen": 0, "quiet": 0, "window": deque(), "total": 0, "lost": 0, "slow": 0,
        }
    phase["seen"] += 1
    if (phase["seen"] <= _STARTUP or summary["traced"] or summary["boundary"]
            or summary.get("armed")):
        return None

    key = batch_group(summary)
    group = detector["groups"].get(key)
    if group is None:
        if len(detector["groups"]) == _GROUPS:
            return None
        group = detector["groups"][key] = {
            "times": deque(maxlen=32), "count": 0, "median": 0, "limit": 0,
            "reference": 0, "drifted": False,
        }

    wall = summary["wall_ns"]
    observed, reference, limit = wall, group["median"], group["limit"]
    judged = limit > 0
    kind = None
    if judged:
        # Integer totals stay exact while the window moves.
        window = phase["window"]
        if len(window) == _WINDOW:
            old, excess = window.popleft()
            phase["total"] -= old
            phase["lost"] -= excess
            phase["slow"] -= excess > 0
        excess = wall - reference if wall > limit else 0
        window.append((wall, excess))
        phase["total"] += wall
        phase["lost"] += excess
        phase["slow"] += excess > 0
        if excess and phase["slow"] >= 3 and phase["lost"] >= 0.05 * phase["total"]:
            kind = "repeated"
        elif excess and wall >= 3 * reference:
            kind = "spike"

    times = group["times"]
    times.append(wall)
    group["count"] += 1
    if group["count"] % 8 == 0:
        middle = group["median"] = median_high(times)
        deviation = median_high([abs(value - middle) for value in times])
        group["limit"] = max(1.5 * middle, middle + 6 * deviation)
        if group["count"] == 16:
            group["reference"] = middle
        elif group["count"] >= 32:
            recent = median_high(list(times)[-16:])
            if recent >= 1.2 * group["reference"] and not group["drifted"]:
                group["drifted"] = True
                if kind != "repeated":
                    kind, observed, reference = "drift", recent, group["reference"]
            elif recent < 1.1 * group["reference"]:
                group["drifted"] = False

    if not judged:
        return None
    if phase["quiet"]:
        phase["quiet"] -= 1
        return None
    if kind is None:
        return None
    if kind != "spike":
        phase["quiet"] = _WINDOW
    return {
        "kind": kind, "phase": name, "iteration": summary["iteration"],
        "batch": summary["batch"], "updates": summary["updates"], "size": key[2],
        "observed_ns": observed, "reference_ns": reference, "limit_ns": limit,
        "slow": phase["slow"], "eligible": len(phase["window"]),
        "lost": phase["lost"] / phase["total"],
    }
