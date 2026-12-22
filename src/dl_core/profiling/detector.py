"""Bounded timing rules over batch summaries, usable without a running profiler."""

from __future__ import annotations

from collections import deque
from math import log2
from statistics import median_high
from typing import Any

_STARTUP = 3
_GROUPS = 16
_WINDOW = 64
# For normal noise, the gap between two medians of 16 batches has a standard error
# of about 0.66 median absolute deviations. Three deviations are about 4.5 errors.
_DRIFT_DEVIATIONS = 3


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
    first batches, or an isolated ``spike``. Drift must exceed both 20 percent and
    the group's usual noise. It compares 16 batches with the first 16, and also 96
    with the first 96 to find smaller lasting shifts in noise. After a repeated or
    drift alert, the phase stays quiet until its whole window has been replaced.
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
            "reference": 0, "noise": 0, "deviations": deque(maxlen=2), "drifted": False,
            "blocks": deque(maxlen=3), "baseline": 0, "lasting": False,
            "starts": deque(maxlen=12),  # First iteration of each block of eight.
        }

    wall = summary["wall_ns"]
    observed, reference, limit = wall, group["median"], group["limit"]
    judged = limit > 0
    kind = None
    if judged:
        # Integer totals stay exact while the window moves.
        window = phase["window"]
        if len(window) == _WINDOW:
            old, excess, _ = window.popleft()
            phase["total"] -= old
            phase["lost"] -= excess
            phase["slow"] -= excess > 0
        excess = wall - reference if wall > limit else 0
        window.append((wall, excess, summary["iteration"]))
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
    offset = group["count"] % 8
    if offset == 1:
        group["starts"].append(summary["iteration"])
    elif offset == 0:
        middle = group["median"] = median_high(times)
        deviation = median_high([abs(value - middle) for value in times])
        group["limit"] = max(1.5 * middle, middle + 6 * deviation)
        if group["count"] == 16:
            group["reference"], group["noise"] = middle, deviation
        elif group["count"] >= 32:
            recent = median_high(list(times)[-16:])
            # The deviation from two checks ago ends just before these 16 batches,
            # so a sudden shift cannot hide behind the spread that it causes.
            noise = max(group["noise"], group["deviations"][0])
            floor = max(1.2 * group["reference"],
                        group["reference"] + _DRIFT_DEVIATIONS * noise)
            if group["count"] % 32 == 0:
                # These medians share no batches, and one slow block cannot decide alone.
                # The gap between two middles of three has a standard error of about
                # 0.31 deviations, so one deviation is enough here.
                group["blocks"].append(middle)
                if group["count"] == 96:
                    group["baseline"] = median_high(group["blocks"])
                elif group["count"] > 96:
                    group["lasting"] = median_high(group["blocks"]) >= max(
                        1.2 * group["baseline"], group["baseline"] + noise)
            if not group["drifted"] and (recent >= floor or group["lasting"]):
                group["drifted"] = True
                if kind != "repeated":
                    kind, observed, reference = "drift", recent, group["reference"]
                    compared = 16
                    if recent < floor:
                        observed, reference = median_high(group["blocks"]), group["baseline"]
                        compared = 96
                    first = group["starts"][-(compared // 8)]
            elif recent < 1.1 * group["reference"] and not group["lasting"]:
                group["drifted"] = False
        group["deviations"].append(deviation)

    if not judged:
        return None
    if phase["quiet"]:
        phase["quiet"] -= 1
        return None
    if kind is None:
        return None
    if kind != "spike":
        phase["quiet"] = _WINDOW
    alert = {
        "kind": kind, "phase": name, "iteration": summary["iteration"],
        "batch": summary["batch"], "updates": summary["updates"], "size": key[2],
        "observed_ns": observed, "reference_ns": reference, "limit_ns": limit,
        "slow": phase["slow"], "eligible": len(phase["window"]),
        "lost": phase["lost"] / phase["total"],
    }
    # Similar batches can be many iterations apart, so a count cannot locate the evidence.
    if kind == "drift":
        alert.update(compared=compared, first_iteration=first)
    elif kind == "repeated":
        alert["first_iteration"] = phase["window"][0][2]
    return alert
