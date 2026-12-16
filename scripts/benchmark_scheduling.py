"""P08 CPU timing for collecting and completing schedules without callback bodies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter_ns
import traceback
from uuid import uuid4

from dl_core.execution import Schedule, ScheduleManager, TrainingState, scheduling


STEPS, WARMUP, REPEATS = 5000, 200, 5
CASES = {"disabled": ("iterations", 0)}
for unit in ("iterations", "epochs"):
    for size in (1, 10, 100):
        CASES[f"{unit}_{size}"] = (unit, size)


def replay(unit: str, count: int, steps: int) -> dict[str, int | float]:
    """Advance only iterations. An empty manager supplies the disabled baseline."""
    start = perf_counter_ns()
    state = TrainingState()
    manager = ScheduleManager()
    for index in range(count):
        manager.register(f"callback:{index}", Schedule(1, unit))
    events = 0
    ready = perf_counter_ns()
    for iteration in range(1, steps + 1):
        state.iteration = iteration
        due = manager.collect(state)
        for name in due:
            manager.complete(name)
        events += len(due)
    elapsed = perf_counter_ns() - ready
    expected = count * steps if unit == "iterations" else 0
    if events != expected or manager.pending:
        raise AssertionError(f"{unit}: expected {expected}, got {events}, pending {manager.pending}")
    return {
        "setup_ns": ready - start, "elapsed_ns": elapsed, "step_ns": elapsed / steps,
        "expected": expected, "events": events,
    }


def main() -> None:
    """Write raw measurements and paired overheads to standard output."""
    rows = {case: [] for case in CASES}
    warmup, summary = {}, {}
    report = {
        "run_id": str(uuid4()),
        "command": "uv run --offline --no-sync python scripts/benchmark_scheduling.py",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "scheduling_sha256": hashlib.sha256(Path(scheduling.__file__).read_bytes()).hexdigest(),
        "platform": platform.platform(), "python": platform.python_version(),
        "device": "cpu", "threads": 1, "world_size": 1, "workers": 0,
        "generator": "Consecutive iterations from 1, epoch held at 0, no RNG or I/O",
        "baseline": "Empty ScheduleManager, same counter and dispatch loop",
        "steps": STEPS, "warmup_steps": WARMUP, "repeats": REPEATS,
        "warmup": warmup, "raw": rows, "summary": summary, "error_count": 0,
    }
    try:
        for case, config in CASES.items():
            warmup[case] = replay(*config, WARMUP)
        cases = list(CASES)
        for repeat in range(REPEATS):
            for position, case in enumerate(cases[repeat:] + cases[:repeat]):
                row = replay(*CASES[case], STEPS)
                rows[case].append({"repeat": repeat, "position": position, **row})
        for case, measurements in rows.items():
            for row, baseline in zip(measurements, rows["disabled"]):
                row["overhead_percent"] = 100 * (row["elapsed_ns"] / baseline["elapsed_ns"] - 1)
            times = [row["step_ns"] for row in measurements]
            summary[case] = {
                "median_step_ns": median(times), "range_ns": [min(times), max(times)],
                "median_overhead_percent": median(row["overhead_percent"] for row in measurements),
            }
    except Exception:
        report.update(error_count=1, failure=traceback.format_exc())
        raise
    finally:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
