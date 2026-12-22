"""Measure what anomaly detection adds to identical diagnostics, and check its alerts.

Each simulated batch works for a fixed time, so changes in CPU speed do not look
like overhead. Pairs of runs differ only in the anomalies setting and alternate
their order. Accuracy uses simulated durations with fixed seeds. Nothing is trained.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from math import comb, exp
from pathlib import Path
import platform
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

import torch

from dl_core.diagnostics.recorder import iter_events
from dl_core.diagnostics.report import compare_ranks
from dl_core.diagnostics.session import Session
from dl_core.execution import ExecutionContext, TrainingState, execution_scope
from dl_core.profiling import (
    begin_batch, end_batch, mark_batch, observe_batch, observe_inputs, observe_outputs, trace_step,
)
from dl_core.profiling.detector import check_batch, new_detector
from dl_core.profiling.profiler import _active

# Every pair measures its case against detection off, on the same simulated batches.
COMPARISONS: dict[str, dict[str, Any]] = {
    "noise": {
        "compares": "detection off with itself, equal batches",
        "detection": False, "slowed": False, "target": None,
    },
    "healthy": {
        "compares": "detection on with off, equal batches",
        "detection": True, "slowed": False, "target": 1.0,
    },
    "investigation": {
        "compares": "detection on with off, every 17th batch 6 times slower in both",
        "detection": True, "slowed": True, "target": 3.0,
    },
}
# Durations are relative to a normal batch, with 5 percent jitter unless stated.
SCENARIOS: dict[str, dict[str, Any]] = {
    "healthy": {"expected": None, "wall": lambda i: 1.0},
    "healthy_20_percent_jitter": {"expected": None, "wall": lambda i: 1.0, "jitter": 0.2},
    "accumulation": {
        "expected": None, "wall": lambda i: 2.5 if i % 8 == 7 else 1.0,
        "updates": lambda i: int(i % 8 == 7),
    },
    "alternating_optimizers": {
        "expected": None, "wall": lambda i: 1.0 + 0.8 * (i % 2), "updates": lambda i: 1 + i % 2,
    },
    "size_schedule": {
        "expected": None, "wall": lambda i: 2.0 ** (i // 100 % 3),
        "elements": lambda i: 1000 * 2 ** (i // 100 % 3),
    },
    "isolated": {
        "expected": "spike", "onset": 400, "until": 400,
        "wall": lambda i: 5.0 if i == 400 else 1.0,
    },
    "periodic": {
        "expected": "repeated", "onset": 408,
        "wall": lambda i: 4.0 if i >= 408 and i % 17 == 0 else 1.0,
    },
    "periodic_20_percent_jitter": {
        "expected": "repeated", "onset": 408, "jitter": 0.2,
        "wall": lambda i: 4.0 if i >= 408 and i % 17 == 0 else 1.0,
    },
    "drift": {"expected": "drift", "onset": 400, "wall": lambda i: 1.3 if i >= 400 else 1.0},
    # Usually too small for the 16 batch comparison, so this tests the longer one.
    "drift_20_percent_jitter": {
        "expected": "drift", "onset": 400, "jitter": 0.2,
        "wall": lambda i: 1.3 if i >= 400 else 1.0,
    },
}


def work(buffer: torch.Tensor, duration_ns: int) -> None:
    """Touch memory for a fixed time. On CUDA, submit a few kernels and stay on the host."""
    now = perf_counter_ns()
    deadline = now + duration_ns
    longest = calls = 0
    while deadline - now > 2 * longest and not (buffer.is_cuda and calls == 8):
        buffer.mul_(1.0)
        calls += 1
        after = perf_counter_ns()
        longest = max(longest, after - now)
        now = after
    while perf_counter_ns() < deadline:
        pass


def run_batches(
    buffer: torch.Tensor, state: TrainingState, step_ns: int, batches: int, slowed: bool,
) -> None:
    """Call the training loop's hooks in order, with a few ordinary component scopes."""
    batch = {"x": buffer}
    for index in range(batches):
        slow = slowed and index > 0 and index % 17 == 0
        summary = begin_batch("train", index, state)
        with execution_scope(component_type="data_wait", component_name="train"):
            pass
        with execution_scope(stage_name="prepare"):
            mark_batch()
            mark_batch("preprocess_ns")
            mark_batch("to_device_ns")
        observe_batch(batch, 1)
        with execution_scope(component_type="trainer", component_name="synthetic"), trace_step(batch):
            with execution_scope(component_type="model", component_name="main"):
                observe_inputs(batch)
                work(buffer, step_ns * (6 if slow else 1))
                features = buffer[:16].clone()
                observe_outputs({"features": features})
            scaled = features * 0.5
            with execution_scope(component_type="criterion", component_name="main"):
                observe_inputs({"features": scaled})
                observe_outputs({"loss": scaled.sum()})
            with execution_scope(component_type="optimizer", component_name="main"):
                state.optimizer_steps["main"] += 1
        state.iteration += 1
        end_batch(summary, state)


def trial(
    buffer: torch.Tensor, step_ns: int, batches: int, detection: bool, slowed: bool,
) -> dict[str, Any]:
    """Time one fresh session. Setup, final reports and file sizes stay outside the timing."""
    state = TrainingState(optimizer_steps={"main": 0})
    context = ExecutionContext(phase="train", state=state, run_id="synthetic")
    settings = {"anomalies": detection, "cuda": buffer.is_cuda}
    with TemporaryDirectory() as folder:
        with Session(context, Path(folder), profile=settings):
            profile = _active.get()
            gc.collect()
            start = perf_counter_ns()
            run_batches(buffer, state, step_ns, batches, slowed)
            elapsed = perf_counter_ns() - start
        rank = Path(folder) / "diagnostics/attempt_0/ranks/rank_0"
        return {
            "us": elapsed / batches / 1e3,
            # The preallocated ring has the same size in every run.
            "bytes": sum((rank / name).stat().st_size
                         for name in ("definitions.jsonl", "events.zlib")),
            "alerts": [alert["kind"] for alert in profile.alerts],
            "investigations": profile.incidents["opened"] if detection else 0,
        }


def interval(values: list[float]) -> list[float] | None:
    """Bound the median with at least 95 percent confidence, which needs six values."""
    ordered = sorted(values)
    count = len(ordered)
    low, tail = 0, 1 / 2**count
    if tail > 0.025:
        return None
    while low + 1 < count / 2:
        tail += comb(count, low + 1) / 2**count
        if tail > 0.025:
            break
        low += 1
    return [ordered[low], ordered[count - 1 - low]]


def judge(bounds: list[float] | None, target: float) -> str:
    """Decide only when the whole interval lies on one side of the target."""
    if bounds is None:
        return "unclear"
    return "met" if bounds[1] < target else "missed" if bounds[0] >= target else "unclear"


def measure(
    buffer: torch.Tensor, step_ms: float, batches: int, repeats: int,
) -> tuple[list[dict[str, Any]], dict[str, list]]:
    """Return summaries and the raw pairs for one step length."""
    step_ns = round(step_ms * 1e6)
    for detection in (False, True):
        trial(buffer, step_ns, batches, detection, True)  # Warm up imports and caches.
    pairs: dict[str, list] = {name: [] for name in COMPARISONS}
    for repeat in range(repeats):
        for name, case in COMPARISONS.items():
            arms = [False, case["detection"]]
            if repeat % 2:
                arms.reverse()
            pair = [trial(buffer, step_ns, batches, arm, case["slowed"]) for arm in arms]
            pairs[name].append(pair[::-1] if repeat % 2 else pair)

    rows = []
    for name, case in COMPARISONS.items():
        added = [test["us"] - base["us"] for base, test in pairs[name]]
        percent = [100 * (test["us"] / base["us"] - 1) for base, test in pairs[name]]
        opened = [test["investigations"] for _, test in pairs[name]]
        result = None
        if case["target"] is not None:
            result = judge(interval(percent), case["target"])
        if case["slowed"] and min(opened) == 0:
            result = "not exercised"  # At least one run never opened an investigation.
        rows.append({
            "step_ms": step_ms, "comparison": name, "compares": case["compares"],
            "pairs": repeats,
            # Costs are averages over every batch of a run, including the slow ones.
            "baseline_us": median(base["us"] for base, _ in pairs[name]),
            "added_us": {"median": median(added), "interval": interval(added)},
            "added_percent": {"median": median(percent), "interval": interval(percent)},
            "target_percent": case["target"], "result": result,
            "added_bytes": median(test["bytes"] - base["bytes"] for base, test in pairs[name]),
            "investigations": [min(opened), max(opened)],
            "alerts": dict(Counter(kind for _, test in pairs[name] for kind in test["alerts"])),
        })
    return rows, pairs


def accuracy(runs: int, batches: int = 1000) -> dict[str, dict[str, Any]]:
    """Score alerts against the injected slowdown. Investigations are not simulated."""
    result = {}
    for name, case in SCENARIOS.items():
        onset, until = case.get("onset", batches), case.get("until", batches)
        updates = case.get("updates", lambda i: 1)
        elements = case.get("elements", lambda i: 1000)
        kinds: Counter[str] = Counter()
        delays: list[int] = []
        correct = false = 0
        for seed in range(runs):
            rng, detector = Random(seed), new_detector()
            alerts = []
            for index in range(batches):
                wall = case["wall"](index) * exp(rng.gauss(0, case.get("jitter", 0.05)))
                alert = check_batch(detector, {
                    "phase": "train", "iteration": index, "batch": index,
                    "wall_ns": round(wall * 10**7), "elements": elements(index),
                    "updates": updates(index), "boundary": index == 0, "traced": False,
                })
                if alert is not None:
                    alerts.append((index, alert["kind"]))
            unexpected = sum(not onset <= index <= until for index, _ in alerts)
            found = [i - onset for i, kind in alerts if i >= onset and kind == case["expected"]]
            kinds.update(kind for _, kind in alerts)
            false += unexpected
            delays += found[:1]
            correct += not unexpected and bool(found) == (case["expected"] is not None)
        result[name] = {
            "expected": case["expected"], "runs": runs, "correct": correct,
            "false_alerts": false, "false_per_1000_batches": 1000 * false / (runs * batches),
            "median_delay_batches": median(delays) if delays else None, "alerts": dict(kinds),
        }
    return result


def evidence() -> dict[str, bool]:
    """Read an open investigation from disk, as after a process crash, then close it."""
    now = [0]
    state = TrainingState()
    context = ExecutionContext(phase="train", state=state)
    with TemporaryDirectory() as folder, patch(
        "dl_core.profiling.anomalies.monotonic_ns", lambda: now[0]
    ):
        rank = Path(folder) / "diagnostics/attempt_0/ranks/rank_0"
        with Session(context, Path(folder), profile={"anomalies": True}):
            for index in range(55):
                summary = begin_batch("train", index, state)
                with execution_scope(component_type="data_wait", component_name="train"):
                    pass
                observe_batch({"x": torch.ones(4)}, 4)
                now[0] += 10**7 * (3 if index and index % 17 == 0 else 1)
                end_batch(summary, state)
                state.iteration += 1
            live = compare_ranks({0: iter_events(rank)})
        final = compare_ranks({0: iter_events(rank)})
    stopped, closed = (report["anomalies"]["incidents"][-1] for report in (live, final))
    return {
        "crash_keeps_opening_evidence": (
            stopped["status"] == "interrupted" and stopped["before"]["recorded"] == 32
        ),
        # Routine events still queued in memory are lost and must be reported.
        "crash_reports_gaps": (
            live["ranks"]["0"]["gap_count"] > 0 and live["anomalies"]["uncertain_ranks"] == [0]
        ),
        "orderly_exit_closes_evidence": (
            closed["reason"] == "session" and closed["attempts"] == 3
            and final["ranks"]["0"]["gap_count"] == 0
        ),
    }


def main() -> None:
    """Print the summary as JSON, including every target or check that was not met."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-ms", type=float, nargs="*", default=[0.2, 10.0],
                        help="Work per batch. Pass no value to run only the accuracy checks.")
    parser.add_argument("--repeats", type=int, default=8,
                        help="Pairs per comparison. Steps below 1 ms use three times as many. "
                             "Fewer than six pairs cannot decide a target.")
    parser.add_argument("--batches", type=int, default=150)
    parser.add_argument("--runs", type=int, default=100, help="Seeds per accuracy scenario.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, help="Also save the summary with raw pairs.")
    args = parser.parse_args()
    if args.batches < 125:
        parser.error("--batches must be at least 125 to include periodic sampling")
    if args.repeats < 1 or args.runs < 1 or any(step < 0 for step in args.step_ms):
        parser.error("--repeats and --runs must be positive, and --step-ms cannot be negative")

    torch.set_num_threads(1)
    report: dict[str, Any] = {
        "platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(), "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "batches": args.batches, "cost": [], "accuracy": accuracy(args.runs),
        "evidence": evidence(),
    }
    raw = {}
    if args.step_ms:
        buffer = torch.ones(2**18, device=args.device)  # 1 MiB
        for step_ms in args.step_ms:
            repeats = args.repeats * (3 if step_ms < 1 else 1)
            rows, raw[str(step_ms)] = measure(buffer, step_ms, args.batches, repeats)
            report["cost"] += rows
    report["misses"] = [
        *(f"{row['comparison']} cost at {row['step_ms']} ms: {row['result']}"
          for row in report["cost"] if row["result"] not in (None, "met")),
        *(f"{name}: {row['correct']} of {row['runs']} runs correct"
          for name, row in report["accuracy"].items() if row["correct"] < row["runs"]),
        *(f"{name}: failed" for name, passed in report["evidence"].items() if not passed),
    ]
    print(json.dumps(report, indent=2))
    if args.output is not None:
        args.output.write_text(json.dumps({**report, "raw": raw}))


if __name__ == "__main__":
    main()
