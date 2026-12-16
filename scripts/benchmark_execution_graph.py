"""P06. Replay hand-labelled CPU tensor handoffs without a training job."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import traceback
import tracemalloc
from typing import Any
from uuid import uuid4
import weakref

import torch

from dl_core.execution import ExecutionContext, execution_scope
from dl_core.profiling import Profiler, observe_inputs, observe_outputs, trace_step

MODES = ["disabled", "route", "direct", "adaptive", "detailed"]


def handoff(x: torch.Tensor, i: int, refs: list) -> float:
    """Repeat the same calls, changing direct and derived producers independently."""
    values = []
    for index in range(2):
        with execution_scope(component_type="model", component_name="shared"):
            value = x @ x + index
            values.append(value)
            refs.append(weakref.ref(value))
            observe_outputs({"features": value})
    with execution_scope(component_type="model", component_name="aliases"):
        alias = x.clone()
        modified = x.clone()
        observe_outputs({"a": alias, "b": alias, "mutable": modified})
    modified.add_(1)
    inputs = {
        "direct": values[i // 4 % 2],
        "view": values[i // 3 % 2][1:].detach(),
        "combined": torch.cat(values) + 1,
        "mutation": modified,
        "ambiguous": alias,
    }
    with execution_scope(component_type="criterion", component_name="read"):
        observe_inputs(inputs)
        return sum(value.sum().item() for value in inputs.values())


def replay(mode: str, x: torch.Tensor, count: int, directory: Path) -> dict[str, Any]:
    """Time the step loop separately from setup, report writing and scoring."""
    before = perf_counter_ns()
    refs = []
    settings = Profiler(directory, mode=mode, max_steps=count) if mode != "disabled" else nullcontext()
    with settings as profile:
        ctx = ExecutionContext(phase="train", sink=profile.record if profile else None)
        checksum = 0.0
        start = perf_counter_ns()
        for i in range(count):
            with execution_scope(ctx, component_type="trainer"), trace_step({}):
                checksum += handoff(x, i, refs)
        end = perf_counter_ns()
    drained = perf_counter_ns()
    row = {
        "setup_ns": start - before, "step_ns": (end - start) / count,
        "drain_ns": drained - end, "checksum": checksum,
        "retained_tensors": sum(ref() is not None for ref in refs),
    }
    if profile is None:
        return row

    true = false = unknown = ambiguous = 0
    detected = []
    for i, step in enumerate(profile.steps):
        positions = {n["invocation"]: j for j, n in enumerate(step["nodes"])}
        expected = {
            ("direct", 1 + i // 4 % 2), ("view", 1 + i // 3 % 2),
            ("combined", 1), ("combined", 2), ("mutation", 3),
        }
        observed = set()
        for edge in step["edges"]:
            if edge["kind"] == "unknown":
                unknown += 1
            elif edge["kind"] == "ambiguous":
                ambiguous += 1
            else:
                observed.add((edge["input"], positions[edge["producer"]]))
        true += len(observed & expected)
        false += len(observed - expected)
        detected.append(observed & expected)
    delays = []
    for name, period in (("direct", 4), ("view", 3)):
        for change in range(period, count, period):
            window = detected[change:change + period]
            delays.append(next((j for j, edges in enumerate(window)
                                if (name, 1 + change // period % 2) in edges), None))
    row.update(
        true_edges=true, false_edges=false, missed_edges=5 * count - true,
        ambiguous_candidates=ambiguous, unknowns=unknown,
        missed_changes=delays.count(None), detection_delay_steps=delays,
        graph_bytes=(directory / "execution_graph.json").stat().st_size,
        extended_steps=profile.detailed["train"],
    )
    if false or row["retained_tensors"] or (mode == "detailed" and true != count * 5):
        raise AssertionError(row)
    return row


def main() -> None:
    """Print raw rotated repeats, overhead versus disabled and separate memory probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if args.steps < 8 or args.repeats < 5:
        parser.error("use at least eight steps and five repeats")
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(args.seed)
    report = {
        "run_id": str(uuid4()), "command": sys.argv, "config": vars(args),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                   text=True).stdout.strip(),
        "torch": torch.__version__, "python": platform.python_version(),
        "device": "cpu", "platform": platform.platform(), "threads": torch.get_num_threads(),
        "world_size": 1, "workers": 0, "precision": "float32", "backend": "eager",
        "generator": "torch.randn", "fixtures": {}, "error_count": 0,
    }
    try:
        with TemporaryDirectory() as root:
            directory = Path(root)
            report["temporary_storage_free_bytes"] = shutil.disk_usage(directory).free
            for width in (8, 512):
                x = torch.randn(width, width, generator=generator)
                rows = {mode: [] for mode in MODES}
                summary = {}
                report["fixtures"][width] = {"repeats": rows, "summary": summary}
                for mode in MODES:
                    warmup = replay(mode, x, 8, directory)
                    tracemalloc.start()
                    replay(mode, x, args.steps, directory)
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    summary[mode] = {"warmup_step_ns": warmup["step_ns"], "python_peak_bytes": peak}
                for i in range(args.repeats):
                    offset = i % len(MODES)
                    for mode in MODES[offset:] + MODES[:offset]:
                        rows[mode].append(replay(mode, x, args.steps, directory))
                for mode, repeats in rows.items():
                    for row, base in zip(repeats, rows["disabled"]):
                        if row["checksum"] != base["checksum"]:
                            raise AssertionError(f"{mode} changed the checksum")
                        row["overhead_percent"] = 100 * (row["step_ns"] / base["step_ns"] - 1)
                    times = [row["step_ns"] for row in repeats]
                    summary[mode].update(
                        median_step_ns=median(times), range_ns=[min(times), max(times)],
                        median_overhead_percent=median(row["overhead_percent"] for row in repeats),
                    )
    except Exception:
        report.update(error_count=1, failure=traceback.format_exc())
        raise
    finally:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
