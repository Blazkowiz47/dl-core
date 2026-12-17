"""Compare tracer policies on mixed eager work with one short-lived critical switch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Any

import torch

from dl_core.diagnostics.session import Session
from dl_core.execution import ExecutionContext, TrainingState, execution_scope
from dl_core.profiling import observe_inputs, observe_outputs, trace_step
from dl_core.profiling.profiler import _active


def replay(mode: str, x: torch.Tensor, count: int) -> dict[str, Any]:
    """Route the same pair of repeated calls to a loss and unrelated diagnostics."""
    state = TrainingState()
    ctx = ExecutionContext(phase="train", state=state, run_id="mixed")
    outputs = []
    with TemporaryDirectory() as root:
        if mode == "off":
            context = execution_scope(ctx)
        else:
            options = False if mode == "recorder" else {"mode": mode, "max_steps": count}
            context = Session(ctx, Path(root), profile=options)
        with context:
            profiler = _active.get()
            if x.is_cuda:
                torch.cuda.synchronize()
            start = perf_counter_ns()
            for i in range(count):
                state.iteration = i
                with execution_scope(component_type="trainer", component_name="mixed"), trace_step({}):
                    values = []
                    for index in range(2):
                        with execution_scope(component_type="model", component_name="shared"):
                            value = x + index
                            values.append(value)
                            observe_outputs({"features": value})
                    selected = values[int(i == count // 2)].clone() + 0.25
                    with execution_scope(component_type="criterion", component_name="distance"):
                        observe_inputs({"prediction": selected})
                        loss = selected.mean()
                        observe_outputs({"loss": loss})
                    # Separate auxiliary computation with no downstream loss or state.
                    auxiliary = values[0]
                    for _ in range(8):
                        auxiliary = (auxiliary * 0.5 + 0.1).relu()
                    with execution_scope(component_type="callback", component_name="preview"):
                        observe_inputs({"preview": auxiliary})
                        outputs.append(loss + auxiliary.mean())
            if x.is_cuda:
                torch.cuda.synchronize()
            elapsed = perf_counter_ns() - start
        row = {"us": elapsed / count / 1e3, "outputs": torch.stack(outputs).cpu().tolist()}
        if profiler is not None:
            observed = []
            for step in profiler.steps:
                target = step["nodes"][1 + int(step["iteration"] == count // 2)]["invocation"]
                edges = [e for e in step["edges"] if e["input"] == "prediction"]
                if len(edges) != 1 or edges[0]["producer"] not in (None, target):
                    raise AssertionError(edges)
                observed.append(edges[0]["producer"] == target)
            row.update(confirmed=sum(observed), switch=observed[count // 2])
            if hasattr(profiler, "policy"):
                row["tracking"] = profiler.policy.summary()
        return row


def main() -> None:
    """Emit paired timings and accuracy. Use the same script against a baseline checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    x = torch.randn(32, 32, device=args.device)
    modes = ["off", "recorder", "adaptive", "detailed"]
    rows = {mode: [] for mode in modes}
    for mode in modes:
        replay(mode, x, 8)
    for repeat in range(args.repeats):
        shift = repeat % len(modes)
        expected = None
        for mode in modes[shift:] + modes[:shift]:
            row = replay(mode, x, 120)
            values = row.pop("outputs")
            if expected is not None and values != expected:
                raise AssertionError("Instrumentation changed the computation")
            expected = values
            rows[mode].append(row)
    summary = {}
    for mode, trials in rows.items():
        summary[mode] = {
            "us": median(r["us"] for r in trials),
            "overhead": median(100 * (r["us"] / off["us"] - 1)
                               for r, off in zip(trials, rows["off"])),
            "switches_detected": sum(r["switch"] for r in trials) if "switch" in trials[0] else None,
        }
    print(json.dumps(dict(summary=summary, raw=rows), indent=2))


if __name__ == "__main__":
    main()
