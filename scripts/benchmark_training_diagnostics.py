"""P01/P02/P06. Time ordinary CPU steps with the real recording and profiling sinks."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, nullcontext
import hashlib
import json
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import psutil
import torch

from benchmark_training_baseline import LR, SEED, batches, check_reference, reference
from dl_core.accelerators.cpu import CPUAccelerator
from dl_core.core import BaseCriterion, BaseModel, Trainer
from dl_core.diagnostics.recorder import read_events
from dl_core.diagnostics.session import Session
from dl_core.execution import ExecutionContext, execution_scope

MODES = ["unbound", "disabled", "recorder", "default"]
REPEATS = 8


class _Location(BaseModel):
    inputs = ["label"]
    outputs = ["prediction"]

    def compute_forward(self, batch_data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {"prediction": self.location.expand_as(batch_data["label"])}


class _SquaredError(BaseCriterion):
    inputs = ["prediction", "label"]
    outputs = ["loss"]

    def compute_loss(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        error = inputs["prediction"] - inputs["label"]
        return {"loss": error.square().sum(dim=1).mean() / 2}


def replay(
    data: torch.Tensor, mode: str, root: Path, expected: tuple[list, dict[str, torch.Tensor]]
) -> tuple[list[float], dict[str, Any]]:
    """Keep fixture assembly and verification out of the timed region."""
    trainer = Trainer({
        "runtime": {"output_dir": str(root)},
        "trainer": {"standard": {"iterations": len(data)}},
    })
    trainer.accelerator = CPUAccelerator({"gradient_accumulation_steps": 4})
    model = _Location({})
    model.location = torch.nn.Parameter(torch.zeros_like(data[0, 0]))
    model.instance_name = "main"
    objective = _SquaredError({})
    objective.instance_name = "squared_error"
    trainer.models["main"] = model
    trainer.criterions["squared_error"] = objective
    trainer.optimizers["main"] = torch.optim.SGD(model.parameters(), lr=LR)
    trainer._setup_optimization()
    trainer._logical_batch_size = data.size(1)
    ctx = ExecutionContext(run_id="synthetic", attempt_id="cpu", state=trainer.state)
    losses, updates = [], []
    with ExitStack() as stack:
        if mode == "unbound":
            # A benchmark-only control. Keep all the same contracts and arithmetic.
            for module in ("base_trainer", "base_model", "base_criterion", "optimization"):
                stack.enter_context(patch(
                    f"dl_core.core.{module}.execution_scope",
                    new=lambda *args, **kwargs: nullcontext(),
                ))
        start = perf_counter_ns()
        scope = nullcontext()
        if mode == "disabled":
            scope = execution_scope(ctx)
        elif mode in ("recorder", "default"):
            scope = Session(ctx, root, profile=mode == "default")
        with scope:
            ready = perf_counter_ns()
            for index, values in enumerate(data):
                output = trainer._step("train", {"label": values}, index)
                losses.append(output["loss"])
                trainer.state.iteration += 1
                if trainer.state.optimizer_steps["main"] > len(updates):
                    updates.append((index + 1, "main", model.location[0].item()))
            done = perf_counter_ns()
        closed = perf_counter_ns()

    errors = check_reference(
        {"updates": updates, "weights": {"main": model.location.detach()}}, expected
    )
    row = {
        "setup_ns": ready - start,
        "step_ns": (done - ready) / len(data),
        "steps_per_second": len(data) * 1e9 / (done - ready),
        "drain_ns": closed - done,
        "total_ns": closed - start,
        "parameter_error": errors["main"],
    }
    if mode in ("recorder", "default"):
        attempt = root / "diagnostics" / "attempt_cpu"
        rank = attempt / "ranks" / "rank_0"
        events = read_events(rank)
        counts = Counter(
            event["component_type"] for event in events
            if event["kind"] == "scope" and event["status"] == "begin" and event["component_type"]
        )
        if counts["trainer"] != len(data) or counts["optimizer"] != len(updates):
            raise AssertionError(f"Unexpected scope counts {counts}")
        row.update(
            events=len(events), scopes=dict(counts),
            critical=sum(bool(event.get("critical")) for event in events),
            gaps=sum(event["kind"] in ("gap", "corrupt") for event in events),
            bytes=sum(path.stat().st_size for path in attempt.rglob("*") if path.is_file()),
        )
        if mode == "default":
            graph = json.loads((rank / "execution_graph.json").read_text())["ranks"][0]
            row["extended_steps"] = graph["extended_steps"]["train"]
            row["edges"] = sum(len(step["edges"]) for step in graph["steps"])
    return losses, row


def main() -> None:
    """Report raw matched repeats with a fresh temporary attempt per strategy."""
    torch.set_num_threads(1)
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    source = Path(__file__).resolve().parents[1] / "src" / "dl_core"
    paths = [
        Path(__file__), Path(__file__).with_name("benchmark_training_baseline.py"),
        source / "core/base_trainer.py", source / "diagnostics/session.py",
        source / "diagnostics/recorder.py", source / "profiling/profiler.py",
        source / "profiling/lineage.py", source / "execution/context.py",
    ]
    report = {
        "run_id": str(uuid4()), "command": sys.argv,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "cpu": cpu,
        "logical_cpus": psutil.cpu_count(), "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(), "world_size": 1,
        "workers": 0, "device": "cpu", "precision": "float64", "seed": SEED,
        "generator": "P01 torch.randint(-8,9)/8, 40 batches, constant vector regression",
        "optimizer": "SGD", "lr": LR, "accumulation": 4, "repeats": REPEATS,
        "modes": {
            "unbound": "Same Trainer._step with component scope bindings replaced by nullcontext",
            "disabled": "Execution context only, diagnostics disabled",
            "recorder": "Session with profile=False",
            "default": "Session with recorder and default adaptive profiler",
        },
        "fixtures": {},
    }
    for wide in (False, True):
        data = batches(SEED, alternating=True, wide=wide)
        expected = reference(data, alternating=False)
        rows = {mode: [] for mode in MODES}
        warmup, summary = {}, {}
        for repeat in range(-1, REPEATS):
            offset = max(repeat, 0) % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                with TemporaryDirectory() as folder:
                    root = Path(folder)
                    if "storage" not in report:
                        mounts = [
                            m for m in psutil.disk_partitions(all=True)
                            if root.is_relative_to(m.mountpoint)
                        ]
                        report["storage"] = {
                            "path": str(root.parent), "free_bytes": shutil.disk_usage(root).free,
                            "filesystem": max(mounts, key=lambda m: len(m.mountpoint)).fstype
                            if mounts else "unknown",
                        }
                    losses, row = replay(data, mode, root, expected)
                if repeat == -1 and mode == "unbound":
                    control = losses
                if losses != control:
                    raise AssertionError(f"Loss mismatch in {mode} at repeat {repeat}")
                if repeat == -1:
                    warmup[mode] = row["total_ns"]
                else:
                    rows[mode].append(row)
        for mode, measurements in rows.items():
            times = [row["step_ns"] for row in measurements]
            summary[mode] = {
                "median_step_ns": median(times), "range_ns": [min(times), max(times)],
                "median_setup_ns": median(row["setup_ns"] for row in measurements),
                "median_drain_ns": median(row["drain_ns"] for row in measurements),
                "median_overhead_percent_vs_disabled": median(
                    100 * (row["step_ns"] / plain["step_ns"] - 1)
                    for row, plain in zip(measurements, rows["disabled"])
                ),
            }
        report["fixtures"]["wide" if wide else "tiny"] = {
            "shape": list(data.shape), "input_sha256": hashlib.sha256(data.numpy().tobytes()).hexdigest(),
            "losses": control, "updates": expected[0], "mismatches": 0,
            "warmup_ns": warmup, "summary": summary, "measurements": rows,
        }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
