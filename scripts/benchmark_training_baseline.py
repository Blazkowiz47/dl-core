"""Offline CPU fixtures for P01 context overhead and P07 update equivalence."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
import hashlib
import inspect
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
import traceback
import tracemalloc
from typing import Any
from uuid import uuid4

import psutil
import torch

from dl_core.accelerators.cpu import CPUAccelerator


SEED = 1729
LR = 0.25
MODES = {"plain": 0, "inactive": 1, "nested": 8, "logging": 8}


def batches(seed: int, alternating: bool, wide: bool) -> torch.Tensor:
    """Generate fixed-size batches without touching process RNG state."""
    size, width = (32, 4096) if wide else (4, 1)
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        -8, 9, (40 if alternating else 10, size, width),
        generator=generator, dtype=torch.float64,
    ) / 8


def reference(
    data: torch.Tensor, alternating: bool, drop: bool = False
) -> tuple[list[tuple[int, str, float]], dict[str, torch.Tensor]]:
    """Solve each complete effective batch directly, without autograd or SGD."""
    name = "discriminator" if alternating else "main"
    weights = {name: torch.zeros_like(data[0, 0])}
    updates = []
    for start in range(0, len(data), 4):
        window = data[start : start + 4]
        if len(window) < 4 and drop:
            break
        weights[name] = (1 - LR) * weights[name] + LR * window.mean((0, 1))
        updates.append((start + len(window), name, weights[name][0].item()))
    if alternating:
        # The two generator targets are the negatives of batches 20 and 40.
        weights["generator"] = -LR * data[[19, 39]].mean((0, 1))
        updates.append((40, "generator", weights["generator"][0].item()))
    return updates, weights


def run_fixture(
    data: torch.Tensor, alternating: bool, mode: str = "plain", drop: bool = False
) -> dict[str, Any]:
    """Replay the legacy CPU path, isolating each owner's accumulation counter."""
    start = perf_counter_ns()
    primary = "discriminator" if alternating else "main"
    owners = {primary: 4}
    if alternating:
        owners["generator"] = 2
    models, optimizers, accelerators = {}, {}, {}
    for name, window in owners.items():
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(torch.zeros_like(data[0, 0]))
        models[name] = model
        optimizers[name] = torch.optim.SGD(model.parameters(), lr=LR)
        accelerators[name] = CPUAccelerator({"gradient_accumulation_steps": window})

    events: list[tuple[str, str | None, int]] = []

    def log(event: str, ctx: Any, error: BaseException | None) -> None:
        events.append((event, ctx.component_name, ctx.invocation))

    depth = MODES[mode]
    context = nullcontext()
    if depth:
        from dl_core.execution import ExecutionContext, execution_scope

        context = execution_scope(
            ExecutionContext(phase="train", sink=log if mode == "logging" else None)
        )
    losses, updates = [], []
    successes = 0
    with context:
        ready = perf_counter_ns()
        for step, batch in enumerate(data, start=1):
            with ExitStack() if depth else nullcontext() as stack:
                for index in range(depth):
                    stack.enter_context(
                        execution_scope(component_type="model", component_name=str(index))
                    )
                for name, model in models.items():
                    target = batch if name == primary else -batch
                    loss = (model.weight - target).square().sum(dim=1).mean() / 2
                    losses.append(loss.item())
                    accelerator = accelerators[name]
                    accelerator.backward(loss, model)
                    stepped = accelerator.optimizer_step(
                        optimizers[name], model, finalize=step == len(data) and not drop
                    )
                    if stepped:
                        updates.append((step, name, model.weight[0].item()))
                    if name == primary:
                        successes += int(stepped)
                        if not stepped or successes % 5:
                            break
        done = perf_counter_ns()
    for optimizer in optimizers.values():
        optimizer.zero_grad()
    drained = perf_counter_ns()
    return {
        "updates": updates,
        "losses": losses,
        "weights": {name: model.weight.detach() for name, model in models.items()},
        "events": len(events),
        "setup_ns": ready - start,
        "step_ns": (done - ready) / len(data),
        "steps_per_second": len(data) * 1e9 / (done - ready),
        "drain_ns": drained - done,
    }


def check_reference(
    result: dict[str, Any], expected: tuple[list, dict[str, torch.Tensor]]
) -> dict[str, Any]:
    """Require exact decisions and values for these small dyadic CPU fixtures."""
    updates, weights = expected
    if result["updates"] != updates or result["weights"].keys() != weights.keys():
        raise AssertionError(f"Unexpected update trace: {result['updates']!r}")
    errors = {}
    for name, target in weights.items():
        observed = result["weights"][name]
        delta = (observed - target).abs()
        errors[name] = {
            "max_absolute": delta.max().item(),
            "max_relative": (delta / target.abs().clamp_min(1e-300)).max().item(),
            "bitwise": torch.equal(observed.view(torch.int64), target.view(torch.int64)),
        }
        if torch.count_nonzero(delta):
            raise AssertionError(f"{name} parameter mismatch: {errors[name]}")
    return errors


def benchmark(
    data: torch.Tensor, alternating: bool, modes: list[str], repeats: int
) -> dict[str, Any]:
    """Rotate strategies and measure Python memory separately from wall time."""
    expected = reference(data, alternating)
    rows = {mode: [] for mode in modes}
    warmup, allocation = {}, {}
    losses = None
    for mode in modes:
        start = perf_counter_ns()
        result = run_fixture(data, alternating, mode)
        warmup[mode] = perf_counter_ns() - start
        check_reference(result, expected)
        if mode == "plain":
            losses = result["losses"]
        tracemalloc.start()
        try:
            probe = run_fixture(data, alternating, mode)
            retained, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        allocation[mode] = {"retained_bytes_per_step": retained / len(data), "peak_bytes": peak}
        del probe

    for repeat in range(repeats):
        offset = repeat % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            result = run_fixture(data, alternating, mode)
            errors = check_reference(result, expected)
            if result.pop("losses") != losses:
                raise AssertionError(f"{mode} changed outputs at repeat {repeat}")
            result.pop("weights")
            result.pop("updates")
            rows[mode].append({**result, "errors": errors})

    summary = {}
    for mode, observations in rows.items():
        times = [row["step_ns"] for row in observations]
        for row, plain in zip(observations, rows["plain"]):
            row["overhead_percent"] = 100 * (row["step_ns"] / plain["step_ns"] - 1)
        summary[mode] = {
            "median_step_ns": median(times),
            "range_ns": [min(times), max(times)],
            "median_overhead_percent": median(row["overhead_percent"] for row in observations),
        }
    return {
        "shape": list(data.shape),
        "input_sha256": hashlib.sha256(data.numpy().tobytes()).hexdigest(),
        "updates": expected[0],
        "losses": losses,
        "warmup_ns": warmup,
        "python_memory": allocation,
        "summary": summary,
        "repeats": rows,
    }


def main() -> None:
    """Emit a self-contained JSON result, including failures, to standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--plain-only", action="store_true", help="Replay on pre-context code")
    args = parser.parse_args()
    if args.repeats < 5:
        parser.error("provide at least five repeats")
    torch.set_num_threads(1)
    modes = ["plain"] if args.plain_only else list(MODES)
    paths = [
        Path(__file__),
        Path(inspect.getfile(CPUAccelerator)),
        Path(inspect.getfile(CPUAccelerator.optimizer_step)),
    ]
    if not args.plain_only:
        from dl_core.execution import ExecutionContext

        paths.append(Path(inspect.getfile(ExecutionContext)))
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    report: dict[str, Any] = {
        "run_id": str(uuid4()),
        "command": sys.argv,
        "config": vars(args),
        "git_head": subprocess.run(
            ["git", "rev-parse", "HEAD"], text=True, capture_output=True
        ).stdout.strip() or None,
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "platform": platform.platform(),
        "cpu": cpu,
        "cpu_count": psutil.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "workers": 0,
        "world_size": 1,
        "device": "cpu",
        "backend": "CPUAccelerator",
        "precision": "float64",
        "storage": "memory",
        "available_bytes": psutil.virtual_memory().available,
        "generator": "torch.randint(-8,9)/8",
        "lr": LR,
        "optimizer": "SGD",
        "accumulation": {"main": 4, "discriminator": 4, "generator": 2},
        "fixtures": {},
        "error_count": 0,
    }
    try:
        for size in ("tiny", "wide"):
            for name in ("ordinary", "alternating"):
                alternating = name == "alternating"
                data = batches(args.seed, alternating, size == "wide")
                report["fixtures"][f"{size}_{name}"] = benchmark(
                    data, alternating, modes, args.repeats
                )
    except Exception:
        report["error_count"] = 1
        report["failure"] = traceback.format_exc()
        raise
    finally:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
