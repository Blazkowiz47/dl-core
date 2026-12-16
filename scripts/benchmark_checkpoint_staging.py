"""P12 single-rank staging probe with deterministic synthetic state mutations.

Run with --device cuda --widths 1024 2048 for the two design sizes. No model,
training job or distributed process group is created. Transfer controls omit
storage. All store trials use the same commit point after 48 further updates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter
from typing import Any
from uuid import uuid4

import psutil
import torch

from dl_core.recovery.staging import CheckpointWriter
from dl_core.recovery.store import RecoveryStore


def advance(state: dict[str, Any], batch: torch.Tensor, steps: int) -> None:
    """Mutate two sets of moments, pending gradients and counters in place."""
    for _ in range(steps):
        state["iteration"] += 1
        for index, (period, window) in enumerate(((1, 4), (2, 3))):
            if state["iteration"] % period:
                continue
            key = f"gradient{index}"
            delta = (batch.T @ batch).float()
            if state[key] is None:
                state[key] = delta
            else:
                state[key].add_(delta)
            state["pending"][index] += 1
            if state["pending"][index] == window:
                moment = state[f"moment{index}"].lerp_(state[key], 0.125)
                state[f"square{index}"].lerp_(state[key].square(), 0.0625)
                state[f"weight{index}"].add_(moment, alpha=-0.001)
                state["updates"][index] += 1
                state["pending"][index] = 0
                state[key] = None


def copy_state(state: dict[str, Any], device: str) -> dict[str, Any]:
    """Copy a flat fixture to the requested device without sharing metadata."""
    return {
        key: value.to(device, copy=True) if torch.is_tensor(value)
        else value.copy() if isinstance(value, list) else value
        for key, value in state.items()
    }


def check(actual: dict[str, Any], reference: dict[str, Any]) -> None:
    """Require identical metadata and tensor bytes, including signed zero."""
    assert actual.keys() == reference.keys()
    for key, value in reference.items():
        if torch.is_tensor(value):
            candidate = actual[key].cpu()
            assert candidate.shape == value.shape and candidate.dtype == value.dtype
            assert torch.equal(candidate.view(torch.uint8), value.view(torch.uint8)), key
        else:
            assert actual[key] == value, key


def transfers(state: dict[str, Any], reference: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare blocking, cloned and double-buffered D2H with a byte check."""
    sources = {key: value for key, value in state.items() if torch.is_tensor(value)}
    elements = sum(t.numel() for t in sources.values())
    start = perf_counter()
    host = copy_state(state, "cpu")
    submitted = perf_counter()
    check(host, reference)
    rows = [{
        "strategy": "cpu_copy", "host_bytes": elements * 4, "clone_bytes": 0,
        "submit_seconds": submitted - start, "transfer_and_check_seconds": perf_counter() - start,
    }]
    del host
    for buffers, capacity in ((1, elements), (2, 1024 * 1024 // 4)):
        start = perf_counter()
        pool = [torch.empty(capacity, pin_memory=True) for _ in range(buffers)]
        ready = perf_counter()
        clones = {key: tensor.clone() for key, tensor in sources.items()}
        submitted = perf_counter()
        pending: list[tuple[torch.cuda.Event, torch.Tensor, torch.Tensor]] = []
        index = 0
        for key, tensor in clones.items():
            for offset in range(0, tensor.numel(), capacity):
                if len(pending) == buffers and buffers > 1:
                    done, target, expected = pending.pop(0)
                    done.synchronize()
                    assert torch.equal(target.view(torch.uint8), expected.view(torch.uint8))
                chunk = tensor.flatten()[offset : offset + capacity]
                expected = reference[key].flatten()[offset : offset + capacity]
                target = pool[index % buffers] if buffers > 1 else pool[0][index:]
                target = target[:chunk.numel()]
                target.copy_(chunk, non_blocking=True)
                pending.append((torch.cuda.current_stream().record_event(), target, expected))
                index += 1 if buffers > 1 else chunk.numel()
        for done, target, expected in pending:
            done.synchronize()
            assert torch.equal(target.view(torch.uint8), expected.view(torch.uint8))
        rows.append({
            "strategy": "clone_pinned" if buffers == 1 else "clone_chunked",
            "buffers": buffers, "host_bytes": buffers * capacity * 4,
            "clone_bytes": elements * 4, "preallocate_seconds": ready - start,
            "submit_seconds": submitted - ready, "transfer_and_check_seconds": perf_counter() - ready,
        })
        del pool, pending, target, clones, chunk, tensor
    return rows


def trial(
    mode: str, args: argparse.Namespace, reference: dict[str, Any],
    final: dict[str, Any], batch: torch.Tensor,
) -> dict[str, Any]:
    """Compare local writes, pointer update and two cached reloads."""
    with tempfile.TemporaryDirectory(dir=args.directory) as folder:
        store = RecoveryStore(folder, run_id="p12", attempt_id="probe", config_fingerprint="v1")
        state = copy_state(reference, args.device)
        writer = CheckpointWriter(asynchronous=mode in ("protected", "preallocated"))
        row: dict[str, Any] = {"mode": mode}
        try:
            if mode == "preallocated":
                before = perf_counter()
                writer.submit(state, lambda _: None)
                writer.wait()
                row["preallocate_seconds"] = perf_counter() - before
            if batch.is_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            if mode != "disabled":
                generation = store.begin(state["iteration"])
                writer.submit(state, lambda snapshot: store.write(generation, snapshot, {}))
            submitted = perf_counter()
            advance(state, batch, 48)
            if batch.is_cuda:
                torch.cuda.synchronize()
            finished = perf_counter()
            row.update(pause_seconds=submitted - started, workload_seconds=finished - started)
            if mode != "disabled":
                receipt = writer.wait()
                store.commit(generation, receipt, committed_iteration=state["iteration"])
                committed = perf_counter()
                row.update(
                    **writer.metrics, commit_seconds=committed - started,
                    drain_seconds=committed - finished, steps_per_second=48 / (committed - started),
                    bytes=sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file()),
                )
            if batch.is_cuda:
                row.update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
        finally:
            writer.close()
        check(state, final)
        if mode != "disabled":
            for label in ("first", "warm"):
                loading = perf_counter()
                recovered, _, manifest = store.load_latest()
                row[f"{label}_reload_seconds"] = perf_counter() - loading
                assert manifest["iteration"] == reference["iteration"]
                check(recovered, reference)
            restored = copy_state(recovered, args.device)
            advance(restored, batch, 48)
            check(restored, final)
        return row


def main() -> None:
    """Emit rotated raw timings and matched overhead summaries as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--widths", type=int, nargs="+", default=[64])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--directory", default=tempfile.gettempdir())
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if min(*args.widths, args.repeats) < 1:
        parser.error("Widths and repeats must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    modes = ["disabled", "synchronous", "protected", "preallocated"]
    report = {
        "run_id": uuid4().hex, "argv": sys.argv, "config": vars(args),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "host": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "storage_free_bytes": shutil.disk_usage(args.directory).free, "results": [],
    }
    for width in args.widths:
        batch = torch.randn(64, width, device=args.device) / 8
        if batch.is_cuda:
            batch = batch.half()
        for capture in (12, 15):
            state = {
                "iteration": 0, "pending": [0, 0], "updates": [0, 0],
                "gradient0": None, "gradient1": None,
                **{f"{key}{i}": torch.zeros(width, width, device=args.device)
                   for key in ("weight", "moment", "square") for i in range(2)},
            }
            advance(state, batch, capture)
            reference = copy_state(state, "cpu")
            controls = []
            if batch.is_cuda:
                for _ in range(args.repeats):
                    controls.append(transfers(state, reference))
            advance(state, batch, 48)
            final = copy_state(state, "cpu")
            del state
            raw = {mode: [] for mode in modes}
            warmup = {mode: trial(mode, args, reference, final, batch) for mode in modes}
            for repeat in range(args.repeats):
                offset = repeat % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    raw[mode].append(trial(mode, args, reference, final, batch))
            summary = {}
            for mode, trials in raw.items():
                for row, baseline in zip(trials, raw["disabled"]):
                    row["overhead_percent"] = 100 * (
                        row["workload_seconds"] / baseline["workload_seconds"] - 1
                    )
                summary[mode] = {}
                for key in ("pause_seconds", "workload_seconds", "overhead_percent", "commit_seconds"):
                    values = [row[key] for row in trials if key in row]
                    if values:
                        summary[mode][key] = [min(values), median(values), max(values)]
            report["results"].append({
                "width": width, "capture": capture, "batch_dtype": str(batch.dtype),
                "transfer_only": controls, "warmup": warmup, "raw": raw,
                "min_median_max": summary,
            })
    report["final_rss_bytes"] = psutil.Process().memory_info().rss
    if sys.platform == "linux":
        import resource

        report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
