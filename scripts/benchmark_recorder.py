"""P02 single-rank producer cost and local storage under configurable pressure."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import random
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns, sleep
from typing import Any
from uuid import uuid4

import psutil

from dl_core.diagnostics import Recorder, read_events


def measure(mode: str, args: argparse.Namespace, steps: int) -> dict[str, Any]:
    """Replay 26 events per iteration, including four critical entries."""
    rng = random.Random(args.seed)
    rows = [
        {
            "kind": "scope",
            "phase": "train",
            "component_name": f"component_{i // 2}",
            "status": "begin" if i % 2 == 0 else "end",
            "iteration": 0,
        }
        for i in range(26)
    ]

    class FixtureRecorder(Recorder):
        def _write(self) -> None:
            if args.stall_ms and mode != "ring":
                sleep(args.stall_ms / 1000)
            super()._write()

        def _submit(self, *, block: bool) -> None:
            if mode == "ring":
                # Include the normal producer's metadata capture but never
                # queue, compress or write history for this control.
                self._pending.clear()
                self._templates.clear()
            else:
                super()._submit(block=block)

    with tempfile.TemporaryDirectory(dir=args.directory) as tmp:
        directory = Path(tmp)
        setup = perf_counter_ns()
        writer = None
        if mode != "disabled":
            writer = FixtureRecorder(
                directory,
                ring_size=args.ring_size,
                block_size=args.block_size,
                queue_size=args.queue_size,
                policy=args.policy,
            )
        ready = perf_counter_ns()
        latencies = []
        for step in range(steps):
            start = perf_counter_ns()
            for i, row in enumerate(rows):
                row["iteration"] = step
                if args.random_bytes:
                    row["payload"] = rng.randbytes(args.random_bytes).hex()
                critical = i % 8 == 0
                if writer and (mode != "ring" or critical):
                    writer.record(row, critical=critical and mode != "history")
            latencies.append(perf_counter_ns() - start)
            if args.pause_us:
                sleep(args.pause_us / 1e6)
        produced = perf_counter_ns()
        if writer:
            writer.close()
        drained = perf_counter_ns()
        events = read_events(directory) if writer else []
        recovered = perf_counter_ns()
        disk = {file.name: file.stat().st_size for file in directory.iterdir()}
        gaps = [(e["seq"], e["end_seq"], e["reason"]) for e in events if e["kind"] == "gap"]
        intact = [e["seq"] for e in events if e["kind"] == "scope"]
        issued = steps * {"disabled": 0, "history": 26, "ring": 4, "hybrid": 26}[mode]
        missing = sum(last - first + 1 for first, last, _ in gaps)
        if (
            len(intact) + missing != issued
            or len(events) != len(intact) + len(gaps)
            or intact != sorted(set(intact))
            or (mode == "ring" and len(intact) != min(issued, args.ring_size))
            or (mode in ("history", "hybrid") and missing > writer.dropped)
        ):
            raise AssertionError(
                f"Unexpected {mode} coverage: {len(intact)=}, {missing=}, {issued=}"
            )
        return {
            "setup_ns": ready - setup,
            "producer_ns_per_step": sum(latencies) / steps,
            "p99_ns_per_step": sorted(latencies)[int(steps * 0.99)],
            "steps_per_second": steps * 1e9 / (produced - ready),
            "drain_ns": drained - produced,
            "recovery_ns": recovered - drained,
            "issued": issued,
            "overwritten": max(0, writer.critical_count - args.ring_size) if writer else 0,
            "history_dropped": writer.dropped if writer else 0,
            "lost_after_merge": missing,
            "corrupt": sum(row["kind"] == "corrupt" for row in events),
            "gaps": gaps,
            "queue_high_water": writer.queue_high_water if writer else 0,
            "compression_ratio": writer.history_bytes / disk["events.zlib"]
            if disk.get("events.zlib")
            else None,
            "bytes": disk,
        }


def main() -> None:
    """Emit raw rotated trials and summary statistics as one JSON document."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--ring-size", type=int, default=16_384)
    parser.add_argument("--block-size", type=int, default=16_384)
    parser.add_argument("--queue-size", type=int, default=8)
    parser.add_argument("--policy", choices=["adaptive", "blocking"], default="adaptive")
    parser.add_argument("--directory", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--random-bytes", type=int, default=0, help="Random bytes per event")
    parser.add_argument("--stall-ms", type=int, default=0, help="Initial writer stall in ms")
    parser.add_argument("--pause-us", type=int, default=0, help="Pause between iterations")
    args = parser.parse_args()
    if (
        args.steps < 1
        or args.repeats < 1
        or min(args.stall_ms, args.pause_us, args.random_bytes) < 0
    ):
        parser.error("Steps and repeats must be positive and delays and random bytes nonnegative")
    modes = ["disabled", "history", "ring", "hybrid"]
    warmup = {mode: measure(mode, args, min(100, args.steps)) for mode in modes}
    raw: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    for repeat in range(args.repeats):
        index = repeat % len(modes)
        for mode in modes[index:] + modes[:index]:
            raw[mode].append(measure(mode, args, args.steps))
    baseline = median(row["producer_ns_per_step"] for row in raw["disabled"])
    summary = {}
    for mode, trials in raw.items():
        values = [row["producer_ns_per_step"] for row in trials]
        summary[mode] = {
            "median_ns_per_step": median(values),
            "range_ns_per_step": [min(values), max(values)],
            "overhead_percent": 100 * (median(values) - baseline) / baseline,
        }
    print(
        json.dumps(
            {
                "run_id": uuid4().hex,
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "command": sys.argv,
                "config": vars(args),
                "machine": platform.platform(),
                "python": platform.python_version(),
                "cpus": os.cpu_count(),
                "backend": "one CPU producer, one local writer thread",
                "storage_free_bytes": shutil.disk_usage(args.directory).free,
                "rss_bytes_at_end": psutil.Process().memory_info().rss,
                "warmup": warmup,
                "trials": raw,
                "summary": summary,
            },
            default=str,
        )
    )


if __name__ == "__main__":
    main()
