"""Replay P10 snapshots on one CPU and time serialization of actual local JSONL rows."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns
from types import MappingProxyType, SimpleNamespace
from typing import Any
from uuid import uuid4

import torch

from dl_core.callbacks import CheckpointCallback, EarlyStoppingCallback, LocalMetricTrackerCallback
from dl_core.core.base_callback import Callback, CallbackList
from dl_core.execution.monitoring import MetricMonitor, MetricResult
from dl_core.utils.artifact_manager import ArtifactManager


EVENTS = {
    "a": {"loss": 0.9},
    "b": {"accuracy": 0.7, "loss": 0.8},
    "c": {"accuracy": 0.75, "loss": 0.8},
    "d": {"accuracy": float("nan"), "loss": None},
    "e": {"loss": 0.75},
    "f": {"accuracy": 0.75, "loss": 0.75},
}
ORDER = ("a", "b", "c", "b", "d", "e", "log", "f")
ENCODINGS = 2000


def replay(directory: Path, enabled: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replay an identical stream with and without the local writer."""
    artifacts = ArtifactManager("monitoring", output_dir=str(directory))
    weight = torch.nn.Parameter(torch.tensor(0.0))
    selected = []
    trainer = SimpleNamespace(
        artifact_manager=artifacts, accelerator=None, stop_training=False,
        save_selected_weights=lambda index, name: selected.append((index, name, weight.item())),
    )
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=0, factor=0.5
    )
    monitor = MetricMonitor("validation/loss")
    snapshots = {
        identity: MappingProxyType({
            f"validation/{key}": MetricResult.wrap(value, evaluation_id=identity)
            for key, value in values.items()
        })
        for identity, values in EVENTS.items()
    }
    trace = []
    members: list[Callback] = []
    for restoring, identities in ((False, ORDER[:3]), (True, ORDER[3:])):
        if restoring:
            states = json.loads(json.dumps({cb.callback_id: cb.get_state() for cb in members}))
            monitor_state = json.loads(json.dumps(monitor.state_dict()))
            monitor = MetricMonitor("validation/loss")
            monitor.load_state_dict(monitor_state)
        select = CheckpointCallback(monitor="accuracy", mode="max", callback_id="select")
        stop = EarlyStoppingCallback(
            monitor="accuracy", mode="max", patience=2, min_delta=0.1,
            invalid_limit=3, callback_id="stop",
        )
        tracker = LocalMetricTrackerCallback(enabled=enabled, callback_id="local")
        members = [select, stop, tracker]
        if restoring:
            members.reverse()
            for cb in members:
                if states[cb.callback_id] is not None:
                    cb.set_state(states[cb.callback_id])
        callbacks = CallbackList(members)
        callbacks.set_trainer(trainer)
        if not restoring:
            start = perf_counter_ns()
        for identity in identities:
            index = len(trace) + 1
            if identity == "log":
                stop.on_iteration_end(index, {"validation/accuracy": 0.0})
                tracker.on_iteration_end(index, {"validation/accuracy": 0.0})
            else:
                with torch.no_grad():
                    weight.fill_(index)
                snapshot = snapshots[identity]
                value = monitor.update(identity, snapshot)
                if value is not None:
                    scheduler.step(value)
                callbacks.on_snapshot("validation", index, identity, snapshot)
            early = stop.monitors["accuracy"]
            trace.append({
                "event": identity, "best": select.best_value, "selected": select.best_epoch,
                "wait": early.wait, "invalid": early.invalid_streak,
                "lr": optimizer.param_groups[0]["lr"], "reason": stop.stop_reason,
            })
    elapsed_us = (perf_counter_ns() - start) / 1000
    assert selected == [(2, "select", 2.0), (3, "select", 3.0)]
    assert [row["best"] for row in trace] == [None, 0.7] + [0.75] * 6
    assert [row["wait"] for row in trace] == [0, 0, 1, 1, 1, 1, 1, 2]
    assert [row["invalid"] for row in trace] == [1, 0, 0, 0, 1, 2, 2, 0]
    assert [row["lr"] for row in trace] == [0.1, 0.1] + [0.05] * 5 + [0.025]
    assert [row["reason"] for row in trace] == [None] * 7 + ["convergence"]
    assert trainer.stop_training
    files = sorted(artifacts.get_metric_streams_dir().glob("*.jsonl"))
    rows = [json.loads(line) for path in files for line in path.read_text().splitlines()]
    expected = [
        ("validation/accuracy", 2, 0.7), ("validation/accuracy", 3, 0.75),
        ("validation/accuracy", 8, 0.75), ("validation/loss", 1, 0.9),
        ("validation/loss", 2, 0.8), ("validation/loss", 3, 0.8),
        ("validation/loss", 6, 0.75), ("validation/loss", 8, 0.75),
    ]
    assert [(r["metric"], r["step"], r["value"]) for r in rows] == (expected if enabled else [])
    stats = {
        "replay_us": elapsed_us, "writes": len(rows),
        "bytes": sum(path.stat().st_size for path in files),
    }
    if enabled:
        # Isolate the same json.dumps(data) call used by ArtifactManager.append_jsonl.
        cpu_start = process_time_ns()
        for _ in range(ENCODINGS):
            for row in rows:
                json.dumps(row)
        stats["json_cpu_us_per_row"] = (process_time_ns() - cpu_start) / 1000 / ENCODINGS / len(rows)
    return stats, trace


class FailedFinalizer(Callback):
    """Inject a main-rank failure before publishing a snapshot."""

    scope = "main_rank"

    def on_snapshot(self, *args: Any) -> None:
        raise RuntimeError("injected finalizer failure")


def main() -> None:
    """Print measured repetitions, medians, ranges and checked decisions as JSON."""
    torch.set_num_threads(1)
    callbacks = CallbackList([FailedFinalizer()])
    callbacks.set_trainer(SimpleNamespace(accelerator=None))
    try:
        callbacks.on_snapshot("validation", 1, "a", {})
    except RuntimeError as exc:
        failure = str(exc)
        assert "injected finalizer failure" in failure
    else:
        raise AssertionError("Main-rank failure was swallowed")
    measured = []
    with tempfile.TemporaryDirectory() as root:
        free = shutil.disk_usage(root).free
        for repeat in range(6):
            result = {}
            for enabled in ((True, False) if repeat % 2 else (False, True)):
                stats, trace = replay(Path(root) / f"{repeat}-{enabled}", enabled)
                if not result:
                    reference = trace
                assert trace == reference
                result["tracked" if enabled else "baseline"] = stats
            if repeat:
                measured.append(result)
    summary = {}
    for mode in ("tracked", "baseline"):
        for key in measured[0][mode]:
            values = [run[mode][key] for run in measured]
            summary[f"{mode}_{key}"] = {"median": median(values), "min": min(values), "max": max(values)}
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").is_file():
        cpu = next(
            (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("model name")), cpu,
        )
    print(json.dumps({
        "id": uuid4().hex,
        "command": "UV_OFFLINE=1 uv run --no-sync python scripts/benchmark_monitoring.py",
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
                "scripts/benchmark_monitoring.py", "src/dl_core/execution/monitoring.py",
                "src/dl_core/core/base_callback.py", "src/dl_core/callbacks/local_metric_tracker.py",
                "src/dl_core/callbacks/early_stopping.py", "src/dl_core/callbacks/checkpoint.py",
                "src/dl_core/utils/artifact_manager.py",
            )
        },
        "python": platform.python_version(), "torch": str(torch.__version__),
        "platform": platform.platform(), "cpu": cpu,
        "workers": 0, "threads": 1, "device": "single CPU process, float32 weight, float64 metrics",
        "storage": "local temporary directory", "free_bytes": free,
        "workload": "Fixed sequence, no randomness. Six snapshots, one duplicate and one log-only event.",
        "unique_snapshots": len(EVENTS), "delivered_snapshots": len(ORDER) - 1,
        "configuration": {
            "selection": "max accuracy", "early_stopping": "max accuracy, patience 2, min_delta 0.1, invalid_limit 3",
            "scheduler": "ReduceLROnPlateau min loss, patience 0, factor 0.5, initial LR 0.1",
        },
        "input": {key: {k: str(v) for k, v in values.items()} for key, values in EVENTS.items()},
        "method": "One warmup pair, then five alternating pairs. Wall time includes callback restore after c in reversed order. Baseline disables tracking. Weight selection uses an in-memory double. Writes count physical JSONL records. CPU time isolates json.dumps on reread rows, excluding I/O.",
        "encodings_per_row": ENCODINGS, "expected_failure": failure, "errors": 0,
        "trace": trace, "repeats": measured, "summary": summary,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
