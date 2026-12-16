"""P09 offline CPU/Gloo comparison of per-manager and combined metric plans."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import inspect
import json
import math
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import traceback
from typing import Any
from uuid import uuid4

import psutil
from sklearn.metrics import roc_auc_score
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dl_core.diagnostics.distributed import observe_collectives
from dl_core.execution import execution_scope
from dl_core.metric_managers import GenericMetricManager
from dl_core.metric_managers.sync import MetricSyncCoordinator


def auc(positive: torch.Tensor, negative: torch.Tensor) -> float | None:
    """Count correctly ordered pairs, awarding half credit for tied scores."""
    pairs = positive.sum() * negative.sum()
    if not pairs:
        return None
    wins = positive * (2 * negative.cumsum(0) - negative)
    return wins.sum().item() / (2 * pairs.item())


def measure(
    local: torch.Tensor,
    mode: str,
    strategy: str,
    reference: dict[str, float | None],
    warmup: bool,
) -> dict[str, Any]:
    """Time local updates and synchronization, with instrumentation only at warmup."""
    count = len(local)
    groups = {}
    events = []
    results = {}
    calls = finalize_ns = 0

    def finalize(values: dict[str, torch.Tensor], total: int) -> dict[str, float | None]:
        nonlocal calls, finalize_ns
        start = perf_counter_ns()
        calls += 1
        outputs = {}
        for name in values:
            if not name.endswith("/correct"):
                continue
            key = name.split("/")[0]
            outputs[name] = values[name].item() / total
            if mode == "exact":
                labels = values[f"{key}/label"]
                _, index = values[f"{key}/score"].unique(sorted=True, return_inverse=True)
                positive = index[labels.bool()].bincount(minlength=index.max().item() + 1)
                negative = index.bincount() - positive
                outputs[f"{key}/auc"] = auc(positive, negative)
            elif mode == "histogram":
                negative, positive = values[f"{key}/bins"].view(2, 8)
                outputs[f"{key}/auc"] = auc(positive, negative)
        finalize_ns += perf_counter_ns() - start
        return outputs

    dist.barrier()
    start = perf_counter_ns()
    for manager in range(local.shape[1]):
        key = str(manager)
        fields = groups.setdefault("combined" if strategy == "combined" else key, {})
        correct = torch.zeros((), dtype=torch.long)
        bins = torch.zeros(16, dtype=torch.long)
        scores, labels = [], []
        for batch in local[:, manager].split(317):
            score, label = batch.unbind(1)
            correct += ((score >= 16) == label).sum()
            if mode == "exact":
                scores.append(score.float() / 32)
                labels.append(label)
            elif mode == "histogram":
                bins += (label * 8 + score // 4).bincount(minlength=16)
        fields[f"{key}/correct"] = ("sum", correct)
        if mode == "exact":
            fields[f"{key}/score"] = ("cat", torch.cat(scores) if count else None)
            fields[f"{key}/label"] = ("cat", torch.cat(labels) if count else None)
        elif mode == "histogram":
            fields[f"{key}/bins"] = ("sum", bins)
    updated = perf_counter_ns()
    observer = observe_collectives(lambda e, **kw: events.append(e)) if warmup else nullcontext()
    dist.barrier()
    sync_start = perf_counter_ns()
    with observer:
        for name, fields in groups.items():
            sync = MetricSyncCoordinator()
            results.update(sync.compute({"name": name, "mode": mode}, count, fields, finalize))
    finished = perf_counter_ns()
    assert results.keys() == reference.keys()
    absolute, relative = 0.0, 0.0
    for key, expected in reference.items():
        actual = results[key]
        if expected is None:
            assert actual is None
            continue
        delta = abs(actual - expected)
        absolute = max(absolute, delta)
        relative = max(relative, delta / max(abs(expected), 1e-300))
        if delta > 1e-12:
            raise AssertionError(f"{key}: {actual} != {expected}")
    assert calls == (0 if dist.get_rank() else len(groups))
    row = {
        "count": count, "update_ns": updated - start, "sync_ns": finished - sync_start,
        "finalize_ns": finalize_ns, "finalizations": calls,
        "max_absolute": absolute, "max_relative": relative,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    }
    if warmup:
        starts = [e for e in events if e["status"] == "enter"]
        row["collectives"] = Counter(e["operation"] for e in starts)
        row["tensor_input_bytes"] = sum(
            math.prod(e["shape"]) * getattr(torch, e["dtype"].split(".")[-1]).itemsize
            for e in starts if "shape" in e
        )
    return row


def benchmark(rank: int, args: argparse.Namespace, directory: Path) -> None:
    """Compare the same skewed shards to an independent concatenated reference."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=args.ranks, timeout=timedelta(seconds=60),
        init_method=(directory / "gloo").as_uri(),
    )
    fixtures = {}
    try:
        try:
            MetricSyncCoordinator().compute({}, 0, {}, lambda *_: None)
        except RuntimeError as error:
            assert "No global samples" in str(error)
        else:
            raise AssertionError("Globally empty evaluation succeeded")

        # Exercise a real manager separately from the packing microbenchmark.
        manager = GenericMetricManager({"metrics": ["accuracy", "auroc"]})
        if rank:
            manager.update("validation", {"probabilities": torch.tensor([0.2, 0.9])},
                           {"label": torch.tensor([0, 1])})
        events = []
        with (
            execution_scope(global_rank=rank, world_size=args.ranks),
            observe_collectives(lambda e, **kw: events.append(e)),
        ):
            snapshot = manager.finalize("validation", 1)
            initial_calls = len(events)
            assert manager.finalize("validation", 1) is snapshot
            manager.generate_plots(1, "validation")
            manager.compute_epoch_diagnostics("validation")
            manager.get_logs("validation")
            manager.compute("validation")
        publications = sum(e["operation"] == "broadcast_object_list" and e["status"] == "enter"
                           for e in events)
        assert publications == 1 and len(events) == initial_calls
        if not rank:
            (directory / "cache.json").write_text(json.dumps({
                "publications": publications,
                "repeated_collectives": len(events) - initial_calls,
            }))
        modes = ["reductions", "exact"] + (["histogram"] if args.histogram else [])
        for size in [13, *args.observations]:
            generator = torch.Generator().manual_seed(args.seed)
            data = torch.randint(32, (size, 4, 2), generator=generator)
            data[:, :, 1] %= 1 if size == 13 else 2
            # Quadratic boundaries give rank zero no rows and skew the rest.
            ends = [size * i * i // (args.ranks - 1) ** 2 for i in range(args.ranks)]
            shard = data[ends[rank - 1] if rank else 0 : ends[rank]]
            for managers in (1, 4):
                for mode in modes:
                    expected = {}
                    for i in range(managers):
                        score, label = data[:, i].unbind(1)
                        expected[f"{i}/correct"] = ((score >= 16) == label).double().mean().item()
                        if mode != "reductions":
                            x = score // 4 if mode == "histogram" else score
                            expected[f"{i}/auc"] = (
                                float(roc_auc_score(label, x)) if label.unique().numel() > 1 else None
                            )
                    strategies = ["separate", "combined"] if managers == 4 else ["separate"]
                    for repeat in range(-1, args.repeats):
                        strategies.reverse()
                        for strategy in strategies:
                            with execution_scope(global_rank=rank, world_size=args.ranks):
                                result = measure(
                                    shard[:, :managers], mode, strategy, expected, repeat < 0,
                                )
                            rows = [None] * args.ranks
                            dist.all_gather_object(rows, result)
                            key = f"{size}/{managers}/{mode}/{strategy}"
                            fixture = fixtures.setdefault(key, {"repeats": []})
                            if repeat < 0:
                                fixture["warmup"] = rows
                            else:
                                fixture["repeats"].append(rows)
        if not rank:
            for fixture in fixtures.values():
                slowest = [max(row["sync_ns"] for row in rows) for rows in fixture["repeats"]]
                fixture["slowest_sync_ns"] = {
                    "median": median(slowest), "range": [min(slowest), max(slowest)]
                }
            (directory / "fixtures.json").write_text(json.dumps(fixtures))
    finally:
        dist.destroy_process_group()


def main() -> None:
    """Write the configuration, raw timings, rank summaries and any failures as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, choices=(4, 8), default=4)
    parser.add_argument("--observations", nargs="+", type=int, default=[8192, 131072])
    parser.add_argument("--histogram", action="store_true", help="Also compare eight score bins")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if args.repeats < 5 or min(args.observations) <= 13:
        parser.error("use at least five repeats and more than 13 observations")
    paths = [Path(__file__), Path(inspect.getfile(MetricSyncCoordinator))]
    report = {
        "run_id": str(uuid4()), "command": sys.argv, "config": vars(args),
        "git_head": subprocess.run(
            ["git", "rev-parse", "HEAD"], text=True, capture_output=True
        ).stdout.strip(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "platform": platform.platform(), "cpu_count": psutil.cpu_count(),
        "torch": torch.__version__, "python": platform.python_version(),
        "threads_per_rank": 1, "workers": 0, "device": "cpu", "backend": "gloo",
        "storage": "memory", "available_bytes": psutil.virtual_memory().available,
        "generator": "uniform integer scores [0,32), binary labels, 13-row missing-class control",
        "precision": "int64 reductions, float32 scores", "host_transfer_bytes": 0,
        "accounting": "Warmup tensor inputs include padding and exclude object control messages. "
                      "RSS is the cumulative process high-water mark.",
        "error_count": 0,
    }
    try:
        with TemporaryDirectory() as directory:
            mp.spawn(benchmark, args=(args, Path(directory)), nprocs=args.ranks)
            report["fixtures"] = json.loads((Path(directory) / "fixtures.json").read_text())
            report["snapshot"] = json.loads((Path(directory) / "cache.json").read_text())
    except Exception:
        report.update(error_count=1, failure=traceback.format_exc())
        raise
    finally:
        print(json.dumps(report))


if __name__ == "__main__":
    main()
