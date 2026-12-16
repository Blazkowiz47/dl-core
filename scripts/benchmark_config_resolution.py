"""P05 synthetic sweep resolution and naming, entirely offline without dispatch."""

from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
import tracemalloc
from typing import Any
from uuid import uuid4

import yaml

from dl_core.sweep.config import ConfigBuilder
from dl_core.utils.config import _Loader


BASE = """dataset:
  width: ${dataset.height}
models:
  encoder:
    dim: ${dataset.width * variables.channels}
trainer:
  train:
    iterations: ${runtime.steps_per_epoch * 2}
"""
HEIGHTS = [16, 32]
RATES = [0.001, 0.01]
SEEDS = [7, 8]
NAME = "d${models.encoder.dim}-w${dataset.width}-${variables.lr}-s${seed}"


def measure(base: dict, widths: int, trace: bool) -> dict[str, Any]:
    """Time the builder, then verify every row outside the measured interval."""
    channels = list(range(1, widths + 1))
    builder = ConfigBuilder({
        "grid": {
            "variables.channels": channels, "dataset.height": HEIGHTS, "variables.lr": RATES,
        },
        "seeds": SEEDS,
        "tracking": {"run_name_template": NAME},
    })
    gc.collect()
    if trace:
        tracemalloc.start()
    try:
        start = perf_counter_ns()
        generated = builder.generate_run_configs(base)
        resolved = perf_counter_ns()
        prepared = builder.prepare_configs(generated)
        elapsed = perf_counter_ns() - start
        peak = tracemalloc.get_traced_memory()[1] if trace else None
    finally:
        if trace:
            tracemalloc.stop()

    expected = itertools.product(channels, HEIGHTS, RATES, SEEDS)
    for index, (row, params) in enumerate(zip(prepared, expected, strict=True)):
        i, run, name = row
        width, height, lr, seed = params
        dimension = width * height
        if (
            i != index or run["dataset"]["width"] != height
            or run["models"]["encoder"]["dim"] != dimension
            or run["variables"] != {"channels": width, "lr": lr}
            or run["seed"] != seed or name != f"d{dimension}-w{height}-{lr}-s{seed}"
            or run["runtime"]["name"] != name
            or run.deferred["trainer.train.iterations"] != ["runtime.steps_per_epoch"]
        ):
            raise AssertionError(f"Unexpected row {i} for {params}")
    if len({id(run["dataset"]) for _, run, _ in prepared}) != len(prepared):
        raise AssertionError("Two prepared rows share their dataset settings")
    return {
        "rows": len(prepared), "traced": trace, "generate_ns": resolved - start,
        "total_ns": elapsed, "ns_per_row": elapsed / len(prepared), "peak_bytes": peak,
    }


def main() -> None:
    """Print the fixture, source identities, raw trials and summaries as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    start = perf_counter_ns()
    base = yaml.load(BASE, Loader=_Loader)
    first_parse_ns = perf_counter_ns() - start
    warmup = [measure(base, 3, trace) for trace in (False, True)]
    duplicate = ConfigBuilder({"grid": {"x": [1, 1]}})
    try:
        duplicate.prepare_configs(duplicate.generate_run_configs({}))
    except ValueError as error:
        if "Duplicate sweep run name" not in str(error):
            raise
        negative_control = str(error)
    else:
        raise AssertionError("Duplicate names were accepted")

    sizes = [3, 30, 300]
    trials = []
    for repeat in range(args.repeats):
        offset = repeat % len(sizes)
        for widths in sizes[offset:] + sizes[:offset]:
            for trace in ((False, True) if repeat % 2 == 0 else (True, False)):
                trials.append({"repeat": repeat + 1, **measure(base, widths, trace)})

    summary = {}
    for n in sorted({row["rows"] for row in trials}):
        summary[n] = {}
        for label, metric, traced in [
            ("ns_per_row", "ns_per_row", False),
            ("traced_ns_per_row", "ns_per_row", True),
            ("python_peak_bytes", "peak_bytes", True),
        ]:
            values = [
                row[metric] for row in trials if row["rows"] == n and row["traced"] == traced
            ]
            summary[n][label] = {"median": median(values), "range": [min(values), max(values)]}

    files = [
        "scripts/benchmark_config_resolution.py", "src/dl_core/utils/config.py",
        "src/dl_core/utils/config_resolver.py", "src/dl_core/sweep/config/config_builder.py",
        "src/dl_core/sweep/config/config_utils.py", "src/dl_core/templates/presets.yaml",
    ]
    print(json.dumps({
        "run_id": uuid4().hex,
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_tree_sha256": {path: sha256(Path(path).read_bytes()).hexdigest() for path in files},
        "command": sys.argv,
        "machine": platform.platform(), "logical_cpus": os.cpu_count(),
        "python": platform.python_version(), "pyyaml": yaml.__version__,
        "cpu_threads": {k: os.getenv(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "fixture": {
            "base_yaml": BASE, "encoder_channels_from_one_through": sizes,
            "heights": HEIGHTS, "learning_rates": RATES, "seeds": SEEDS,
            "run_name_template": NAME, "repeats_per_size_per_mode": args.repeats,
        },
        "scope": [
            "One CPU process with zero workers. Inputs are synthetic configuration values.",
            "First parse measures the in-memory base YAML after imports using the package loader.",
            "Timing covers generate_run_configs and prepare_configs. Builder setup and checks are excluded.",
            "Separate traced trials measure peak Python allocations with both lists retained. RSS is excluded.",
            "No component preflight, dataset access, run file writes, dispatch or training.",
        ],
        "first_parse_ns": first_parse_ns, "negative_control": negative_control,
        "warmup": warmup, "trials": trials, "summary": summary,
    }, indent=2))


if __name__ == "__main__":
    main()
