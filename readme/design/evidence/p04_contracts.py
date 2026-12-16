"""P04 CPU timing probe for resolved contracts."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import torch

from dl_core.contracts import Dim, TensorSpec, resolve_contract, validate_contract


torch.set_num_threads(1)
generator = torch.Generator().manual_seed(1729)
report = {
    "id": uuid.uuid4().hex,
    "command": "UV_OFFLINE=1 uv run --no-sync python " + Path(__file__).relative_to(Path.cwd()).as_posix(),
    "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "seed": 1729, "generator": "torch.rand CPU float32", "backend": None,
    "threads": 1, "workers": 0, "cpu_count": os.cpu_count(),
    "platform": platform.platform(), "torch": str(torch.__version__), "python": sys.version,
    "cpu": next(line.strip() for line in open("/proc/cpuinfo") if "model name" in line),
    "free_bytes": shutil.disk_usage("/tmp").free,
    "boundaries": 8, "errors": 0, "cases": {},
}
for shape in [(4, 3, 8, 8), (32, 3, 224, 224)]:
    data = {"x": torch.rand(shape, generator=generator)}
    options = {
        "baseline": None,
        "key": {"x": None},
        "type": {"x": TensorSpec()},
        "metadata": {"x": TensorSpec(dtype=torch.float32, shape=shape)},
        "derived": {"x": TensorSpec(dtype=torch.float32, shape=(2 * Dim("B"), 3, Dim("H") // 2, Dim("H").ceil_div(2)))},
        "sample": {"x": TensorSpec(min_value=0, max_value=1)},
        "full": {"x": TensorSpec(min_value=0, max_value=1, scan=True)},
    }
    contracts = {k: resolve_contract(v) for k, v in options.items()}
    result = {k: [] for k in contracts}
    bindings = {"B": shape[0] // 2, "H": 2 * shape[2]}
    names = list(contracts)
    for repeat in range(-1, 7):
        for name in names:
            repeats = 3 if name == "full" and shape[0] == 32 else 120
            contract = contracts[name]
            start = time.perf_counter_ns()
            for _ in range(repeats):
                for _ in range(8):
                    if contract is not None:
                        validate_contract(contract, data, bindings=bindings)
            if repeat >= 0:
                result[name].append((time.perf_counter_ns() - start) / 1000 / repeats)
        names = names[1:] + names[:1]
    report["cases"][str(shape)] = result
print(json.dumps(report, indent=2))
