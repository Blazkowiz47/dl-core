"""Measure ordered loader replay time and verify every batch against an uninterrupted cycle."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dl_core.accelerators.cpu import CPUAccelerator
from dl_core.recovery.state import capture_rng, restore_rng
from dl_core.utils import seed_worker


class Samples(Dataset):
    """Shuffled row IDs with process-global and worker-private random draws."""

    def __init__(self) -> None:
        self.private = np.random.default_rng(42)

    def initialize_worker(self, worker_id: int, seed: int) -> None:
        self.private = np.random.default_rng(seed)

    def __len__(self) -> int:
        return 128 * 16

    def __getitem__(self, index: int) -> torch.Tensor:
        row = torch.rand(1024)
        row[0] = index
        row[1] = random.random()
        row[2] = np.random.random()
        row[3] = self.private.random()
        return row


def main() -> None:
    """Run paired controls and replays with fresh datasets, generators and iterators."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    trials = []
    for repeat in range(args.repeats):
        for workers, prefetch in ((0, None), (1, 2), (2, 1), (2, 2), (2, 4), (4, 2), (8, 2)):
            seed = 1729 + repeat
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            cycle = None
            expected = []
            for replay in (False, True):
                loader = DataLoader(
                    Samples(), batch_size=16, shuffle=True,
                    generator=torch.Generator().manual_seed(0 if replay else seed),
                    num_workers=workers, prefetch_factor=prefetch, worker_init_fn=seed_worker,
                )
                owner = SimpleNamespace(data_loader={"train": loader}, accelerator=CPUAccelerator({}))
                if replay:
                    assert cycle is not None
                    restore_rng(owner, cycle)
                else:
                    cycle = capture_rng(owner)
                times = {}
                hashes = []
                start = perf_counter()
                for cursor, batch in enumerate(loader):
                    if cursor in (0, 1, 64, 127):
                        times[cursor] = round((perf_counter() - start) * 1000, 3)
                    hashes.append(hashlib.sha256(batch.numpy().tobytes()).digest())
                if replay:
                    assert hashes == expected, (workers, prefetch, repeat)
                    trials.append({
                        "workers": workers, "prefetch": prefetch, "seed": seed,
                        "matched": len(hashes), "time_to_batch_ms": times,
                    })
                else:
                    expected = hashes
    args.output.write_text(json.dumps({
        "start_method": mp.get_start_method(), "batch_size": 16, "batches": 128,
        "time": "From iter(loader) through next batch after cursor, including hashes of skipped batches",
        "trials": trials,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
