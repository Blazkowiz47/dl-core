"""P11. Compare two fresh CPU/Gloo restarts with uninterrupted synthetic updates."""

from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import tempfile
from time import monotonic
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from dl_core import load_builtin_components
from dl_core.core import (
    BaseModel, BaseWrapper, Callback, Trainer,
    register_callback, register_dataset, register_model,
)
from dl_core.recovery.state import capture_rng


def digest(value: Any) -> str:
    """Hash tensor contents and metadata independently of storage and object IDs."""
    if torch.is_tensor(value):
        array = value.detach().cpu().numpy()
        value = (str(array.dtype), array.shape, hashlib.sha256(array.tobytes()).hexdigest())
    elif isinstance(value, dict):
        value = sorted((repr(key), digest(item)) for key, item in value.items())
    elif isinstance(value, (tuple, list)):
        value = [digest(item) for item in value]
    return hashlib.sha256(repr(value).encode()).hexdigest()


@register_dataset("p11")
class Samples(BaseWrapper):
    """Shuffled map data with stochastic transforms and 28 batches per cycle."""

    file_extensions: list[str] = []

    def get_file_list(self, split: str) -> list[dict]:
        count = 28 * 32 * int(os.environ["WORLD_SIZE"])
        return [{"path": i} for i in range(count)] if split == "train" else []

    def transform(self, file_dict: dict, split: str) -> dict:
        index = file_dict["path"]
        jitter = random.random() + np.random.random()
        return {"id": index, "data": torch.randn(1024) + jitter, "label": index % 2}

    def recovery_capability(self) -> str:
        return "replayable"


@register_model("p11")
class Projection(BaseModel):
    """Reduce two halves of a linear projection to two classification logits."""

    inputs = ["data"]
    outputs = ["logits"]

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.layer = nn.Linear(1024, 1024)

    def compute_forward(self, batch_data: dict) -> dict:
        features = self.layer(batch_data["data"])
        return {"logits": features.reshape(-1, 2, 512).mean(-1)}


@register_callback("p11")
class History(Callback):
    """Record actual schedule dispatches and every consumed batch on each rank."""

    def __init__(self) -> None:
        super().__init__()
        self.history = {"scheduled": [], "batches": []}

    def on_batch_start(self, batch: int, mode: str, batch_data: dict, **kwargs: Any) -> None:
        self.history["batches"].append(digest(batch_data))

    def on_scheduled(self, event: dict) -> None:
        self.history["scheduled"].append(event["iteration"])

    def get_state(self) -> dict:
        return self.history

    def set_state(self, state: dict) -> None:
        self.history = state


class Alternating(Trainer):
    """Use the normal recovery manager and time only its committed boundaries."""

    def __init__(self, config: dict, stop: int) -> None:
        super().__init__(config)
        self.stop = stop
        self.report: dict[str, Any] = {"pid": os.getpid(), "checks": {}, "saves": []}

    def setup(self) -> None:
        super().setup()
        progress = self.recovery.progress

        def timed(**kwargs: Any) -> None:
            previous = self.recovery.latest_manifest
            start = monotonic()
            progress(**kwargs)
            elapsed = monotonic() - start
            manifest = self.recovery.latest_manifest
            if manifest != previous:
                sizes = json.loads(manifest.read_text())["files"]
                self.report["saves"].append({
                    "blocked_seconds": elapsed,
                    "payload_bytes": sum(meta["size"] for meta in sizes.values()),
                    **self.recovery.metrics,
                })

        self.recovery.progress = timed

    def load_continue_model(self) -> None:
        start = monotonic()
        super().load_continue_model()
        self.report["load_seconds"] = monotonic() - start

    def _start_data_cycle(self, cycle: int, *, initial: bool = False) -> None:
        if initial:
            self.cycle_start = monotonic()
        super()._start_data_cycle(cycle, initial=initial)

    def observe(self, batch: dict | None) -> None:
        """Compare rank-local live state before the next step, after cursor replay."""
        gradients = {
            f"{owner}/{name}": p.grad
            for owner, model in self.models.items() for name, p in model.named_parameters()
        }
        self.report["checks"][self.state.iteration] = {
            "parameters": digest({k: m.state_dict() for k, m in self.models.items()}),
            "gradients": digest(gradients),
            "missing_gradients": sum(g is None for g in gradients.values()),
            "pending": self.state.accumulation_steps.copy(),
            "updates": self.state.optimizer_steps.copy(),
            "progress": digest(self.state.state_dict()),
            "adamw": digest({k: o.state_dict() for k, o in self.optimizers.items()}),
            "schedulers": digest({k: s.state_dict() for k, s in self.schedulers.items()}),
            "ema": digest(self.ema.state_dict()),
            "rng": digest(capture_rng(self)),
            "callback": digest(self.callbacks.callbacks[0].get_state()),
            "schedules": digest(self.schedule_manager.state_dict()),
            "metrics": digest(self.metric_managers["scores"].state_dict()),
            "next_batch": digest(batch) if batch is not None else None,
        }

    def preprocess_batch(self, batch_data: dict, split: str) -> dict:
        if "first_batch_seconds" not in self.report:
            self.report["first_batch_seconds"] = monotonic() - self.cycle_start
        if self.state.iteration in (15, 21, 24):
            self.observe(batch_data)
            if self.state.iteration == self.stop:
                raise KeyboardInterrupt("P11 controlled interruption after publication")
        return batch_data

    def train_step(self, batch_data: dict, batch_idx: int) -> dict:
        for owner in ("fast", "slow"):
            if owner == "slow" and (batch_idx + 1) % 2:
                continue
            with self.optimization_context(owner):
                output = self.models[owner](batch_data)
                loss = self.criterions["ce"]({**output, "label": batch_data["label"]})
                self.backward(loss["loss"])
            self.optimizer_step(owner)
        return {**output, **loss}


def run_rank(rank: int, root: Path, attempt: str, start: int, stop: int, args: argparse.Namespace) -> None:
    """Run one finite attempt with fresh processes and data workers."""
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(args.ranks), LOCAL_RANK=str(rank))
    torch.set_num_threads(1)
    load_builtin_components()
    dist.init_process_group(
        "gloo", init_method=(root / attempt).as_uri(), rank=rank, world_size=args.ranks,
        timeout=timedelta(seconds=40),
    )
    output = root / ("control" if attempt == "reference" else "interrupted")
    options = {
        "iterations": 36, "skip_baseline_eval": True,
        "validation_frequency": None, "test_frequency": None, "log_frequency": 12,
        "checkpoint_frequency": [{"every": i, "end": i, "at_end": False} for i in (15, 21)],
    }
    if start:
        options["continue_model"] = str(output / "runs/p11/final/checkpoints/latest.json")
    config = {
        "seed": 1729, "diagnostics": False,
        "runtime": {"name": "p11", "attempt_id": attempt, "output_dir": str(output)},
        "accelerator": {
            "type": "multi_gpu", "backend": "gloo",
            "find_unused_parameters": args.find_unused_parameters,
        },
        "dataset": {
            "name": "p11", "batch_size": 32, "num_workers": args.workers,
            "prefetch_factor": args.prefetch_factor if args.workers else None,
            "classes": ["a", "b"], "auto_split": False,
        },
        "models": {name: {"type": "p11"} for name in ("fast", "slow")},
        "optimizers": {
            name: {"type": "adamw", "lr": 0.001, "gradient_accumulation_steps": target}
            for name, target in (("fast", 4), ("slow", 3))
        },
        "schedulers": {name: {"type": "step", "step_size": 2} for name in ("fast", "slow")},
        "ema": {"enabled": True}, "criterions": {"ce": {"type": "crossentropy"}},
        "callbacks": {"history": {"type": "p11", "frequency": 5}},
        "metric_managers": {"scores": {"type": "generic", "metrics": ["accuracy"]}},
        "trainer": {"p11": options}, "recovery": {"asynchronous": False},
    }
    trainer = Alternating(config, stop)
    try:
        trainer.run()
    except KeyboardInterrupt:
        if stop == 36 or trainer.state.iteration != stop:
            raise
    if stop == 36:
        trainer.observe(None)
        score = trainer.snapshots["train"]["train/accuracy"]
        trainer.report["final_accuracy"] = score.value
        if rank == 0:
            params = [p.detach().flatten() for m in trainer.models.values() for p in m.parameters()]
            torch.save(torch.cat(params), root / f"{attempt}-parameters.pt")
    (root / f"{attempt}-{rank}.json").write_text(json.dumps(trainer.report))


def main() -> None:
    """Run one P11 equivalence trial and retain only timings and state digests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--find-unused-parameters", action="store_true",
                        help="Exercise the trainer's explicit gradient reduction route")
    parser.add_argument("--start-method", choices=mp.get_all_start_methods(), default="spawn")
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    evidence = {
        "protocol": "P11", "backend": "CPU Gloo FP32", "ranks": args.ranks, "threads_per_rank": 1,
        "workers": args.workers, "prefetch_factor": args.prefetch_factor if args.workers else None,
        "start_method": args.start_method,
        "find_unused_parameters": args.find_unused_parameters,
        "torch": str(torch.__version__), "python": platform.python_version(), "host": platform.platform(),
        "seed": 1729, "repeats": 1, "batch_per_rank": 32, "width": 1024,
        "policy": "Adaptive, unknown custom update horizon, synchronous rank-local capture",
        "comparison": "SHA256 of tensor bytes and state, before the next step and at completion",
        "timing": "Recovery progress through publication. Load excludes process startup and cursor replay.",
        "omitted": [
            "Separate clean-only, averaged-gradient and replay policies (A, C, D)",
            "CUDA, AMP scalers, warmed controls, streams and topology changes",
            "Hard kills, corruption and external storage",
        ],
        "attempts": {},
    }
    deadline = monotonic() + 220
    with tempfile.TemporaryDirectory(prefix="p11-") as folder:
        root = Path(folder)
        runs = evidence["attempts"]
        for attempt, start, stop in (
            ("reference", 0, 36), ("first", 0, 15), ("second", 15, 21), ("third", 21, 36)
        ):
            workers = mp.start_processes(
                run_rank, args=(root, attempt, start, stop, args), nprocs=args.ranks,
                join=False, start_method=args.start_method,
            )
            try:
                while not workers.join(timeout=max(0, deadline - monotonic())):
                    if monotonic() >= deadline:
                        raise TimeoutError("P11 exceeded 220 seconds")
            finally:
                for process in workers.processes:
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=5)
            runs[attempt] = [
                json.loads((root / f"{attempt}-{rank}.json").read_text()) for rank in range(args.ranks)
            ]
        failures = []
        for rank, reference in enumerate(runs["reference"]):
            assert reference["checks"]["36"]["updates"] == {"fast": 9, "slow": 6}
            assert reference["checks"]["24"]["missing_gradients"] == 4
            for attempt, steps in (("first", [15]), ("second", [15, 21]), ("third", [21, 24, 36])):
                row = runs[attempt][rank]
                for step in steps:
                    expected = reference["checks"][str(step)]
                    actual = row["checks"][str(step)]
                    mismatches = [key for key in expected if expected[key] != actual[key]]
                    if mismatches:
                        failures.append({"rank": rank, "attempt": attempt, "step": step, "keys": mismatches})
                if attempt != "third":
                    save, = row["saves"]
                    assert save["committed_iteration"] == save["captured_iteration"] == steps[-1]
            if reference["final_accuracy"] != runs["third"][rank]["final_accuracy"]:
                failures.append({"rank": rank, "attempt": "third", "step": 36, "keys": ["accuracy"]})
        expected, actual = [
            torch.load(root / f"{name}-parameters.pt", weights_only=True)
            for name in ("reference", "third")
        ]
        evidence["max_abs_parameter_error"] = (expected - actual).abs().max().item()
        evidence["mismatches"] = failures
        evidence["exact_match"] = not failures
        args.output.write_text(json.dumps(evidence, indent=2) + "\n")
        assert not failures, failures[:3]


if __name__ == "__main__":
    main()
