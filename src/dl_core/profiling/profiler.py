"""Profile existing execution scopes without attaching hooks to modules."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from random import Random
from statistics import median
from time import monotonic_ns
from typing import Any

import torch

from dl_core.execution import ExecutionContext, current_context
from .report import merge_reports, write_reports

_active: ContextVar[Profiler | None] = ContextVar("active_profiler", default=None)


def observe_inputs(inputs: Any) -> None:
    """Record tensor arguments at a component boundary."""
    profile = _active.get()
    if profile is not None and profile.step is not None:
        profile.step.inputs(inputs)


def observe_outputs(outputs: Any) -> None:
    """Register returned tensors as producers in the current step."""
    profile = _active.get()
    if profile is not None and profile.step is not None:
        profile.step.outputs(outputs)


@contextmanager
def trace_step(batch: Any) -> Iterator[None]:
    """Observe a single trainer step, restoring dispatch and identity on exit."""
    profile = _active.get()
    ctx = current_context()
    if profile is None or profile.step is not None or ctx is None:
        yield
        return

    from .lineage import Step

    reason = profile.sample(ctx.phase)
    step = Step(ctx, batch, reason, profile.mode)
    profile.step = step
    try:
        with step if reason else nullcontext():
            yield
    except BaseException:
        step.graph["failed"] = True
        raise
    finally:
        profile.step = None
        profile.finish(step)


@dataclass
class _Times:
    count: int = 0
    inclusive_ns: int = 0
    exclusive_ns: int = 0
    samples: list[int] = field(default_factory=list)
    cuda_count: int = 0
    cuda_ms: float = 0.0

    def add(self, elapsed: int, child_ns: int, rng: Random) -> None:
        self.inclusive_ns += elapsed
        self.exclusive_ns += max(0, elapsed - child_ns)
        self.count += 1
        # Keep quantile estimates bounded independently of training length.
        if len(self.samples) < 1024:
            self.samples.append(elapsed)
        else:
            index = rng.randrange(self.count)
            if index < len(self.samples):
                self.samples[index] = elapsed

    def summary(self) -> dict:
        times = sorted(self.samples)
        return {
            "count": self.count,
            "inclusive_ns": self.inclusive_ns,
            "exclusive_ns": self.exclusive_ns,
            "quantile_samples": len(times),
            "median_ns": median(times),
            "p95_ns": times[ceil(len(times) * .95) - 1],
            "cuda_samples": self.cuda_count,
            "cuda_ms": self.cuda_ms if self.cuda_count else None,
        }


@dataclass
class _Frame:
    label: str
    start: int
    child_ns: int = 0
    children: int = 0
    child_start: int = 0
    event: Any = None


class Profiler:
    """Rank-local timing with bounded step examples and private sampling RNGs."""

    def __init__(
        self, directory: Path, *, mode: str = "adaptive", initial_steps: int = 3,
        interval: int = 100, jitter: float = 0.2, cuda: bool = False,
        max_steps: int = 128,
    ) -> None:
        if mode not in {"route", "direct", "adaptive", "detailed"}:
            raise ValueError(f"Unknown profiling mode {mode!r}")
        if any(type(value) is not int for value in (initial_steps, interval, max_steps)):
            raise ValueError("Expected integer profiling step counts")
        if type(jitter) not in (float, int) or type(cuda) is not bool:
            raise ValueError("Expected numeric jitter and boolean cuda settings")
        if initial_steps < 0 or interval < 1 or not 0 <= jitter < 1 or max_steps < 1:
            raise ValueError("Invalid profiling sampling or retention settings")
        self.directory = Path(directory)
        self.mode = mode
        self.initial_steps = initial_steps
        self.interval = interval
        self.jitter = jitter
        self.cuda = cuda and torch.cuda.is_available()
        self.step: Any = None
        self.steps: deque[dict] = deque(maxlen=max_steps)
        self.counts: Counter[str] = Counter()
        self.detailed: Counter[str] = Counter()
        self.due: dict[str, int] = {}
        self.pending: set[tuple] = set()
        self.resample: set[str] = set()
        self.routes: set[tuple] = set()
        self._frames: ContextVar[tuple[_Frame, ...]] = ContextVar("timing_stack", default=())
        self.times: dict[str, _Times] = {}
        self.events: deque[tuple[_Times, Any, Any]] = deque()
        self.rank = 0
        self.world_size = 1
        self.rng = Random(0)
        self.quantile_rng = Random(1)

    def __enter__(self) -> Profiler:
        self.token = _active.set(self)
        self.start = monotonic_ns()
        return self

    def __exit__(self, *exc: Any) -> None:
        _active.reset(self.token)
        elapsed = monotonic_ns() - self.start
        if self.events:
            self._drain(wait=exc[0] is None)
        profile = {
            "rank": self.rank, "world_size": self.world_size,
            "elapsed_ns": elapsed, "cuda_enabled": self.cuda,
            "pending_cuda_events": len(self.events),
            "components": {key: timing.summary() for key, timing in self.times.items()},
        }
        graph = {
            "rank": self.rank, "mode": self.mode, "phase_steps": dict(self.counts),
            "extended_steps": dict(self.detailed), "steps": list(self.steps),
            "omitted_steps": sum(self.counts.values()) - len(self.steps),
            "pending_phases": sorted({route[0] for route in self.pending}),
        }
        write_reports(self.directory, [profile], [graph])
        if self.rank == 0 and self.directory.parent.name == "ranks":
            merge_reports(self.directory.parent.parent)

    def sample(self, phase: str) -> str | None:
        """Select phase starts, newly discovered paths and jittered samples."""
        self.counts[phase] += 1
        n = self.counts[phase]
        if self.mode == "detailed":
            return "continuous"
        if self.mode != "adaptive":
            return None
        if n <= self.initial_steps:
            return "initial"
        discovery = phase in self.resample
        self.resample.discard(phase)
        delta = round(self.interval * self.jitter)
        if phase not in self.due:
            self.due[phase] = max(1, self.interval + self.rng.randint(-delta, delta))
        if n >= self.due[phase]:
            self.due[phase] = n + max(1, self.interval + self.rng.randint(-delta, delta))
            return "periodic"
        if discovery:
            return "discovery"
        return None

    def finish(self, step: Any) -> None:
        """Compare producer fingerprints using step-local invocation ordinals."""
        graph = step.graph
        phase = graph["phase"]
        if graph["sample"]:
            self.detailed[phase] += 1
        fingerprint = step.fingerprint()
        # Partial steps cannot distinguish an unseen operation from no operation.
        # Compare their direct handoffs to the same projection of sampled steps.
        direct = step.fingerprint(direct=True) if graph["sample"] else fingerprint
        graph["new_path"] = fingerprint not in self.routes
        if graph["sample"]:
            self.pending.discard(direct)
        if len(self.routes) < 4096:
            self.routes.update((fingerprint, direct))
            if self.mode == "adaptive" and not graph["sample"] and graph["new_path"]:
                # A rare branch may never return. Sample once, then leave its
                # coverage unresolved until a later sample observes it.
                self.pending.add(direct)
                self.resample.add(phase)
        if self.mode == "adaptive" and len(self.steps) == self.steps.maxlen:
            # Preserve examples of sampled and uncommon paths ahead of
            # repeated partial routes, keeping the displayed order chronological.
            for index, saved in enumerate(self.steps):
                if not (saved["sample"] or saved["new_path"] or saved["failed"]):
                    del self.steps[index]
                    break
        self.steps.append(graph)

    def record(self, status: str, ctx: ExecutionContext, error: BaseException | None) -> None:
        """Receive paired begin and return/exception events from the session."""
        now = monotonic_ns()
        frames = self._frames.get()
        if status == "begin":
            self.rank = ctx.global_rank
            self.world_size = ctx.world_size
            label = f"{ctx.component_type}:{ctx.component_name}" if ctx.component_type else (
                f"phase:{ctx.phase}" if ctx.phase else "session"
            )
            if frames:
                parent = frames[-1]
                if ctx.stage_name and label == parent.label:
                    label = f"stage:{ctx.stage_name}"
                if not parent.children:
                    parent.child_start = now
                parent.children += 1
            frame = _Frame(label, now)
            self._frames.set((*frames, frame))
            if self.step is not None:
                self.step.enter(ctx, now)
                if self.cuda and self.step.graph["sample"]:
                    self._drain()
                    if len(self.events) < 1024:
                        frame.event = torch.cuda.Event(enable_timing=True)
                        frame.event.record()
            return
        frame = frames[-1]
        self._frames.set(frames[:-1])
        elapsed = now - frame.start
        if len(frames) > 1:
            parent = frames[-2]
            parent.children -= 1
            if parent.children == 0:
                parent.child_ns += now - parent.child_start
        if frame.children:
            frame.child_ns += now - frame.child_start
        if frame.label not in self.times:
            self.times[frame.label] = _Times()
        timing = self.times[frame.label]
        timing.add(elapsed, frame.child_ns, self.quantile_rng)
        if self.step is not None:
            self.step.exit(ctx, elapsed, status)
        if frame.event is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.events.append((timing, frame.event, end))

    def _drain(self, wait: bool = False) -> None:
        while self.events:
            timing, start, end = self.events[0]
            if wait:
                end.synchronize()
            elif not end.query():
                break
            self.events.popleft()
            timing.cuda_ms += start.elapsed_time(end)
            timing.cuda_count += 1

    def collective(self, event: dict) -> None:
        """Account for host submission, excluding asynchronous completion."""
        if event["status"] == "return":
            duration = event["duration_ns"]
            label = f"communication:{event['operation']}"
            timing = self.times.setdefault(label, _Times())
            timing.add(duration, 0, self.quantile_rng)
            frames = self._frames.get()
            if frames and not frames[-1].children:
                frames[-1].child_ns += duration
