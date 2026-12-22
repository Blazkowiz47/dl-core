"""Profile existing execution scopes without attaching hooks to modules."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterator
from contextlib import contextmanager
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
from .critical import CriticalPaths
from .detail import stop_detail
from .detector import new_detector
from .incidents import end_incidents, new_incidents
from .markers import poll_markers
from .report import merge_reports, write_reports

_active: ContextVar[Profiler | None] = ContextVar("active_profiler", default=None)


def observe_inputs(inputs: Any, *, critical_inputs: set[str] | None = None) -> None:
    """Record tensor arguments at a component boundary."""
    profile = _active.get()
    if profile is not None and profile.step is not None:
        profile.step.inputs(inputs, critical_inputs)


def observe_outputs(outputs: Any) -> None:
    """Register returned tensors as producers in the current step."""
    profile = _active.get()
    if profile is not None and profile.step is not None:
        profile.step.outputs(outputs)


def observe_metric_update(split: str, manager: str, state: str, *, reset: bool = False) -> None:
    """Count successful updates for a single manager and split."""
    profile = _active.get()
    if profile is None or profile.mode == "route":
        return
    if reset:
        profile.updates.pop((split, manager, state), None)
    else:
        profile.updates[split, manager, state] += 1


def observe_metric_window(plan: dict, fields: dict, count: int) -> None:
    """Connect accumulated state fields to the evaluation and its named metrics."""
    profile = _active.get()
    if profile is None or profile.mode == "route":
        return
    manager, split = plan["name"], plan["split"]
    window = {
        "kind": "metric_window", "rank": profile.rank, "phase": split,
        "manager": manager, "evaluation": plan["evaluation_id"], "samples": count,
        "inputs": plan["inputs"], "metrics": plan["bindings"],
        "reductions": {key: op for key, (op, _) in fields.items()},
        "states": {name: profile.updates[split, manager, name]
                   for name in plan["inputs"]},
    }
    profile.windows.append(window)
    if profile.recorder is not None:
        profile.recorder.record(window)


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
    policy = profile.policy if profile.mode in ("adaptive", "detailed") else None
    if policy is not None:
        policy.step = profile.counts[ctx.phase]
    step = Step(ctx, batch, reason, profile.mode, policy)
    profile.step = step
    try:
        if policy is not None:
            step.resume()
        yield
    except BaseException:
        step.graph["failed"] = True
        raise
    finally:
        step.switch()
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


@dataclass(slots=True)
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
        critical_paths: dict | None = None, overrides: dict | None = None,
        anomalies: bool = False,
    ) -> None:
        if mode not in {"route", "direct", "adaptive", "detailed"}:
            raise ValueError(f"Unknown profiling mode {mode!r}")
        if type(anomalies) is not bool:
            raise ValueError("Expected a boolean anomalies setting")
        if anomalies and mode != "adaptive":
            raise ValueError(f"profile.anomalies requires mode 'adaptive', got {mode!r}")
        if any(type(value) is not int for value in (initial_steps, interval, max_steps)):
            raise ValueError("Expected integer profiling step counts")
        if type(jitter) not in (float, int) or type(cuda) is not bool:
            raise ValueError("Expected numeric jitter and boolean cuda settings")
        if initial_steps < 0 or interval < 1 or not 0 <= jitter < 1 or max_steps < 1:
            raise ValueError("Invalid profiling sampling or retention settings")
        self.directory = Path(directory)
        self.mode = mode
        self.policy = CriticalPaths(critical_paths, overrides)
        self.recorder: Any = None
        self.updates: Counter[tuple] = Counter()
        self.windows: deque[dict] = deque(maxlen=max_steps)
        self.initial_steps = initial_steps
        self.interval = interval
        self.jitter = jitter
        self.cuda_requested = cuda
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
        self._times: dict[str, _Times] = {}
        self._pending_times: list[tuple[str, int, int]] = []
        self.events: deque[tuple[_Times, Any, Any]] = deque()
        # Separate rings keep a long evaluation from evicting training history.
        self.summaries: dict[str, deque[dict]] | None = {
            phase: deque(maxlen=64) for phase in ("train", "validation", "test")
        } if anomalies else None
        self.detector = new_detector() if anomalies else None
        self.alerts: deque[dict] = deque(maxlen=16)
        self.incidents = new_incidents() if anomalies else None
        self.detail: dict[str, Any] | None = None
        self.markers: list[dict[str, Any]] = []
        self.open_batch: dict[str, Any] | None = None
        self.evaluation: dict[str, Any] | None = None
        self._wait: _Frame | None = None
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
        if self.detail is not None:
            stop_detail(self)
        if self.incidents is not None:
            end_incidents(self, "session" if exc[0] is None else "error")
        elapsed = monotonic_ns() - self.start
        if self.events:
            self._drain(wait=exc[0] is None)
        if self.markers:
            poll_markers(self, final=True)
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
            "tracking": self.policy.summary(),
            "metric_windows": list(self.windows),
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
            if self.open_batch is not None:
                self.open_batch["traced"] = True
        fingerprint = step.fingerprint()
        if self.mode != "route":
            _, route, handoffs = fingerprint
            edges = tuple(
                (*handoff, edge["kind"], edge["operation"])
                for handoff, edge in zip(handoffs, graph["edges"])
            )
            if step.policy is not None:
                self.policy.learn(step, (phase, route, edges, tuple(step.before),
                                         tuple(step.dependencies), frozenset(step.selected)))
            if self.recorder is not None:
                self.recorder.compact(
                    "tensor_path", (self.rank, phase, route, edges, graph["failed"]),
                    (graph["iteration"], graph["invocation"], step.evaluation, self.counts[phase]),
                    monotonic_ns(), critical=graph["failed"],
                )
        # Partial steps cannot distinguish an unseen operation from no operation.
        # Compare their direct handoffs to the same projection of sampled steps.
        graph["new_path"] = fingerprint not in self.routes
        direct = step.fingerprint(direct=True) if graph["sample"] or graph["new_path"] else fingerprint
        if graph["sample"]:
            self.pending.discard(direct)
        if len(self.routes) < 4096:
            # Mixed coverage can reveal a new combination of known edges.
            # Only an unseen boundary projection needs a second full probe.
            if self.mode == "adaptive" and not graph["sample"] and direct not in self.routes:
                # A rare branch may never return. Sample once, then leave its
                # coverage unresolved until a later sample observes it.
                self.pending.add(direct)
                self.resample.add(phase)
            self.routes.update((fingerprint, direct))
        if self.mode == "adaptive" and len(self.steps) == self.steps.maxlen:
            # Preserve examples of sampled and uncommon paths ahead of
            # repeated partial routes, keeping the displayed order chronological.
            for index, saved in enumerate(self.steps):
                if not (saved["sample"] or saved["new_path"] or saved["failed"]):
                    del self.steps[index]
                    break
        self.steps.append(graph)

    @property
    def scope_start_ns(self) -> int:
        """Return the current task's start time before the recorder publishes its exit."""
        return self._frames.get()[-1].start

    @property
    def times(self) -> dict[str, _Times]:
        """Include all completed scopes when inspecting or exporting timing statistics."""
        if self._pending_times:
            self._flush_times()
        return self._times

    def _flush_times(self) -> None:
        # Preserve completion order for the shared quantile sampling RNG.
        for label, elapsed, child_ns in self._pending_times:
            timing = self._times.get(label)
            if timing is None:
                timing = self._times[label] = _Times()
            timing.add(elapsed, child_ns, self.quantile_rng)
        self._pending_times.clear()

    def record(
        self, status: str, ctx: ExecutionContext, error: BaseException | None,
        now: int | None = None,
    ) -> None:
        """Use the recorder's timestamp when present, or time a standalone scope."""
        if now is None:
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
            # Nested scopes inherit the component type, so track the outer wait.
            if (self.open_batch is not None and self._wait is None
                    and ctx.component_type == "data_wait"):
                self._wait = frame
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
        if frame is self._wait:
            self._wait = None
            batch = self.open_batch
            if batch is not None:
                key = "data_wait_ns" if batch["rows"] is None else "lookahead_wait_ns"
                batch[key] += elapsed
        if len(frames) > 1:
            parent = frames[-2]
            parent.children -= 1
            if parent.children == 0:
                parent.child_ns += now - parent.child_start
        if frame.children:
            frame.child_ns += now - frame.child_start
        self._pending_times.append((frame.label, elapsed, frame.child_ns))
        if len(self._pending_times) >= 4096:
            self._flush_times()
        if self.step is not None:
            self.step.exit(ctx, elapsed, status)
        if frame.event is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.events.append((self.times[frame.label], frame.event, end))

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
            timing = self.times.get(label)
            if timing is None:
                timing = self._times[label] = _Times()
            timing.add(duration, 0, self.quantile_rng)
            frames = self._frames.get()
            if frames and not frames[-1].children:
                frames[-1].child_ns += duration
