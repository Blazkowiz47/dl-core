"""Invocation lineage, coverage and timing checks for ordinary trainer scopes."""

import asyncio
import gc
import json
from pathlib import Path
import weakref

import pytest
import torch

from dl_core.core.base_criterion import BaseCriterion
from dl_core.core.base_model import BaseModel
from dl_core.diagnostics import read_events
from dl_core.diagnostics.session import Session
from dl_core.execution import ExecutionContext, execution_scope
from dl_core.profiling import (
    Profiler, merge_reports, observe_inputs, observe_outputs, trace_step,
)
from dl_core.profiling.lineage import Step


class _Producer(BaseModel):
    inputs = ["x"]
    outputs = ["features"]

    def compute_forward(self, batch_data: dict, **kwargs: object) -> dict:
        return {"features": batch_data["x"].square()}


class _Loss(BaseCriterion):
    inputs = ["prediction"]

    def compute_loss(self, predictions: dict, **kwargs: object) -> dict:
        return {"loss": predictions["prediction"].sum()}


def test_session_captures_live_contract_calls_and_releases_graph(tmp_path: Path) -> None:
    model, criterion = _Producer({}), _Loss({})
    model.instance_name = "encoder"
    batch = {"x": torch.ones(3, requires_grad=True)}
    with Session(ExecutionContext(attempt_id="capture"), tmp_path):
        with execution_scope(phase="train", component_type="trainer", component_name="train_step") as ctx:
            with trace_step(batch), ctx.stage("objective"):
                x = model(batch)["features"]
                result = criterion({"prediction": x[1:] * 2})
                assert result["loss"].item() == 4
                with execution_scope(component_type="backward", component_name="main"):
                    result["loss"].backward()
                assert batch["x"].grad.tolist() == [0, 4, 4]
                ref = weakref.ref(x)
                del x, result
                gc.collect()
                assert ref() is None
    attempt = tmp_path / "diagnostics/attempt_capture"
    graph = json.loads((attempt / "execution_graph.json").read_text())
    step, = graph["ranks"][0]["steps"]
    assert step["coverage"] == "extended" and step["scalar_conversions"] == 1
    _, producer, consumer, backward = step["nodes"]
    assert producer["name"] == "encoder" and producer["stage"] == "objective"
    assert consumer["type"] == "criterion" and backward["type"] == "backward"
    assert step["edges"] == [
        {"producer": 0, "output": "x", "consumer": producer["invocation"],
         "input": "x", "kind": "direct", "operation": None},
        {"producer": producer["invocation"], "output": "features",
         "consumer": consumer["invocation"], "input": "prediction",
         "kind": "derived", "operation": "aten.mul.Tensor"},
    ]


def test_adaptive_same_order_change_and_periodic_sampling(tmp_path: Path) -> None:
    with Profiler(tmp_path, initial_steps=1, interval=5, jitter=0) as profile:
        ctx = ExecutionContext(sink=profile.record)
        for index, choice in enumerate([0, 0, 1, 1, 0, 1]):
            phase = "validation" if index == 5 else "train"
            with execution_scope(ctx, phase=phase, component_type="trainer"), trace_step({}):
                values = []
                for _ in range(2):
                    with execution_scope(component_type="model", component_name="same"):
                        values.append(torch.ones(2))
                        observe_outputs({"x": values[-1]})
                with execution_scope(component_type="criterion", component_name="loss"):
                    observe_inputs({"prediction": values[choice]})
    steps = list(profile.steps)
    assert [s["sample"] for s in steps] == [
        "initial", None, None, "discovery", "periodic", "initial",
    ]
    assert steps[2]["new_path"] and steps[2]["coverage"] == "partial"
    assert not steps[1]["new_path"] and steps[1]["coverage"] == "partial"
    assert steps[2]["edges"][0]["producer"] == steps[2]["nodes"][2]["invocation"]


def test_simple_operations_preserve_sources_and_structured_fallback(tmp_path: Path) -> None:
    with Profiler(tmp_path, mode="detailed") as profile:
        ctx = ExecutionContext(sink=profile.record)
        with execution_scope(ctx, component_type="trainer"), trace_step({}):
            with execution_scope(component_type="model"):
                x, y = torch.ones(4), torch.arange(4.0)
                observe_outputs({"x": x, "nested": [y]})
            scaled = x.square() * 2
            combined = scaled + y
            values, indices = combined.max(dim=0)
            uncertain = scaled + torch.ones(4)
            x.add_(1)
            changed = x.clone()
            with execution_scope(component_type="criterion"):
                observe_inputs({"scaled": scaled, "pair": [values, indices],
                                "uncertain": uncertain, "changed": changed})
    step, = profile.steps
    assert [(e["input"], e["output"], e["kind"]) for e in step["edges"]] == [
        ("scaled", "x", "derived"),
        ("pair[0]", "nested[0]", "derived"), ("pair[0]", "x", "derived"),
        ("pair[1]", "nested[0]", "derived"), ("pair[1]", "x", "derived"),
        ("uncertain", "x", "ambiguous"), ("changed", "x", "mutated"),
    ]


def test_alias_mutation_mixed_sources_and_missing_operations(tmp_path: Path) -> None:
    with Profiler(tmp_path, mode="detailed") as profile:
        ctx = ExecutionContext(sink=profile.record)
        with execution_scope(ctx, component_type="trainer"), trace_step({}):
            with execution_scope(component_type="model", component_name="</script>"):
                x, y, z = torch.ones(3), torch.ones(3), torch.ones(3)
                observe_outputs({"x": x, "y": y, "z": z, "also_z": z})
            view = x[1:].detach()
            combined = torch.cat([x, y])
            y.add_(1)
            with execution_scope(component_type="optimizer"):
                missing = x + 2
                x.sum().item()
            with execution_scope(component_type="metric_manager"):
                observe_inputs({"nested": [view, combined, y, z, missing]})
    step, = profile.steps
    assert step["scalar_conversions"] == 0
    assert [(e["input"], e["output"], e["kind"]) for e in step["edges"]] == [
        ("nested[0]", "x", "alias"), ("nested[1]", "x", "derived"),
        ("nested[1]", "y", "derived"), ("nested[2]", "y", "mutated"),
        ("nested[3]", "also_z", "ambiguous"), ("nested[3]", "z", "ambiguous"),
        ("nested[4]", None, "unknown"),
    ]
    html = (tmp_path / "execution_graph.html").read_text()
    assert html.count("</script>") == 1
    assert "Timeline" in html and "Tensor flow" in html


def test_rare_branch_cannot_force_continuous_dispatch(tmp_path: Path) -> None:
    with Profiler(tmp_path, initial_steps=1, interval=1000, jitter=0, max_steps=4) as profile:
        ctx = ExecutionContext(phase="train", sink=profile.record)
        for i in range(100):
            with execution_scope(ctx, component_type="trainer"), trace_step({}):
                with execution_scope(component_type="model", component_name="rare" if i == 1 else "common"):
                    pass
    assert profile.detailed["train"] == 2
    assert profile.steps[1]["coverage"] == "partial"
    assert profile.steps[2]["sample"] == "discovery"
    graph = json.loads((tmp_path / "execution_graph.json").read_text())["ranks"][0]
    assert graph["pending_phases"] == ["train"]
    assert graph["omitted_steps"] == 96


def test_stale_identity_is_never_a_producer() -> None:
    tensor = torch.ones(2)
    step = Step(ExecutionContext(), {"x": tensor}, None, "direct")
    source = step.sources[id(tensor)]
    del tensor
    assert source.ref() is None
    # Force the lookup collision deterministically, independent of the allocator.
    replacement = torch.zeros(2)
    step.sources[id(replacement)] = source
    assert step._lookup(replacement) is None


def test_failed_step_restores_dispatch_and_does_not_leak_inputs(tmp_path: Path) -> None:
    x = torch.ones(1)
    with Profiler(tmp_path, mode="detailed", max_steps=2) as profile:
        ctx = ExecutionContext(sink=profile.record)
        with pytest.raises(RuntimeError, match="failure"):
            with execution_scope(ctx, component_type="trainer"), trace_step({"x": x}):
                raise RuntimeError("failure")
        assert profile.step is None and not profile._frames.get()
        with execution_scope(ctx, component_type="trainer"), trace_step({}):
            with execution_scope(component_type="criterion"):
                observe_inputs({"x": x})
    assert profile.steps[0]["failed"]
    assert profile.steps[1]["edges"][0]["kind"] == "unknown"


def test_recorder_and_profiler_share_scope_clock_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([0, 10, 20, 40, 80, 100])
    monkeypatch.setattr("dl_core.diagnostics.session.monotonic_ns", ticks.__next__)
    with pytest.raises(RuntimeError, match="failed"):
        with Session(ExecutionContext(), tmp_path):
            with execution_scope(component_type="trainer"), trace_step({}):
                with execution_scope(component_type="model", component_name="head"):
                    raise RuntimeError("failed")
    folder = tmp_path / "diagnostics/attempt_0/ranks/rank_0"
    begin, error = [row for row in read_events(folder) if row.get("component_name") == "head"]
    graph = json.loads((folder / "execution_graph.json").read_text())
    node = graph["ranks"][0]["steps"][0]["nodes"][1]
    assert begin["time_ns"] == node["start_ns"] == 20
    assert error["critical"] and error["duration_ns"] == node["duration_ns"] == 20
    times = json.loads((folder / "performance.json").read_text())["ranks"][0]["components"]
    assert times["model:head"]["inclusive_ns"] == 20
    assert times["session"]["exclusive_ns"] == 30


def test_timing_batches_are_bounded_and_live_reads_include_pending_scopes(tmp_path: Path) -> None:
    with Profiler(tmp_path) as profile:
        ctx = ExecutionContext(component_type="model", component_name="encoder")
        for i in range(4097):
            profile.record("begin", ctx, None, i * 10)
            profile.record("end", ctx, None, i * 10 + 7)
        assert len(profile._pending_times) == 1
        timing = profile.times["model:encoder"]
        assert timing.count == 4097 and timing.inclusive_ns == 4097 * 7
        assert len(timing.samples) == 1024
        assert not profile._pending_times
    assert profile.times["model:encoder"].count == 4097


def test_nested_rank_timing_and_async_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([0, 10, 20, 40, 70, 80, 0, 10, 20, 50, 90, 100])
    monkeypatch.setattr("dl_core.profiling.profiler.monotonic_ns", lambda: next(ticks))
    for rank in (0, 1):
        with Profiler(tmp_path / f"ranks/rank_{rank}") as profile:
            ctx = ExecutionContext(sink=profile.record, global_rank=rank, world_size=2)
            with execution_scope(ctx, component_type="trainer", component_name="step"):
                with execution_scope(component_type="data_wait", component_name="train"):
                    pass
                for status in ("return", "complete"):
                    profile.collective({"status": status, "operation": "reduce", "duration_ns": 5})
        if rank == 0:
            assert json.loads((tmp_path / "performance.json").read_text())["missing_ranks"] == [1]
    performance = merge_reports(tmp_path)
    assert performance["slowest_rank"] == 1 and not performance["missing_ranks"]
    slowest = performance["slowest_by_component"]
    assert slowest["trainer:step"]["inclusive_ns"] == 80
    assert slowest["trainer:step"]["exclusive_ns"] == 45
    assert slowest["data_wait:train"]["p95_ns"] == 30
    assert slowest["communication:reduce"]["count"] == 1
    assert slowest["trainer:step"]["cuda_ms"] is None


def test_cuda_sample_drains_only_after_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    waits = []

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            assert enable_timing

        def record(self) -> None:
            pass

        def query(self) -> bool:
            return False

        def synchronize(self) -> None:
            waits.append(self)

        def elapsed_time(self, other: object) -> float:
            return 1.25

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with Profiler(tmp_path, cuda=True, initial_steps=1) as profile:
        ctx = ExecutionContext(sink=profile.record)
        for _ in range(2):
            with execution_scope(ctx, component_type="trainer"), trace_step({}):
                with execution_scope(component_type="model", component_name="encoder"):
                    pass
        assert waits == []
    assert len(waits) == 1
    summary = profile.times["model:encoder"].summary()
    assert summary["cuda_samples"] == 1 and summary["cuda_ms"] == 1.25


def test_cuda_timing_on_current_stream(tmp_path: Path) -> None:
    """Bracket the profiler's event pair with independent CUDA timings."""
    if not torch.cuda.is_available():
        pytest.skip("requires one CUDA device")
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.ones(1024, 1024, device="cuda")
        x.sin_()  # Load the kernel before measuring it.
        outer_start, start, end, outer_end = (
            torch.cuda.Event(enable_timing=True) for _ in range(4)
        )
        with Profiler(tmp_path, cuda=True) as profile:
            ctx = ExecutionContext(sink=profile.record)
            with execution_scope(ctx, component_type="trainer"), trace_step({}):
                outer_start.record()
                with execution_scope(component_type="model", component_name="encoder"):
                    start.record()
                    for _ in range(16):
                        x.sin_()
                    end.record()
                outer_end.record()
        outer_end.synchronize()

    report = json.loads((tmp_path / "performance.json").read_text())["ranks"][0]
    assert report["cuda_enabled"] and report["pending_cuda_events"] == 0
    timing = report["components"]["model:encoder"]
    assert timing["cuda_samples"] == 1
    # Compare nested intervals on the same stream, allowing one microsecond
    # for event resolution without assuming a particular GPU or host latency.
    inner_ms = start.elapsed_time(end)
    outer_ms = outer_start.elapsed_time(outer_end)
    assert inner_ms > 0
    assert inner_ms - 0.001 <= timing["cuda_ms"] <= outer_ms + 0.001


def test_overlapping_tasks_exclude_the_union_of_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([0, 5, 10, 20, 40, 80, 90, 100])
    monkeypatch.setattr("dl_core.profiling.profiler.monotonic_ns", lambda: next(ticks))

    async def observe(name: str) -> None:
        with execution_scope(component_type="callback", component_name=name):
            await asyncio.sleep(0)

    async def concurrent() -> None:
        await asyncio.gather(observe("first"), observe("second"))

    with Profiler(tmp_path) as profile:
        with execution_scope(ExecutionContext(sink=profile.record)):
            asyncio.run(concurrent())
    assert profile.times["callback:first"].inclusive_ns == 30
    assert profile.times["callback:second"].inclusive_ns == 60
    assert profile.times["session"].exclusive_ns == 15
