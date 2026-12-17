"""Automatic critical lineage, metric windows and compact offline comparisons."""

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist

from dl_core.diagnostics import read_events
from dl_core.diagnostics.report import compare_ranks, report_attempt
from dl_core.diagnostics.session import Session
from dl_core.execution import ExecutionContext, TrainingState, execution_scope
from dl_core.metric_managers import GenericMetricManager
from dl_core.profiling import Profiler, observe_inputs, observe_outputs, trace_step
from dl_core.profiling.profiler import _active


def _produce() -> list[torch.Tensor]:
    values = []
    for _ in range(2):
        with execution_scope(component_type="model", component_name="shared"):
            values.append(torch.randn(4))
            observe_outputs({"x": values[-1]})
    return values


def test_critical_regions_stay_pinned_and_unrelated_work_is_skipped(tmp_path: Path) -> None:
    with Profiler(tmp_path, initial_steps=1, interval=10000) as profile:
        ctx = ExecutionContext(phase="train", sink=profile.record)
        for i in range(65):
            with execution_scope(ctx, component_type="trainer"), trace_step({}):
                x, y = _produce()
                objective = (x if i != 60 else y).clone() + 2
                with execution_scope(component_type="criterion", component_name="distance"):
                    observe_inputs({"prediction": objective})
                    loss = objective.mean()
                    observe_outputs({"loss": loss})
                with execution_scope(component_type="criterion", component_name="penalty"):
                    observe_inputs({"prediction": y})
                    other = y.square().mean()
                    observe_outputs({"loss": other})
                total = loss + 0.1 * other
                with execution_scope(component_type="backward", component_name="main"):
                    observe_inputs({"loss": total})
                extra = x.square()
                with execution_scope(component_type="logger", component_name="images"):
                    observe_inputs({"example": extra})
    for i, step in enumerate(profile.steps):
        nodes = step["nodes"]
        edges = step["edges"]
        assert edges[0]["producer"] == nodes[2 if i == 60 else 1]["invocation"]
        assert {e["producer"] for e in edges if e["input"] == "loss"} == {
            nodes[3]["invocation"], nodes[4]["invocation"]
        }
    assert len(profile.policy.pinned) == 2
    assert profile.policy.traced < profile.policy.visits // 2
    assert profile.policy.evidence["unknown"] > 0


def test_reverse_walk_upstream_model_and_repeated_call(tmp_path: Path) -> None:
    with Profiler(tmp_path, initial_steps=1, interval=1000) as profile:
        ctx = ExecutionContext(phase="train", sink=profile.record)
        for i in range(5):
            with execution_scope(ctx, component_type="trainer"), trace_step({}):
                values = _produce()
                hidden = values[int(i == 4)].clone()
                with execution_scope(component_type="model", component_name="head"):
                    observe_inputs({"hidden": hidden})
                    score = hidden.sum()
                    observe_outputs({"score": score})
                with execution_scope(component_type="backward", component_name="critic"):
                    observe_inputs({"loss": score})
    step = profile.steps[-1]
    assert step["edges"][0]["producer"] == step["nodes"][2]["invocation"]
    assert step["edges"][0]["kind"] == "derived"
    assert len(profile.policy.pinned) == 1


def test_alias_inference_does_not_rediscover_mutations_or_shared_storage(tmp_path: Path) -> None:
    with Profiler(tmp_path, initial_steps=1, overrides={"stages.views": {"mode": "direct"}}) as p:
        with execution_scope(ExecutionContext(sink=p.record), component_type="trainer") as ctx:
            with trace_step({}), ctx.stage("views"):
                with execution_scope(component_type="model", component_name="encoder"):
                    x, y, z = torch.ones(4), torch.ones(4), torch.ones(4)
                    other = z.view(2, 2)
                    observe_outputs({"x": x, "y": y, "z": z, "other": other})
                y.add_(1)
                inputs = {"view": x[1:].detach(), "mutated": y[:], "shared": z[:]}
                with execution_scope(component_type="criterion"):
                    observe_inputs(inputs)
    assert [e["kind"] for e in p.steps[0]["edges"]] == ["inferred", "unknown", "unknown"]


@pytest.mark.parametrize("mode,expected", [("direct", "unknown"), ("continuous", "derived")])
def test_component_overrides(tmp_path: Path, mode: str, expected: str) -> None:
    with Profiler(tmp_path, overrides={"criterions.special": {"mode": mode}},
                  initial_steps=1, interval=500) as p:
        ctx = ExecutionContext(sink=p.record)
        for _ in range(6):
            with execution_scope(ctx, component_type="trainer"), trace_step({}):
                inputs = _produce()[0].clone()
                with execution_scope(component_type="criterion", component_name="special"):
                    observe_inputs(inputs)
    assert p.steps[-1]["edges"][0]["kind"] == expected


def test_cross_step_metric_bindings_and_cached_finalization(tmp_path: Path) -> None:
    manager = GenericMetricManager({"metrics": ["accuracy", "f1"], "num_classes": 2})
    ctx = ExecutionContext(phase="validation", state=TrainingState(evaluation_id=6))
    with Session(ctx, tmp_path, profile={"initial_steps": 1}):
        profile = _active.get()
        for _ in range(5):
            batch = {"label": torch.tensor([1, 0, 1, 0])}
            with execution_scope(component_type="trainer"), trace_step(batch):
                x, y = _produce()
                with execution_scope(component_type="metric_manager", component_name="generic"):
                    manager.update("validation", {"logits": x}, batch)
        result = manager.finalize("validation", 7)
        assert result is manager.finalize("validation", 7)
        assert len(profile.windows) == 1
        assert profile.windows[0]["states"] == {"classification": 5}
        assert profile.windows[0]["samples"] == 20
        assert set(profile.windows[0]["metrics"]) == {"accuracy", "f1"}
        assert any(e["kind"] == "derived" for e in profile.steps[-1]["edges"])
    rows = read_events(tmp_path / "diagnostics/attempt_0/ranks/rank_0")
    assert [e["evaluation"] for e in rows if e["kind"] == "tensor_path"] == [7] * 5
    window, = [e for e in rows if e["kind"] == "metric_window"]
    assert window["evaluation"] == 7 and window["reductions"]


@pytest.mark.parametrize("uneven", [False, True])
def test_compact_history_outlives_display_and_compares_repeated_calls(
    tmp_path: Path, uneven: bool,
) -> None:
    for rank in (0, 1):
        state = TrainingState()
        ctx = ExecutionContext(phase="validation", global_rank=rank, world_size=2, state=state)
        with Session(ctx, tmp_path, profile={"max_steps": 2, "initial_steps": 1}):
            for i in range(12 + (rank if uneven else 0)):
                state.iteration = 0 if uneven else i
                with execution_scope(component_type="trainer"), trace_step({}):
                    values = _produce()
                    tensor = values[int(rank == 1 and i == 6)].clone()
                    with execution_scope(component_type="criterion", component_name="objective"):
                        observe_inputs({"prediction": tensor})
    attempt = tmp_path / "diagnostics/attempt_0"
    summary = report_attempt(attempt)
    assert summary["first_divergence"] is None
    flow = summary["tensor_flow"]
    if uneven:
        assert flow["first_difference"] is None
        assert flow["window_pattern_changes"] == 1
        assert flow["first_window_change"]["input"] == "prediction"
    else:
        assert flow["differences"] == 1
        assert flow["first_difference"]["iteration"] == 6
        assert flow["first_difference"]["ranks"]["1"][0]["producer"] == 2


def test_collective_trace_skips_output_buffers_and_preserves_identity(tmp_path: Path) -> None:
    with Profiler(tmp_path, initial_steps=1) as p:
        ctx = ExecutionContext(sink=p.record)
        for _ in range(4):
            with execution_scope(ctx, component_type="trainer"), trace_step({}):
                x, y = _produce()
                p.step.collective(
                    dict(site="validation", stage=None, group="world", group_seq=1,
                         operation="all_gather"),
                    {"tensor": x.square(), "output": y},
                )
    step = p.steps[-1]
    assert step["nodes"][-1]["type"] == "collective"
    assert [edge["input"] for edge in step["edges"]] == ["tensor"]
    assert step["edges"][0]["kind"] == "derived"


def test_unknown_sources_are_never_counted_as_equal() -> None:
    row = dict(kind="tensor_path", phase="train", evaluation=0, step=1, iteration=4, seq=9,
               failed=False, route=[["batch", "batch", None], ["criterion", "a", None]],
               edges=[[None, None, 1, "x", "unknown", None]])
    flow = compare_ranks({0: [row], 1: [row]})["tensor_flow"]
    assert flow["unknown"] == 1 and flow["comparable"] == 0
    assert flow["first_difference"] is None


def test_collective_input_survives_before_step_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "diagnostics/attempt_0/ranks/rank_0"

    def all_reduce(tensor: torch.Tensor) -> None:
        report = compare_ranks({0: read_events(path)})
        rank = report["ranks"]["0"]
        assert rank["status"] == "waiting"
        assert rank["last_entered"]["seq"] < rank["last_collective_input"]["seq"]
        source, = rank["last_collective_input"]["sources"]
        assert source[0] == "tensor" and source[2:4] == ["x", "derived"]
        assert report["first_divergence"]["missing"] == [1]

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    with Session(ExecutionContext(world_size=2), tmp_path):
        with execution_scope(component_type="trainer"), trace_step({}):
            x, _ = _produce()
            dist.all_reduce(x.clone())


def test_custom_manager_marks_only_selected_outputs(tmp_path: Path) -> None:
    with Profiler(tmp_path, initial_steps=1, interval=1000) as p:
        ctx = ExecutionContext(sink=p.record)
        for _ in range(3):
            with execution_scope(ctx, component_type="trainer"), trace_step({}):
                x, _ = _produce()
                selected = x.clone()
                with execution_scope(component_type="callback", component_name="preview"):
                    pass
                unused = x.clone()
                with execution_scope(component_type="metric_manager", component_name="custom"):
                    observe_inputs({"outputs": {"logits": selected, "preview": unused}},
                                   critical_inputs={"logits"})
    assert len(p.policy.pinned) == 1
    assert [e["kind"] for e in p.steps[-1]["edges"]] == ["derived", "unknown"]


def test_dispatch_restores_user_mode_after_nested_scopes(tmp_path: Path) -> None:
    from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode

    class Passthrough(TorchDispatchMode):
        def __torch_dispatch__(
            self, func: Any, types: tuple, args: tuple = (), kwargs: dict | None = None,
        ) -> Any:
            return func(*args, **(kwargs or {}))

    with Passthrough() as outer, Profiler(tmp_path) as p:
        with execution_scope(ExecutionContext(sink=p.record), component_type="trainer"):
            with trace_step({}), Passthrough() as inner:
                _produce()
                assert _get_current_dispatch_mode() is inner
            assert _get_current_dispatch_mode() is outer
