"""P01 regression tests for progress persistence and execution identity."""

import asyncio
from dataclasses import FrozenInstanceError, replace
import gc
import json
import weakref

import pytest
import torch

from dl_core.execution import ExecutionContext, TrainingState, current_context, execution_scope


def test_checkpoint_is_independent_and_restores_live_counters() -> None:
    state = TrainingState(
        iteration=23,
        epoch=2,
        cycle_cursor=3,
        samples_seen=72,
        optimizer_steps={"a": 10, "b": 4},
        skipped_steps={"a": 1},
        accumulation_steps={"a": 1},
        accumulation_weights={"a": 2.5},
        scheduler_steps={"lr": 4},
        validation_count=3,
        test_count=1,
        evaluation_id=4,
        skipped_since_update=1,
        iterations_since_update=3,
    )
    saved = state.state_dict()
    state.optimizer_steps["a"] += 1
    assert saved["optimizer_steps"] == {"a": 10, "b": 4}

    resumed = TrainingState(optimizer_steps={"obsolete": 2})
    live = resumed.optimizer_steps
    resumed.load_state_dict(json.loads(json.dumps(saved)))
    assert resumed.state_dict() == saved
    assert (resumed.skipped_since_update, resumed.iterations_since_update) == (1, 3)
    assert live is resumed.optimizer_steps
    assert "obsolete" not in live
    resumed.load_state_dict(saved)
    saved["optimizer_steps"]["a"] = 0
    assert live["a"] == 10


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("epoch", True),
        ("iteration", 1.5),
        ("validation_count", -1),
        ("skipped_since_update", -1),
        ("iterations_since_update", False),
        ("optimizer_steps", {"a": -1}),
        ("skipped_steps", {0: 1}),
        ("accumulation_steps", {"a": torch.tensor(3)}),
        ("accumulation_weights", {"a": float("nan")}),
        ("scheduler_steps", []),
        ("logger", object()),
    ],
)
def test_corrupt_checkpoint_cannot_partially_restore(field: str, value: object) -> None:
    state = TrainingState(iteration=12, optimizer_steps={"a": 4})
    before = state.state_dict()
    invalid = TrainingState().state_dict()
    invalid[field] = value
    with pytest.raises(ValueError, match=field):
        state.load_state_dict(invalid)
    assert state.state_dict() == before


def test_checkpoint_requires_all_counters() -> None:
    state = TrainingState()
    with pytest.raises(ValueError, match="cycle_cursor"):
        state.load_state_dict({"iteration": 1})


def test_component_invocations_and_nested_stage_restore_after_exception() -> None:
    events: list[tuple[str, str | None, int, str | None]] = []

    def record(event: str, ctx: ExecutionContext, error: BaseException | None) -> None:
        assert current_context() is ctx
        events.append((event, ctx.stage_name, ctx.invocation, str(error) if error else None))

    root = ExecutionContext(
        global_rank=6, local_rank=2, world_size=8, sink=record, state=TrainingState()
    )
    assert current_context() is None
    with execution_scope(root, phase="train", batch_size=3) as batch:
        with execution_scope(component_type="model", component_name="encoder") as model:
            assert model.invocation == 1
            with pytest.raises(RuntimeError, match="forward"):
                with root.stage("features") as stage:
                    assert stage.phase == "train" and stage.batch_size == 3
                    assert stage.component_name == "encoder"
                    assert (stage.global_rank, stage.local_rank, stage.world_size) == (6, 2, 8)
                    with execution_scope(component_type="model", component_name="head"):
                        raise RuntimeError("forward")
            assert current_context() is model
        assert current_context() is batch
    assert current_context() is None
    assert events == [
        ("begin", None, 0, None),
        ("begin", None, 1, None),
        ("begin", "features", 1, None),
        ("begin", "features", 2, None),
        ("exception", "features", 2, "forward"),
        ("exception", "features", 1, "forward"),
        ("end", None, 1, None),
        ("end", None, 0, None),
    ]


def test_inactive_listener_and_independent_run_scopes() -> None:
    run_a = ExecutionContext(run_id="a")
    run_b = ExecutionContext(run_id="b")
    with execution_scope(run_a, phase="validation") as outer:
        with run_b.stage("setup") as stage:
            assert stage.run_id == "b" and not stage.phase
            with execution_scope(component_type="model") as child:
                assert child.invocation == 1
        assert current_context() is outer
        with pytest.raises(ValueError):
            with execution_scope(component_type="model") as child:
                assert child.invocation == 1
                raise ValueError("disabled")
        assert current_context() is outer
    assert current_context() is None


def test_invalid_scope_cannot_consume_an_invocation_or_modify_parent() -> None:
    with execution_scope(phase="test") as root:
        with pytest.raises(TypeError, match="component_typo"):
            with execution_scope(component_type="callback", component_typo="alias"):
                pytest.fail("invalid scope entered")
        with execution_scope(component_type="callback", callback_scope="main_rank") as child:
            assert child.invocation == 1
            assert child.callback_scope == "main_rank"
            assert child.phase == root.phase
        assert root.callback_scope is None
        assert current_context() is root


@pytest.mark.parametrize("failing_event", ["begin", "end", "exception"])
def test_listener_failure_restores_context_and_preserves_training_error(failing_event: str) -> None:
    def fail(event: str, ctx: ExecutionContext, error: BaseException | None) -> None:
        if event == failing_event:
            raise OSError("sink")

    root = ExecutionContext()
    with execution_scope(root):
        expected = RuntimeError if failing_event == "exception" else OSError
        with pytest.raises(expected):
            with execution_scope(replace(root, sink=fail)):
                if failing_event == "exception":
                    raise RuntimeError("original training error")
        assert current_context() is root


def test_explicit_async_handoff_freezes_attempt_and_iteration() -> None:
    state = TrainingState(iteration=7)
    root = ExecutionContext(run_id="r", attempt_id="first", state=state)
    with execution_scope(root, component_type="criterion") as active:
        handoff = active.snapshot()
        state.iteration += 1
        assert active.iteration == 8
    with pytest.raises(FrozenInstanceError):
        handoff.attempt_id = "changed"  # type: ignore[misc]

    async def consume(item: ExecutionContext) -> None:
        with execution_scope(item):
            await asyncio.sleep(0)
            assert current_context() is item
            assert item.attempt_id == "first" and item.iteration == 7
            assert item.state is None and item.sink is None
            assert item.component_type == "criterion" and item.invocation == 1
        assert current_context() is retry

    async def retry_task() -> None:
        with execution_scope(retry):
            task = asyncio.create_task(consume(handoff))
            await asyncio.sleep(0)
            assert current_context() is retry
            await task
            assert current_context() is retry

    retry = ExecutionContext(run_id="r", attempt_id="retry", state=state)
    asyncio.run(retry_task())
    assert current_context() is None


def test_snapshot_and_checkpoint_release_listener_and_computation_graph() -> None:
    class Listener:
        def __init__(self) -> None:
            self.result = torch.ones(1, requires_grad=True) * 2

        def __call__(self, event: str, ctx: ExecutionContext, error: BaseException | None) -> None:
            pass

    listener = Listener()
    result = weakref.ref(listener.result)
    sink = weakref.ref(listener)
    state = TrainingState(iteration=5)
    with execution_scope(state=state, sink=listener) as active:
        snapshot = active.snapshot()
        checkpoint = state.state_dict()
    del active, listener
    gc.collect()
    assert sink() is None and result() is None
    assert snapshot.iteration == checkpoint["iteration"] == 5
