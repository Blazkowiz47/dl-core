"""Worker log formatting inside and outside ordinary training."""

import logging
import os
import warnings

import pytest
import torch.distributed as dist

from dl_core.execution import ExecutionContext, TrainingState, execution_scope
from dl_core.utils.logging.logger import RankFilter, RankFormatter, _suppress_third_party_logs


def test_log_context_follows_scope_progress_and_async_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the execution rank and step without consulting a process group."""
    monkeypatch.setattr(dist, "is_initialized", lambda: pytest.fail("queried process group"))
    monkeypatch.setenv("RANK", "2")
    state = TrainingState(iteration=11)
    run = ExecutionContext(
        state=state, attempt_id="retry", global_rank=6, local_rank=2, world_size=8
    )
    formatter = RankFormatter("%(rank_info)s%(message)s")
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "batch %d", (7,), None)
    with execution_scope(run, phase="train"):
        with run.stage("features"):
            with execution_scope(component_type="model", component_name="encoder") as call:
                expected = (
                    "[RANK 6] [attempt=retry phase=train iteration=11 stage=features "
                    "component=model.encoder invocation=1] batch 7"
                )
                assert formatter.format(record) == expected
                snapshot = call.snapshot()
        state.iteration += 1
        assert formatter.format(record) == "[RANK 6] [attempt=retry phase=train iteration=12] batch 7"
    with execution_scope(snapshot):
        assert formatter.format(record) == expected
    assert record.msg == "batch %d" and record.args == (7,)


def test_unscoped_and_standalone_logging_preserves_dynamic_rank_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not label a standalone model as ordinary training or change rank filtering."""
    formatter = RankFormatter("%(rank_info)s%(message)s")
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "ready", (), None)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.delenv("RANK", raising=False)
    assert RankFilter().filter(record)
    assert formatter.format(record) == "ready"
    with execution_scope(component_type="model", component_name="policy"):
        assert formatter.format(record) == "ready"

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setenv("RANK", "5")
    assert not RankFilter().filter(record)
    assert RankFilter(filter_none=True).filter(record)
    assert formatter.format(record) == "[RANK 5] ready"
    with execution_scope(phase="validation", global_rank=5):
        assert formatter.format(record) == "[RANK 5] [phase=validation iteration=0] ready"
    assert formatter.format(record) == "[RANK 5] ready"


def test_log_setup_preserves_explicit_nccl_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only choose a default NCCL debug level when none is configured."""
    with warnings.catch_warnings():
        monkeypatch.setenv("NCCL_DEBUG", "INFO")
        _suppress_third_party_logs()
        assert os.environ["NCCL_DEBUG"] == "INFO"
        monkeypatch.delenv("NCCL_DEBUG")
        _suppress_third_party_logs()
        assert os.environ["NCCL_DEBUG"] == "WARN"
