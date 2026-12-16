"""Tests for direct training-worker configuration and signal handling."""

from collections.abc import Callable
import logging
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest

from dl_core import worker


def test_worker_uses_runtime_log_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct worker launches should honor the documented runtime key."""
    config_path = tmp_path / "run.yaml"
    config_path.write_text("runtime:\n  log_level: WARNING\n", encoding="utf-8")
    levels: list[str] = []
    trainer = SimpleNamespace(
        artifact_manager=SimpleNamespace(get_logs_dir=lambda: tmp_path),
        run=lambda: None,
    )

    monkeypatch.setattr(sys, "argv", ["dl-train-worker", "-c", str(config_path)])
    monkeypatch.setattr(worker, "load_builtin_components", lambda: None)
    monkeypatch.setattr(worker, "load_local_components", lambda path: None)
    monkeypatch.setattr(worker, "setup_logging", lambda level, *args: levels.append(level))
    monkeypatch.setattr(worker, "_configure_torch_sharing_strategy", lambda logger: None)
    monkeypatch.setattr(worker, "_install_signal_handlers", lambda logger, trainer: None)
    monkeypatch.setattr(worker.TRAINER_REGISTRY, "get", lambda *args: trainer)

    assert worker.main() == 0
    assert levels == ["WARNING", "WARNING"]


@pytest.mark.parametrize("case", ["active", "closed", "setup", "rl", "interrupt"])
def test_worker_signals_only_queue_preemption_on_first_active_sigterm(
    monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """Invoke captured handlers directly without sending real process signals."""
    handlers: dict[int, Callable[[int, object | None], None]] = {}
    events: list[str] = []
    trainer = SimpleNamespace(stop_training=False)
    monkeypatch.setattr(worker.signal, "signal", handlers.__setitem__)
    monkeypatch.setenv(worker._INTERRUPT_ENV_KEY, "")
    monkeypatch.setattr(worker.dist, "is_available", lambda: events.append("check") or True)
    monkeypatch.setattr(worker.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(worker.dist, "destroy_process_group", lambda: events.append("destroy"))
    worker._install_signal_handlers(logging.getLogger(__name__), trainer)

    # Recovery is created during setup, after the worker installs its handlers.
    if case == "setup":
        trainer.recovery = None
    elif case != "rl":
        trainer.recovery = SimpleNamespace(
            _closed=case == "closed",
            request=lambda *, urgent: events.append("urgent" if urgent else "routine"),
        )

    if case == "active":
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        assert events == ["urgent"]
        assert trainer.stop_reason == "preemption"
        assert trainer.stop_training is True
        assert os.environ[worker._INTERRUPT_ENV_KEY] == ""
        events.clear()

    signum = signal.SIGINT if case == "interrupt" else signal.SIGTERM
    with pytest.raises(KeyboardInterrupt, match=signum.name):
        handlers[signum](signum, None)
    assert events == ["check", "destroy"]
    assert os.environ[worker._INTERRUPT_ENV_KEY] == signum.name
    if case != "active":
        assert trainer.stop_training is False
        assert not hasattr(trainer, "stop_reason")
