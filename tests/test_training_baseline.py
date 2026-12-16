"""P01 and P07 regression anchors for ordinary training at revision 40a8429."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dl_core.accelerators.cpu import CPUAccelerator
from dl_core.core import BaseTrainer, Trainer
from dl_core.execution import current_context


@pytest.fixture
def baseline(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the repository-only harness regardless of pytest's entry point."""
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "scripts")
    import benchmark_training_baseline

    return benchmark_training_baseline


@pytest.mark.parametrize("drop", [False, True])
def test_pending_window_is_flushed_or_dropped(baseline: ModuleType, drop: bool) -> None:
    data = baseline.batches(baseline.SEED, alternating=False, wide=False)
    result = baseline.run_fixture(data, alternating=False, drop=drop)
    expected = [(4, "main", 0.033203125), (8, "main", -0.00048828125)]
    if not drop:
        expected.append((10, "main", -0.0198974609375))
    assert result["updates"] == expected
    assert result["losses"][0] == 0.1953125
    assert result["losses"][-1] == 0.04872143268585205
    baseline.check_reference(result, baseline.reference(data, alternating=False, drop=drop))


def test_alternating_scopes_preserve_outputs_and_actual_updates(baseline: ModuleType) -> None:
    data = baseline.batches(baseline.SEED, alternating=True, wide=False)
    expected = baseline.reference(data, alternating=True)
    before = current_context()
    losses = None
    for mode in baseline.MODES:
        result = baseline.run_fixture(data, alternating=True, mode=mode)
        errors = baseline.check_reference(result, expected)
        assert all(group["bitwise"] for group in errors.values())
        assert current_context() is before
        assert result["events"] == (2 + 2 * 40 * 8 if mode == "logging" else 0)
        if mode == "plain":
            losses = result["losses"]
        assert result["losses"] == losses
        assert len(losses) == 42
        assert [step for step, name, _ in result["updates"] if name == "discriminator"] == list(
            range(4, 41, 4)
        )
        assert result["updates"][-2:] == [
            (40, "discriminator", -0.02491045743227005),
            (40, "generator", -0.0703125),
        ]


def test_reference_detects_a_missing_update_and_bad_parameters(baseline: ModuleType) -> None:
    data = baseline.batches(baseline.SEED, alternating=False, wide=False)
    expected = baseline.reference(data, alternating=False)
    result = baseline.run_fixture(data, alternating=False)
    with pytest.raises(AssertionError, match="update trace"):
        baseline.check_reference({**result, "updates": result["updates"][:-1]}, expected)
    result["weights"]["main"].add_(0.125)
    with pytest.raises(AssertionError, match="parameter mismatch"):
        baseline.check_reference(result, expected)


def test_shared_epoch_order_and_legacy_checkpoint_consumers(tmp_path: Path) -> None:
    """Compare the shared loop with the common callback order recorded at 40a8429."""
    baseline_hooks = [
        "on_training_start", "on_epoch_start", "on_train_start", "on_train_end",
        "on_validation_start", "on_validation_end", "on_test_start", "on_test_end",
    ]
    trainer = Trainer({
        "runtime": {"output_dir": str(tmp_path)},
        "trainer": {"probe": {
            "epochs": 1, "skip_baseline_eval": True, "checkpoint_frequency": None,
        }},
    })
    trainer.accelerator = CPUAccelerator({})
    trainer.callbacks = Mock(callbacks=[])
    trainer.dataset_wrapper = SimpleNamespace(set_epoch=Mock())
    trainer.data_loader = {
        split: [{"image": torch.ones(1, 1)}] for split in ("train", "validation", "test")
    }
    trainer.train_step = Mock(return_value={"loss": torch.tensor(1.0)})
    trainer.validation_epoch = Mock(return_value={"loss": 2.0})
    trainer.test_epoch = Mock(return_value={"loss": 3.0})
    trainer.perform_training()
    observed = [call[0] for call in trainer.callbacks.method_calls if call[0] in baseline_hooks]
    assert observed == baseline_hooks
    assert trainer.state.iteration == trainer.state.epoch == 1
    assert trainer.callbacks.on_iteration_end.call_count == 1
    assert trainer.callbacks.on_snapshot.call_count == 3

    trainer.models = {"main": torch.nn.Identity()}
    trainer.criterions = {"mse": torch.nn.MSELoss()}
    trainer.optimizers = {"main": Mock()}
    trainer.schedulers = {"main": Mock()}
    payload = BaseTrainer._build_checkpoint_payload(trainer, 1)
    assert {
        "epoch", "train_metrics", "test_metrics", "config", "best_metric",
        "epochs_no_improvement", "global_step", "models_state_dict",
        "criterion_mse_state_dict", "optimizer_main_state_dict", "scheduler_main_state_dict",
    } <= payload.keys()
    assert payload["models_state_dict"] == {"main": {}}
