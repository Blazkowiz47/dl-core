"""Offline coverage of synthetic sample generation and disposable real steps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from dl_core.contracts import (
    BatchDim,
    ClassLabelSpec,
    ConfigDim,
    Dim,
    ListSpec,
    MaskSpec,
    StringSpec,
    TensorSpec,
    TokenSpec,
)
from dl_core.core import DATASET_REGISTRY, MODEL_REGISTRY, TRAINER_REGISTRY
from dl_core.core.base_dataset import BaseWrapper
from dl_core.core.base_model import BaseModel
from dl_core.core.iteration_trainer import Trainer
from dl_core.dataset_inspect import main as inspect_main
from dl_core.smoke import main as smoke_main
from dl_core.synthetic import SyntheticDataset


class _Unimplemented(BaseWrapper):
    outputs = {
        "pixels": TensorSpec(shape=(ConfigDim("width"),), dtype=torch.float32),
        "label": ClassLabelSpec(),
    }
    batch_size_key = "pixels"

    def __init__(self, config: dict) -> None:
        raise AssertionError("synthetic mode opened the real dataset")


def test_seeded_constraints_and_collation(monkeypatch: pytest.MonkeyPatch) -> None:
    length = Dim("L", min=5, max=8, multiple_of=2)

    class Tokens(_Unimplemented):
        outputs = {
            "tokens": TokenSpec(shape=(length,)),
            "mask": MaskSpec(shape=("L",)),
            "views": ListSpec(item=TensorSpec((length // 2,), torch.float32), length=2),
            "label": ClassLabelSpec(),
            "path": StringSpec(),
        }
        batch_size_key = "views"

    monkeypatch.setitem(DATASET_REGISTRY._components, "offline", Tokens)
    dataset = SyntheticDataset({"name": "offline", "seed": 91, "vocab_size": 11, "num_classes": 3})
    batch = dataset.batch("train")
    assert torch.equal(batch["tokens"], dataset.batch("train")["tokens"])
    assert batch["tokens"].shape == batch["mask"].shape == (4, 6)
    assert batch["mask"].dtype == torch.bool
    assert batch["tokens"].min() >= 0 and batch["tokens"].max() < 11
    assert batch["label"].min() >= 0 and batch["label"].max() < 3
    assert len(batch["path"]) == 4
    assert len(batch["views"]) == 2 and batch["views"][0].shape == (4, 3)
    assert dataset.get_batch_size(batch) == 4


def test_coupled_fields_override(monkeypatch: pytest.MonkeyPatch) -> None:
    class Coupled(_Unimplemented):
        outputs = {"pixels": TensorSpec((1,), torch.long), "label": ClassLabelSpec()}

        @classmethod
        def generate_synthetic_sample(
            cls, config: dict, *, index: int, generator: torch.Generator
        ) -> dict:
            value = torch.randint(0, config["num_classes"], (1,), generator=generator)
            return {"pixels": value, "label": int(value.item())}

    monkeypatch.setitem(DATASET_REGISTRY._components, "offline", Coupled)
    dataset = SyntheticDataset({"name": "offline", "num_classes": 4})
    batch = dataset.batch("train")
    assert torch.equal(batch["pixels"][:, 0], batch["label"])
    monkeypatch.setattr(Coupled, "generate_synthetic_sample", staticmethod(
        lambda config, **kwargs: {"pixels": torch.tensor([0]), "label": 4}
    ))
    with pytest.raises(ValueError, match=r"outputs.label.*phase=train.*invocation=1"):
        dataset.batch("train")


def test_missing_metadata_and_custom_collation_never_open_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Incomplete(_Unimplemented):
        outputs = ["pixels"]

    monkeypatch.setitem(DATASET_REGISTRY._components, "offline", Incomplete)
    dataset = SyntheticDataset({"name": "offline"})
    with pytest.raises(ValueError, match="outputs.pixels.*missing type metadata"):
        dataset.batch("train")
    monkeypatch.setattr(Incomplete, "collate_fn", lambda self, samples: {})
    with pytest.raises(ValueError, match="custom collation"):
        dataset.batch("train")


@pytest.fixture
def experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list]:
    """Use a local linear model and record phases, modes and updated parameters."""
    events = []

    class Model(BaseModel):
        inputs = {"pixels": TensorSpec((BatchDim(), 3), torch.float32)}
        outputs = ["logits", "probabilities"]

        def __init__(self, config: dict[str, Any]) -> None:
            super().__init__(config)
            self.head = torch.nn.Linear(3, 2)

        def compute_forward(self, batch_data: dict) -> dict:
            logits = self.head(batch_data["pixels"])
            return {"logits": logits, "probabilities": logits.softmax(1)}

    class Probe(Trainer):
        def preprocess_batch(self, batch_data: dict, split: str) -> dict:
            model = self.models["head"]
            events.append((split, model.training, model.head.weight.detach().clone()))
            return batch_data

    monkeypatch.setitem(DATASET_REGISTRY._components, "offline", _Unimplemented)
    monkeypatch.setitem(MODEL_REGISTRY._components, "offline_model", Model)
    monkeypatch.setitem(TRAINER_REGISTRY._components, "offline_probe", Probe)
    config = {
        "runtime": {"output_dir": str(tmp_path / "persistent")},
        "dataset": {"name": "offline", "width": 3, "classes": ["a", "b"], "auto_split": False},
        "models": {"head": {"type": "offline_model", "num_classes": 2}},
        "trainer": {
            "experiment": {
                "type": "offline_probe", "iterations": "${runtime.steps_per_epoch * 2}",
            },
        },
        "criterions": {"objective": {"type": "crossentropy"}},
        "optimizers": {"update": {"type": "sgd", "lr": 0.1}},
        "metric_managers": {"scores": {"type": "generic", "metrics": ["accuracy", "f1"]}},
        "schedulers": {"decay": {"type": "cosine", "T_max": "${runtime.total_iterations}"}},
        "callbacks": {"tracker": {"type": "must_not_be_started"}},
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, events


def test_synthetic_cli_exercises_disposable_steps(
    experiment: tuple[Path, list], capsys: pytest.CaptureFixture[str],
) -> None:
    path, events = experiment
    args = ["--config", str(path), "--synthetic"]
    state = torch.random.get_rng_state()
    assert inspect_main(args) == 0
    assert "real split sizes unknown" in capsys.readouterr().out
    assert smoke_main(args) == 0
    output = capsys.readouterr().out
    assert "runtime.steps_per_epoch" in output
    assert "Trainer: experiment -> offline_probe" in output
    assert "Observed: criterions.objective, metric_managers.scores, models.head, optimizers.update" in output
    assert "Unobserved: schedulers.decay" in output
    assert output.count("accuracy:") == output.count("f1:") == 3
    assert [(phase, mode) for phase, mode, _ in events] == [
        ("train", True), ("validation", False), ("test", False),
    ]
    assert not torch.equal(events[0][2], events[1][2])
    assert torch.equal(events[1][2], events[2][2])
    assert smoke_main([*args, "--split", "validation"]) == 0
    assert "Unobserved: optimizers.update, schedulers.decay, test_step, train_step" in capsys.readouterr().out
    assert len(events) == 4 and torch.equal(events[0][2], events[-1][2])
    assert torch.equal(state, torch.random.get_rng_state())
    assert not (path.parent / "persistent").exists()


def test_only_invoked_components_are_reported_as_observed(
    experiment: tuple[Path, list], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path, _ = experiment

    def predict_only(self: Trainer, batch_data: dict) -> dict:
        return self.models["head"](batch_data)

    probe = TRAINER_REGISTRY.get_class("offline_probe")
    monkeypatch.setattr(probe, "validation_step", predict_only)
    assert smoke_main(["--config", str(path), "--synthetic", "--split", "validation"]) == 0
    output = capsys.readouterr().out
    assert "Observed: metric_managers.scores, models.head, validation_step" in output
    assert "Unobserved: criterions.objective, optimizers.update" in output


def test_real_cli_uses_actual_loader_and_never_falls_back(
    experiment: tuple[Path, list], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path, events = experiment

    class Real(BaseWrapper):
        outputs = _Unimplemented.outputs

        @property
        def file_extensions(self) -> list[str]:
            return []

        def get_file_list(self, split: str) -> list[dict]:
            return [{"label": 1}, {"label": 0}] if split == "train" else []

        def transform(self, file_dict: dict, split: str) -> dict:
            return {"pixels": torch.ones(3), **file_dict}

    monkeypatch.setitem(DATASET_REGISTRY._components, "offline", Real)
    args = ["--config", str(path)]
    assert smoke_main(args) == 0
    output = capsys.readouterr().out
    assert "pixels: tensor(shape=[2, 3]" in output
    assert "optimizers.update, schedulers.decay, train_step" in output
    assert "Unobserved: test_step, validation_step" in output
    assert [phase for phase, _, _ in events] == ["train"]
    with pytest.raises(SystemExit, match="2"):
        smoke_main([*args, "--split", "test"])
    assert "No DataLoader available" in capsys.readouterr().err
    assert len(events) == 1
