"""Generic metric-state composition, independent references and recovery."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from dl_core.core.registry import METRIC_REGISTRY, METRIC_STATE_REGISTRY
from dl_core.execution.monitoring import MetricStatus
from dl_core.metric_managers import GenericMetricManager
from dl_core.metric_states import MetricState, state_outputs
from dl_core.metrics import AccuracyMetric, BaseMetric


@pytest.mark.parametrize(
    ("kind", "field", "expected"),
    [
        ("sum", "sum", 13),
        ("count", "count", 5),
        ("weighted_mean", "mean", np.average([2, 1, 3, 2, 5], weights=[1, 2, 3, 4, 5])),
        ("minimum", "min", 1),
        ("maximum", "max", 5),
        ("moments", "variance", np.var([2, 1, 3, 2, 5])),
        ("histogram", "histogram", np.histogram([2, 1, 3, 2, 5], bins=[1, 2, 4, 5])[0]),
        ("concatenation", "values", [2, 1, 3, 2, 5]),
        ("collection", "values", [2, 1, 3, 2, 5]),
    ],
)
def test_partial_batches_merge(kind: str, field: str, expected: Any) -> None:
    config = {"edges": [1, 2, 4, 5]} if kind == "histogram" else {}
    left = METRIC_STATE_REGISTRY.get(kind, config)
    right = METRIC_STATE_REGISTRY.get(kind, config)
    x = torch.tensor([2., 1., 3., 2., 5.], requires_grad=True)
    w = torch.arange(1, 6)
    for state, part in [(left, slice(0, 2)), (left, slice(2, 4)), (right, slice(4, 5))]:
        state.update({"values": x[part], "weights": w[part]})
    left.merge(right)
    result = left.resolve(left.contributions(), {field})[field]
    for item in result if isinstance(result, list) else [result]:
        assert not item.requires_grad and item.grad_fn is None
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("classes", [2, 3])
def test_global_reference_and_partial_window_restore(classes: int) -> None:
    config = {"metrics": ["accuracy", "f1", "auroc"], "num_classes": classes}
    manager = GenericMetricManager(config)
    logits = torch.tensor(
        [[1., 0., 0.], [1., 0., 0.], [0., 1., 2.], [1., 0., 2.], [0., 1., 0.]],
        requires_grad=True,
    )[:, :classes]
    labels = torch.tensor([0, 1, 2, 1, 1]) % classes
    manager.update("train", {"logits": logits[:4]}, {"label": labels[:4]})
    manager.update("test", {"logits": logits[:1]}, {"label": labels[:1]})
    manager.update("validation", {"logits": logits[:2]}, {"label": labels[:2]})
    saved = io.BytesIO()
    torch.save(manager.state_dict(), saved)
    saved.seek(0)
    manager = GenericMetricManager(config)
    manager.load_state_dict(torch.load(saved, weights_only=True))
    manager.reset_metrics("validation")
    with pytest.raises(RuntimeError, match="No global samples"):
        manager.finalize("validation", 1)
    assert manager.finalize("test", 1)["auroc"].status == MetricStatus.UNDEFINED
    manager.update("train", {"logits": logits[4:]}, {"label": labels[4:]})
    snapshot = manager.finalize("train", 2)
    predictions = logits.detach().argmax(1).numpy()
    probabilities = logits.detach().softmax(1).numpy()
    roc = probabilities[:, 1] if classes == 2 else probabilities
    assert manager.compute("train") == pytest.approx({
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="binary" if classes == 2 else "macro"),
        "auroc": roc_auc_score(labels, roc, multi_class="ovr"),
    })
    assert snapshot is manager.finalize("train", 2)
    assert snapshot["accuracy"].evaluation_id == 2 and snapshot["accuracy"].count == 5
    with pytest.raises(TypeError):
        snapshot["accuracy"] = None
    assert manager.get_logs("train")["train_f1"] == snapshot["f1"].value
    assert len(manager.states["train"]) == 2
    assert not manager.states["train"]["roc"].values["scores"][0].requires_grad


def test_metric_units_and_partial_results() -> None:
    probs = torch.tensor([[.2, .8], [.7, .3]])
    labels = torch.tensor([1, 1])
    manager = GenericMetricManager({"metrics": ["accuracy", "auc", "f1"]})
    manager.update("validation", {"probabilities": probs}, {"labels": labels})
    result = manager.finalize("validation", "first")
    assert result["accuracy"].value == .5
    assert result["f1"].value == pytest.approx(2 / 3)
    assert result["auc"].status == MetricStatus.UNDEFINED
    assert "validation_auc" not in manager.get_logs("validation")
    assert AccuracyMetric().compute(predictions=probs.numpy(), labels=labels.numpy()) == {
        "accuracy": 50.0
    }


def test_shared_preparation_and_explicit_independent_bindings() -> None:
    class Manager(GenericMetricManager):
        calls = 0

        def prepare(self, outputs: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any]:
            self.calls += 1
            return super().prepare(outputs, batch)

    manager = Manager({
        "shared": {"logits": "outputs.net.head", "labels": "batch.targets"},
        "metrics": {
            "accuracy": {},
            "f1": {},
            "second": {"type": "accuracy", "inputs": {"predictions": "outputs.other"}},
            "again": {"type": "accuracy", "inputs": {"predictions": "outputs.other"}},
            "separate": {"type": "accuracy", "bindings": {"matrix": "independent.matrix"}},
        },
        "states": {"independent": {"type": "classification"}},
    })
    labels = torch.tensor([0, 1])
    manager.update("test", {"net": {"head": torch.eye(2)}, "other": 1 - labels}, {"targets": labels})
    assert manager.compute("test") == {
        "accuracy": 1., "f1": 1., "second": 0., "again": 0., "separate": 1.,
    }
    assert manager.calls == 1
    assert len(manager.states["test"]) == 3


def test_registered_state_groups_and_output_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    class CustomState(MetricState):
        reductions = {"total": "sum"}
        calls = 0

        def accumulate(self, inputs: dict[str, Any]) -> dict[str, Any]:
            return {"total": inputs["values"].sum()}

        @state_outputs("first", "second")
        def derive(self, values: dict[str, Any]) -> dict[str, Any]:
            self.calls += 1
            return {"first": values["total"], "second": 2 * values["total"]}

        @state_outputs("unused")
        def unused(self, values: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError("Unused output group should be skipped")

    class CustomMetric(BaseMetric):
        bindings = {"first": "custom.first", "second": "custom.second"}
        outputs = ("combined", "other")

        def compute(self, inputs: dict[str, Any]) -> dict[str, Any]:
            return {"combined": sum(inputs.values()), "other": float("nan")}

    monkeypatch.setitem(METRIC_STATE_REGISTRY._components, "custom", CustomState)
    monkeypatch.setitem(METRIC_REGISTRY._components, "custom_metric", CustomMetric)
    manager = GenericMetricManager({"metrics": ["custom_metric"]})
    manager.update("train", {"values": torch.tensor([2., 3.])}, {})
    window = manager.state_dict()
    manager.load_state_dict(window)
    result = manager.finalize("train", "id")
    assert result["other"].status == MetricStatus.NON_FINITE
    assert manager.compute("train") == {"combined": 15.}
    assert manager.states["train"]["custom"].calls == 1
    monkeypatch.setattr(CustomMetric, "compute", lambda self, inputs: {"other": 0})
    with pytest.raises(ValueError, match="must return keys"):
        manager.finalize("train", "invalid")
    monkeypatch.setattr(CustomState, "derive", lambda self, values: {"first": 0})
    with pytest.raises(ValueError, match="must return"):
        manager.finalize("train", "bad-group")


def test_contract_errors_fail_instead_of_faking_zero() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        GenericMetricManager({"metrics": ["accuracy", "accuracy"]})
    with pytest.raises(ValueError, match="Unknown outputs"):
        GenericMetricManager({"metrics": {"accuracy": {"bindings": {"matrix": "classification.missing"}}}})
    with pytest.raises(ValueError, match="Invalid input"):
        GenericMetricManager({"metrics": {"accuracy": {"inputs": {"labels": "roc.labels"}}}})
    manager = GenericMetricManager({"metrics": ["accuracy"]})
    manager.update("test", {"logits": torch.eye(2)}, {})
    with pytest.raises(ValueError, match="batch.label"):
        manager.finalize("test", 1)


def test_merged_moments_preserve_small_variance_at_large_offset() -> None:
    values = torch.arange(3, dtype=torch.float64) + 1e9
    state = METRIC_STATE_REGISTRY.get("moments")
    other = METRIC_STATE_REGISTRY.get("moments")
    state.update({"values": values[:2]})
    other.update({"values": values[2:]})
    state.merge(other)
    result = state.finalize(state.contributions())
    assert float(result["variance"]) == pytest.approx(2 / 3)
    assert float(result["mean"]) == 1e9 + 1


@pytest.mark.parametrize("two_columns", [False, True])
def test_binary_roc_preserves_ranks_and_nonfinite_scores(two_columns: bool) -> None:
    manager = GenericMetricManager({"metrics": ["accuracy", "f1", "auroc"]})
    labels = torch.tensor([0., 1.])
    for split, scores in [
        ("train", torch.tensor([50., 60.])),
        ("test", torch.tensor([-torch.inf, torch.inf])),
    ]:
        logits = torch.stack([torch.zeros_like(scores), scores], 1) if two_columns else scores
        manager.update(split, {"logits": logits}, {"label": labels})
    assert manager.compute("train")["auroc"] == 1.
    results = manager.finalize("test", 2)
    assert all(item.status == MetricStatus.NON_FINITE for item in results.values())


def test_threshold_before_sigmoid_and_preserve_nonfinite_multiclass_logits() -> None:
    manager = GenericMetricManager({"metrics": ["accuracy", "f1", "auroc"]})
    logits = torch.tensor([-1e-9, 1e-9])
    manager.update("train", {"logits": logits}, {"label": torch.tensor([0, 1])})
    assert manager.compute("train") == {"accuracy": 1., "f1": 1., "auroc": 1.}
    matrix = torch.eye(3)
    matrix[0, 2] = -torch.inf
    manager.update("test", {"logits": matrix}, {"label": torch.arange(3)})
    results = manager.finalize("test", 3)
    assert all(item.status == MetricStatus.NON_FINITE for item in results.values())


def test_opt_in_binary_histogram_auroc_uses_only_fixed_counts() -> None:
    manager = GenericMetricManager({
        "metrics": {"auroc": {}, "approx": {"type": "auroc", "bins": 4}},
    })
    scores = torch.tensor([0., .1, .2, .45, .5, .55, 1.])
    labels = torch.tensor([0, 1, 0, 0, 1, 0, 1])
    for part in [slice(None, 4), slice(4, None)]:
        manager.update("train", {"probabilities": scores[part]}, {"label": labels[part]})
    result = manager.compute("train")
    assert result["auroc"] == pytest.approx(roc_auc_score(labels, scores))
    assert result["approx"] == pytest.approx(roc_auc_score(labels, (scores * 4).long().clamp_max(3)))
    assert result["approx"] != result["auroc"]
    assert manager.states["train"]["roc_histogram"].values["histogram"].shape == (2, 4)
    with pytest.raises(ValueError, match="bins"):
        GenericMetricManager({"metrics": {"auroc": {"bins": 1}}})
