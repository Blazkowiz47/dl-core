"""Boundary checks, declaration resolution and logical sample counts."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from dl_core.contracts import (
    BatchDim,
    ClassLabelSpec,
    ConfigDim,
    ContractError,
    Dim,
    ImageSpec,
    ListSpec,
    MaskSpec,
    StringSpec,
    TensorInput,
    TensorSpec,
    TokenSpec,
    ValueSpec,
    batch_contract,
    resolve_contract,
    validate_contract,
)
from dl_core.core.base_criterion import BaseCriterion
from dl_core.core.base_dataset import BaseWrapper, TextSequenceWrapper
from dl_core.core.base_model import BaseModel
from dl_core.criterions import BCEWithLogits, CrossEntropy
from dl_core.execution import execution_scope


class Encoder(BaseModel):
    inputs = {"renamed": TensorSpec(shape=("B", ConfigDim("width"), "H"))}
    outputs = {
        "features": TensorSpec(
            shape=(2 * Dim("B"), ConfigDim("width"), Dim("H").ceil_div(2))
        ),
        "mask": MaskSpec(shape=("B", Dim("H") // 2)),
    }

    def compute_forward(self, batch_data: dict, **kwargs: Any) -> dict:
        x = batch_data["renamed"]
        return {
            "features": torch.cat([x, x])[:, :, ::2],
            "mask": x[:, 0, 1::2] > 0,
        }


class Regularizer(BaseCriterion):
    inputs = TensorInput(shape=(2 * BatchDim(), ConfigDim("width"), None))
    outputs = {"loss": TensorSpec(shape=())}

    def compute_loss(self, x: torch.Tensor) -> dict:
        return {"loss": x.square().mean()}


def test_symbolic_dimensions_share_one_invocation() -> None:
    encoder = Encoder({"width": 3})
    regularizer = Regularizer({"width": 3})
    for count, height in [(32, 5), (7, 9)]:
        with execution_scope(phase="train", batch_size=count):
            x = torch.ones(count, 3, height, requires_grad=True)
            output = encoder({"renamed": x})
            loss = regularizer(output["features"])["loss"]
            loss.backward()
            assert x.grad is not None
            assert output["mask"].shape == (count, height // 2)
            with pytest.raises(ContractError, match=r"Regularizer.inputs.shape\[0\]"):
                regularizer(x)
    with pytest.raises(ContractError, match="BatchDim requires"):
        regularizer(x)


def test_errors_name_consumer_and_context() -> None:
    model = Encoder({"width": 4})
    model.instance_name = "backbone"
    with execution_scope(phase="test", global_rank=3):
        with pytest.raises(ContractError, match="backbone.inputs.renamed"):
            model({"image": torch.ones(2, 4, 5)})
        with pytest.raises(ContractError) as failure:
            model({"renamed": torch.ones(2, 3, 5)})
    message = str(failure.value)
    assert "backbone.inputs.renamed.shape[1]" in message
    assert "phase=test, rank=3, invocation=2" in message
    assert "expected" in message and "observed 3" in message


def test_resolved_keys_preserve_bindings_and_validate_later_fields() -> None:
    fields = resolve_contract(["x", "y"])
    bindings = {"B": 2}
    data = {"x": None, "y": torch.zeros(3), "extra": 1}
    assert validate_contract(fields, data, bindings=bindings) is bindings
    with pytest.raises(ContractError, match=r"head.y.*required key.*phase=test, rank=2"):
        validate_contract(fields, {"x": None}, phase="test", rank=2, path="head")
    typed = resolve_contract({"x": None, "y": TensorSpec(shape=("B",))})
    with pytest.raises(ContractError, match=r"contract.y.shape"):
        validate_contract(typed, data, bindings=bindings)


def test_renamed_input_never_skips_output_check() -> None:
    class Broken(BaseModel):
        def compute_forward(self, batch_data: dict) -> torch.Tensor:
            return batch_data["custom"]

    with pytest.raises(ContractError, match="Broken.outputs.*dictionary"):
        Broken({})({"custom": torch.zeros(1)})
    Broken.inputs = {"custom"}
    Broken.outputs = ["output"]
    with pytest.raises(ContractError, match="Broken.outputs.*dictionary"):
        Broken({})({"custom": torch.zeros(1)})
    with pytest.raises(ContractError, match="Broken.inputs.custom"):
        Broken({})({"other": 1})


def test_derived_dimensions_need_a_bound_source() -> None:
    height = Dim("H", min=2, max=16, multiple_of=2)
    half = TensorSpec(shape=(height.exact_div(2),))
    with pytest.raises(ContractError, match="consumer.small.*Unbound dimension H"):
        validate_contract({"small": half}, {"small": torch.zeros(3)}, path="consumer")
    with pytest.raises(ContractError, match="exact division"):
        validate_contract(
            {"small": TensorSpec(shape=(Dim("H").exact_div(2),))},
            {"small": torch.zeros(3)},
            bindings={"H": 7},
        )
    for size in (0, 5, 18):
        with pytest.raises(ContractError, match="violates"):
            validate_contract(TensorInput(shape=(height,)), torch.zeros(size))
    with pytest.raises(ContractError, match="required_width"):
        validate_contract(
            TensorInput(shape=(ConfigDim("required_width"),)), torch.zeros(1)
        )


def test_semantics_use_configuration_and_explicit_overrides() -> None:
    fields = resolve_contract(
        {
            "rgb": ImageSpec(),
            "x": ImageSpec(shape=(1, 8, 8), dtype=torch.uint8),
            "y": ClassLabelSpec(),
            "ids": TokenSpec(shape=(2,)),
            "path": StringSpec(),
            "untyped": None,
            "weight": ValueSpec(float, min_value=0),
        },
        {"image_size": [5, 7], "classes": ["one", "two"], "vocab_size": 10},
    )
    sample = {
        "rgb": torch.zeros(3, 5, 7),
        "x": torch.zeros(1, 8, 8, dtype=torch.uint8),
        "y": 1,
        "ids": torch.tensor([0, 9]),
        "path": "file",
        "untyped": None,
        "weight": 1.5,
    }
    validate_contract(fields, sample)
    for name, bad in [
        ("y", 2),
        ("rgb", torch.ones(3, 5, 8)),
        ("x", torch.zeros(1, 8, 8)),
        ("ids", torch.tensor([0, 10])),
        ("path", 1),
        ("weight", -0.5),
    ]:
        with pytest.raises(ContractError, match=f"contract.{name}"):
            validate_contract(fields, {**sample, name: bad})
    batch = BaseWrapper.collate_fn(None, [sample] * 3)
    validate_contract(batch_contract(fields), batch, batch_size=3)
    with pytest.raises(ContractError, match="device"):
        validate_contract(TensorInput(device="meta"), torch.zeros(1))


def test_scans_can_be_sampled_or_exhaustive() -> None:
    data = torch.ones(1024)
    data[3] = -1
    validate_contract(TensorInput(min_value=0), data)
    with pytest.raises(ContractError, match="observed -1"):
        validate_contract(TensorInput(min_value=0, scan=True), data)


def test_pending_dimensions_preserve_known_metadata() -> None:
    declarations = {
        "x": TensorSpec(shape=(3, ConfigDim("width"), ConfigDim("model.height") // 2)),
        "image": ImageSpec(),
        "label": ClassLabelSpec(),
        "tokens": TokenSpec(),
    }
    config = {"width": 16, "image_size": "pending", "num_classes": "pending"}
    partial = batch_contract(
        declarations,
        config,
        pending={"model.height", "image_size", "num_classes", "vocab_size"},
    )
    assert partial["x"].shape == (BatchDim(), 3, 16, None)
    assert partial["image"].shape == (BatchDim(), 3, None, None)
    assert partial["tokens"].max_value is None
    assert partial["label"].max_value is None
    with pytest.raises(ValueError, match="model.height"):
        batch_contract(declarations, config)


@pytest.mark.parametrize("criterion", [CrossEntropy, BCEWithLogits])
def test_builtin_loss_supports_dictionary_and_legacy_pair(criterion: type) -> None:
    component = criterion({})
    logits = torch.randn(3, 2 if criterion is CrossEntropy else 1)
    label = torch.tensor([0, 1, 1])
    expected = component(logits, label)["loss"]
    torch.testing.assert_close(
        component({"logits": logits, "label": label})["loss"], expected
    )
    with pytest.raises(ContractError, match="inputs.label"):
        component({"logits": logits})
    with pytest.raises(ContractError, match="expected 3 targets"):
        component({"logits": logits, "label": label[:2]})


def test_mean_loss_denominators_are_independent_of_batch_size() -> None:
    inputs = {"label": torch.tensor([[0, -1, 1], [1, 1, -1]])}
    assert CrossEntropy({"ignore_index": -1}).normalization_weight(inputs) == 4
    weighted = CrossEntropy({"ignore_index": -1, "class_weights": [0.5, 2.0]})
    assert weighted.normalization_weight(inputs) == 6.5
    assert BCEWithLogits({"pos_weight": 4}).normalization_weight(inputs) == 6
    with pytest.raises(ValueError, match="Override train_step"):
        BCEWithLogits({"reduction": "sum"}).normalization_weight(inputs)


class Views(BaseWrapper):
    outputs = {"views": ListSpec(item=TensorSpec(shape=(3,)), length=2)}
    batch_size_key = "views"
    file_extensions = []

    def get_file_list(self, split: str) -> list:
        return []

    def transform(self, file_dict: dict, split: str) -> dict:
        return file_dict


def test_two_view_count_and_partial_batch() -> None:
    wrapper = Views({})
    counts = []
    for size in (32, 7):
        batch = wrapper.collate_fn([{"views": [torch.ones(3), torch.ones(3)]}] * size)
        count = wrapper.get_batch_size(batch)
        wrapper.validate_batch(batch, count)
        counts.append(count)
        with pytest.raises(ContractError, match="views"):
            wrapper.validate_batch(batch, count + 1)
    assert counts == [32, 7]
    assert (counts[0] + 3 * counts[1]) / sum(counts) == pytest.approx(53 / 39)
    with pytest.raises(ContractError, match="Views.outputs.views"):
        wrapper.collate_fn([{}])
    alternate = Views({"batch_size_key": "packed", "batch_dim": 1})
    assert alternate.get_batch_size({"packed": torch.zeros(2, 7, 3)}) == 7
    with pytest.raises(ContractError, match="packed"):
        alternate.get_batch_size({"views": []})


def test_ragged_override_and_variable_length_tokens() -> None:
    class Ragged(Views):
        outputs = {"tokens": TokenSpec(shape=("T",))}

        def get_file_list(self, split: str) -> list:
            return [{"tokens": torch.arange(3)}, {"tokens": torch.arange(5)}]

        def collate_fn(self, batch: list[dict]) -> dict:
            return {"rows": [sample["tokens"] for sample in batch]}

        def get_batch_size(self, batch: dict) -> int:
            return len(batch["rows"])

    config = {"num_workers": 0, "auto_split": False, "shuffle": False, "vocab_size": 5}
    ragged = Ragged(config)
    batch = next(iter(ragged.get_split("train")))
    assert ragged.get_batch_size(batch) == 2
    ragged.validate_batch(batch, 2)
    with pytest.raises(ContractError, match="outputs.tokens"):
        next(iter(Ragged({**config, "vocab_size": 4}).get_split("train")))

    class DeclaredRagged(Ragged):
        batch_outputs = {"rows": ListSpec(item=TokenSpec(), length=BatchDim())}

    declared = DeclaredRagged(config)
    declared.validate_batch(batch, 2)
    with pytest.raises(ContractError, match="batch.rows.length"):
        declared.validate_batch(batch, 3)

    class Text(TextSequenceWrapper, Views):
        outputs = {"tokens": TokenSpec(shape=("T",)), "mask": MaskSpec(shape=("T",))}
        batch_size_key = "tokens"

    wrapper = Text({"sequence_keys": ["tokens", "mask"], "vocab_size": 10})
    samples = [
        {"tokens": torch.arange(n), "mask": torch.ones(n, dtype=torch.bool)}
        for n in [2, 5]
    ]
    batch = wrapper.collate_fn(samples)
    wrapper.validate_batch(batch, wrapper.get_batch_size(batch))
    assert wrapper.get_batch_size(batch) == 2
    assert batch["tokens"].numel() == 10
    assert batch["mask"].sum().item() == 7
    with pytest.raises(ContractError, match="mask"):
        wrapper.collate_fn([{**samples[0], "mask": torch.ones(3, dtype=torch.bool)}])
