"""Generate one local batch from a registered wrapper's sample contract."""

from __future__ import annotations

import math
from typing import Any

import torch

from dl_core.contracts import (
    ClassLabelSpec,
    Dim,
    ListSpec,
    TensorSpec,
    TokenSpec,
    ValueSpec,
    batch_contract,
    resolve_contract,
    resolve_dimension,
    validate_contract,
)
from dl_core.core import DATASET_REGISTRY
from dl_core.core.base_dataset import BaseWrapper


def _generate_value(
    spec: TensorSpec | ValueSpec | None,
    config: dict[str, Any],
    bindings: dict[str, int],
    generator: torch.Generator,
) -> Any:
    """Draw one field, sharing symbol bindings with other fields in the sample."""
    if spec is None:
        raise ValueError("missing type metadata")

    def dimension(dim: Any) -> int:
        if isinstance(dim, Dim) and dim.name not in bindings:
            if dim.min or dim.max is not None or dim.multiple_of > 1:
                stride = dim.multiple_of
                size = max(1, (dim.min + stride - 1) // stride) * stride
                bindings[dim.name] = 0 if dim.max == 0 else size
        return resolve_dimension(dim, bindings, config=config)

    if isinstance(spec, ListSpec):
        if spec.length is None or spec.item is None:
            raise ValueError("missing list length or item metadata")
        return [
            _generate_value(spec.item, config, bindings, generator)
            for _ in range(dimension(spec.length))
        ]
    if isinstance(spec, ValueSpec):
        if spec.value_type is str:
            return f"sample-{torch.randint(0, 2**31, (), generator=generator).item()}"
        dtype = {bool: torch.bool, int: torch.long, float: torch.float64}.get(spec.value_type)
        if dtype is None:
            raise ValueError("missing or unsupported value_type")
        shape = ()
    else:
        if spec.device is not None and torch.device(spec.device).type != "cpu":
            raise ValueError("synthetic samples require a CPU contract")
        if spec.shape is None or None in spec.shape or spec.dtype is None:
            raise ValueError("missing concrete shape or dtype metadata")
        if isinstance(spec, (ClassLabelSpec, TokenSpec)) and spec.max_value is None:
            raise ValueError("missing classes, num_classes, vocab_size or explicit max_value")
        shape = tuple(dimension(dim) for dim in spec.shape)
        dtype = spec.dtype

    low, high = spec.min_value, spec.max_value
    if low is None:
        low = min(0, high) if high is not None else 0
    if high is None:
        high = low + 1
    if dtype.is_floating_point:
        result = torch.empty(shape, dtype=dtype).uniform_(low, high, generator=generator)
    else:
        lower, upper = math.ceil(low), math.floor(high)
        if dtype == torch.bool:
            lower, upper = max(lower, 0), min(upper, 1)
        result = torch.randint(lower, upper + 1, shape, dtype=dtype, generator=generator)
    return result.item() if isinstance(spec, ValueSpec) else result


class SyntheticDataset:
    """Expose batch metadata to the trainer without constructing the real wrapper."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.name = config["name"]
        self.wrapper = DATASET_REGISTRY.get_class(self.name)
        self.classes = config.get("classes", [])
        self.num_classes = config.get("num_classes", len(self.classes) if self.classes else None)
        self.batch_size_key = config.get(
            "batch_size_key", getattr(self.wrapper, "batch_size_key", None)
        )
        self.batch_dim = config.get("batch_dim", getattr(self.wrapper, "batch_dim", 0))
        self.fields = resolve_contract(getattr(self.wrapper, "outputs", None), config)
        if self.fields is not None and not isinstance(self.fields, dict):
            raise ValueError(f"{self.name}: dataset.outputs must describe a dictionary")
        self.batch_fields = resolve_contract(getattr(self.wrapper, "batch_outputs", None), config)
        if self.batch_fields is None:
            self.batch_fields = batch_contract(self.fields, config)

    def get_batch_size(self, batch: dict[str, Any]) -> int:
        """Use the same metadata-based sizing as standard collation."""
        return BaseWrapper.get_batch_size(self, batch)

    def validate_batch(self, batch: dict[str, Any], batch_size: int, **context: Any) -> None:
        """Apply the declared or derived contract to the observed batch."""
        validate_contract(
            self.batch_fields, batch, path=f"{self.name}.batch",
            config=self.config, batch_size=batch_size, scan=True, **context,
        )

    def batch(self, split: str, size: int = 4) -> dict[str, Any]:
        """Generate transformed samples, optionally via a class-level override.

        A wrapper can implement generate_synthetic_sample(config, *, index, generator)
        to construct coupled fields. Returned samples must still satisfy outputs.
        """
        if type(size) is not int or size <= 0:
            raise ValueError("Synthetic batch size must be a positive integer")
        if getattr(self.wrapper, "collate_fn", BaseWrapper.collate_fn) is not BaseWrapper.collate_fn:
            raise ValueError(f"{self.name}: custom collation unavailable in synthetic mode")
        fields = self.fields
        generate = getattr(self.wrapper, "generate_synthetic_sample", None)
        if not fields and generate is None:
            raise ValueError(
                f"{self.name}: missing sample metadata. Declare outputs or implement "
                "generate_synthetic_sample on the dataset class."
            )

        generator = torch.Generator().manual_seed(self.config.get("seed", 42))
        samples = []
        for index in range(size):
            if generate is not None:
                sample = generate(self.config, index=index, generator=generator)
            else:
                bindings: dict[str, int] = {}
                sample = {}
                for key, spec in (fields or {}).items():
                    try:
                        sample[key] = _generate_value(spec, self.config, bindings, generator)
                    except (ValueError, TypeError, RuntimeError) as error:
                        raise ValueError(
                            f"{self.name}.outputs.{key}: {error}. Supply resolved metadata "
                            "or implement generate_synthetic_sample."
                        ) from error
            if not isinstance(sample, dict):
                raise ValueError(f"{self.name}: expected a synthetic sample dictionary")
            validate_contract(
                fields, sample, path=f"{self.name}.outputs", config=self.config,
                phase=split, invocation=index + 1, scan=True,
            )
            samples.append(sample)

        batch = BaseWrapper.collate_fn(self, samples)
        self.validate_batch(batch, size, phase=split)
        return batch
