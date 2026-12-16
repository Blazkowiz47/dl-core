"""Public declarations and runtime checks for data and component boundaries."""

from .dimensions import (
    BatchDim,
    ConfigDim,
    DerivedDim,
    Dim,
    Dimension,
    resolve_dimension,
)
from .specs import (
    ClassLabelSpec,
    Declaration,
    Field,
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
)
from .validation import ContractError, validate_contract

__all__ = [
    "BatchDim",
    "ClassLabelSpec",
    "ConfigDim",
    "ContractError",
    "Declaration",
    "DerivedDim",
    "Dim",
    "Dimension",
    "Field",
    "ImageSpec",
    "ListSpec",
    "MaskSpec",
    "StringSpec",
    "TensorInput",
    "TensorSpec",
    "TokenSpec",
    "ValueSpec",
    "batch_contract",
    "resolve_contract",
    "resolve_dimension",
    "validate_contract",
]
