"""
Base criterion class for standardized loss computation with dictionary returns.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict

import torch
from torch.nn import Module

from dl_core.contracts import (
    ContractError,
    Declaration,
    TensorInput,
    resolve_contract,
    validate_contract,
)
from dl_core.execution import execution_scope
from dl_core.profiling import observe_inputs, observe_outputs

# Module-level logger
logger = logging.getLogger(__name__)


class BaseCriterion(Module, ABC):
    """
    Abstract base class for all loss functions in the training module.

    All criterion implementations must inherit from this class and return
    standardized dictionary outputs for maximum flexibility.
    """

    inputs: Declaration = None
    outputs: Declaration = None
    _legacy_input_pair: tuple[str, str] | None = None

    def __init__(self, config: Dict[str, Any], **kwargs: Any) -> None:
        """
        Initialize the base criterion.

        Args:
            config: Configuration dictionary containing loss parameters
            **kwargs: Additional keyword arguments
        """
        super(BaseCriterion, self).__init__()
        self.config = config
        self.logger = logging.getLogger(f"{self.__class__.__name__}")
        self.kwargs: Dict[str, Any] = kwargs
        self.name = self.__class__.__name__
        self._input_contract = resolve_contract(self.inputs, config)
        self._output_contract = resolve_contract(self.outputs, config)
        if isinstance(self._output_contract, TensorInput):
            raise ValueError(f"{self.name}.outputs must declare a dictionary")

        self.logger.debug(f"Initialized {self.name} criterion with config: {config}")

    @abstractmethod
    def compute_loss(
        self, predictions: dict | torch.Tensor, *args: Any, **kwargs: Any
    ) -> Dict[str, torch.Tensor]:
        """Return named losses for a declared input or legacy prediction/target pair."""
        raise NotImplementedError("Subclasses must implement compute_loss method")

    def validate_output(self, loss_dict: dict) -> None:
        """Validate the legacy loss dictionary."""
        validate_contract(["loss"], loss_dict, path=f"{self.name}.outputs")

    def forward(
        self,
        predictions: dict | torch.Tensor,
        targets: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Validate one declared input, retaining the legacy two-tensor form."""
        name = getattr(self, "instance_name", self.name)
        with execution_scope(component_type="criterion", component_name=name):
            bindings = {}
            if self._input_contract is None:
                observe_inputs(
                    {"predictions": predictions, "targets": targets, **kwargs}
                )
                self.validate_inputs(predictions, targets)
                losses = self.compute_loss(predictions, targets, **kwargs)
            else:
                if targets is not None:
                    if self._legacy_input_pair is None:
                        raise ContractError(
                            f"{name}.inputs: expected one argument, observed two"
                        )
                    prediction_key, target_key = self._legacy_input_pair
                    predictions = {prediction_key: predictions, target_key: targets}
                observe_inputs(predictions)
                if kwargs:
                    observe_inputs({"kwargs": kwargs})
                bindings = validate_contract(
                    self._input_contract, predictions, path=f"{name}.inputs"
                )
                losses = self.compute_loss(predictions, **kwargs)
            if self._output_contract is None:
                self.validate_output(losses)
            else:
                validate_contract(
                    self._output_contract,
                    losses,
                    path=f"{name}.outputs",
                    bindings=bindings,
                )
            observe_outputs(losses)
            return losses

    def get_loss_info(self) -> Dict[str, Any]:
        """
        Get information about this criterion.

        Returns:
            Dictionary containing criterion metadata
        """
        return {
            "name": self.name,
            "config": self.config,
            "num_parameters": sum(p.numel() for p in self.parameters()),
        }

    def validate_inputs(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Validate input tensors.

        Args:
            predictions: Model predictions
            targets: Ground truth targets

        Raises:
            ValueError: If inputs are invalid
        """
        path = f"{getattr(self, 'instance_name', self.name)}.inputs"
        for key, tensor in (("predictions", predictions), ("targets", targets)):
            if not isinstance(tensor, torch.Tensor) or not tensor.ndim:
                raise ContractError(
                    f"{path}.{key}: expected a batched tensor, observed "
                    f"{type(tensor).__name__} with shape {getattr(tensor, 'shape', None)}"
                )
        if predictions.device != targets.device:
            raise ContractError(
                f"{path}: expected device {predictions.device}, observed {targets.device}"
            )
        if predictions.shape[0] != targets.shape[0]:
            raise ContractError(
                f"{path}: expected {predictions.shape[0]} targets, observed {targets.shape[0]}"
            )
