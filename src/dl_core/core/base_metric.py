"""Pure metrics over named, finalized metric-state outputs."""

from abc import ABC, abstractmethod
from logging import getLogger
from typing import Any


class BaseMetric(ABC):
    """Compute named results without accumulating observations or synchronizing.

    Generic metrics declare bindings from local inputs to state.output paths
    and the exact keys returned by compute(inputs). A result of None means
    mathematically undefined. Legacy managers may still call their metrics
    with separate predictions and labels arrays.
    """

    bindings: dict[str, str] = {}
    outputs: tuple[str, ...] = ()

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.log = getLogger(f"{__name__}.{self.__class__.__name__}")

    @abstractmethod
    def compute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Return all declared outputs using only finalized inputs."""
