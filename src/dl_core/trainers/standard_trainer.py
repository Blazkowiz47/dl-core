"""Registered single-objective trainer."""

from dl_core.core.iteration_trainer import Trainer
from dl_core.core.registry import register_trainer


@register_trainer("standard")
class StandardTrainer(Trainer):
    """Use the shared component factories, forward path, and training lifecycle."""
