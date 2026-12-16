"""Compatibility import for the shared ordinary training lifecycle."""

from .iteration_trainer import Trainer

EpochTrainer = Trainer

__all__ = ["EpochTrainer"]
