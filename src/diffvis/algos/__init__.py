"""Multi-paradigm training backends (DiffRL, Dreamer, VisualMimic, PPO)."""

from __future__ import annotations

from .base import BaseAlgoConfig, BaseTrainer

__all__ = [
    "BaseAlgoConfig",
    "BaseTrainer",
]
