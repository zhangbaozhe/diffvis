"""Unified trainer base contract shared across DiffRL, Dreamer, Mimic, and PPO."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from diffvis.envs import BaseDiffVisualEnv
from diffvis.renderers import NeuralVisionJacobian


@dataclass(frozen=True)
class BaseAlgoConfig:
    """Common experiment configuration shared across all algorithm paradigms."""

    seed: int = 0
    num_envs: int = 64
    horizon: int = 16
    total_updates: int = 1000
    eval_interval_updates: int = 25
    eval_num_envs: int = 32


class BaseTrainer(ABC):
    """Abstract base trainer supporting pluggable online NeuralVisionJacobian updates."""

    algo_name: str

    def __init__(
        self,
        cfg: BaseAlgoConfig,
        env: BaseDiffVisualEnv,
        *,
        surrogate: NeuralVisionJacobian | None = None,
    ) -> None:
        self.cfg = cfg
        self.env = env
        self.surrogate = surrogate

    def step_surrogate(self) -> dict[str, float]:
        """Update training-time NeuralVisionJacobian surrogate when active."""
        if self.surrogate is None:
            return {}
        return self.surrogate.update_from_replay()

    @abstractmethod
    def train_step(self, update_idx: int) -> dict[str, float]:
        """Run one training update and return scalar metrics."""

    @abstractmethod
    def evaluate(self) -> dict[str, float]:
        """Evaluate current policy and return scalar metrics."""
