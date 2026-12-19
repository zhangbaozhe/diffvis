"""Abstract GPU-batched differentiable visual environment interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from diffvis.core import (
    ActionSpec,
    BoundedBackwardConfig,
    ObsSpec,
    RenderOutput,
    StepResult,
)
from diffvis.renderers import DepthRenderer


@dataclass(frozen=True)
class BaseDiffVisualEnvConfig:
    """Common configuration shared across all ``diffvis`` environments."""

    name: str
    device: str = "cuda"
    episode_length: int = 128


class BaseDiffVisualEnv(ABC):
    """Unified GPU-batched differentiable visual control environment contract."""

    name: str
    device: torch.device
    dtype: torch.dtype

    @property
    @abstractmethod
    def env_config(self) -> BaseDiffVisualEnvConfig:
        """Structured environment configuration."""

    @property
    @abstractmethod
    def obs_spec(self) -> ObsSpec:
        """Observation specification (proprio, privileged state, depth shape)."""

    @property
    @abstractmethod
    def action_spec(self) -> ActionSpec:
        """Action specification including ``task_action_mask`` for VisualMimic."""

    @property
    @abstractmethod
    def control_dt(self) -> float:
        """Duration of one control macro-step in seconds."""

    @abstractmethod
    def reset(
        self,
        batch_size: int,
        *,
        eval_mode: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[Any, dict[str, Tensor]]:
        """Reset ``batch_size`` parallel lanes and return ``(state, obs)``."""

    @abstractmethod
    def step(
        self,
        state: Any,
        action: Tensor,
        *,
        need_grad: bool = True,
        auto_reset: bool = True,
        backward_cfg: BoundedBackwardConfig | None = None,
        generator: torch.Generator | None = None,
    ) -> StepResult:
        """Advance all parallel lanes by one differentiable control macro-step."""

    @abstractmethod
    def render_from_state(
        self,
        state: Any,
        renderer: DepthRenderer,
        *,
        backward_cfg: BoundedBackwardConfig | None = None,
    ) -> RenderOutput:
        """Render depth directly from ``state`` (reused by VisualDreamer)."""
