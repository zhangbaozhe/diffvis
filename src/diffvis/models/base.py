"""Shared visual encoder, policy, and critic contracts across all 4 paradigms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from torch import Tensor, nn


@runtime_checkable
class VisualEncoder(Protocol):
    """Shared DepthCNN (GroupNorm) + ProprioMLP feature extractor."""

    @property
    def output_dim(self) -> int:
        """Encoded feature dimensionality."""

    def encode_visual(self, depth: Tensor) -> Tensor:
        """Encode depth ``(B, C, H, W)`` into visual features ``(B, D_vis)``."""

    def encode_proprio(self, proprio: Tensor) -> Tensor:
        """Encode proprioception ``(B, D_p)`` into proprio features ``(B, D_prop)``."""


class BasePolicy(nn.Module, ABC):
    """Abstract stochastic/deterministic visual policy supporting VisualEchoGate."""

    @abstractmethod
    def act(
        self,
        obs: dict[str, Tensor],
        hx: Tensor | None = None,
        *,
        deterministic: bool = False,
        detach_visual: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Return ``(action, log_prob, next_hx)``."""


class BaseCritic(nn.Module, ABC):
    """Asymmetric privileged state-value critic ``V(s_priv)``."""

    @abstractmethod
    def value(self, privileged_state: Tensor, actor_hx: Tensor | None = None) -> Tensor:
        """Estimate scalar state value ``(B,)``."""


class BaseQCritic(nn.Module, ABC):
    """Asymmetric privileged state-action critic ``Q(s_priv, a)`` for ``SVG(1)``."""

    @abstractmethod
    def q_value(self, privileged_state: Tensor, action: Tensor) -> Tensor:
        """Estimate scalar action value ``(B,)``."""
