"""Task-specific training-time Neural Vision Jacobian protocol (black-box mode)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from torch import Tensor

SurrogateArch = Literal["reproj_residual", "pure_conv"]
SurrogateConditioning = Literal["priv_conditioned", "proprio_only"]


@dataclass(frozen=True)
class NeuralJacobianConfig:
    """Configuration for the training-time-only Neural Vision Jacobian surrogate."""

    arch: SurrogateArch = "reproj_residual"
    conditioning: SurrogateConditioning = "priv_conditioned"
    pool_stride: int = 4
    channels: int = 1
    warmup_updates: int = 20
    ramp_updates: int = 20
    updates_per_step: int = 2
    buffer_capacity: int = 100_000


@runtime_checkable
class NeuralVisionJacobian(Protocol):
    """Training-time-only differentiable surrogate predicting next pooled depth."""

    @property
    def config(self) -> NeuralJacobianConfig:
        """Surrogate configuration."""

    def predict_next_depth(
        self,
        prev_depth_low: Tensor,
        state_cond: Tensor,
        delta_cam_pose: Tensor,
        delta_dyn_pose: Tensor | None = None,
    ) -> Tensor:
        """Predict next pooled depth ``(B, C, H/s, W/s)`` differentiable wrt poses."""

    def update_from_replay(self) -> dict[str, float]:
        """Run online surrogate update steps and return scalar diagnostics."""
