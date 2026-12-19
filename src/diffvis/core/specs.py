"""Core typed contracts shared across renderers, physics, envs, and algorithms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from torch import Tensor

BackwardMode = Literal[
    "detach",
    "zo_pose_fd",
    "raw_ift",
    "damped_ift",
    "raw_soft",
    "bounded_smooth",
    "neural_jacobian",
]

PoolingMode = Literal[
    "none",
    "avg",
    "min",
    "softmin",
    "max",
    "stratified_jitter",
]

KHopMode = Literal["full", "one_hop"]


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics for batched depth rendering."""

    height: int = 64
    width: int = 80
    fx: float = 48.0
    fy: float = 48.0
    cx: float = 40.0
    cy: float = 32.0
    near_m: float = 0.05
    max_depth_m: float = 10.0


@dataclass(frozen=True)
class BoundedBackwardConfig:
    """Configuration for the unified bounded-smooth visual gradient operator."""

    mode: BackwardMode = "bounded_smooth"
    cone_tau0_m: float = 0.02
    cone_c_px: float = 0.005
    jump_sat_m: float = 1.0
    ray_grad_bound: float = 5.0
    damping_eps: float = 0.30
    pool_mode: PoolingMode = "avg"
    pool_stride: int = 4
    softmin_beta: float = 4.0
    khop_mode: KHopMode = "one_hop"
    forward_sensor_noise: bool = False


@dataclass(frozen=True)
class RenderOutput:
    """Output bundle returned by any ``DepthRenderer`` implementation."""

    depth: Tensor
    valid_mask: Tensor | None = None
    aux: dict[str, Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class ObsSpec:
    """Observation dimensionality and depth-image shape specification."""

    proprio_dim: int
    privileged_dim: int
    depth_shape: tuple[int, int, int] = (1, 64, 80)


@dataclass(frozen=True)
class ActionSpec:
    """Continuous action space specification with optional gaze/task separation."""

    action_dim: int
    low: float = -1.0
    high: float = 1.0
    task_action_mask: tuple[bool, ...] = ()


@dataclass(frozen=True)
class StepResult:
    """Vectorized environment transition returned by ``BaseDiffVisualEnv.step``."""

    state: Any
    obs: dict[str, Tensor]
    reward: Tensor
    done: Tensor
    terminated: Tensor
    truncated: Tensor
    info: dict[str, Any] = field(default_factory=dict)
