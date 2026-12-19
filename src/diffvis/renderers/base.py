"""Unified differentiable depth renderer protocol and STE attachment helper."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from torch import Tensor

from diffvis.core import BoundedBackwardConfig, CameraIntrinsics, RenderOutput


def attach_ste(forward_tensor: Tensor, backward_surrogate: Tensor) -> Tensor:
    """Attach gradients from ``backward_surrogate`` onto crisp ``forward_tensor``."""
    return forward_tensor.detach() + (backward_surrogate - backward_surrogate.detach())


@runtime_checkable
class DepthRenderer(Protocol):
    """Canonical interface shared by ESDF-CUDA, Mesh-Warp, 3DGS-CUDA, and Black-Box."""

    @property
    def intrinsics(self) -> CameraIntrinsics:
        """Camera intrinsics produced by this renderer."""

    def render(
        self,
        cam_pos: Tensor,
        cam_rot: Tensor,
        scene_ids: Tensor,
        *,
        dyn_pos: Tensor | None = None,
        dyn_rot: Tensor | None = None,
        backward_cfg: BoundedBackwardConfig | None = None,
    ) -> RenderOutput:
        """Render depth ``(B, C, H, W)`` with backward controlled by ``backward_cfg``."""
