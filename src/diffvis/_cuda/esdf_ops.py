"""Typed Python bindings for ESDF rendering and query CUDA operators.

Canonical camera frame convention (OpenCV / CV standard):
  +Z optical axis forward, +X right, +Y down; optical depth = range * d_cam.z.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from diffvis.core import CameraIntrinsics

from ._loader import load_ops
from .texture_bank import EsdfTextureBank

_POINT_DIM = 3


def make_pinhole_ray_dirs(
    intrinsics: CameraIntrinsics,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build unit-length pinhole camera ray directions ``(H, W, 3)`` in OpenCV frame.

    +Z is forward along the optical axis, +X points right (increasing u), and
    +Y points down (increasing v).
    """
    v = torch.arange(intrinsics.height, device=device, dtype=dtype) + 0.5
    u = torch.arange(intrinsics.width, device=device, dtype=dtype) + 0.5
    grid_v, grid_u = torch.meshgrid(v, u, indexing="ij")
    dx = (grid_u - float(intrinsics.cx)) / float(intrinsics.fx)
    dy = (grid_v - float(intrinsics.cy)) / float(intrinsics.fy)
    dz = torch.ones_like(dx)
    dirs = torch.stack((dx, dy, dz), dim=-1)
    return F.normalize(dirs, dim=-1).contiguous()


def render_depth_esdf_tex3d(
    bank: EsdfTextureBank,
    cam_pos_world: torch.Tensor,
    cam_rot_world: torch.Tensor,
    esdf_idx: torch.Tensor,
    dirs_cam: torch.Tensor,
    *,
    near_m: float = 0.05,
    max_depth_m: float = 10.0,
    max_steps: int = 64,
    step_scale: float = 0.9,
    hit_eps: float = 0.01,
    mirror_xy: bool = False,
    cone_half_angle: float = 0.0,
    secant_refine: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sphere-trace optical-axis (+Z) depth on resident GPU ESDF textures (no_grad)."""
    load_ops()
    idx_i32 = esdf_idx.to(torch.int32)
    return torch.ops.diffvis_cuda.render_depth_esdf_tex3d(
        bank.handle,
        cam_pos_world,
        cam_rot_world,
        idx_i32,
        dirs_cam,
        float(near_m),
        float(max_depth_m),
        int(max_steps),
        float(step_scale),
        float(hit_eps),
        bool(mirror_xy),
        float(cone_half_angle),
        bool(secant_refine),
    )


def render_depth_esdf_tex3d_ift(
    bank: EsdfTextureBank,
    cam_pos_world: torch.Tensor,
    cam_rot_world: torch.Tensor,
    esdf_idx: torch.Tensor,
    dirs_cam: torch.Tensor,
    *,
    near_m: float = 0.05,
    max_depth_m: float = 10.0,
    max_steps: int = 64,
    step_scale: float = 0.9,
    hit_eps: float = 0.01,
    mirror_xy: bool = False,
    cone_half_angle: float = 0.0,
    secant_refine: bool = True,
    damping_eps: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hard sphere-traced depth with exact/damped IFT backward wrt (cam_pos, cam_rot)."""
    load_ops()
    idx_i32 = esdf_idx.to(torch.int32)
    return torch.ops.diffvis_cuda.render_depth_esdf_tex3d_ift_fwd(
        bank.handle,
        cam_pos_world,
        cam_rot_world,
        idx_i32,
        dirs_cam,
        float(near_m),
        float(max_depth_m),
        int(max_steps),
        float(step_scale),
        float(hit_eps),
        bool(mirror_xy),
        float(cone_half_angle),
        bool(secant_refine),
        float(damping_eps),
    )


def render_depth_volumetric_esdf_tex3d(
    bank: EsdfTextureBank,
    cam_pos_world: torch.Tensor,
    cam_rot_world: torch.Tensor,
    esdf_idx: torch.Tensor,
    dirs_cam: torch.Tensor,
    *,
    near_m: float = 0.05,
    max_depth_m: float = 10.0,
    num_steps: int = 64,
    tau0: float = 0.02,
    cone_c_px: float = 0.0,
    jump_sat_m: float = 0.0,
    ray_grad_bound: float = 0.0,
    mirror_xy: bool = False,
) -> torch.Tensor:
    """Unified NeuS Volumetric ESDF differentiable depth renderer wrt camera pose.

    Setting ``cone_c_px=0.0``, ``jump_sat_m=0.0``, ``ray_grad_bound=0.0`` recovers
    exact unbounded ``raw_soft`` NeuS. Positive values enable our in-kernel
    cone-tracing bandwidth, smooth depth-jump saturation, and per-ray Cauchy
    pose-Jacobian bounding.
    """
    load_ops()
    idx_i32 = esdf_idx.to(torch.int32)
    return torch.ops.diffvis_cuda.render_depth_volumetric_esdf_tex3d_fwd(
        bank.handle,
        cam_pos_world,
        cam_rot_world,
        idx_i32,
        dirs_cam,
        float(near_m),
        float(max_depth_m),
        int(num_steps),
        float(tau0),
        float(cone_c_px),
        float(jump_sat_m),
        float(ray_grad_bound),
        bool(mirror_xy),
    )


def esdf_query_tex3d(
    bank: EsdfTextureBank,
    points_world: torch.Tensor,
    esdf_idx: torch.Tensor,
    *,
    mirror_xy: bool = False,
) -> torch.Tensor:
    """Differentiable batched ESDF lookup on resident GPU textures.

    Supports ``points_world`` of shape ``(B, ..., 3)`` and ``esdf_idx`` of shape
    ``(B,)``. Returns ``(B, ...)`` float32 distances with exact analytical
    trilinear gradients wrt ``points_world``.
    """
    if points_world.ndim < 2 or points_world.shape[-1] != _POINT_DIM:
        raise ValueError(
            f"points_world must have shape (B, ..., 3); got {tuple(points_world.shape)}"
        )
    load_ops()
    batch_size = int(points_world.shape[0])
    middle_shape = points_world.shape[1:-1]
    flat_points = points_world.reshape(batch_size, -1, _POINT_DIM)
    idx_i32 = esdf_idx.to(torch.int32)
    flat_dist = torch.ops.diffvis_cuda.esdf_query_tex3d_fwd(
        bank.handle,
        flat_points,
        idx_i32,
        bool(mirror_xy),
    )
    return flat_dist.reshape((batch_size, *middle_shape))
