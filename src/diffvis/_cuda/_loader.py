"""Dynamic loader and autograd registration for ``diffvis._cuda``."""

from __future__ import annotations

import sysconfig
from pathlib import Path

import torch

_LOADED = False


def library_path() -> Path:
    """Return the expected path to the compiled ``_diffvis_cuda`` shared library."""
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return Path(__file__).with_name(f"_diffvis_cuda{suffix}")


def is_available() -> bool:
    """Return True when the compiled ``_diffvis_cuda`` extension is present."""
    return library_path().is_file()


def _setup_ift_depth_context(ctx, inputs, output) -> None:
    (
        bank_handle,
        cam_pos,
        cam_rot,
        esdf_idx,
        dirs_cam,
        _near_m,
        _max_depth_m,
        _max_steps,
        _step_scale,
        _hit_eps,
        mirror_xy,
        _cone_half_angle,
        _secant_refine,
        damping_eps,
    ) = inputs
    depth_m, hit, _cos_inc = output
    ctx.bank_handle = int(bank_handle)
    ctx.damping_eps = float(damping_eps)
    ctx.mirror_xy = bool(mirror_xy)
    ctx.save_for_backward(cam_pos, cam_rot, esdf_idx, dirs_cam, depth_m, hit)


def _backward_ift_depth(ctx, grad_depth: torch.Tensor, _grad_hit, _grad_cos_inc):
    cam_pos, cam_rot, esdf_idx, dirs_cam, depth_m, hit = ctx.saved_tensors
    if grad_depth is None:
        return (None,) * 14
    grad_pos, grad_rot = torch.ops.diffvis_cuda.render_depth_esdf_tex3d_ift_bwd(
        ctx.bank_handle,
        cam_pos,
        cam_rot,
        esdf_idx,
        dirs_cam,
        depth_m,
        hit,
        grad_depth.contiguous(),
        ctx.damping_eps,
        ctx.mirror_xy,
    )
    return (
        None,
        grad_pos,
        grad_rot,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def _setup_volumetric_depth_context(ctx, inputs, output) -> None:
    del output
    (
        bank_handle,
        cam_pos,
        cam_rot,
        esdf_idx,
        dirs_cam,
        near_m,
        max_depth_m,
        num_steps,
        tau0,
        cone_c_px,
        jump_sat_m,
        ray_grad_bound,
        mirror_xy,
    ) = inputs
    ctx.bank_handle = int(bank_handle)
    ctx.near_m = float(near_m)
    ctx.max_depth_m = float(max_depth_m)
    ctx.num_steps = int(num_steps)
    ctx.tau0 = float(tau0)
    ctx.cone_c_px = float(cone_c_px)
    ctx.jump_sat_m = float(jump_sat_m)
    ctx.ray_grad_bound = float(ray_grad_bound)
    ctx.mirror_xy = bool(mirror_xy)
    ctx.save_for_backward(cam_pos, cam_rot, esdf_idx, dirs_cam)


def _backward_volumetric_depth(ctx, grad_depth: torch.Tensor):
    cam_pos, cam_rot, esdf_idx, dirs_cam = ctx.saved_tensors
    if grad_depth is None:
        return (None,) * 13
    grad_pos, grad_rot = torch.ops.diffvis_cuda.render_depth_volumetric_esdf_tex3d_bwd(
        ctx.bank_handle,
        cam_pos,
        cam_rot,
        esdf_idx,
        dirs_cam,
        grad_depth.contiguous(),
        ctx.near_m,
        ctx.max_depth_m,
        ctx.num_steps,
        ctx.tau0,
        ctx.cone_c_px,
        ctx.jump_sat_m,
        ctx.ray_grad_bound,
        ctx.mirror_xy,
    )
    return (
        None,
        grad_pos,
        grad_rot,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def _setup_esdf_query_context(ctx, inputs, output) -> None:
    del output
    bank_handle, points_world, esdf_idx, mirror_xy = inputs
    ctx.bank_handle = int(bank_handle)
    ctx.mirror_xy = bool(mirror_xy)
    ctx.save_for_backward(points_world, esdf_idx)


def _backward_esdf_query(ctx, grad_dist: torch.Tensor):
    points_world, esdf_idx = ctx.saved_tensors
    if grad_dist is None:
        return (None, None, None, None)
    grad_points = torch.ops.diffvis_cuda.esdf_query_tex3d_bwd(
        ctx.bank_handle,
        points_world,
        esdf_idx,
        grad_dist.contiguous(),
        ctx.mirror_xy,
    )
    return (None, grad_points, None, None)


def load_ops() -> None:
    """Load ``_diffvis_cuda`` and register PyTorch autograd formulas (idempotent)."""
    global _LOADED
    if _LOADED:
        return
    lib = library_path()
    if not lib.is_file():
        raise RuntimeError(
            f"Compiled CUDA extension not found at {lib}. "
            "Build with `uv sync` (DIFFVIS_BUILD_CUDA=ON)."
        )
    torch.ops.load_library(str(lib))
    torch.library.register_autograd(
        "diffvis_cuda::render_depth_esdf_tex3d_ift_fwd",
        _backward_ift_depth,
        setup_context=_setup_ift_depth_context,
    )
    torch.library.register_autograd(
        "diffvis_cuda::render_depth_volumetric_esdf_tex3d_fwd",
        _backward_volumetric_depth,
        setup_context=_setup_volumetric_depth_context,
    )
    torch.library.register_autograd(
        "diffvis_cuda::esdf_query_tex3d_fwd",
        _backward_esdf_query,
        setup_context=_setup_esdf_query_context,
    )
    _LOADED = True


def build_info() -> str:
    """Return the compiled CUDA toolkit version and target architecture string."""
    load_ops()
    return str(torch.ops.diffvis_cuda.build_info())
