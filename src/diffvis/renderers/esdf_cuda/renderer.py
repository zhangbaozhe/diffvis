"""In-house ESDF-CUDA ``DepthRenderer`` supporting all 6 white-box backward modes."""

from __future__ import annotations

import torch
from torch import Tensor

from diffvis._cuda import (
    EsdfTextureBank,
    make_pinhole_ray_dirs,
    render_depth_esdf_tex3d,
)
from diffvis.core import BoundedBackwardConfig, CameraIntrinsics, RenderOutput
from diffvis.renderers.pooling import SpatialBackwardPooler, gather_tile_field


class _AttachEsdfIftGradFn(torch.autograd.Function):
    """Zero-extra-forward STE attaching pooled raw/damped IFT backward to crisp depth."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        crisp_depth_b1hw: Tensor,
        hit_bhw: Tensor,
        cam_pos: Tensor,
        cam_rot: Tensor,
        scene_ids: Tensor,
        full_dirs_cam: Tensor,
        bank_handle: int,
        near_m: float,
        max_depth_m: float,
        max_steps: int,
        step_scale: float,
        hit_eps: float,
        secant_refine: bool,
        damping_eps: float,
        mirror_xy: bool,
        pool_mode: str,
        pool_stride: int,
        softmin_beta: float,
    ) -> Tensor:
        ctx.bank_handle = int(bank_handle)
        ctx.near_m = float(near_m)
        ctx.max_depth_m = float(max_depth_m)
        ctx.max_steps = int(max_steps)
        ctx.step_scale = float(step_scale)
        ctx.hit_eps = float(hit_eps)
        ctx.secant_refine = bool(secant_refine)
        ctx.damping_eps = float(damping_eps)
        ctx.mirror_xy = bool(mirror_xy)
        ctx.pool_mode = str(pool_mode)
        ctx.pool_stride = int(pool_stride)
        ctx.softmin_beta = float(softmin_beta)
        ctx.save_for_backward(
            cam_pos.detach().to(torch.float32),
            cam_rot.detach().to(torch.float32),
            scene_ids.to(torch.int32),
            full_dirs_cam.to(torch.float32),
            crisp_depth_b1hw.detach().to(torch.float32),
            hit_bhw.detach(),
        )
        return crisp_depth_b1hw.view_as(crisp_depth_b1hw)

    @staticmethod
    def backward(ctx, grad_out: Tensor):  # type: ignore[override]
        cam_pos, cam_rot, scene_ids, full_dirs, crisp_b1hw, hit_bhw = ctx.saved_tensors
        if grad_out is None:
            return (None,) * 18

        g_b1hw = grad_out.to(torch.float32)
        pooler = SpatialBackwardPooler(
            mode=ctx.pool_mode,  # type: ignore[arg-type]
            stride=ctx.pool_stride,
            softmin_beta=ctx.softmin_beta,
        )
        g_low, dirs_low, tile_idx = pooler.pool_grad_and_rays(
            g_b1hw, crisp_b1hw, full_dirs
        )
        if ctx.pool_mode == "none" or ctx.pool_stride == 1:
            depth_low = crisp_b1hw.squeeze(1)
            hit_low = hit_bhw
        elif tile_idx is not None:
            depth_low = gather_tile_field(
                crisp_b1hw.squeeze(1), tile_idx, ctx.pool_stride
            )
            hit_low = gather_tile_field(hit_bhw, tile_idx, ctx.pool_stride)
        else:
            depth_low, hit_low, _ = torch.ops.diffvis_cuda.render_depth_esdf_tex3d(
                ctx.bank_handle,
                cam_pos,
                cam_rot,
                scene_ids,
                dirs_low,
                ctx.near_m,
                ctx.max_depth_m,
                ctx.max_steps,
                ctx.step_scale,
                ctx.hit_eps,
                ctx.mirror_xy,
                0.0,
                ctx.secant_refine,
            )

        grad_pos, grad_rot = torch.ops.diffvis_cuda.render_depth_esdf_tex3d_ift_bwd(
            ctx.bank_handle,
            cam_pos,
            cam_rot,
            scene_ids,
            dirs_low,
            depth_low.contiguous(),
            hit_low.contiguous(),
            g_low.squeeze(1).contiguous(),
            ctx.damping_eps,
            ctx.mirror_xy,
        )
        return (
            None,
            None,
            grad_pos.to(cam_pos.dtype),
            grad_rot.to(cam_rot.dtype),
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
            None,
            None,
            None,
        )


class _AttachEsdfVolumetricGradFn(torch.autograd.Function):
    """Zero-extra-forward STE attaching pooled raw/bounded NeuS backward to crisp depth."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        crisp_depth_b1hw: Tensor,
        cam_pos: Tensor,
        cam_rot: Tensor,
        scene_ids: Tensor,
        full_dirs_cam: Tensor,
        bank_handle: int,
        near_m: float,
        max_depth_m: float,
        num_steps: int,
        tau0: float,
        cone_c_px: float,
        jump_sat_m: float,
        ray_grad_bound: float,
        mirror_xy: bool,
        pool_mode: str,
        pool_stride: int,
        softmin_beta: float,
    ) -> Tensor:
        ctx.bank_handle = int(bank_handle)
        ctx.near_m = float(near_m)
        ctx.max_depth_m = float(max_depth_m)
        ctx.num_steps = int(num_steps)
        ctx.tau0 = float(tau0)
        ctx.cone_c_px = float(cone_c_px)
        ctx.jump_sat_m = float(jump_sat_m)
        ctx.ray_grad_bound = float(ray_grad_bound)
        ctx.mirror_xy = bool(mirror_xy)
        ctx.pool_mode = str(pool_mode)
        ctx.pool_stride = int(pool_stride)
        ctx.softmin_beta = float(softmin_beta)
        ctx.save_for_backward(
            cam_pos.detach().to(torch.float32),
            cam_rot.detach().to(torch.float32),
            scene_ids.to(torch.int32),
            full_dirs_cam.to(torch.float32),
            crisp_depth_b1hw.detach().to(torch.float32),
        )
        return crisp_depth_b1hw.view_as(crisp_depth_b1hw)

    @staticmethod
    def backward(ctx, grad_out: Tensor):  # type: ignore[override]
        cam_pos, cam_rot, scene_ids, full_dirs, crisp_b1hw = ctx.saved_tensors
        if grad_out is None:
            return (None,) * 17

        g_b1hw = grad_out.to(torch.float32)
        pooler = SpatialBackwardPooler(
            mode=ctx.pool_mode,  # type: ignore[arg-type]
            stride=ctx.pool_stride,
            softmin_beta=ctx.softmin_beta,
        )
        g_low, dirs_low, _ = pooler.pool_grad_and_rays(g_b1hw, crisp_b1hw, full_dirs)

        grad_pos, grad_rot = (
            torch.ops.diffvis_cuda.render_depth_volumetric_esdf_tex3d_bwd(
                ctx.bank_handle,
                cam_pos,
                cam_rot,
                scene_ids,
                dirs_low,
                g_low.squeeze(1).contiguous(),
                ctx.near_m,
                ctx.max_depth_m,
                ctx.num_steps,
                ctx.tau0,
                ctx.cone_c_px,
                ctx.jump_sat_m,
                ctx.ray_grad_bound,
                ctx.mirror_xy,
            )
        )
        return (
            None,
            grad_pos.to(cam_pos.dtype),
            grad_rot.to(cam_rot.dtype),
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
            None,
            None,
            None,
        )


class _AttachEsdfZeroOrderPoseFdFn(torch.autograd.Function):
    """Renderer-level SE(3) central finite-difference VJP baseline (``zo_pose_fd``)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        crisp_depth_b1hw: Tensor,
        cam_pos: Tensor,
        cam_rot: Tensor,
        scene_ids: Tensor,
        full_dirs_cam: Tensor,
        bank_handle: int,
        near_m: float,
        max_depth_m: float,
        max_steps: int,
        step_scale: float,
        hit_eps: float,
        mirror_xy: bool,
        fd_eps: float,
    ) -> Tensor:
        ctx.bank_handle = int(bank_handle)
        ctx.near_m = float(near_m)
        ctx.max_depth_m = float(max_depth_m)
        ctx.max_steps = int(max_steps)
        ctx.step_scale = float(step_scale)
        ctx.hit_eps = float(hit_eps)
        ctx.mirror_xy = bool(mirror_xy)
        ctx.fd_eps = float(fd_eps)
        ctx.save_for_backward(
            cam_pos.detach().to(torch.float32),
            cam_rot.detach().to(torch.float32),
            scene_ids.to(torch.int32),
            full_dirs_cam.to(torch.float32),
        )
        return crisp_depth_b1hw.view_as(crisp_depth_b1hw)

    @staticmethod
    def backward(ctx, grad_out: Tensor):  # type: ignore[override]
        cam_pos, cam_rot, scene_ids, full_dirs = ctx.saved_tensors
        if grad_out is None:
            return (None,) * 13

        g = grad_out.to(torch.float32).squeeze(1)
        eps = ctx.fd_eps
        grad_pos = torch.zeros_like(cam_pos)
        grad_rot = torch.zeros_like(cam_rot)

        def _eval_depth(pos_t: Tensor, rot_t: Tensor) -> Tensor:
            d, _, _ = torch.ops.diffvis_cuda.render_depth_esdf_tex3d(
                ctx.bank_handle,
                pos_t,
                rot_t,
                scene_ids,
                full_dirs,
                ctx.near_m,
                ctx.max_depth_m,
                ctx.max_steps,
                ctx.step_scale,
                ctx.hit_eps,
                ctx.mirror_xy,
                0.0,
                True,
            )
            return d

        for i in range(3):
            p_plus = cam_pos.clone()
            p_minus = cam_pos.clone()
            p_plus[:, i] += eps
            p_minus[:, i] -= eps
            dd = (_eval_depth(p_plus, cam_rot) - _eval_depth(p_minus, cam_rot)) / (
                2.0 * eps
            )
            grad_pos[:, i] = (g * dd).sum(dim=(1, 2))

        for i in range(3):
            for j in range(3):
                r_plus = cam_rot.clone()
                r_minus = cam_rot.clone()
                r_plus[:, i, j] += eps
                r_minus[:, i, j] -= eps
                dd = (_eval_depth(cam_pos, r_plus) - _eval_depth(cam_pos, r_minus)) / (
                    2.0 * eps
                )
                grad_rot[:, i, j] = (g * dd).sum(dim=(1, 2))

        return (
            None,
            grad_pos.to(cam_pos.dtype),
            grad_rot.to(cam_rot.dtype),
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


class EsdfDepthRenderer:
    """In-house GPU ESDF depth renderer implementing the ``DepthRenderer`` protocol."""

    def __init__(
        self,
        bank: EsdfTextureBank,
        intrinsics: CameraIntrinsics | None = None,
        *,
        max_steps: int = 64,
        volumetric_steps: int = 64,
        step_scale: float = 0.9,
        hit_eps: float = 0.01,
        mirror_xy: bool = False,
        secant_refine: bool = True,
        zo_fd_eps: float = 1.0e-3,
    ) -> None:
        self._bank = bank
        self._intrinsics = CameraIntrinsics() if intrinsics is None else intrinsics
        self._max_steps = int(max_steps)
        self._volumetric_steps = int(volumetric_steps)
        self._step_scale = float(step_scale)
        self._hit_eps = float(hit_eps)
        self._mirror_xy = bool(mirror_xy)
        self._secant_refine = bool(secant_refine)
        self._zo_fd_eps = float(zo_fd_eps)
        self._dirs_cam = make_pinhole_ray_dirs(
            self._intrinsics, device=bank.device, dtype=torch.float32
        )

    @property
    def bank(self) -> EsdfTextureBank:
        return self._bank

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intrinsics

    @property
    def dirs_cam(self) -> Tensor:
        return self._dirs_cam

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
        """Render crisp forward depth ``(B, 1, H, W)`` and attach configured backward."""
        del dyn_pos, dyn_rot
        cfg = BoundedBackwardConfig() if backward_cfg is None else backward_cfg

        with torch.no_grad():
            crisp_bhw, hit_bhw, cos_inc_bhw = render_depth_esdf_tex3d(
                self._bank,
                cam_pos.detach().to(torch.float32),
                cam_rot.detach().to(torch.float32),
                scene_ids,
                self._dirs_cam,
                near_m=self._intrinsics.near_m,
                max_depth_m=self._intrinsics.max_depth_m,
                max_steps=self._max_steps,
                step_scale=self._step_scale,
                hit_eps=self._hit_eps,
                mirror_xy=self._mirror_xy,
                secant_refine=self._secant_refine,
            )
            crisp_b1hw = crisp_bhw.unsqueeze(1)

        mode = cfg.mode
        needs_grad = (
            torch.is_grad_enabled()
            and (cam_pos.requires_grad or cam_rot.requires_grad)
            and mode != "detach"
        )
        if not needs_grad:
            depth_out = crisp_b1hw
        elif mode in ("raw_ift", "damped_ift"):
            damp = 0.0 if mode == "raw_ift" else float(cfg.damping_eps)
            depth_out = _AttachEsdfIftGradFn.apply(
                crisp_b1hw,
                hit_bhw,
                cam_pos,
                cam_rot,
                scene_ids,
                self._dirs_cam,
                self._bank.handle,
                self._intrinsics.near_m,
                self._intrinsics.max_depth_m,
                self._max_steps,
                self._step_scale,
                self._hit_eps,
                self._secant_refine,
                damp,
                self._mirror_xy,
                cfg.pool_mode,
                cfg.pool_stride,
                cfg.softmin_beta,
            )
        elif mode == "raw_soft":
            depth_out = _AttachEsdfVolumetricGradFn.apply(
                crisp_b1hw,
                cam_pos,
                cam_rot,
                scene_ids,
                self._dirs_cam,
                self._bank.handle,
                self._intrinsics.near_m,
                self._intrinsics.max_depth_m,
                self._volumetric_steps,
                cfg.cone_tau0_m,
                0.0,
                0.0,
                0.0,
                self._mirror_xy,
                cfg.pool_mode,
                cfg.pool_stride,
                cfg.softmin_beta,
            )
        elif mode == "bounded_smooth":
            depth_out = _AttachEsdfVolumetricGradFn.apply(
                crisp_b1hw,
                cam_pos,
                cam_rot,
                scene_ids,
                self._dirs_cam,
                self._bank.handle,
                self._intrinsics.near_m,
                self._intrinsics.max_depth_m,
                self._volumetric_steps,
                cfg.cone_tau0_m,
                cfg.cone_c_px,
                cfg.jump_sat_m,
                cfg.ray_grad_bound,
                self._mirror_xy,
                cfg.pool_mode,
                cfg.pool_stride,
                cfg.softmin_beta,
            )
        elif mode == "zo_pose_fd":
            depth_out = _AttachEsdfZeroOrderPoseFdFn.apply(
                crisp_b1hw,
                cam_pos,
                cam_rot,
                scene_ids,
                self._dirs_cam,
                self._bank.handle,
                self._intrinsics.near_m,
                self._intrinsics.max_depth_m,
                self._max_steps,
                self._step_scale,
                self._hit_eps,
                self._mirror_xy,
                self._zo_fd_eps,
            )
        else:
            raise ValueError(
                f"EsdfDepthRenderer does not handle backward mode {mode!r} directly "
                "(use NeuralVisionJacobian wrapper for 'neural_jacobian')"
            )

        return RenderOutput(
            depth=depth_out,
            valid_mask=hit_bhw.unsqueeze(1),
            aux={"cos_inc": cos_inc_bhw.unsqueeze(1)},
        )
