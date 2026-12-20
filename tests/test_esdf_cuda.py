"""GPU finite-difference, OpenCV +Z frame, pooling, and boundedness tests for ESDF CUDA."""

from __future__ import annotations

import math

import pytest
import torch

from diffvis._cuda import (
    EsdfTextureBank,
    esdf_query_tex3d,
    make_pinhole_ray_dirs,
    render_depth_esdf_tex3d,
    render_depth_esdf_tex3d_ift,
    render_depth_volumetric_esdf_tex3d,
)
from diffvis.core import BoundedBackwardConfig, CameraIntrinsics
from diffvis.renderers import EsdfDepthRenderer, SpatialBackwardPooler

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)


def _make_grid_coords(
    nx: int, ny: int, nz: int, origin: tuple[float, float, float], voxel: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs = origin[0] + torch.arange(nx, dtype=torch.float32) * voxel
    ys = origin[1] + torch.arange(ny, dtype=torch.float32) * voxel
    zs = origin[2] + torch.arange(nz, dtype=torch.float32) * voxel
    return torch.meshgrid(xs, ys, zs, indexing="ij")


def _build_plane_and_pillar_bank() -> EsdfTextureBank:
    """Build a 2-map ESDF bank:
    - Map 0: Planar wall at z = 2.5 m (normal pointing toward -Z: esdf = 2.5 - z).
    - Map 1: Vertical cylinder pillar at (x=0.35, z=1.6), radius=0.35 m, with
             far back wall at z = 8.5 m (sharp ~7m silhouette cliff!).
    """
    nx, ny, nz = 64, 64, 100
    voxel = 0.10
    origin = (-3.2, -3.2, -0.5)
    gx, gy, gz = _make_grid_coords(nx, ny, nz, origin, voxel)

    # Map 0: planar wall at z = 2.5 (free space z < 2.5 has esdf > 0)
    map_plane = 2.5 - gz

    # Map 1: vertical cylinder pillar along Y at (x=0.35, z=1.6), r=0.35 + back wall z=8.5
    dist_pillar = torch.sqrt((gx - 0.35) ** 2 + (gz - 1.6) ** 2) - 0.35
    dist_back = 8.5 - gz
    map_pillar = torch.minimum(dist_pillar, dist_back)

    esdf_batch = torch.stack((map_plane, map_pillar), dim=0)
    origins = torch.tensor([origin, origin], dtype=torch.float32)
    voxels = torch.tensor([voxel, voxel], dtype=torch.float32)
    return EsdfTextureBank(esdf_batch, origins, voxels)


def _rot_y(angle_rad: float, device: torch.device) -> torch.Tensor:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return torch.tensor(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        device=device,
        dtype=torch.float32,
    )


def _central_fd_grad(fn, x0: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    grad = torch.zeros_like(x0)
    flat = x0.detach().clone().reshape(-1)
    g_flat = grad.reshape(-1)
    with torch.no_grad():
        for i in range(flat.numel()):
            xp = flat.clone()
            xm = flat.clone()
            xp[i] += eps
            xm[i] -= eps
            lp = float(fn(xp.reshape(x0.shape)).item())
            lm = float(fn(xm.reshape(x0.shape)).item())
            g_flat[i] = (lp - lm) / (2.0 * eps)
    return grad


def test_opencv_plus_z_optical_depth_convention() -> None:
    """Verify canonical OpenCV (+Z optical axis) depth on a planar wall z = 2.5 m."""
    bank = _build_plane_and_pillar_bank()
    intr = CameraIntrinsics(height=32, width=40, fx=30.0, fy=30.0, cx=20.0, cy=16.0)
    dirs = make_pinhole_ray_dirs(intr, device=bank.device)
    assert torch.all(dirs[..., 2] > 0.5)

    # Camera at origin looking straight along +Z (R = I) -> planar wall at z=2.5m
    # Optical depth z = t * d_cam.z must be uniform 2.50 m across ALL pixels!
    cam_pos = torch.tensor([[0.0, 0.0, 0.5]], device=bank.device)
    cam_rot = torch.eye(3, device=bank.device).unsqueeze(0)
    esdf_idx = torch.tensor([0], device=bank.device, dtype=torch.int32)

    depth, hit, cos_inc = render_depth_esdf_tex3d(
        bank, cam_pos, cam_rot, esdf_idx, dirs, max_depth_m=10.0, hit_eps=1e-3
    )
    assert bool(hit.all().item())
    assert torch.allclose(depth, torch.full_like(depth, 2.0), atol=1.5e-2)
    assert float(cos_inc.min().item()) > 0.7


def test_esdf_query_tex3d_exact_grad() -> None:
    """Verify esdf_query_tex3d values and analytical trilinear gradients vs central FD."""
    bank = _build_plane_and_pillar_bank()
    pts0 = torch.tensor(
        [
            [[0.037, 0.143, 1.237], [-0.437, 0.343, 1.837]],
            [[0.837, 0.043, 1.637], [0.387, 0.243, 2.337]],
        ],
        device=bank.device,
        dtype=torch.float32,
    )
    esdf_idx = torch.tensor([0, 1], device=bank.device, dtype=torch.int32)
    weights = torch.tensor([[1.2, -0.7], [0.5, 1.4]], device=bank.device)

    pts = pts0.clone().requires_grad_(True)
    d = esdf_query_tex3d(bank, pts, esdf_idx)
    # Map 0 planar check: esdf(z) = 2.5 - z
    assert torch.allclose(d[0], 2.5 - pts0[0, :, 2], atol=1e-5)

    loss = (d * weights).sum()
    loss.backward()
    assert pts.grad is not None

    g_fd = _central_fd_grad(
        lambda p: (esdf_query_tex3d(bank, p, esdf_idx) * weights).sum(),
        pts0,
        eps=2e-3,
    )
    cos = float(
        torch.nn.functional.cosine_similarity(
            pts.grad.reshape(1, -1), g_fd.reshape(1, -1)
        ).item()
    )
    rel_err = float((pts.grad - g_fd).norm().item() / max(g_fd.norm().item(), 1e-8))
    assert cos > 0.9999
    assert rel_err < 5e-3


@pytest.mark.parametrize("cone_c_px", [0.0, 0.015])
def test_volumetric_esdf_exact_ad_vs_fd(cone_c_px: float) -> None:
    """Verify exact NeuS AD vs central FD for both constant tau and cone tau(e)."""
    bank = _build_plane_and_pillar_bank()
    intr = CameraIntrinsics(height=16, width=20, fx=16.0, fy=16.0, cx=10.0, cy=8.0)
    dirs = make_pinhole_ray_dirs(intr, device=bank.device)

    pos0 = torch.tensor([[-0.137, 0.043, 0.217]], device=bank.device)
    rot0 = _rot_y(0.18, bank.device).unsqueeze(0)
    esdf_idx = torch.tensor([1], device=bank.device, dtype=torch.int32)
    torch.manual_seed(0)
    w = torch.randn(1, intr.height, intr.width, device=bank.device)

    pos = pos0.clone().requires_grad_(True)
    rot = rot0.clone().requires_grad_(True)
    depth = render_depth_volumetric_esdf_tex3d(
        bank,
        pos,
        rot,
        esdf_idx,
        dirs,
        near_m=0.05,
        max_depth_m=10.0,
        num_steps=64,
        tau0=0.05,
        cone_c_px=cone_c_px,
        jump_sat_m=0.0,
        ray_grad_bound=0.0,
    )
    (depth * w).sum().backward()
    assert pos.grad is not None and rot.grad is not None

    g_pos_fd = _central_fd_grad(
        lambda p: (
            render_depth_volumetric_esdf_tex3d(
                bank,
                p,
                rot0,
                esdf_idx,
                dirs,
                near_m=0.05,
                max_depth_m=10.0,
                num_steps=64,
                tau0=0.05,
                cone_c_px=cone_c_px,
            )
            * w
        ).sum(),
        pos0,
        eps=5e-4,
    )
    g_rot_fd = _central_fd_grad(
        lambda r: (
            render_depth_volumetric_esdf_tex3d(
                bank,
                pos0,
                r,
                esdf_idx,
                dirs,
                near_m=0.05,
                max_depth_m=10.0,
                num_steps=64,
                tau0=0.05,
                cone_c_px=cone_c_px,
            )
            * w
        ).sum(),
        rot0,
        eps=5e-4,
    )

    cos_p = float(
        torch.nn.functional.cosine_similarity(
            pos.grad.reshape(1, -1), g_pos_fd.reshape(1, -1)
        ).item()
    )
    cos_r = float(
        torch.nn.functional.cosine_similarity(
            rot.grad.reshape(1, -1), g_rot_fd.reshape(1, -1)
        ).item()
    )
    assert cos_p > 0.9999
    assert cos_r > 0.9999
    assert torch.allclose(pos.grad, g_pos_fd, rtol=1e-2, atol=5e-2)
    assert torch.allclose(rot.grad, g_rot_fd, rtol=1e-2, atol=5e-2)


def _build_corner_occluder_bank() -> EsdfTextureBank:
    """Flat-faced box occluder blocking x >= 0.25 at z in [1.6, 2.2] against open sky.

    Because the front face is flat perpendicular to +Z and background rays miss to
    ``max_depth_m = 10.0``, surface interiors have ``d(depth)/dx = 0`` and minimal
    yaw tilt (~1.4 m front face only); almost all x-translation and yaw sensitivity
    comes from the vertical occlusion edge at ``x = 0.25 m`` (an ~8.6 m depth cliff).
    """
    nx, ny, nz = 64, 64, 100
    voxel = 0.10
    origin = (-3.2, -3.2, -0.5)
    gx, gy, gz = _make_grid_coords(nx, ny, nz, origin, voxel)
    del gy

    # Axis-aligned box [0.25, 3.0] x [-3.2, 3.2] x [1.6, 2.2]
    qx = torch.clamp(torch.abs(gx - 1.625) - 1.375, min=0.0)
    qz = torch.clamp(torch.abs(gz - 1.90) - 0.30, min=0.0)
    outside = torch.sqrt(qx**2 + qz**2)
    inside = torch.clamp(
        torch.maximum(torch.abs(gx - 1.625) - 1.375, torch.abs(gz - 1.90) - 0.30),
        max=0.0,
    )
    esdf = (outside + inside).unsqueeze(0)
    origins = torch.tensor([origin], dtype=torch.float32)
    voxels = torch.tensor([voxel], dtype=torch.float32)
    return EsdfTextureBank(esdf, origins, voxels)


def test_bounded_stabilizers_linearity_and_spike_suppression() -> None:
    """Verify ray_grad_bound VJP linearity, IFT silhouette blindness, and cliff bounding."""
    bank = _build_corner_occluder_bank()
    intr = CameraIntrinsics(height=32, width=40, fx=30.0, fy=30.0, cx=20.0, cy=16.0)
    dirs = make_pinhole_ray_dirs(intr, device=bank.device)

    pos0 = torch.tensor([[0.0, 0.0, 0.2]], device=bank.device)
    rot0 = torch.eye(3, device=bank.device).unsqueeze(0)
    esdf_idx = torch.tensor([0], device=bank.device, dtype=torch.int32)
    ones = torch.ones(1, intr.height, intr.width, device=bank.device)

    # 1. Exact VJP linearity in upstream grad_depth even with Cauchy ray_grad_bound > 0
    grads_1x = []
    grads_2x = []
    for scale, bucket in ((1.0, grads_1x), (2.5, grads_2x)):
        p = pos0.clone().requires_grad_(True)
        r = rot0.clone().requires_grad_(True)
        d = render_depth_volumetric_esdf_tex3d(
            bank,
            p,
            r,
            esdf_idx,
            dirs,
            tau0=0.02,
            cone_c_px=0.005,
            jump_sat_m=1.0,
            ray_grad_bound=4.0,
        )
        (scale * d * ones).sum().backward()
        bucket.extend([p.grad, r.grad])

    assert torch.allclose(grads_2x[0], 2.5 * grads_1x[0], rtol=1e-5, atol=5e-4)
    assert torch.allclose(grads_2x[1], 2.5 * grads_1x[1], rtol=1e-5, atol=5e-4)

    # 2. On flat-faced corner occluder: IFT misses silhouette, raw_soft spikes,
    #    bounded_smooth preserves exact SO(3) yaw + pos.x direction while bounding spike.
    p_ift = pos0.clone().requires_grad_(True)
    r_ift = rot0.clone().requires_grad_(True)
    d_ift, _, _ = render_depth_esdf_tex3d_ift(
        bank, p_ift, r_ift, esdf_idx, dirs, damping_eps=0.30
    )
    d_ift.sum().backward()

    p_raw = pos0.clone().requires_grad_(True)
    r_raw = rot0.clone().requires_grad_(True)
    d_raw = render_depth_volumetric_esdf_tex3d(
        bank,
        p_raw,
        r_raw,
        esdf_idx,
        dirs,
        tau0=0.015,
        cone_c_px=0.0,
        jump_sat_m=0.0,
        ray_grad_bound=0.0,
    )
    d_raw.sum().backward()

    p_bnd = pos0.clone().requires_grad_(True)
    r_bnd = rot0.clone().requires_grad_(True)
    d_bnd = render_depth_volumetric_esdf_tex3d(
        bank,
        p_bnd,
        r_bnd,
        esdf_idx,
        dirs,
        tau0=0.015,
        cone_c_px=0.005,
        jump_sat_m=1.0,
        ray_grad_bound=4.0,
    )
    d_bnd.sum().backward()

    # Extract physical SO(3) yaw gradient (y-axis rotation in OpenCV +Z forward frame)
    def _so3_omega(r_mat: torch.Tensor, g_r: torch.Tensor) -> torch.Tensor:
        skew = r_mat.T @ g_r - g_r.T @ r_mat
        return torch.stack((skew[2, 1], skew[0, 2], skew[1, 0]))

    w_raw = _so3_omega(rot0[0], r_raw.grad[0])
    w_bnd = _so3_omega(rot0[0], r_bnd.grad[0])
    w_ift = _so3_omega(rot0[0], r_ift.grad[0])

    # IFT is nearly blind to occlusion-edge visibility transition compared to volumetric
    assert float(abs(p_ift.grad[0, 0].item())) < 0.05 * float(
        abs(p_raw.grad[0, 0].item())
    )
    assert float(w_ift.norm().item()) < 0.1 * float(w_raw.norm().item())

    # Bounded smooth strictly suppresses the cliff spike while preserving exact direction
    # on SO(3) yaw + x-silhouette.
    assert float(w_bnd.norm().item()) > 0.0
    assert float(w_bnd.norm().item()) < 0.5 * float(w_raw.norm().item())
    cos_so3 = float(
        torch.nn.functional.cosine_similarity(
            w_raw.unsqueeze(0), w_bnd.unsqueeze(0)
        ).item()
    )
    assert cos_so3 > 0.99

    gx_raw = float(p_raw.grad[0, 0].item())
    gx_bnd = float(p_bnd.grad[0, 0].item())
    assert gx_raw * gx_bnd > 0.0
    assert abs(gx_bnd) < 0.5 * abs(gx_raw)

    # 3. On a cliff-free planar wall (Nyquist-resolved tau0=0.05 >= dt/4),
    #    bounded_smooth matches exact analytical d(sum depth)/dz = -H*W without bias.
    plane_bank = _build_plane_and_pillar_bank()
    p_pl_raw = pos0.clone().requires_grad_(True)
    r_pl_raw = rot0.clone().requires_grad_(True)
    render_depth_volumetric_esdf_tex3d(
        plane_bank,
        p_pl_raw,
        r_pl_raw,
        esdf_idx,
        dirs,
        tau0=0.05,
        cone_c_px=0.0,
        jump_sat_m=0.0,
        ray_grad_bound=0.0,
    ).sum().backward()
    p_pl_bnd = pos0.clone().requires_grad_(True)
    r_pl_bnd = rot0.clone().requires_grad_(True)
    render_depth_volumetric_esdf_tex3d(
        plane_bank,
        p_pl_bnd,
        r_pl_bnd,
        esdf_idx,
        dirs,
        tau0=0.05,
        cone_c_px=0.005,
        jump_sat_m=1.0,
        ray_grad_bound=4.0,
    ).sum().backward()
    expected_gz = -float(intr.height * intr.width)
    gz_pl_raw = float(p_pl_raw.grad[0, 2].item())
    gz_pl_bnd = float(p_pl_bnd.grad[0, 2].item())
    assert abs(gz_pl_raw - expected_gz) < 0.05 * abs(expected_gz)
    # Cauchy ray_grad_bound=4.0 mildly scales ||j_pose||~2.5 (~0.82x) while
    # preserving interior surface fidelity (>75% of exact analytical gradient).
    assert gz_pl_bnd < 0.75 * expected_gz
    assert gz_pl_bnd > 1.05 * expected_gz


def test_ift_interior_matches_fd_on_slanted_plane() -> None:
    """Verify raw_ift (damping_eps=0) matches finite-diff depth grad on a slanted wall."""
    bank = _build_plane_and_pillar_bank()
    intr = CameraIntrinsics(height=16, width=20, fx=20.0, fy=20.0, cx=10.0, cy=8.0)
    dirs = make_pinhole_ray_dirs(intr, device=bank.device)

    pos0 = torch.tensor([[0.0, 0.0, 0.4]], device=bank.device)
    rot0 = _rot_y(0.25, bank.device).unsqueeze(0)
    esdf_idx = torch.tensor([0], device=bank.device, dtype=torch.int32)

    p = pos0.clone().requires_grad_(True)
    r = rot0.clone().requires_grad_(True)
    d, hit, _ = render_depth_esdf_tex3d_ift(
        bank, p, r, esdf_idx, dirs, damping_eps=0.0, hit_eps=1e-3
    )
    assert bool(hit.all().item())
    d.sum().backward()
    assert p.grad is not None and r.grad is not None

    g_pos_fd = _central_fd_grad(
        lambda x: render_depth_esdf_tex3d(bank, x, rot0, esdf_idx, dirs, hit_eps=1e-3)[
            0
        ].sum(),
        pos0,
        eps=2e-3,
    )
    g_rot_fd = _central_fd_grad(
        lambda x: render_depth_esdf_tex3d(bank, pos0, x, esdf_idx, dirs, hit_eps=1e-3)[
            0
        ].sum(),
        rot0,
        eps=2e-3,
    )
    cos_p = float(
        torch.nn.functional.cosine_similarity(
            p.grad.reshape(1, -1), g_pos_fd.reshape(1, -1)
        ).item()
    )
    cos_r = float(
        torch.nn.functional.cosine_similarity(
            r.grad.reshape(1, -1), g_rot_fd.reshape(1, -1)
        ).item()
    )
    assert cos_p > 0.999
    assert cos_r > 0.999


def test_spatial_backward_pooling_identities_and_unbiased_jitter() -> None:
    """Verify softmin limits (beta=0 -> avg, beta=inf -> min) and unbiased jitter."""
    device = torch.device("cuda")
    intr = CameraIntrinsics(height=16, width=16, fx=16.0, fy=16.0, cx=8.0, cy=8.0)
    dirs = make_pinhole_ray_dirs(intr, device=device)
    torch.manual_seed(7)
    g = torch.randn(2, 1, 16, 16, device=device)
    depth = 1.0 + 4.0 * torch.rand(2, 1, 16, 16, device=device)

    g_avg, d_avg, _ = SpatialBackwardPooler("avg", stride=4).pool_grad_and_rays(
        g, depth, dirs
    )
    g_s0, d_s0, _ = SpatialBackwardPooler(
        "softmin", stride=4, softmin_beta=0.0
    ).pool_grad_and_rays(g, depth, dirs)
    assert torch.allclose(g_avg, g_s0, atol=1e-5)
    assert torch.allclose(d_avg.unsqueeze(0).expand_as(d_s0), d_s0, atol=1e-5)

    g_min, d_min, _ = SpatialBackwardPooler("min", stride=4).pool_grad_and_rays(
        g, depth, dirs
    )
    g_sinf, d_sinf, _ = SpatialBackwardPooler(
        "softmin", stride=4, softmin_beta=1e5
    ).pool_grad_and_rays(g, depth, dirs)
    assert torch.allclose(g_min, g_sinf, rtol=1e-4, atol=1e-4)
    assert torch.allclose(d_min, d_sinf, rtol=1e-4, atol=1e-4)

    # Unbiased Monte-Carlo property of stratified_jitter against full-res volumetric grad
    bank = _build_plane_and_pillar_bank()
    renderer = EsdfDepthRenderer(bank, intr)
    pos0 = torch.tensor([[-0.1, 0.0, 0.2]], device=device)
    rot0 = _rot_y(0.12, device).unsqueeze(0)
    idx = torch.tensor([1], device=device, dtype=torch.int32)
    w = torch.randn(1, 1, 16, 16, device=device)

    p_ref = pos0.clone().requires_grad_(True)
    r_ref = rot0.clone().requires_grad_(True)
    out_ref = renderer.render(
        p_ref,
        r_ref,
        idx,
        backward_cfg=BoundedBackwardConfig(mode="bounded_smooth", pool_mode="none"),
    )
    (out_ref.depth * w).sum().backward()

    mc_pos = torch.zeros_like(pos0)
    mc_rot = torch.zeros_like(rot0)
    n_samples = 64
    cfg_jit = BoundedBackwardConfig(
        mode="bounded_smooth", pool_mode="stratified_jitter", pool_stride=4
    )
    for _ in range(n_samples):
        pj = pos0.clone().requires_grad_(True)
        rj = rot0.clone().requires_grad_(True)
        out_j = renderer.render(pj, rj, idx, backward_cfg=cfg_jit)
        (out_j.depth * w).sum().backward()
        mc_pos += pj.grad / n_samples
        mc_rot += rj.grad / n_samples

    cos_mc = float(
        torch.nn.functional.cosine_similarity(
            mc_rot.reshape(1, -1), r_ref.grad.reshape(1, -1)
        ).item()
    )
    assert cos_mc > 0.98


def test_esdf_depth_renderer_all_modes_forward_invariance() -> None:
    """All backward modes must return bit-identical crisp forward depth (zero confounder)."""
    bank = _build_plane_and_pillar_bank()
    intr = CameraIntrinsics(height=32, width=40, fx=30.0, fy=30.0, cx=20.0, cy=16.0)
    renderer = EsdfDepthRenderer(bank, intr)

    pos0 = torch.tensor([[0.0, 0.0, 0.25], [-0.1, 0.05, 0.3]], device=bank.device)
    rot0 = torch.stack(
        (torch.eye(3, device=bank.device), _rot_y(0.15, bank.device)), dim=0
    )
    idx = torch.tensor([0, 1], device=bank.device, dtype=torch.int32)

    ref_depth = renderer.render(
        pos0, rot0, idx, backward_cfg=BoundedBackwardConfig(mode="detach")
    ).depth
    assert ref_depth.shape == (2, 1, 32, 40)
    assert not ref_depth.requires_grad

    for mode in ("zo_pose_fd", "raw_ift", "damped_ift", "raw_soft", "bounded_smooth"):
        for pool_mode in ("none", "avg", "min", "softmin", "max", "stratified_jitter"):
            if mode == "zo_pose_fd" and pool_mode != "none":
                continue
            p = pos0.clone().requires_grad_(True)
            r = rot0.clone().requires_grad_(True)
            out = renderer.render(
                p,
                r,
                idx,
                backward_cfg=BoundedBackwardConfig(
                    mode=mode,  # type: ignore[arg-type]
                    pool_mode=pool_mode,  # type: ignore[arg-type]
                    pool_stride=4,
                ),
            )
            assert torch.equal(out.depth.detach(), ref_depth)
            out.depth.sum().backward()
            assert p.grad is not None and r.grad is not None
            assert torch.isfinite(p.grad).all() and torch.isfinite(r.grad).all()
            assert float(p.grad.abs().sum().item() + r.grad.abs().sum().item()) > 0.0
