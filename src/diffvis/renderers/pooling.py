"""Pluggable spatial pooling / subsampling operators for rendering backward passes.

All operators are channel-agnostic ``(B, C, H, W)`` and preserve exact total
gradient energy across stride ``s`` so ablations across ``stride in {1, 2, 4}``
and ``mode in {none, avg, min, softmin, max, stratified_jitter}`` stay strictly
scale-matched:
  - ``avg``: patch sum ``s^2 * mean(g)`` at tile-center ray direction.
  - ``softmin(beta)``: ``w = softmax(-beta * depth)`` over each ``s x s`` patch;
    interpolates smoothly from ``avg`` (``beta -> 0``) to ``min`` (``beta -> inf``).
  - ``min``: nearest foreground pixel ``p* = argmin(depth)`` with ``s^2 * g[p*]``.
  - ``max``: peak gradient pixel ``p* = argmax(|g|)`` with ``s^2 * g[p*]``.
  - ``stratified_jitter``: uniform random pixel ``p* ~ U(s x s)`` with ``s^2 * g[p*]``
    (exact unbiased Monte-Carlo estimator of the full-resolution gradient).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from torch import Tensor

from diffvis.core import PoolingMode


@runtime_checkable
class BackwardPooler(Protocol):
    """Downsamples incoming upstream depth gradients ``(B, C, H, W)`` for backward."""

    @property
    def mode(self) -> PoolingMode:
        """Pooling mode identifier."""

    @property
    def stride(self) -> int:
        """Spatial downsampling stride ``s``."""

    def pool_grad_and_rays(
        self,
        grad_depth: Tensor,
        crisp_depth: Tensor,
        full_dirs_cam: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Return ``(grad_low, dirs_low, flat_tile_indices)`` for backward pass."""


def _unfold_patches(x: Tensor, stride: int) -> Tensor:
    """Reshape ``(B, C, H, W)`` -> ``(B, C, H//s, W//s, s*s)``."""
    b, c, h, w = x.shape
    if h % stride != 0 or w % stride != 0:
        raise ValueError(
            f"Spatial dims ({h}, {w}) must be divisible by pool stride {stride}"
        )
    hs, ws = h // stride, w // stride
    return (
        x.reshape(b, c, hs, stride, ws, stride)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(b, c, hs, ws, stride * stride)
    )


def _unfold_dirs(dirs_cam: Tensor, batch_size: int, stride: int) -> Tensor:
    """Reshape ``(H, W, 3)`` or ``(B, H, W, 3)`` -> ``(B, H//s, W//s, s*s, 3)``."""
    if dirs_cam.ndim == 3:
        h, w, _ = dirs_cam.shape
        hs, ws = h // stride, w // stride
        d = (
            dirs_cam.reshape(hs, stride, ws, stride, 3)
            .permute(0, 2, 1, 3, 4)
            .reshape(1, hs, ws, stride * stride, 3)
        )
        return d.expand(batch_size, hs, ws, stride * stride, 3)
    if dirs_cam.ndim == 4:
        b, h, w, _ = dirs_cam.shape
        hs, ws = h // stride, w // stride
        return (
            dirs_cam.reshape(b, hs, stride, ws, stride, 3)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, hs, ws, stride * stride, 3)
        )
    raise ValueError(
        f"dirs_cam must have shape (H, W, 3) or (B, H, W, 3); got {tuple(dirs_cam.shape)}"
    )


def gather_tile_field(field_bhw: Tensor, tile_idx: Tensor, stride: int) -> Tensor:
    """Gather a per-pixel ``(B, H, W)`` field at winning ``(B, H//s, W//s)`` tile indices."""
    patches = _unfold_patches(field_bhw.unsqueeze(1), stride).squeeze(1)
    return patches.gather(-1, tile_idx.unsqueeze(-1)).squeeze(-1)


class SpatialBackwardPooler:
    """Concrete scale-preserving spatial pooler implementing all 6 ``PoolingMode``s."""

    def __init__(
        self,
        mode: PoolingMode = "avg",
        stride: int = 4,
        *,
        softmin_beta: float = 4.0,
    ) -> None:
        if stride < 1:
            raise ValueError(f"stride must be >= 1; got {stride}")
        self._mode: PoolingMode = mode
        self._stride = int(stride)
        self._softmin_beta = float(softmin_beta)

    @property
    def mode(self) -> PoolingMode:
        return self._mode

    @property
    def stride(self) -> int:
        return self._stride

    def pool_grad_and_rays(
        self,
        grad_depth: Tensor,
        crisp_depth: Tensor,
        full_dirs_cam: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Pool ``grad_depth (B, C, H, W)`` and select/blend backward rays.

        Returns:
            grad_low: ``(B, C, H//s, W//s)`` scale-preserved pooled gradients.
            dirs_low: ``(H//s, W//s, 3)`` (shared for ``avg``) or
                ``(B, H//s, W//s, 3)`` (per-lane for adaptive/jittered modes).
            tile_idx: ``(B, H//s, W//s)`` int64 index inside each ``s x s`` patch
                for discrete-selection modes (``min``, ``max``, ``stratified_jitter``),
                or ``None`` for smooth modes (``none``, ``avg``, ``softmin``).
        """
        s = self._stride
        if self._mode == "none" or s == 1:
            return grad_depth.contiguous(), full_dirs_cam.contiguous(), None

        b, c, h, w = grad_depth.shape
        hs, ws = h // s, w // s
        area = float(s * s)

        if self._mode == "avg":
            grad_low = F.avg_pool2d(grad_depth, kernel_size=s, stride=s) * area
            if full_dirs_cam.ndim == 3:
                d_mean = full_dirs_cam.reshape(hs, s, ws, s, 3).mean(dim=(1, 3))
                dirs_low = F.normalize(d_mean, dim=-1).contiguous()
            else:
                d_mean = full_dirs_cam.reshape(b, hs, s, ws, s, 3).mean(dim=(2, 4))
                dirs_low = F.normalize(d_mean, dim=-1).contiguous()
            return grad_low.contiguous(), dirs_low, None

        grad_patches = _unfold_patches(grad_depth, s)  # (B, C, hs, ws, s^2)
        dirs_patches = _unfold_dirs(full_dirs_cam, b, s)  # (B, hs, ws, s^2, 3)

        if self._mode == "softmin":
            # Depth reference uses channel 0 when C > 1 (e.g., RGB-D future hook).
            depth_patches = _unfold_patches(
                crisp_depth[:, :1], s
            )  # (B, 1, hs, ws, s^2)
            weights = torch.softmax(-self._softmin_beta * depth_patches, dim=-1)
            grad_low = area * (weights * grad_patches).sum(dim=-1)
            w_ray = weights.squeeze(1).unsqueeze(-1)  # (B, hs, ws, s^2, 1)
            dirs_low = F.normalize((w_ray * dirs_patches).sum(dim=-2), dim=-1)
            return grad_low.contiguous(), dirs_low.contiguous(), None

        if self._mode == "min":
            depth_patches = _unfold_patches(crisp_depth[:, :1], s).squeeze(1)
            tile_idx = depth_patches.argmin(dim=-1)  # (B, hs, ws)
        elif self._mode == "max":
            mag_patches = grad_patches.abs().sum(dim=1)  # (B, hs, ws, s^2)
            tile_idx = mag_patches.argmax(dim=-1)
        elif self._mode == "stratified_jitter":
            tile_idx = torch.randint(
                0,
                s * s,
                (b, hs, ws),
                device=grad_depth.device,
                dtype=torch.int64,
                generator=generator,
            )
        else:
            raise ValueError(f"Unsupported pooling mode: {self._mode!r}")

        idx_grad = tile_idx.unsqueeze(1).unsqueeze(-1).expand(b, c, hs, ws, 1)
        grad_low = area * grad_patches.gather(-1, idx_grad).squeeze(-1)

        idx_dir = tile_idx.unsqueeze(-1).unsqueeze(-1).expand(b, hs, ws, 1, 3)
        dirs_low = dirs_patches.gather(-2, idx_dir).squeeze(-2)
        return grad_low.contiguous(), dirs_low.contiguous(), tile_idx
