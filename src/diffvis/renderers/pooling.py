"""Pluggable spatial pooling / subsampling protocol for rendering backward passes."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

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

    def pool_grad(
        self,
        grad_depth: Tensor,
        crisp_depth: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        """Return pooled ``(grad_low, optional_ray_offsets)`` for backward evaluation."""
