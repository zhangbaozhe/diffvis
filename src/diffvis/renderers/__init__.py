"""Unified differentiable depth rendering interfaces and backends."""

from __future__ import annotations

from .base import DepthRenderer, attach_ste
from .bounded_ops import VisualEchoGate
from .esdf_cuda import EsdfDepthRenderer
from .neural_jacobian import (
    NeuralJacobianConfig,
    NeuralVisionJacobian,
    SurrogateArch,
    SurrogateConditioning,
)
from .pooling import BackwardPooler, SpatialBackwardPooler, gather_tile_field

__all__ = [
    "BackwardPooler",
    "DepthRenderer",
    "EsdfDepthRenderer",
    "NeuralJacobianConfig",
    "NeuralVisionJacobian",
    "SpatialBackwardPooler",
    "SurrogateArch",
    "SurrogateConditioning",
    "VisualEchoGate",
    "attach_ste",
    "gather_tile_field",
]
