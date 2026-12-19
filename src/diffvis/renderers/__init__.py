"""Unified differentiable depth rendering interfaces and backends."""

from __future__ import annotations

from .base import DepthRenderer, attach_ste
from .bounded_ops import VisualEchoGate
from .neural_jacobian import (
    NeuralJacobianConfig,
    NeuralVisionJacobian,
    SurrogateArch,
    SurrogateConditioning,
)
from .pooling import BackwardPooler

__all__ = [
    "BackwardPooler",
    "DepthRenderer",
    "NeuralJacobianConfig",
    "NeuralVisionJacobian",
    "SurrogateArch",
    "SurrogateConditioning",
    "VisualEchoGate",
    "attach_ste",
]
