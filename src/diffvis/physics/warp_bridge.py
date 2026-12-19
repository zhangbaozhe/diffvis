"""Zero-copy Warp <-> PyTorch differentiable macro-step bridge protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from torch import Tensor


@runtime_checkable
class WarpMacroStep(Protocol):
    """Differentiable macro-step wrapping ``wp.Tape`` into a PyTorch autograd node."""

    def step(
        self,
        joint_q: Tensor,
        joint_qd: Tensor,
        action: Tensor,
        step_index: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Advance one macro-step and return ``(next_q, next_qd, body_pos, body_rot)``."""
