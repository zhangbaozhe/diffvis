"""Visual echo truncation and bounded operator interfaces."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from torch import Tensor

from diffvis.core import KHopMode


@runtime_checkable
class VisualEchoGate(Protocol):
    """Enforces exact k-hop visual echo truncation without cutting physics chains."""

    @property
    def khop_mode(self) -> KHopMode:
        """Visual recursion mode (``full`` or ``one_hop``)."""

    def split_visual_feature(self, visual_feat: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(feat_full, feat_for_next_pose)`` separating visual recursion."""
