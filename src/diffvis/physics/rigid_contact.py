"""Configuration for Newton Featherstone articulated + spring-damper contact physics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatherstoneContactConfig:
    """Verified Newton SolverFeatherstone + differentiable CollisionPipeline config."""

    dt: float = 2.5e-3
    substeps: int = 4
    angular_damping: float = 0.05
    update_mass_matrix_interval: int = 1
    use_tile_gemm: bool = True
    contact_ke: float = 2000.0
    contact_kd: float = 80.0
    contact_kf: float = 200.0
    contact_mu: float = 0.35
    soft_contact_gap: float | None = 0.05
