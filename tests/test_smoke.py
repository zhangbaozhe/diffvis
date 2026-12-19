"""End-to-end smoke tests for the ``diffvis`` repository bootstrap."""

from __future__ import annotations

from pathlib import Path

import newton
import pytest
import torch
import warp as wp
from omegaconf import OmegaConf

import diffvis
from diffvis import _cuda, algos, core, diagnostics, envs, models, physics, renderers


def test_package_layout_and_protocols() -> None:
    """Verify all top-level packages and core typed contracts import cleanly."""
    assert diffvis.__version__ == "0.1.0"
    cfg = core.BoundedBackwardConfig()
    assert cfg.mode == "bounded_smooth"
    assert cfg.pool_mode == "avg"
    assert cfg.khop_mode == "one_hop"

    assert hasattr(renderers, "DepthRenderer")
    assert hasattr(renderers, "BackwardPooler")
    assert hasattr(renderers, "VisualEchoGate")
    assert hasattr(renderers, "NeuralVisionJacobian")
    assert hasattr(physics, "FeatherstoneContactConfig")
    assert hasattr(physics, "WarpMacroStep")
    assert hasattr(envs, "BaseDiffVisualEnv")
    assert hasattr(models, "VisualEncoder")
    assert hasattr(algos, "BaseTrainer")
    assert hasattr(diagnostics, "DiagnosticProbe")


def test_ste_attachment_semantics() -> None:
    """Verify STE preserves exact forward values while routing backward gradients."""
    fwd = torch.tensor([1.0, 2.0, 3.0], requires_grad=False)
    x = torch.tensor([0.5, -1.0, 2.0], requires_grad=True)
    surrogate = 3.0 * x
    out = renderers.attach_ste(fwd, surrogate)
    assert torch.equal(out.detach(), fwd)
    out.sum().backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.full_like(x, 3.0))


def test_default_config_loads() -> None:
    """Verify the base OmegaConf YAML parses cleanly."""
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = OmegaConf.load(cfg_path)
    assert cfg.renderer.mode == "bounded_smooth"
    assert cfg.physics.solver == "featherstone"
    assert bool(cfg.physics.use_tile_gemm) is True


def test_warp_and_newton_import() -> None:
    """Verify Warp and Newton SolverFeatherstone are available."""
    assert hasattr(newton.solvers, "SolverFeatherstone")
    assert hasattr(newton, "CollisionPipeline")
    assert hasattr(wp, "Tape")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_aot_cuda_extension_smoke() -> None:
    """Verify AOT-compiled ``_diffvis_cuda`` loads and executes on GPU."""
    assert _cuda.is_available(), "Expected compiled _diffvis_cuda extension"
    info = _cuda.build_info()
    assert "cuda=" in info and "arch=" in info

    x = torch.tensor([1.5, -2.0, 0.25, 4.0], device="cuda", dtype=torch.float32)
    y = _cuda.smoke_add_one(x)
    assert y.is_cuda
    assert torch.equal(y, x + 1.0)
