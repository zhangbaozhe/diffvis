# `diffvis`

Bounded and smooth differentiable depth rendering for active visual robotics control across 1st-order DiffRL, Dreamer world models, closed-loop Visual Mimic, and model-free RL.

## Quickstart

```bash
# 1. Create virtualenv, resolve dependencies, and build the AOT CUDA extension
uv sync

# 2. Install local pre-commit hooks (ruff + clang-format + hygiene checks)
uv run pre-commit install

# 3. Verify toolchain, Warp/Newton, and compiled CUDA extension
uv run pytest tests/test_smoke.py
```

### Build Flags

- `DIFFVIS_BUILD_CUDA=OFF`: skip compiling `diffvis._cuda._diffvis_cuda` (CPU-only environments).
- `CMAKE_CUDA_ARCHITECTURES=120`: override GPU compute capability auto-detection via `nvidia-smi`.

## Repository Layout

```text
diffvis/
├── agent_docs/             # Architecture design & milestone specs
├── configs/                # Composable OmegaConf YAML configs (env / renderer / algo)
├── scripts/                # Training, evaluation, and diagnostic entrypoints
├── src/diffvis/
│   ├── _cuda/              # AOT CMake/CUDA PyTorch custom-op extension (_diffvis_cuda)
│   ├── core/               # Typed specs, camera intrinsics, backward/pooling configs
│   ├── renderers/          # In-house ESDF-CUDA, Mesh-Warp BVH, 3DGS-CUDA, NeuralVisionJacobian
│   ├── physics/            # Newton SolverFeatherstone + Warp-PyTorch zero-copy autograd bridge
│   ├── envs/               # GPU-batched active-perception environments + aligned scene assets
│   ├── models/             # Shared DepthCNN + ProprioMLP + Actor / Critic interfaces
│   ├── algos/              # diffrl (SHAC/SAPO/SVG1/SDPG), dreamer, mimic, baselines (PPO)
│   └── diagnostics/        # Spectral J^H, bias-variance cosine, silhouette & active-vision probes
└── tests/                  # Smoke, finite-difference, and autograd path unit tests
```
