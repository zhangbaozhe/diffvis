# `diffvis` Architecture Design: Bounded & Smooth Differentiable Depth Rendering for Active Visual Control

**Date:** 2026-12-19
**Target Venues:** NeurIPS / ICML / CoRL (standalone foundational ML + differentiable robotics paper, strictly separated from `diff2`)
**Status:** Ready for Approval (builder-checked; Physics AD Spike **PASSED on Blackwell `sm_120`**)

---

## 1. Intent & Scientific Positioning

### Why This Repository Exists
Current differentiable RL wisdom (exemplified by *D.VA*, Haoxiang You et al., NeurIPS Spotlight) claims that visual observation gradients must be detached (`stop_gradient(image)`) because differentiating through rendering is slow, noisy, and causes catastrophic gradient explosion. However, that conclusion was drawn on passive, unoccluded control benchmarks (Ant, Cartpole, Hopper, Humanoid) using slow mesh rasterization (`PyTorch3D`).

`diffvis` is a standalone, self-contained PyTorch research repository designed to prove the opposite thesis for **egocentric visual robotics under occlusion (active perception)**:

1. **Three-Layer Failure Diagnosis**: Naive differentiable rendering fails in closed-loop visual control due to three compounding mechanisms:
   - *Interior vs. Silhouette Dichotomy*: Hard surface-normal IFT misses occlusion visibility transitions; naive soft volumetric / soft-splat rendering produces unbounded $O(\Delta z / \tau \cdot e_j)$ Dirac spikes at occlusion boundaries.
   - *Coherent 1D Silhouette Fan-in*: Hundreds of aligned pixels along an occluder edge constructively sum (`atomicAdd`) into the 6-DoF camera/body pose instead of canceling.
   - *Closed-Loop Spectral Radius Explosion ($J^H$)*: Gradients appear well-behaved at $H=1$, but multi-step BPTT compounds the visual-feedback Jacobian $\rho(J_{\text{vis}})^H$ exponentially.
2. **Representation-Agnostic Bounded-Smooth Visual Gradient Operator (100% In-House Control)**:
   - Because all white-box depth renderers are built in-house for depth only (**ESDF-CUDA**, **Mesh-Warp BVH**, **3DGS-CUDA**, with zero third-party `nvdiffrast`/`gsplat` forks), we have **full in-kernel control** over every soft surrogation formula, per-ray jump saturation, optical cone bandwidth, and arbitrary spatial pooling/subsampling (`avg`, `min`, `softmin`, `max`, `stratified_jitter`) — plus full differentiation wrt **both camera poses and dynamic rigid-body poses (`dyn_poses`)**.
3. **Black-Box Rendering via Task-Specific Training-Time Neural Vision Jacobian**:
   - Rather than attempting a universal zero-shot foundation neural renderer, we demonstrate a practical **training-time-only** methodology: train a tiny, task-specific neural network online on the current task's transitions to supply a smooth, bounded vision Jacobian for any black-box depth renderer, and discard it completely at deployment (zero deployment overhead).
   - Explicitly ablates **privileged training-time conditioning** (analogous to an asymmetric critic) vs. **strictly unprivileged proprio-only conditioning**.
4. **Cross-Paradigm Generality (True First-Order End-to-End Differentiability + Multiple Non-PPO Backends)**:
   - Every physics step AND every rendering step in the differentiable loop is genuinely first-order differentiable (`newton` articulated `SolverFeatherstone(use_tile_gemm=True)` + `dflex`-style spring-damper penalty contact inside `wp.Tape` + camera & dynamic-body rendering gradients — **empirically verified on Blackwell `sm_120`**).
   - Unifies **4 learning paradigms** on identical environments, shared visual feature extractors, and shared diagnostics:
     - **1st-Order DiffRL**: `SHAC`, `SAPO`, `SVG(1)` (vs. `D.VA` detach & rollout-level CoRL `SDPG`),
     - **Dreamer World Models**: `LatentDreamerV3` (2D RSSM baseline) vs. `VisualDreamer` (3D Geometry-Grounded & pure-imagination Neural-Jacobian Dreamer),
     - **Closed-Loop Differentiable Imitation (`VisualMimic` / `Diff-DAgger`)**: blind privileged teacher $\to$ vision student that spontaneously discovers active peeking/gaze behaviors never demonstrated by the teacher,
     - **Zero-Order Model-Free Baseline**: `PPO`.

### Multi-Venue Target Positioning (NeurIPS / ICML / CoRL)
The architecture supports flexible submission across all three top venues without rewriting the core codebase, by keeping each venue's distinct review bar in view:

| Target Venue | Primary Reviewer Preference | How This Architecture Accommodates It (Lightweight Hooks) |
| :--- | :--- | :--- |
| **NeurIPS** *(Primary Fit)* | Counter-intuitive optimization diagnosis (3-layer blowup) $\to$ clean unified operator $\to$ multi-geometry & cross-paradigm validation directly refuting *D.VA* (NeurIPS Spotlight). | Directly matched by our core framing, 4 backends, and 4 learning paradigms. |
| **ICML** | General POMDP closed-loop observation-gradient optimization theory; rigorous **bias–variance trade-off** justification (why bounded/saturated/pooled/$k$-hop biased gradients still point along true descent directions). | Pre-wire a lightweight **`bias_variance_probe.py`** in `diagnostics/` comparing bounded-smooth & `NeuralVisionJacobian` gradients against high-sample unbiased reference gradients (cosine alignment $\cos(\hat{g}, g^*)$ vs. variance reduction) to back formal theoretical propositions. |
| **CoRL** | Real-world robotics relevance, noisy depth-sensor robustness, and sim-to-real transfer (e.g., active peeking under D455-like noise/holes/flying pixels and real scanned scenes). | Pre-wire two optional, zero-overhead hooks: (1) `forward_sensor_noise` toggle in `renderers/base.py` (applies realistic depth noise/dropouts on crisp forward only via STE, keeping backward clean & bounded); (2) standard `.ply` 3DGS loader in `gs_cuda/` so real scanned tabletop/room scenes can be dropped in directly if targeting CoRL. |

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Single-stack pure PyTorch monorepo** (`Python >= 3.12`, `PyTorch 2.10 + CUDA 12.8`, Blackwell `sm_120` native, `uv`-managed).
- **100% decoupling from `diff2`**: No MINCO trajectory optimization, no Stage-1 pretrained V2-M checkpoints; every policy trains **from scratch** on a single GPU.
- **100% in-house depth-only differentiable renderers** across 3 white-box geometries (`ESDF`, `Mesh BVH`, `3DGS`) + 1 black-box task-specific `NeuralVisionJacobian`, all behind one unified `DepthRenderer` protocol with configurable backward soft surrogation and pooling.
- **Full end-to-end differentiable physics** via **`newton`** (`newton-physics/newton` GitHub `main`, verified `1.10.0.dev0` + `warp-lang 1.20.1`: `SolverFeatherstone(use_tile_gemm=True)` + differentiable `CollisionPipeline` with `dflex`-style spring-damper contact inside `wp.Tape`), ensuring genuine first-order gradients through both contact/articulated physics and dynamic-body visual rendering.
- **3 Active-Perception Robotics Tasks** where occlusion peeking / active gaze is physically mandatory.
- **Automated theoretical & empirical diagnostics** directly generating the paper's key curves and visual proofs ($J^H$ spectral growth, silhouette gradient maps, peeking metrics).

### Non-Goals
- No differentiable RGB rendering in the main benchmark (no textures, lighting, BRDF, or shading engines; keep `pooling.py`, `VisualEchoGate`, and `NeuralVisionJacobian` channel-agnostic `C` only as a lightweight future/appendix hook).
- No universal zero-shot foundation neural renderer or photorealistic RGB novel-view synthesis.
- No third-party forks of `nvdiffrast` or `gsplat`.
- No JAX / MJX / IsaacLab / `sheeprl` / `Rewarped` external framework wrappers.
- No humanoid terrain parkour (explicitly differentiated from *Super Visual Mimic*).
- No real-robot ROS deployment stack inside this paper repo.

### Anti-Goals (Failure Modes to Actively Prevent)
- **Cross-algorithm feature confounders**: Every algorithm must share the exact same `DepthCNN + ProprioMLP` feature extractor and action bounds.
- **Passive tasks where `detach` already saturates**: Every task must pass `scripts/verify_oracle_gap.py` proving `(Privileged Oracle success) - (Passive-FOV baseline success) >= 40%` before scaling experiments.
- **Forward distribution mismatch across backward modes**: All backward modes must receive the **exact same crisp forward depth image** (via STE) so performance differences stem strictly from gradient quality.
- **Fake "first-order" pipelines with hidden detaches**: Dynamic bodies (`dyn_poses`) and arm-object contacts must propagate genuine analytical gradients (not silently detached).
- **Post-hoc clipping masking instability**: Raw pose/body gradient norms and spectral ratios must be logged *before* any optimizer clipping to prove intrinsic boundedness.
- **CPU-bound non-batched loops**: All environments, renderers, Dreamer replay/imagination, Mimic, and PPO must run fully GPU-batched (`B = 64..512`).

---

## 3. Architectural Approaches Considered & Selection

Two weak options were eliminated early:
- **PyTorch + JAX/MJX hybrid**: Cross-framework DLPack + custom VJP glue doubles maintenance burden and slows research iteration.
- **IsaacLab fork**: Too heavy, non-differentiable physics, poor throughput for rendering-operator theory ablations.

Three viable pure-PyTorch architectures were evaluated:

| Approach | Summary | Trade-offs |
| :--- | :--- | :--- |
| **Approach 1 (Selected): Self-Contained PyTorch + In-House CUDA/Warp/Newton Monorepo** | Pure PyTorch 4-layer monorepo with **in-house depth-only differentiable renderers** (`ESDF-CUDA`, `Mesh-Warp BVH`, `3DGS-CUDA`, `NeuralVisionJacobian`), verified differentiable **`newton` (`SolverFeatherstone(use_tile_gemm=True)` + `dflex`-style spring-damper contact via `wp.Tape`)**, and minimal GPU-batched `DiffRL`, `Dreamer`, `VisualMimic`, and `PPO`. | **Chosen.** Zero third-party C++ forks; complete in-kernel control over soft surrogation, jump saturation, and pooling; true end-to-end first-order gradients across physics, contact, camera pose, and dynamic objects; 100% fair cross-paradigm comparisons. |
| **Approach 2: External Wrapper (`Rewarped` + `dreamerv3-torch`)** | Wrap external frameworks with a thin rendering plugin. | Rejected: mismatched data loops (batched GPU vs. single-env Gymnasium), `Rewarped` lacks active-perception tasks, and `NeuralVisionJacobian` co-training would be duplicated per framework. |
| **Approach 3: Same Monorepo with Phased Physics (Pure PyTorch FK first $\to$ Warp later)** | Defer multi-body Warp contact physics to Phase 2. | Rejected by user in favor of **Approach 1** so real differentiable articulated + spring-damper contact physics is built in from day one. |

---

## 4. Detailed System Architecture (Approach 1)

### 4.1 Repository Layout & Toolchain
*(Our call: repo name `diffvis`, standalone directory outside `diff2`; exact directory path to be confirmed before scaffolding.)*

```text
diffvis/
├── pyproject.toml                         # uv, Python >=3.12, torch==2.10 (cu128), warp-lang>=1.20, newton (GitHub main), omegaconf, pytest, ruff
├── configs/
│   ├── env/{drone_active_nav,wrist_occluded_manip,active_visual_search}.yaml
│   ├── renderer/{detach,zo_pose_fd,raw_ift,damped_ift,raw_soft,bounded_smooth,neural_jacobian}.yaml
│   └── algo/{shac,sapo,svg1,sdpg,latent_dreamer,visual_dreamer,visual_mimic,ppo}.yaml
├── src/diffvis/
│   ├── core/                              # Typed Specs, StepResult, RenderOutput, CameraIntrinsics, SE(3) math
│   ├── renderers/
│   │   ├── base.py                        # DepthRenderer protocol + STE wrapper + optional forward_sensor_noise hook
│   │   ├── pooling.py                     # Pluggable backward pooling: avg, min, softmin, max, stratified_jitter
│   │   ├── bounded_ops.py                 # Optical cone bandwidth, in-kernel jump saturation, VisualEchoGate (k-hop)
│   │   ├── esdf_cuda/                     # In-house CUDA ESDF tex3D raymarch + bounded NeuS / IFT (extracted cleanly)
│   │   ├── mesh_warp.py                   # In-house Warp BVH Mesh depth renderer (raycast + soft point-query + dyn_poses)
│   │   ├── gs_cuda/                       # In-house depth-only 3DGS tile splatting CUDA/Warp kernel (+ dyn_poses + .ply)
│   │   └── neural_jacobian.py             # Task-specific training-time Neural Vision Jacobian (priv vs. proprio ablation)
│   ├── physics/
│   │   ├── warp_bridge.py                 # Zero-copy DLPack wp.from_torch/wp.to_torch + wp.Tape autograd.Function
│   │   └── rigid_contact.py               # Verified newton SolverFeatherstone(use_tile_gemm=True) + CollisionPipeline(requires_grad=True)
│   ├── envs/
│   │   ├── base.py                        # BaseDiffVisualEnv (GPU-batched, exposes task_action_mask & render_from_state)
│   │   ├── assets/                        # Aligned procedural scene generator (exports matching ESDF + Mesh + 3DGS)
│   │   ├── drone_active_nav.py            # Task 1: 6-DoF quadrotor (direct vel+yawrate / CTBR, from scratch)
│   │   ├── wrist_occluded_manip.py        # Task 2: Warp/Newton 6-DoF arm + wrist depth cam, peek & spring-contact push/reach
│   │   └── active_visual_search.py        # Task 3: Warp/Newton rover + 2-DoF pan-tilt depth cam blind-corner tracker
│   ├── models/
│   │   ├── encoders.py                    # Shared DepthCNN (GroupNorm) + ProprioMLP across ALL 4 algorithm families
│   │   ├── actors.py                      # Shared GRU + DiagGaussian policy head (full + detached-vis branch for k-hop)
│   │   └── critics.py                     # Shared asymmetric V(s) and Q(s,a) critics (MLP / Twin / HL-Gauss)
│   ├── algos/
│   │   ├── base.py                        # Unified BaseTrainer (eval, logging, checkpointer, surrogate update hook)
│   │   ├── diffrl/                        # shac.py, sapo.py, svg1.py, sdpg.py (faithful rollout-level CoRL SDPG)
│   │   ├── dreamer/                       # rssm.py, latent_dreamer.py, visual_dreamer.py, replay.py
│   │   ├── mimic/                         # teacher.py (blind privileged teacher), visual_mimic.py (Diff-DAgger)
│   │   └── baselines/                     # ppo.py
│   └── diagnostics/
│       ├── spectral_probe.py              # J^H spectral radius & grad-norm scaling across H in {1,2,4,8,16}
│       ├── bias_variance_probe.py         # Cosine alignment cos(g_hat, g*) & variance reduction vs. unbiased ref (ICML)
│       ├── gradient_heatmap.py            # Per-pixel silhouette Jacobian overlays (|dz/dyaw|, |dz/dp|, |dz/dp_dyn|)
│       └── active_perception.py           # FOV visibility, time-to-first-sight, Oracle-vs-Passive gap suite
├── scripts/                               # train.py, eval.py, run_diagnostics.py, verify_oracle_gap.py
└── tests/                                 # Finite-diff checks (renderers + dyn_poses + Warp physics), k-hop proofs
```

**Blackwell (`sm_120`) Toolchain Simplicity**:
- Because all 3 white-box depth renderers are in-house (`esdf_cuda` + `gs_cuda` via `torch.utils.cpp_extension`/`ninja` targeting `sm_120`, and `mesh_warp` + rigid physics via `warp-lang` JIT), **we have zero fragile third-party CUDA extension forks** (`nvdiffrast` and `gsplat` are NOT required dependencies!).

---

### 4.2 Core Layer 1: In-House Multi-Geometry Differentiable Depth Renderers (`src/diffvis/renderers/`)

#### Unified Renderer Contract (Camera Pose + Dynamic Rigid Bodies)
```python
class DepthRenderer(Protocol):
    def render(
        self,
        cam_pos: Tensor,                  # (B, 3) float32, world frame, requires_grad
        cam_rot: Tensor,                  # (B, 3, 3) float32, cam-to-world, requires_grad
        scene_ids: Tensor,                # (B,) int64
        *,
        dyn_pos: Tensor | None = None,    # Optional (B, M, 3) moving body positions, requires_grad
        dyn_rot: Tensor | None = None,    # Optional (B, M, 3, 3) moving body rotations, requires_grad
        backward_cfg: BoundedBackwardConfig,
    ) -> RenderOutput: ...
```
- **Forward invariance (STE)**: Forward ALWAYS outputs the exact crisp depth image (`(B, 1, H, W)`, default `64×80` configurable up to `120×160`). All backward modes attach pose & dynamic-body gradients via Straight-Through Estimator (`depth_out = depth_crisp.detach() + (depth_bwd - depth_bwd.detach())`, or custom `autograd.Function` skipping redundant soft forward when backward is purely analytical).

#### Complete In-House Control Over Soft Surrogation & Pooling (`pooling.py`, `bounded_ops.py`)
1. **Pluggable Spatial Pooling / Downsampling Operators (`pooling.py`)**:
   - Before invoking the backward rendering pass, upstream `grad_depth: (B, 1, H, W)` can be reduced to `(H/s, W/s)` (default `stride=4`) or evaluated via configurable spatial operators:
     - `avg_pool` (linear energy-preserving mean gradient over $s \times s$ patch — default),
     - `min_pool` / `softmin_pool` (depth-weighted pooling prioritizing nearest foreground obstacle pixels inside each patch via $\text{softmax}(-\beta D_{\text{crisp}})$),
     - `max_pool` (max-magnitude gradient selection per patch),
     - `stratified_jitter` (random jittered ray inside each $s \times s$ tile per step, unbiased Monte-Carlo sparse backward).
   - This makes backward spatial aggregation a **first-class research ablation** across all 3 geometries.
2. **Optical Cone / Footprint Bandwidth ($\tau(t) = \tau_0 + c_{\text{px}} t$)**:
   - Algebraically cancels the rotational lever arm $t$ in $\partial \tilde{z} / \partial R$ and $\partial \tilde{z} / \partial R_{\text{dyn}}$.
3. **Exact In-Kernel Per-Ray Smooth Jump Saturation (`jump_sat_m`)**:
   - Implemented directly inside all 3 in-house backward kernels **before** `atomicAdd` into `(grad_cam_pos, grad_cam_rot, grad_dyn_pos, grad_dyn_rot)`:
     $$\widetilde{\Delta z} = L_{\max} \tanh\!\left(\frac{\Delta z}{L_{\max}}\right) \quad \text{and/or} \quad \tilde{j}_r = \frac{j_r}{\sqrt{1 + (\|j_r\| / c_{\text{ray}})^2}}$$
4. **Exact $k$-Hop Visual Echo Truncation (`VisualEchoGate`, `khop_mode ∈ {"full", "one_hop"}`)**:
   - Maintains main state `s_t` and bit-for-bit identical shadow state `s_t_novis`.
   - Renders `D_t` once from `s_t_novis`, runs `DepthCNN` once (`z_vis_t = encoder(D_t)`), evaluates the tiny actor head twice (`a_full_t = head(prop_t, z_vis_t)` and `a_novis_t = head(prop_t, z_vis_t.detach())`), and steps `s_{t+1} = Sim(s_t, a_full_t)` alongside `s_{t+1}_novis = Sim(s_t_novis, a_novis_t)`.
   - Preserves **all** $H$-step physics/contact chains AND **all** 1-visual-hop active-perception chains ($a_{t-m} \xrightarrow{\text{phys}} s_t \xrightarrow{\text{vis}} D_t \xrightarrow{\pi} a_t \xrightarrow{\text{phys}} R_{t+n}$), while **strictly zeroing all $2+$-hop recursive visual echoes** ($D_t \to a_t \to s_{t+1} \to D_{t+1} \dots$).

#### The 3 In-House White-Box Backends
1. **ESDF Depth Renderer (`esdf_cuda/`, ~300 LoC CUDA)**:
   - Minimal self-contained extraction of `EsdfTextureBank` + sphere-tracing crisp forward + exact `raw_ift` / `damped_ift` + bounded cone-tracing NeuS volumetric backward with in-kernel jump saturation and pooling. (Static scenes + optional analytic dynamic spheres/boxes composited via `min(d_static, d_dyn)` for full `dyn_poses` differentiation!)
2. **Mesh BVH Depth Renderer (`mesh_warp.py`, ~350 LoC Warp CUDA)**:
   - Uses NVIDIA Warp's native GPU BVH (`wp.Mesh`, `wp.mesh_query_ray`, `wp.mesh_query_point`).
   - **Dynamic objects without BVH rebuilds**: For each dynamic rigid body $m$ with pose $(p_m, R_m)$, transforms the ray into body-local coordinates $o_m = R_m^\top (o - p_m)$, $d_m = R_m^\top d$. Differentiating wrt $(o_m, d_m)$ yields **exact analytical gradients wrt BOTH camera pose AND `dyn_poses` $(p_m, R_m)$** by chain rule!
   - **Forward**: Exact nearest hit across static + dynamic meshes via `wp.mesh_query_ray` (returns hit depth $t^*$, hit body ID, and triangle face normal $n$).
   - **Backward modes on pure Mesh (zero SDF grid!)**:
     - `raw_ift` & `damped_ift`: Exact analytical hit-triangle normal IFT wrt camera & hit dynamic body pose.
     - `raw_soft` & `bounded_smooth`: In-kernel soft surrogation using `wp.mesh_query_point` volumetric signed/unsigned distance marching (with cone bandwidth $\tau(t)$, smooth jump saturation $L_{\max}\tanh(\Delta z / L_{\max})$, and pluggable pooling) — plus optional multi-subray cone bundle ablation!
3. **Depth-Only 3DGS Renderer (`gs_cuda/`, ~300 LoC CUDA/Warp)**:
   - Stripped of all RGB/spherical-harmonics overhead: projects 3D Gaussians (static + rigid dynamic-object Gaussian groups transformed by `dyn_poses`) into screen-space tiles, sorts front-to-back, and renders crisp/expected depth.
   - **Full in-kernel backward control**: Exact transmittance $T_i$, per-splat opacity $\alpha_i$, cone-scale covariance floor $\sigma_{\min}(t) = \max(\sigma_0, c_{\text{px}} t)$, exact in-kernel depth-jump saturation $(z_i - \text{suffix\_z})$ before `atomicAdd`, pluggable pooling, and exact gradients wrt BOTH camera pose AND dynamic Gaussian group `dyn_poses`.
   - *(Note: `raw_ift` / `damped_ift` are N/A on 3DGS since Gaussians have no hard surface-normal intersection; Table 1 evaluates IFT on ESDF + Mesh and soft/bounded/neural modes across all 3 geometries.)*

#### Backward Modes (Cleanly Separated From Rollout-Level Algorithms)
- Renderer backward modes (`configs/renderer/`): `detach` (D.VA), `zo_pose_fd` (renderer-level SE(3) finite-difference probe), `raw_ift`, `damped_ift`, `raw_soft`, `bounded_smooth` (**Ours White-Box**), `neural_jacobian` (**Ours Black-Box**).
- Rollout-level perturbation baseline (`configs/algo/sdpg.yaml` $\to$ `algos/diffrl/sdpg.py`): Faithful implementation of Haoxiang You's CoRL **SDPG** (Stochastic Decoupled Policy Gradient) — never conflated with renderer-level FD.

---

### 4.3 Core Layer 2: Task-Specific Training-Time Neural Vision Jacobian (`neural_jacobian.py`)

Strictly a **training-time-only** auxiliary network learned online on the current task and discarded at deployment (zero test-time overhead):

- **Core Formulation**: Predicts next pooled low-res depth $\hat{D}_{t+1}^{\text{low}}$ (`H/s × W/s`) as a smooth, differentiable function of camera relative motion $\Delta T_{\text{cam}}$ and dynamic body relative motion $\Delta T_{\text{dyn}}$; attached to crisp black-box $D_{t+1}$ via STE.
- **Built-in 2×2 Ablation Matrix (Config-Switchable)**:
  1. **Training-Time Conditioning Ablation (User-Requested)**:
     - `priv_conditioned`: Feeds `(D_t^low, s_t^priv, ΔT_cam, ΔT_dyn)` — analogous to an asymmetric critic (training-time only!). Enables learning randomized occluded target disocclusions behind barriers.
     - `proprio_only`: Feeds only `(D_t^low, proprio_t, ΔT_cam)` — strict zero-privilege black-box ablation.
  2. **Architecture Inductive-Bias Ablation**:
     - `reproj_residual` (*Default*): Differentiable 3D point-cloud soft-splatting reprojection of $D_t^{\text{low}}$ under $\Delta T_{\text{cam}}$ + tiny 3-layer residual ConvNet (~50k–150k params) predicting task-specific disocclusions & dynamic-body motion.
     - `pure_conv`: Pure conditional FiLM-ConvNet with zero explicit projection geometry.
- **Online Co-Training & Warm-Up Safety**:
  - Shared GPU ring buffer (`50k–200k` transitions); `1–4` Adam updates per policy iteration (`< 5%` wall-clock overhead) with Huber + spectral-norm / Jacobian smoothness regularization.
  - Safe warm-up gate: runs `detach` until validation L1 depth error drops below threshold, then smoothly ramps vision Jacobian weight `0 -> 1`.

---

### 4.4 Core Layer 3: End-to-End Differentiable Physics & 3 Active-Perception Tasks (`physics/`, `envs/`)

#### Full Differentiable Articulated & Spring-Damper Contact Physics (`physics/rigid_contact.py`, `physics/warp_bridge.py`)
- **Locked Backend — `newton` (`newton-physics/newton` GitHub `main`, verified `1.10.0.dev0 @ 28a6e0b2` + `warp-lang 1.20.1`)**:
  - **Locked Solver**: **`newton.solvers.SolverFeatherstone(model, update_mass_matrix_interval=1, use_tile_gemm=True)`** + **`newton.CollisionPipeline(model, requires_grad=True)`** (generalized-coordinate articulation + `dflex`-style spring-damper contact).
  - **Why Other Solvers Were Eliminated (Empirically Verified)**:
    - `SolverSemiImplicit` uses maximal-coordinate penalty joint springs (`joint_attach_ke/kd`) that violate explicit CFL stability on lightweight 6-DoF wrist links unless `dt <= 2e-4`; `SolverFeatherstone` enforces joint constraints analytically and stays rock-solid at `dt = 2–5 ms`.
    - `SolverMuJoCo` (`mjwarp`) is a forward-only constraint-impulse solver, incompatible with `wp.Tape`.
  - **Empirical Blackwell (`sm_120`) Verification Results (All Passed Go/No-Go Gates)**:
    - *Level 1 (Free 6-DoF Arm, `H=8×4`)*: `rel_err = 6.82e-4`, `cos = 0.9999998`, `norm_ratio = 0.99991`, `0 NaN` (identical for `use_tile_gemm=True`: `6.63e-4`).
    - *Level 2a/2b (Active Contact & True Make-Contact Transition, pure box-position loss)*: Free-air separation for steps `0..26` $\to$ physical penetration `-0.41 mm .. -1.90 mm` for steps `27..39` yields **`cos = 0.99992`, `ratio = 1.001`** (`ke=2000`) and **`cos = 0.99980`, `ratio = 0.995`** (`ke=8000`), `0 NaN`.
    - *Level 3a/3b (Batched `B=8, H=16` Closed-Loop PyTorch MLP + 50-Step Adam Push)*: Chained 16-MacroStep AD vs. FD `cos = 0.99975` (`12.78 cm -> 4.83 cm`, `0 NaN`); even under extreme pure contact-only loss (`w_ee_box = 0.0`), `cos = 0.97655` and 50-step Adam converges cleanly (`5.81 cm -> 4.16 cm`, `max_gnorm = 4.48`, `0 NaN`). *(Note: 64-substep continuous sliding friction shows ~3.7× `ad_norm / fd_norm` magnification from frozen-normal/stick-slip stiffness — bounded and handled cleanly by standard optimizer grad clipping.)*

#### Mandatory Warp + PyTorch Differentiable Engineering Conventions (`physics/warp_bridge.py`)
1. **Zero-Copy DLPack + Stream Alignment**: Always pass `.contiguous()` tensors across `wp.from_torch` / `wp.to_torch` inside `wp.ScopedStream(wp.stream_from_torch())`.
2. **Strict Single-Write (SSA) Buffers Inside `wp.Tape`**: Preallocate unique per-substep `states[0..T]`, `ctrls[0..T-1]`, and `contacts[0..T-1]` buffers; **never** ping-pong or overwrite any array within a tape window.
3. **Macro-Step Autograd Boundary**: Wrap each control macro-step (`substeps=4`) as one `torch.autograd.Function` chaining generalized state `(joint_q, joint_qd)` across PyTorch, calling `ctx.tape.reset()` immediately after `backward()` to prevent VRAM leaks.
4. **AD-Safe Custom Kernels**: Never accumulate loop-carried variables inside runtime-dynamic loops in `@wp.kernel`; write explicit analytical backward kernels (`@wp.func_grad` / custom backward launch) for all 3 depth renderers and perform block/warp `wp.tile_sum` reductions before `wp.atomic_add` into pose gradients.
5. **Batched GPU Launches + CUDA Graph Capture**: Replicate `B` worlds via `scene.replicate(world, B)` (`B=128..256` to saturate Blackwell's 188 SMs); preallocate fixed-address step tensors (zero `.clone()`) and capture steady-state forward/backward graphs (`wp.ScopedCapture` / `torch.cuda.CUDAGraph`) to eliminate Python launch overhead.
6. **Cache Hygiene**: Keep `dt`, stiffness, cone bandwidth $\tau$, and saturation $L_{\max}$ as runtime kernel arguments (not `wp.static`) so `~/.cache/warp/` PTX/CUBIN cache loads in `1–8 ms` across hyperparameter sweeps.

#### The 3 Active-Perception Robotics Tasks (`envs/`)
All inherit `BaseDiffVisualEnv`, providing `reset`, `step(..., need_grad=True)`, `render_from_state(state, renderer)` (reused by `VisualDreamer`), and **`task_action_mask`** (separating locomotion/manipulation DoFs from pure gaze/camera DoFs for `VisualMimic`).

1. **Task 1 — `drone_active_nav` (Multi-Geometry Hero Task: ESDF + Mesh-Warp + 3DGS-CUDA + Black-Box)**
   - Differentiable 6-DoF quadrotor dynamics in PyTorch/CUDA (direct vel + yaw-rate or CTBR, **zero MINCO, zero Stage-1 pretraining**, trained from scratch).
   - Cluttered blind-corner rooms, pillar mazes, and offset doorways requiring active yaw/peeking.
   - `envs/assets/` exports every procedural scene into **3 geometrically aligned representations** (ESDF volume, watertight Triangle Mesh, and 3DGS surface splats) for strict apples-to-apples ablation across all 4 rendering backends.

2. **Task 2 — `wrist_occluded_manip` (Full Differentiable Warp Articulated Contact: Mesh-Warp + Black-Box)**
   - 6-DoF articulated arm (`newton.solvers.SolverFeatherstone` + differentiable `CollisionPipeline`) + wrist-mounted depth camera + free rigid target block + opaque divider barrier + goal pad.
   - **Full first-order chain**: Arm must actively peek around the opaque barrier to spot the randomized target block, make **differentiable `dflex`-style spring-damper contact** with the block, and push/guide it to the goal pad (with an easier `reach_touch` curriculum/variant toggleable in config for clean isolation of visual vs. contact gradients!).
   - Renders arm links, barrier, and moving block dynamically with **full gradients wrt both wrist camera pose AND dynamic link/block `dyn_poses`**.

3. **Task 3 — `active_visual_search` (Warp Mobile Base + 2-DoF Pan-Tilt Camera: Mesh-Warp + 3DGS-CUDA + Black-Box)**
   - Planar mobile robot base (`v, omega`) + independent **2-DoF pan-tilt depth camera** (`yaw_cam, pitch_cam`) simulated in `newton` (`wp.Tape`) inside a cluttered pillar arena tracking a moving/occluded target rigid body.
   - **Killer Active-Perception Property**: Pan-tilt actuators have **zero direct physics coupling** to navigation/collision reward — under `detach` (`D.VA`), 1st-order analytical gradients on pan-tilt actuators are **identically zero** ($\partial R / \partial a_{\text{gaze}} \equiv 0$). Dynamic target poses also propagate rendering gradients (`dyn_poses`).

---

### 4.5 Core Layer 4: Multi-Paradigm Learning Backends (`src/diffvis/algos/`)

#### Shared Model & Critic Contracts (Zero Confounders)
- **Shared Visual & Proprio Feature Extractor (`models/encoders.py`)**: Identical lightweight 4-layer Depth CNN (`GroupNorm`, zero `BatchNorm` batch leakage) + Proprio MLP across **ALL 4 algorithm families**.
- **Critic & $H=1$ Contract (`models/critics.py`, *our engineering call*)**:
  - `SHAC`, `SAPO`, `PPO`: Asymmetric privileged-state critic $V_\phi(s_t)$ (optionally fed `actor_hx.detach()` for belief awareness). For $H \ge 2$, rendering gradients flow through $a_t = \pi_\theta(D_t)$ at steps $t = 1 \dots H-1$.
  - `SVG(1)` ($H=1$): Asymmetric privileged state-action critic $Q_\phi(s_t, a_t)$ trained off-policy from replay; actor updates on **live 1-step differentiable simulator transitions** via $r_t + \gamma Q_\phi(s_{t+1}, \pi_\theta(D_{t+1}, p_{t+1}))$. This guarantees **exact non-zero 1-hop rendering gradients at $H=1$** ($a_0 \to s_1 \to D_1 \to \pi_\theta(D_1) \to Q_\phi$) with **zero `set_state()` snapshot-restore** needed in Warp!

#### The 4 Learning Paradigms
1. **1st-Order DiffRL (`algos/diffrl/`)**:
   - `SHAC` ($H \in \{1, 4, 8, 16\}$), `SAPO` (max-entropy + auto-$\alpha$ + twin critic), `SVG(1)` (live 1-step off-policy diff AC), `D.VA` (`SHAC`/`SAPO` with `renderer=detach`), and faithful rollout-level CoRL **`SDPG`** (`sdpg.py`).
2. **Dreamer World-Model Family (`algos/dreamer/`)**:
   - **`LatentDreamerV3` (~600 LoC GPU-batched PyTorch)**: Categorical 32×32 RSSM (fed by the shared `DepthCNN + ProprioMLP`), symlog/symexp, two-hot distributional critic/reward loss, KL balancing + free bits, percentile return normalization, $H=15$ pure latent imagination (no 3D rendering).
   - **`VisualDreamer` (~150 LoC extension sharing replay buffer, encoder, and `GRU + Actor/Critic` head)**:
     - Learns differentiable state transition model $\hat{s}_{t+1} = f_\psi(s_t, a_t)$ (robot + dynamic bodies) and reward/continue heads from replay.
     - **Pure Model-Based Imagination ($H=15$, zero simulator calls during imagination)**:
       - *White-Box Mode*: Starting from replay `(s_0, scene_id)`, rolls out $\hat{s}_{t+k}$ and renders $\hat{D}_{t+k}$ through our in-house bounded-smooth `ESDF / Mesh-Warp / 3DGS-CUDA` renderer + `VisualEchoGate`.
       - *Black-Box Mode*: Starting from replay `(s_0, D_0^low)`, rolls out $\hat{s}_{t+k}$ and autoregressively rolls out $\hat{D}_{t+k}^{\text{low}}$ via `NeuralVisionJacobian` (zero simulator rendering calls during imagination!).
3. **Closed-Loop Differentiable Imitation (`algos/mimic/`)**:
   - **`VisualMimic` (`Diff-DAgger`)**: Trains a fast blind privileged teacher $\pi^*(s_t)$ (full 3D state, zero vision). Trains the vision student $\pi_\theta(D_t, p_t)$ over $H$-step closed-loop differentiable rollouts supervising **only `task_action_mask` DoFs** (masking out pure gaze/pan-tilt DoFs so blind teacher never penalizes peeking!):
     $$\mathcal{L}(\theta) = \sum_{t=0}^{H-1} \Bigl(\bigl\|M_{\text{task}} \odot (\pi_\theta(D_t, p_t) - \pi^*(s_t))\bigr\|^2 + \lambda_{\text{task}}\,\ell_{\text{task}}(s_{t+1})\Bigr)$$
   - Default **$\lambda_{\text{task}} = 0$** (pure closed-loop imitation, zero reward, zero critic!): to match the blind teacher's future locomotion action at $t+1$, gradients flow backward through `renderers/` into gaze/peeking DoFs at $t$, causing **emergent active perception purely from imitation**! (Optional $\lambda_{\text{task}} > 0$ toggle also supported.)
4. **Zero-Order Model-Free Baseline (`algos/baselines/ppo.py`)**:
   - GPU-batched PPO with GAE and the exact same `DepthCNN + ProprioMLP + GRU` backbone.

---

### 4.6 Execution Priority: Pilot Study First, Then Full Benchmark Matrix

To validate the core scientific hypothesis as fast as possible before investing heavily in full multi-task engineering, execution is strictly staged into a **Pilot Study** followed by **Full Benchmark Scaling**:

### Phase 0 — Pilot Study (Fast Scientific Go / No-Go)
1. **Physics AD Verification Spike — DONE (PASSED / GO)**: Verified `newton 1.10.0.dev0` (GitHub `main`) + `warp-lang 1.20.1` + `torch 2.10.0+cu128` on Blackwell (`sm_120`), locking in `SolverFeatherstone(use_tile_gemm=True, update_mass_matrix_interval=1)` + `CollisionPipeline(requires_grad=True)` across Level 1–3 FD & 50-step Adam contact pushing.
2. **Active-Peek Single-Pillar Toy + Minimal `drone_active_nav` Pilot (Next Active Milestone)**:
   - Stand up the 3 in-house depth renderers (`esdf_cuda`, `mesh_warp`, `gs_cuda`) + `pooling.py` + `VisualEchoGate` (`k=1`) + `NeuralVisionJacobian` (`priv` vs. `proprio`).
   - Run `spectral_probe.py` & `bias_variance_probe.py` to empirically verify: (a) 3-layer $J^H$ blowup on `raw_soft`, (b) $O(1)$ stability + high cosine alignment $\cos(\hat{g}, g^*)$ under `bounded_smooth` and `neural_jacobian`, and (c) active peeking emergence across **`SHAC/SAPO` vs. `D.VA (detach)`**, **`VisualDreamer` vs. `LatentDreamerV3`**, and **`VisualMimic` ($\lambda_{\text{task}}=0$)**!
   - *Exit Criterion*: Clear, reproducible win of bounded-smooth & task-specific `NeuralVisionJacobian` over `D.VA` / `raw_ift` / `raw_soft` on both gradient diagnostics and active-peeking success before scaling up.

### Phase 1 — Full Paper Benchmark & Verification Gates
1. **Tier 0 — Math & Autograd Unit Tests**:
   - Directional finite-difference checks for `esdf_cuda`, `mesh_warp`, `gs_cuda` (testing BOTH `cam_pos/rot` AND `dyn_pos/rot`, plus every pooling mode in `pooling.py`), and `newton` / Warp spring-damper contact physics (`wp.Tape`).
   - Exact `VisualEchoGate` (`k=1`) autograd path test: assert 1-hop visual grad $\neq 0$, 2-hop visual-visual grad $= 0.0$ identically, and multi-hop physics grad matches full graph.
2. **Tier 1 — Automated Oracle vs. Passive-FOV Gap Check (`verify_oracle_gap.py`)**:
   - Verifies $\ge 40\%$ gap on all 3 tasks (`drone_active_nav`, `wrist_occluded_manip`, `active_visual_search`) before launching full paper runs.
3. **Tier 2 — Full Multi-Venue Experiment Matrix**:
   - **Table 1**: 7 Backward Modes + CoRL `SDPG` $\times$ 3 Tasks (`SHAC`/`SAPO`) across ESDF, Mesh-Warp, 3DGS-CUDA, and Black-Box.
   - **Table 2**: Cross-Paradigm Generality (`SHAC`, `SAPO`, `SVG(1)`, `LatentDreamerV3`, `VisualDreamer`, `VisualMimic`, `PPO`).
   - **Table 3 (Ablations)**: (a) 4 Stabilizers (Cone / Jump-Sat / Pooling / $k$-Hop), (b) Pooling Operators (`avg` vs `min` vs `softmin` vs `max` vs `stratified`), (c) `NeuralVisionJacobian` (`priv_conditioned` vs `proprio_only` $\times$ `reproj_residual` vs `pure_conv`).
   - **Figures 1–4**: $J^H$ spectral growth (`spectral_probe.py`), bias–variance cosine alignment (`bias_variance_probe.py`), per-pixel silhouette heatmaps (`gradient_heatmap.py`), and active-peeking trajectories (`active_perception.py`). *(Plus optional CoRL noise-robustness / real `.ply` 3DGS transfer runs if targeting CoRL.)*

---

## 5. Summary of Engineering Calls Made Here vs. Left to Implementation Planning

### Calls Made in This Design (Please Check While Reviewing)
1. **Physics Engine Locked (`newton` GitHub `main` `SolverFeatherstone(use_tile_gemm=True)`)**: Empirically verified on Blackwell `sm_120` (Level 1 free arm `6.82e-4`, Level 2b true make-contact `cos=0.99992`, Level 3 `B=8 H=16` closed-loop Adam push `0 NaN`); `SolverSemiImplicit` dropped for articulated arms due to explicit penalty-joint CFL limits, and `SolverMuJoCo` excluded due to non-`wp.Tape` impulse dynamics.
2. **All 3 White-Box Depth Renderers Built In-House**: `esdf_cuda` (CUDA), `mesh_warp` (Warp BVH raycast + point-query soft marching), and `gs_cuda` (depth-only 3DGS tile splatting) — eliminating `nvdiffrast`/`gsplat` forks while granting 100% control over soft surrogation, jump saturation, pooling ablations, and `dyn_poses` differentiation.
3. **Critic & $H=1$ `SVG(1)` Contract**: Asymmetric privileged $V_\phi(s_t)$ for `SHAC`/`SAPO`/`PPO`; asymmetric privileged $Q_\phi(s_t, a_t)$ evaluated at $\pi_\theta(D_{t+1})$ on live 1-step differentiable transitions for `SVG(1)` (guarantees non-zero 1-hop rendering gradient at $H=1$ with zero Warp snapshot-restore).
4. **Faithful `SDPG` Separation**: Rollout-level CoRL `SDPG` lives in `algos/diffrl/sdpg.py`; renderer-level SE(3) finite-difference probe is cleanly separated as `zo_pose_fd`.
5. **`VisualMimic` Blind-Teacher Action Masking**: `BaseDiffVisualEnv.task_action_mask` masks pure gaze/camera DoFs from blind-teacher supervision with default $\lambda_{\text{task}} = 0$ (pure imitation, zero critic), letting active peeking emerge purely via rendering gradients.
6. **Shared-Encoder Fairness & Default Resolution**: Identical `DepthCNN (GroupNorm) + ProprioMLP` across all 4 algorithm families; default depth resolution `64×80` with `pool_stride=4` (configurable up to `120×160`).
7. **Task 2 Isolation Switch**: `wrist_occluded_manip` defaults to full differentiable spring-contact pushing + peeking, with a config toggle for contact-free `reach_touch` so visual-gradient gains can be cleanly separated from contact-gradient noise in diagnostics.

### Left to the Implementation Plan (Next Step After Approval)
- Exact target directory path on disk for initializing the standalone `diffvis` repository.
- Exact YAML config fields, CLI entrypoints, logging backends (TensorBoard/JSONL/WandB), and checkpoint formats.
- Exact robot URDF/MJCF dimensions, Warp substep counts, and spring-damper contact stiffness/damping tuning.
- Exact network widths, learning rates, replay capacities, and training budgets per task.
