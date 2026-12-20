# `diffvis` Architecture & Research Framing (v2): Bounded Reynolds Transport Differentiation for Closed-Loop Visual Policy Learning

**Date:** 2026-12-20 *(v2 revision of 2026-12-19 design)*
**Target Venues (Parallel North Stars):** **NeurIPS** (May) & **CoRL** (June) — single unified foundation with an April Go/No-Go gate (All-in CoRL flagship with real-robot transfer vs. NeurIPS theory/sim submission followed by real-robot CoRL/ICRA/RSS).
**Status:** Locked via `/grill-me` (Physics AD Spike **PASSED on Blackwell `sm_120`**; `esdf_cuda` AOT CUDA kernel port **PASSED 13/13 GPU tests**).

---

## 1. Scientific Positioning & Unified Framing

### 1.1 The Research Gap: Why Closed-Loop Differentiable Rendering Failed in Visual RL
Prior robotics uses of differentiable rendering (*gradSim*, ICLR 2021; *Dr. Robot*, 2024; Real2Sim system-ID) place the renderer at the **open-loop loss end** ($\|I_{t+1} - I_{\text{target}}\|^2$). Placing a renderer **inside a parallel closed-loop visual RL policy graph** ($I_t \to \pi_\theta(I_t) \to a_t \to s_{t+1} \to I_{t+1}$) hits a fundamental mismatch:

1. **Throughput Gap ($2\text{–}3$ Orders of Magnitude)**: SIGGRAPH unbiased edge-sampling ray tracers (`redner`, `Mitsuba 3`) take `5–50 ms/frame`, whereas parallel SHAC requires thousands of depth frames per gradient step ($B = 128\text{–}512 \times H = 16$).
2. **Closed-Loop Gradient Explosion**: SIGGRAPH differentiable renderers optimize for **single-frame unbiasedness**, preserving huge silhouette jumps ($D_{\text{fg}} - D_{\text{bg}} \sim 8\text{–}10\,\text{m}$) over narrow supports. Inside multi-step BPTT, this causes severe gradient variance and norm blowup—leading **`D.Va`** (*Accelerating Visual-Policy Learning through Parallel Differentiable Simulation*, **NeurIPS 2025**, `arXiv:2505.10646`) to detach visual observations completely (`stop_gradient`), and **`SDPG`** (*Efficient On-Policy Visual RL via Stochastic Decoupled Policy Gradient*) to switch to zeroth-order stochastic perturbations.

### 1.2 First-Principles Theory: Bounded Reynolds Transport (BRT)
For a scalar RL/imitation objective $\mathcal{L}$ with upstream pixel gradient $g(u,v) = \partial \mathcal{L} / \partial D(u,v)$, differentiating a piecewise-smooth depth map $D(u,v;\theta)$ partitioned by occlusion silhouettes $\Gamma(\theta)$ obeys the exact **2D Reynolds Transport Theorem** (generalizing the 1D Leibniz moving-boundary rule; Li et al., SIGGRAPH Asia 2018; Zhang et al., SIGGRAPH Asia 2019):

$$\frac{\partial \mathcal{L}}{\partial \theta} \;=\; \underbrace{\iint_{\Omega \setminus \Gamma} g(u,v)\,\frac{\partial D}{\partial \theta}(u,v)\,du\,dv}_{\mathbf{(I)\;\text{Smooth Surface Interior Term}}} \;+\; \underbrace{\oint_{\Gamma} g(s)\,\Big(D_{\text{fg}}(s) - D_{\text{bg}}(s)\Big)\,\big(\mathbf{v}_{\text{fg}}(s)\cdot \mathbf{n}_\Gamma(s)\big)\,ds}_{\mathbf{(II)\;\text{Silhouette / Visibility Boundary Term}}}$$

where $\theta$ unifies **both** moving camera pose $T_c$ (egocentric active perception) and moving dynamic rigid-body poses $T_m$ (third-person fixed cameras as in `D.Va`/`SDPG`) via exact relative-pose duality $T_{m \leftarrow c} = T_m^{-1} T_c$, and $\mathbf{n}_\Gamma$ is the 2D outward normal from foreground into background.

**Every existing method is a degenerate case of this single equation:**
- **`D.Va` (`detach`)**: drops **(I) and (II)** $\implies$ strictly zero active-perception gradient and open-loop bias on visual feedback.
- **Hard Ray-Tracing IFT (`raw_ift` / `damped_ift`)**: keeps **(I)**, drops **(II) $= 0$** $\implies$ blind to doorways/occluders, and **identically zero** for lateral motion of fronto-parallel flat objects under fixed third-person cameras ($n \perp \delta p_m$).
- **Unbounded Soft Volumetric / Splatting (`raw_soft`)**: keeps **(I) + (II)** with unbounded $(D_{\text{fg}} - D_{\text{bg}})$ $\implies$ Term **(II)** spikes as $O((\Delta z/\tau)\cdot e)$ and overwhelms Term **(I)**.

**Our Canonical Solution — The Bounded Reynolds Transport Operator (`BRT`)**:
Replace single-frame unbiasedness with a **forward-invariant, sign-faithful, depth- and resolution-invariant bounded operator**:

$$\mathcal{G}_{\text{BRT}}[\mathcal{L}] \;=\; \iint_{\Omega\setminus\Gamma} g\,\frac{\partial D}{\partial\theta}\,du\,dv \;+\; \oint_{\Gamma} g(s)\,\underbrace{\Phi_{L_{\max}}\!\big(D_{\text{fg}}(s) - D_{\text{bg}}(s)\big)}_{\text{odd bounded saturation } L_{\max}\tanh(\cdot/L_{\max})}\,\big(\mathbf{v}_{\text{fg}}(s)\cdot \mathbf{n}_\Gamma(s)\big)\,ds$$

governed by **4 Axioms**:
1. **Forward Invariance via STE (enabling Asymmetric Sim-to-Real)**: Forward always outputs exact crisp (or realistically degraded) depth $D_{\text{fwd}}$; backward attaches clean bounded geometric gradients via Straight-Through Estimator.
2. **Dual-Term & Dual-View Completeness**: Preserves both **(I)** and **(II)** uniformly across moving cameras $T_c$ and dynamic rigid bodies $T_m$.
3. **Boundedness & Scale Invariance**: Saturates depth jumps via $\Phi_{L_{\max}}$ and scales smoothing width with pixel footprint ($\tau(z) = \tau_0 + c_{\text{px}} z \iff O(1)\,\text{px}$ screen-space support).
4. **Controlled Multi-Hop Echoes**: Separates single-step Jacobian boundedness from multi-step echo truncation (`khop_mode ∈ {full, one_hop}`).

### 1.3 Section 3 Theory Scope (2 Concise, Rigorous Propositions)
1. **Proposition 1 (Reynolds Decomposition, IFT Blindness, & BRT Lipschitz Bound)**:
   - Formalizes the exact (I) + (II) split under relative pose $T_m^{-1} T_c$; proves `raw_ift` vanishes identically for fronto-parallel lateral motion in third-person views and `raw_soft` single-ray variance scales as $O((\Delta z / \tau)^2 \cdot e^2)$, whereas BRT (`3D-BRT` and `2D-BRT`) satisfies a finite, depth- and resolution-invariant per-step Lipschitz bound $O(L_{\max} f)$ while preserving exact gradient sign on isolated edges.
2. **Proposition 2 ($H$-Step Closed-Loop Spectral Growth & Egocentric vs. Third-Person Regime Split)**:
   - Analyzes closed-loop $H$-step sensitivity $J_{\text{closed}} = \prod_{k=0}^{H-1}(J_{\text{phys},k} + J_{\text{vis},k})$, proving why unbounded $J_{\text{vis}}$ explodes as $\rho^H$, why `one_hop` truncation captures active perception while suppressing $2+$-hop visual echoes in proprio-stabilized egocentric robots, and why bounded `full` multi-hop feedback is required to stabilize open-loop-divergent third-person pixels-only control.
- Backed empirically by `diagnostics/bias_variance_probe.py` (cosine alignment $\cos(\hat{g}, g^*)$ & variance reduction vs. high-sample MC/FD truth) and `diagnostics/spectral_probe.py` ($H \in \{1,2,4,8,16\}$ norm scaling).

### 1.4 Three-Tier Operator Hierarchy (Decreasing Simulator Intrusiveness)
| Tier | Operator | Simulator Requirement | Speed & Role |
| :--- | :--- | :--- | :--- |
| **Tier 1 (White-Box 3D)** | **`3D-BRT`** (`esdf_cuda` NeuS) | 3D ESDF texture + 64-step volumetric backward | Highest single-frame precision (`rel_err ≈ 3.4e-4` vs. FD), preserves sub-pixel structures; static-scene gold standard. |
| **Tier 2 (Universal 2D — Headline Practical Contribution)** | **`2D-BRT`** (`screen_space_flow.py`) | **ANY** hard depth renderer returning `(depth, hit_body_id)` (1 ray/px, **zero SDF, zero 64-step marching**) | **10–50× faster** (~40 LoC PyTorch); natively unifies moving cameras $T_c$ and dynamic rigid bodies $T_m$ across ESDF, Warp Mesh, MuJoCo, or Isaac! |
| **Tier 3 (Black-Box Surrogate)** | **`Neural-BRT`** (`neural_jacobian.py`) | Pure black-box `depth` only (no `body_id`) | Small training-time-only auxiliary network (zero deployment cost); also handles 100%-occluded targets under privileged conditioning. |

### 1.5 Parallel Venue Strategy (NeurIPS & CoRL)
- **Shared Core (Jan–Mar)**: Complete BRT theory, 3-tier operators, 3 tasks (covering egocentric + third-person dynamic + zero-gaze-grad probe), dual paradigms (`SHAC/SAPO/D.Va/SDPG/PPO` + `VisualMimic`), and **Asymmetric STE Realistic Depth Degradation** as a first-class ablation.
- **First-Class Asymmetric STE Sensor Degradation Ablation**: Real stereo depth cameras (e.g., RealSense D455) suffer severe missing-pixel holes, flying pixels, and stereo shadows **precisely along occlusion silhouettes $\Gamma$**. Using STE (`D_fwd = sensor_degrade(D_crisp)`, `D_bwd = clean BRT`) simultaneously tests **robustness for NeurIPS** and solves **zero-shot Sim-to-Real gradient survival for CoRL**.
- **April Decision Gate**:
  - If real-robot hardware transfer (kept strictly outside `diffvis` repo) runs cleanly by April $\to$ **All-in June CoRL Flagship** (Theory + `2D-BRT` + Dual-View + Real Hardware);
  - Otherwise $\to$ **Submit May NeurIPS** (complete Theory + Sim Benchmark + Sensor-Degradation Robustness) and follow up with a dedicated real-robot CoRL/ICRA/RSS paper.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Single-stack pure PyTorch monorepo** (`Python >= 3.12`, `PyTorch 2.10 + CUDA 12.8`, Blackwell `sm_120`, `uv`-managed, 100% decoupled from `diff2` — no MINCO, no Stage-1 checkpoints, all policies trained from scratch).
- **Lean, high-ROI renderer portfolio**: `esdf_cuda` (complete `3D-BRT` + hard `2D-BRT` + `IFT` + `raw_soft`, **already verified 13/13**) + `mesh_warp` (fast hard BVH `wp.mesh_query_ray` outputting `(depth, hit_body_id, normal)` for static + dynamic bodies powering `2D-BRT` / `IFT` / `detach`) + `Neural-BRT`.
- **Canonical OpenCV `+Z` Camera Frame** (`+Z` optical axis forward, `+X` right, `+Y` down; optical depth $z = t \cdot d_{\text{cam},z}$) shared uniformly across all renderers.
- **Genuine End-to-End Differentiable Articulated Contact Physics**: Locked **`newton`** (`newton-physics/newton` `1.10.0.dev0 @ 28a6e0b2` + `warp-lang 1.20.1`: `SolverFeatherstone(use_tile_gemm=True)` + `CollisionPipeline(requires_grad=True)` inside `wp.Tape`, verified on Blackwell `sm_120`).
- **2 Hero Robotics Tasks × 3 Regimes + 1 Ultra-Light Smoking-Gun Probe** covering egocentric active perception, third-person fixed-camera dynamic manipulation (`SDPG` turf), and exact $\partial R / \partial a_{\text{gaze}} \equiv 0$.
- **Lean Dual-Paradigm Algorithms**: Core 1st-Order DiffRL (`SHAC` w/ optional `SAPO` entropy toggle, `D.Va` detach, faithful rollout-level `SDPG`, `PPO`) + lightweight cross-paradigm proof (`VisualMimic`, $\lambda_{\text{task}} = 0$).

### Non-Goals & Deferred Items (Simplicity First)
- **Deferred until core RL benchmark wins**: Custom tiled 3DGS (`gs_cuda`), 3D soft point-query marching on `mesh_warp`, composite dynamic SDF on `esdf_cuda`, `LatentDreamerV3`/`VisualDreamer` RSSM stack, and off-policy `SVG(1)`.
- **Strict Non-Goals**: Differentiable RGB rendering (textures/lighting/BRDF), third-party forks of `nvdiffrast`/`gsplat`, JAX/MJX/IsaacLab wrappers, and real-robot ROS deployment code inside `diffvis`.

### Anti-Goals (Failure Modes to Actively Prevent)
- **Cross-algorithm feature confounders**: Identical `DepthCNN (GroupNorm) + ProprioMLP` encoder and action bounds across every method.
- **Passive tasks where `detach` saturates**: Every active-perception task must pass `verify_oracle_gap.py` proving `(Oracle - Passive-FOV) >= 40%`.
- **Forward distribution mismatch across backward modes**: Bit-identical crisp (or identically degraded) `D_fwd` across all backward modes via STE.
- **Hidden detaches or clipping masks**: Log raw unclipped pose/body gradient norms and spectral ratios before optimizer clipping.

---

## 3. Detailed System Architecture

### 3.1 Lean Repository Layout
```text
diffvis/
├── pyproject.toml                         # uv, Python 3.12, torch 2.10+cu128, warp-lang>=1.20, newton, omegaconf, pytest, ruff
├── configs/
│   ├── env/{drone_active_nav,occluded_manip_wrist,occluded_manip_third_person,active_visual_search}.yaml
│   ├── renderer/{detach,zo_pose_fd,raw_ift,damped_ift,raw_soft,brt_3d,brt_2d,neural_brt}.yaml
│   └── algo/{shac,sapo,sdpg,visual_mimic,ppo}.yaml
├── src/diffvis/
│   ├── core/                              # Typed Specs, RenderOutput, CameraIntrinsics, BoundedBackwardConfig, SE(3) math
│   ├── _cuda/                             # AOT CUDA extension (_diffvis_cuda): EsdfTextureBank + esdf_query + render_depth + volumetric
│   ├── renderers/
│   │   ├── base.py                        # DepthRenderer protocol + STE wrapper + optional sensor_degrade hook
│   │   ├── pooling.py                     # SpatialBackwardPooler: none, avg, min, softmin, max, stratified_jitter + fg_mask
│   │   ├── screen_space_flow.py           # Tier-2 2D-BRT: foreground-owned edge diff + reprojection + optional blur_sigma_px
│   │   ├── echo_gate.py                   # Exact k-hop VisualEchoGate (khop_mode in {"full", "one_hop"})
│   │   ├── sensor_degrade.py              # Lightweight D455-style stereo occlusion holes / flying pixels / edge jitter (fwd only!)
│   │   ├── esdf_cuda/                     # Tier-1 3D-BRT + hard sphere-tracing + IFT + 2D-BRT hook (DONE & 13/13 VERIFIED)
│   │   ├── mesh_warp/                     # Fast hard Warp BVH raycast (depth, hit_body_id, normal) -> 2D-BRT / IFT / detach (+ dyn_poses)
│   │   └── neural_jacobian.py             # Tier-3 Neural-BRT (reproj_residual for ego, state_residual for 3rd-person; priv vs proprio)
│   ├── physics/
│   │   ├── warp_bridge.py                 # Zero-copy DLPack wp.from_torch/wp.to_torch + SSA wp.Tape macro-step autograd.Function
│   │   └── rigid_contact.py               # Verified newton SolverFeatherstone(use_tile_gemm=True) + CollisionPipeline(requires_grad=True)
│   ├── envs/
│   │   ├── base.py                        # BaseDiffVisualEnv (GPU-batched, exposes task_action_mask)
│   │   ├── assets/                        # Procedural scene builder (ESDF grids + watertight dynamic/static meshes)
│   │   ├── drone_active_nav.py            # Task 1: Pure-PyTorch 6-DoF quadrotor, blind-corner/pillar clutter (esdf_cuda)
│   │   ├── occluded_manip.py              # Task 2: Newton 6-DoF arm + barrier + moving block (mesh_warp; wrist | third_person_fixed)
│   │   └── active_visual_search.py        # Task 3: Ultra-light pure-PyTorch planar base + 2-DoF pan-tilt probe (dR/da_gaze == 0)
│   ├── models/                            # Shared DepthCNN (GroupNorm), ProprioMLP, GRU+DiagGaussian Actor, Asymmetric Critics
│   ├── algos/
│   │   ├── base.py                        # Unified BaseTrainer (eval, logging, checkpointer, Neural-BRT co-training hook)
│   │   ├── diffrl/{shac.py,sdpg.py}       # SHAC (w/ optional SAPO auto-alpha + twin critic, D.Va via detach) + rollout-level SDPG
│   │   ├── mimic/{teacher.py,visual_mimic.py}  # Blind privileged teacher + closed-loop Diff-DAgger (lambda_task=0)
│   │   └── baselines/ppo.py               # GPU-batched PPO + GAE
│   └── diagnostics/
│       ├── spectral_probe.py              # H-step closed-loop Jacobian spectral growth & norm scaling
│       ├── bias_variance_probe.py         # Cosine alignment cos(g_hat, g*) & variance reduction vs. unbiased FD/MC truth
│       ├── gradient_heatmap.py            # Per-pixel silhouette Jacobian overlays (|dz/dyaw|, |dz/dp_cam|, |dz/dp_dyn|)
│       └── active_perception.py           # FOV visibility, time-to-first-sight, Oracle-vs-Passive gap verification
├── scripts/                               # train.py, eval.py, run_phase0_diagnostics.py, verify_oracle_gap.py
└── tests/                                 # Finite-diff, 2D-BRT vs 3D-BRT, mesh_warp dyn_poses, Newton physics, k-hop proofs
```

---

### 3.2 Core Layer 1: Unified Depth Renderers & `2D-BRT` (`screen_space_flow.py`)

#### Unified Renderer Contract
```python
class DepthRenderer(Protocol):
    def render(
        self,
        cam_pos: Tensor,                              # (B, 3) float32, world frame
        cam_rot: Tensor,                              # (B, 3, 3) float32, cam-to-world (OpenCV +Z fwd, +X right, +Y down)
        scene_ids: Tensor,                            # (B,) int32/int64
        *,
        dyn_pos: Tensor | None = None,                # (B, M, 3) dynamic rigid body positions
        dyn_rot: Tensor | None = None,                # (B, M, 3, 3) dynamic rigid body rotations
        backward_cfg: BoundedBackwardConfig,
        sensor_degrade: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> RenderOutput: ...
```
- **Forward Invariance + Asymmetric STE Hook**: `D_crisp` is always computed cleanly. When `sensor_degrade` is set, `D_fwd = sensor_degrade(D_crisp, hit)` while backward gradients flow exclusively through clean geometry: `D_out = D_fwd.detach() + (D_bwd - D_bwd.detach())`.

#### Tier-1: `esdf_cuda` (`3D-BRT`, Completed & Verified 13/13)
- Ported & upgraded to OpenCV `+Z` standard in `src/diffvis/_cuda/cpp/perception/` (`esdf_texture_bank`, `esdf_query`, `render_depth` hard + IFT, `render_depth_volumetric` unified `raw_soft` / `3D-BRT`).
- In-kernel stabilizers: optical cone bandwidth $\tau(e_j) = \max(\tau_0 + c_{\text{px}} e_j, \tau_{\min})$, smooth jump saturation $L_{\max}\tanh((\text{suffix\_range} - t_{\text{mid}})/L_{\max})$, per-ray Cauchy pose-Jacobian norm bounding preserving exact VJP linearity, plus `SpatialBackwardPooler` (`none/avg/min/softmin/max/stratified_jitter`).
- **Verified GPU Results**: `esdf_query` & `render_depth_volumetric` (`cone_c_px=0.0` and `0.015`) match central FD to `cos > 0.9999, rel_err ≈ 3.4e-4`; Nyquist quadrature condition $\tau \ge \Delta t / 4$ empirically characterized; `3D-BRT` suppresses `8.6 m` occlusion cliff spikes $>2\times$ with `SO(3) cos > 0.99` while keeping cliff-free interior gradients faithful.

#### Tier-2: `2D-BRT` (`screen_space_flow.py`) + Hard `mesh_warp`
Given **any** hard depth map `D: (B, H, W)` + `hit: (B, H, W)` + `hit_body_id: (B, H, W)` (`0` = static world, `1..M` = dynamic bodies):
1. **Unproject & Detach Material Point**: Back-project each hit pixel into its hit rigid body's local frame $x_{\text{loc}}$ and `.detach()`.
2. **Differentiable Reprojection**: Re-project $x_{\text{loc}}$ through differentiable $(T_c, T_m)$ to obtain differentiable `(z_mat, u_proj, v_proj)`.
3. **Optional Smooth Backward Field**: Optionally smooth `D` with a separable 2D Gaussian $D_{\text{s}} = G_{\sigma_{\text{px}}} * D$ (`blur_sigma_px >= 0`, default `0.0`) to widen the attraction basin on thin edges (leaving forward `D` untouched!).
4. **Foreground-Owned Bounded Adjacent-Pixel Edge Flux**:
   - Horizontal pair $(u, u+1)$: $\Delta D_x = \Phi_{L_{\max}}(D_{\text{s}}[:, u+1] - D_{\text{s}}[:, u])$; closer pixel $p_{\text{fg}} = \arg\min(D_u, D_{u+1})$ owns the edge flow $u_{\text{fg},x}$; edge term `edge_x = -dD_x_sat.detach() * u_fg_x` splits `0.5` to each side (vertical `edge_y` analogously).
   - Combine `D_bwd = where(hit, z_mat, 0) + 0.5 * sum(adjacent_edges)` + optional per-pixel Cauchy bound + STE attachment.
- **Foreground-Priority Spatial Pooling (Third-Person Sparse Support)**: In fixed third-person views where `85–95%` of pixels are static background, `SpatialBackwardPooler` supports `foreground_mask` (`hit_body_id > 0` dilated by 1 px) or smaller stride (`stride=2`) so small dynamic objects are never diluted by static background pixels.
- **`mesh_warp`**: Lightweight Warp BVH hard ray-caster (`wp.mesh_query_ray` over static world mesh + body-local dynamic meshes via inverse rigid ray transform $o_m = R_m^\top(o - p_m), d_m = R_m^\top d_w$ — **zero BVH rebuilds**!) returning `(depth, hit, hit_body_id, normal_world)`. Immediately provides `detach`, `raw_ift`, `damped_ift`, and **`2D-BRT`** for full dynamic articulated scenes at high throughput.

#### Tier-3: `Neural-BRT` (`neural_jacobian.py`)
- Training-time-only auxiliary network (~50k–150k params) co-trained online on a shared GPU ring buffer (`1–4` Adam updates/iter, `<5%` wall-clock overhead) with warm-up gate and Jacobian smoothness regularization; discarded at deployment.
- **Dual-View Architecture Variants**:
  - *Egocentric* (`reproj_residual`): Differentiable 3D point-cloud soft-reprojection under $\Delta T_{\text{cam}}$ + tiny residual ConvNet;
  - *Third-Person Fixed Camera* (`state_residual`): `D_bg + g_ψ(q, T_obj)` or `f_ψ(D_t, Δq, ΔT_obj)` (since $\Delta T_{\text{cam}} = I$).
- **Conditioning Ablation**: `priv_conditioned` (privileged state $s^{\text{priv}}$ at training time — enabling non-local gradients for 100%-occluded targets!) vs. `proprio_only`.

---

### 3.3 Core Layer 2: Differentiable Physics & The 3 Tasks

#### Differentiable Articulated & Spring-Damper Contact Physics (`physics/`)
- **Locked Backend**: `newton` (`1.10.0.dev0 @ 28a6e0b2`) + `warp-lang 1.20.1`, `SolverFeatherstone(update_mass_matrix_interval=1, use_tile_gemm=True)` + `CollisionPipeline(requires_grad=True)`.
- **Verified Blackwell (`sm_120`) Spike Results**: Free 6-DoF arm `rel_err = 6.82e-4, cos = 0.9999998`; true free-air-to-impact contact transition `cos = 0.99992, ratio = 1.001` (`ke=2000`) and `cos = 0.99980` (`ke=8000`); batched `B=8, H=16` closed-loop MLP push `12.78 cm -> 4.83 cm (cos = 0.99975, 0 NaN)` and pure contact-only loss `5.81 cm -> 4.16 cm (cos = 0.97655, 0 NaN)`.
- **Engineering Rules**: Zero-copy DLPack inside `wp.ScopedStream(wp.stream_from_torch())`; strict SSA per-substep buffers inside `wp.Tape`; macro-step `autograd.Function` calling `ctx.tape.reset()` immediately after backward; runtime kernel args (not `wp.static`) for fast PTX cache load.

#### The 3 Tasks (Unifying Egocentric + Third-Person Dynamic + Exact Zero-Grad Probe)
1. **Task 1 — `drone_active_nav` (Egocentric Hero Task, `esdf_cuda`: `3D-BRT` vs. `2D-BRT` vs. `Neural-BRT`)**:
   - Pure-PyTorch differentiable 6-DoF quadrotor (direct velocity + yaw-rate or simple attitude/thrust dynamics, **zero MINCO, trained from scratch**) navigating blind-corner corridors, pillar mazes, and offset doorways.
   - Directly benchmarks `3D-BRT` vs. `2D-BRT` on identical static geometry AND hosts the **Asymmetric STE D455 Noise Degradation** ablation.
2. **Task 2 — `occluded_manip` (Dynamic Articulated Contact Hero Task, `newton` + `mesh_warp` + `2D-BRT` / `Neural-BRT`)**:
   - 6-DoF articulated arm + opaque divider barrier + free rigid target block + goal pad (`reach_touch` toggle available to isolate visual vs. contact gradients).
   - **Single Config Switch `camera_mount: "wrist" | "third_person_fixed"`**:
     - `wrist` (*Egocentric Active Manipulation*): Peek around barrier $\to$ spot randomized block $\to$ differentiable contact push to goal;
     - `third_person_fixed` (*SDPG Home Turf*): Fixed overhead/angled camera watching dynamic arm + block (with & without proprioception + self-occlusion avoidance), directly testing fronto-parallel IFT failure, foreground-aware pooling, and `one_hop` vs. bounded `full` multi-hop feedback stabilization!
3. **Task 3 — `active_visual_search` (Ultra-Light Pure-PyTorch Smoking-Gun Probe, ~1-day build)**:
   - Pure-PyTorch differentiable planar mobile base `(v, omega)` + independent 2-DoF pan-tilt depth camera `(yaw_cam, pitch_cam)` tracking a moving/occluded target rigid body (`mesh_warp` / `2D-BRT`).
   - **Exact Analytical Proof**: Pan-tilt actuators satisfy $\partial R / \partial a_{\text{gaze}} \equiv 0$, so `D.Va (detach)` receives **identically `0.0`** first-order gaze gradients while BRT learns active tracking immediately.

---

### 3.4 Core Layer 3: Lean Dual-Paradigm Learning (`algos/`)
- **Shared Backbone**: Identical 4-layer `DepthCNN (GroupNorm)` + `ProprioMLP` + `GRU` + `DiagGaussian` actor and asymmetric privileged critic $V_\phi(s_t)$ across all algorithms.
- **Paradigm 1 — 1st-Order DiffRL (`algos/diffrl/`)**:
  - `SHAC` ($H \in \{2, 4, 8, 16\}$, with optional `SAPO` auto-$\alpha$ entropy + twin critic toggle, and `VisualEchoGate` `khop_mode ∈ {full, one_hop}`);
  - **`D.Va`** = identical `SHAC` with `backward_mode="detach"`;
  - **`SDPG`** = faithful rollout-level stochastic decoupled policy gradient baseline;
  - **`PPO`** = GPU-batched GAE model-free baseline.
- **Paradigm 2 — Closed-Loop Differentiable Imitation (`algos/mimic/`)**:
  - **`VisualMimic` (~100 LoC)**: Blind privileged teacher $\pi^*(s_t)$ supervises vision student $\pi_\theta(D_t, p_t)$ strictly on `task_action_mask` DoFs with $\lambda_{\text{task}} = 0$ (zero reward, zero critic) — proving **emergent active perception purely from BRT rendering gradients**.

---

## 4. Practical 4-Phase Execution Plan (Gated by Go/No-Go Checkpoints)

### Phase 0 — `2D-BRT` + Hard `mesh_warp` + Gradient & Speed Diagnostics *(Current Next Milestone — 2–3 Days)*
1. Implement `src/diffvis/renderers/screen_space_flow.py` (`2D-BRT`: foreground-owned edge diff, `jump_sat_m`, optional `blur_sigma_px`, foreground mask pooling) and wire `"brt_2d"` directly into existing `EsdfDepthRenderer`.
2. Implement `src/diffvis/renderers/mesh_warp/` (hard Warp BVH raycast returning `(depth, hit, hit_body_id, normal)` for static + dynamic rigid bodies $\to$ `2D-BRT` / `raw_ift` / `damped_ift` / `detach`).
3. Run `scripts/run_phase0_diagnostics.py` (producing **Paper Figs. 1–2**):
   - Probe A (*Egocentric corner/pillar*), Probe B (*Third-person fixed-camera flat-block lateral slide* — proving `raw_ift = 0`, `raw_soft` spikes, `2D-BRT`/`3D-BRT` accurate & bounded), Probe C (*$H=16$ closed-loop spectral growth*), Probe D (*Wall-clock throughput at `B=128, 64×80`*).
   - **Go/No-Go Gate**: Verify `2D-BRT` is **10–50× faster** than `3D-BRT`, aligns closely in direction (`cos > 0.85–0.95`) on both egocentric & dynamic probes, and eliminates multi-hop norm explosion.

### Phase 1 — Core DiffRL (`SHAC / D.Va / SDPG / PPO`) + Task 1 (`drone_active_nav`) + Task 3 (`active_visual_search`)
1. Implement shared `models/` (`DepthCNN`, `Actor`, `Critic`), `VisualEchoGate`, `algos/diffrl/{shac.py, sdpg.py}`, and `algos/baselines/ppo.py`.
2. Build `drone_active_nav` (`esdf_cuda`) and ultra-light `active_visual_search` (`mesh_warp`); pass `verify_oracle_gap.py` ($\ge 40\%$ gap).
3. Run full 3-seed comparison (`PPO`, `D.Va`, `SDPG`, `raw_ift`, `raw_soft`, **`3D-BRT`**, **`2D-BRT`**).
   - **Go/No-Go Gate**: Reproducible, statistically clear sample-efficiency & success win of `3D-BRT` & `2D-BRT` over `D.Va`, `SDPG`, `raw_ift`, `raw_soft`, and `PPO`.

### Phase 2 — Dynamic Articulated Manipulation & Dual-View Unification (`occluded_manip`)
1. Implement `physics/{warp_bridge.py, rigid_contact.py}` (packaging the already-verified Newton `SolverFeatherstone` spike) and `envs/occluded_manip.py` (`camera_mount: "wrist" | "third_person_fixed"`).
2. Run both camera mounts (`wrist` active peeking + contact push, `third_person_fixed` dynamic control + self-occlusion) comparing `2D-BRT` vs. `D.Va` / `SDPG` / `raw_ift` / `PPO`.
3. Complete the two mechanistic ablations: (a) **foreground-priority vs. coarse uniform pooling** in third-person sparse views, (b) **`one_hop` vs. bounded `full` multi-hop** reversal across egocentric vs. third-person pixels-only regimes.

### Phase 3 — `Neural-BRT`, `VisualMimic`, Asymmetric STE Sensor Degradation, & Venue Gate
1. Implement `neural_jacobian.py` (`Neural-BRT`: `reproj_residual` + `state_residual`, `priv_conditioned` vs. `proprio_only` on fully-occluded targets).
2. Implement lightweight `VisualMimic` (~100 LoC) demonstrating emergent peeking at $\lambda_{\text{task}} = 0$.
3. Implement `sensor_degrade.py` and run the **Asymmetric STE D455 Noise Degradation** ablation (noisy forward + clean BRT backward vs. naive noisy backward vs. `D.Va`).
4. Finalize Propositions 1–2, `bias_variance_probe.py`, and execute the **April NeurIPS vs. CoRL Venue Gate** (plus optional real-robot transfer outside `diffvis` if targeting June CoRL).
