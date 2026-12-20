// =============================================================================
// Unified C-infinity NeuS Volumetric ESDF differentiable depth renderer
// (covers both `raw_soft` and `bounded_smooth` in one exact O(1)-VRAM kernel).
//
// Canonical Camera Convention (OpenCV / CV standard):
//   +Z optical axis forward, +X right, +Y down; depth_z = range * d_cam.z.
//   dirs_cam supports both shared (H, W, 3) and batched (B, H, W, 3) layouts
//   so pooled / stratified-jittered backward passes run with zero host copies.
//
// Unified In-Kernel Stabilizers (all individually toggleable; set to 0 for
// bit-exact unbounded `raw_soft` NeuS):
//   1. Optical cone-tracing bandwidth: tau(e_j) = max(tau0 + cone_c_px * e_j,
//      kMinTau), algebraically canceling rotational lever arm e_j as e_j ->
//      inf.
//   2. Per-interval smooth depth-jump saturation (jump_sat_m > 0):
//      eff_jump = L_max * tanh((suffix_range - t_mid) / L_max) before backprop.
//   3. Per-ray Cauchy pose-Jacobian norm bounding (ray_grad_bound > 0) applied
//      to the unit-ray pose Jacobian BEFORE multiplying by upstream grad_depth
//      (preserves exact VJP linearity in grad_depth and bounds silhouette
//      spikes before block reduction / atomicAdd).
// =============================================================================

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cmath>
#include <tuple>
#include <type_traits>

#include "common/cuda_primitives.cuh"
#include "common/math_types.cuh"
#include "perception/esdf_sampling.cuh"
#include "perception/esdf_texture_bank.cuh"

namespace diffvis::cuda {
namespace {

constexpr int kVolumetricBlockThreads = 128;
constexpr int kVolumetricNumWarps = kVolumetricBlockThreads / kWarpSize;
constexpr int kBufStepsSmall = 32;
constexpr int kBufStepsMedium = 64;
constexpr int kMaxVolumetricSteps = 96;
constexpr float kMinRayDirZ = 1.0e-6f;
constexpr float kMinTau = 1.0e-4f;
constexpr float kNeusDenomEps = 1.0e-6f;
constexpr float kQuadLinearWeight = 0.25f;
constexpr float kQuadSquareWeight = 0.75f;
constexpr float kMidpointWeight = 0.5f;
constexpr float kGradSkipThreshold = 1.0e-12f;

__device__ __forceinline__ float StableSigmoid(float z) {
  if (z >= 0.0f) {
    const float ez = expf(-z);
    return 1.0f / (1.0f + ez);
  }
  const float ez = expf(z);
  return ez / (1.0f + ez);
}

__device__ __forceinline__ float QuadraticRayEdge(int j, float inv_steps,
                                                  float near_range,
                                                  float span_range) {
  const float u = static_cast<float>(j) * inv_steps;
  return near_range +
         span_range * (kQuadLinearWeight * u + kQuadSquareWeight * u * u);
}

__device__ __forceinline__ float InvConeBandwidth(float tau0, float cone_c_px,
                                                  float range_e) {
  return 1.0f / fmaxf(tau0 + cone_c_px * range_e, kMinTau);
}

__device__ __forceinline__ float SaturateJump(float raw_jump,
                                              float jump_sat_m) {
  if (jump_sat_m > 0.0f) {
    return jump_sat_m * tanhf(raw_jump / jump_sat_m);
  }
  return raw_jump;
}

__device__ __forceinline__ float GridCeilingZ(const DeviceGridMeta& meta) {
  return meta.origin.z +
         static_cast<float>(meta.shape.z - 1) / meta.inv_voxel_size;
}

// Exact FP32 trilinear ESDF lookup with upward sky extrapolation above z_max.
__device__ __forceinline__ float SampleEsdfVolumetric(
    const DeviceGridMeta& meta, float z_max, const Vec3<float>& pos,
    bool mirror_xy, Vec3<float>* grad_world_out) {
  float f_val =
      SampleEsdfExactAndGrad<true>(meta, pos, mirror_xy, grad_world_out);
  if (pos.z > z_max) {
    f_val += (pos.z - z_max);
    if (grad_world_out != nullptr) {
      grad_world_out->z += 1.0f;
    }
  }
  return f_val;
}

__global__
__launch_bounds__(kVolumetricBlockThreads, 10) void RenderDepthVolumetricEsdfTex3DFwdKernel(
    const DeviceGridMeta* __restrict__ metas, int pool_size,
    const float* __restrict__ cam_pos, const float* __restrict__ cam_rot,
    const int32_t* __restrict__ esdf_idx, const float* __restrict__ dirs_cam,
    bool dirs_batched, int num_pixels, float near_m, float max_depth_m,
    int num_steps, float tau0, float cone_c_px, bool mirror_xy,
    float* __restrict__ depth_out) {
  const int pixel_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (pixel_idx >= num_pixels) {
    return;
  }

  const int map_id = esdf_idx[b];
  const int clamped_map = max(0, min(map_id, pool_size - 1));
  const DeviceGridMeta meta = metas[clamped_map];

  const std::size_t out_idx =
      static_cast<std::size_t>(b) * static_cast<std::size_t>(num_pixels) +
      static_cast<std::size_t>(pixel_idx);
  const std::size_t dir_idx =
      dirs_batched ? out_idx : static_cast<std::size_t>(pixel_idx);

  const Vec3<float> d_cam(dirs_cam[kDim3 * dir_idx + 0],
                          dirs_cam[kDim3 * dir_idx + 1],
                          dirs_cam[kDim3 * dir_idx + 2]);
  const float* r = cam_rot + static_cast<std::size_t>(b) * kMat3Elems;
  const Vec3<float> d_world(r[0] * d_cam.x + r[1] * d_cam.y + r[2] * d_cam.z,
                            r[3] * d_cam.x + r[4] * d_cam.y + r[5] * d_cam.z,
                            r[6] * d_cam.x + r[7] * d_cam.y + r[8] * d_cam.z);
  const Vec3<float> origin(cam_pos[kDim3 * b + 0], cam_pos[kDim3 * b + 1],
                           cam_pos[kDim3 * b + 2]);

  const float dir_z = fmaxf(d_cam.z, kMinRayDirZ);
  const float inv_dir_z = 1.0f / dir_z;
  const float near_range = near_m * inv_dir_z;
  const float max_range = max_depth_m * inv_dir_z;
  const float span_range = max_range - near_range;
  const float inv_steps = 1.0f / static_cast<float>(num_steps);
  const float z_max = GridCeilingZ(meta);

  float e_prev = near_range;
  const float f0 = SampleEsdfVolumetric(meta, z_max, origin + d_world * e_prev,
                                        mirror_xy, nullptr);
  float phi_prev =
      StableSigmoid(f0 * InvConeBandwidth(tau0, cone_c_px, e_prev));

  float range_accum = (1.0f - phi_prev) * near_range;
  float transmittance = phi_prev;

  for (int k = 0; k < num_steps; ++k) {
    const float e_next =
        QuadraticRayEdge(k + 1, inv_steps, near_range, span_range);
    const float f_next = SampleEsdfVolumetric(
        meta, z_max, origin + d_world * e_next, mirror_xy, nullptr);
    const float phi_next =
        StableSigmoid(f_next * InvConeBandwidth(tau0, cone_c_px, e_next));
    const float d_phi = phi_prev - phi_next;
    const float alpha =
        (d_phi > 0.0f) ? (d_phi / (phi_prev + kNeusDenomEps)) : 0.0f;
    const float t_mid = kMidpointWeight * (e_prev + e_next);
    range_accum += transmittance * alpha * t_mid;
    transmittance *= (1.0f - alpha);
    e_prev = e_next;
    phi_prev = phi_next;
  }
  range_accum += transmittance * max_range;

  depth_out[out_idx] = range_accum * dir_z;
}

template <int kBufSteps>
__global__ void RenderDepthVolumetricEsdfTex3DBwdKernel(
    const DeviceGridMeta* __restrict__ metas, int pool_size,
    const float* __restrict__ cam_pos, const float* __restrict__ cam_rot,
    const int32_t* __restrict__ esdf_idx, const float* __restrict__ dirs_cam,
    bool dirs_batched, const float* __restrict__ grad_depth, int num_pixels,
    float near_m, float max_depth_m, int num_steps, float tau0, float cone_c_px,
    float jump_sat_m, float ray_grad_bound, bool mirror_xy,
    float* __restrict__ grad_cam_pos, float* __restrict__ grad_cam_rot) {
  const int pixel_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);

  float local_grad[kPoseGradElems] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                      0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if (pixel_idx < num_pixels) {
    const std::size_t out_idx =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(num_pixels) +
        static_cast<std::size_t>(pixel_idx);
    const float g_depth = grad_depth[out_idx];

    if (g_depth != 0.0f) {
      const int map_id = esdf_idx[b];
      const int clamped_map = max(0, min(map_id, pool_size - 1));
      const DeviceGridMeta meta = metas[clamped_map];
      const float z_max = GridCeilingZ(meta);
      const std::size_t dir_idx =
          dirs_batched ? out_idx : static_cast<std::size_t>(pixel_idx);

      const Vec3<float> d_cam(dirs_cam[kDim3 * dir_idx + 0],
                              dirs_cam[kDim3 * dir_idx + 1],
                              dirs_cam[kDim3 * dir_idx + 2]);
      const float* r = cam_rot + static_cast<std::size_t>(b) * kMat3Elems;
      const Vec3<float> d_world(
          r[0] * d_cam.x + r[1] * d_cam.y + r[2] * d_cam.z,
          r[3] * d_cam.x + r[4] * d_cam.y + r[5] * d_cam.z,
          r[6] * d_cam.x + r[7] * d_cam.y + r[8] * d_cam.z);
      const Vec3<float> origin(cam_pos[kDim3 * b + 0], cam_pos[kDim3 * b + 1],
                               cam_pos[kDim3 * b + 2]);

      const float dir_z = fmaxf(d_cam.z, kMinRayDirZ);
      const float inv_dir_z = 1.0f / dir_z;
      const float near_range = near_m * inv_dir_z;
      const float max_range = max_depth_m * inv_dir_z;
      const float span_range = max_range - near_range;
      const float inv_steps = 1.0f / static_cast<float>(num_steps);

      // 1. Forward replay into thread-local buffers.
      float phi_buf[kBufSteps + 1];
      float t_trans[kBufSteps];

      const float f0 = SampleEsdfVolumetric(
          meta, z_max, origin + d_world * near_range, mirror_xy, nullptr);
      float phi_prev =
          StableSigmoid(f0 * InvConeBandwidth(tau0, cone_c_px, near_range));
      phi_buf[0] = phi_prev;
      float transmittance = phi_prev;

      for (int k = 0; k < num_steps; ++k) {
        if (k > 0) {
          t_trans[k - 1] = transmittance;
        }
        const float e_next =
            QuadraticRayEdge(k + 1, inv_steps, near_range, span_range);
        const float f_next = SampleEsdfVolumetric(
            meta, z_max, origin + d_world * e_next, mirror_xy, nullptr);
        const float phi_next =
            StableSigmoid(f_next * InvConeBandwidth(tau0, cone_c_px, e_next));
        phi_buf[k + 1] = phi_next;

        const float d_phi = phi_prev - phi_next;
        const float alpha =
            (d_phi > 0.0f) ? (d_phi / (phi_prev + kNeusDenomEps)) : 0.0f;
        transmittance *= (1.0f - alpha);
        phi_prev = phi_next;
      }

      // 2. Unit-ray reverse adjoint (depth_z / pose) with g_depth factored out
      //    so per-ray Cauchy bounding preserves exact linearity in g_depth.
      const float g_range_unit = dir_z;
      float suffix_range = max_range;
      float g_phi_next = 0.0f;
      float phi_next = phi_buf[num_steps];
      float e_next = max_range;
      float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f;
      float gdw0 = 0.0f, gdw1 = 0.0f, gdw2 = 0.0f;

      auto accum_edge = [&](float phi_j, float g_phi_j, float e_j) {
        const float inv_tau_j = InvConeBandwidth(tau0, cone_c_px, e_j);
        const float coeff = g_phi_j * inv_tau_j * phi_j * (1.0f - phi_j);
        if (fabsf(coeff) > kGradSkipThreshold) {
          Vec3<float> g_f(0.0f, 0.0f, 0.0f);
          (void)SampleEsdfVolumetric(meta, z_max, origin + d_world * e_j,
                                     mirror_xy, &g_f);
          const float gx = coeff * g_f.x;
          const float gy = coeff * g_f.y;
          const float gz = coeff * g_f.z;
          gp0 += gx;
          gp1 += gy;
          gp2 += gz;
          gdw0 += gx * e_j;
          gdw1 += gy * e_j;
          gdw2 += gz * e_j;
        }
      };

      for (int k = num_steps - 1; k >= 0; --k) {
        const float e_k =
            QuadraticRayEdge(k, inv_steps, near_range, span_range);
        const float phi_k = phi_buf[k];
        const float d_phi = phi_k - phi_next;

        float g_phi_k = 0.0f;
        if (d_phi > 0.0f) {
          const float t_mid = kMidpointWeight * (e_k + e_next);
          const float inv_denom = 1.0f / (phi_k + kNeusDenomEps);
          const float alpha = d_phi * inv_denom;
          const float one_m_alpha = 1.0f - alpha;
          const float t_k = (k == 0) ? phi_k : t_trans[k - 1];
          const float eff_jump = SaturateJump(suffix_range - t_mid, jump_sat_m);
          const float d_range_d_alpha = -t_k * eff_jump;
          suffix_range = alpha * t_mid + one_m_alpha * suffix_range;

          const float g_alpha = g_range_unit * d_range_d_alpha;
          g_phi_k = g_alpha * one_m_alpha * inv_denom;
          g_phi_next -= g_alpha * inv_denom;
        }
        accum_edge(phi_next, g_phi_next, e_next);

        g_phi_next = g_phi_k;
        phi_next = phi_k;
        e_next = e_k;
      }

      const float eff_jump0 =
          SaturateJump(suffix_range - near_range, jump_sat_m);
      g_phi_next += g_range_unit * eff_jump0;
      accum_edge(phi_next, g_phi_next, near_range);

      float j_pose[kPoseGradElems] = {
          gp0,
          gp1,
          gp2,
          gdw0 * d_cam.x,
          gdw0 * d_cam.y,
          gdw0 * d_cam.z,
          gdw1 * d_cam.x,
          gdw1 * d_cam.y,
          gdw1 * d_cam.z,
          gdw2 * d_cam.x,
          gdw2 * d_cam.y,
          gdw2 * d_cam.z,
      };
      float scale = g_depth;
      if (ray_grad_bound > 0.0f) {
        float sq_norm = 0.0f;
#pragma unroll
        for (int i = 0; i < kPoseGradElems; ++i) {
          sq_norm += j_pose[i] * j_pose[i];
        }
        const float inv_bound = 1.0f / ray_grad_bound;
        scale *= rsqrtf(1.0f + sq_norm * inv_bound * inv_bound);
      }
#pragma unroll
      for (int i = 0; i < kPoseGradElems; ++i) {
        local_grad[i] = scale * j_pose[i];
      }
    }
  }

  __shared__ float warp_buf[kVolumetricNumWarps][kPoseGradElems];
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int i = 0; i < kPoseGradElems; ++i) {
    const float ws = WarpReduceSum<float>(local_grad[i]);
    if (lane == 0) {
      warp_buf[warp][i] = ws;
    }
  }
  __syncthreads();

  if (threadIdx.x < kPoseGradElems) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kVolumetricNumWarps; ++w) {
      total += warp_buf[w][threadIdx.x];
    }
    if (total != 0.0f) {
      if (threadIdx.x < kDim3) {
        atomicAdd(
            grad_cam_pos + static_cast<std::size_t>(b) * kDim3 + threadIdx.x,
            total);
      } else {
        atomicAdd(grad_cam_rot + static_cast<std::size_t>(b) * kMat3Elems +
                      (threadIdx.x - kDim3),
                  total);
      }
    }
  }
}

void ParseVolumetricDirsShape(const torch::Tensor& dirs_cam, int64_t batch_size,
                              bool* dirs_batched, int64_t* height,
                              int64_t* width) {
  if (dirs_cam.dim() == 3) {
    TORCH_CHECK(dirs_cam.size(2) == kDim3,
                "dirs_cam must have shape (H, W, 3)");
    *dirs_batched = false;
    *height = dirs_cam.size(0);
    *width = dirs_cam.size(1);
  } else if (dirs_cam.dim() == 4) {
    TORCH_CHECK(dirs_cam.size(0) == batch_size && dirs_cam.size(3) == kDim3,
                "batched dirs_cam must have shape (B, H, W, 3)");
    *dirs_batched = true;
    *height = dirs_cam.size(1);
    *width = dirs_cam.size(2);
  } else {
    TORCH_CHECK(false, "dirs_cam must have shape (H, W, 3) or (B, H, W, 3)");
  }
}

}  // namespace

torch::Tensor RenderDepthVolumetricEsdfTex3DFwdCuda(
    int64_t bank_handle, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& esdf_idx,
    const torch::Tensor& dirs_cam, double near_m, double max_depth_m,
    int64_t num_steps, double tau0, double cone_c_px, double /*jump_sat_m*/,
    double /*ray_grad_bound*/, bool mirror_xy) {
  const EsdfTextureBank& bank = BankFromHandle(bank_handle);
  TORCH_CHECK(cam_pos.is_cuda() && cam_rot.is_cuda() && esdf_idx.is_cuda() &&
                  dirs_cam.is_cuda(),
              "render_depth_volumetric_esdf_tex3d_fwd expects CUDA tensors");
  TORCH_CHECK(cam_pos.dim() == 2 && cam_pos.size(1) == kDim3,
              "cam_pos must have shape (B, 3)");
  const int64_t b = cam_pos.size(0);
  TORCH_CHECK(cam_rot.dim() == 3 && cam_rot.size(0) == b &&
                  cam_rot.size(1) == kDim3 && cam_rot.size(2) == kDim3,
              "cam_rot must have shape (B, 3, 3)");
  TORCH_CHECK(esdf_idx.dim() == 1 && esdf_idx.size(0) == b,
              "esdf_idx must have shape (B,)");
  TORCH_CHECK(num_steps >= 1 && num_steps <= kMaxVolumetricSteps,
              "num_steps must be in [1, ", kMaxVolumetricSteps, "]");
  TORCH_CHECK(tau0 > 0.0, "tau0 must be positive");
  TORCH_CHECK(cone_c_px >= 0.0, "cone_c_px must be non-negative");

  bool dirs_batched = false;
  int64_t h = 0;
  int64_t w = 0;
  ParseVolumetricDirsShape(dirs_cam, b, &dirs_batched, &h, &w);

  c10::cuda::CUDAGuard device_guard(cam_pos.device());
  auto cam_pos_f = cam_pos.to(torch::kFloat32).contiguous();
  auto cam_rot_f = cam_rot.to(torch::kFloat32).contiguous();
  auto esdf_idx_i = esdf_idx.to(torch::kInt32).contiguous();
  auto dirs_cam_f = dirs_cam.to(torch::kFloat32).contiguous();

  const int num_pixels = static_cast<int>(h * w);
  auto depth_out =
      torch::empty({b, h, w}, cam_pos_f.options().dtype(torch::kFloat32));
  if (b == 0 || num_pixels == 0) {
    return depth_out;
  }

  const dim3 block(kVolumetricBlockThreads);
  const dim3 grid(
      static_cast<unsigned int>((num_pixels + kVolumetricBlockThreads - 1) /
                                kVolumetricBlockThreads),
      static_cast<unsigned int>(b));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  RenderDepthVolumetricEsdfTex3DFwdKernel<<<grid, block, 0, stream>>>(
      bank.ActiveDeviceMetas(), bank.ActivePoolSize(),
      cam_pos_f.data_ptr<float>(), cam_rot_f.data_ptr<float>(),
      esdf_idx_i.data_ptr<int32_t>(), dirs_cam_f.data_ptr<float>(),
      dirs_batched, num_pixels, static_cast<float>(near_m),
      static_cast<float>(max_depth_m), static_cast<int>(num_steps),
      static_cast<float>(tau0), static_cast<float>(cone_c_px), mirror_xy,
      depth_out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return depth_out;
}

std::tuple<torch::Tensor, torch::Tensor> RenderDepthVolumetricEsdfTex3DBwdCuda(
    int64_t bank_handle, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& esdf_idx,
    const torch::Tensor& dirs_cam, const torch::Tensor& grad_depth,
    double near_m, double max_depth_m, int64_t num_steps, double tau0,
    double cone_c_px, double jump_sat_m, double ray_grad_bound,
    bool mirror_xy) {
  const EsdfTextureBank& bank = BankFromHandle(bank_handle);
  TORCH_CHECK(cam_pos.is_cuda() && cam_rot.is_cuda() && esdf_idx.is_cuda() &&
                  dirs_cam.is_cuda() && grad_depth.is_cuda(),
              "render_depth_volumetric_esdf_tex3d_bwd expects CUDA tensors");
  TORCH_CHECK(num_steps >= 1 && num_steps <= kMaxVolumetricSteps,
              "num_steps must be in [1, ", kMaxVolumetricSteps, "]");
  TORCH_CHECK(tau0 > 0.0, "tau0 must be positive");
  TORCH_CHECK(cone_c_px >= 0.0, "cone_c_px must be non-negative");

  const int64_t b = cam_pos.size(0);
  bool dirs_batched = false;
  int64_t h = 0;
  int64_t w = 0;
  ParseVolumetricDirsShape(dirs_cam, b, &dirs_batched, &h, &w);
  TORCH_CHECK(grad_depth.dim() == 3 && grad_depth.size(0) == b &&
                  grad_depth.size(1) == h && grad_depth.size(2) == w,
              "grad_depth must have shape (B, H, W)");

  c10::cuda::CUDAGuard device_guard(cam_pos.device());
  auto cam_pos_f = cam_pos.to(torch::kFloat32).contiguous();
  auto cam_rot_f = cam_rot.to(torch::kFloat32).contiguous();
  auto esdf_idx_i = esdf_idx.to(torch::kInt32).contiguous();
  auto dirs_cam_f = dirs_cam.to(torch::kFloat32).contiguous();
  auto grad_depth_f = grad_depth.to(torch::kFloat32).contiguous();

  const int num_pixels = static_cast<int>(h * w);
  auto grad_pos = torch::zeros_like(cam_pos_f);
  auto grad_rot = torch::zeros_like(cam_rot_f);
  if (b == 0 || num_pixels == 0) {
    return {grad_pos.to(cam_pos.dtype()), grad_rot.to(cam_rot.dtype())};
  }

  const dim3 block(kVolumetricBlockThreads);
  const dim3 grid(
      static_cast<unsigned int>((num_pixels + kVolumetricBlockThreads - 1) /
                                kVolumetricBlockThreads),
      static_cast<unsigned int>(b));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto launch_bwd = [&](auto step_tag) {
    constexpr int kBufSteps = decltype(step_tag)::value;
    RenderDepthVolumetricEsdfTex3DBwdKernel<kBufSteps>
        <<<grid, block, 0, stream>>>(
            bank.ActiveDeviceMetas(), bank.ActivePoolSize(),
            cam_pos_f.data_ptr<float>(), cam_rot_f.data_ptr<float>(),
            esdf_idx_i.data_ptr<int32_t>(), dirs_cam_f.data_ptr<float>(),
            dirs_batched, grad_depth_f.data_ptr<float>(), num_pixels,
            static_cast<float>(near_m), static_cast<float>(max_depth_m),
            static_cast<int>(num_steps), static_cast<float>(tau0),
            static_cast<float>(cone_c_px), static_cast<float>(jump_sat_m),
            static_cast<float>(ray_grad_bound), mirror_xy,
            grad_pos.data_ptr<float>(), grad_rot.data_ptr<float>());
  };
  if (num_steps <= kBufStepsSmall) {
    launch_bwd(std::integral_constant<int, kBufStepsSmall>{});
  } else if (num_steps <= kBufStepsMedium) {
    launch_bwd(std::integral_constant<int, kBufStepsMedium>{});
  } else {
    launch_bwd(std::integral_constant<int, kMaxVolumetricSteps>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {grad_pos.to(cam_pos.dtype()), grad_rot.to(cam_rot.dtype())};
}

}  // namespace diffvis::cuda
