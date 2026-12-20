// =============================================================================
// Hardware tex3D sphere-traced depth renderer & damped-IFT backward for
// EsdfTextureBank.
//
// Canonical Camera Convention (OpenCV / CV standard):
//   +Z optical axis forward, +X right, +Y down.
//   Optical depth z = range * d_cam.z (where d_cam is unit-length ray dir).
//   cam_rot (B, 3, 3) maps camera-frame vectors to world frame (cam-to-world).
//   dirs_cam supports both shared (H, W, 3) and batched (B, H, W, 3) layouts.
// =============================================================================

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cfloat>
#include <cmath>
#include <tuple>

#include "common/cuda_primitives.cuh"
#include "common/math_types.cuh"
#include "perception/esdf_sampling.cuh"
#include "perception/esdf_texture_bank.cuh"

namespace diffvis::cuda {
namespace {

constexpr int kBlockX = 16;
constexpr int kBlockY = 16;
constexpr int kIftBwdThreads = 256;
constexpr int kIftBwdNumWarps = kIftBwdThreads / kWarpSize;
constexpr float kMinRayDirZ = 1.0e-6f;
constexpr float kInitPrevDist = 1.0e6f;
constexpr float kSecantDenomEps = 1.0e-6f;
constexpr float kNormalNormEps = 1.0e-12f;
constexpr float kMinIftDenom = 1.0e-4f;

__global__ void RenderDepthEsdfTex3DKernel(
    const DeviceGridMeta* __restrict__ metas, int pool_size,
    const float* __restrict__ cam_pos, const float* __restrict__ cam_rot,
    const int32_t* __restrict__ esdf_idx, const float* __restrict__ dirs_cam,
    bool dirs_batched, int height, int width, float near_m, float max_depth_m,
    int max_steps, float step_scale, float hit_eps, bool mirror_xy,
    float cone_half_angle, bool secant_refine, float* __restrict__ depth_out,
    bool* __restrict__ hit_out, float* __restrict__ cos_inc_out) {
  const int u = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int v = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  if (u >= width || v >= height) {
    return;
  }

  const int map_id = esdf_idx[b];
  const int clamped_map = max(0, min(map_id, pool_size - 1));
  const DeviceGridMeta meta = metas[clamped_map];

  const std::size_t num_pixels =
      static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  const std::size_t pixel_idx =
      static_cast<std::size_t>(v) * static_cast<std::size_t>(width) +
      static_cast<std::size_t>(u);
  const std::size_t out_idx =
      static_cast<std::size_t>(b) * num_pixels + pixel_idx;
  const std::size_t dir_idx = dirs_batched ? out_idx : pixel_idx;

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
  const float step_cap = mirror_xy ? meta.xy_tile_step_cap : FLT_MAX;

  float t = near_range;
  float prev_t = t;
  float prev_d = kInitPrevDist;
  bool hit = false;

  for (int step = 0; step < max_steps; ++step) {
    const Vec3<float> pos = origin + d_world * t;
    const float d = SampleEsdfRenderTex(meta, pos, mirror_xy);
    const float cone_r = cone_half_angle * t;
    if (d <= cone_r + hit_eps) {
      hit = true;
      if (secant_refine && step > 0 && prev_d > d) {
        const float target = cone_r;
        const float denom = fmaxf(prev_d - d, kSecantDenomEps);
        const float alpha = fminf(fmaxf((prev_d - target) / denom, 0.0f), 1.0f);
        t = prev_t + alpha * (t - prev_t);
      }
      break;
    }
    const float clear_dist = fmaxf(d - cone_r, 0.0f);
    const float stride = fminf(step_scale * clear_dist, step_cap);
    prev_t = t;
    prev_d = d;
    t = fminf(t + stride, max_range);
    if (t >= max_range) {
      break;
    }
  }

  const float depth_m = hit ? fminf(t * dir_z, max_depth_m) : max_depth_m;
  float cos_inc = 1.0f;
  if (hit) {
    const Vec3<float> hit_pos = origin + d_world * t;
    const float h = meta.voxel_size;
    const float gx =
        SampleEsdfRenderTex(meta, hit_pos + Vec3<float>(h, 0.0f, 0.0f),
                            mirror_xy) -
        SampleEsdfRenderTex(meta, hit_pos - Vec3<float>(h, 0.0f, 0.0f),
                            mirror_xy);
    const float gy =
        SampleEsdfRenderTex(meta, hit_pos + Vec3<float>(0.0f, h, 0.0f),
                            mirror_xy) -
        SampleEsdfRenderTex(meta, hit_pos - Vec3<float>(0.0f, h, 0.0f),
                            mirror_xy);
    const float gz =
        SampleEsdfRenderTex(meta, hit_pos + Vec3<float>(0.0f, 0.0f, h),
                            mirror_xy) -
        SampleEsdfRenderTex(meta, hit_pos - Vec3<float>(0.0f, 0.0f, h),
                            mirror_xy);
    const Vec3<float> grad(gx, gy, gz);
    const float norm = sqrtf(Dot(grad, grad) + kNormalNormEps);
    cos_inc = fminf(fmaxf(fabsf(Dot(grad, d_world)) / norm, 0.0f), 1.0f);
  }

  depth_out[out_idx] = depth_m;
  hit_out[out_idx] = hit;
  cos_inc_out[out_idx] = cos_inc;
}

// Damped implicit-function-theorem (IFT) backward kernel for hard sphere-traced
// depth under canonical OpenCV (+Z forward) camera frame:
//   f(o + t * d_w) = 0, z = t * d_cam.z
//   denom = -sqrt((n . d_w)^2 + damping_eps^2)  for entering hits (n . d_w < 0)
//   dz/do = -(d_cam.z / denom) * n,  dz/d(d_w) = -(z / denom) * n
__global__ void RenderDepthEsdfTex3DIftBwdKernel(
    const DeviceGridMeta* __restrict__ metas, int pool_size,
    const float* __restrict__ cam_pos, const float* __restrict__ cam_rot,
    const int32_t* __restrict__ esdf_idx, const float* __restrict__ dirs_cam,
    bool dirs_batched, const float* __restrict__ depth_m_in,
    const bool* __restrict__ hit_in, const float* __restrict__ grad_depth,
    int num_pixels, float damping_eps, bool mirror_xy,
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
    if (hit_in[out_idx] && g_depth != 0.0f) {
      const int map_id = esdf_idx[b];
      const int clamped_map = max(0, min(map_id, pool_size - 1));
      const DeviceGridMeta meta = metas[clamped_map];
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
      const float depth_m = depth_m_in[out_idx];
      const float t = depth_m / dir_z;
      const Vec3<float> hit_pos = origin + d_world * t;

      const float h = meta.voxel_size;
      const float gx =
          SampleEsdfRenderTex(meta, hit_pos + Vec3<float>(h, 0.0f, 0.0f),
                              mirror_xy) -
          SampleEsdfRenderTex(meta, hit_pos - Vec3<float>(h, 0.0f, 0.0f),
                              mirror_xy);
      const float gy =
          SampleEsdfRenderTex(meta, hit_pos + Vec3<float>(0.0f, h, 0.0f),
                              mirror_xy) -
          SampleEsdfRenderTex(meta, hit_pos - Vec3<float>(0.0f, h, 0.0f),
                              mirror_xy);
      const float gz =
          SampleEsdfRenderTex(meta, hit_pos + Vec3<float>(0.0f, 0.0f, h),
                              mirror_xy) -
          SampleEsdfRenderTex(meta, hit_pos - Vec3<float>(0.0f, 0.0f, h),
                              mirror_xy);
      const Vec3<float> grad(gx, gy, gz);
      const float norm = sqrtf(Dot(grad, grad) + kNormalNormEps);
      const float inv_norm = 1.0f / norm;
      const Vec3<float> normal(gx * inv_norm, gy * inv_norm, gz * inv_norm);
      const float nd = Dot(normal, d_world);

      if (nd < 0.0f) {
        const float denom_mag =
            fmaxf(sqrtf(nd * nd + damping_eps * damping_eps), kMinIftDenom);
        const float pos_scale = g_depth * (dir_z / denom_mag);
        const float dworld_scale = g_depth * (depth_m / denom_mag);
        const float gdw0 = dworld_scale * normal.x;
        const float gdw1 = dworld_scale * normal.y;
        const float gdw2 = dworld_scale * normal.z;

        local_grad[0] = pos_scale * normal.x;
        local_grad[1] = pos_scale * normal.y;
        local_grad[2] = pos_scale * normal.z;
        local_grad[3] = gdw0 * d_cam.x;
        local_grad[4] = gdw0 * d_cam.y;
        local_grad[5] = gdw0 * d_cam.z;
        local_grad[6] = gdw1 * d_cam.x;
        local_grad[7] = gdw1 * d_cam.y;
        local_grad[8] = gdw1 * d_cam.z;
        local_grad[9] = gdw2 * d_cam.x;
        local_grad[10] = gdw2 * d_cam.y;
        local_grad[11] = gdw2 * d_cam.z;
      }
    }
  }

  __shared__ float warp_buf[kIftBwdNumWarps][kPoseGradElems];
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
    for (int w = 0; w < kIftBwdNumWarps; ++w) {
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

void ParseDirsShape(const torch::Tensor& dirs_cam, int64_t batch_size,
                    bool* dirs_batched, int64_t* height, int64_t* width) {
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

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
RenderDepthEsdfTex3DCuda(int64_t bank_handle, const torch::Tensor& cam_pos,
                         const torch::Tensor& cam_rot,
                         const torch::Tensor& esdf_idx,
                         const torch::Tensor& dirs_cam, double near_m,
                         double max_depth_m, int64_t max_steps,
                         double step_scale, double hit_eps, bool mirror_xy,
                         double cone_half_angle, bool secant_refine) {
  const EsdfTextureBank& bank = BankFromHandle(bank_handle);

  TORCH_CHECK(cam_pos.is_cuda() && cam_rot.is_cuda() && esdf_idx.is_cuda() &&
                  dirs_cam.is_cuda(),
              "render_depth_esdf_tex3d expects CUDA tensors");
  TORCH_CHECK(cam_pos.scalar_type() == torch::kFloat32 &&
                  cam_rot.scalar_type() == torch::kFloat32 &&
                  dirs_cam.scalar_type() == torch::kFloat32,
              "cam_pos, cam_rot, and dirs_cam must be float32");
  TORCH_CHECK(esdf_idx.scalar_type() == torch::kInt32,
              "esdf_idx must be int32");
  TORCH_CHECK(cam_pos.dim() == 2 && cam_pos.size(1) == kDim3,
              "cam_pos must have shape (B, 3)");
  const int64_t batch_size = cam_pos.size(0);
  TORCH_CHECK(cam_rot.dim() == 3 && cam_rot.size(0) == batch_size &&
                  cam_rot.size(1) == kDim3 && cam_rot.size(2) == kDim3,
              "cam_rot must have shape (B, 3, 3)");
  TORCH_CHECK(esdf_idx.dim() == 1 && esdf_idx.size(0) == batch_size,
              "esdf_idx must have shape (B,)");

  bool dirs_batched = false;
  int64_t height64 = 0;
  int64_t width64 = 0;
  ParseDirsShape(dirs_cam, batch_size, &dirs_batched, &height64, &width64);

  TORCH_CHECK(cam_pos.device().index() == bank.ActiveDeviceIndex() &&
                  cam_rot.device() == cam_pos.device() &&
                  esdf_idx.device() == cam_pos.device() &&
                  dirs_cam.device() == cam_pos.device(),
              "All input CUDA devices must match EsdfTextureBank device");
  TORCH_CHECK(max_steps > 0, "max_steps must be positive");

  const int height = static_cast<int>(height64);
  const int width = static_cast<int>(width64);

  const auto pos_c = cam_pos.contiguous();
  const auto rot_c = cam_rot.contiguous();
  const auto idx_c = esdf_idx.contiguous();
  const auto dirs_c = dirs_cam.contiguous();

  c10::cuda::CUDAGuard device_guard(pos_c.device());
  auto depth_out = torch::empty({batch_size, height, width}, pos_c.options());
  auto hit_out = torch::empty({batch_size, height, width},
                              pos_c.options().dtype(torch::kBool));
  auto cos_inc_out = torch::empty({batch_size, height, width}, pos_c.options());

  if (batch_size == 0 || height == 0 || width == 0) {
    return {depth_out, hit_out, cos_inc_out};
  }

  const dim3 block(kBlockX, kBlockY, 1);
  const dim3 grid((width + kBlockX - 1) / kBlockX,
                  (height + kBlockY - 1) / kBlockY,
                  static_cast<unsigned int>(batch_size));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  RenderDepthEsdfTex3DKernel<<<grid, block, 0, stream>>>(
      bank.ActiveDeviceMetas(), bank.ActivePoolSize(), pos_c.data_ptr<float>(),
      rot_c.data_ptr<float>(), idx_c.data_ptr<int32_t>(),
      dirs_c.data_ptr<float>(), dirs_batched, height, width,
      static_cast<float>(near_m), static_cast<float>(max_depth_m),
      static_cast<int>(max_steps), static_cast<float>(step_scale),
      static_cast<float>(hit_eps), mirror_xy,
      static_cast<float>(cone_half_angle), secant_refine,
      depth_out.data_ptr<float>(), hit_out.data_ptr<bool>(),
      cos_inc_out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {depth_out, hit_out, cos_inc_out};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
RenderDepthEsdfTex3DIftFwdCuda(
    int64_t bank_handle, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& esdf_idx,
    const torch::Tensor& dirs_cam, double near_m, double max_depth_m,
    int64_t max_steps, double step_scale, double hit_eps, bool mirror_xy,
    double cone_half_angle, bool secant_refine, double /*damping_eps*/) {
  return RenderDepthEsdfTex3DCuda(bank_handle, cam_pos, cam_rot, esdf_idx,
                                  dirs_cam, near_m, max_depth_m, max_steps,
                                  step_scale, hit_eps, mirror_xy,
                                  cone_half_angle, secant_refine);
}

std::tuple<torch::Tensor, torch::Tensor> RenderDepthEsdfTex3DIftBwdCuda(
    int64_t bank_handle, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& esdf_idx,
    const torch::Tensor& dirs_cam, const torch::Tensor& depth_m,
    const torch::Tensor& hit, const torch::Tensor& grad_depth,
    double damping_eps, bool mirror_xy) {
  const EsdfTextureBank& bank = BankFromHandle(bank_handle);
  TORCH_CHECK(cam_pos.is_cuda() && cam_rot.is_cuda() && esdf_idx.is_cuda() &&
                  dirs_cam.is_cuda() && depth_m.is_cuda() && hit.is_cuda() &&
                  grad_depth.is_cuda(),
              "render_depth_esdf_tex3d_ift_bwd expects CUDA tensors");
  TORCH_CHECK(
      cam_pos.scalar_type() == torch::kFloat32 &&
          cam_rot.scalar_type() == torch::kFloat32 &&
          dirs_cam.scalar_type() == torch::kFloat32 &&
          depth_m.scalar_type() == torch::kFloat32 &&
          grad_depth.scalar_type() == torch::kFloat32,
      "cam_pos, cam_rot, dirs_cam, depth_m, and grad_depth must be float32");
  TORCH_CHECK(esdf_idx.scalar_type() == torch::kInt32 &&
                  hit.scalar_type() == torch::kBool,
              "esdf_idx must be int32 and hit must be bool");
  const int64_t batch_size = cam_pos.size(0);
  TORCH_CHECK(cam_pos.dim() == 2 && cam_pos.size(1) == kDim3,
              "cam_pos must have shape (B, 3)");
  TORCH_CHECK(cam_rot.dim() == 3 && cam_rot.size(0) == batch_size &&
                  cam_rot.size(1) == kDim3 && cam_rot.size(2) == kDim3,
              "cam_rot must have shape (B, 3, 3)");
  TORCH_CHECK(esdf_idx.dim() == 1 && esdf_idx.size(0) == batch_size,
              "esdf_idx must have shape (B,)");

  bool dirs_batched = false;
  int64_t height = 0;
  int64_t width = 0;
  ParseDirsShape(dirs_cam, batch_size, &dirs_batched, &height, &width);

  TORCH_CHECK(depth_m.dim() == 3 && depth_m.size(0) == batch_size &&
                  depth_m.size(1) == height && depth_m.size(2) == width,
              "depth_m must have shape (B, H, W)");
  TORCH_CHECK(
      hit.sizes() == depth_m.sizes() && grad_depth.sizes() == depth_m.sizes(),
      "hit and grad_depth must match depth_m shape (B, H, W)");
  TORCH_CHECK(damping_eps >= 0.0, "damping_eps must be non-negative");

  const auto pos_c = cam_pos.contiguous();
  const auto rot_c = cam_rot.contiguous();
  const auto idx_c = esdf_idx.contiguous();
  const auto dirs_c = dirs_cam.contiguous();
  const auto depth_c = depth_m.contiguous();
  const auto hit_c = hit.contiguous();
  const auto grad_c = grad_depth.contiguous();

  c10::cuda::CUDAGuard device_guard(pos_c.device());
  auto grad_cam_pos = torch::zeros_like(pos_c);
  auto grad_cam_rot = torch::zeros_like(rot_c);
  const int num_pixels = static_cast<int>(height * width);
  if (batch_size == 0 || num_pixels == 0) {
    return {grad_cam_pos, grad_cam_rot};
  }

  const dim3 block(kIftBwdThreads, 1, 1);
  const dim3 grid((num_pixels + kIftBwdThreads - 1) / kIftBwdThreads,
                  static_cast<unsigned int>(batch_size), 1);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  RenderDepthEsdfTex3DIftBwdKernel<<<grid, block, 0, stream>>>(
      bank.ActiveDeviceMetas(), bank.ActivePoolSize(), pos_c.data_ptr<float>(),
      rot_c.data_ptr<float>(), idx_c.data_ptr<int32_t>(),
      dirs_c.data_ptr<float>(), dirs_batched, depth_c.data_ptr<float>(),
      hit_c.data_ptr<bool>(), grad_c.data_ptr<float>(), num_pixels,
      static_cast<float>(damping_eps), mirror_xy,
      grad_cam_pos.data_ptr<float>(), grad_cam_rot.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {grad_cam_pos, grad_cam_rot};
}

}  // namespace diffvis::cuda
