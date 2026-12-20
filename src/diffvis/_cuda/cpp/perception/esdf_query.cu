// =============================================================================
// Differentiable batched ESDF query kernels (esdf_query_tex3d_fwd / _bwd).
// =============================================================================

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include "common/cuda_primitives.cuh"
#include "common/math_types.cuh"
#include "perception/esdf_sampling.cuh"
#include "perception/esdf_texture_bank.cuh"

namespace diffvis::cuda {
namespace {

constexpr int kQueryBlockSmall = 64;
constexpr int kQueryBlockMedium = 128;
constexpr int kQueryBlockLarge = 256;

inline int ChooseQueryBlockSize(int64_t num_points) {
  if (num_points <= kQueryBlockSmall) return kQueryBlockSmall;
  if (num_points <= kQueryBlockMedium) return kQueryBlockMedium;
  return kQueryBlockLarge;
}

__global__ void EsdfQueryFwdKernel(const DeviceGridMeta* __restrict__ metas,
                                   int pool_size,
                                   const float* __restrict__ points_world,
                                   const int32_t* __restrict__ esdf_idx,
                                   int64_t num_points, bool mirror_xy,
                                   float* __restrict__ dist_out) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int b = static_cast<int>(blockIdx.y);
  if (idx >= num_points) {
    return;
  }

  const int map_id = max(0, min(esdf_idx[b], pool_size - 1));
  const DeviceGridMeta meta = metas[map_id];
  const std::size_t flat =
      static_cast<std::size_t>(b) * static_cast<std::size_t>(num_points) +
      static_cast<std::size_t>(idx);
  const Vec3<float> p(points_world[kDim3 * flat + 0],
                      points_world[kDim3 * flat + 1],
                      points_world[kDim3 * flat + 2]);
  dist_out[flat] = SampleEsdfExactAndGrad<true>(meta, p, mirror_xy, nullptr);
}

__global__ void EsdfQueryBwdKernel(const DeviceGridMeta* __restrict__ metas,
                                   int pool_size,
                                   const float* __restrict__ points_world,
                                   const int32_t* __restrict__ esdf_idx,
                                   const float* __restrict__ grad_dist,
                                   int64_t num_points, bool mirror_xy,
                                   float* __restrict__ grad_points_out) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int b = static_cast<int>(blockIdx.y);
  if (idx >= num_points) {
    return;
  }

  const std::size_t flat =
      static_cast<std::size_t>(b) * static_cast<std::size_t>(num_points) +
      static_cast<std::size_t>(idx);
  const float g = grad_dist[flat];
  if (g == 0.0f) {
    grad_points_out[kDim3 * flat + 0] = 0.0f;
    grad_points_out[kDim3 * flat + 1] = 0.0f;
    grad_points_out[kDim3 * flat + 2] = 0.0f;
    return;
  }

  const int map_id = max(0, min(esdf_idx[b], pool_size - 1));
  const DeviceGridMeta meta = metas[map_id];
  const Vec3<float> p(points_world[kDim3 * flat + 0],
                      points_world[kDim3 * flat + 1],
                      points_world[kDim3 * flat + 2]);
  Vec3<float> grad_p{};
  SampleEsdfExactAndGrad<true>(meta, p, mirror_xy, &grad_p);
  grad_points_out[kDim3 * flat + 0] = g * grad_p.x;
  grad_points_out[kDim3 * flat + 1] = g * grad_p.y;
  grad_points_out[kDim3 * flat + 2] = g * grad_p.z;
}

}  // namespace

torch::Tensor EsdfQueryTex3DFwdCuda(int64_t bank_handle,
                                    const torch::Tensor& points_world,
                                    const torch::Tensor& esdf_idx,
                                    bool mirror_xy) {
  const EsdfTextureBank& bank = BankFromHandle(bank_handle);
  TORCH_CHECK(points_world.is_cuda() && esdf_idx.is_cuda(),
              "esdf_query_tex3d_fwd expects CUDA tensors");
  TORCH_CHECK(points_world.scalar_type() == torch::kFloat32,
              "points_world must be float32");
  TORCH_CHECK(esdf_idx.scalar_type() == torch::kInt32,
              "esdf_idx must be int32");
  TORCH_CHECK(points_world.dim() == 3 && points_world.size(2) == kDim3,
              "points_world must have shape (B, M, 3)");
  const int64_t batch_size = points_world.size(0);
  const int64_t num_points = points_world.size(1);
  TORCH_CHECK(esdf_idx.dim() == 1 && esdf_idx.size(0) == batch_size,
              "esdf_idx must have shape (B,)");
  TORCH_CHECK(points_world.device().index() == bank.ActiveDeviceIndex() &&
                  esdf_idx.device() == points_world.device(),
              "points_world and esdf_idx devices must match EsdfTextureBank");

  const auto pts_c = points_world.contiguous();
  const auto idx_c = esdf_idx.contiguous();

  c10::cuda::CUDAGuard device_guard(pts_c.device());
  auto dist_out = torch::empty({batch_size, num_points}, pts_c.options());
  if (batch_size == 0 || num_points == 0) {
    return dist_out;
  }

  const int block_size = ChooseQueryBlockSize(num_points);
  const dim3 grid(
      static_cast<unsigned int>((num_points + block_size - 1) / block_size),
      static_cast<unsigned int>(batch_size));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  EsdfQueryFwdKernel<<<grid, block_size, 0, stream>>>(
      bank.ActiveDeviceMetas(), bank.ActivePoolSize(), pts_c.data_ptr<float>(),
      idx_c.data_ptr<int32_t>(), num_points, mirror_xy,
      dist_out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dist_out;
}

torch::Tensor EsdfQueryTex3DBwdCuda(int64_t bank_handle,
                                    const torch::Tensor& points_world,
                                    const torch::Tensor& esdf_idx,
                                    const torch::Tensor& grad_dist,
                                    bool mirror_xy) {
  const EsdfTextureBank& bank = BankFromHandle(bank_handle);
  TORCH_CHECK(
      points_world.is_cuda() && esdf_idx.is_cuda() && grad_dist.is_cuda(),
      "esdf_query_tex3d_bwd expects CUDA tensors");
  TORCH_CHECK(points_world.scalar_type() == torch::kFloat32 &&
                  grad_dist.scalar_type() == torch::kFloat32,
              "points_world and grad_dist must be float32");
  TORCH_CHECK(esdf_idx.scalar_type() == torch::kInt32,
              "esdf_idx must be int32");
  TORCH_CHECK(points_world.dim() == 3 && points_world.size(2) == kDim3,
              "points_world must have shape (B, M, 3)");
  const int64_t batch_size = points_world.size(0);
  const int64_t num_points = points_world.size(1);
  TORCH_CHECK(esdf_idx.dim() == 1 && esdf_idx.size(0) == batch_size,
              "esdf_idx must have shape (B,)");
  TORCH_CHECK(grad_dist.dim() == 2 && grad_dist.size(0) == batch_size &&
                  grad_dist.size(1) == num_points,
              "grad_dist must have shape (B, M)");
  TORCH_CHECK(points_world.device().index() == bank.ActiveDeviceIndex() &&
                  esdf_idx.device() == points_world.device() &&
                  grad_dist.device() == points_world.device(),
              "points_world, esdf_idx, and grad_dist devices must match "
              "EsdfTextureBank");

  const auto pts_c = points_world.contiguous();
  const auto idx_c = esdf_idx.contiguous();
  const auto gd_c = grad_dist.contiguous();

  c10::cuda::CUDAGuard device_guard(pts_c.device());
  auto grad_points = torch::empty_like(pts_c);
  if (batch_size == 0 || num_points == 0) {
    return grad_points;
  }

  const int block_size = ChooseQueryBlockSize(num_points);
  const dim3 grid(
      static_cast<unsigned int>((num_points + block_size - 1) / block_size),
      static_cast<unsigned int>(batch_size));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  EsdfQueryBwdKernel<<<grid, block_size, 0, stream>>>(
      bank.ActiveDeviceMetas(), bank.ActivePoolSize(), pts_c.data_ptr<float>(),
      idx_c.data_ptr<int32_t>(), gd_c.data_ptr<float>(), num_points, mirror_xy,
      grad_points.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return grad_points;
}

}  // namespace diffvis::cuda
