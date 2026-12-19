#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cstdint>

namespace diffvis::cuda {

namespace {

constexpr int kSmokeBlockThreads = 256;
constexpr float kSmokeIncrement = 1.0f;

__global__ void SmokeAddOneKernel(const float* __restrict__ input,
                                  float* __restrict__ output, int64_t numel) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    output[idx] = input[idx] + kSmokeIncrement;
  }
}

}  // namespace

torch::Tensor SmokeAddOneCuda(const torch::Tensor& input) {
  TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
  TORCH_CHECK(input.scalar_type() == torch::kFloat32,
              "input must have dtype float32");

  const c10::cuda::CUDAGuard device_guard(input.device());
  const torch::Tensor input_contig = input.contiguous();
  torch::Tensor output = torch::empty_like(input_contig);

  const int64_t numel = input_contig.numel();
  if (numel == 0) {
    return output;
  }

  const int64_t grid_size =
      (numel + kSmokeBlockThreads - 1) / kSmokeBlockThreads;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  SmokeAddOneKernel<<<static_cast<unsigned int>(grid_size), kSmokeBlockThreads,
                      0, stream>>>(input_contig.data_ptr<float>(),
                                   output.data_ptr<float>(), numel);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

}  // namespace diffvis::cuda
