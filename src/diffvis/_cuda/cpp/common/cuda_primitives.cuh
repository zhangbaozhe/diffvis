// =============================================================================
// Shared CUDA primitives, numerical constants, and warp reductions for
// diffvis::_cuda.
// =============================================================================

#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace diffvis::cuda {

constexpr int kWarpSize = 32;
constexpr unsigned kFullWarpMask = 0xffffffffu;
constexpr int kMaxWarpShuffleOffset = kWarpSize / 2;  // 16

constexpr int kDim3 = 3;
constexpr int kMat3Elems = kDim3 * kDim3;           // 9
constexpr int kPoseGradElems = kDim3 + kMat3Elems;  // 12

constexpr float kFloatEps = 1.1920929e-7f;

#ifdef __CUDACC__

// Warp-level sum reduction (result valid on lane 0).
template <typename T>
__device__ __forceinline__ T WarpReduceSum(T val) {
#pragma unroll
  for (int offset = kMaxWarpShuffleOffset; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(kFullWarpMask, val, offset);
  }
  return val;
}

#endif  // __CUDACC__

}  // namespace diffvis::cuda
