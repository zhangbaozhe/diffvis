#pragma once

// =============================================================================
// 3D ESDF texture sampling helpers shared by hard/IFT depth rendering,
// bounded NeuS volumetric depth rendering, and differentiable esdf_query_tex3d.
//
// Axis convention:
//   Host/PyTorch grid tensor has shape (Nx, Ny, Nz) with Nz contiguous.
//   cudaMalloc3DArray stores extent = (width=Nz, height=Ny, depth=Nx), so all
//   tex3D lookups pass coordinates in reversed order: tex3D(tex, z+0.5, y+0.5,
//   x+0.5).
// =============================================================================

#include <cuda_runtime.h>

#include <cmath>

#include "common/math_types.cuh"
#include "perception/esdf_texture_bank.cuh"

namespace diffvis::cuda {

constexpr float kTexelCenterOffset = 0.5f;

__device__ __forceinline__ float MirrorAxis(float coord, int n,
                                            float* sign_out = nullptr) {
  const float extent = static_cast<float>(n - 1);
  if (extent <= 0.0f) {
    if (sign_out != nullptr) *sign_out = 0.0f;
    return 0.0f;
  }
  const float period = 2.0f * extent;
  float q = fmodf(coord, period);
  if (q < 0.0f) {
    q += period;
  }
  if (q > extent) {
    if (sign_out != nullptr) *sign_out = -1.0f;
    return period - q;
  }
  if (sign_out != nullptr) *sign_out = 1.0f;
  return q;
}

__device__ __forceinline__ float ClampAxis(float coord, int n,
                                           float* mask_out = nullptr) {
  const float hi = static_cast<float>(n - 1);
  if (coord < 0.0f) {
    if (mask_out != nullptr) *mask_out = 0.0f;
    return 0.0f;
  }
  if (coord > hi) {
    if (mask_out != nullptr) *mask_out = 0.0f;
    return hi;
  }
  if (mask_out != nullptr) *mask_out = 1.0f;
  return coord;
}

// Fast 1-instruction hardware trilinear sample for sphere tracing.
__device__ __forceinline__ float SampleEsdfRenderTex(const DeviceGridMeta& meta,
                                                     const Vec3<float>& p_world,
                                                     bool mirror_xy) {
  float gx = (p_world.x - meta.origin.x) * meta.inv_voxel_size;
  float gy = (p_world.y - meta.origin.y) * meta.inv_voxel_size;
  float gz = (p_world.z - meta.origin.z) * meta.inv_voxel_size;

  if (mirror_xy) {
    gx = MirrorAxis(gx, meta.shape.x);
    gy = MirrorAxis(gy, meta.shape.y);
  } else {
    gx = ClampAxis(gx, meta.shape.x);
    gy = ClampAxis(gy, meta.shape.y);
  }
  gz = ClampAxis(gz, meta.shape.z);
  return tex3D<float>(meta.render_tex, gz + kTexelCenterOffset,
                      gy + kTexelCenterOffset, gx + kTexelCenterOffset);
}

// Exact FP32 trilinear interpolation and exact analytical trilinear gradient
// using point fetches from meta.query_tex.
template <bool kUniformTex = false>
__device__ __forceinline__ float SampleEsdfExactAndGrad(
    const DeviceGridMeta& meta, const Vec3<float>& p_world, bool mirror_xy,
    Vec3<float>* grad_world_out) {
  float gx = (p_world.x - meta.origin.x) * meta.inv_voxel_size;
  float gy = (p_world.y - meta.origin.y) * meta.inv_voxel_size;
  float gz = (p_world.z - meta.origin.z) * meta.inv_voxel_size;

  float sx = 1.0f;
  float sy = 1.0f;
  float sz = 1.0f;
  if (mirror_xy) {
    gx = MirrorAxis(gx, meta.shape.x, &sx);
    gy = MirrorAxis(gy, meta.shape.y, &sy);
  } else {
    gx = ClampAxis(gx, meta.shape.x, &sx);
    gy = ClampAxis(gy, meta.shape.y, &sy);
  }
  gz = ClampAxis(gz, meta.shape.z, &sz);

  const int x0 = max(0, min(static_cast<int>(floorf(gx)), meta.shape.x - 1));
  const int y0 = max(0, min(static_cast<int>(floorf(gy)), meta.shape.y - 1));
  const int z0 = max(0, min(static_cast<int>(floorf(gz)), meta.shape.z - 1));
  const int x1 = min(x0 + 1, meta.shape.x - 1);
  const int y1 = min(y0 + 1, meta.shape.y - 1);
  const int z1 = min(z0 + 1, meta.shape.z - 1);

  const float xd = gx - static_cast<float>(x0);
  const float yd = gy - static_cast<float>(y0);
  const float zd = gz - static_cast<float>(z0);

  const float fx0 = static_cast<float>(x0) + kTexelCenterOffset;
  const float fx1 = static_cast<float>(x1) + kTexelCenterOffset;
  const float fy0 = static_cast<float>(y0) + kTexelCenterOffset;
  const float fy1 = static_cast<float>(y1) + kTexelCenterOffset;
  const float fz0 = static_cast<float>(z0) + kTexelCenterOffset;
  const float fz1 = static_cast<float>(z1) + kTexelCenterOffset;

  float c000 = 0.0f, c001 = 0.0f, c010 = 0.0f, c011 = 0.0f;
  float c100 = 0.0f, c101 = 0.0f, c110 = 0.0f, c111 = 0.0f;
  if constexpr (kUniformTex) {
    const cudaTextureObject_t tex = meta.query_tex;
    c000 = tex3D<float>(tex, fz0, fy0, fx0);
    c001 = tex3D<float>(tex, fz1, fy0, fx0);
    c010 = tex3D<float>(tex, fz0, fy1, fx0);
    c011 = tex3D<float>(tex, fz1, fy1, fx0);
    c100 = tex3D<float>(tex, fz0, fy0, fx1);
    c101 = tex3D<float>(tex, fz1, fy0, fx1);
    c110 = tex3D<float>(tex, fz0, fy1, fx1);
    c111 = tex3D<float>(tex, fz1, fy1, fx1);
  } else {
    const unsigned long long my_tex =
        static_cast<unsigned long long>(meta.query_tex);
    for (bool done = false; !done;) {
      const unsigned active = __activemask();
      const int leader = __ffs(static_cast<int>(active)) - 1;
      const unsigned long long leader_tex = __shfl_sync(active, my_tex, leader);
      if (my_tex == leader_tex) {
        const cudaTextureObject_t tex =
            static_cast<cudaTextureObject_t>(leader_tex);
        c000 = tex3D<float>(tex, fz0, fy0, fx0);
        c001 = tex3D<float>(tex, fz1, fy0, fx0);
        c010 = tex3D<float>(tex, fz0, fy1, fx0);
        c011 = tex3D<float>(tex, fz1, fy1, fx0);
        c100 = tex3D<float>(tex, fz0, fy0, fx1);
        c101 = tex3D<float>(tex, fz1, fy0, fx1);
        c110 = tex3D<float>(tex, fz0, fy1, fx1);
        c111 = tex3D<float>(tex, fz1, fy1, fx1);
        done = true;
      }
    }
  }

  const float omz = 1.0f - zd;
  const float omy = 1.0f - yd;
  const float omx = 1.0f - xd;

  const float c00 = c000 * omz + c001 * zd;
  const float c01 = c010 * omz + c011 * zd;
  const float c10 = c100 * omz + c101 * zd;
  const float c11 = c110 * omz + c111 * zd;

  const float c0 = c00 * omy + c01 * yd;
  const float c1 = c10 * omy + c11 * yd;
  const float val = c0 * omx + c1 * xd;

  if (grad_world_out != nullptr) {
    const float dval_dgx = c1 - c0;
    const float dval_dgy = (c01 - c00) * omx + (c11 - c10) * xd;
    const float dz00 = c001 - c000;
    const float dz01 = c011 - c010;
    const float dz10 = c101 - c100;
    const float dz11 = c111 - c110;
    const float dval_dgz =
        (dz00 * omy + dz01 * yd) * omx + (dz10 * omy + dz11 * yd) * xd;

    grad_world_out->x = dval_dgx * sx * meta.inv_voxel_size;
    grad_world_out->y = dval_dgy * sy * meta.inv_voxel_size;
    grad_world_out->z = dval_dgz * sz * meta.inv_voxel_size;
  }
  return val;
}

}  // namespace diffvis::cuda
