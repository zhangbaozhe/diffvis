#pragma once

#include <cuda_runtime.h>
#include <torch/custom_class.h>
#include <torch/types.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace diffvis::cuda {

struct DeviceGridMeta {
  cudaTextureObject_t render_tex{0};
  cudaTextureObject_t query_tex{0};
  cudaTextureObject_t occ_tex{0};
  float3 origin{0.0f, 0.0f, 0.0f};
  float voxel_size{0.05f};
  float inv_voxel_size{20.0f};
  float xy_tile_step_cap{1.0f};
  int3 shape{0, 0, 0};  // (Nx, Ny, Nz)
};

class CudaArray3D {
 public:
  CudaArray3D() = default;
  explicit CudaArray3D(cudaArray_t arr) noexcept : arr_(arr) {}
  ~CudaArray3D();

  CudaArray3D(const CudaArray3D&) = delete;
  CudaArray3D& operator=(const CudaArray3D&) = delete;

  CudaArray3D(CudaArray3D&& other) noexcept : arr_(other.arr_) {
    other.arr_ = nullptr;
  }
  CudaArray3D& operator=(CudaArray3D&& other) noexcept;

  cudaArray_t get() const noexcept { return arr_; }
  void reset() noexcept;

 private:
  cudaArray_t arr_{nullptr};
};

class CudaTextureObj {
 public:
  CudaTextureObj() = default;
  explicit CudaTextureObj(cudaTextureObject_t tex) noexcept : tex_(tex) {}
  ~CudaTextureObj();

  CudaTextureObj(const CudaTextureObj&) = delete;
  CudaTextureObj& operator=(const CudaTextureObj&) = delete;

  CudaTextureObj(CudaTextureObj&& other) noexcept : tex_(other.tex_) {
    other.tex_ = 0;
  }
  CudaTextureObj& operator=(CudaTextureObj&& other) noexcept;

  cudaTextureObject_t get() const noexcept { return tex_; }
  void reset() noexcept;

 private:
  cudaTextureObject_t tex_{0};
};

struct TexturePoolSlot {
  int device_index{0};
  int pool_size{0};
  int64_t vram_bytes{0};
  std::vector<CudaArray3D> esdf_arrays;
  std::vector<CudaArray3D> occ_arrays;
  std::vector<CudaTextureObj> render_textures;
  std::vector<CudaTextureObj> query_textures;
  std::vector<CudaTextureObj> occ_textures;
  DeviceGridMeta* device_metas{nullptr};

  TexturePoolSlot() = default;
  ~TexturePoolSlot();

  TexturePoolSlot(const TexturePoolSlot&) = delete;
  TexturePoolSlot& operator=(const TexturePoolSlot&) = delete;
  TexturePoolSlot(TexturePoolSlot&& other) noexcept;
  TexturePoolSlot& operator=(TexturePoolSlot&& other) noexcept;

  void Reset() noexcept;
};

class EsdfTextureBank : public torch::CustomClassHolder {
 public:
  EsdfTextureBank(const torch::Tensor& esdf_batch, const torch::Tensor& origins,
                  const torch::Tensor& voxel_sizes,
                  const c10::optional<torch::Tensor>& occ_batch);
  ~EsdfTextureBank() override;

  EsdfTextureBank(const EsdfTextureBank&) = delete;
  EsdfTextureBank& operator=(const EsdfTextureBank&) = delete;

  void BeginAsyncReload(const torch::Tensor& esdf_batch,
                        const torch::Tensor& origins,
                        const torch::Tensor& voxel_sizes,
                        const c10::optional<torch::Tensor>& occ_batch);
  void CommitReload();

  int64_t PoolSize() const;
  int64_t VramBytes() const;
  int64_t DeviceIndex() const { return device_index_; }
  int64_t Handle() const { return reinterpret_cast<int64_t>(this); }

  const DeviceGridMeta* ActiveDeviceMetas() const noexcept;
  int ActivePoolSize() const noexcept;
  int ActiveDeviceIndex() const noexcept { return device_index_; }

 private:
  std::unique_ptr<TexturePoolSlot> BuildSlot(
      const torch::Tensor& esdf_batch, const torch::Tensor& origins,
      const torch::Tensor& voxel_sizes,
      const c10::optional<torch::Tensor>& occ_batch, cudaStream_t stream);

  mutable std::mutex mutex_;
  int device_index_{0};
  cudaStream_t copy_stream_{nullptr};
  cudaEvent_t source_ready_event_{nullptr};
  cudaEvent_t reload_done_event_{nullptr};
  std::unique_ptr<TexturePoolSlot> active_slot_;
  std::unique_ptr<TexturePoolSlot> staging_slot_;
  std::vector<torch::Tensor> staging_sources_;
};

const EsdfTextureBank& BankFromHandle(int64_t handle);

}  // namespace diffvis::cuda
