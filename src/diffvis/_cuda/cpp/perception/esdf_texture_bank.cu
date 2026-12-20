// =============================================================================
// Resident GPU 3D ESDF texture pool (torch::class_<EsdfTextureBank>).
// =============================================================================

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cmath>
#include <utility>

#include "perception/esdf_texture_bank.cuh"

namespace diffvis::cuda {
namespace {

constexpr float kTileHalfScale = 0.5f;

CudaTextureObj CreateTexture3D(cudaArray_t array,
                               cudaTextureFilterMode filter_mode) {
  cudaResourceDesc res_desc{};
  res_desc.resType = cudaResourceTypeArray;
  res_desc.res.array.array = array;

  cudaTextureDesc tex_desc{};
  tex_desc.addressMode[0] = cudaAddressModeClamp;
  tex_desc.addressMode[1] = cudaAddressModeClamp;
  tex_desc.addressMode[2] = cudaAddressModeClamp;
  tex_desc.filterMode = filter_mode;
  tex_desc.readMode = cudaReadModeElementType;
  tex_desc.normalizedCoords = 0;

  cudaTextureObject_t tex = 0;
  C10_CUDA_CHECK(cudaCreateTextureObject(&tex, &res_desc, &tex_desc, nullptr));
  return CudaTextureObj(tex);
}

}  // namespace

CudaArray3D::~CudaArray3D() { reset(); }

CudaArray3D& CudaArray3D::operator=(CudaArray3D&& other) noexcept {
  if (this != &other) {
    reset();
    arr_ = other.arr_;
    other.arr_ = nullptr;
  }
  return *this;
}

void CudaArray3D::reset() noexcept {
  if (arr_ != nullptr) {
    cudaFreeArray(arr_);
    arr_ = nullptr;
  }
}

CudaTextureObj::~CudaTextureObj() { reset(); }

CudaTextureObj& CudaTextureObj::operator=(CudaTextureObj&& other) noexcept {
  if (this != &other) {
    reset();
    tex_ = other.tex_;
    other.tex_ = 0;
  }
  return *this;
}

void CudaTextureObj::reset() noexcept {
  if (tex_ != 0) {
    cudaDestroyTextureObject(tex_);
    tex_ = 0;
  }
}

void TexturePoolSlot::Reset() noexcept {
  c10::cuda::OptionalCUDAGuard guard(c10::Device(c10::kCUDA, device_index));
  render_textures.clear();
  query_textures.clear();
  occ_textures.clear();
  esdf_arrays.clear();
  occ_arrays.clear();
  if (device_metas != nullptr) {
    cudaFree(device_metas);
    device_metas = nullptr;
  }
  pool_size = 0;
  vram_bytes = 0;
}

TexturePoolSlot::~TexturePoolSlot() { Reset(); }

TexturePoolSlot::TexturePoolSlot(TexturePoolSlot&& other) noexcept
    : device_index(other.device_index),
      pool_size(other.pool_size),
      vram_bytes(other.vram_bytes),
      esdf_arrays(std::move(other.esdf_arrays)),
      occ_arrays(std::move(other.occ_arrays)),
      render_textures(std::move(other.render_textures)),
      query_textures(std::move(other.query_textures)),
      occ_textures(std::move(other.occ_textures)),
      device_metas(other.device_metas) {
  other.device_metas = nullptr;
  other.pool_size = 0;
  other.vram_bytes = 0;
}

TexturePoolSlot& TexturePoolSlot::operator=(TexturePoolSlot&& other) noexcept {
  if (this != &other) {
    Reset();
    device_index = other.device_index;
    pool_size = other.pool_size;
    vram_bytes = other.vram_bytes;
    esdf_arrays = std::move(other.esdf_arrays);
    occ_arrays = std::move(other.occ_arrays);
    render_textures = std::move(other.render_textures);
    query_textures = std::move(other.query_textures);
    occ_textures = std::move(other.occ_textures);
    device_metas = other.device_metas;
    other.device_metas = nullptr;
    other.pool_size = 0;
    other.vram_bytes = 0;
  }
  return *this;
}

EsdfTextureBank::EsdfTextureBank(
    const torch::Tensor& esdf_batch, const torch::Tensor& origins,
    const torch::Tensor& voxel_sizes,
    const c10::optional<torch::Tensor>& occ_batch) {
  TORCH_CHECK(torch::cuda::is_available(),
              "EsdfTextureBank requires an available CUDA device");
  if (esdf_batch.is_cuda()) {
    device_index_ = esdf_batch.device().index();
  } else {
    device_index_ = c10::cuda::current_device();
  }
  c10::cuda::CUDAGuard device_guard(device_index_);
  C10_CUDA_CHECK(
      cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
  C10_CUDA_CHECK(
      cudaEventCreateWithFlags(&source_ready_event_, cudaEventDisableTiming));
  C10_CUDA_CHECK(
      cudaEventCreateWithFlags(&reload_done_event_, cudaEventDisableTiming));

  const cudaStream_t active_stream = at::cuda::getCurrentCUDAStream();
  active_slot_ =
      BuildSlot(esdf_batch, origins, voxel_sizes, occ_batch, active_stream);
  C10_CUDA_CHECK(cudaStreamSynchronize(active_stream));
}

EsdfTextureBank::~EsdfTextureBank() {
  std::lock_guard<std::mutex> lock(mutex_);
  c10::cuda::OptionalCUDAGuard guard(c10::Device(c10::kCUDA, device_index_));
  if (copy_stream_ != nullptr) {
    cudaStreamSynchronize(copy_stream_);
  }
  staging_sources_.clear();
  staging_slot_.reset();
  active_slot_.reset();
  if (source_ready_event_ != nullptr) {
    cudaEventDestroy(source_ready_event_);
    source_ready_event_ = nullptr;
  }
  if (reload_done_event_ != nullptr) {
    cudaEventDestroy(reload_done_event_);
    reload_done_event_ = nullptr;
  }
  if (copy_stream_ != nullptr) {
    cudaStreamDestroy(copy_stream_);
    copy_stream_ = nullptr;
  }
}

std::unique_ptr<TexturePoolSlot> EsdfTextureBank::BuildSlot(
    const torch::Tensor& esdf_batch, const torch::Tensor& origins,
    const torch::Tensor& voxel_sizes,
    const c10::optional<torch::Tensor>& occ_batch, cudaStream_t stream) {
  TORCH_CHECK(esdf_batch.dim() == 4,
              "esdf_batch must have shape (P, Nx, Ny, Nz)");
  TORCH_CHECK(esdf_batch.scalar_type() == torch::kFloat32,
              "esdf_batch must have dtype float32");
  const int64_t pool_size = esdf_batch.size(0);
  const int64_t nx = esdf_batch.size(1);
  const int64_t ny = esdf_batch.size(2);
  const int64_t nz = esdf_batch.size(3);
  TORCH_CHECK(pool_size > 0 && nx > 0 && ny > 0 && nz > 0,
              "esdf_batch dimensions must be positive");

  const auto origins_cpu =
      origins.to(torch::kCPU, torch::kFloat32).contiguous();
  const auto voxels_cpu =
      voxel_sizes.to(torch::kCPU, torch::kFloat32).contiguous();
  TORCH_CHECK(origins_cpu.dim() == 2 && origins_cpu.size(0) == pool_size &&
                  origins_cpu.size(1) == 3,
              "origins must have shape (P, 3)");
  TORCH_CHECK(voxels_cpu.dim() == 1 && voxels_cpu.size(0) == pool_size,
              "voxel_sizes must have shape (P,)");

  const auto esdf_contig = esdf_batch.contiguous();
  const cudaMemcpyKind esdf_kind =
      esdf_contig.is_cuda() ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  if (esdf_contig.is_cuda()) {
    TORCH_CHECK(esdf_contig.device().index() == device_index_,
                "esdf_batch CUDA device must match EsdfTextureBank device");
  }

  const bool has_occ = occ_batch.has_value() && occ_batch->defined();
  torch::Tensor occ_contig;
  cudaMemcpyKind occ_kind = cudaMemcpyHostToDevice;
  if (has_occ) {
    TORCH_CHECK(
        occ_batch->dim() == 4 && occ_batch->sizes() == esdf_batch.sizes(),
        "occ_batch must match esdf_batch shape (P, Nx, Ny, Nz)");
    TORCH_CHECK(occ_batch->scalar_type() == torch::kUInt8 ||
                    occ_batch->scalar_type() == torch::kInt8,
                "occ_batch must have dtype uint8 or int8");
    occ_contig = occ_batch->to(torch::kUInt8).contiguous();
    if (occ_contig.is_cuda()) {
      TORCH_CHECK(occ_contig.device().index() == device_index_,
                  "occ_batch CUDA device must match EsdfTextureBank device");
    }
    occ_kind = occ_contig.is_cuda() ? cudaMemcpyDeviceToDevice
                                    : cudaMemcpyHostToDevice;
  }

  auto slot = std::make_unique<TexturePoolSlot>();
  slot->device_index = device_index_;
  slot->pool_size = static_cast<int>(pool_size);
  slot->esdf_arrays.reserve(pool_size);
  slot->render_textures.reserve(pool_size);
  slot->query_textures.reserve(pool_size);
  if (has_occ) {
    slot->occ_arrays.reserve(pool_size);
    slot->occ_textures.reserve(pool_size);
  }

  const cudaExtent extent = make_cudaExtent(static_cast<std::size_t>(nz),
                                            static_cast<std::size_t>(ny),
                                            static_cast<std::size_t>(nx));
  const cudaChannelFormatDesc float_desc = cudaCreateChannelDesc<float>();
  const cudaChannelFormatDesc u8_desc = cudaCreateChannelDesc<std::uint8_t>();

  std::vector<DeviceGridMeta> host_metas(pool_size);
  const float* origins_ptr = origins_cpu.data_ptr<float>();
  const float* voxels_ptr = voxels_cpu.data_ptr<float>();
  const int64_t map_elems = nx * ny * nz;

  for (int64_t p = 0; p < pool_size; ++p) {
    const float voxel = voxels_ptr[p];
    TORCH_CHECK(std::isfinite(voxel) && voxel > 0.0f,
                "voxel_size must be finite and positive");

    cudaArray_t raw_esdf_arr = nullptr;
    C10_CUDA_CHECK(cudaMalloc3DArray(&raw_esdf_arr, &float_desc, extent));
    CudaArray3D esdf_arr(raw_esdf_arr);

    cudaMemcpy3DParms copy_params{};
    copy_params.srcPtr = make_cudaPitchedPtr(
        const_cast<float*>(esdf_contig.data_ptr<float>() + p * map_elems),
        static_cast<std::size_t>(nz) * sizeof(float),
        static_cast<std::size_t>(nz), static_cast<std::size_t>(ny));
    copy_params.dstArray = esdf_arr.get();
    copy_params.extent = extent;
    copy_params.kind = esdf_kind;
    C10_CUDA_CHECK(cudaMemcpy3DAsync(&copy_params, stream));

    CudaTextureObj render_tex =
        CreateTexture3D(esdf_arr.get(), cudaFilterModeLinear);
    CudaTextureObj query_tex =
        CreateTexture3D(esdf_arr.get(), cudaFilterModePoint);

    DeviceGridMeta meta{};
    meta.render_tex = render_tex.get();
    meta.query_tex = query_tex.get();
    meta.occ_tex = 0;
    meta.origin = make_float3(origins_ptr[3 * p + 0], origins_ptr[3 * p + 1],
                              origins_ptr[3 * p + 2]);
    meta.voxel_size = voxel;
    meta.inv_voxel_size = 1.0f / voxel;
    meta.xy_tile_step_cap =
        kTileHalfScale * static_cast<float>(std::min(nx, ny)) * voxel;
    meta.shape = make_int3(static_cast<int>(nx), static_cast<int>(ny),
                           static_cast<int>(nz));

    slot->vram_bytes += map_elems * static_cast<int64_t>(sizeof(float));
    slot->esdf_arrays.push_back(std::move(esdf_arr));
    slot->render_textures.push_back(std::move(render_tex));
    slot->query_textures.push_back(std::move(query_tex));

    if (has_occ) {
      cudaArray_t raw_occ_arr = nullptr;
      C10_CUDA_CHECK(cudaMalloc3DArray(&raw_occ_arr, &u8_desc, extent));
      CudaArray3D occ_arr(raw_occ_arr);

      cudaMemcpy3DParms occ_copy{};
      occ_copy.srcPtr = make_cudaPitchedPtr(
          const_cast<std::uint8_t*>(occ_contig.data_ptr<std::uint8_t>() +
                                    p * map_elems),
          static_cast<std::size_t>(nz) * sizeof(std::uint8_t),
          static_cast<std::size_t>(nz), static_cast<std::size_t>(ny));
      occ_copy.dstArray = occ_arr.get();
      occ_copy.extent = extent;
      occ_copy.kind = occ_kind;
      C10_CUDA_CHECK(cudaMemcpy3DAsync(&occ_copy, stream));

      CudaTextureObj occ_tex =
          CreateTexture3D(occ_arr.get(), cudaFilterModePoint);
      meta.occ_tex = occ_tex.get();
      slot->vram_bytes +=
          map_elems * static_cast<int64_t>(sizeof(std::uint8_t));
      slot->occ_arrays.push_back(std::move(occ_arr));
      slot->occ_textures.push_back(std::move(occ_tex));
    }

    host_metas[p] = meta;
  }

  const std::size_t meta_bytes =
      static_cast<std::size_t>(pool_size) * sizeof(DeviceGridMeta);
  C10_CUDA_CHECK(cudaMalloc(&slot->device_metas, meta_bytes));
  C10_CUDA_CHECK(cudaMemcpyAsync(slot->device_metas, host_metas.data(),
                                 meta_bytes, cudaMemcpyHostToDevice, stream));
  slot->vram_bytes += static_cast<int64_t>(meta_bytes);
  return slot;
}

void EsdfTextureBank::BeginAsyncReload(
    const torch::Tensor& esdf_batch, const torch::Tensor& origins,
    const torch::Tensor& voxel_sizes,
    const c10::optional<torch::Tensor>& occ_batch) {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(
      staging_slot_ == nullptr,
      "An async reload is already in flight; call commit_reload() first");
  c10::cuda::CUDAGuard device_guard(device_index_);

  const torch::Tensor esdf_src = esdf_batch.contiguous();
  c10::optional<torch::Tensor> occ_src;
  const bool has_occ = occ_batch.has_value() && occ_batch->defined();
  if (has_occ) {
    occ_src = occ_batch->to(torch::kUInt8).contiguous();
  }

  const bool has_cuda_src =
      esdf_src.is_cuda() || (occ_src.has_value() && occ_src->is_cuda());
  if (has_cuda_src) {
    const cudaStream_t compute_stream = at::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaEventRecord(source_ready_event_, compute_stream));
    C10_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, source_ready_event_, 0));
  }

  staging_sources_.clear();
  staging_sources_.push_back(esdf_src);
  if (occ_src.has_value()) {
    staging_sources_.push_back(*occ_src);
  }

  staging_slot_ =
      BuildSlot(esdf_src, origins, voxel_sizes, occ_src, copy_stream_);
  C10_CUDA_CHECK(cudaEventRecord(reload_done_event_, copy_stream_));

  const bool needs_host_sync =
      (!esdf_src.is_cuda() && !esdf_src.is_pinned()) ||
      (occ_src.has_value() && !occ_src->is_cuda() && !occ_src->is_pinned());
  if (needs_host_sync) {
    C10_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    staging_sources_.clear();
  }
}

void EsdfTextureBank::CommitReload() {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(staging_slot_ != nullptr,
              "No async reload in flight; call begin_async_reload() first");
  c10::cuda::CUDAGuard device_guard(device_index_);
  const cudaStream_t compute_stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, reload_done_event_, 0));
  C10_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
  active_slot_ = std::move(staging_slot_);
  staging_slot_.reset();
  staging_sources_.clear();
}

int64_t EsdfTextureBank::PoolSize() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return active_slot_ ? active_slot_->pool_size : 0;
}

int64_t EsdfTextureBank::VramBytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  int64_t total = active_slot_ ? active_slot_->vram_bytes : 0;
  if (staging_slot_) {
    total += staging_slot_->vram_bytes;
  }
  return total;
}

const DeviceGridMeta* EsdfTextureBank::ActiveDeviceMetas() const noexcept {
  return active_slot_ ? active_slot_->device_metas : nullptr;
}

int EsdfTextureBank::ActivePoolSize() const noexcept {
  return active_slot_ ? active_slot_->pool_size : 0;
}

const EsdfTextureBank& BankFromHandle(int64_t handle) {
  TORCH_CHECK(handle != 0, "Invalid null EsdfTextureBank handle");
  const auto* bank = reinterpret_cast<const EsdfTextureBank*>(handle);
  TORCH_CHECK(
      bank->ActiveDeviceMetas() != nullptr && bank->ActivePoolSize() > 0,
      "EsdfTextureBank has no active texture pool");
  return *bank;
}

}  // namespace diffvis::cuda
