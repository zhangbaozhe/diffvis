#include <torch/library.h>
#include <torch/types.h>

#include <string>

#ifndef DIFFVIS_CUDA_ARCH_STR
#define DIFFVIS_CUDA_ARCH_STR "unknown"
#endif

#ifndef DIFFVIS_CUDA_VERSION_STR
#define DIFFVIS_CUDA_VERSION_STR "unknown"
#endif

namespace diffvis::cuda {

torch::Tensor SmokeAddOneCuda(const torch::Tensor& input);

namespace {

torch::Tensor SmokeAddOneMeta(const torch::Tensor& input) {
  return torch::empty_like(input);
}

std::string BuildInfo() {
  return std::string("cuda=") + DIFFVIS_CUDA_VERSION_STR +
         ",arch=" + DIFFVIS_CUDA_ARCH_STR;
}

}  // namespace

}  // namespace diffvis::cuda

TORCH_LIBRARY(diffvis_cuda, module) {
  module.def("build_info() -> str");
  module.def("smoke_add_one(Tensor input) -> Tensor");
  module.impl("build_info", &diffvis::cuda::BuildInfo);
}

TORCH_LIBRARY_IMPL(diffvis_cuda, CUDA, module) {
  module.impl("smoke_add_one", &diffvis::cuda::SmokeAddOneCuda);
}

TORCH_LIBRARY_IMPL(diffvis_cuda, Meta, module) {
  module.impl("smoke_add_one", &diffvis::cuda::SmokeAddOneMeta);
}
