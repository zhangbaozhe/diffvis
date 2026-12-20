// =============================================================================
// PyTorch TORCH_LIBRARY registration for diffvis_cuda (CUDA + Meta dispatch).
// Autograd formulas are registered in Python via
// torch.library.register_autograd inside src/diffvis/_cuda/_loader.py so
// torch.compile traces both forward and backward cleanly.
// =============================================================================

#include <torch/custom_class.h>
#include <torch/library.h>
#include <torch/types.h>

#include <cstdint>
#include <string>
#include <tuple>

#include "perception/esdf_texture_bank.cuh"

#ifndef DIFFVIS_CUDA_ARCH_STR
#define DIFFVIS_CUDA_ARCH_STR "unknown"
#endif

#ifndef DIFFVIS_CUDA_VERSION_STR
#define DIFFVIS_CUDA_VERSION_STR "unknown"
#endif

namespace diffvis::cuda {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
RenderDepthEsdfTex3DCuda(int64_t bank_handle, const torch::Tensor& cam_pos,
                         const torch::Tensor& cam_rot,
                         const torch::Tensor& esdf_idx,
                         const torch::Tensor& dirs_cam, double near_m,
                         double max_depth_m, int64_t max_steps,
                         double step_scale, double hit_eps, bool mirror_xy,
                         double cone_half_angle, bool secant_refine);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
RenderDepthEsdfTex3DIftFwdCuda(
    int64_t bank_handle, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& esdf_idx,
    const torch::Tensor& dirs_cam, double near_m, double max_depth_m,
    int64_t max_steps, double step_scale, double hit_eps, bool mirror_xy,
    double cone_half_angle, bool secant_refine, double damping_eps);

std::tuple<torch::Tensor, torch::Tensor> RenderDepthEsdfTex3DIftBwdCuda(
    int64_t bank_handle, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& esdf_idx,
    const torch::Tensor& dirs_cam, const torch::Tensor& depth_m,
    const torch::Tensor& hit, const torch::Tensor& grad_depth,
    double damping_eps, bool mirror_xy);

torch::Tensor RenderDepthVolumetricEsdfTex3DFwdCuda(
    int64_t bank_handle, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& esdf_idx,
    const torch::Tensor& dirs_cam, double near_m, double max_depth_m,
    int64_t num_steps, double tau0, double cone_c_px, double jump_sat_m,
    double ray_grad_bound, bool mirror_xy);

std::tuple<torch::Tensor, torch::Tensor> RenderDepthVolumetricEsdfTex3DBwdCuda(
    int64_t bank_handle, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& esdf_idx,
    const torch::Tensor& dirs_cam, const torch::Tensor& grad_depth,
    double near_m, double max_depth_m, int64_t num_steps, double tau0,
    double cone_c_px, double jump_sat_m, double ray_grad_bound, bool mirror_xy);

torch::Tensor EsdfQueryTex3DFwdCuda(int64_t bank_handle,
                                    const torch::Tensor& points_world,
                                    const torch::Tensor& esdf_idx,
                                    bool mirror_xy);

torch::Tensor EsdfQueryTex3DBwdCuda(int64_t bank_handle,
                                    const torch::Tensor& points_world,
                                    const torch::Tensor& esdf_idx,
                                    const torch::Tensor& grad_dist,
                                    bool mirror_xy);

namespace {

std::string BuildInfo() {
  return std::string("cuda=") + DIFFVIS_CUDA_VERSION_STR +
         ",arch=" + DIFFVIS_CUDA_ARCH_STR;
}

std::pair<int64_t, int64_t> DirsHwMeta(const torch::Tensor& dirs_cam) {
  if (dirs_cam.dim() == 4) {
    return {dirs_cam.size(1), dirs_cam.size(2)};
  }
  return {dirs_cam.size(0), dirs_cam.size(1)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
RenderDepthEsdfTex3DMeta(int64_t /*bank_handle*/, const torch::Tensor& cam_pos,
                         const torch::Tensor& /*cam_rot*/,
                         const torch::Tensor& /*esdf_idx*/,
                         const torch::Tensor& dirs_cam, double /*near_m*/,
                         double /*max_depth_m*/, int64_t /*max_steps*/,
                         double /*step_scale*/, double /*hit_eps*/,
                         bool /*mirror_xy*/, double /*cone_half_angle*/,
                         bool /*secant_refine*/) {
  const auto [h, w] = DirsHwMeta(dirs_cam);
  const int64_t b = cam_pos.size(0);
  auto opts = cam_pos.options().dtype(torch::kFloat32);
  return {torch::empty({b, h, w}, opts),
          torch::empty({b, h, w}, opts.dtype(torch::kBool)),
          torch::empty({b, h, w}, opts)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
RenderDepthEsdfTex3DIftFwdMeta(
    int64_t bank_handle, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& esdf_idx,
    const torch::Tensor& dirs_cam, double near_m, double max_depth_m,
    int64_t max_steps, double step_scale, double hit_eps, bool mirror_xy,
    double cone_half_angle, bool secant_refine, double /*damping_eps*/) {
  return RenderDepthEsdfTex3DMeta(bank_handle, cam_pos, cam_rot, esdf_idx,
                                  dirs_cam, near_m, max_depth_m, max_steps,
                                  step_scale, hit_eps, mirror_xy,
                                  cone_half_angle, secant_refine);
}

std::tuple<torch::Tensor, torch::Tensor> RenderDepthEsdfTex3DIftBwdMeta(
    int64_t /*bank_handle*/, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& /*esdf_idx*/,
    const torch::Tensor& /*dirs_cam*/, const torch::Tensor& /*depth_m*/,
    const torch::Tensor& /*hit*/, const torch::Tensor& /*grad_depth*/,
    double /*damping_eps*/, bool /*mirror_xy*/) {
  return {torch::empty_like(cam_pos), torch::empty_like(cam_rot)};
}

torch::Tensor RenderDepthVolumetricEsdfTex3DFwdMeta(
    int64_t /*bank_handle*/, const torch::Tensor& cam_pos,
    const torch::Tensor& /*cam_rot*/, const torch::Tensor& /*esdf_idx*/,
    const torch::Tensor& dirs_cam, double /*near_m*/, double /*max_depth_m*/,
    int64_t /*num_steps*/, double /*tau0*/, double /*cone_c_px*/,
    double /*jump_sat_m*/, double /*ray_grad_bound*/, bool /*mirror_xy*/) {
  const auto [h, w] = DirsHwMeta(dirs_cam);
  return torch::empty({cam_pos.size(0), h, w},
                      cam_pos.options().dtype(torch::kFloat32));
}

std::tuple<torch::Tensor, torch::Tensor> RenderDepthVolumetricEsdfTex3DBwdMeta(
    int64_t /*bank_handle*/, const torch::Tensor& cam_pos,
    const torch::Tensor& cam_rot, const torch::Tensor& /*esdf_idx*/,
    const torch::Tensor& /*dirs_cam*/, const torch::Tensor& /*grad_depth*/,
    double /*near_m*/, double /*max_depth_m*/, int64_t /*num_steps*/,
    double /*tau0*/, double /*cone_c_px*/, double /*jump_sat_m*/,
    double /*ray_grad_bound*/, bool /*mirror_xy*/) {
  return {torch::empty_like(cam_pos), torch::empty_like(cam_rot)};
}

torch::Tensor EsdfQueryTex3DFwdMeta(int64_t /*bank_handle*/,
                                    const torch::Tensor& points_world,
                                    const torch::Tensor& /*esdf_idx*/,
                                    bool /*mirror_xy*/) {
  return torch::empty({points_world.size(0), points_world.size(1)},
                      points_world.options().dtype(torch::kFloat32));
}

torch::Tensor EsdfQueryTex3DBwdMeta(int64_t /*bank_handle*/,
                                    const torch::Tensor& points_world,
                                    const torch::Tensor& /*esdf_idx*/,
                                    const torch::Tensor& /*grad_dist*/,
                                    bool /*mirror_xy*/) {
  return torch::empty_like(points_world);
}

}  // namespace

}  // namespace diffvis::cuda

TORCH_LIBRARY(diffvis_cuda, module) {
  module.class_<diffvis::cuda::EsdfTextureBank>("EsdfTextureBank")
      .def(torch::init<torch::Tensor, torch::Tensor, torch::Tensor,
                       c10::optional<torch::Tensor>>())
      .def("begin_async_reload",
           &diffvis::cuda::EsdfTextureBank::BeginAsyncReload)
      .def("commit_reload", &diffvis::cuda::EsdfTextureBank::CommitReload)
      .def("pool_size", &diffvis::cuda::EsdfTextureBank::PoolSize)
      .def("vram_bytes", &diffvis::cuda::EsdfTextureBank::VramBytes)
      .def("device_index", &diffvis::cuda::EsdfTextureBank::DeviceIndex)
      .def("handle", &diffvis::cuda::EsdfTextureBank::Handle);

  module.def("build_info() -> str");
  module.impl("build_info", &diffvis::cuda::BuildInfo);

  module.def(
      "render_depth_esdf_tex3d(int bank_handle, Tensor cam_pos, "
      "Tensor cam_rot, Tensor esdf_idx, Tensor dirs_cam, float near_m, "
      "float max_depth_m, int max_steps, float step_scale, float hit_eps, "
      "bool mirror_xy, float cone_half_angle, bool secant_refine) "
      "-> (Tensor, Tensor, Tensor)");
  module.def(
      "render_depth_esdf_tex3d_ift_fwd(int bank_handle, Tensor cam_pos, "
      "Tensor cam_rot, Tensor esdf_idx, Tensor dirs_cam, float near_m, "
      "float max_depth_m, int max_steps, float step_scale, float hit_eps, "
      "bool mirror_xy, float cone_half_angle, bool secant_refine, "
      "float damping_eps) -> (Tensor, Tensor, Tensor)");
  module.def(
      "render_depth_esdf_tex3d_ift_bwd(int bank_handle, Tensor cam_pos, "
      "Tensor cam_rot, Tensor esdf_idx, Tensor dirs_cam, Tensor depth_m, "
      "Tensor hit, Tensor grad_depth, float damping_eps, bool mirror_xy) "
      "-> (Tensor, Tensor)");
  module.def(
      "render_depth_volumetric_esdf_tex3d_fwd(int bank_handle, Tensor cam_pos, "
      "Tensor cam_rot, Tensor esdf_idx, Tensor dirs_cam, float near_m, "
      "float max_depth_m, int num_steps, float tau0, float cone_c_px, "
      "float jump_sat_m, float ray_grad_bound, bool mirror_xy) -> Tensor");
  module.def(
      "render_depth_volumetric_esdf_tex3d_bwd(int bank_handle, Tensor cam_pos, "
      "Tensor cam_rot, Tensor esdf_idx, Tensor dirs_cam, Tensor grad_depth, "
      "float near_m, float max_depth_m, int num_steps, float tau0, "
      "float cone_c_px, float jump_sat_m, float ray_grad_bound, "
      "bool mirror_xy) -> (Tensor, Tensor)");
  module.def(
      "esdf_query_tex3d_fwd(int bank_handle, Tensor points_world, "
      "Tensor esdf_idx, bool mirror_xy) -> Tensor");
  module.def(
      "esdf_query_tex3d_bwd(int bank_handle, Tensor points_world, "
      "Tensor esdf_idx, Tensor grad_dist, bool mirror_xy) -> Tensor");
}

TORCH_LIBRARY_IMPL(diffvis_cuda, CUDA, module) {
  module.impl("render_depth_esdf_tex3d",
              &diffvis::cuda::RenderDepthEsdfTex3DCuda);
  module.impl("render_depth_esdf_tex3d_ift_fwd",
              &diffvis::cuda::RenderDepthEsdfTex3DIftFwdCuda);
  module.impl("render_depth_esdf_tex3d_ift_bwd",
              &diffvis::cuda::RenderDepthEsdfTex3DIftBwdCuda);
  module.impl("render_depth_volumetric_esdf_tex3d_fwd",
              &diffvis::cuda::RenderDepthVolumetricEsdfTex3DFwdCuda);
  module.impl("render_depth_volumetric_esdf_tex3d_bwd",
              &diffvis::cuda::RenderDepthVolumetricEsdfTex3DBwdCuda);
  module.impl("esdf_query_tex3d_fwd", &diffvis::cuda::EsdfQueryTex3DFwdCuda);
  module.impl("esdf_query_tex3d_bwd", &diffvis::cuda::EsdfQueryTex3DBwdCuda);
}

TORCH_LIBRARY_IMPL(diffvis_cuda, Meta, module) {
  module.impl("render_depth_esdf_tex3d",
              &diffvis::cuda::RenderDepthEsdfTex3DMeta);
  module.impl("render_depth_esdf_tex3d_ift_fwd",
              &diffvis::cuda::RenderDepthEsdfTex3DIftFwdMeta);
  module.impl("render_depth_esdf_tex3d_ift_bwd",
              &diffvis::cuda::RenderDepthEsdfTex3DIftBwdMeta);
  module.impl("render_depth_volumetric_esdf_tex3d_fwd",
              &diffvis::cuda::RenderDepthVolumetricEsdfTex3DFwdMeta);
  module.impl("render_depth_volumetric_esdf_tex3d_bwd",
              &diffvis::cuda::RenderDepthVolumetricEsdfTex3DBwdMeta);
  module.impl("esdf_query_tex3d_fwd", &diffvis::cuda::EsdfQueryTex3DFwdMeta);
  module.impl("esdf_query_tex3d_bwd", &diffvis::cuda::EsdfQueryTex3DBwdMeta);
}
