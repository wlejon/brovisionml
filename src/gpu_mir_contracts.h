#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/spirv_target.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>
#include <cstdint>
#include <string>

namespace brovisionml::detail {

brass::verify::GpuKernelContract dsine_ray_relu_contract();
brass::verify::GpuKernelContract dsine_angmf_contract();
brass::verify::GpuKernelContract dpt_preprocess_contract(bool single_channel);
brass::verify::GpuKernelContract planar_bicubic_norm_contract();
brass::verify::GpuKernelContract planar_area_downscale_contract();

void optimize_vision_mir_with_contract(
    brass::Function& fn,
    brass::Module& mod,
    std::uint32_t kernel_id);

bool load_verified_vision_spv(
    std::uint32_t kernel_id,
    const std::string& sig,
    brass::target::SpirvKernel& out);

void store_verified_vision_spv(
    std::uint32_t kernel_id,
    const std::string& sig,
    const brass::target::SpirvKernel& spv);

}  // namespace brovisionml::detail
