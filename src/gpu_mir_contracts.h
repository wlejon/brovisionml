#pragma once

#include <brass/verify/gpu_kernel_prover.hpp>

namespace brovisionml::detail {

brass::verify::GpuKernelContract dsine_ray_relu_contract();
brass::verify::GpuKernelContract dsine_angmf_contract();
brass::verify::GpuKernelContract dpt_preprocess_contract(bool single_channel);

}  // namespace brovisionml::detail
