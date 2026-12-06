#include "gpu_mir_contracts.h"

#include <brass/mir/gpu_opt.hpp>
#include <brass/target/spirv/spirv_binary_reader.hpp>
#include <brass/verify/gpu_proof_receipt.hpp>

#include <brotensor/kernel_interop.h>

namespace brovisionml::detail {

namespace {

bool receipt_contract_for_id(
    std::uint32_t kernel_id,
    brass::verify::GpuKernelContract& out,
    std::uint32_t& unroll_bound) {
    // KernelId values from gpu_mir_ops.cpp:
    // 0 = DptPreprocess, 1 = DsineRayReluF32, 2 = DsineRayReluF64,
    // 3 = DsineAngmfF32, 4 = DsineAngmfF64.
    unroll_bound = 2;
    switch (kernel_id) {
        case 0:
            out = dpt_preprocess_contract(false);
            // Allow c in [1, 4] for cached unified verification.
            for (auto& pc : out.param_constraints) {
                if (pc.param_index == 4) {
                    pc.min_val = 1;
                    pc.max_val = 4;
                }
            }
            unroll_bound = 4;
            return true;
        case 1:
        case 2:
            out = dsine_ray_relu_contract();
            return true;
        case 3:
        case 4:
            out = dsine_angmf_contract();
            return true;
        default:
            return false;
    }
}

}  // namespace

brass::verify::GpuKernelContract dsine_ray_relu_contract() {
    brass::verify::GpuKernelContract c;
    c.local_size_x = 256;
    c.buffers = {
        {0, 0, 2, 4, 16, -1, -1, 3},
        {1, 0, 2, 4, 16, -1, -1, 3},
    };
    c.param_constraints = {{2, UINT32_MAX, 1, 0}};
    return c;
}

brass::verify::GpuKernelContract dsine_angmf_contract() {
    brass::verify::GpuKernelContract c;
    c.local_size_x = 256;
    c.buffers = {
        {0, 0, 10, 4, 16, 11, -1, 3},
        {1, 0, 10, 4, 16, 11, -1, 25},
        {2, 0, 10, 4, 16, 11, -1, 50},
        {3, 0, 10, 4, 16, 11, -1, 25},
        {4, 0, 10, 4, 16, 11, -1, 3},
        {5, 0, 10, 4, 16, 11, -1, 3},
    };
    c.param_constraints = {
        {10, UINT32_MAX, 1, 0},
        {11, UINT32_MAX, 1, 0},
    };
    return c;
}

brass::verify::GpuKernelContract dpt_preprocess_contract(bool single_channel) {
    brass::verify::GpuKernelContract c;
    c.local_size_x = 16;
    c.local_size_y = 16;
    c.buffers = {
        {0, 0, 2, 1, 1, 3, 4, 1},
        {1, 0, 5, 4, 16, 6, -1, 3},
    };
    c.param_constraints = {
        {2, UINT32_MAX, 1, 0},
        {3, UINT32_MAX, 1, 0},
        single_channel
            ? brass::verify::GpuParamConstraint{4, UINT32_MAX, 1, 1}
            : brass::verify::GpuParamConstraint{4, UINT32_MAX, 3, 4},
        {5, UINT32_MAX, 1, 0},
        {6, UINT32_MAX, 1, 0},
    };
    return c;
}

brass::verify::GpuKernelContract planar_bicubic_norm_contract() {
    brass::verify::GpuKernelContract c;
    c.local_size_x = 16;
    c.local_size_y = 16;
    c.buffers = {
        {0, 0, 2, 4, 16, 3, -1, 3},
        {1, 0, 4, 4, 16, 5, -1, 3},
    };
    c.param_constraints = {
        {2, UINT32_MAX, 1, 0},
        {3, UINT32_MAX, 1, 0},
        {4, UINT32_MAX, 1, 0},
        {5, UINT32_MAX, 1, 0},
        {6, UINT32_MAX, 0, 1},
    };
    return c;
}

brass::verify::GpuKernelContract planar_area_downscale_contract() {
    brass::verify::GpuKernelContract c;
    c.local_size_x = 16;
    c.local_size_y = 16;
    c.buffers = {
        {0, 0, 2, 4, 16, 3, -1, 3},
        {1, 0, 4, 4, 16, 5, -1, 3},
    };
    c.param_constraints = {
        {2, UINT32_MAX, 1, 0},
        {3, UINT32_MAX, 1, 0},
        {4, UINT32_MAX, 1, 0},
        {5, UINT32_MAX, 1, 0},
    };
    return c;
}

void optimize_vision_mir_with_contract(
    brass::Function& fn,
    brass::Module& mod,
    std::uint32_t kernel_id) {
    brass::verify::GpuKernelContract c;
    std::uint32_t unroll = 2;
    const bool has_c = receipt_contract_for_id(kernel_id, c, unroll);
    (void)unroll;
    brass::GpuOptOptions gopt;
    gopt.opt_level = 1;
    gopt.enable_fma = true;
    gopt.enable_proof_guided_opt = has_c;
    gopt.contract = has_c ? &c : nullptr;
    brass::optimize_gpu_function(fn, mod, gopt);
}

bool load_verified_vision_spv(
    std::uint32_t kernel_id,
    const std::string& sig,
    brass::target::SpirvKernel& out) {
    std::vector<std::uint8_t> blob;
    if (!::brotensor::interop::load_cached_blob("brovisionml_spv", sig.c_str(), blob) ||
        !brass::target::deserialize_spirv_kernel(blob, out) || out.words.empty()) {
        return false;
    }
    brass::verify::GpuKernelContract c;
    std::uint32_t unroll = 2;
    if (!receipt_contract_for_id(kernel_id, c, unroll)) return true;
    std::vector<std::uint8_t> rblob;
    brass::verify::GpuProofReceipt rec;
    return ::brotensor::interop::load_cached_blob("brovisionml_spv_receipt", sig.c_str(), rblob) &&
           brass::verify::deserialize_gpu_proof_receipt(rblob, rec) &&
           brass::verify::verify_gpu_proof_receipt(rec, out.words, c, nullptr, true);
}

void store_verified_vision_spv(
    std::uint32_t kernel_id,
    const std::string& sig,
    const brass::target::SpirvKernel& spv) {
    if (spv.words.empty()) return;
    brass::verify::GpuKernelContract c;
    std::uint32_t unroll = 2;
    if (receipt_contract_for_id(kernel_id, c, unroll)) {
        brass::spirv::Module spv_mod;
        if (brass::spirv::parse_binary(spv.words, spv_mod)) {
            const auto opts = c.to_prover_options(unroll, 4000);
            const auto mem = brass::verify::verify_spirv_memory_safety(spv_mod, opts);
            const auto bar = brass::verify::verify_spirv_barrier_uniformity(spv_mod, opts);
            if (mem.is_safe() && bar.is_uniform()) {
                const auto rec = brass::verify::issue_gpu_proof_receipt(spv.words, c, mem, bar);
                const auto rbytes = brass::verify::serialize_gpu_proof_receipt(rec);
                (void)::brotensor::interop::store_cached_blob(
                    "brovisionml_spv_receipt", sig.c_str(), rbytes.data(), rbytes.size());
            }
        }
    }
    const auto enc = brass::target::serialize_spirv_kernel(spv);
    (void)::brotensor::interop::store_cached_blob("brovisionml_spv", sig.c_str(), enc.data(), enc.size());
}

}  // namespace brovisionml::detail
