// Static SPIR-V verification & memory-safety audit of brovisionml Brass MIR GPU kernels.

#include "gpu_mir_ops.h"
#include "gpu_mir_contracts.h"

#include <brass/target/spirv/spirv_binary_reader.hpp>
#include <brass/target/spirv/spirv_ir.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond) do {                                                    \
    if (!(cond)) {                                                          \
        std::printf("  FAIL  %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        ++g_failures;                                                       \
    }                                                                       \
} while (0)

namespace {

bool run_mem_safety(
    const brass::spirv::Module& mod,
    const std::string& label,
    const brass::verify::GpuProverOptions& opts,
    bool require_exact_safe) {
    brass::verify::GpuMemorySafetyResult mem = brass::verify::verify_spirv_memory_safety(mod, opts);
    brass::verify::BarrierUniformityResult bar = brass::verify::verify_spirv_barrier_uniformity(mod, opts);
    const bool bar_ok = bar.is_uniform();
    const bool bounded_ok =
        !require_exact_safe &&
        mem.status == brass::verify::EquivStatus::Unknown &&
        mem.violations.empty() &&
        mem.global_accesses_proven > 0;
    const bool ok =
        !mem.is_counterexample() &&
        mem.violations.empty() &&
        (mem.is_safe() || bounded_ok) &&
        mem.global_accesses_proven > 0;
    std::printf("    %-28s status=%d global=%u align=%u shared=%u bar_ok=%d diag=\"%s\"\n",
                label.c_str(),
                static_cast<int>(mem.status),
                mem.global_accesses_proven,
                mem.alignments_proven,
                mem.shared_accesses_proven,
                bar_ok ? 1 : 0,
                mem.diagnostic.c_str());
    return ok && bar_ok;
}

} // namespace

int main() {
    const auto shaders = brovisionml::detail::compile_mir_spirv_for_audit();
    const std::size_t n = shaders.size();
    std::printf("Auditing %zu brovisionml Brass MIR SPIR-V kernels...\n", n);
    CHECK(n == 7);

    for (std::size_t i = 0; i < n; ++i) {
        const auto& info = shaders[i];
        CHECK(!info.words.empty());
        if (info.words.empty()) continue;

        const std::string& name = info.name;
        std::printf("  [%zu/%zu] %s (%zu words)\n", i + 1, n, name.c_str(), info.words.size());

        brass::spirv::Module mod;
        std::string parse_err;
        const bool parsed = brass::spirv::parse_binary(
            std::span<const std::uint32_t>(info.words.data(), info.words.size()), mod, &parse_err);
        if (!parsed) std::printf("    parse error: %s\n", parse_err.c_str());
        CHECK(parsed);
        if (!parsed) continue;

        std::string struct_err;
        const bool struct_ok = brass::spirv::verify_spirv_structural(mod, &struct_err);
        if (!struct_ok) std::printf("    structural error: %s\n", struct_err.c_str());
        CHECK(struct_ok);

        const brass::spirv::ComputeShaderAuditReport rep = brass::verify::prove_spirv_shader_safety(mod);
        CHECK(rep.structural_ok);
        CHECK(rep.dominance_ok);
        CHECK(rep.shared_bounds_ok);
        CHECK(rep.barriers_uniform);
        CHECK(rep.div_sqrt_ok);

        if (name == "dsine_ray_relu" || name == "dsine_ray_relu_f64") {
            brass::verify::GpuProverOptions opts =
                brovisionml::detail::dsine_ray_relu_contract().to_prover_options(2, 4000);
            opts.local_size_x = std::max(1u, rep.local_size[0]);
            CHECK(run_mem_safety(mod, name, opts, true));
        } else if (name == "dsine_angmf" || name == "dsine_angmf_f64") {
            brass::verify::GpuProverOptions opts =
                brovisionml::detail::dsine_angmf_contract().to_prover_options(2, 4000);
            opts.local_size_x = std::max(1u, rep.local_size[0]);
            CHECK(run_mem_safety(mod, name, opts, true));
        } else if (name == "dpt_preprocess") {
            auto opts_c1 = brovisionml::detail::dpt_preprocess_contract(true).to_prover_options(4, 4000);
            opts_c1.local_size_x = std::max(1u, rep.local_size[0]);
            opts_c1.local_size_y = std::max(1u, rep.local_size[1]);
            CHECK(run_mem_safety(mod, name + "[c=1]", opts_c1, true));

            auto opts_c34 = brovisionml::detail::dpt_preprocess_contract(false).to_prover_options(4, 4000);
            opts_c34.local_size_x = std::max(1u, rep.local_size[0]);
            opts_c34.local_size_y = std::max(1u, rep.local_size[1]);
            CHECK(run_mem_safety(mod, name + "[c=3..4]", opts_c34, true));
        } else if (name == "planar_bicubic_norm") {
            auto opts = brovisionml::detail::planar_bicubic_norm_contract().to_prover_options(4, 4000);
            opts.local_size_x = std::max(1u, rep.local_size[0]);
            opts.local_size_y = std::max(1u, rep.local_size[1]);
            CHECK(run_mem_safety(mod, name, opts, true));
        } else if (name == "planar_area_downscale") {
            auto opts = brovisionml::detail::planar_area_downscale_contract().to_prover_options(4, 4000);
            opts.local_size_x = std::max(1u, rep.local_size[0]);
            opts.local_size_y = std::max(1u, rep.local_size[1]);
            CHECK(run_mem_safety(mod, name, opts, false));
        } else {
            CHECK(false && "Unexpected brovisionml Vulkan shader");
        }
    }

    if (g_failures != 0) {
        std::printf("FAILED (%d checks)\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
