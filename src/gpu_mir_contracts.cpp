#include "gpu_mir_contracts.h"

namespace brovisionml::detail {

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

}  // namespace brovisionml::detail
