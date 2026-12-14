#pragma once

#include "brotensor/json.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace brovisionml::face {

enum class CnnOpKind : uint8_t {
    Conv2D,
    DepthwiseConv2D,
    PReLU,
    ReLU,
    Add,
    MaxPool2D,
    PadChannel,
    Logistic,
    Reshape,
    Concat,
};

struct CnnOp {
    CnnOpKind kind = CnnOpKind::ReLU;
    int in0 = -1;
    int in1 = -1;
    std::vector<int> inputs; // for Concat
    int out = -1;

    // Input/output NHWC shapes recorded from TFLite (for NCHW tracking & SAME padding).
    std::vector<int> in_shape;
    std::vector<int> out_shape;

    // Conv / Pool params
    bool pad_same = false;
    int kh = 1, kw = 1;
    int stride_h = 1, stride_w = 1;
    int c_in = 0, c_out = 0;
    bool fuse_relu = false;
    int pad_c_right = 0;
    int concat_axis = 0;

    // Weight tensors (owned, moved with to(Device))
    brotensor::Tensor weight;
    brotensor::Tensor bias;
    bool has_bias = false;
};

struct CnnGraph {
    int input_id = -1;
    int in_h = 0, in_w = 0, in_c = 0;
    std::vector<int> output_ids;
    std::vector<std::vector<int>> output_shapes;
    std::vector<CnnOp> ops;

    void load(const brotensor::json::Value& j, const brotensor::safetensors::File& st);
    void to(brotensor::Device dev);

    /// Execute the NCHW CNN graph on `dev`. `input_nchw` is (1, C*H*W) FP32 on `dev`.
    /// Returns one host FP32 vector per output tensor in NHWC/TFLite element order.
    std::vector<std::vector<float>> run(const brotensor::Tensor& input_nchw,
                                        brotensor::Device dev) const;
};

struct BlendshapeMixer {
    float input_scale = 0.5f;
    float ln_eps = 1e-6f;
    std::vector<int> subset_indices; // 146 indices
    std::vector<std::string> names;  // 52 names

    struct Linear {
        int out_dim = 0, in_dim = 0;
        std::vector<float> w; // [out_dim, in_dim]
        std::vector<float> b; // [out_dim]
    };
    struct Block {
        std::vector<float> ln1_g; // [64]
        Linear tok1;              // [384, 97]
        Linear tok2;              // [97, 384]
        std::vector<float> ln2_g; // [64]
        Linear ch1;               // [256, 64]
        Linear ch2;               // [64, 256]
    };

    Linear stem0; // [96, 146]
    Linear stem1; // [64, 2]
    std::vector<float> cls_token; // [64]
    std::array<Block, 4> blocks;
    Linear head;  // [52, 64]

    void load(const brotensor::json::Value& j, const brotensor::safetensors::File& st);

    /// Predict 52 blendshape scores from 478 normalized (x,y,z) landmarks and image dims.
    std::array<float, 52> predict(const std::vector<float>& landmarks_xyz,
                                  int img_w, int img_h) const;
};

} // namespace brovisionml::face
