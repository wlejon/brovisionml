#include "face_graph.h"

#include "brotensor/ops.h"
#include "brotensor/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace brovisionml::face {

namespace {

std::vector<int> readIntArray(const brotensor::json::Value& v) {
    std::vector<int> out;
    if (!v.is_array()) return out;
    out.reserve(v.as_array().size());
    for (const auto& e : v.as_array()) out.push_back(static_cast<int>(e.as_number()));
    return out;
}

brotensor::Tensor loadTensor2D(const brotensor::safetensors::File& st, const std::string& key,
                               int rows, int cols) {
    const auto& tv = st.get(key);
    if (tv.dtype != brotensor::safetensors::Dtype::F32)
        throw std::runtime_error("face_graph: expected F32 tensor for " + key);
    const std::int64_t n = tv.numel();
    if (n < 0 || n > std::numeric_limits<int>::max()) {
        throw std::runtime_error("face_graph: invalid element count for " + key);
    }
    if (rows <= 0) rows = static_cast<int>(n);
    if (cols <= 0) cols = 1;
    if (rows < 0 || cols < 0 ||
        static_cast<std::int64_t>(rows) * static_cast<std::int64_t>(cols) != n) {
        throw std::runtime_error("face_graph: tensor shape mismatch for " + key);
    }
    brotensor::DeviceScope cpuScope(brotensor::Device::CPU);
    return brotensor::Tensor::from_host(reinterpret_cast<const float*>(tv.data), rows, cols);
}

std::vector<float> loadHostFloats(const brotensor::safetensors::File& st, const std::string& key) {
    const auto& tv = st.get(key);
    if (tv.dtype != brotensor::safetensors::Dtype::F32)
        throw std::runtime_error("face_graph: expected F32 tensor for " + key);
    const auto* p = reinterpret_cast<const float*>(tv.data);
    return std::vector<float>(p, p + static_cast<size_t>(tv.numel()));
}

BlendshapeMixer::Linear loadLinear(const brotensor::safetensors::File& st,
                                   const std::string& wKey, const std::string& bKey) {
    BlendshapeMixer::Linear lin;
    const auto& tv = st.get(wKey);
    if (tv.shape.size() != 2) throw std::runtime_error("face_graph: expected 2D weight for " + wKey);
    lin.out_dim = static_cast<int>(tv.shape[0]);
    lin.in_dim = static_cast<int>(tv.shape[1]);
    lin.w = loadHostFloats(st, wKey);
    lin.b = loadHostFloats(st, bKey);
    return lin;
}

void computeSamePad(int in_sz, int k, int s, int& pad_before, int& pad_after) {
    int out_sz = (in_sz + s - 1) / s;
    int need = std::max(0, (out_sz - 1) * s + k - in_sz);
    pad_before = need / 2;
    pad_after = need - pad_before;
}

// Convert NCHW (1, C*H*W) host floats to NHWC (H*W*C) order.
std::vector<float> nchwToNhwcHost(const brotensor::Tensor& t, int C, int H, int W) {
    std::vector<float> nchw(static_cast<size_t>(C) * H * W);
    t.copy_to_host(nchw.data());
    std::vector<float> nhwc(nchw.size());
    const size_t hw = static_cast<size_t>(H) * W;
    for (int c = 0; c < C; ++c) {
        const float* src = nchw.data() + static_cast<size_t>(c) * hw;
        for (size_t i = 0; i < hw; ++i) {
            nhwc[i * C + c] = src[i];
        }
    }
    return nhwc;
}

} // namespace

void CnnGraph::load(const brotensor::json::Value& j, const brotensor::safetensors::File& st) {
    input_id = static_cast<int>(j.at("input").as_number());
    auto in_shp = readIntArray(j.at("input_shape"));
    if (in_shp.size() == 4) {
        in_h = in_shp[1];
        in_w = in_shp[2];
        in_c = in_shp[3];
    }
    output_ids = readIntArray(j.at("outputs"));
    output_shapes.clear();
    for (const auto& s : j.at("output_shapes").as_array()) {
        output_shapes.push_back(readIntArray(s));
    }

    ops.clear();
    const auto& jops = j.at("ops").as_array();
    ops.reserve(jops.size());
    for (const auto& jo : jops) {
        CnnOp op;
        const std::string& kind = jo.at("op").as_string();
        op.in0 = static_cast<int>(jo.at("in").as_number());
        op.out = static_cast<int>(jo.at("out").as_number());
        op.in_shape = readIntArray(jo.at("in_shape"));
        op.out_shape = readIntArray(jo.at("out_shape"));

        if (kind == "CONV_2D") {
            op.kind = CnnOpKind::Conv2D;
            op.pad_same = (jo.at("pad").as_string() == "SAME");
            op.stride_h = static_cast<int>(jo.at("stride_h").as_number());
            op.stride_w = static_cast<int>(jo.at("stride_w").as_number());
            op.kh = static_cast<int>(jo.at("kh").as_number());
            op.kw = static_cast<int>(jo.at("kw").as_number());
            op.c_in = static_cast<int>(jo.at("c_in").as_number());
            op.c_out = static_cast<int>(jo.at("c_out").as_number());
            op.fuse_relu = (jo.at("act").as_string() == "RELU");
            if (op.c_in <= 0 || op.c_out <= 0 || op.kh <= 0 || op.kw <= 0) {
                throw std::runtime_error("face_graph: invalid CONV_2D dimensions");
            }
            const std::int64_t w_cols = static_cast<std::int64_t>(op.c_in) * op.kh * op.kw;
            if (w_cols > std::numeric_limits<int>::max()) {
                throw std::runtime_error("face_graph: CONV_2D weight dimensions overflow");
            }
            op.weight = loadTensor2D(st, jo.at("w").as_string(), op.c_out, static_cast<int>(w_cols));
            if (jo.contains("b")) {
                op.bias = loadTensor2D(st, jo.at("b").as_string(), op.c_out, 1);
                op.has_bias = true;
            }
        } else if (kind == "DEPTHWISE_CONV_2D") {
            op.kind = CnnOpKind::DepthwiseConv2D;
            op.pad_same = (jo.at("pad").as_string() == "SAME");
            op.stride_h = static_cast<int>(jo.at("stride_h").as_number());
            op.stride_w = static_cast<int>(jo.at("stride_w").as_number());
            op.kh = static_cast<int>(jo.at("kh").as_number());
            op.kw = static_cast<int>(jo.at("kw").as_number());
            op.c_in = static_cast<int>(jo.at("c").as_number());
            op.c_out = op.c_in;
            op.fuse_relu = (jo.at("act").as_string() == "RELU");
            if (op.c_out <= 0 || op.kh <= 0 || op.kw <= 0) {
                throw std::runtime_error("face_graph: invalid DEPTHWISE_CONV_2D dimensions");
            }
            const std::int64_t w_cols = static_cast<std::int64_t>(op.kh) * op.kw;
            if (w_cols > std::numeric_limits<int>::max()) {
                throw std::runtime_error("face_graph: DEPTHWISE_CONV_2D weight dimensions overflow");
            }
            op.weight = loadTensor2D(st, jo.at("w").as_string(), op.c_out, static_cast<int>(w_cols));
            if (jo.contains("b")) {
                op.bias = loadTensor2D(st, jo.at("b").as_string(), op.c_out, 1);
                op.has_bias = true;
            }
        } else if (kind == "PRELU") {
            op.kind = CnnOpKind::PReLU;
            int c = op.in_shape.size() == 4 ? op.in_shape[3] : 1;
            op.c_in = op.c_out = c;
            op.weight = loadTensor2D(st, jo.at("alpha").as_string(), c, 1);
        } else if (kind == "RELU") {
            op.kind = CnnOpKind::ReLU;
        } else if (kind == "ADD") {
            op.kind = CnnOpKind::Add;
            op.in1 = static_cast<int>(jo.at("in2").as_number());
        } else if (kind == "MAX_POOL_2D") {
            op.kind = CnnOpKind::MaxPool2D;
            op.pad_same = (jo.at("pad").as_string() == "SAME");
            op.kh = static_cast<int>(jo.at("kh").as_number());
            op.kw = static_cast<int>(jo.at("kw").as_number());
            op.stride_h = static_cast<int>(jo.at("stride_h").as_number());
            op.stride_w = static_cast<int>(jo.at("stride_w").as_number());
        } else if (kind == "PAD") {
            op.kind = CnnOpKind::PadChannel;
            const auto& p = jo.at("paddings").as_array();
            if (p.size() < 4 || !p[3].is_array() || p[3].as_array().size() < 2) {
                throw std::runtime_error("face_graph: malformed PAD paddings array");
            }
            op.pad_c_right = static_cast<int>(p[3].as_array()[1].as_number());
        } else if (kind == "LOGISTIC") {
            op.kind = CnnOpKind::Logistic;
        } else if (kind == "RESHAPE") {
            op.kind = CnnOpKind::Reshape;
        } else if (kind == "CONCATENATION") {
            op.kind = CnnOpKind::Concat;
            op.inputs = readIntArray(jo.at("inputs"));
            op.concat_axis = static_cast<int>(jo.at("axis").as_number());
        } else {
            throw std::runtime_error("face_graph: unsupported op " + kind);
        }
        ops.push_back(std::move(op));
    }
}

void CnnGraph::to(brotensor::Device dev) {
    for (auto& op : ops) {
        if (op.weight.size() > 0) op.weight = op.weight.to(dev);
        if (op.has_bias && op.bias.size() > 0) op.bias = op.bias.to(dev);
    }
}

std::vector<std::vector<float>> CnnGraph::run(const brotensor::Tensor& input_nchw,
                                              brotensor::Device dev) const {
    brotensor::DeviceScope scope(dev);
    std::unordered_map<int, brotensor::Tensor> nchw_vals;
    std::unordered_map<int, std::vector<float>> host_vals;
    nchw_vals.emplace(input_id, input_nchw.clone());

    for (const auto& op : ops) {
        switch (op.kind) {
        case CnnOpKind::Conv2D:
        case CnnOpKind::DepthwiseConv2D: {
            const brotensor::Tensor& x0 = nchw_vals.at(op.in0);
            int H = op.in_shape[1], W = op.in_shape[2], C = op.in_shape[3];
            int pt = 0, pb = 0, pl = 0, pr = 0;
            if (op.pad_same) {
                computeSamePad(H, op.kh, op.stride_h, pt, pb);
                computeSamePad(W, op.kw, op.stride_w, pl, pr);
            }
            const brotensor::Tensor* xPtr = &x0;
            brotensor::Tensor xPad;
            int pad_h = pt, pad_w = pl;
            if (pt != pb || pl != pr) {
                brotensor::pad2d_forward(x0, 1, C, H, W, pt, pb, pl, pr, /*mode=zero*/ 0, xPad);
                xPtr = &xPad;
                H += pt + pb;
                W += pl + pr;
                pad_h = 0;
                pad_w = 0;
            }
            int groups = (op.kind == CnnOpKind::DepthwiseConv2D) ? op.c_in : 1;
            brotensor::Tensor y;
            brotensor::conv2d_forward(*xPtr, op.weight, op.has_bias ? &op.bias : nullptr,
                                      1, op.c_in, H, W, op.c_out, op.kh, op.kw,
                                      op.stride_h, op.stride_w, pad_h, pad_w,
                                      1, 1, groups, y);
            if (op.fuse_relu) brotensor::relu_forward(y, y);
            nchw_vals[op.out] = std::move(y);
            break;
        }
        case CnnOpKind::ReLU: {
            brotensor::Tensor y;
            brotensor::relu_forward(nchw_vals.at(op.in0), y);
            nchw_vals[op.out] = std::move(y);
            break;
        }
        case CnnOpKind::PReLU: {
            const brotensor::Tensor& x = nchw_vals.at(op.in0);
            int H = op.in_shape[1], W = op.in_shape[2], C = op.in_shape[3];
            brotensor::Tensor pos, neg, scaled;
            brotensor::relu_forward(x, pos);
            neg = x.clone();
            brotensor::scale_inplace(neg, -1.0f);
            brotensor::relu_forward(neg, neg);
            // 1x1 depthwise conv scales each channel c by alpha[c] on GPU or CPU.
            brotensor::conv2d_forward(neg, op.weight, nullptr, 1, C, H, W, C, 1, 1, 1, 1, 0, 0, 1, 1, C, scaled);
            brotensor::axpby_inplace(pos, scaled, 1.0f, -1.0f);
            nchw_vals[op.out] = std::move(pos);
            break;
        }
        case CnnOpKind::Add: {
            brotensor::Tensor y = nchw_vals.at(op.in0).clone();
            brotensor::add_inplace(y, nchw_vals.at(op.in1));
            nchw_vals[op.out] = std::move(y);
            break;
        }
        case CnnOpKind::MaxPool2D: {
            const brotensor::Tensor& x0 = nchw_vals.at(op.in0);
            int H = op.in_shape[1], W = op.in_shape[2], C = op.in_shape[3];
            int pt = 0, pb = 0, pl = 0, pr = 0;
            if (op.pad_same) {
                computeSamePad(H, op.kh, op.stride_h, pt, pb);
                computeSamePad(W, op.kw, op.stride_w, pl, pr);
            }
            const brotensor::Tensor* xPtr = &x0;
            brotensor::Tensor xPad;
            int pad_h = pt, pad_w = pl;
            if (pt != pb || pl != pr) {
                brotensor::pad2d_forward(x0, 1, C, H, W, pt, pb, pl, pr, 0, xPad);
                xPtr = &xPad;
                H += pt + pb;
                W += pl + pr;
                pad_h = 0;
                pad_w = 0;
            }
            brotensor::Tensor y, idx;
            brotensor::max_pool2d_forward(*xPtr, 1, C, H, W, op.kh, op.kw,
                                          op.stride_h, op.stride_w, pad_h, pad_w, y, idx);
            nchw_vals[op.out] = std::move(y);
            break;
        }
        case CnnOpKind::PadChannel: {
            const brotensor::Tensor& x = nchw_vals.at(op.in0);
            int H = op.in_shape[1], W = op.in_shape[2], C = op.in_shape[3];
            brotensor::Tensor z = brotensor::Tensor::zeros(1, op.pad_c_right * H * W);
            brotensor::Tensor y;
            std::vector<const brotensor::Tensor*> parts = {&x, &z};
            std::vector<int> cs = {C, op.pad_c_right};
            brotensor::concat_nchw_channels(parts, 1, H, W, cs, y);
            nchw_vals[op.out] = std::move(y);
            break;
        }
        case CnnOpKind::Logistic: {
            brotensor::Tensor y;
            brotensor::sigmoid_forward(nchw_vals.at(op.in0), y);
            nchw_vals[op.out] = std::move(y);
            break;
        }
        case CnnOpKind::Reshape: {
            // Terminal head reshape from 4D NCHW -> flat NHWC host order.
            auto itN = nchw_vals.find(op.in0);
            if (itN != nchw_vals.end() && op.in_shape.size() == 4) {
                host_vals[op.out] = nchwToNhwcHost(itN->second, op.in_shape[3], op.in_shape[1], op.in_shape[2]);
            } else if (auto itH = host_vals.find(op.in0); itH != host_vals.end()) {
                host_vals[op.out] = itH->second;
            }
            break;
        }
        case CnnOpKind::Concat: {
            // Terminal anchor head concat along axis 1: [1, 512, K] + [1, 384, K] -> [1, 896, K].
            std::vector<float> cat;
            for (int id : op.inputs) {
                const auto& part = host_vals.at(id);
                cat.insert(cat.end(), part.begin(), part.end());
            }
            host_vals[op.out] = std::move(cat);
            break;
        }
        }
    }

    std::vector<std::vector<float>> outputs;
    outputs.reserve(output_ids.size());
    for (size_t i = 0; i < output_ids.size(); ++i) {
        int id = output_ids[i];
        if (auto itH = host_vals.find(id); itH != host_vals.end()) {
            outputs.push_back(itH->second);
        } else {
            const auto& t = nchw_vals.at(id);
            const auto& shp = output_shapes[i];
            if (shp.size() == 4) {
                outputs.push_back(nchwToNhwcHost(t, shp[3], shp[1], shp[2]));
            } else {
                std::vector<float> v(t.size());
                t.copy_to_host(v.data());
                outputs.push_back(std::move(v));
            }
        }
    }
    return outputs;
}

// ---------------------------------------------------------------------------
// Blendshape 4-block MLP-Mixer (runs on host in < 0.2 ms)
// ---------------------------------------------------------------------------

namespace {

void linearForward(const float* x, int rows, const BlendshapeMixer::Linear& lin,
                   bool relu, std::vector<float>& y) {
    const int O = lin.out_dim;
    const int I = lin.in_dim;
    y.resize(static_cast<size_t>(rows) * O);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * I;
        float* yr = y.data() + static_cast<size_t>(r) * O;
        for (int o = 0; o < O; ++o) {
            const float* wo = lin.w.data() + static_cast<size_t>(o) * I;
            float acc = lin.b[o];
            for (int i = 0; i < I; ++i) acc += xr[i] * wo[i];
            yr[o] = (relu && acc < 0.0f) ? 0.0f : acc;
        }
    }
}

void layerNormRows(const std::vector<float>& x, int rows, int dim,
                   const std::vector<float>& g, float eps, std::vector<float>& out) {
    out.resize(x.size());
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + static_cast<size_t>(r) * dim;
        float* yr = out.data() + static_cast<size_t>(r) * dim;
        float mean = 0.0f;
        for (int d = 0; d < dim; ++d) mean += xr[d];
        mean /= static_cast<float>(dim);
        float var = 0.0f;
        for (int d = 0; d < dim; ++d) {
            float diff = xr[d] - mean;
            var += diff * diff;
        }
        var /= static_cast<float>(dim);
        float inv = 1.0f / std::sqrt(var + eps);
        for (int d = 0; d < dim; ++d) yr[d] = (xr[d] - mean) * inv * g[d];
    }
}

void transpose2D(const std::vector<float>& src, int rows, int cols, std::vector<float>& dst) {
    dst.resize(src.size());
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            dst[static_cast<size_t>(c) * rows + r] = src[static_cast<size_t>(r) * cols + c];
}

} // namespace

void BlendshapeMixer::load(const brotensor::json::Value& j, const brotensor::safetensors::File& st) {
    input_scale = static_cast<float>(j.at("input_scale").as_number());
    ln_eps = static_cast<float>(j.at("ln_eps").as_number());
    subset_indices = readIntArray(j.at("subset_indices"));
    names.clear();
    for (const auto& s : j.at("names").as_array()) names.push_back(s.as_string());

    stem0 = loadLinear(st, "bs.stem0.w", "bs.stem0.b");
    stem1 = loadLinear(st, "bs.stem1.w", "bs.stem1.b");
    cls_token = loadHostFloats(st, "bs.cls_token");
    for (int b = 0; b < 4; ++b) {
        std::string p = "bs.b" + std::to_string(b) + ".";
        blocks[b].ln1_g = loadHostFloats(st, p + "ln1.g");
        blocks[b].tok1 = loadLinear(st, p + "tok1.w", p + "tok1.b");
        blocks[b].tok2 = loadLinear(st, p + "tok2.w", p + "tok2.b");
        blocks[b].ln2_g = loadHostFloats(st, p + "ln2.g");
        blocks[b].ch1 = loadLinear(st, p + "ch1.w", p + "ch1.b");
        blocks[b].ch2 = loadLinear(st, p + "ch2.w", p + "ch2.b");
    }
    head = loadLinear(st, "bs.head.w", "bs.head.b");
}

std::array<float, 52> BlendshapeMixer::predict(const std::vector<float>& landmarks_xyz,
                                               int img_w, int img_h) const {
    std::array<float, 52> probs{};
    const int N = static_cast<int>(subset_indices.size());
    if (N != 146 || landmarks_xyz.size() < 478 * 3) return probs;

    // Gather 146 pixel-space 2D landmarks [146, 2]
    std::vector<float> pts(static_cast<size_t>(N) * 2);
    float mx = 0.0f, my = 0.0f;
    for (int i = 0; i < N; ++i) {
        int idx = subset_indices[i];
        float px = landmarks_xyz[static_cast<size_t>(idx) * 3 + 0] * static_cast<float>(img_w);
        float py = landmarks_xyz[static_cast<size_t>(idx) * 3 + 1] * static_cast<float>(img_h);
        pts[static_cast<size_t>(i) * 2 + 0] = px;
        pts[static_cast<size_t>(i) * 2 + 1] = py;
        mx += px;
        my += py;
    }
    mx /= static_cast<float>(N);
    my /= static_cast<float>(N);

    float mean_norm = 0.0f;
    for (int i = 0; i < N; ++i) {
        float dx = pts[static_cast<size_t>(i) * 2 + 0] - mx;
        float dy = pts[static_cast<size_t>(i) * 2 + 1] - my;
        pts[static_cast<size_t>(i) * 2 + 0] = dx;
        pts[static_cast<size_t>(i) * 2 + 1] = dy;
        mean_norm += std::sqrt(dx * dx + dy * dy);
    }
    mean_norm = std::max(mean_norm / static_cast<float>(N), 1e-6f);
    const float sc = input_scale / mean_norm;

    // Transpose [146, 2] -> [2, 146] scaled
    std::vector<float> xT(2 * static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        xT[i] = pts[static_cast<size_t>(i) * 2 + 0] * sc;
        xT[static_cast<size_t>(N) + i] = pts[static_cast<size_t>(i) * 2 + 1] * sc;
    }

    std::vector<float> h0, h0T, h1;
    linearForward(xT.data(), 2, stem0, false, h0);      // [2, 96]
    transpose2D(h0, 2, 96, h0T);                        // [96, 2]
    linearForward(h0T.data(), 96, stem1, false, h1);    // [96, 64]

    // Prepend CLS token -> [97, 64]
    constexpr int T = 97;
    constexpr int D = 64;
    std::vector<float> x(T * D);
    std::memcpy(x.data(), cls_token.data(), D * sizeof(float));
    std::memcpy(x.data() + D, h1.data(), 96 * D * sizeof(float));

    std::vector<float> ln_out, lnT, mid, proj, projT;
    for (int b = 0; b < 4; ++b) {
        const auto& blk = blocks[b];
        layerNormRows(x, T, D, blk.ln1_g, ln_eps, ln_out);
        transpose2D(ln_out, T, D, lnT);                 // [64, 97]
        linearForward(lnT.data(), D, blk.tok1, true, mid);
        linearForward(mid.data(), D, blk.tok2, false, proj);
        transpose2D(proj, D, T, projT);                 // [97, 64]
        for (size_t i = 0; i < x.size(); ++i) x[i] += projT[i];

        layerNormRows(x, T, D, blk.ln2_g, ln_eps, ln_out);
        linearForward(ln_out.data(), T, blk.ch1, true, mid);
        linearForward(mid.data(), T, blk.ch2, false, proj);
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
    }

    std::vector<float> logits;
    linearForward(x.data(), 1, head, false, logits);    // CLS token [1, 64] -> [1, 52]
    for (int i = 0; i < 52; ++i) {
        probs[i] = 1.0f / (1.0f + std::exp(-logits[i]));
    }
    return probs;
}

} // namespace brovisionml::face
