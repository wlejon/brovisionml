// GPU-resident image preprocessing for brovisionml (Vulkan SPIR-V, CUDA PTX,
// Metal MSL, and CPU fallback).

#include "gpu_image_preprocess.h"
#include "gpu_mir_ops.h"

#include "brovisionml/dpt_preprocess.h"
#include "brovisionml/dsine_preprocess.h"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/gpu_opt.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/msl_target.hpp>
#include <brass/target/ptx_target.hpp>
#include <brass/target/spirv_target.hpp>

#include <broimage/geometric.h>
#include <brotensor/kernel_interop.h>
#include <brotensor/ops.h>
#include <brotensor/ops/concat.h>
#include <brotensor/ops/conv.h>
#include <brotensor/ops/elementwise.h>
#include <brotensor/ops/image.h>
#include <brotensor/ops/resize.h>
#include <brotensor/ops/spatial.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brovisionml {

namespace bt = ::brotensor;

namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("brovisionml gpu_preproc: " + msg);
}

using brass::BasicBlock;
using brass::Builder;
using brass::Function;
// Constant-value pad2d via shift -> zero pad -> unshift (works on all backends).
bt::Tensor pad2d_constant(const bt::Tensor& x, int C, int H, int W,
                          int pt, int pb, int pl, int pr, float val) {
    if (pt == 0 && pb == 0 && pl == 0 && pr == 0) return x.clone();
    bt::Tensor out;
    if (val == 0.0f) {
        bt::pad2d_forward(x, 1, C, H, W, pt, pb, pl, pr, /*zero*/ 0, out);
        return out;
    }
    bt::Tensor shifted = x.clone();
    bt::add_scalar_inplace(shifted, -val);
    bt::pad2d_forward(shifted, 1, C, H, W, pt, pb, pl, pr, /*zero*/ 0, out);
    bt::add_scalar_inplace(out, val);
    return out;
}

bt::Tensor rgb_from_planar4(const bt::Tensor& planar4, int H, int W,
                            bool range_255, bool composite_white, bool bgr) {
    const int hw = H * W;
    const bt::Device dev = planar4.device;
    if (!composite_white && !bgr) {
        bt::Tensor rgb = bt::Tensor::empty_on(dev, 1, 3 * hw, bt::Dtype::FP32);
        bt::copy_d2d(planar4, 0, rgb, 0, 3 * hw);
        return rgb;
    }
    bt::Tensor r = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::Tensor g = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::Tensor b = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::copy_d2d(planar4, 0,      r, 0, hw);
    bt::copy_d2d(planar4, hw,     g, 0, hw);
    bt::copy_d2d(planar4, 2 * hw, b, 0, hw);
    if (composite_white) {
        bt::Tensor a = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
        bt::copy_d2d(planar4, 3 * hw, a, 0, hw);
        if (range_255) bt::scale_inplace(a, 1.0f / 255.0f);
        bt::clamp(a, 0.0f, 1.0f);
        // inv_a = white * (1 - a)
        const float white = range_255 ? 255.0f : 1.0f;
        bt::Tensor bg = a.clone();
        bt::scale_inplace(bg, -white);
        bt::add_scalar_inplace(bg, white);
        bt::mul_inplace(r, a); bt::add_inplace(r, bg);
        bt::mul_inplace(g, a); bt::add_inplace(g, bg);
        bt::mul_inplace(b, a); bt::add_inplace(b, bg);
    }
    bt::Tensor out;
    if (bgr) {
        bt::concat_nchw_channels({&b, &g, &r}, 1, H, W, {1, 1, 1}, out);
    } else {
        bt::concat_nchw_channels({&r, &g, &b}, 1, H, W, {1, 1, 1}, out);
    }
    return out;
}

bt::Tensor reorder_rgb_to_bgr(const bt::Tensor& rgb, int H, int W) {
    const int hw = H * W;
    const bt::Device dev = rgb.device;
    bt::Tensor r = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::Tensor g = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::Tensor b = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::copy_d2d(rgb, 0,      r, 0, hw);
    bt::copy_d2d(rgb, hw,     g, 0, hw);
    bt::copy_d2d(rgb, 2 * hw, b, 0, hw);
    bt::Tensor out;
    bt::concat_nchw_channels({&b, &g, &r}, 1, H, W, {1, 1, 1}, out);
    return out;
}

}  // namespace

void extract_rgba8_host(const ImageInput& in, std::vector<std::uint8_t>& out_rgba) {
    if (!in.valid()) fail("extract_rgba8_host: invalid ImageInput");
    const std::size_t npix = static_cast<std::size_t>(in.width) * in.height;
    out_rgba.resize(npix * 4);
    if (!in.is_tensor()) {
        const int ch = in.channels;
        if (ch == 4) {
            std::memcpy(out_rgba.data(), in.host_pixels, npix * 4);
        } else if (ch == 3) {
            for (std::size_t i = 0; i < npix; ++i) {
                out_rgba[i * 4 + 0] = in.host_pixels[i * 3 + 0];
                out_rgba[i * 4 + 1] = in.host_pixels[i * 3 + 1];
                out_rgba[i * 4 + 2] = in.host_pixels[i * 3 + 2];
                out_rgba[i * 4 + 3] = 255;
            }
        } else {
            for (std::size_t i = 0; i < npix; ++i) {
                const std::uint8_t g = in.host_pixels[i];
                out_rgba[i * 4 + 0] = g;
                out_rgba[i * 4 + 1] = g;
                out_rgba[i * 4 + 2] = g;
                out_rgba[i * 4 + 3] = 255;
            }
        }
        return;
    }

    const bt::Tensor& t = *in.tensor;
    const int hw = in.width * in.height;
    if (t.rows == hw && t.cols == 4 && t.dtype == bt::Dtype::INT8) {
        std::string err;
        if (!bt::interop::copy_bytes_from_tensor(t, out_rgba.data(), out_rgba.size(), &err)) {
            fail("extract_rgba8_host: " + err);
        }
        return;
    }
    bt::Tensor host = (t.device == bt::Device::CPU) ? t.clone() : t.to(bt::Device::CPU);
    if (host.dtype != bt::Dtype::FP32) fail("extract_rgba8_host: unsupported tensor dtype");
    const float* fp = host.host_f32();
    auto to_u8 = [](float v) -> std::uint8_t {
        float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        return static_cast<std::uint8_t>(std::lround(c * 255.0f));
    };
    if (t.rows == hw && t.cols == 4) {
        for (std::size_t i = 0; i < npix * 4; ++i) out_rgba[i] = to_u8(fp[i]);
    } else if (t.rows == hw && t.cols == 3) {
        for (std::size_t i = 0; i < npix; ++i) {
            out_rgba[i * 4 + 0] = to_u8(fp[i * 3 + 0]);
            out_rgba[i * 4 + 1] = to_u8(fp[i * 3 + 1]);
            out_rgba[i * 4 + 2] = to_u8(fp[i * 3 + 2]);
            out_rgba[i * 4 + 3] = 255;
        }
    } else if ((t.rows == 1 && t.cols == 3 * hw) || (t.rows == 3 && t.cols == hw)) {
        for (std::size_t i = 0; i < npix; ++i) {
            out_rgba[i * 4 + 0] = to_u8(fp[i]);
            out_rgba[i * 4 + 1] = to_u8(fp[npix + i]);
            out_rgba[i * 4 + 2] = to_u8(fp[2 * npix + i]);
            out_rgba[i * 4 + 3] = 255;
        }
    } else {
        fail("extract_rgba8_host: unsupported tensor shape");
    }
}

namespace gpu_preproc {

bt::Tensor to_planar_rgb_f32(const ImageInput& in, bt::Device dev,
                             bool range_255, bool composite_white, bool bgr) {
    if (!in.valid()) fail("to_planar_rgb_f32: invalid ImageInput");
    const int W = in.width, H = in.height;
    const int hw = W * H;

    if (!in.is_tensor()) {
        // Host byte input: pack planar FP32 on host then upload once to dev.
        bt::Tensor host = bt::Tensor::mat(1, 3 * hw);
        float* dst = host.host_f32_mut();
        const float scale = range_255 ? 1.0f : (1.0f / 255.0f);
        const int ch = in.channels;
        for (int i = 0; i < hw; ++i) {
            const std::uint8_t* p = in.host_pixels + static_cast<std::size_t>(i) * ch;
            float r = static_cast<float>(p[0]);
            float g = static_cast<float>(ch == 1 ? p[0] : p[1]);
            float b = static_cast<float>(ch == 1 ? p[0] : p[2]);
            if (composite_white && ch == 4) {
                const float a = static_cast<float>(p[3]) * (1.0f / 255.0f);
                const float inv = 255.0f * (1.0f - a);
                r = r * a + inv;
                g = g * a + inv;
                b = b * a + inv;
            }
            if (bgr) std::swap(r, b);
            dst[i]          = r * scale;
            dst[hw + i]     = g * scale;
            dst[2 * hw + i] = b * scale;
        }
        return (dev == bt::Device::CPU) ? host : host.to(dev);
    }

    const bt::Tensor& src_in = *in.tensor;
    bt::Tensor moved;
    const bt::Tensor& src = (src_in.device == dev) ? src_in : (moved = src_in.to(dev));

    // Layout 1: [H*W, 4] Dtype::INT8 (unsigned RGBA8 bytes [0..255]).
    if (src.rows == hw && src.cols == 4 && src.dtype == bt::Dtype::INT8) {
        bt::Tensor rgba4 = bt::Tensor::empty_on(dev, 1, 4 * hw, bt::Dtype::FP32);
        const float scale = range_255 ? 1.0f : (1.0f / 255.0f);
        bt::image_u8_to_f32_nhwc_to_nchw(static_cast<const std::uint8_t*>(src.data),
                                         1, H, W, 4, scale, 0.0f, rgba4);
        return rgb_from_planar4(rgba4, H, W, range_255, composite_white, bgr);
    }

    // Layout 2: [H*W, 4] Dtype::FP32 ([0..1] RGBA).
    if (src.rows == hw && src.cols == 4 && src.dtype == bt::Dtype::FP32) {
        bt::Tensor planar4;
        bt::sequence_to_nchw(src, 1, 4, H, W, planar4);  // (1, 4*H*W)
        bt::clamp(planar4, 0.0f, 1.0f);
        if (range_255) bt::scale_inplace(planar4, 255.0f);
        return rgb_from_planar4(planar4, H, W, range_255, composite_white, bgr);
    }

    // Layout 3: [H*W, 3] Dtype::FP32 ([0..1] RGB).
    if (src.rows == hw && src.cols == 3 && src.dtype == bt::Dtype::FP32) {
        bt::Tensor rgb;
        bt::sequence_to_nchw(src, 1, 3, H, W, rgb);  // (1, 3*H*W)
        bt::clamp(rgb, 0.0f, 1.0f);
        if (range_255) bt::scale_inplace(rgb, 255.0f);
        return bgr ? reorder_rgb_to_bgr(rgb, H, W) : rgb;
    }

    // Layout 4: [1, 3*H*W] or [3, H*W] Dtype::FP32 ([0..1] planar RGB).
    if (((src.rows == 1 && src.cols == 3 * hw) || (src.rows == 3 && src.cols == hw)) &&
        src.dtype == bt::Dtype::FP32) {
        bt::Tensor rgb = bt::Tensor::empty_on(dev, 1, 3 * hw, bt::Dtype::FP32);
        bt::copy_d2d(src, 0, rgb, 0, 3 * hw);
        bt::clamp(rgb, 0.0f, 1.0f);
        if (range_255) bt::scale_inplace(rgb, 255.0f);
        return bgr ? reorder_rgb_to_bgr(rgb, H, W) : rgb;
    }

    fail("to_planar_rgb_f32: unsupported tensor shape/dtype (expected [H*W,4] u8/f32, [H*W,3] f32, or [1,3*H*W]/[3,H*W] f32)");
}

void normalize_nchw(const bt::Tensor& rgb01, int H, int W,
                    const float mean[3], const float stdv[3], bt::Tensor& out) {
    bt::Tensor m_h = bt::Tensor::mat(3, 1);
    bt::Tensor s_h = bt::Tensor::mat(3, 1);
    for (int c = 0; c < 3; ++c) {
        m_h.host_f32_mut()[c] = mean[c];
        s_h.host_f32_mut()[c] = stdv[c];
    }
    const bt::Device dev = rgb01.device;
    bt::Tensor m = (dev == bt::Device::CPU) ? std::move(m_h) : m_h.to(dev);
    bt::Tensor s = (dev == bt::Device::CPU) ? std::move(s_h) : s_h.to(dev);
    bt::image_normalize(rgb01, m, s, 1, 3, H, W, out);
}

// ── Model-specific preprocessors ────────────────────────────────────────────

bt::Tensor preprocess_dpt(const ImageInput& in, bt::Device dev,
                          int input_size, int multiple, bool keep_aspect,
                          int& out_w, int& out_h) {
    dpt::resize_output_size(in.width, in.height, input_size, multiple,
                            keep_aspect, out_w, out_h);
    bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
    bt::Tensor out;
    planar_bicubic_norm(rgb255, in.width, in.height, out_w, out_h, /*round_u8=*/true, out);
    return out;
}

dsine::PreprocessedImage preprocess_dsine(const ImageInput& in, bt::Device dev,
                                          float fov_deg, int max_resolution,
                                          int& work_w, int& work_h) {
    const int orig_w = in.width, orig_h = in.height;
    work_w = orig_w;
    work_h = orig_h;
    bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
    if (max_resolution > 0 && std::max(orig_w, orig_h) > max_resolution) {
        const float s = static_cast<float>(max_resolution) /
                        static_cast<float>(std::max(orig_w, orig_h));
        work_w = std::max(1, static_cast<int>(std::lround(orig_w * s)));
        work_h = std::max(1, static_cast<int>(std::lround(orig_h * s)));
        bt::Tensor down;
        planar_area_downscale(rgb255, orig_w, orig_h, work_w, work_h, down);
        rgb255 = std::move(down);
    }

    const int pad_w = ((work_w + 31) / 32) * 32;
    const int pad_h = ((work_h + 31) / 32) * 32;
    const int gap_w = pad_w - work_w;
    const int gap_h = pad_h - work_h;
    const int pad_l = gap_w / 2, pad_r = gap_w - pad_l;
    const int pad_t = gap_h / 2, pad_b = gap_h - pad_t;

    // DSINE pads with 0 in [0..255] BEFORE ImageNet normalize.
    bt::Tensor padded = pad2d_constant(rgb255, 3, work_h, work_w, pad_t, pad_b, pad_l, pad_r, 0.0f);
    bt::scale_inplace(padded, 1.0f / 255.0f);
    bt::Tensor norm;
    normalize_nchw(padded, pad_h, pad_w, kImageNetMean, kImageNetStd, norm);

    dsine::PreprocessedImage pp;
    pp.pixels = std::move(norm);
    pp.transform.orig_w = work_w;
    pp.transform.orig_h = work_h;
    pp.transform.pad_l = pad_l;
    pp.transform.pad_r = pad_r;
    pp.transform.pad_t = pad_t;
    pp.transform.pad_b = pad_b;
    pp.transform.pad_w = pad_w;
    pp.transform.pad_h = pad_h;
    pp.intrins = dsine::intrins_from_fov(work_h, work_w, fov_deg);
    pp.intrins.cx += static_cast<float>(pad_l);
    pp.intrins.cy += static_cast<float>(pad_t);
    return pp;
}

bt::Tensor preprocess_sam(const ImageInput& in, bt::Device dev,
                          int img_size, sam::ImageTransform& out_tr) {
    const int orig_w = in.width, orig_h = in.height;
    int new_w = 0, new_h = 0;
    sam::preprocess_shape(orig_w, orig_h, img_size, new_w, new_h);

    out_tr.orig_w = orig_w;
    out_tr.orig_h = orig_h;
    out_tr.resized_w = new_w;
    out_tr.resized_h = new_h;
    out_tr.input_size = img_size;
    out_tr.scale = static_cast<float>(img_size) /
                   static_cast<float>(std::max(orig_w, orig_h));

    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor rs;
    if (orig_w == new_w && orig_h == new_h) {
        rs = std::move(rgb01);
    } else {
        bt::interp2d_forward(rgb01, 1, 3, orig_h, orig_w, new_h, new_w, /*bilinear*/ 1, rs);
    }
    bt::Tensor norm;
    normalize_nchw(rs, new_h, new_w, kImageNetMean, kImageNetStd, norm);
    return pad2d_constant(norm, 3, new_h, new_w, 0, img_size - new_h, 0, img_size - new_w, 0.0f);
}

bt::Tensor preprocess_sam2(const ImageInput& in, bt::Device dev, int img_size) {
    const int orig_w = in.width, orig_h = in.height;
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor rs;
    if (orig_w == img_size && orig_h == img_size) {
        rs = std::move(rgb01);
    } else if (orig_w > img_size || orig_h > img_size) {
        planar_area_downscale(rgb01, orig_w, orig_h, img_size, img_size, rs);
    } else {
        bt::interp2d_forward(rgb01, 1, 3, orig_h, orig_w, img_size, img_size, /*bilinear*/ 1, rs);
    }
    bt::Tensor out;
    normalize_nchw(rs, img_size, img_size, kImageNetMean, kImageNetStd, out);
    return out;
}

bt::Tensor preprocess_birefnet(const ImageInput& in, bt::Device dev, int model_size) {
    const int orig_w = in.width, orig_h = in.height;
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor rs;
    if (orig_w == model_size && orig_h == model_size) {
        rs = std::move(rgb01);
    } else {
        bt::interp2d_align_corners_forward(rgb01, 1, 3, orig_h, orig_w, model_size, model_size, 1, rs);
    }
    bt::Tensor out;
    normalize_nchw(rs, model_size, model_size, kImageNetMean, kImageNetStd, out);
    return out;
}

hed::PreprocessedImage preprocess_hed(const ImageInput& in, bt::Device dev, int detect_resolution) {
    const int orig_w = in.width, orig_h = in.height;
    int proc_w = orig_w, proc_h = orig_h;
    if (detect_resolution > 0) {
        const float s = static_cast<float>(detect_resolution) /
                        static_cast<float>(std::max(orig_w, orig_h));
        proc_w = std::max(1, static_cast<int>(std::lround(orig_w * s)));
        proc_h = std::max(1, static_cast<int>(std::lround(orig_h * s)));
    }
    bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
    bt::Tensor px;
    if (proc_w == orig_w && proc_h == orig_h) {
        px = std::move(rgb255);
    } else {
        bt::interp2d_forward(rgb255, 1, 3, orig_h, orig_w, proc_h, proc_w, 1, px);
    }
    hed::PreprocessedImage pp;
    pp.pixels = std::move(px);
    pp.transform.orig_w = orig_w;
    pp.transform.orig_h = orig_h;
    pp.transform.proc_w = proc_w;
    pp.transform.proc_h = proc_h;
    return pp;
}

lineart::PreprocessedImage preprocess_lineart(const ImageInput& in, bt::Device dev, int detect_resolution) {
    const int orig_w = in.width, orig_h = in.height;
    int proc_w = orig_w, proc_h = orig_h;
    if (detect_resolution > 0) {
        const float s = static_cast<float>(detect_resolution) /
                        static_cast<float>(std::max(orig_w, orig_h));
        proc_w = std::max(1, static_cast<int>(std::lround(orig_w * s)));
        proc_h = std::max(1, static_cast<int>(std::lround(orig_h * s)));
    }
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor px;
    if (proc_w == orig_w && proc_h == orig_h) {
        px = std::move(rgb01);
    } else {
        bt::interp2d_forward(rgb01, 1, 3, orig_h, orig_w, proc_h, proc_w, 1, px);
    }
    lineart::PreprocessedImage pp;
    pp.pixels = std::move(px);
    pp.transform.orig_w = orig_w;
    pp.transform.orig_h = orig_h;
    pp.transform.proc_w = proc_w;
    pp.transform.proc_h = proc_h;
    return pp;
}

bt::Tensor preprocess_mlsd(const ImageInput& in, bt::Device dev, int model_size) {
    bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
    bt::Tensor rs;
    if (in.width == model_size && in.height == model_size) {
        rs = std::move(rgb255);
    } else {
        bt::interp2d_forward(rgb255, 1, 3, in.height, in.width, model_size, model_size, 1, rs);
    }
    bt::scale_inplace(rs, 1.0f / 127.5f);
    bt::add_scalar_inplace(rs, -1.0f);
    // 4th channel = constant (1 / 127.5 - 1) matching mlsd_preprocess.cpp.
    bt::Tensor ones = bt::Tensor::zeros_on(dev, 1, model_size * model_size, bt::Dtype::FP32);
    bt::add_scalar_inplace(ones, 1.0f / 127.5f - 1.0f);
    bt::Tensor out;
    bt::concat_nchw_channels({&rs, &ones}, 1, model_size, model_size, {3, 1}, out);
    return out;
}

openpose::PreprocessedImage preprocess_openpose(const ImageInput& in, bt::Device dev, int detect_resolution) {
    const int orig_w = in.width, orig_h = in.height;
    const double k = static_cast<double>(detect_resolution) /
                     static_cast<double>(std::min(orig_h, orig_w));
    const int det_h = std::max(64, static_cast<int>(std::lround(orig_h * k / 64.0)) * 64);
    const int det_w = std::max(64, static_cast<int>(std::lround(orig_w * k / 64.0)) * 64);
    const float scale = 184.0f / static_cast<float>(det_h);
    const int net_h = std::max(1, static_cast<int>(std::lround(det_h * scale)));
    const int net_w = std::max(1, static_cast<int>(std::lround(det_w * scale)));
    const int pad_b = (8 - (net_h % 8)) % 8;
    const int pad_r = (8 - (net_w % 8)) % 8;
    const int pad_h = net_h + pad_b;
    const int pad_w = net_w + pad_r;

    // Composite RGBA over white, flip RGB -> BGR, in [0..255].
    bt::Tensor bgr255 = to_planar_rgb_f32(in, dev, /*range_255=*/true,
                                          /*composite_white=*/true, /*bgr=*/true);
    bt::Tensor rs;
    if (orig_w == net_w && orig_h == net_h) {
        rs = std::move(bgr255);
    } else if (orig_w > net_w || orig_h > net_h) {
        planar_area_downscale(bgr255, orig_w, orig_h, net_w, net_h, rs);
    } else {
        bt::interp2d_forward(bgr255, 1, 3, orig_h, orig_w, net_h, net_w, 1, rs);
    }
    bt::Tensor padded = pad2d_constant(rs, 3, net_h, net_w, 0, pad_b, 0, pad_r, 128.0f);
    bt::scale_inplace(padded, 1.0f / 256.0f);
    bt::add_scalar_inplace(padded, -0.5f);

    openpose::PreprocessedImage pp;
    pp.pixels = std::move(padded);
    pp.transform.detect_w = det_w;
    pp.transform.detect_h = det_h;
    pp.transform.test_w = net_w;
    pp.transform.test_h = net_h;
    pp.transform.pad_down = pad_b;
    pp.transform.pad_right = pad_r;
    pp.transform.pad_w = pad_w;
    pp.transform.pad_h = pad_h;
    pp.transform.scale = scale;
    return pp;
}

bt::Tensor preprocess_segformer(const ImageInput& in, bt::Device dev, int model_size) {
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor rs;
    if (in.width == model_size && in.height == model_size) {
        rs = std::move(rgb01);
    } else {
        bt::interp2d_forward(rgb01, 1, 3, in.height, in.width, model_size, model_size, 1, rs);
    }
    bt::Tensor out;
    normalize_nchw(rs, model_size, model_size, kImageNetMean, kImageNetStd, out);
    return out;
}

owlv2::Pixels preprocess_owlv2(const ImageInput& in, bt::Device dev, int image_size) {
    const int W = in.width, H = in.height;
    const int S = std::max(W, H);
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor sq = pad2d_constant(rgb01, 3, H, W, 0, S - H, 0, S - W, 0.5f);

    const double factor = static_cast<double>(S) / static_cast<double>(image_size);
    const double sigma = std::max((factor - 1.0) / 2.0, 0.0);
    if (sigma > 0.0) {
        const int radius = static_cast<int>(std::ceil(3.0 * sigma));
        const int k = 2 * radius + 1;
        // Reflect pad requires radius < S; if S is tiny, fall back to direct area/bilinear.
        if (radius > 0 && radius < S) {
            std::vector<float> g(static_cast<std::size_t>(k));
            double sum = 0.0;
            for (int i = 0; i < k; ++i) {
                const double x = static_cast<double>(i - radius) / sigma;
                g[i] = static_cast<float>(std::exp(-0.5 * x * x));
                sum += g[i];
            }
            for (float& v : g) v = static_cast<float>(v / sum);

            bt::Tensor kw_h = bt::Tensor::mat(3, k);
            for (int c = 0; c < 3; ++c) {
                std::memcpy(kw_h.host_f32_mut() + c * k, g.data(), static_cast<std::size_t>(k) * sizeof(float));
            }
            bt::Tensor kw = (dev == bt::Device::CPU) ? std::move(kw_h) : kw_h.to(dev);

            // Vertical 1D depthwise conv (k x 1), then horizontal 1D depthwise conv (1 x k).
            bt::Tensor vp, vout, hp, hout;
            bt::pad2d_forward(sq, 1, 3, S, S, radius, radius, 0, 0, /*reflect*/ 1, vp);
            bt::conv2d_forward(vp, kw, nullptr, 1, 3, S + 2 * radius, S,
                               3, k, 1, 1, 1, 0, 0, 1, 1, /*groups=*/3, vout);
            bt::pad2d_forward(vout, 1, 3, S, S, 0, 0, radius, radius, /*reflect*/ 1, hp);
            bt::conv2d_forward(hp, kw, nullptr, 1, 3, S, S + 2 * radius,
                               3, 1, k, 1, 1, 0, 0, 1, 1, /*groups=*/3, hout);
            sq = std::move(hout);
        }
    }

    bt::Tensor rs;
    if (S == image_size) {
        rs = std::move(sq);
    } else {
        bt::interp2d_forward(sq, 1, 3, S, S, image_size, image_size, /*bilinear*/ 1, rs);
    }
    bt::clamp(rs, 0.0f, 1.0f);
    bt::Tensor norm;
    normalize_nchw(rs, image_size, image_size, kClipMean, kClipStd, norm);

    owlv2::Pixels out;
    out.nchw = std::move(norm);
    out.width = W;
    out.height = H;
    out.padded = S;
    return out;
}

bt::Tensor preprocess_dino(const ImageInput& in, bt::Device dev, int size, bool bicubic) {
    if (bicubic) {
        bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
        bt::Tensor out;
        planar_bicubic_norm(rgb255, in.width, in.height, size, size, /*round_u8=*/true, out);
        return out;
    }
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor rs;
    if (in.width == size && in.height == size) {
        rs = std::move(rgb01);
    } else {
        bt::interp2d_forward(rgb01, 1, 3, in.height, in.width, size, size, /*bilinear*/ 1, rs);
    }
    bt::Tensor out;
    normalize_nchw(rs, size, size, kImageNetMean, kImageNetStd, out);
    return out;
}

bt::Tensor preprocess_stylegan3(const ImageInput& in, bt::Device dev, int resolution) {
    if (in.width != resolution || in.height != resolution) {
        fail("stylegan3 invert: target dimensions must match generator resolution");
    }
    bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
    bt::add_scalar_inplace(rgb255, -128.0f);
    bt::scale_inplace(rgb255, 1.0f / 127.5f);
    return rgb255;
}

}  // namespace gpu_preproc

}  // namespace brovisionml
