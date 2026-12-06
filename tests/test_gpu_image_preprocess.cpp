// Numerical parity tests for GPU-resident ImageInput preprocessing in brovisionml:
// verifies INT8 ('u8', including values > 127 to prove unsigned load), FP32 ('f32'
// [0..1]), RGBA-over-white, RGB->BGR, planar_bicubic_norm vs dpt::preprocess,
// planar_area_downscale vs broimage::Filter::Area, and SAM/SAM2/BiRefNet/MLSD/
// OpenPose/OWLv2 GPU preprocessors against CPU host references on CPU and GPU.

#include "brovisionml/depth_anything.h"
#include "brovisionml/dpt_preprocess.h"
#include "brovisionml/dsine_preprocess.h"
#include "brovisionml/hed_preprocess.h"
#include "brovisionml/image_input.h"
#include "brovisionml/lineart_preprocess.h"
#include "brovisionml/mlsd_preprocess.h"
#include "brovisionml/openpose_preprocess.h"
#include "brovisionml/owlv2.h"
#include "brovisionml/sam_preprocess.h"
#include "brovisionml/segformer.h"
#include "brovisionml/segformer_preprocess.h"
#include "gpu_image_preprocess.h"
#include "test_device.h"

#include <filesystem>

#include <broimage/geometric.h>
#include <brotensor/kernel_interop.h>
#include <brotensor/runtime.h>
#include <brotensor/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace bt = ::brotensor;
using brovisionml::ImageInput;
namespace gp = brovisionml::gpu_preproc;

namespace {

int g_failures = 0;

#define CHECK(cond) do {                                                     \
    if (!(cond)) {                                                           \
        std::printf("  FAIL  %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
        ++g_failures;                                                        \
    }                                                                        \
} while (0)

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

std::vector<uint8_t> make_test_rgba(int w, int h) {
    std::vector<uint8_t> rgba(static_cast<std::size_t>(w) * h * 4);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
            // Include values across [0..255], specifically > 127 to catch any sign-extension bug!
            rgba[idx + 0] = static_cast<uint8_t>((x * 13 + y * 7 + 140) & 255);
            rgba[idx + 1] = static_cast<uint8_t>((x * 5 + y * 19 + 200) & 255);
            rgba[idx + 2] = static_cast<uint8_t>((x * 23 + y * 3 + 90) & 255);
            rgba[idx + 3] = static_cast<uint8_t>(((x + y) % 3 == 0) ? 180 : 255);
        }
    }
    return rgba;
}

bt::Tensor make_u8_tensor(const std::vector<uint8_t>& rgba, int w, int h, bt::Device dev) {
    bt::Tensor t = bt::Tensor::empty_on(dev, w * h, 4, bt::Dtype::INT8);
    std::string err;
    const bool ok = bt::interop::copy_bytes_to_tensor(rgba.data(), rgba.size(), t, &err);
    CHECK(ok);
    return t;
}

bt::Tensor make_f32_tensor(const std::vector<uint8_t>& rgba, int w, int h, bt::Device dev) {
    std::vector<float> fp(rgba.size());
    for (std::size_t i = 0; i < rgba.size(); ++i) fp[i] = static_cast<float>(rgba[i]) / 255.0f;
    return bt::Tensor::from_host_on(dev, fp.data(), w * h, 4);
}

void run_suite_on(bt::Device dev) {
    std::printf("Testing gpu_preproc on %s...\n", brovisionml_test::device_name(dev));
    const int W = 40, H = 28;
    const auto rgba = make_test_rgba(W, H);
    const bt::Tensor u8_t = make_u8_tensor(rgba, W, H, dev);
    const bt::Tensor f32_t = make_f32_tensor(rgba, W, H, dev);
    const ImageInput in_host = ImageInput::from_host(rgba.data(), W, H, 4);
    const ImageInput in_u8   = ImageInput::from_tensor_ref(u8_t, W, H);
    const ImageInput in_f32  = ImageInput::from_tensor_ref(f32_t, W, H);

    // 1. to_planar_rgb_f32: u8 and f32 tensors must match host reference (proving unsigned INT8 load).
    {
        const auto h_ref = gp::to_planar_rgb_f32(in_host, dev, true).to_host_vector();
        const auto u_got = gp::to_planar_rgb_f32(in_u8,   dev, true).to_host_vector();
        const auto f_got = gp::to_planar_rgb_f32(in_f32,  dev, true).to_host_vector();
        CHECK(max_abs_diff(h_ref, u_got) < 1e-4f);
        CHECK(max_abs_diff(h_ref, f_got) < 1e-3f);

        // Composite over white + BGR flip (OpenPose path).
        const auto wb_ref = gp::to_planar_rgb_f32(in_host, dev, true, true, true).to_host_vector();
        const auto wb_u8  = gp::to_planar_rgb_f32(in_u8,   dev, true, true, true).to_host_vector();
        const auto wb_f32 = gp::to_planar_rgb_f32(in_f32,  dev, true, true, true).to_host_vector();
        CHECK(max_abs_diff(wb_ref, wb_u8) < 1e-3f);
        CHECK(max_abs_diff(wb_ref, wb_f32) < 1e-3f);
    }

    // 2. DPT bicubic + ImageNet normalize vs dpt::preprocess.
    {
        const auto ref = brovisionml::dpt::preprocess(rgba.data(), W, H, 4, 56, 14, true);
        int rw = 0, rh = 0;
        const auto got_u8 = gp::preprocess_dpt(in_u8, dev, 56, 14, true, rw, rh).to_host_vector();
        CHECK(rw == ref.transform.resized_w && rh == ref.transform.resized_h);
        CHECK(max_abs_diff(ref.pixels.to_host_vector(), got_u8) < 3e-2f);

        int rw2 = 0, rh2 = 0;
        const auto got_f32 = gp::preprocess_dpt(in_f32, dev, 56, 14, true, rw2, rh2).to_host_vector();
        CHECK(rw2 == rw && rh2 == rh);
        CHECK(max_abs_diff(ref.pixels.to_host_vector(), got_f32) < 3e-2f);
    }

    // 3. planar_area_downscale vs broimage::Filter::Area.
    {
        const int ow = 16, oh = 12;
        const auto src_p = gp::to_planar_rgb_f32(in_u8, dev, false);
        bt::Tensor out_t;
        gp::planar_area_downscale(src_p, W, H, ow, oh, out_t);
        const auto got = out_t.to_host_vector();

        const auto src_h = src_p.to_host_vector();
        std::vector<float> ref(static_cast<std::size_t>(3) * ow * oh);
        broimage::resize_chw_f32(src_h.data(), W, H, 3, ref.data(), ow, oh, broimage::Filter::Area);
        CHECK(max_abs_diff(ref, got) < 1e-3f);
    }

    // 4. DSINE pad-before-normalize vs dsine::preprocess.
    {
        const auto ref = brovisionml::dsine::preprocess(rgba.data(), W, H, 4, 60.0f);
        int ww = 0, wh = 0;
        const auto got = gp::preprocess_dsine(in_u8, dev, 60.0f, 0, ww, wh);
        CHECK(ww == W && wh == H);
        CHECK(got.transform.pad_w == ref.transform.pad_w && got.transform.pad_h == ref.transform.pad_h);
        CHECK(max_abs_diff(ref.pixels.to_host_vector(), got.pixels.to_host_vector()) < 1e-4f);
    }

    // 5. SAM longest-side resize + normalize + zero-pad vs sam::preprocess.
    {
        const auto ref = brovisionml::sam::preprocess(rgba.data(), W, H, 4, 64);
        brovisionml::sam::ImageTransform tr;
        const auto got = gp::preprocess_sam(in_u8, dev, 64, tr).to_host_vector();
        CHECK(tr.resized_w == ref.transform.resized_w && tr.resized_h == ref.transform.resized_h);
        CHECK(max_abs_diff(ref.pixels.to_host_vector(), got) < 3e-2f);
    }

    // 6. MLSD 4-channel [-1, 1] + constant channel 3 vs mlsd::preprocess.
    {
        const auto ref = brovisionml::mlsd::preprocess(rgba.data(), W, H, 4, 32);
        const auto got = gp::preprocess_mlsd(in_u8, dev, 32).to_host_vector();
        CHECK(max_abs_diff(ref.pixels.to_host_vector(), got) < 3e-2f);
    }

    // 7. SegFormer bilinear + ImageNet vs segformer::preprocess.
    {
        const auto ref = brovisionml::segformer::preprocess(rgba.data(), W, H, 4, 32);
        const auto got = gp::preprocess_segformer(in_u8, dev, 32).to_host_vector();
        CHECK(max_abs_diff(ref.pixels.to_host_vector(), got) < 2e-2f);
    }

    // 8. OWLv2 pad-0.5 + anti-alias Gaussian blur + bilinear + CLIP norm vs owlv2::preprocess.
    {
        const auto ref = brovisionml::owlv2::preprocess(rgba.data(), W, H, 4, 24);
        const auto got = gp::preprocess_owlv2(in_u8, dev, 24);
        CHECK(got.width == W && got.height == H && got.padded == std::max(W, H));
        CHECK(max_abs_diff(ref.nchw.to_host_vector(), got.nchw.to_host_vector()) < 2e-2f);
    }

    // 9. extract_rgba8_host round-trip on u8 and f32 tensors.
    {
        std::vector<uint8_t> out_u8, out_f32;
        brovisionml::extract_rgba8_host(in_u8, out_u8);
        brovisionml::extract_rgba8_host(in_f32, out_f32);
        CHECK(out_u8 == rgba);
        CHECK(out_f32 == rgba);
    }

    // 10. End-to-end GPU-resident output tensor parity (when local weights exist on GPU).
    if (dev.is_gpu()) {
        const std::string depthDir = "/home/j/projects/brovisionml/weights/Depth-Anything-V2-Small";
        if (std::filesystem::exists(depthDir + "/model.safetensors")) {
            brovisionml::depth::DepthEstimator est(brovisionml::depth::DepthAnythingConfig::v2_small());
            est.load(depthDir);
            est.to(dev);
            bt::Tensor dt = est.estimate_tensor(in_u8);
            auto dm = est.estimate(in_u8);
            CHECK(dt.device == dev);
            CHECK(dt.dtype == bt::Dtype::FP32);
            CHECK(dt.rows == H && dt.cols == W);
            CHECK(max_abs_diff(dm.depth, dt.to_host_vector()) < 1e-4f);
        }
        const std::string segDir = "/home/j/projects/brovisionml/weights/segformer-b0";
        if (std::filesystem::exists(segDir + "/model.safetensors")) {
            brovisionml::segformer::SegformerDetector seg;
            seg.load(segDir);
            seg.to(dev);
            bt::Tensor st = seg.detect_tensor(in_u8);
            auto sm = seg.detect(in_u8);
            CHECK(st.device == dev);
            CHECK(st.dtype == bt::Dtype::INT32);
            CHECK(st.rows == H && st.cols == W);
            bt::Tensor stHost = st.to(bt::Device::CPU);
            const int32_t* sp = static_cast<const int32_t*>(stHost.host_raw());
            bool exact = true;
            for (std::size_t i = 0; i < sm.classes.size(); ++i) {
                if (static_cast<uint8_t>(sp[i]) != sm.classes[i]) { exact = false; break; }
            }
            CHECK(exact);
        }
    }
}

}  // namespace

int main() {
    bt::init();
    run_suite_on(bt::Device::CPU);
    const bt::Device gpu = brovisionml_test::preferred_gpu();
    if (gpu.is_gpu()) {
        run_suite_on(gpu);
    } else {
        std::printf("No GPU backend available; ran CPU parity suite.\n");
    }

    if (g_failures != 0) {
        std::printf("FAILED (%d checks)\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
