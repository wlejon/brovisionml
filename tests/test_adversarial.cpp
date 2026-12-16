#include "brovisionml/depth_anything.h"
#include "brovisionml/dinov3_preprocess.h"
#include "brovisionml/dpt_preprocess.h"
#include "brovisionml/dsine_preprocess.h"
#include "brovisionml/hed.h"
#include "brovisionml/hed_preprocess.h"
#include "brovisionml/lineart_preprocess.h"
#include "brovisionml/mlsd.h"
#include "brovisionml/mlsd_preprocess.h"
#include "brovisionml/openpose_preprocess.h"
#include "brovisionml/owlv2.h"
#include "brovisionml/sam_preprocess.h"
#include "brovisionml/segformer_preprocess.h"
#include "brovisionml/tile_runner.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* what) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (expected throw): %s\n", what);
        ++g_fails;
    } catch (const std::exception&) {
    }
}

void test_degenerate_preprocessors() {
    const uint8_t px1[4] = {10, 20, 30, 255};
    const uint8_t px_odd[3 * 5 * 4] = {};

    // DPT
    int nw = 0, nh = 0;
    expect_throws([&] { brovisionml::dpt::resize_output_size(0, 10, 518, 14, true, nw, nh); }, "dpt resize w=0");
    expect_throws([&] { brovisionml::dpt::resize_output_size(10, -1, 518, 14, true, nw, nh); }, "dpt resize h<0");
    expect_throws([&] { brovisionml::dpt::resize_output_size(10, 10, 0, 14, true, nw, nh); }, "dpt resize target=0");
    expect_throws([&] { brovisionml::dpt::resize_output_size(10, 10, 518, 0, true, nw, nh); }, "dpt resize mult=0");
    expect_throws([&] { brovisionml::dpt::preprocess(nullptr, 4, 4, 3); }, "dpt null");
    expect_throws([&] { brovisionml::dpt::preprocess(px1, 0, 0, 3); }, "dpt 0x0");
    expect_throws([&] { brovisionml::dpt::preprocess(px1, 100000, 100000, 3, 28, 14); }, "dpt giant overflow");
    expect_throws([&] { brovisionml::dpt::preprocess(px1, 1, 1, 2, 28, 14); }, "dpt bad channels");
    {
        auto p1 = brovisionml::dpt::preprocess(px1, 1, 1, 3, 28, 14);
        check(p1.transform.resized_w == 28 && p1.transform.resized_h == 28, "dpt 1x1 ok");
        auto p2 = brovisionml::dpt::preprocess(px_odd, 3, 5, 4, 28, 14);
        check(p2.transform.resized_w > 0 && p2.transform.resized_h > 0 &&
              p2.transform.resized_w % 14 == 0 && p2.transform.resized_h % 14 == 0, "dpt odd ok");
    }

    // DINOv3
    expect_throws([&] { brovisionml::dinov3::preprocess(nullptr, 4, 4, 3, 32); }, "dinov3 null");
    expect_throws([&] { brovisionml::dinov3::preprocess(px1, 0, 4, 3, 32); }, "dinov3 0x4");
    expect_throws([&] { brovisionml::dinov3::preprocess(px1, 1, 1, 3, 0); }, "dinov3 size=0");
    expect_throws([&] { brovisionml::dinov3::preprocess(px1, 1, 1, 3, 50000); }, "dinov3 giant size overflow");
    expect_throws([&] { brovisionml::dinov3::preprocess(px1, 100000, 100000, 3, 32); }, "dinov3 giant input overflow");
    {
        auto p = brovisionml::dinov3::preprocess(px1, 1, 1, 1, 16);
        check(p.transform.resolution == 16, "dinov3 1x1 gray ok");
    }

    // SAM
    int sw = 0, sh = 0;
    expect_throws([&] { brovisionml::sam::preprocess_shape(0, 10, 64, sw, sh); }, "sam shape w=0");
    expect_throws([&] { brovisionml::sam::preprocess_shape(10, 10, 0, sw, sh); }, "sam shape target=0");
    expect_throws([&] { brovisionml::sam::preprocess(nullptr, 4, 4, 3, 64); }, "sam null");
    expect_throws([&] { brovisionml::sam::preprocess(px1, 100000, 100000, 3, 64); }, "sam giant input overflow");
    expect_throws([&] { brovisionml::sam::preprocess(px1, 1, 1, 3, 50000); }, "sam giant target overflow");
    {
        auto p = brovisionml::sam::preprocess(px1, 1, 1, 4, 32);
        check(p.transform.input_size == 32, "sam 1x1 rgba ok");
    }

    // OWLv2
    expect_throws([&] { brovisionml::owlv2::preprocess(nullptr, 4, 4, 3, 32); }, "owlv2 null");
    expect_throws([&] { brovisionml::owlv2::preprocess(px1, 0, 0, 3, 32); }, "owlv2 0x0");
    expect_throws([&] { brovisionml::owlv2::preprocess(px1, 1, 1, 2, 32); }, "owlv2 bad channels");
    expect_throws([&] { brovisionml::owlv2::preprocess(px1, 1, 1, 3, 50000); }, "owlv2 giant target overflow");
    expect_throws([&] { brovisionml::owlv2::preprocess(px1, 100000, 100000, 3, 32); }, "owlv2 giant input overflow");
    {
        auto p = brovisionml::owlv2::preprocess(px1, 1, 1, 3, 32);
        check(p.width == 1 && p.height == 1 && p.padded == 1, "owlv2 1x1 ok");
        auto po = brovisionml::owlv2::preprocess(px_odd, 3, 5, 4, 32);
        check(po.padded == 5, "owlv2 odd ok");
    }

    // HED / Lineart / MLSD / SegFormer
    int pw = 0, ph = 0;
    expect_throws([&] { brovisionml::hed::hed_proc_dims(0, 10, 64, pw, ph); }, "hed dims w=0");
    expect_throws([&] { brovisionml::hed::preprocess(px1, 100000, 100000, 3, 64); }, "hed giant overflow");
    expect_throws([&] { brovisionml::lineart::lineart_proc_dims(-1, 10, 64, pw, ph); }, "lineart dims w<0");
    expect_throws([&] { brovisionml::lineart::preprocess(px1, 100000, 100000, 3, 64); }, "lineart giant overflow");
    expect_throws([&] { brovisionml::mlsd::preprocess(px1, 1, 1, 3, 0); }, "mlsd model_size=0");
    expect_throws([&] { brovisionml::mlsd::preprocess(px1, 1, 1, 3, 50000); }, "mlsd giant model_size");
    expect_throws([&] { brovisionml::segformer::preprocess(px1, 1, 1, 3, -4); }, "segformer model_size<0");
    expect_throws([&] { brovisionml::segformer::preprocess(px1, 1, 1, 3, 50000); }, "segformer giant model_size");

    // DSINE
    int l = 0, r = 0, t = 0, b = 0;
    expect_throws([&] { brovisionml::dsine::get_padding(0, 10, l, r, t, b); }, "dsine pad h=0");
    expect_throws([&] { brovisionml::dsine::get_padding(10, std::numeric_limits<int>::max(), l, r, t, b); }, "dsine pad overflow");
    expect_throws([&] { brovisionml::dsine::intrins_from_fov(10, 10, 0.0f); }, "dsine fov=0");
    expect_throws([&] { brovisionml::dsine::intrins_from_fov(10, 10, 180.0f); }, "dsine fov=180");
    expect_throws([&] { brovisionml::dsine::intrins_from_fov(10, 10, std::numeric_limits<float>::quiet_NaN()); }, "dsine fov=NaN");
    expect_throws([&] { brovisionml::dsine::preprocess(px1, 1, 1, 3, -10.0f); }, "dsine preprocess fov<0");
    {
        auto p = brovisionml::dsine::preprocess(px1, 1, 1, 3, 60.0f);
        check(p.transform.pad_w == 32 && p.transform.pad_h == 32, "dsine 1x1 ok");
    }

    // OpenPose (including extreme skinny aspect ratio where tW rounds down to 0)
    expect_throws([&] { brovisionml::openpose::preprocess(nullptr, 4, 4, 3, 64); }, "openpose null");
    expect_throws([&] { brovisionml::openpose::preprocess(px1, 1, 1, 3, 0); }, "openpose res=0");
    expect_throws([&] { brovisionml::openpose::preprocess(px1, 100000, 100000, 3, 64); }, "openpose giant overflow");
    {
        std::vector<uint8_t> skinny(1 * 1000 * 3, 128);
        auto p = brovisionml::openpose::preprocess_from_detect(skinny.data(), 1, 1000);
        check(p.transform.test_w >= 1 && p.transform.test_h >= 1, "openpose skinny tW clamped >= 1");
    }
}

void test_owlv2_decode_nan_and_bounds() {
    brovisionml::owlv2::Pixels px;
    px.width = 100;
    px.height = 80;
    px.padded = 100;

    brovisionml::owlv2::Predictions pred;
    pred.num_patches = 6;
    pred.num_queries = 2;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    pred.logits = {
        nan,  nan,
        2.0f, -1.0f,
        inf,  0.0f,
        -inf, 1.5f,
        nan,  3.0f,
        0.5f, 0.5f,
    };
    pred.boxes = {
        0.5f, 0.5f, 0.2f, 0.2f,
        0.5f, 0.5f, 0.2f, 0.2f,
        nan,  0.5f, 0.2f, 0.2f,
        -1.f, 2.0f, -0.5f, 0.3f,
        0.2f, 0.2f, 0.1f, 0.1f,
        0.8f, 0.8f, 0.1f, 0.1f,
    };
    pred.objectness = {nan, 1.0f, inf, -inf, 0.0f, 0.5f};

    brovisionml::owlv2::DetectOptions opts;
    opts.threshold = 0.0f;
    opts.nms_iou = 0.5f;
    opts.max_detections = 10;
    auto dets = brovisionml::owlv2::Detector::decode(pred, px, opts);
    check(dets.size() <= 6, "owlv2 decode nan/inf did not crash");

    opts.max_detections = 0;
    auto dets0 = brovisionml::owlv2::Detector::decode(pred, px, opts);
    check(dets0.empty(), "owlv2 max_detections=0 empty");

    brovisionml::owlv2::Predictions empty_pred;
    auto dets_empty = brovisionml::owlv2::Detector::decode(empty_pred, px, opts);
    check(dets_empty.empty(), "owlv2 empty predictions");
}

void test_corrupt_weights_and_vocab() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "brovisionml_adv_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    auto write_bytes = [](const fs::path& p, const std::string& s) {
        std::ofstream f(p, std::ios::binary);
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    };

    // 1. Truncated / corrupt safetensors
    const fs::path bad_st = tmp / "bad.safetensors";
    write_bytes(bad_st, "\xff\xff\xff\xff\xff\xff\xff\xff{bad");
    {
        brovisionml::depth::DepthEstimator est(brovisionml::depth::DepthAnythingConfig::v2_small());
        expect_throws([&] { est.load_file(bad_st.string()); }, "depth corrupt safetensors");
    }
    {
        brovisionml::hed::SoftEdgeDetector hed;
        expect_throws([&] { hed.load_file(bad_st.string()); }, "hed corrupt safetensors");
    }
    {
        brovisionml::mlsd::MLSDdetector mlsd;
        expect_throws([&] { mlsd.load_file(bad_st.string()); }, "mlsd corrupt safetensors");
    }

    // 2. Empty file safetensors
    const fs::path empty_st = tmp / "empty.safetensors";
    write_bytes(empty_st, "");
    {
        brovisionml::hed::SoftEdgeDetector hed;
        expect_throws([&] { hed.load_file(empty_st.string()); }, "hed empty safetensors");
    }

    // 3. Corrupt OWLv2 tokenizer files
    const fs::path bad_vocab = tmp / "vocab.json";
    const fs::path bad_merges = tmp / "merges.txt";
    write_bytes(bad_vocab, "{not valid json");
    write_bytes(bad_merges, "#version: 0.2\na b\n");
    expect_throws([&] {
        (void)brovisionml::owlv2::Tokenizer::load(bad_vocab.string(), bad_merges.string());
    }, "owlv2 corrupt vocab.json");

    fs::remove_all(tmp, ec);
}

void test_tiling_edge_cases() {
    brovisionml::tiling::TileConfig cfg;
    cfg.tile = 0;
    check(brovisionml::tiling::plan_tiles(100, 100, cfg).empty(), "tile=0 empty");
    cfg.tile = -10;
    check(brovisionml::tiling::plan_tiles(100, 100, cfg).empty(), "tile<0 empty");
    cfg.tile = 32;
    cfg.overlap = 999;  // overlap >= tile clamped safely
    auto tiles = brovisionml::tiling::plan_tiles(64, 64, cfg);
    check(!tiles.empty(), "tile overlap>=tile clamped safely");
    check(brovisionml::tiling::plan_tiles(0, 64, cfg).empty(), "tile W=0 empty");
    check(brovisionml::tiling::plan_tiles(64, -5, cfg).empty(), "tile H<0 empty");
}

void test_concurrent_owlv2_preprocess() {
    std::vector<uint8_t> img(64 * 48 * 3, 123);
    std::atomic<int> ok{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (int iter = 0; iter < 4; ++iter) {
                auto px = brovisionml::owlv2::preprocess(img.data(), 64, 48, 3, 32 + (t % 2) * 16);
                if (px.nchw.rows == 1 && px.padded == 64) {
                    ok.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    check(ok.load() == 16, "concurrent owlv2 preprocess all succeeded");
}

}  // namespace

int main() {
    test_degenerate_preprocessors();
    test_owlv2_decode_nan_and_bounds();
    test_corrupt_weights_and_vocab();
    test_tiling_edge_cases();
    test_concurrent_owlv2_preprocess();
    if (g_fails == 0) {
        std::printf("PASS: brovisionml_test_adversarial\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: brovisionml_test_adversarial (%d failures)\n", g_fails);
    return 1;
}
