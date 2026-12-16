#include "brovisionml/face_tracker.h"
#include "face_graph.h"

#include "brotensor/json.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace brovisionml::face {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct BlazeAnchor {
    float cx, cy;
};

std::vector<BlazeAnchor> generateBlazeFaceAnchors() {
    // MediaPipe BlazeFace short-range 128x128 SSD anchors:
    //   16x16 grid x 2 anchors = 512
    //    8x8  grid x 6 anchors = 384 -> total 896
    std::vector<BlazeAnchor> anchors;
    anchors.reserve(896);
    const int grids[2] = {16, 8};
    const int per_cell[2] = {2, 6};
    for (int g = 0; g < 2; ++g) {
        int gs = grids[g];
        int pc = per_cell[g];
        for (int y = 0; y < gs; ++y) {
            for (int x = 0; x < gs; ++x) {
                float cx = (x + 0.5f) / static_cast<float>(gs);
                float cy = (y + 0.5f) / static_cast<float>(gs);
                for (int k = 0; k < pc; ++k) anchors.push_back({cx, cy});
            }
        }
    }
    return anchors;
}

struct FaceDet {
    float score = 0.0f;
    float cx = 0.0f, cy = 0.0f, w = 0.0f, h = 0.0f;
    float kps[6][2]{}; // 0=right_eye, 1=left_eye, 2=nose, 3=mouth, 4=right_ear, 5=left_ear
};

float detIou(const FaceDet& a, const FaceDet& b) {
    float ax1 = a.cx - a.w * 0.5f, ay1 = a.cy - a.h * 0.5f;
    float ax2 = a.cx + a.w * 0.5f, ay2 = a.cy + a.h * 0.5f;
    float bx1 = b.cx - b.w * 0.5f, by1 = b.cy - b.h * 0.5f;
    float bx2 = b.cx + b.w * 0.5f, by2 = b.cy + b.h * 0.5f;
    float ix = std::max(0.0f, std::min(ax2, bx2) - std::max(ax1, bx1));
    float iy = std::max(0.0f, std::min(ay2, by2) - std::max(ay1, by1));
    float inter = ix * iy;
    float uni = a.w * a.h + b.w * b.h - inter;
    return uni > 1e-6f ? inter / uni : 0.0f;
}

struct RotatedRoi {
    float cx = 0.5f;  // normalized image coords [0,1]
    float cy = 0.5f;
    float size = 0.5f; // square side length in pixel space
    float rot = 0.0f;  // radians
    bool  valid = false;
};

// Bilinear sample from RGB/RGBA uint8 image, returning [0..255] per channel.
void sampleBilinear(const uint8_t* px, int w, int h, int ch, float fx, float fy, float out[3]) {
    if (fx < 0.0f || fy < 0.0f || fx >= static_cast<float>(w) || fy >= static_cast<float>(h)) {
        out[0] = out[1] = out[2] = 0.0f;
        return;
    }
    int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, w - 1);
    int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, h - 1);
    int x1 = std::min(x0 + 1, w - 1);
    int y1 = std::min(y0 + 1, h - 1);
    float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
    float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);

    const uint8_t* p00 = px + (static_cast<size_t>(y0) * w + x0) * ch;
    const uint8_t* p10 = px + (static_cast<size_t>(y0) * w + x1) * ch;
    const uint8_t* p01 = px + (static_cast<size_t>(y1) * w + x0) * ch;
    const uint8_t* p11 = px + (static_cast<size_t>(y1) * w + x1) * ch;
    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    for (int c = 0; c < 3; ++c) {
        out[c] = p00[c] * w00 + p10[c] * w10 + p01[c] * w01 + p11[c] * w11;
    }
}

// Weighted 3D Procrustes / Kabsch via iterative Jacobi eigendecomposition of Horn's 4x4 matrix.
// Finds rotation R (3x3) and scale s such that s * R * canonical + t ~= detected.
void solveWeightedProcrustes(const std::vector<std::array<float, 3>>& canonical,
                             const std::vector<std::pair<int, float>>& basis,
                             const std::vector<float>& landmarks_xyz,
                             int img_w, int img_h,
                             FaceHeadPose& out) {
    if (canonical.size() < 468 || basis.empty() || landmarks_xyz.size() < 468 * 3) return;

    const float aspect = static_cast<float>(img_h) / std::max(1, img_w);
    // Compute weighted centroids (convert image landmarks to right-handed metric-like coords:
    // x right, y up, z toward camera — matching MediaPipe's canonical face mesh convention).
    double wsum = 0.0;
    double mc[3] = {0, 0, 0};
    double md[3] = {0, 0, 0};
    std::vector<std::array<double, 3>> pts_c;
    std::vector<std::array<double, 3>> pts_d;
    std::vector<double> ws;
    pts_c.reserve(basis.size());
    pts_d.reserve(basis.size());
    ws.reserve(basis.size());

    for (const auto& [idx, w] : basis) {
        if (idx < 0 || idx >= 468 || w <= 0.0f) continue;
        std::array<double, 3> c = {canonical[idx][0], canonical[idx][1], canonical[idx][2]};
        // Normalized image [0..1] -> centered right-handed (x right, y up, z out of screen)
        double dx = (landmarks_xyz[static_cast<size_t>(idx) * 3 + 0] - 0.5);
        double dy = -(landmarks_xyz[static_cast<size_t>(idx) * 3 + 1] - 0.5) * aspect;
        double dz = -landmarks_xyz[static_cast<size_t>(idx) * 3 + 2];
        std::array<double, 3> d = {dx, dy, dz};
        pts_c.push_back(c);
        pts_d.push_back(d);
        ws.push_back(w);
        wsum += w;
        for (int k = 0; k < 3; ++k) {
            mc[k] += w * c[k];
            md[k] += w * d[k];
        }
    }
    if (wsum <= 1e-9 || pts_c.size() < 4) return;
    for (int k = 0; k < 3; ++k) {
        mc[k] /= wsum;
        md[k] /= wsum;
    }

    // Cross-covariance S = sum_i w_i * (c_i - mc) * (d_i - md)^T
    double S[3][3] = {};
    double var_c = 0.0;
    for (size_t i = 0; i < pts_c.size(); ++i) {
        double pc[3] = {pts_c[i][0] - mc[0], pts_c[i][1] - mc[1], pts_c[i][2] - mc[2]};
        double pd[3] = {pts_d[i][0] - md[0], pts_d[i][1] - md[1], pts_d[i][2] - md[2]};
        var_c += ws[i] * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                S[r][c] += ws[i] * pc[r] * pd[c];
    }

    // Horn's 4x4 symmetric matrix N whose principal eigenvector is the optimal unit quaternion (w, x, y, z)
    double Sxx = S[0][0], Sxy = S[0][1], Sxz = S[0][2];
    double Syx = S[1][0], Syy = S[1][1], Syz = S[1][2];
    double Szx = S[2][0], Szy = S[2][1], Szz = S[2][2];
    double N[4][4] = {
        { Sxx + Syy + Szz,  Syz - Szy,        Szx - Sxz,        Sxy - Syx       },
        { Syz - Szy,        Sxx - Syy - Szz,  Sxy + Syx,        Szx + Sxz       },
        { Szx - Sxz,        Sxy + Syx,       -Sxx + Syy - Szz,  Syz + Szy       },
        { Sxy - Syx,        Szx + Sxz,        Syz + Szy,       -Sxx - Syy + Szz },
    };

    // Cyclic Jacobi eigensolver on 4x4 symmetric N
    double V[4][4] = {{1,0,0,0}, {0,1,0,0}, {0,0,1,0}, {0,0,0,1}};
    for (int sweep = 0; sweep < 24; ++sweep) {
        for (int p = 0; p < 4; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                double apq = N[p][q];
                if (std::fabs(apq) < 1e-12) continue;
                double tau = (N[q][q] - N[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                double app = N[p][p], aqq = N[q][q];
                N[p][p] = app - t * apq;
                N[q][q] = aqq + t * apq;
                N[p][q] = N[q][p] = 0.0;
                for (int r = 0; r < 4; ++r) {
                    if (r == p || r == q) continue;
                    double arp = N[r][p], arq = N[r][q];
                    N[r][p] = N[p][r] = c * arp - s * arq;
                    N[r][q] = N[q][r] = s * arp + c * arq;
                }
                for (int r = 0; r < 4; ++r) {
                    double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }

    int best = 0;
    for (int i = 1; i < 4; ++i) if (N[i][i] > N[best][best]) best = i;
    double qw = V[0][best], qx = V[1][best], qy = V[2][best], qz = V[3][best];
    double qn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (qn > 1e-12) { qw /= qn; qx /= qn; qy /= qn; qz /= qn; }

    // Rotation matrix R (row-major) from unit quaternion (qw, qx, qy, qz)
    double R[3][3] = {
        {1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw),       2.0 * (qx * qz + qy * qw)},
        {2.0 * (qx * qy + qz * qw),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)},
        {2.0 * (qx * qz - qy * qw),       2.0 * (qy * qz + qx * qw),       1.0 - 2.0 * (qx * qx + qy * qy)},
    };

    // Scale = trace(R * S) / var_c
    double tr = 0.0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            tr += R[r][c] * S[c][r];
    double scale = (var_c > 1e-12) ? (tr / var_c) : 1.0;

    // Fill 4x4 row-major matrix (pure rotation + metric translation estimate)
    out.matrix = {
        static_cast<float>(R[0][0]), static_cast<float>(R[0][1]), static_cast<float>(R[0][2]), static_cast<float>(md[0] / std::max(scale, 1e-4)),
        static_cast<float>(R[1][0]), static_cast<float>(R[1][1]), static_cast<float>(R[1][2]), static_cast<float>(md[1] / std::max(scale, 1e-4)),
        static_cast<float>(R[2][0]), static_cast<float>(R[2][1]), static_cast<float>(R[2][2]), static_cast<float>(-60.0),
        0.0f, 0.0f, 0.0f, 1.0f,
    };
    out.translation = {out.matrix[3], out.matrix[7], out.matrix[11]};

    // Extract standard YXZ/XYZ head Euler angles (pitch = X, yaw = Y, roll = Z)
    // R = Rz(roll) * Rx(pitch) * Ry(yaw) -> sy = R[0][2], pitch = asin(-R[1][2]), roll = atan2(R[1][0], R[1][1])
    double pitch = std::asin(std::clamp(-R[2][1], -1.0, 1.0));
    double yaw   = std::atan2(R[2][0], R[2][2]);
    double roll  = std::atan2(R[0][1], R[1][1]);
    out.pitch = static_cast<float>(pitch);
    out.yaw   = static_cast<float>(yaw);
    out.roll  = static_cast<float>(roll);
    out.pitch_deg = out.pitch * (180.0f / kPi);
    out.yaw_deg   = out.yaw   * (180.0f / kPi);
    out.roll_deg  = out.roll  * (180.0f / kPi);
}

void computeEyeGaze(const std::vector<float>& lm, std::array<float, 2>& leftGaze,
                    std::array<float, 2>& rightGaze) {
    if (lm.size() < 478 * 3) return;
    auto pt = [&](int i) -> std::pair<float, float> {
        return {lm[static_cast<size_t>(i) * 3 + 0], lm[static_cast<size_t>(i) * 3 + 1]};
    };
    // Right eye in image (viewer's left): corners 33 (outer), 133 (inner), top 159, bot 145, iris 468
    auto evalEye = [&](int outer, int inner, int top, int bot, int iris) -> std::array<float, 2> {
        auto [ox, oy] = pt(outer);
        auto [ix, iy] = pt(inner);
        auto [tx, ty] = pt(top);
        auto [bx, by] = pt(bot);
        auto [cx, cy] = pt(iris);
        float mx = 0.5f * (ox + ix);
        float my = 0.5f * (ty + by);
        float halfW = std::max(0.5f * std::hypot(ix - ox, iy - oy), 1e-4f);
        float halfH = std::max(0.5f * std::hypot(bx - tx, by - ty), 1e-4f);
        float gx = std::clamp((cx - mx) / halfW, -1.0f, 1.0f);
        float gy = std::clamp((cy - my) / halfH, -1.0f, 1.0f);
        return {gx, gy};
    };
    rightGaze = evalEye(33, 133, 159, 145, 468);
    leftGaze  = evalEye(263, 362, 386, 374, 473);
}

} // namespace

struct FaceTracker::Impl {
    brotensor::Device device = brotensor::Device::CPU;
    CnnGraph detector;
    CnnGraph landmarks;
    BlendshapeMixer blendshapes;
    std::vector<BlazeAnchor> anchors;
    std::vector<std::array<float, 3>> canonical_xyz;
    std::vector<std::pair<int, float>> procrustes_basis;
    RotatedRoi prev_roi;
    bool loaded = false;

    RotatedRoi runBlazeFace(const uint8_t* px, int w, int h, int ch, float min_score) const {
        // Letterbox to 128x128 preserving aspect ratio, normalized to [-1, 1].
        constexpr int S = 128;
        const float scale = std::min(static_cast<float>(S) / w, static_cast<float>(S) / h);
        const float new_w = w * scale;
        const float new_h = h * scale;
        const float pad_x = (S - new_w) * 0.5f;
        const float pad_y = (S - new_h) * 0.5f;

        std::vector<float> buf(3 * S * S, 0.0f);
        for (int y = 0; y < S; ++y) {
            float sy = (y + 0.5f - pad_y) / scale - 0.5f;
            for (int x = 0; x < S; ++x) {
                float sx = (x + 0.5f - pad_x) / scale - 0.5f;
                float rgb[3];
                sampleBilinear(px, w, h, ch, sx, sy, rgb);
                const size_t idx = static_cast<size_t>(y) * S + x;
                buf[0 * S * S + idx] = rgb[0] / 127.5f - 1.0f;
                buf[1 * S * S + idx] = rgb[1] / 127.5f - 1.0f;
                buf[2 * S * S + idx] = rgb[2] / 127.5f - 1.0f;
            }
        }

        brotensor::DeviceScope scope(device);
        brotensor::Tensor x = brotensor::Tensor::from_host(buf.data(), 1, 3 * S * S);
        auto outs = detector.run(x, device);
        if (outs.size() < 2) return {};
        const auto& regs = outs[0];   // 896 * 16
        const auto& scores = outs[1]; // 896

        std::vector<FaceDet> cands;
        for (size_t i = 0; i < anchors.size(); ++i) {
            float raw_s = std::clamp(scores[i], -100.0f, 100.0f);
            float prob = 1.0f / (1.0f + std::exp(-raw_s));
            if (prob < min_score) continue;
            const float* r = regs.data() + i * 16;
            FaceDet d;
            d.score = prob;
            d.cx = r[0] / 128.0f + anchors[i].cx;
            d.cy = r[1] / 128.0f + anchors[i].cy;
            d.w  = r[2] / 128.0f;
            d.h  = r[3] / 128.0f;
            for (int k = 0; k < 6; ++k) {
                d.kps[k][0] = r[4 + k * 2 + 0] / 128.0f + anchors[i].cx;
                d.kps[k][1] = r[4 + k * 2 + 1] / 128.0f + anchors[i].cy;
            }
            cands.push_back(d);
        }
        if (cands.empty()) return {};

        std::sort(cands.begin(), cands.end(),
                  [](const FaceDet& a, const FaceDet& b) {
                      const bool na = std::isnan(a.score), nb = std::isnan(b.score);
                      if (na != nb) return !na;
                      if (na) return false;
                      return a.score > b.score;
                  });

        // Weighted NMS on top cluster
        FaceDet best{};
        float wsum = 0.0f;
        const FaceDet& seed = cands[0];
        for (const auto& c : cands) {
            if (detIou(seed, c) < 0.3f) continue;
            float wt = c.score;
            wsum += wt;
            best.cx += c.cx * wt;
            best.cy += c.cy * wt;
            best.w  += c.w * wt;
            best.h  += c.h * wt;
            for (int k = 0; k < 6; ++k) {
                best.kps[k][0] += c.kps[k][0] * wt;
                best.kps[k][1] += c.kps[k][1] * wt;
            }
        }
        if (wsum <= 0.0f) return {};
        best.score = seed.score;
        best.cx /= wsum; best.cy /= wsum; best.w /= wsum; best.h /= wsum;
        for (int k = 0; k < 6; ++k) {
            best.kps[k][0] /= wsum;
            best.kps[k][1] /= wsum;
        }

        // Un-letterbox from [0..1] padded 128x128 back to image pixels
        auto unpadX = [&](float nx) { return (nx * S - pad_x) / scale; };
        auto unpadY = [&](float ny) { return (ny * S - pad_y) / scale; };
        float bx = unpadX(best.cx);
        float by = unpadY(best.cy);
        float bw = (best.w * S) / scale;
        float bh = (best.h * S) / scale;
        float ex0 = unpadX(best.kps[0][0]), ey0 = unpadY(best.kps[0][1]);
        float ex1 = unpadX(best.kps[1][0]), ey1 = unpadY(best.kps[1][1]);

        RotatedRoi roi;
        roi.cx = bx / static_cast<float>(w);
        roi.cy = by / static_cast<float>(h);
        roi.size = std::max(bw, bh) * 1.5f;
        roi.rot = std::atan2(ey1 - ey0, ex1 - ex0);
        roi.valid = (roi.size >= 8.0f);
        return roi;
    }

    RotatedRoi roiFromLandmarks(const std::vector<float>& lm, int w, int h) const {
        float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f;
        for (int i = 0; i < 468; ++i) {
            float px = lm[static_cast<size_t>(i) * 3 + 0] * w;
            float py = lm[static_cast<size_t>(i) * 3 + 1] * h;
            min_x = std::min(min_x, px);
            max_x = std::max(max_x, px);
            min_y = std::min(min_y, py);
            max_y = std::max(max_y, py);
        }
        float ex0 = lm[33 * 3 + 0] * w, ey0 = lm[33 * 3 + 1] * h;
        float ex1 = lm[263 * 3 + 0] * w, ey1 = lm[263 * 3 + 1] * h;
        RotatedRoi roi;
        roi.cx = 0.5f * (min_x + max_x) / static_cast<float>(w);
        roi.cy = 0.5f * (min_y + max_y) / static_cast<float>(h);
        roi.size = std::max(max_x - min_x, max_y - min_y) * 1.5f;
        roi.rot = std::atan2(ey1 - ey0, ex1 - ex0);
        roi.valid = (roi.size >= 8.0f);
        return roi;
    }
};

FaceTracker::FaceTracker(FaceTrackerConfig cfg) : cfg_(cfg), impl_(std::make_unique<Impl>()) {
    impl_->anchors = generateBlazeFaceAnchors();
}

FaceTracker::~FaceTracker() = default;
FaceTracker::FaceTracker(FaceTracker&&) noexcept = default;
FaceTracker& FaceTracker::operator=(FaceTracker&&) noexcept = default;

void FaceTracker::load(const std::string& dir) {
    std::string cfgPath = dir + "/config.json";
    std::string stPath = dir + "/model.safetensors";

    std::ifstream f(cfgPath);
    if (!f) throw std::runtime_error("FaceTracker: cannot open " + cfgPath);
    std::ostringstream ss;
    ss << f.rdbuf();
    auto root = brotensor::json::parse(ss.str());

    auto st = brotensor::safetensors::File::open(stPath);
    impl_->detector.load(root.at("detector"), st);
    impl_->landmarks.load(root.at("landmarks"), st);
    impl_->blendshapes.load(root.at("blendshapes"), st);

    impl_->canonical_xyz.clear();
    impl_->procrustes_basis.clear();
    if (root.contains("geometry")) {
        const auto& geo = root.at("geometry");
        if (geo.contains("canonical_xyz")) {
            for (const auto& pt : geo.at("canonical_xyz").as_array()) {
                const auto& a = pt.as_array();
                if (a.size() < 3) {
                    throw std::runtime_error("FaceTracker: canonical_xyz entry has fewer than 3 elements");
                }
                impl_->canonical_xyz.push_back({
                    static_cast<float>(a[0].as_number()),
                    static_cast<float>(a[1].as_number()),
                    static_cast<float>(a[2].as_number()),
                });
            }
        }
        if (geo.contains("procrustes_basis")) {
            for (const auto& entry : geo.at("procrustes_basis").as_array()) {
                const auto& a = entry.as_array();
                if (a.size() < 2) {
                    throw std::runtime_error("FaceTracker: procrustes_basis entry has fewer than 2 elements");
                }
                impl_->procrustes_basis.push_back({
                    static_cast<int>(a[0].as_number()),
                    static_cast<float>(a[1].as_number()),
                });
            }
        }
    }
    impl_->loaded = true;
}

void FaceTracker::to(brotensor::Device dev) {
    impl_->device = dev;
    if (impl_->loaded) {
        impl_->detector.to(dev);
        impl_->landmarks.to(dev);
    }
}

brotensor::Device FaceTracker::device() const { return impl_->device; }

const std::vector<std::string>& FaceTracker::blendshape_names() const {
    return impl_->blendshapes.names;
}

void FaceTracker::reset() { impl_->prev_roi = {}; }

FaceTrackingResult FaceTracker::detect(const uint8_t* pixels, int width, int height,
                                       int channels, bool force_detect) {
    FaceTrackingResult res;
    if (!impl_->loaded || !pixels || width <= 0 || height <= 0 || (channels != 3 && channels != 4)) {
        return res;
    }

    auto t0 = std::chrono::steady_clock::now();

    auto runLandmarks = [&](const RotatedRoi& roi, FaceTrackingResult& out) -> bool {
        if (!roi.valid) return false;
        constexpr int S = 256;
        const float cx_px = roi.cx * width;
        const float cy_px = roi.cy * height;
        const float cos_r = std::cos(roi.rot);
        const float sin_r = std::sin(roi.rot);
        const float step = roi.size / static_cast<float>(S);

        std::vector<float> buf(3 * S * S);
        for (int y = 0; y < S; ++y) {
            float dy = (y + 0.5f - S * 0.5f) * step;
            for (int x = 0; x < S; ++x) {
                float dx = (x + 0.5f - S * 0.5f) * step;
                float sx = cx_px + cos_r * dx - sin_r * dy;
                float sy = cy_px + sin_r * dx + cos_r * dy;
                float rgb[3];
                sampleBilinear(pixels, width, height, channels, sx, sy, rgb);
                const size_t idx = static_cast<size_t>(y) * S + x;
                buf[0 * S * S + idx] = rgb[0] / 255.0f;
                buf[1 * S * S + idx] = rgb[1] / 255.0f;
                buf[2 * S * S + idx] = rgb[2] / 255.0f;
            }
        }

        brotensor::DeviceScope scope(impl_->device);
        brotensor::Tensor x = brotensor::Tensor::from_host(buf.data(), 1, 3 * S * S);
        auto outs = impl_->landmarks.run(x, impl_->device);
        if (outs.size() < 2 || outs[0].size() < kNumLandmarks * 3) return false;

        // Identity_1 (outs[1]) is the face presence logit; Identity_2 (outs[2]) is an auxiliary head.
        float presence = 1.0f / (1.0f + std::exp(-std::clamp(outs[1][0], -50.0f, 50.0f)));
        out.score = presence;
        if (presence < cfg_.min_presence_confidence) return false;

        out.landmarks.resize(kNumLandmarks * 3);
        const auto& raw = outs[0];
        float min_x = 1.0f, min_y = 1.0f, max_x = 0.0f, max_y = 0.0f;
        for (int i = 0; i < kNumLandmarks; ++i) {
            float lx = (raw[static_cast<size_t>(i) * 3 + 0] - S * 0.5f) * step;
            float ly = (raw[static_cast<size_t>(i) * 3 + 1] - S * 0.5f) * step;
            float lz = raw[static_cast<size_t>(i) * 3 + 2] * step;
            float gx = (cx_px + cos_r * lx - sin_r * ly) / static_cast<float>(width);
            float gy = (cy_px + sin_r * lx + cos_r * ly) / static_cast<float>(height);
            float gz = lz / static_cast<float>(width);
            out.landmarks[static_cast<size_t>(i) * 3 + 0] = gx;
            out.landmarks[static_cast<size_t>(i) * 3 + 1] = gy;
            out.landmarks[static_cast<size_t>(i) * 3 + 2] = gz;
            if (i < 468) {
                min_x = std::min(min_x, gx);
                max_x = std::max(max_x, gx);
                min_y = std::min(min_y, gy);
                max_y = std::max(max_y, gy);
            }
        }
        out.bbox = {min_x, min_y, std::max(0.0f, max_x - min_x), std::max(0.0f, max_y - min_y)};
        out.blendshapes = impl_->blendshapes.predict(out.landmarks, width, height);
        solveWeightedProcrustes(impl_->canonical_xyz, impl_->procrustes_basis,
                                out.landmarks, width, height, out.head_pose);
        computeEyeGaze(out.landmarks, out.left_eye_gaze, out.right_eye_gaze);
        out.detected = true;
        return true;
    };

    bool ok = false;
    if (!force_detect && cfg_.use_temporal_roi && impl_->prev_roi.valid) {
        ok = runLandmarks(impl_->prev_roi, res);
    }
    if (!ok) {
        RotatedRoi det_roi = impl_->runBlazeFace(pixels, width, height, channels,
                                                 cfg_.min_detection_confidence);
        if (det_roi.valid) {
            ok = runLandmarks(det_roi, res);
        }
    }

    if (ok && cfg_.use_temporal_roi) {
        impl_->prev_roi = impl_->roiFromLandmarks(res.landmarks, width, height);
    } else if (!ok) {
        impl_->prev_roi = {};
    }

    auto t1 = std::chrono::steady_clock::now();
    res.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

FaceTrackingResult FaceTracker::detect(const ImageInput& img, bool force_detect) {
    if (!img.host_pixels || img.width <= 0 || img.height <= 0) return {};
    return detect(img.host_pixels, img.width, img.height, img.channels, force_detect);
}

} // namespace brovisionml::face
