#pragma once

// Real-time face, 478-point 3D landmark (incl. irises), 6-DoF head pose,
// eye gaze, and 52 ARKit blendshape tracker over brotensor (Vulkan/CUDA/Metal/CPU).
//
// Weights are converted from Google MediaPipe `face_landmarker.task` (Apache-2.0)
// via `scripts/convert-face-landmarker.py` into `config.json` + `model.safetensors`.

#include "brovisionml/image_input.h"
#include "brotensor/tensor.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brovisionml::face {

inline constexpr int kNumLandmarks = 478;
inline constexpr int kNumBlendshapes = 52;

struct FaceTrackerConfig {
    float min_detection_confidence = 0.5f;
    float min_presence_confidence = 0.5f;
    bool  use_temporal_roi = true;
};

struct FaceHeadPose {
    float pitch = 0.0f;       // radians (+ = look up)
    float yaw = 0.0f;         // radians (+ = turn right)
    float roll = 0.0f;        // radians (+ = tilt right)
    float pitch_deg = 0.0f;
    float yaw_deg = 0.0f;
    float roll_deg = 0.0f;
    std::array<float, 3> translation = {0.0f, 0.0f, 0.0f};
    std::array<float, 16> matrix = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    }; // row-major 4x4 transformation matrix (canonical -> camera)
};

struct FaceTrackingResult {
    bool  detected = false;
    float score = 0.0f;
    std::array<float, 4> bbox = {0.0f, 0.0f, 0.0f, 0.0f}; // normalized [x, y, w, h]
    // 478 * 3 floats: normalized [x, y, z] in image coordinates (z scaled like x).
    std::vector<float> landmarks;
    std::array<float, kNumBlendshapes> blendshapes{};
    FaceHeadPose head_pose;
    std::array<float, 2> left_eye_gaze = {0.0f, 0.0f};  // normalized [-1, 1] (x, y)
    std::array<float, 2> right_eye_gaze = {0.0f, 0.0f}; // normalized [-1, 1] (x, y)
    double latency_ms = 0.0;
};

class FaceTracker {
public:
    explicit FaceTracker(FaceTrackerConfig cfg = {});
    ~FaceTracker();
    FaceTracker(FaceTracker&&) noexcept;
    FaceTracker& operator=(FaceTracker&&) noexcept;

    /// Load from a directory containing `config.json` and `model.safetensors`.
    void load(const std::string& dir);

    /// Move CNN weights to `dev` (Vulkan / CUDA / Metal / CPU).
    void to(brotensor::Device dev);
    brotensor::Device device() const;

    const FaceTrackerConfig& config() const { return cfg_; }
    const std::vector<std::string>& blendshape_names() const;

    /// Reset temporal ROI tracking state (next call runs full BlazeFace detection).
    void reset();

    /// Run end-to-end face detection -> 478 landmarks -> 52 blendshapes -> 3D head pose.
    /// `channels` must be 3 (RGB) or 4 (RGBA).
    FaceTrackingResult detect(const uint8_t* pixels, int width, int height,
                              int channels, bool force_detect = false);
    FaceTrackingResult detect(const ImageInput& img, bool force_detect = false);

private:
    struct Impl;
    FaceTrackerConfig cfg_;
    std::unique_ptr<Impl> impl_;
};

} // namespace brovisionml::face
