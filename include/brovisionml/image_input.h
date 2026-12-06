#pragma once

// Unified image input for brovisionml models: carries either host-resident
// 8-bit interleaved pixels (RGB/RGBA/gray) OR a device/host `brotensor::Tensor`
// so callers holding a GPU frame (e.g. `scene.captureTensor()`, `brodiffusion`
// `outputTensor: true`, or a `GpuTensor`) run preprocessing and inference end-to-end
// on the compute device without round-tripping pixels through CPU RGBA8.

#include "brotensor/tensor.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace brovisionml {

struct ImageInput {
    int width = 0;
    int height = 0;
    int channels = 4;  // 1/3/4 for host bytes; inferred from tensor layout when tensor != nullptr

    // Host pixel path (non-owning pointer or moved-in owned buffer).
    const std::uint8_t* host_pixels = nullptr;
    std::vector<std::uint8_t> owned_host;

    // Tensor path (non-owning pointer or moved-in owned tensor).
    // Accepted tensor layouts:
    //   - [H * W, 4] Dtype::INT8 : unsigned RGBA8 bytes [0..255]
    //   - [H * W, 4] Dtype::FP32 : RGBA floats in [0.0f, 1.0f]
    //   - [H * W, 3] Dtype::FP32 : RGB floats in [0.0f, 1.0f]
    //   - [1, 3 * H * W] or [3, H * W] Dtype::FP32 : planar RGB in [0.0f, 1.0f]
    const brotensor::Tensor* tensor = nullptr;
    brotensor::Tensor owned_tensor;

    ImageInput() = default;
    ImageInput(const ImageInput&) = delete;
    ImageInput& operator=(const ImageInput&) = delete;

    ImageInput(ImageInput&& o) noexcept
        : width(o.width),
          height(o.height),
          channels(o.channels),
          host_pixels(o.host_pixels),
          owned_host(std::move(o.owned_host)),
          tensor(o.tensor),
          owned_tensor(std::move(o.owned_tensor)) {
        if (!owned_host.empty()) host_pixels = owned_host.data();
        if (owned_tensor.data != nullptr) tensor = &owned_tensor;
        o.host_pixels = nullptr;
        o.tensor = nullptr;
    }

    ImageInput& operator=(ImageInput&& o) noexcept {
        if (this == &o) return *this;
        width = o.width;
        height = o.height;
        channels = o.channels;
        host_pixels = o.host_pixels;
        owned_host = std::move(o.owned_host);
        tensor = o.tensor;
        owned_tensor = std::move(o.owned_tensor);
        if (!owned_host.empty()) host_pixels = owned_host.data();
        if (owned_tensor.data != nullptr) tensor = &owned_tensor;
        o.host_pixels = nullptr;
        o.tensor = nullptr;
        return *this;
    }

    static ImageInput from_host(const std::uint8_t* px, int w, int h, int ch = 4) {
        ImageInput in;
        in.width = w;
        in.height = h;
        in.channels = ch;
        in.host_pixels = px;
        return in;
    }

    static ImageInput from_owned_host(std::vector<std::uint8_t>&& px, int w, int h, int ch = 4) {
        ImageInput in;
        in.width = w;
        in.height = h;
        in.channels = ch;
        in.owned_host = std::move(px);
        in.host_pixels = in.owned_host.data();
        return in;
    }

    static ImageInput from_tensor_ref(const brotensor::Tensor& t, int w, int h) {
        ImageInput in;
        in.width = w;
        in.height = h;
        in.channels = (t.cols == 3) ? 3 : 4;
        in.tensor = &t;
        return in;
    }

    static ImageInput from_owned_tensor(brotensor::Tensor&& t, int w, int h) {
        ImageInput in;
        in.width = w;
        in.height = h;
        in.channels = (t.cols == 3) ? 3 : 4;
        in.owned_tensor = std::move(t);
        in.tensor = &in.owned_tensor;
        return in;
    }

    bool is_tensor() const noexcept { return tensor != nullptr && tensor->data != nullptr; }
    bool is_host() const noexcept { return host_pixels != nullptr && width > 0 && height > 0; }
    bool valid() const noexcept { return width > 0 && height > 0 && (is_tensor() || is_host()); }
};

// Materializes host RGBA8 bytes (width * height * 4) from any ImageInput.
// Intended strictly for CPU-only consumers (e.g. building a CPU RGBA cutout
// ImageBitmap after BiRefNet inference or tiled CPU fallback).
void extract_rgba8_host(const ImageInput& in, std::vector<std::uint8_t>& out_rgba);

}  // namespace brovisionml
