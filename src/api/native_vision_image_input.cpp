#include "host_vision_internal.h"

#include <brotensor/api.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace brovisionml::api {

namespace {

bool resolveTensorImageDims(const brotensor::Tensor& t, int hintW, int hintH,
                            int& outW, int& outH, std::string& err) {
    int npix = 0;
    if (t.cols == 4 && t.rows > 0 &&
        (t.dtype == brotensor::Dtype::INT8 || t.dtype == brotensor::Dtype::FP32)) {
        npix = t.rows;
    } else if (t.cols == 3 && t.rows > 0 && t.dtype == brotensor::Dtype::FP32) {
        npix = t.rows;
    } else if (t.rows == 3 && t.cols > 0 && t.dtype == brotensor::Dtype::FP32) {
        npix = t.cols;
    } else if (t.rows == 1 && t.cols > 0 && (t.cols % 3 == 0) &&
               t.dtype == brotensor::Dtype::FP32) {
        npix = t.cols / 3;
    } else {
        err = "GpuTensor image input must have shape [H*W, 4] ('u8'/'f32'), [H*W, 3] ('f32'), or [1, 3*H*W]/[3, H*W] ('f32')";
        return false;
    }

    if (hintW > 0 && hintH > 0) {
        if (hintW > 65536 || hintH > 65536 ||
            static_cast<int64_t>(hintW) * static_cast<int64_t>(hintH) != static_cast<int64_t>(npix)) {
            err = "GpuTensor pixel count does not match width*height";
            return false;
        }
        outW = hintW;
        outH = hintH;
        return true;
    }

    const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(npix))));
    if (side <= 0 || side > 65536 ||
        static_cast<int64_t>(side) * static_cast<int64_t>(side) != static_cast<int64_t>(npix)) {
        err = "GpuTensor image input requires { tensor, width, height } for non-square frames";
        return false;
    }
    outW = side;
    outH = side;
    return true;
}

}  // namespace

bool readImageOrTensorInput(Value val, ImageInput& out, Value* outTensorKeepAlive,
                            std::string& err, bool allow3chHost) {
    if (outTensorKeepAlive) *outTensorKeepAlive = ev::undefined();

    ev::Persistent vP(val);

    // 1. Direct GpuTensor handle or { tensor: GpuTensor, width, height }.
    brotensor::Tensor* tensor = brotensor::api::getTensorFromHandle(vP.get());
    ev::Persistent tensorHandle(tensor ? vP.get() : ev::undefined());
    int hintW = 0, hintH = 0;
    if (!tensor && ev::isObject(vP.get())) {
        Value tv = ev::getProperty(vP.get(), "tensor");
        tensor = brotensor::api::getTensorFromHandle(tv);
        if (tensor) {
            tensorHandle.set(tv);
            Value wv = ev::getProperty(vP.get(), "width");
            if (ev::isNumber(wv)) {
                double d = ev::toDouble(wv);
                if (std::isfinite(d) && d >= 1.0 && d <= 65536.0) hintW = static_cast<int>(d);
            }
            Value hv = ev::getProperty(vP.get(), "height");
            if (ev::isNumber(hv)) {
                double d = ev::toDouble(hv);
                if (std::isfinite(d) && d >= 1.0 && d <= 65536.0) hintH = static_cast<int>(d);
            }
        }
    }

    if (tensor) {
        int w = 0, h = 0;
        if (!resolveTensorImageDims(*tensor, hintW, hintH, w, h, err)) return false;
        out = ImageInput::from_tensor_ref(*tensor, w, h);
        if (outTensorKeepAlive) *outTensorKeepAlive = tensorHandle.get();
        return true;
    }

    // 2. Optional 3- or 4-channel host object ({ width, height, data|pixels, channels? }, e.g. OWLv2).
    if (allow3chHost && ev::isObject(vP.get())) {
        const double wd = optDouble(vP.get(), "width", 0.0);
        const double hd = optDouble(vP.get(), "height", 0.0);
        int channels = optInt(vP.get(), "channels", 0);
        if (wd >= 1.0 && hd >= 1.0 && wd <= 65536.0 && hd <= 65536.0) {
            Value dataVal = ev::getProperty(vP.get(), "data");
            if (ev::isUndefined(dataVal) || ev::isNull(dataVal)) {
                dataVal = ev::getProperty(vP.get(), "pixels");
            }
            const uint8_t* u8Data = nullptr;
            size_t u8Count = 0;
            if (readUint8Array(dataVal, u8Data, u8Count) && u8Data) {
                const int w = static_cast<int>(wd);
                const int h = static_cast<int>(hd);
                const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
                if (channels == 0) channels = u8Count >= n * 4 ? 4 : 3;
                if ((channels == 3 || channels == 4) && u8Count >= n * static_cast<size_t>(channels)) {
                    std::vector<uint8_t> buf(u8Data, u8Data + n * static_cast<size_t>(channels));
                    out = ImageInput::from_owned_host(std::move(buf), w, h, channels);
                    return true;
                }
            }
        }
    }

    // 3. Standard file path string or { width, height, data: Uint8Array|Uint8ClampedArray }.
    std::vector<uint8_t> rgba;
    int w = 0, h = 0;
    if (!readImageInput(vP.get(), rgba, w, h, err)) return false;
    out = ImageInput::from_owned_host(std::move(rgba), w, h, 4);
    return true;
}

VisionOutputMode parseVisionOutputMode(Value opts) {
    if (!ev::isObject(opts)) return VisionOutputMode::Host;
    ev::Persistent p(opts);
    Value ov = ev::getProperty(p.get(), "output");
    if (ev::isString(ov)) {
        const std::string mode = ev::toUtf8(ov);
        if (mode == "tensor") return VisionOutputMode::Tensor;
        if (mode == "both") return VisionOutputMode::Both;
        if (mode == "host") return VisionOutputMode::Host;
    }
    Value kv = ev::getProperty(p.get(), "keepTensor");
    if (!ev::isUndefined(kv) && !ev::isNull(kv) && ev::toBool(kv)) {
        return VisionOutputMode::Both;
    }
    return VisionOutputMode::Host;
}

}  // namespace brovisionml::api
