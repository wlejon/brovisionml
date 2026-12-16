// FaceTracker — bro.vision.loadFaceTracker and the FaceTracker class
// (detect / reset / dispose).

#include "host_vision_internal.h"

#include <brovisionml/face_tracker.h>

#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace brovisionml::api {

namespace {

inline constexpr uint32_t kHostFaceTrackerTag = 0x56464354u; // 'VFCT'

struct FaceTrackerWrapper {
    uint32_t tag = kHostFaceTrackerTag;
    std::unique_ptr<brovisionml::face::FaceTracker> tracker;
    brotensor::Device device = brotensor::Device::CPU;
    std::string path;
};

HostClass g_faceTrackerClass;

FaceTrackerWrapper* faceSelf(Value thisVal) {
    void* p = g_faceTrackerClass.unwrap(thisVal);
    if (!p) return nullptr;
    auto* w = static_cast<FaceTrackerWrapper*>(p);
    return w->tag == kHostFaceTrackerTag ? w : nullptr;
}

Value faceDetect(Value thisVal, std::span<const Value> args) {
    FaceTrackerWrapper* w = faceSelf(thisVal);
    if (!w) return ev::throwTypeError("FaceTracker.prototype.detect: not a FaceTracker instance");
    if (!w->tracker) return ev::throwError("FaceTracker.detect: model is disposed");
    if (args.empty()) return ev::throwTypeError("FaceTracker.detect(image, [opts]): image required");

    ev::Persistent arg0P(args[0]);
    ev::Persistent optsP(args.size() >= 2 ? args[1] : ev::undefined());
    bool forceDetect = false;
    if (ev::isObject(optsP.get())) {
        Value fd = ev::getProperty(optsP.get(), "forceDetect");
        if (ev::isBool(fd)) forceDetect = ev::toBool(fd);
    }

    std::string err;
    ImageInput input;
    if (!readImageOrTensorInput(arg0P.get(), input, nullptr, err, /*allow3chHost=*/true)) {
        return ev::throwTypeError("FaceTracker.detect: " + err);
    }

    brovisionml::face::FaceTrackingResult res;
    std::string runErr;
    if (!runVisionCpp(runErr, [&] {
            brotensor::DeviceScope scope(w->device);
            res = w->tracker->detect(input, forceDetect);
        })) {
        return ev::throwError("FaceTracker.detect failed: " + runErr);
    }

    const auto& names = w->tracker->blendshape_names();

    ObjectBuilder out;
    out.set("detected", res.detected);
    out.set("score", res.score);
    out.set("latencyMs", res.latency_ms);
    {
        ev::Persistent box(hostArrayOf(4, [&](size_t k) { return ev::fromDouble(res.bbox[k]); }));
        out.set("bbox", box.get());
    }
    if (res.detected && !res.landmarks.empty()) {
        out.set("landmarks", makeFloat32Array(res.landmarks.data(), res.landmarks.size()));
    } else {
        out.set("landmarks", makeFloat32Array(nullptr, 0));
    }
    out.set("blendshapes", makeFloat32Array(res.blendshapes.data(), res.blendshapes.size()));
    {
        ObjectBuilder bsMap;
        for (size_t i = 0; i < res.blendshapes.size() && i < names.size(); ++i) {
            bsMap.set(names[i].c_str(), res.blendshapes[i]);
        }
        out.set("blendshapeMap", bsMap.build());
    }
    {
        ObjectBuilder hp;
        hp.set("pitch", res.head_pose.pitch);
        hp.set("yaw", res.head_pose.yaw);
        hp.set("roll", res.head_pose.roll);
        hp.set("pitchDeg", res.head_pose.pitch_deg);
        hp.set("yawDeg", res.head_pose.yaw_deg);
        hp.set("rollDeg", res.head_pose.roll_deg);
        ev::Persistent tr(hostArrayOf(3, [&](size_t k) {
            return ev::fromDouble(res.head_pose.translation[k]);
        }));
        hp.set("translation", tr.get());
        hp.set("matrix", makeFloat32Array(res.head_pose.matrix.data(), res.head_pose.matrix.size()));
        out.set("headPose", hp.build());
    }
    {
        ObjectBuilder gaze;
        ev::Persistent lg(hostArrayOf(2, [&](size_t k) { return ev::fromDouble(res.left_eye_gaze[k]); }));
        ev::Persistent rg(hostArrayOf(2, [&](size_t k) { return ev::fromDouble(res.right_eye_gaze[k]); }));
        gaze.set("left", lg.get());
        gaze.set("right", rg.get());
        out.set("eyeGaze", gaze.build());
    }
    return out.build();
}

void decorateFaceTrackerProto(ObjectBuilder& proto) {
    proto.accessor("device", [](Value thisVal, std::span<const Value>) -> Value {
        FaceTrackerWrapper* w = faceSelf(thisVal);
        return ev::fromUtf8(w ? deviceName(w->device) : "CPU");
    });
    proto.accessor("blendshapeNames", [](Value thisVal, std::span<const Value>) -> Value {
        FaceTrackerWrapper* w = faceSelf(thisVal);
        if (!w || !w->tracker) return hostArrayOf(0, [](size_t) { return ev::undefined(); });
        const auto& names = w->tracker->blendshape_names();
        return hostArrayOf(names.size(), [&](size_t i) { return ev::fromUtf8(names[i]); });
    });
    proto.def("detect", 2, faceDetect);
    proto.def("reset", 0, [](Value thisVal, std::span<const Value>) -> Value {
        FaceTrackerWrapper* w = faceSelf(thisVal);
        if (!w) return ev::throwTypeError("FaceTracker.prototype.reset: not a FaceTracker instance");
        if (w->tracker) w->tracker->reset();
        return ev::undefined();
    });
    proto.def("dispose", 0, [](Value thisVal, std::span<const Value>) -> Value {
        FaceTrackerWrapper* w = faceSelf(thisVal);
        if (!w) return ev::throwTypeError("FaceTracker.prototype.dispose: not a FaceTracker instance");
        w->tracker.reset();
        return ev::undefined();
    });
}

} // namespace

void mountFaceTracker(ObjectBuilder& vision) {
    g_faceTrackerClass.install("FaceTracker", 0, nullptr, decorateFaceTrackerProto);

    vision.def("loadFaceTracker", 2, [](Value, std::span<const Value> args) -> Value {
        if (args.empty() || !ev::isString(args[0]))
            return ev::throwTypeError("bro.vision.loadFaceTracker: path is required (a directory)");
        const std::string path = resolvePath(ev::toUtf8(args[0]));
        if (PathRefusal r = checkReadAccess(path)) return throwRefusal(r);
        std::error_code ec;
        if (!std::filesystem::is_directory(path, ec))
            return ev::throwError("loadFaceTracker failed: model dir not found: " + path);

        ev::Persistent optsP(args.size() > 1 ? args[1] : ev::undefined());
        brotensor::Device dev = brotensor::Device::CPU;
        Value thrown;
        if (!resolveDevice("bro.vision.loadFaceTracker", optsP.get(), dev, thrown))
            return thrown;

        brovisionml::face::FaceTrackerConfig cfg;
        if (ev::isObject(optsP.get())) {
            cfg.min_detection_confidence = optFloat(optsP.get(), "minDetectionConfidence", cfg.min_detection_confidence);
            cfg.min_presence_confidence = optFloat(optsP.get(), "minPresenceConfidence", cfg.min_presence_confidence);
            Value ut = ev::getProperty(optsP.get(), "useTemporalRoi");
            if (ev::isBool(ut)) cfg.use_temporal_roi = ev::toBool(ut);
        }

        auto w = std::make_unique<FaceTrackerWrapper>();
        w->path = path;
        w->device = dev;
        std::string loadErr;
        if (!runVisionCpp(loadErr, [&] {
                w->tracker = std::make_unique<brovisionml::face::FaceTracker>(cfg);
                w->tracker->load(path);
                w->tracker->to(dev);
            })) {
            return ev::throwError("loadFaceTracker failed: " + loadErr);
        }
        return g_faceTrackerClass.createInstance(std::move(w));
    });
    vision.set("FaceTracker", g_faceTrackerClass.constructor());
}

} // namespace brovisionml::api
