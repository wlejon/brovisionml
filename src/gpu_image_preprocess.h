#pragma once

// GPU-resident image preprocessing for brovisionml models (Vulkan SPIR-V,
// CUDA PTX, Metal MSL, and CPU fallback). Converts `ImageInput` (including
// device-resident `brotensor::Tensor` frames) into model-ready NCHW FP32
// tensors directly on the compute device with zero CPU pixel download.

#include "brovisionml/dsine_preprocess.h"
#include "brovisionml/hed_preprocess.h"
#include "brovisionml/image_input.h"
#include "brovisionml/lineart_preprocess.h"
#include "brovisionml/openpose_preprocess.h"
#include "brovisionml/owlv2.h"
#include "brovisionml/sam_preprocess.h"

#include <brotensor/tensor.h>

#include <vector>

namespace brovisionml::detail {
struct MirAuditShader;
}

namespace brovisionml::gpu_preproc {

inline constexpr float kImageNetMean[3] = {0.485f, 0.456f, 0.406f};
inline constexpr float kImageNetStd[3]  = {0.229f, 0.224f, 0.225f};

inline constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
inline constexpr float kClipStd[3]  = {0.26862954f, 0.26130258f, 0.27577711f};

// Convert any ImageInput to contiguous planar NCHW (1, 3 * H * W) FP32 on `dev`.
// If `range_255` is true, values lie in [0, 255]; otherwise in [0, 1].
// `composite_white` composites 4-channel RGBA over white (255 or 1.0).
// `bgr` reorders channels from RGB to BGR.
brotensor::Tensor to_planar_rgb_f32(const ImageInput& in, brotensor::Device dev,
                                    bool range_255,
                                    bool composite_white = false,
                                    bool bgr = false);

// Apply (x - mean[c]) / std[c] to planar (1, 3 * H * W) FP32 on `rgb01.device`.
void normalize_nchw(const brotensor::Tensor& rgb01, int H, int W,
                    const float mean[3], const float stdv[3],
                    brotensor::Tensor& out);

// Catmull-Rom bicubic resize (a=-0.5, align_corners=false) on planar
// (1, 3 * in_h * in_w) FP32 in [0, 255] + optional uint8 rounding + /255 +
// ImageNet normalize -> (1, 3 * out_h * out_w) FP32 on `src_255.device`.
void planar_bicubic_norm(const brotensor::Tensor& src_255,
                         int in_w, int in_h, int out_w, int out_h,
                         bool round_u8, brotensor::Tensor& out);

// Exact fractional box/area downscale on planar (1, 3 * in_h * in_w) FP32 ->
// (1, 3 * out_h * out_w) FP32 on `src.device` (matches broimage::Filter::Area).
void planar_area_downscale(const brotensor::Tensor& src,
                           int in_w, int in_h, int out_w, int out_h,
                           brotensor::Tensor& out);

// Model-specific GPU-resident preprocessors:
brotensor::Tensor preprocess_dpt(const ImageInput& in, brotensor::Device dev,
                                 int input_size, int multiple, bool keep_aspect,
                                 int& out_w, int& out_h);

dsine::PreprocessedImage preprocess_dsine(const ImageInput& in, brotensor::Device dev,
                                          float fov_deg, int max_resolution,
                                          int& work_w, int& work_h);

brotensor::Tensor preprocess_sam(const ImageInput& in, brotensor::Device dev,
                                 int img_size, sam::ImageTransform& out_tr);

brotensor::Tensor preprocess_sam2(const ImageInput& in, brotensor::Device dev,
                                  int img_size);

brotensor::Tensor preprocess_birefnet(const ImageInput& in, brotensor::Device dev,
                                      int model_size);

hed::PreprocessedImage preprocess_hed(const ImageInput& in, brotensor::Device dev,
                                      int detect_resolution);

lineart::PreprocessedImage preprocess_lineart(const ImageInput& in, brotensor::Device dev,
                                              int detect_resolution);

brotensor::Tensor preprocess_mlsd(const ImageInput& in, brotensor::Device dev,
                                  int model_size);

openpose::PreprocessedImage preprocess_openpose(const ImageInput& in, brotensor::Device dev,
                                                int detect_resolution);

brotensor::Tensor preprocess_segformer(const ImageInput& in, brotensor::Device dev,
                                       int model_size);

owlv2::Pixels preprocess_owlv2(const ImageInput& in, brotensor::Device dev,
                               int image_size = 960);

brotensor::Tensor preprocess_dino(const ImageInput& in, brotensor::Device dev,
                                  int size, bool bicubic);

brotensor::Tensor preprocess_stylegan3(const ImageInput& in, brotensor::Device dev,
                                       int resolution);

// Compiles our 2 preprocess Brass MIR kernels to SPIR-V/PTX/MSL for formal audit.
std::vector<detail::MirAuditShader> compile_preprocess_mir_for_audit();

}  // namespace brovisionml::gpu_preproc
