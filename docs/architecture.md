# Architecture

brovisionml is an **expression layer**: every model in it is a composition of
the device-neutral op surface in [`brotensor`](https://github.com/wlejon/brotensor)
(2D convolution and transposed convolution, attention, interpolation, norms,
the activation family) plus the host-side image preprocessing in
[`broimage`](https://github.com/wlejon/broimage). brovisionml itself ships
**almost no GPU kernels** — when a model needs an op, the op is added to
brotensor where every sibling library can use it, and brovisionml composes it.

## Sibling dependencies

Sibling repos declared by `bro_dependency()` in `CMakeLists.txt` (`cmake/bro_deps.cmake`) resolve in ecosystem order: an existing target wins, then a working tree at `../<name>`, then the head of its `main` branch (or a release tag's `cmake/bro_lock.cmake`) fetched at configure. Override one with `-DFETCHCONTENT_SOURCE_DIR_<NAME>=<path>`.

| Library | Role |
|---|---|
| [`bromath`](https://github.com/wlejon/bromath) | header-only math (Vec/Quat/Mat, easing) |
| [`brotensor`](https://github.com/wlejon/brotensor) | the unified `Tensor` + device-neutral op surface (conv2d / conv_transpose2d / interp2d / attention / norms / GAN primitives), plus the `brotensor::safetensors` weight loader |
| [`broimage`](https://github.com/wlejon/broimage) | host-side decode + geometric resampling + normalize presets (CLIP / ImageNet / SAM) + tile blending |
| [`brass`](https://github.com/wlejon/brass) | lowers domain GPU kernels (`src/gpu_mir_ops.cpp`, `src/gpu_mir_contracts.cpp`, `src/gpu_image_preprocess_kernels.cpp`) from single-source Brass MIR to SPIR-V, PTX, and MSL |
| [`bronze`](https://github.com/wlejon/bronze) | JavaScript runtime bound by `src/api/` (`brovisionml_api`, compiled inside this build tree so it matches the host `bronze` runtime) |

There is no `brolm` dependency — see [Ecosystem](#ecosystem) below.

## Domain GPU kernels (single-source Brass MIR)

DSINE's surface-normal *domain* math — **RayReLU** and the fused **AngMF
propagate** (per-pixel per-neighbor axis-angle rotation + neighborhood unfold)
— DPT's fused bicubic resize + ImageNet normalize, and device-resident GPU
image preprocessing (`image_input.h`) have no single-op brotensor primitive, so
they live in [src/gpu_mir_ops.cpp](../src/gpu_mir_ops.cpp),
[src/gpu_mir_contracts.cpp](../src/gpu_mir_contracts.cpp), and
[src/gpu_image_preprocess_kernels.cpp](../src/gpu_image_preprocess_kernels.cpp)
as pure C++20 Brass MIR builders lowered on demand to SPIR-V (Vulkan), PTX
(CUDA), and MSL (Metal) and dispatched through `brotensor::interop` (selecting
FP64 DSINE geometry when `device_has_float64` holds, FP32 otherwise). Each op
also has a CPU FP32/FP64 host path.

The rule: cross-model mechanics go to brotensor; only genuine domain math may
live here, authored once in Brass MIR with no backend-specific `.cu`, `.mm`, or
`.comp` code.

## Device model

Every model loads on the CPU in FP32, then optionally migrates:

```cpp
det.load("/path/to/checkpoint");
det.to(brotensor::Device::CUDA);   // or Device::Metal / Device::VULKAN
```

`to()` moves the weights (and, where the model has an FP16 path, narrows them
— see [performance.md](performance.md)), and subsequent forwards run
on-device. Host↔device traffic is confined to the input upload and the final
result download; intermediate maps stay resident.

## Shared substrates

- **`dinov2.h` + `dpt_head.h`** — the DINOv2 ViT backbone and DPT
  (reassemble / RefineNet-fusion) decoder, shared by the DPT-style dense
  tasks (Depth-Anything; DSINE's decoder is DPT-style).
- **`dinov3.h`** — the DINOv3 ViT-H backbone (RoPE, register tokens, SwiGLU),
  a standalone feature extractor; see [dinov3.md](dinov3.md).
- **`tile_runner.h`** — the overlapping-tile planner/driver for the fully
  convolutional local annotators (HED, lineart). Tile *blending* lives in
  `broimage::tiling`; planning and the run loop live here. Global /
  relative-scale tasks (depth, semantic segmentation) must not be tiled —
  they need whole-image context.

## Source layout

```
include/brovisionml/   public headers: one orchestrator per model (sam.h,
                       sam2.h + sam2_*.h, depth_anything.h, dsine.h, hed.h,
                       lineart.h, mlsd.h, openpose.h, segformer.h, stylegan3.h,
                       birefnet.h, owlv2.h), their stage/preprocess headers,
                       image_input.h (unified host/GPU tensor image input), the
                       dinov2.h / dinov3.h / dpt_head.h substrate,
                       tile_runner.h, api.h, version.h
src/                   one .cpp per public header; src/gpu_mir_ops.cpp,
                       src/gpu_mir_contracts.cpp, and
                       src/gpu_image_preprocess_kernels.cpp hold the
                       single-source Brass MIR GPU kernels
src/api/               brovisionml_api Bronze JavaScript binding (bro.vision)
tests/                 one test file per header; CPU-only tests are
                       unconditional, real-checkpoint / golden-parity tests
                       skip cleanly when weights/ is empty
tools/                 CLI drivers (one per runnable model) + the bench
                       driver; built standalone only, not run by ctest
scripts/               weight download helpers + the StyleGAN3 pickle
                       converter
```

When adding a model family: header in `include/brovisionml/`, impl in `src/`,
test in `tests/`, wire all three into `CMakeLists.txt` (top-level
`target_sources` and `tests/CMakeLists.txt`), and a CLI driver in `tools/` if
the model is end-user runnable.

## Ecosystem

brovisionml is the vision-inference member of the **bro** stack — the sibling
of [`brolm`](https://github.com/wlejon/brolm) (text),
[`brosoundml`](https://github.com/wlejon/brosoundml) (audio), and
[`brodiffusion`](https://github.com/wlejon/brodiffusion) (image generation).
Each turns the brotensor op surface into runnable models for its modality.

The boundary with `brolm` matters: the vision *encoders* that live in `brolm`
(CLIP vision, the Qwen-VL tower) are components of text/multimodal language
models. The models here are standalone image→X tasks with no language model
(the one text input is OWLv2's detection queries, embedded by its own CLIP text
tower and tokenizer) — which is why `brovisionml` exists as its own library and
carries no `brolm` dependency. `brodiffusion` builds on `brovisionml` (its
image-to-3D pipeline uses the DINOv3 backbone and BiRefNet), and
[`bro`](https://github.com/wlejon/bro) links it and exposes it to apps as
`bro.vision` through `src/api/` (`brovisionml_api`).

## Platforms & CI

The library builds and its self-contained tests pass on Windows (MSVC), Linux
(GCC and Clang), and macOS (arm64); CI covers the CPU build. The CUDA (Windows,
Linux), Metal (macOS), and Vulkan (any Vulkan GPU; the AMD path) paths are
tested on hardware that has the weights.
