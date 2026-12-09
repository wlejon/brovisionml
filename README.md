# brovisionml

[![CI](https://github.com/wlejon/brovisionml/actions/workflows/ci.yml/badge.svg)](https://github.com/wlejon/brovisionml/actions/workflows/ci.yml)
[![CodeQL](https://github.com/wlejon/brovisionml/actions/workflows/codeql.yml/badge.svg)](https://github.com/wlejon/brovisionml/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pure C++20 vision-model inference for the
[bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md) —
segmentation, depth, normals, pose, edges, matting, detection, dense features,
and GANs on CPU or GPU (CUDA / Metal / Vulkan).

Loads Hugging Face safetensors directly with no Python runtime. Each model is
an orchestrator (`load()` → optional `to(Device)` → call per image) (with
standalone CLIs for most tasks); [bro](https://github.com/wlejon/bro) exposes
it as `bro.vision` (`brovisionml_api`).

## Models

| Model | Task | API / CLI | Docs |
|---|---|---|---|
| **SAM** | promptable segmentation + AMG | `sam::Sam`, `sam::AutomaticMaskGenerator` / `sam_segment`, `sam_amg` | [docs/sam.md](docs/sam.md) |
| **SAM 2.1** | promptable image segmentation + video object tracking | `Sam2`, `Sam2Tracker` (`sam2.h`) | [include/brovisionml/sam2.h](include/brovisionml/sam2.h) |
| **Depth-Anything-V2** | monocular relative depth | `depth::DepthEstimator` / `depth_estimate` | [docs/depth-anything.md](docs/depth-anything.md) |
| **DSINE** | per-pixel surface normals | `dsine::NormalEstimator` / `normal_estimate` | [docs/dsine.md](docs/dsine.md) |
| **HED** | soft edges (ControlNet) | `hed::SoftEdgeDetector` / `hed_edges` | [docs/hed.md](docs/hed.md) |
| **Lineart** | line drawing (ControlNet) | `lineart::LineartDetector` / `lineart` | [docs/lineart.md](docs/lineart.md) |
| **MLSD** | straight line segments (ControlNet) | `mlsd::MLSDdetector` / `mlsd_lines` | [docs/mlsd.md](docs/mlsd.md) |
| **OpenPose** | multi-person body pose (ControlNet) | `openpose::OpenposeDetector` / `openpose_pose` | [docs/openpose.md](docs/openpose.md) |
| **SegFormer** | ADE20K semantic segmentation | `segformer::SegformerDetector` / `segformer_seg` | [docs/segformer.md](docs/segformer.md) |
| **BiRefNet** | background removal / matting | `birefnet::BiRefNet` | [docs/birefnet.md](docs/birefnet.md) |
| **OWLv2** | open-vocab object detection | `owlv2::Detector` | [docs/owlv2.md](docs/owlv2.md) |
| **DINOv3** | ViT-H dense-feature backbone | `dinov3::Backbone` | [docs/dinov3.md](docs/dinov3.md) |
| **StyleGAN3** | generation (R/T) + W+ inversion | `stylegan3::Generator` / `stylegan3_generate` | [docs/stylegan3.md](docs/stylegan3.md) |

Every model runs end-to-end on CPU and GPU; each doc covers its op map, API,
precision path, weights, and reference parity.

## Quick Start

```bash
scripts/download-weights.sh sam-vit-huge
sam_segment weights/sam-vit-huge photo.jpg --point 320,240 --out mask.png --device gpu
```

The same flow in C++:

```cpp
brovisionml::sam::Sam sam(brovisionml::sam::SamConfig::vit_h());
sam.load("weights/sam-vit-huge");            // dir holding model.safetensors
sam.to(brotensor::Device::CUDA);              // optional; CPU works too
sam.set_image(rgb, w, h, /*channels=*/3);     // ViT encode once
auto seg = sam.segment({{x, y}}, {1}, {});    // fast per-click decode
// seg.logits[seg.best()*h*w ...] — threshold at 0 for a binary mask
```

## Building

A plain clone resolves sibling dependencies (`bromath`, `brotensor`, `broimage`,
`brass`, `bronze`) from `../<name>` or fetches them at configure:

```bash
# CPU-only (FP32 default)
cmake -B build && cmake --build build --config Release
ctest --test-dir build -C Release

# GPU backends (forward to brotensor: CUDA, Metal, or Vulkan/AMD)
cmake -B build -DBROTENSOR_WITH_CUDA=ON
cmake -B build_vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_VULKAN=ON
```

Key CMake options:

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Enable GPU backend in `brotensor` (Vulkan is the AMD path) |
| `BROVISIONML_ENABLE_API` | `ON` | Build `brovisionml_api` (`bro.vision` Bronze JavaScript binding) |
| `BROVISIONML_TESTS` / `_TOOLS` | `ON` standalone | Build test suite and per-model CLI tools (`bench`, `sam_segment`, …) |
| `BROVISIONML_COVERAGE` | `OFF` | Enable `-O0 -g --coverage` instrumentation (GCC/Clang) |
| `BROVISIONML_INSTALL` | `OFF` | Opt-in install targets (prefer `add_subdirectory`) |

Tests requiring downloaded weights skip cleanly when `weights/` is absent. CI
covers CPU builds on Windows (MSVC), Linux (GCC, Clang), and macOS (arm64).

## Documentation

- [docs/architecture.md](docs/architecture.md) — expression-layer design,
  single-source Brass MIR kernels (`src/gpu_mir_ops.cpp`), dependencies,
  ecosystem boundaries, and platforms.
- [docs/weights.md](docs/weights.md) — safetensors downloads, pickle
  conversions, StyleGAN3 converter, and golden parity fixtures.
- [docs/performance.md](docs/performance.md) — per-model FP16/FP32 precision,
  `--device` flags, `bench`, `BROVISIONML_PROFILE=1`, and overlapping-tile mode.

## License

[MIT](LICENSE)
