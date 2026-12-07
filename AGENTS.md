# AGENTS.md — brovisionml

## Role & Boundaries

`brovisionml` is the pure C++20 standalone vision-model inference library for the **bro** ecosystem, owning image→masks/maps/boxes/features/images models and backing `bro.vision` (`brovisionml_api`) in `bro` as well as DINOv3/BiRefNet backbones in `brodiffusion`.

- **No `brolm` dependency.** Vision encoders coupled to LLMs live in `brolm`. OWLv2 (`owlv2.h`) embeds its text queries via its own local CLIP text tower and BPE tokenizer (`src/owlv2*.cpp`).
- **Models & substrates:** **SAM 2.1** (`sam2.h`, `Sam2` image predictor + `Sam2Tracker` video/sequence tracker), SAM + AMG (`sam.h`, `sam_amg.h`), Depth-Anything-V2 (`depth_anything.h`), DSINE (`dsine.h`), HED (`hed.h`), Lineart (`lineart.h`), MLSD (`mlsd.h`), OpenPose (`openpose.h`), SegFormer (`segformer.h`), BiRefNet (`birefnet.h`), OWLv2 (`owlv2.h`), DINOv2/DPT (`dinov2.h`, `dpt_head.h`), DINOv3 (`dinov3.h`), StyleGAN3 (`stylegan3.h`), overlapping-tile runner (`tile_runner.h`).
- **Unified GPU/host image input:** `image_input.h` + `src/gpu_image_preprocess*.cpp` accept host RGB/RGBA/gray bytes or device `brotensor::Tensor` inputs so GPU frames preprocess and run end-to-end on device without CPU round-trips.
- **Pure C++20 + Brass MIR only for domain kernels.** No `.cu`, `.mm`, or `.comp` files. General ops compose `brotensor`; domain GPU kernels (`src/gpu_mir_ops.cpp`, `src/gpu_mir_contracts.cpp`, `src/gpu_image_preprocess_kernels.cpp`) lower from single-source Brass MIR to SPIR-V/PTX/MSL via `brotensor::interop`. Add generic ops to `../brotensor`.
- **Device enum casing:** `brotensor::Device::CPU`, `Device::CUDA`, `Device::Metal` (mixed case), `Device::VULKAN`.
- **Sibling dependencies** (`cmake/bro_deps.cmake`, tracking `main`): `bromath`, `bronze` (+ `brass`), `brotensor` (incl. `brotensor::safetensors`), `broimage`.

## Build & Test

```bash
# Linux / macOS (Ninja, single-config)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# GPU backends (forward to brotensor)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_CUDA=ON
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_METAL=ON
cmake -B build_vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_VULKAN=ON

# Windows (MSVC multi-config)
cmake -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Structural unit tests synthesize temporary `.safetensors` fixtures at runtime; real-checkpoint and golden-parity tests look under `weights/` and skip cleanly when absent.

## CMake Options & Targets

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Forward GPU backend selection to `brotensor` |
| `BROVISIONML_ENABLE_API` | `ON` | Build `brovisionml_api` (`bro.vision` Bronze JS binding) |
| `BROVISIONML_TOOLS` | `ON` standalone | Build 11 CLI tools under `tools/` (not run by ctest) |
| `BROVISIONML_TESTS` | `ON` standalone | Build ctest suite under `tests/` |
| `BROVISIONML_COVERAGE` | `OFF` | Enable `-O0 -g --coverage` (GCC/Clang) |
| `BROVISIONML_INSTALL` | `OFF` | Install static lib + headers (prefer `add_subdirectory`, no package config) |

**Library targets:** `brovisionml` (`brovisionml::brovisionml`), `brovisionml_api` (`src/api/`).
**CLI tools (`tools/`):** `sam_segment`, `sam_amg`, `depth_estimate`, `normal_estimate`, `hed_edges`, `lineart`, `mlsd_lines`, `openpose_pose`, `segformer_seg`, `stylegan3_generate`, `bench`.

## Weights & Data Paths

- `weights/` is gitignored; HF safetensors checkpoints load directly via `brotensor::safetensors`.
- Fetch scripts: `scripts/download-weights.sh` / `.ps1` (SAM, Depth-Anything-V2), `scripts/download-triposplat.sh` (DINOv3, BiRefNet), `scripts/download-stylegan3.sh` + Bronze JS `scripts/convert-stylegan3.js`. SAM 2.1 checkpoints (`facebook/sam2.1-hiera-{tiny,small,base-plus,large}`) live at `weights/sam2.1-hiera-*/`.
- Set `BROVISIONML_PROFILE=1` for per-stage device-synced timings on stderr.

## Directory Map

```
include/brovisionml/    Public headers (sam2*, sam*, depth_anything, dsine*, hed, lineart,
                        mlsd, openpose, segformer, birefnet, owlv2, dinov2/3, dpt_head,
                        stylegan3, image_input, tile_runner, api, version)
src/                    Implementations + gpu_mir_{ops,contracts}.cpp + gpu_image_preprocess*.cpp
src/api/                brovisionml_api Bronze JS binding (bro.vision)
tests/                  Unit & weight-gated parity tests (ctest)
tools/                  11 standalone CLI/benchmark binaries + tool_device.h
scripts/                Weight downloaders (shell/PowerShell) and Bronze JS StyleGAN3 converter
docs/                   Architecture, performance, weights, and per-model guides
weights/                Local checkpoints & out-of-repo goldens (gitignored)
```

## Load-Bearing Invariants

- **File size:** Keep all source files strictly `< 1,000` lines; decompose before crossing.
- **Sibling edits:** Edit sibling repos in `../<name>`, never in `_deps/<name>-src`.
- **Dependencies track `main`:** `cmake/bro_deps.cmake` resolves existing target → `../<name>` → GitHub `main` (no commit pins on `main`).
- **Zero Python:** Pure C++20 runtime/build/tests; offline scripts use POSIX shell / PowerShell / Bronze JS only.
- **No `bro` or `brolm` dependency:** `brovisionml` remains standalone (`bro` consumes `brovisionml_api`).
