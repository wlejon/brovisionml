function(brovisionml_add_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE brovisionml)
    if(MSVC)
        target_compile_options(${name} PRIVATE /W4)
    else()
        target_compile_options(${name} PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME ${name} COMMAND ${name})
endfunction()

brovisionml_add_test(brovisionml_test_smoke            test_smoke.cpp)
brovisionml_add_test(brovisionml_test_adversarial      test_adversarial.cpp)
brovisionml_add_test(brovisionml_test_gpu_image_preprocess test_gpu_image_preprocess.cpp)
target_include_directories(brovisionml_test_gpu_image_preprocess PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../src")
brovisionml_add_test(brovisionml_test_tile_runner      test_tile_runner.cpp)
brovisionml_add_test(brovisionml_test_dpt_preprocess   test_dpt_preprocess.cpp)
brovisionml_add_test(brovisionml_test_dsine_preprocess test_dsine_preprocess.cpp)
brovisionml_add_test(brovisionml_test_dsine_encoder    test_dsine_encoder.cpp)
brovisionml_add_test(brovisionml_test_dsine_decoder    test_dsine_decoder.cpp)
brovisionml_add_test(brovisionml_test_dsine_refine     test_dsine_refine.cpp)
brovisionml_add_test(brovisionml_test_dsine             test_dsine.cpp)
brovisionml_add_test(brovisionml_test_dsine_ops_parity  test_dsine_ops_parity.cpp)
brovisionml_add_test(brovisionml_test_hed              test_hed.cpp)
brovisionml_add_test(brovisionml_test_lineart          test_lineart.cpp)
brovisionml_add_test(brovisionml_test_mlsd             test_mlsd.cpp)
brovisionml_add_test(brovisionml_test_openpose         test_openpose.cpp)
brovisionml_add_test(brovisionml_test_segformer        test_segformer.cpp)
brovisionml_add_test(brovisionml_test_dinov2           test_dinov2.cpp)
brovisionml_add_test(brovisionml_test_dinov3           test_dinov3.cpp)
brovisionml_add_test(brovisionml_test_dinov3_preprocess test_dinov3_preprocess.cpp)
brovisionml_add_test(brovisionml_test_birefnet_backbone test_birefnet_backbone.cpp)
brovisionml_add_test(brovisionml_test_dpt_head         test_dpt_head.cpp)
brovisionml_add_test(brovisionml_test_depth_anything   test_depth_anything.cpp)
brovisionml_add_test(brovisionml_test_sam_preprocess   test_sam_preprocess.cpp)
brovisionml_add_test(brovisionml_test_sam_image_encoder test_sam_image_encoder.cpp)
brovisionml_add_test(brovisionml_test_sam_prompt_encoder test_sam_prompt_encoder.cpp)
brovisionml_add_test(brovisionml_test_sam_mask_decoder   test_sam_mask_decoder.cpp)
brovisionml_add_test(brovisionml_test_sam               test_sam.cpp)
target_compile_definitions(brovisionml_test_sam PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")
brovisionml_add_test(brovisionml_test_sam_amg           test_sam_amg.cpp)
# SAM 2.1 parity vs facebookresearch/sam2 (out-of-repo fixture in tests/fixtures/).
brovisionml_add_test(brovisionml_test_sam2              test_sam2.cpp)
target_compile_definitions(brovisionml_test_sam2 PRIVATE
    BROVISIONML_SAM2_DIR="${CMAKE_SOURCE_DIR}/weights/sam2.1-hiera-base-plus"
    BROVISIONML_SAM2_TINY_DIR="${CMAKE_SOURCE_DIR}/weights/sam2.1-hiera-tiny"
    BROVISIONML_FIXTURES_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures")
brovisionml_add_test(brovisionml_test_stylegan3_mapping test_stylegan3_mapping.cpp)
target_compile_definitions(brovisionml_test_stylegan3_mapping PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")
brovisionml_add_test(brovisionml_test_stylegan3_filter  test_stylegan3_filter.cpp)
brovisionml_add_test(brovisionml_test_stylegan3_input   test_stylegan3_input.cpp)
brovisionml_add_test(brovisionml_test_stylegan3_layer   test_stylegan3_layer.cpp)
brovisionml_add_test(brovisionml_test_stylegan3_synthesis test_stylegan3_synthesis.cpp)
brovisionml_add_test(brovisionml_test_stylegan3_generate test_stylegan3_generate.cpp)
target_compile_definitions(brovisionml_test_stylegan3_generate PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")
# StyleGAN3-R NVlabs numeric-parity test: the config-R channel schedule always
# runs; the golden parity part is gated on the converted checkpoint
# (weights/stylegan3-r-ffhqu-256/model.safetensors, via
# scripts/convert-stylegan3.js) and the golden_stylegan3.bin dump under
# weights/stylegan3-r-ffhqu-256/golden (generated out-of-repo,
# never committed); skips cleanly when either is absent.
brovisionml_add_test(brovisionml_test_stylegan3_parity test_stylegan3_parity.cpp)
target_compile_definitions(brovisionml_test_stylegan3_parity PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")
# StyleGAN3-R inversion test: a finite-difference gradient check of the synthesis
# backward (no golden needed) plus a generate->invert->render round trip. Gated
# on the converted checkpoint; skips cleanly when absent.
brovisionml_add_test(brovisionml_test_stylegan3_invert test_stylegan3_invert.cpp)
target_compile_definitions(brovisionml_test_stylegan3_invert PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# Real-checkpoint end-to-end test: loads actual facebook/sam-vit-* weights from
# weights/ (downloaded via scripts/download-weights.sh) and skips cleanly when
# absent. The weights dir is passed in at configure time; an env var of the same
# name overrides it at run time.
brovisionml_add_test(brovisionml_test_sam_weights        test_sam_weights.cpp)
target_compile_definitions(brovisionml_test_sam_weights PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# The automatic-mask-generator test also exercises the real checkpoint when
# present (a small grid for runtime), and skips that part cleanly when absent.
target_compile_definitions(brovisionml_test_sam_amg PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# Depth-Anything-V2 end-to-end test: structural checks always run; the
# real-checkpoint run is gated on a Depth-Anything-V2 checkpoint under weights/
# (download via scripts/download-weights.sh depth-anything-v2-small) and skips
# cleanly when absent.
target_compile_definitions(brovisionml_test_depth_anything PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# Depth-Anything-V2 HF numeric-parity test: compares brovisionml's output to a
# golden dump of the actual HuggingFace model (generated out-of-repo, never
# committed). Gated on both the checkpoint and the golden_*.bin under
# weights/Depth-Anything-V2-Small/golden; skips cleanly when either is absent.
brovisionml_add_test(brovisionml_test_depth_parity       test_depth_parity.cpp)
target_compile_definitions(brovisionml_test_depth_parity PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# DINOv3 encode benchmark at the TripoSplat production shape (1024^2, K=4101).
# Gated on the real ViT-H checkpoint (skips cleanly); a perf tool, not a ctest.
add_executable(brovisionml_bench_dinov3 bench_dinov3.cpp)
target_link_libraries(brovisionml_bench_dinov3 PRIVATE brovisionml)
target_compile_definitions(brovisionml_bench_dinov3 PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# DINOv3 ViT-H backbone test: structural CPU checks always run; the HF
# numeric-parity part is gated on the real checkpoint
# (weights/triposplat/clip_vision/dino_v3_vit_h.safetensors) and the
# golden_dinov3.bin under weights/triposplat/clip_vision/golden (generated
# out-of-repo, never committed) and skips cleanly when either is absent.
target_compile_definitions(brovisionml_test_dinov3 PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# DSINE preprocessing test: structural CPU checks always run; the numeric-parity
# part is gated on golden_dsine_*.bin under weights/dsine (generated out-of-repo,
# never committed) and skips cleanly when absent.
target_compile_definitions(brovisionml_test_dsine_preprocess PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# DSINE EfficientNet-B5 encoder parity test: gated on the real checkpoint
# (weights/dsine/model.safetensors) and the golden_dsine_*.bin dumps under
# weights/dsine (generated out-of-repo, never committed); skips cleanly when
# either is absent. Compares the three encoder taps against the golden.
target_compile_definitions(brovisionml_test_dsine_encoder PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# DSINE v02 decoder parity test: gated on the real checkpoint and the
# golden_dsine_*.bin dumps under weights/dsine; skips cleanly when absent.
# Compares the initial normal map (dec_normal record) against the golden.
target_compile_definitions(brovisionml_test_dsine_decoder PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# DSINE v02 iterative refinement (NRN) END-TO-END parity test: gated on the real
# checkpoint and the golden_dsine_*.bin dumps under weights/dsine; skips cleanly
# when absent. Runs encoder->decoder->refiner and compares the final full-res
# normals against the golden `final` record (the LAST record in the dump).
target_compile_definitions(brovisionml_test_dsine_refine PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# DSINE NormalEstimator orchestrator END-TO-END test: gated on the real
# checkpoint and the golden_dsine_sq256.bin dump under weights/dsine; skips
# cleanly when absent. Loads via the single-class NormalEstimator, runs the full
# preprocess->encoder->decoder->refiner pipeline, asserts unit-length finite
# normals, and compares against the golden `final` record.
target_compile_definitions(brovisionml_test_dsine PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# HED soft-edge END-TO-END parity test: gated on the real checkpoint
# (weights/hed/model.safetensors) and the golden_hed_*.bin dumps under
# weights/hed (generated out-of-repo, never committed); skips cleanly when
# either is absent. Loads via SoftEdgeDetector, runs the full conv trunk at
# native resolution, and compares the edge map against the golden `edge` record.
target_compile_definitions(brovisionml_test_hed PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# Lineart END-TO-END parity test: gated on the real checkpoint
# (weights/lineart/model.safetensors) and the golden_lineart_*.bin dumps under
# weights/lineart (generated out-of-repo, never committed); skips cleanly when
# either is absent. Loads via LineartDetector, runs the generator at native
# resolution (dims divisible by 4 so it round-trips), and compares the raw
# (un-inverted) line map against the golden.
target_compile_definitions(brovisionml_test_lineart PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# MLSD END-TO-END parity test: gated on the real checkpoint
# (weights/mlsd/model.safetensors) and the golden_mlsd_*.bin dump under
# weights/mlsd (generated out-of-repo, never committed); skips cleanly when
# either is absent. Compares the raw TP map (tight) and the decoded segment set.
target_compile_definitions(brovisionml_test_mlsd PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# OpenPose body-pose END-TO-END parity test: gated on the real checkpoint
# (weights/openpose/model.safetensors) and the golden_openpose.bin dump under
# weights/openpose (generated out-of-repo, never committed); skips cleanly when
# either is absent. Gate 1 compares the raw stage-6 PAF + heatmap (tight conv
# parity); gate 2 matches decoded people + keypoint recall against the golden.
target_compile_definitions(brovisionml_test_openpose PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# SegFormer semantic-seg END-TO-END parity test: gated on the real checkpoint
# (weights/segformer-b0-ade/model.safetensors) and the golden_segformer.bin dump
# under weights/segformer-b0-ade (generated out-of-repo, never committed); skips
# cleanly when either is absent. Gate 1 compares the decode-head logits (tight
# transformer parity); gate 2 compares the per-pixel class map agreement.
target_compile_definitions(brovisionml_test_segformer PRIVATE
    BROVISIONML_WEIGHTS_DIR="${CMAKE_SOURCE_DIR}/weights")

# OWLv2: the weights-free preprocessing / decode test always runs; the parity
# test against transformers needs the HF release (BROVISIONML_OWLV2_DIR, else
# ../brovisionml-data/owlv2) and out-of-repo tests/fixtures/owlv2.bin
# (gitignored), and skips cleanly without them.
brovisionml_add_test(brovisionml_test_owlv2            test_owlv2.cpp)
brovisionml_add_test(brovisionml_test_owlv2_parity     test_owlv2_parity.cpp)
target_compile_definitions(brovisionml_test_owlv2_parity PRIVATE
    BROVISIONML_DATA_DIR="${CMAKE_SOURCE_DIR}/../brovisionml-data"
    BROVISIONML_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

# Bronze standalone JavaScript API test
if(BROVISIONML_ENABLE_API)
    add_executable(brovisionml_test_api
        test_vision_api.cpp
        test_vision_api_restored.cpp
        test_vision_api_paths.cpp
        # every loader under a refusing access gate (embed/embed_access.h)
        test_vision_api_gate.cpp)
    target_include_directories(brovisionml_test_api PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/api
    )
    target_link_libraries(brovisionml_test_api PRIVATE
        brovisionml_api
        bronze_runtime_shared
    )
    # bronze's shared runtime is built into BRONZE_SHARED_RUNTIME_DIR, not
    # beside this executable, and the PE loader only looks beside the .exe
    # (0xc0000135 + a modal "dll was not found" otherwise). Stage it next to
    # the test as a post-build step and put both dirs on ctest's PATH.
    if(WIN32)
        add_custom_command(TARGET brovisionml_test_api POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:brovisionml_test_api>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:brovisionml_test_api>
        )
    endif()
    # It runs JavaScript, which brass compiles to machine code for the target;
    # on one brass has no code generator for (BRASS_HOST_BACKEND, decided in
    # brass's CMakeLists; x86_64 and AArch64 have one) that code cannot run. The
    # executable still builds there, which is the check that the embed links;
    # the test is not registered rather than registered to bus-error.
    if(NOT BRASS_HOST_BACKEND)
        message(STATUS "brovisionml: brovisionml_test_api not registered (brass has no code generator for this target)")
    else()
        add_test(NAME brovisionml_test_api COMMAND brovisionml_test_api)
        # The same run with a collection at every allocation and freed space
        # poisoned: a binding that holds a raw Value (or a typed-array pointer)
        # across an allocating call reads garbage here instead of passing by
        # luck. `ctest -LE gcstress` skips it.
        add_test(NAME brovisionml_test_api_gcstress COMMAND brovisionml_test_api)
        if(WIN32)
            set_tests_properties(brovisionml_test_api PROPERTIES
                ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:brovisionml_test_api>;$ENV{PATH}")
            set_tests_properties(brovisionml_test_api_gcstress PROPERTIES
                ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1;PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:brovisionml_test_api>;$ENV{PATH}"
                LABELS gcstress)
        else()
            set_tests_properties(brovisionml_test_api_gcstress PROPERTIES
                ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1"
                LABELS gcstress)
        endif()
    endif()
endif()

if(TARGET brass)
    brovisionml_add_test(brovisionml_test_vulkan_shader_audit test_vulkan_shader_audit.cpp)
    target_link_libraries(brovisionml_test_vulkan_shader_audit PRIVATE brass)
    target_include_directories(brovisionml_test_vulkan_shader_audit PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../src")
endif()
