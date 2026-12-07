# Weights

brovisionml ships **code only** — no trained weights are checked into the
repo. Loaders take file paths; the caller resolves them. Checkpoints are read
directly through `brotensor::safetensors` (an mmap reader whose upload
helpers widen BF16/F16/F32 to the compute dtype), so models that publish
clean HF safetensors load with **no conversion step**.

## Direct downloads

`scripts/download-weights.sh` (and `download-weights.ps1` on Windows) fetch
the checkpoints that exist as clean HF safetensors, into `weights/<name>/`:

| Subcommand | Source |
|---|---|
| `sam-vit-base` / `sam-vit-large` / `sam-vit-huge` | `facebook/sam-vit-*` |
| `depth-anything-v2-small` / `-base` / `-large` | `depth-anything/Depth-Anything-V2-*-hf` |

Two model-specific scripts cover the rest of the downloadable set:

- `scripts/download-stylegan3.sh` — downloads an NVlabs StyleGAN3 pickle and
  runs the converter (see below). Variants: `stylegan3-{r,t}-ffhqu-256`,
  `-afhqv2-512`, `-ffhq-1024`, `-ffhqu-1024`, `-metfaces-1024`,
  `-metfacesu-1024`.
- `scripts/download-triposplat.sh` — fetches the TripoSplat backbones from
  `VAST-AI/TripoSplat`: `dinov3` (`clip_vision/dino_v3_vit_h.safetensors`,
  ~1.7 GB) and `birefnet` (`background_removal/birefnet.safetensors`,
  ~444 MB).

SegFormer's checkpoint (`nvidia/segformer-b0-finetuned-ade-512-512`), OWLv2's
(`google/owlv2-base-patch16-ensemble`: `model.safetensors`, `vocab.json`,
`merges.txt`, also kept unmodified in `brovisionml-data/owlv2`), and **SAM 2.1**
(`facebook/sam2.1-hiera-{tiny,small,base-plus,large}` placed under
`weights/sam2.1-hiera-*/` with `config.json` + `model.safetensors`) are all
clean HF safetensors checkpoints loaded directly with no conversion step.

## Pickled checkpoints (out-of-repo conversion)

Five annotator models ship upstream only as PyTorch pickles with no clean
safetensors release:

| Model | Upstream file |
|---|---|
| DSINE | `dylanebert/DSINE/dsine.pt` |
| HED | `lllyasviel/Annotators/ControlNetHED.pth` |
| Lineart | `lllyasviel/Annotators/sk_model.pth` |
| MLSD | `lllyasviel/Annotators/mlsd_large_512_fp32.pth` |
| OpenPose | `lllyasviel/Annotators/body_pose_model.pth` |

The checkpoints these loaders read are produced by one-off, **out-of-repo**
conversions of those pickles to `model.safetensors`. The repo carries no
Python dependency for them and `download-weights.sh` deliberately has no
entry that pretends a direct safetensors download exists. Once converted, the
loaders read the safetensors directly.

## StyleGAN3: the in-repo converter

StyleGAN3 is the one model with a committed conversion script, written in
Bronze JS (`scripts/convert-stylegan3.js`) with a self-contained data-only
Pickle VM (no Python, PyTorch, or `NVlabs/stylegan3` clone needed):

```bash
bronze run scripts/convert-stylegan3.js -- stylegan3-r-afhqv2-512x512.pkl \
    weights/stylegan3-r-afhqv2-512/model.safetensors
```

It flattens the EMA generator's `state_dict` into FP32 safetensors with the
tensor names the loader reads, dropping the per-layer `up_filter` /
`down_filter` buffers (brovisionml designs those filters itself — see
[stylegan3.md](stylegan3.md)). `download-stylegan3.sh` wraps download +
conversion in one step.

## Golden parity dumps

Models are validated against golden dumps of the reference (HF / upstream
PyTorch) implementations. The goldens are generated **out-of-repo** (no Python
is committed in this repo) and are never committed; they live next to
the weights (e.g. `weights/<model>/golden/`). Tests that need real
checkpoints or goldens look under `weights/` and **skip cleanly when absent**,
so a fresh clone builds and passes ctest with no downloads.

Structural unit tests (`test_dinov2.cpp`, `test_dinov3.cpp`,
`test_dpt_head.cpp`) synthesize temporary random-weight `*_test.safetensors`
files at runtime (none are tracked in git) to validate loading, shape
contracts, and op composition without real weights.
