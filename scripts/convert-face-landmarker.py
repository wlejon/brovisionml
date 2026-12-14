#!/usr/bin/env python3
"""
Convert Google MediaPipe `face_landmarker.task` (Apache-2.0) into brovisionml's
standard `config.json` + `model.safetensors` format.

Usage:
  uv run --with tflite --with numpy --with safetensors \
    python3 scripts/convert-face-landmarker.py \
    --task /path/to/face_landmarker.task \
    --out  /path/to/face_landmarker_bro
"""

import argparse
import json
import os
import struct
import zipfile
import numpy as np
import tflite
from safetensors.numpy import save_file

# MediaPipe's exact 146 landmark indices fed into face_blendshapes.tflite
# (from mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc).
BLENDSHAPE_LANDMARK_SUBSET = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54,
    55, 58, 61, 63, 65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95,
    103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152,
    153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178,
    181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282,
    283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314,
    317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374,
    375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397,
    398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474,
    475, 476, 477,
]

BLENDSHAPE_NAMES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft",
    "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward",
    "jawLeft", "jawOpen", "jawRight", "mouthClose",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]

BOP_MAP = {v: k for k, v in vars(tflite.BuiltinOperator).items() if isinstance(v, int)}
ACT_MAP = {0: "NONE", 1: "RELU", 2: "RELU_N1_TO_1", 3: "RELU6", 4: "TANH"}
PAD_MAP = {0: "SAME", 1: "VALID"}
DTYPE_MAP = {
    0: np.float32,
    1: np.float16,
    2: np.int32,
    3: np.uint8,
    4: np.int64,
    9: np.int8,
}


def tensor_shape(t):
    s = t.ShapeAsNumpy()
    return [] if isinstance(s, int) else [int(x) for x in s]


def read_const_array(model, tensor):
    buf = model.Buffers(tensor.Buffer()).DataAsNumpy()
    if isinstance(buf, int):
        return None
    dt = DTYPE_MAP.get(tensor.Type())
    if dt is None:
        return None
    arr = np.frombuffer(buf.tobytes(), dtype=dt)
    shp = tensor_shape(tensor)
    return arr.reshape(shp) if shp else arr.reshape(())


def load_tflite_consts(model, sg):
    """Read all constant tensors and fold DEQUANTIZE(fp16_const) -> fp32."""
    consts = {}
    for tid in range(sg.TensorsLength()):
        arr = read_const_array(model, sg.Tensors(tid))
        if arr is not None:
            consts[tid] = arr.astype(np.float32) if arr.dtype == np.float16 else arr
    # Fold DEQUANTIZE ops on constant inputs
    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        oc = model.OperatorCodes(op.OpcodeIndex())
        code = oc.DeprecatedBuiltinCode()
        if code == 127:
            code = oc.BuiltinCode()
        if BOP_MAP.get(code) == "DEQUANTIZE":
            src = int(op.Inputs(0))
            dst = int(op.Outputs(0))
            if src in consts:
                consts[dst] = consts[src].astype(np.float32)
    return consts


def export_conv_net(tflite_bytes, prefix, weights_dict):
    """Export BlazeFace or FaceMesh V2 CNN into NCHW graph JSON + safetensors."""
    model = tflite.Model.GetRootAsModel(tflite_bytes, 0)
    sg = model.Subgraphs(0)
    consts = load_tflite_consts(model, sg)

    ops = []
    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        oc = model.OperatorCodes(op.OpcodeIndex())
        code = oc.DeprecatedBuiltinCode()
        if code == 127:
            code = oc.BuiltinCode()
        name = BOP_MAP.get(code, str(code))
        if name == "DEQUANTIZE":
            continue

        ins = [int(x) for x in op.InputsAsNumpy()]
        outs = [int(x) for x in op.OutputsAsNumpy()]
        in_shapes = [tensor_shape(sg.Tensors(idx)) for idx in ins]
        out_shapes = [tensor_shape(sg.Tensors(idx)) for idx in outs]

        rec = {
            "op": name,
            "in": ins[0],
            "out": outs[0],
            "in_shape": in_shapes[0],
            "out_shape": out_shapes[0],
        }

        if name == "CONV_2D":
            opt = tflite.Conv2DOptions()
            opt.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            w = consts[ins[1]]  # [C_out, kH, kW, C_in]
            w_nchw = np.ascontiguousarray(np.transpose(w, (0, 3, 1, 2)), dtype=np.float32)
            w_key = f"{prefix}.op{i}.w"
            weights_dict[w_key] = w_nchw
            rec["w"] = w_key
            if len(ins) > 2 and ins[2] >= 0 and ins[2] in consts:
                b_key = f"{prefix}.op{i}.b"
                weights_dict[b_key] = np.ascontiguousarray(consts[ins[2]].reshape(-1), dtype=np.float32)
                rec["b"] = b_key
            rec["pad"] = PAD_MAP[opt.Padding()]
            rec["stride_h"] = int(opt.StrideH())
            rec["stride_w"] = int(opt.StrideW())
            rec["act"] = ACT_MAP[opt.FusedActivationFunction()]
            rec["kh"] = int(w.shape[1])
            rec["kw"] = int(w.shape[2])
            rec["c_in"] = int(w.shape[3])
            rec["c_out"] = int(w.shape[0])

        elif name == "DEPTHWISE_CONV_2D":
            opt = tflite.DepthwiseConv2DOptions()
            opt.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            w = consts[ins[1]]  # [1, kH, kW, C]
            w_nchw = np.ascontiguousarray(np.transpose(w, (3, 0, 1, 2)), dtype=np.float32)
            w_key = f"{prefix}.op{i}.w"
            weights_dict[w_key] = w_nchw
            rec["w"] = w_key
            if len(ins) > 2 and ins[2] >= 0 and ins[2] in consts:
                b_key = f"{prefix}.op{i}.b"
                weights_dict[b_key] = np.ascontiguousarray(consts[ins[2]].reshape(-1), dtype=np.float32)
                rec["b"] = b_key
            rec["pad"] = PAD_MAP[opt.Padding()]
            rec["stride_h"] = int(opt.StrideH())
            rec["stride_w"] = int(opt.StrideW())
            rec["act"] = ACT_MAP[opt.FusedActivationFunction()]
            rec["kh"] = int(w.shape[1])
            rec["kw"] = int(w.shape[2])
            rec["c"] = int(w.shape[3])

        elif name == "PRELU":
            a = consts[ins[1]].reshape(-1).astype(np.float32)
            a_key = f"{prefix}.op{i}.alpha"
            weights_dict[a_key] = np.ascontiguousarray(a, dtype=np.float32)
            rec["alpha"] = a_key

        elif name == "ADD":
            rec["in2"] = ins[1]

        elif name == "MAX_POOL_2D":
            opt = tflite.Pool2DOptions()
            opt.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            rec["pad"] = PAD_MAP[opt.Padding()]
            rec["kh"] = int(opt.FilterHeight())
            rec["kw"] = int(opt.FilterWidth())
            rec["stride_h"] = int(opt.StrideH())
            rec["stride_w"] = int(opt.StrideW())

        elif name == "PAD":
            p = consts[ins[1]].astype(np.int32).tolist()
            rec["paddings"] = p

        elif name == "CONCATENATION":
            opt = tflite.ConcatenationOptions()
            opt.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            rec["inputs"] = ins
            rec["axis"] = int(opt.Axis())

        elif name in ("RELU", "LOGISTIC", "RESHAPE"):
            pass
        else:
            raise ValueError(f"Unsupported op {name} in {prefix}")

        ops.append(rec)

    return {
        "input": int(sg.Inputs(0)),
        "input_shape": tensor_shape(sg.Tensors(int(sg.Inputs(0)))),
        "outputs": [int(x) for x in sg.OutputsAsNumpy()],
        "output_shapes": [tensor_shape(sg.Tensors(int(x))) for x in sg.OutputsAsNumpy()],
        "ops": ops,
    }


def export_blendshapes_mlp_mixer(tflite_bytes, weights_dict):
    """Export face_blendshapes.tflite (4-block MLP-Mixer) as structured weights."""
    model = tflite.Model.GetRootAsModel(tflite_bytes, 0)
    sg = model.Subgraphs(0)
    consts = load_tflite_consts(model, sg)

    # Walk operators in order to extract:
    #   input_scale (scalar MUL after norm),
    #   stem: linear0 [96, 146] + b0 [96], linear1 [64, 2] + b1 [64], cls_token [1, 64]
    #   4 mixer blocks: each has (ln1_gamma [64], tok_fc1 [384,97]+b, tok_fc2 [97,384]+b,
    #                             ln2_gamma [64], ch_fc1 [256,64]+b, ch_fc2 [64,256]+b)
    #   head: [52, 64] + b [52]
    convs = []
    ln_gammas = []
    input_scale = None
    ln_eps = 1e-6
    cls_token = None

    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        oc = model.OperatorCodes(op.OpcodeIndex())
        code = oc.DeprecatedBuiltinCode()
        if code == 127:
            code = oc.BuiltinCode()
        name = BOP_MAP.get(code, str(code))
        ins = [int(x) for x in op.InputsAsNumpy()]

        if name == "MUL" and len(ins) == 2 and ins[1] in consts:
            c = consts[ins[1]]
            if c.size == 1 and input_scale is None:
                input_scale = float(c.reshape(()))
            elif c.size == 64:
                ln_gammas.append(np.ascontiguousarray(c.reshape(64), dtype=np.float32))
        elif name == "ADD" and len(ins) == 2 and ins[1] in consts:
            c = consts[ins[1]]
            if c.size == 1:
                ln_eps = float(c.reshape(()))
        elif name == "CONCATENATION":
            if ins[0] in consts:
                cls_token = np.ascontiguousarray(consts[ins[0]].reshape(64), dtype=np.float32)
        elif name == "CONV_2D":
            opt = tflite.Conv2DOptions()
            opt.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            w = consts[ins[1]]  # [Out, 1, 1, In]
            b = consts[ins[2]].reshape(-1)
            convs.append((
                np.ascontiguousarray(w.reshape(w.shape[0], w.shape[3]), dtype=np.float32),
                np.ascontiguousarray(b, dtype=np.float32),
                ACT_MAP[opt.FusedActivationFunction()],
            ))

    assert len(convs) == 19, f"Expected 19 1x1 convs in blendshapes MLP-Mixer, got {len(convs)}"
    assert len(ln_gammas) == 8, f"Expected 8 LayerNorm gammas, got {len(ln_gammas)}"
    assert cls_token is not None, "Missing CLS token"

    weights_dict["bs.stem0.w"] = convs[0][0]
    weights_dict["bs.stem0.b"] = convs[0][1]
    weights_dict["bs.stem1.w"] = convs[1][0]
    weights_dict["bs.stem1.b"] = convs[1][1]
    weights_dict["bs.cls_token"] = cls_token

    for blk in range(4):
        base_c = 2 + blk * 4
        weights_dict[f"bs.b{blk}.ln1.g"] = ln_gammas[blk * 2]
        weights_dict[f"bs.b{blk}.tok1.w"] = convs[base_c + 0][0]
        weights_dict[f"bs.b{blk}.tok1.b"] = convs[base_c + 0][1]
        weights_dict[f"bs.b{blk}.tok2.w"] = convs[base_c + 1][0]
        weights_dict[f"bs.b{blk}.tok2.b"] = convs[base_c + 1][1]
        weights_dict[f"bs.b{blk}.ln2.g"] = ln_gammas[blk * 2 + 1]
        weights_dict[f"bs.b{blk}.ch1.w"] = convs[base_c + 2][0]
        weights_dict[f"bs.b{blk}.ch1.b"] = convs[base_c + 2][1]
        weights_dict[f"bs.b{blk}.ch2.w"] = convs[base_c + 3][0]
        weights_dict[f"bs.b{blk}.ch2.b"] = convs[base_c + 3][1]

    weights_dict["bs.head.w"] = convs[18][0]
    weights_dict["bs.head.b"] = convs[18][1]

    return {
        "input_scale": input_scale if input_scale is not None else 1.0,
        "ln_eps": ln_eps,
        "num_blocks": 4,
        "tokens": 97,
        "dim": 64,
        "tok_hidden": 384,
        "ch_hidden": 256,
        "subset_indices": BLENDSHAPE_LANDMARK_SUBSET,
        "names": BLENDSHAPE_NAMES,
        "acts": [c[2] for c in convs],
    }


def parse_canonical_mesh_binarypb(raw_bytes):
    """Decode Mesh3d vertex_buffer (468 x 5 floats: x,y,z,u,v) and Procrustes
    landmark basis weights from geometry_pipeline_metadata_landmarks.binarypb."""
    # Lightweight wire-format reader (no compiled .proto needed):
    # CanonicalMesh message is field 2 (length-delimited); inside it:
    #   field 3 = packed float vertex_buffer (468*5 floats)
    # ProcrustesLandmarkBasis is repeated field 3: { field 1: uint32 idx, field 2: float weight }
    def read_varint(buf, pos):
        val = 0
        shift = 0
        while True:
            b = buf[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val, pos
            shift += 7

    def iter_fields(buf):
        pos = 0
        n = len(buf)
        while pos < n:
            tag, pos = read_varint(buf, pos)
            field_no = tag >> 3
            wire = tag & 7
            if wire == 0:
                val, pos = read_varint(buf, pos)
                yield field_no, wire, val
            elif wire == 1:
                val = buf[pos:pos + 8]
                pos += 8
                yield field_no, wire, val
            elif wire == 2:
                ln, pos = read_varint(buf, pos)
                val = buf[pos:pos + ln]
                pos += ln
                yield field_no, wire, val
            elif wire == 5:
                val = buf[pos:pos + 4]
                pos += 4
                yield field_no, wire, val
            else:
                break

    canonical_xyz = []
    basis = []
    for fno, wire, val in iter_fields(raw_bytes):
        if fno == 1 and wire == 2:
            # CanonicalMesh: find vertex_buffer (field 3 packed or repeated float: 468*5 floats)
            floats = []
            for sfno, swire, sval in iter_fields(val):
                if sfno == 3 and swire == 2:
                    cnt = len(sval) // 4
                    floats.extend(struct.unpack(f"<{cnt}f", sval))
                elif sfno == 3 and swire == 5:
                    floats.append(struct.unpack("<f", sval)[0])
            if len(floats) == 468 * 5:
                for i in range(468):
                    canonical_xyz.append([
                        round(floats[i * 5 + 0], 5),
                        round(floats[i * 5 + 1], 5),
                        round(floats[i * 5 + 2], 5),
                    ])
        elif fno == 2 and wire == 2:
            idx = None
            w = 0.0
            for sfno, swire, sval in iter_fields(val):
                if sfno == 1 and swire == 0:
                    idx = int(sval)
                elif sfno == 2 and swire == 5:
                    w = float(struct.unpack("<f", sval)[0])
            if idx is not None and w > 0.0:
                basis.append([idx, round(w, 6)])

    return {"canonical_xyz": canonical_xyz, "procrustes_basis": basis}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="Path to face_landmarker.task")
    ap.add_argument("--out", required=True, help="Output directory for config.json + model.safetensors")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    weights = {}
    with zipfile.ZipFile(args.task, "r") as zf:
        det_cfg = export_conv_net(zf.read("face_detector.tflite"), "det", weights)
        lmk_cfg = export_conv_net(zf.read("face_landmarks_detector.tflite"), "lmk", weights)
        bs_cfg = export_blendshapes_mlp_mixer(zf.read("face_blendshapes.tflite"), weights)
        geo_cfg = parse_canonical_mesh_binarypb(zf.read("geometry_pipeline_metadata_landmarks.binarypb"))

    cfg = {
        "format": "brovisionml_face_landmarker_v1",
        "detector": det_cfg,
        "landmarks": lmk_cfg,
        "blendshapes": bs_cfg,
        "geometry": geo_cfg,
    }

    cfg_path = os.path.join(args.out, "config.json")
    st_path = os.path.join(args.out, "model.safetensors")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f)
    save_file(weights, st_path)

    print(f"Converted {args.task} -> {args.out}")
    print(f"  tensors: {len(weights)}, safetensors size: {os.path.getsize(st_path)/1e6:.2f} MB")
    print(f"  detector ops: {len(det_cfg['ops'])}, landmarks ops: {len(lmk_cfg['ops'])}")
    print(f"  canonical vertices: {len(geo_cfg['canonical_xyz'])}, procrustes basis: {len(geo_cfg['procrustes_basis'])}")
    print(f"  blendshapes: input_scale={bs_cfg['input_scale']:.6f}, ln_eps={bs_cfg['ln_eps']}")


if __name__ == "__main__":
    main()
