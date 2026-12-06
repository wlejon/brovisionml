// GPU-resident image preprocessing for brovisionml (Vulkan SPIR-V, CUDA PTX,
// Metal MSL, and CPU fallback).

#include "gpu_image_preprocess.h"
#include "gpu_mir_ops.h"

#include "brovisionml/dpt_preprocess.h"
#include "brovisionml/dsine_preprocess.h"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/gpu_opt.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/msl_target.hpp>
#include <brass/target/ptx_target.hpp>
#include <brass/target/spirv_target.hpp>

#include <broimage/geometric.h>
#include <brotensor/kernel_interop.h>
#include <brotensor/ops.h>
#include <brotensor/ops/concat.h>
#include <brotensor/ops/conv.h>
#include <brotensor/ops/elementwise.h>
#include <brotensor/ops/image.h>
#include <brotensor/ops/resize.h>
#include <brotensor/ops/spatial.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brovisionml {

namespace bt = ::brotensor;

namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("brovisionml gpu_preproc: " + msg);
}

using brass::BasicBlock;
using brass::Builder;
using brass::Function;
using brass::Module;
using brass::Type;
using brass::Value;
using brass::codegen::KernelBuilder;

enum class PrepKernelId : std::uint32_t {
    PlanarBicubicNorm = 0,
    PlanarAreaDownscale = 1,
};

enum class BackendKind : std::uint8_t { Vulkan = 0, Cuda = 1, Metal = 2 };

struct CompiledPrepKernel {
    brass::target::SpirvKernel spv;
    std::string ptx;
    std::string ptx_entry;
    brass::target::MslKernel msl;
    std::uint32_t lx = 16, ly = 16, lz = 1;
};

Value* clamp_i32(Builder& b, Value* v, Value* lo, Value* hi) {
    return b.build_select(b.build_slt(v, lo), lo, b.build_select(b.build_sgt(v, hi), hi, v));
}

// Kernel A: planar (1, 3*in_h*in_w) FP32 [0..255] -> bicubic Catmull-Rom (a=-0.5)
//           + optional uint8 round + /255 + ImageNet normalize -> (1, 3*out_h*out_w) FP32.
Function* build_planar_bicubic_norm_mir(Module& mod) {
    std::vector<Type> ptypes = {
        Type::ptr(), Type::ptr(),
        Type::i32(), Type::i32(), Type::i32(), Type::i32(), Type::i32(),
    };
    Function* fn = mod.create_function("planar_bicubic_norm", Type::void_type(),
                                       brass::Span<const Type>(ptypes));
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* done  = b.append_block("done");
    b.position_at_end(entry);

    Value* p_src      = b.add_param(Type::ptr());
    Value* p_dst      = b.add_param(Type::ptr());
    Value* p_in_w     = b.add_param(Type::i32());
    Value* p_in_h     = b.add_param(Type::i32());
    Value* p_out_w    = b.add_param(Type::i32());
    Value* p_out_h    = b.add_param(Type::i32());
    Value* p_round_u8 = b.add_param(Type::i32());

    auto ci = [&](std::int32_t v) { return b.build_iconst_i32(v); };
    auto cf = [&](float v) { return b.build_fconst_f32(v); };

    Value* x = b.build_add(b.build_mul(kb.ctaid_x(), ci(16)), kb.tid_x());
    Value* y = b.build_add(b.build_mul(kb.ctaid_y(), ci(16)), kb.tid_y());
    Value* ok = b.build_and(b.build_slt(x, p_out_w), b.build_slt(y, p_out_h));
    b.build_br_if(ok, body, done);

    b.position_at_end(body);
    Value* xs = b.build_sdiv(kb.i32_to_f32(p_in_w), kb.fmax(kb.i32_to_f32(p_out_w), cf(1.0f)));
    Value* ys = b.build_sdiv(kb.i32_to_f32(p_in_h), kb.fmax(kb.i32_to_f32(p_out_h), cf(1.0f)));

    Value* fy = b.build_sub(b.build_mul(b.build_add(kb.i32_to_f32(y), cf(0.5f)), ys), cf(0.5f));
    Value* iy = b.build_fptosi_i32_f32(b.build_floor_f32(fy));
    Value* ty = b.build_sub(fy, kb.i32_to_f32(iy));

    Value* fx = b.build_sub(b.build_mul(b.build_add(kb.i32_to_f32(x), cf(0.5f)), xs), cf(0.5f));
    Value* ix = b.build_fptosi_i32_f32(b.build_floor_f32(fx));
    Value* tx = b.build_sub(fx, kb.i32_to_f32(ix));

    auto cubic = [&](Value* t) -> Value* {
        Value* at = kb.fabs(t);
        Value* at2 = b.build_mul(at, at);
        Value* at3 = b.build_mul(at2, at);
        Value* w1 = b.build_add(b.build_sub(b.build_mul(cf(1.5f), at3), b.build_mul(cf(2.5f), at2)), cf(1.0f));
        Value* w2 = b.build_add(
            b.build_sub(b.build_add(b.build_mul(cf(-0.5f), at3), b.build_mul(cf(2.5f), at2)),
                        b.build_mul(cf(4.0f), at)),
            cf(2.0f));
        return b.build_select(b.build_slt(at, cf(1.0f)), w1,
                              b.build_select(b.build_slt(at, cf(2.0f)), w2, cf(0.0f)));
    };

    Value* zero_i = ci(0);
    Value* max_y = b.build_sub(p_in_h, ci(1));
    Value* max_x = b.build_sub(p_in_w, ci(1));
    Value* wy[4]; Value* wx[4]; Value* sy[4]; Value* sx[4];
    for (int k = 0; k < 4; ++k) {
        wy[k] = cubic(b.build_sub(cf(static_cast<float>(k - 1)), ty));
        wx[k] = cubic(b.build_sub(cf(static_cast<float>(k - 1)), tx));
        sy[k] = clamp_i32(b, b.build_add(iy, ci(k - 1)), zero_i, max_y);
        sx[k] = clamp_i32(b, b.build_add(ix, ci(k - 1)), zero_i, max_x);
    }

    Value* in_plane = b.build_mul(p_in_w, p_in_h);
    Value* out_plane = b.build_mul(p_out_w, p_out_h);
    Value* yx_off = b.build_add(b.build_mul(y, p_out_w), x);
    Value* do_round = b.build_ne(p_round_u8, ci(0));

    static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float kInvStd[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};

    for (int c = 0; c < 3; ++c) {
        Value* c_base = b.build_mul(ci(c), in_plane);
        Value* acc = cf(0.0f);
        for (int j = 0; j < 4; ++j) {
            Value* row = cf(0.0f);
            Value* row_base = b.build_add(c_base, b.build_mul(sy[j], p_in_w));
            for (int i = 0; i < 4; ++i) {
                Value* idx = b.build_zext_i64(b.build_add(row_base, sx[i]));
                Value* v = kb.load_f32_indexed(p_src, idx);
                row = b.build_fma_f32(wx[i], v, row);
            }
            acc = b.build_fma_f32(wy[j], row, acc);
        }
        acc = kb.clamp_f32(acc, cf(0.0f), cf(255.0f));
        Value* u_rnd = kb.i32_to_f32(b.build_fptosi_i32_f32(b.build_add(acc, cf(0.5f))));
        Value* val = b.build_select(do_round, u_rnd, acc);
        Value* norm = b.build_mul(
            b.build_sub(b.build_mul(val, cf(1.0f / 255.0f)), cf(kMean[c])),
            cf(kInvStd[c]));
        Value* dst_idx = b.build_zext_i64(b.build_add(b.build_mul(ci(c), out_plane), yx_off));
        kb.store_f32_indexed(p_dst, dst_idx, norm);
    }

    b.build_br(done);
    b.position_at_end(done);
    b.build_ret_void();
    return fn;
}

// Kernel B: exact fractional box/area downscale on planar (1, 3*in_h*in_w) FP32
//           -> (1, 3*out_h*out_w) FP32 (matches broimage::Filter::Area).
Function* build_planar_area_downscale_mir(Module& mod) {
    std::vector<Type> ptypes = {
        Type::ptr(), Type::ptr(),
        Type::i32(), Type::i32(), Type::i32(), Type::i32(),
    };
    Function* fn = mod.create_function("planar_area_downscale", Type::void_type(),
                                       brass::Span<const Type>(ptypes));
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry   = b.append_block("entry");
    BasicBlock* body    = b.append_block("body");
    BasicBlock* y_hdr   = b.append_block("y_hdr");
    BasicBlock* y_body  = b.append_block("y_body");
    BasicBlock* x_hdr   = b.append_block("x_hdr");
    BasicBlock* x_body  = b.append_block("x_body");
    BasicBlock* y_latch = b.append_block("y_latch");
    BasicBlock* epilog  = b.append_block("epilog");
    BasicBlock* done    = b.append_block("done");
    b.position_at_end(entry);

    Value* p_src   = b.add_param(Type::ptr());
    Value* p_dst   = b.add_param(Type::ptr());
    Value* p_in_w  = b.add_param(Type::i32());
    Value* p_in_h  = b.add_param(Type::i32());
    Value* p_out_w = b.add_param(Type::i32());
    Value* p_out_h = b.add_param(Type::i32());

    auto ci = [&](std::int32_t v) { return b.build_iconst_i32(v); };
    auto cf = [&](float v) { return b.build_fconst_f32(v); };

    Value* ox = b.build_add(b.build_mul(kb.ctaid_x(), ci(16)), kb.tid_x());
    Value* oy = b.build_add(b.build_mul(kb.ctaid_y(), ci(16)), kb.tid_y());
    Value* ok = b.build_and(b.build_slt(ox, p_out_w), b.build_slt(oy, p_out_h));
    b.build_br_if(ok, body, done);

    b.position_at_end(body);
    Value* sx = b.build_sdiv(kb.i32_to_f32(p_in_w), kb.fmax(kb.i32_to_f32(p_out_w), cf(1.0f)));
    Value* sy = b.build_sdiv(kb.i32_to_f32(p_in_h), kb.fmax(kb.i32_to_f32(p_out_h), cf(1.0f)));
    Value* fx0 = b.build_mul(kb.i32_to_f32(ox), sx);
    Value* fx1 = b.build_mul(kb.i32_to_f32(b.build_add(ox, ci(1))), sx);
    Value* fy0 = b.build_mul(kb.i32_to_f32(oy), sy);
    Value* fy1 = b.build_mul(kb.i32_to_f32(b.build_add(oy, ci(1))), sy);

    Value* ix0 = clamp_i32(b, b.build_fptosi_i32_f32(b.build_floor_f32(fx0)), ci(0), b.build_sub(p_in_w, ci(1)));
    Value* ix1 = clamp_i32(b, b.build_fptosi_i32_f32(b.build_ceil_f32(fx1)), b.build_add(ix0, ci(1)), p_in_w);
    Value* iy0 = clamp_i32(b, b.build_fptosi_i32_f32(b.build_floor_f32(fy0)), ci(0), b.build_sub(p_in_h, ci(1)));
    Value* iy1 = clamp_i32(b, b.build_fptosi_i32_f32(b.build_ceil_f32(fy1)), b.build_add(iy0, ci(1)), p_in_h);

    Value* in_plane = b.build_mul(p_in_w, p_in_h);
    Value* c1_off = in_plane;
    Value* c2_off = b.build_mul(in_plane, ci(2));

    // Loop variables: (iy, acc0, acc1, acc2, wsum)
    b.build_br(y_hdr, {iy0, cf(0.0f), cf(0.0f), cf(0.0f), cf(0.0f)});

    Value* iy    = b.add_block_param(y_hdr, Type::i32());
    Value* a0_y  = b.add_block_param(y_hdr, Type::f32());
    Value* a1_y  = b.add_block_param(y_hdr, Type::f32());
    Value* a2_y  = b.add_block_param(y_hdr, Type::f32());
    Value* ws_y  = b.add_block_param(y_hdr, Type::f32());
    b.position_at_end(y_hdr);
    b.build_br_if(b.build_slt(iy, iy1), y_body, epilog);

    b.position_at_end(y_body);
    Value* fiy = kb.i32_to_f32(iy);
    Value* wy_hi = kb.fmin(fy1, b.build_add(fiy, cf(1.0f)));
    Value* wy_lo = kb.fmax(fy0, fiy);
    Value* wy = kb.fmax(b.build_sub(wy_hi, wy_lo), cf(0.0f));
    Value* row_off = b.build_mul(iy, p_in_w);
    b.build_br(x_hdr, {ix0, a0_y, a1_y, a2_y, ws_y});

    Value* ix    = b.add_block_param(x_hdr, Type::i32());
    Value* a0_x  = b.add_block_param(x_hdr, Type::f32());
    Value* a1_x  = b.add_block_param(x_hdr, Type::f32());
    Value* a2_x  = b.add_block_param(x_hdr, Type::f32());
    Value* ws_x  = b.add_block_param(x_hdr, Type::f32());
    b.position_at_end(x_hdr);
    b.build_br_if(b.build_slt(ix, ix1), x_body, y_latch);

    b.position_at_end(x_body);
    Value* fix = kb.i32_to_f32(ix);
    Value* wx_hi = kb.fmin(fx1, b.build_add(fix, cf(1.0f)));
    Value* wx_lo = kb.fmax(fx0, fix);
    Value* wx = kb.fmax(b.build_sub(wx_hi, wx_lo), cf(0.0f));
    Value* w = b.build_mul(wx, wy);
    Value* pix = b.build_add(row_off, ix);
    Value* v0 = kb.load_f32_indexed(p_src, b.build_zext_i64(pix));
    Value* v1 = kb.load_f32_indexed(p_src, b.build_zext_i64(b.build_add(pix, c1_off)));
    Value* v2 = kb.load_f32_indexed(p_src, b.build_zext_i64(b.build_add(pix, c2_off)));
    Value* n_a0 = b.build_fma_f32(w, v0, a0_x);
    Value* n_a1 = b.build_fma_f32(w, v1, a1_x);
    Value* n_a2 = b.build_fma_f32(w, v2, a2_x);
    Value* n_ws = b.build_add(ws_x, w);
    b.build_br(x_hdr, {b.build_add(ix, ci(1)), n_a0, n_a1, n_a2, n_ws});

    b.position_at_end(y_latch);
    b.build_br(y_hdr, {b.build_add(iy, ci(1)), a0_x, a1_x, a2_x, ws_x});

    b.position_at_end(epilog);
    Value* inv_ws = b.build_sdiv(cf(1.0f), kb.fmax(ws_y, cf(1e-12f)));
    Value* out_plane = b.build_mul(p_out_w, p_out_h);
    Value* yx_off = b.build_add(b.build_mul(oy, p_out_w), ox);
    kb.store_f32_indexed(p_dst, b.build_zext_i64(yx_off), b.build_mul(a0_y, inv_ws));
    kb.store_f32_indexed(p_dst, b.build_zext_i64(b.build_add(out_plane, yx_off)), b.build_mul(a1_y, inv_ws));
    kb.store_f32_indexed(p_dst, b.build_zext_i64(b.build_add(b.build_mul(out_plane, ci(2)), yx_off)), b.build_mul(a2_y, inv_ws));
    b.build_br(done);

    b.position_at_end(done);
    b.build_ret_void();
    return fn;
}

const CompiledPrepKernel& get_prep_kernel(PrepKernelId id, BackendKind bk) {
    struct Cache {
        std::mutex mu;
        std::unordered_map<std::uint64_t, CompiledPrepKernel> map;
    };
    static auto* cache = new Cache();
    const std::uint64_t key = (static_cast<std::uint64_t>(id) << 8) | static_cast<std::uint64_t>(bk);
    {
        std::lock_guard<std::mutex> lk(cache->mu);
        if (auto it = cache->map.find(key); it != cache->map.end()) return it->second;
    }

    Module mod("brovisionml_preproc_mir");
    Function* fn = (id == PrepKernelId::PlanarBicubicNorm)
        ? build_planar_bicubic_norm_mir(mod)
        : build_planar_area_downscale_mir(mod);
    fn->rebuild_cfg_predecessors();
    brass::optimize_gpu_function(*fn, mod);

    CompiledPrepKernel ck;
    ck.lx = 16; ck.ly = 16; ck.lz = 1;
    if (bk == BackendKind::Vulkan) {
        brass::target::SpirvOptions opts;
        opts.stage = brass::target::SpirvStage::Compute;
        opts.local_size_x = ck.lx; opts.local_size_y = ck.ly; opts.local_size_z = ck.lz;
        opts.local_size_spec_constants = false;
        ck.spv = brass::target::SpirvTarget::compile(*fn, opts);
    } else if (bk == BackendKind::Cuda) {
        brass::target::PtxOptions opts;
        opts.sm_arch = "sm_70"; opts.ptx_version_major = 7; opts.ptx_version_minor = 0;
        ck.ptx = brass::target::PtxTarget::emit_function(*fn, opts);
        ck.ptx_entry = std::string(fn->name());
    } else {
        brass::target::MslOptions opts;
        opts.workgroup_x = ck.lx; opts.workgroup_y = ck.ly; opts.workgroup_z = ck.lz;
        ck.msl = brass::target::MslTarget::compile(*fn, opts);
    }

    std::lock_guard<std::mutex> lk(cache->mu);
    auto [it, _] = cache->map.emplace(key, std::move(ck));
    return it->second;
}

struct PrepArgSlot {
    bool is_ptr = false;
    std::array<std::uint8_t, 8> bytes{};
    std::uint32_t size = 0;

    static PrepArgSlot ptr(const bt::Tensor& t) {
        PrepArgSlot s;
        s.is_ptr = true;
        s.size = 8;
        const std::uint64_t addr = bt::interop::view(t).device_address;
        std::memcpy(s.bytes.data(), &addr, 8);
        return s;
    }
    static PrepArgSlot i32(std::int32_t v) {
        PrepArgSlot s;
        s.is_ptr = false;
        s.size = 4;
        std::memcpy(s.bytes.data(), &v, 4);
        return s;
    }
};

void dispatch_prep_mir(bt::Device dev, PrepKernelId id,
                       std::uint32_t gx, std::uint32_t gy,
                       const PrepArgSlot* args, std::size_t nargs) {
    const BackendKind bk = dev.is_vulkan() ? BackendKind::Vulkan
                         : dev.is_cuda()   ? BackendKind::Cuda
                                           : BackendKind::Metal;
    const CompiledPrepKernel& ck = get_prep_kernel(id, bk);
    std::string err;

    if (bk == BackendKind::Vulkan) {
        std::vector<std::uint8_t> push(ck.spv.push_constant_bytes, 0);
        if (ck.spv.params.size() != nargs) fail("SPIR-V param count mismatch");
        for (std::size_t i = 0; i < nargs; ++i) {
            std::memcpy(push.data() + ck.spv.params[i].offset, args[i].bytes.data(), args[i].size);
        }
        bt::interop::SpirvDispatchDesc desc;
        desc.words = ck.spv.words.data();
        desc.word_count = ck.spv.words.size();
        desc.entry_name = ck.spv.entry.c_str();
        desc.local_size[0] = ck.lx; desc.local_size[1] = ck.ly; desc.local_size[2] = ck.lz;
        desc.groups[0] = gx; desc.groups[1] = gy; desc.groups[2] = 1u;
        desc.push_data = push.data();
        desc.push_bytes = static_cast<std::uint32_t>(push.size());
        desc.local_size_spec_constants = false;
        if (!bt::interop::dispatch_spirv(dev, desc, &err)) fail(err);
        return;
    }

    if (bk == BackendKind::Cuda) {
        std::array<std::uint64_t, 12> storage{};
        std::array<void*, 12> kparams{};
        for (std::size_t i = 0; i < nargs; ++i) {
            std::memcpy(&storage[i], args[i].bytes.data(), args[i].size);
            kparams[i] = &storage[i];
        }
        bt::interop::PtxDispatchDesc desc;
        desc.ptx = ck.ptx.data();
        desc.ptx_bytes = ck.ptx.size();
        desc.entry_name = ck.ptx_entry.c_str();
        desc.local_size[0] = ck.lx; desc.local_size[1] = ck.ly; desc.local_size[2] = ck.lz;
        desc.groups[0] = gx; desc.groups[1] = gy; desc.groups[2] = 1u;
        desc.kernel_params = kparams.data();
        if (!bt::interop::dispatch_ptx(dev, desc, &err)) fail(err);
        return;
    }

    std::array<const void*, 8> bufs{};
    std::uint32_t nbufs = 0;
    std::array<std::uint8_t, 128> scalars{};
    std::size_t sidx = 0;
    for (std::size_t i = 0; i < nargs; ++i) {
        if (args[i].is_ptr) {
            std::uint64_t addr = 0;
            std::memcpy(&addr, args[i].bytes.data(), 8);
            bufs[nbufs++] = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(addr));
        } else {
            if (sidx < ck.msl.scalar_param_offsets.size()) {
                std::memcpy(scalars.data() + ck.msl.scalar_param_offsets[sidx],
                            args[i].bytes.data(), args[i].size);
            }
            ++sidx;
        }
    }
    bt::interop::MslDispatchDesc desc;
    desc.msl = ck.msl.source.data();
    desc.msl_bytes = ck.msl.source.size();
    desc.entry_name = ck.msl.entry_name.c_str();
    desc.local_size[0] = ck.lx; desc.local_size[1] = ck.ly; desc.local_size[2] = ck.lz;
    desc.groups[0] = gx; desc.groups[1] = gy; desc.groups[2] = 1u;
    desc.buffer_ptrs = bufs.data();
    desc.buffer_count = nbufs;
    desc.scalar_data = scalars.data();
    desc.scalar_bytes = static_cast<std::uint32_t>(ck.msl.scalar_params_bytes);
    desc.scalar_buffer_index = static_cast<std::uint32_t>(ck.msl.num_buffers);
    if (!bt::interop::dispatch_msl(dev, desc, &err)) fail(err);
}

// Constant-value pad2d via shift -> zero pad -> unshift (works on all backends).
bt::Tensor pad2d_constant(const bt::Tensor& x, int C, int H, int W,
                          int pt, int pb, int pl, int pr, float val) {
    if (pt == 0 && pb == 0 && pl == 0 && pr == 0) return x.clone();
    bt::Tensor out;
    if (val == 0.0f) {
        bt::pad2d_forward(x, 1, C, H, W, pt, pb, pl, pr, /*zero*/ 0, out);
        return out;
    }
    bt::Tensor shifted = x.clone();
    bt::add_scalar_inplace(shifted, -val);
    bt::pad2d_forward(shifted, 1, C, H, W, pt, pb, pl, pr, /*zero*/ 0, out);
    bt::add_scalar_inplace(out, val);
    return out;
}

bt::Tensor rgb_from_planar4(const bt::Tensor& planar4, int H, int W,
                            bool range_255, bool composite_white, bool bgr) {
    const int hw = H * W;
    const bt::Device dev = planar4.device;
    if (!composite_white && !bgr) {
        bt::Tensor rgb = bt::Tensor::empty_on(dev, 1, 3 * hw, bt::Dtype::FP32);
        bt::copy_d2d(planar4, 0, rgb, 0, 3 * hw);
        return rgb;
    }
    bt::Tensor r = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::Tensor g = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::Tensor b = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::copy_d2d(planar4, 0,      r, 0, hw);
    bt::copy_d2d(planar4, hw,     g, 0, hw);
    bt::copy_d2d(planar4, 2 * hw, b, 0, hw);
    if (composite_white) {
        bt::Tensor a = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
        bt::copy_d2d(planar4, 3 * hw, a, 0, hw);
        if (range_255) bt::scale_inplace(a, 1.0f / 255.0f);
        bt::clamp(a, 0.0f, 1.0f);
        // inv_a = white * (1 - a)
        const float white = range_255 ? 255.0f : 1.0f;
        bt::Tensor bg = a.clone();
        bt::scale_inplace(bg, -white);
        bt::add_scalar_inplace(bg, white);
        bt::mul_inplace(r, a); bt::add_inplace(r, bg);
        bt::mul_inplace(g, a); bt::add_inplace(g, bg);
        bt::mul_inplace(b, a); bt::add_inplace(b, bg);
    }
    bt::Tensor out;
    if (bgr) {
        bt::concat_nchw_channels({&b, &g, &r}, 1, H, W, {1, 1, 1}, out);
    } else {
        bt::concat_nchw_channels({&r, &g, &b}, 1, H, W, {1, 1, 1}, out);
    }
    return out;
}

bt::Tensor reorder_rgb_to_bgr(const bt::Tensor& rgb, int H, int W) {
    const int hw = H * W;
    const bt::Device dev = rgb.device;
    bt::Tensor r = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::Tensor g = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::Tensor b = bt::Tensor::empty_on(dev, 1, hw, bt::Dtype::FP32);
    bt::copy_d2d(rgb, 0,      r, 0, hw);
    bt::copy_d2d(rgb, hw,     g, 0, hw);
    bt::copy_d2d(rgb, 2 * hw, b, 0, hw);
    bt::Tensor out;
    bt::concat_nchw_channels({&b, &g, &r}, 1, H, W, {1, 1, 1}, out);
    return out;
}

}  // namespace

void extract_rgba8_host(const ImageInput& in, std::vector<std::uint8_t>& out_rgba) {
    if (!in.valid()) fail("extract_rgba8_host: invalid ImageInput");
    const std::size_t npix = static_cast<std::size_t>(in.width) * in.height;
    out_rgba.resize(npix * 4);
    if (!in.is_tensor()) {
        const int ch = in.channels;
        if (ch == 4) {
            std::memcpy(out_rgba.data(), in.host_pixels, npix * 4);
        } else if (ch == 3) {
            for (std::size_t i = 0; i < npix; ++i) {
                out_rgba[i * 4 + 0] = in.host_pixels[i * 3 + 0];
                out_rgba[i * 4 + 1] = in.host_pixels[i * 3 + 1];
                out_rgba[i * 4 + 2] = in.host_pixels[i * 3 + 2];
                out_rgba[i * 4 + 3] = 255;
            }
        } else {
            for (std::size_t i = 0; i < npix; ++i) {
                const std::uint8_t g = in.host_pixels[i];
                out_rgba[i * 4 + 0] = g;
                out_rgba[i * 4 + 1] = g;
                out_rgba[i * 4 + 2] = g;
                out_rgba[i * 4 + 3] = 255;
            }
        }
        return;
    }

    const bt::Tensor& t = *in.tensor;
    const int hw = in.width * in.height;
    if (t.rows == hw && t.cols == 4 && t.dtype == bt::Dtype::INT8) {
        std::string err;
        if (!bt::interop::copy_bytes_from_tensor(t, out_rgba.data(), out_rgba.size(), &err)) {
            fail("extract_rgba8_host: " + err);
        }
        return;
    }
    bt::Tensor host = (t.device == bt::Device::CPU) ? t.clone() : t.to(bt::Device::CPU);
    if (host.dtype != bt::Dtype::FP32) fail("extract_rgba8_host: unsupported tensor dtype");
    const float* fp = host.host_f32();
    auto to_u8 = [](float v) -> std::uint8_t {
        float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        return static_cast<std::uint8_t>(std::lround(c * 255.0f));
    };
    if (t.rows == hw && t.cols == 4) {
        for (std::size_t i = 0; i < npix * 4; ++i) out_rgba[i] = to_u8(fp[i]);
    } else if (t.rows == hw && t.cols == 3) {
        for (std::size_t i = 0; i < npix; ++i) {
            out_rgba[i * 4 + 0] = to_u8(fp[i * 3 + 0]);
            out_rgba[i * 4 + 1] = to_u8(fp[i * 3 + 1]);
            out_rgba[i * 4 + 2] = to_u8(fp[i * 3 + 2]);
            out_rgba[i * 4 + 3] = 255;
        }
    } else if ((t.rows == 1 && t.cols == 3 * hw) || (t.rows == 3 && t.cols == hw)) {
        for (std::size_t i = 0; i < npix; ++i) {
            out_rgba[i * 4 + 0] = to_u8(fp[i]);
            out_rgba[i * 4 + 1] = to_u8(fp[npix + i]);
            out_rgba[i * 4 + 2] = to_u8(fp[2 * npix + i]);
            out_rgba[i * 4 + 3] = 255;
        }
    } else {
        fail("extract_rgba8_host: unsupported tensor shape");
    }
}

namespace gpu_preproc {

bt::Tensor to_planar_rgb_f32(const ImageInput& in, bt::Device dev,
                             bool range_255, bool composite_white, bool bgr) {
    if (!in.valid()) fail("to_planar_rgb_f32: invalid ImageInput");
    const int W = in.width, H = in.height;
    const int hw = W * H;

    if (!in.is_tensor()) {
        // Host byte input: pack planar FP32 on host then upload once to dev.
        bt::Tensor host = bt::Tensor::mat(1, 3 * hw);
        float* dst = host.host_f32_mut();
        const float scale = range_255 ? 1.0f : (1.0f / 255.0f);
        const int ch = in.channels;
        for (int i = 0; i < hw; ++i) {
            const std::uint8_t* p = in.host_pixels + static_cast<std::size_t>(i) * ch;
            float r = static_cast<float>(p[0]);
            float g = static_cast<float>(ch == 1 ? p[0] : p[1]);
            float b = static_cast<float>(ch == 1 ? p[0] : p[2]);
            if (composite_white && ch == 4) {
                const float a = static_cast<float>(p[3]) * (1.0f / 255.0f);
                const float inv = 255.0f * (1.0f - a);
                r = r * a + inv;
                g = g * a + inv;
                b = b * a + inv;
            }
            if (bgr) std::swap(r, b);
            dst[i]          = r * scale;
            dst[hw + i]     = g * scale;
            dst[2 * hw + i] = b * scale;
        }
        return (dev == bt::Device::CPU) ? host : host.to(dev);
    }

    const bt::Tensor& src_in = *in.tensor;
    bt::Tensor moved;
    const bt::Tensor& src = (src_in.device == dev) ? src_in : (moved = src_in.to(dev));

    // Layout 1: [H*W, 4] Dtype::INT8 (unsigned RGBA8 bytes [0..255]).
    if (src.rows == hw && src.cols == 4 && src.dtype == bt::Dtype::INT8) {
        bt::Tensor rgba4 = bt::Tensor::empty_on(dev, 1, 4 * hw, bt::Dtype::FP32);
        const float scale = range_255 ? 1.0f : (1.0f / 255.0f);
        bt::image_u8_to_f32_nhwc_to_nchw(static_cast<const std::uint8_t*>(src.data),
                                         1, H, W, 4, scale, 0.0f, rgba4);
        return rgb_from_planar4(rgba4, H, W, range_255, composite_white, bgr);
    }

    // Layout 2: [H*W, 4] Dtype::FP32 ([0..1] RGBA).
    if (src.rows == hw && src.cols == 4 && src.dtype == bt::Dtype::FP32) {
        bt::Tensor planar4;
        bt::sequence_to_nchw(src, 1, 4, H, W, planar4);  // (1, 4*H*W)
        bt::clamp(planar4, 0.0f, 1.0f);
        if (range_255) bt::scale_inplace(planar4, 255.0f);
        return rgb_from_planar4(planar4, H, W, range_255, composite_white, bgr);
    }

    // Layout 3: [H*W, 3] Dtype::FP32 ([0..1] RGB).
    if (src.rows == hw && src.cols == 3 && src.dtype == bt::Dtype::FP32) {
        bt::Tensor rgb;
        bt::sequence_to_nchw(src, 1, 3, H, W, rgb);  // (1, 3*H*W)
        bt::clamp(rgb, 0.0f, 1.0f);
        if (range_255) bt::scale_inplace(rgb, 255.0f);
        return bgr ? reorder_rgb_to_bgr(rgb, H, W) : rgb;
    }

    // Layout 4: [1, 3*H*W] or [3, H*W] Dtype::FP32 ([0..1] planar RGB).
    if (((src.rows == 1 && src.cols == 3 * hw) || (src.rows == 3 && src.cols == hw)) &&
        src.dtype == bt::Dtype::FP32) {
        bt::Tensor rgb = bt::Tensor::empty_on(dev, 1, 3 * hw, bt::Dtype::FP32);
        bt::copy_d2d(src, 0, rgb, 0, 3 * hw);
        bt::clamp(rgb, 0.0f, 1.0f);
        if (range_255) bt::scale_inplace(rgb, 255.0f);
        return bgr ? reorder_rgb_to_bgr(rgb, H, W) : rgb;
    }

    fail("to_planar_rgb_f32: unsupported tensor shape/dtype (expected [H*W,4] u8/f32, [H*W,3] f32, or [1,3*H*W]/[3,H*W] f32)");
}

void normalize_nchw(const bt::Tensor& rgb01, int H, int W,
                    const float mean[3], const float stdv[3], bt::Tensor& out) {
    bt::Tensor m_h = bt::Tensor::mat(3, 1);
    bt::Tensor s_h = bt::Tensor::mat(3, 1);
    for (int c = 0; c < 3; ++c) {
        m_h.host_f32_mut()[c] = mean[c];
        s_h.host_f32_mut()[c] = stdv[c];
    }
    const bt::Device dev = rgb01.device;
    bt::Tensor m = (dev == bt::Device::CPU) ? std::move(m_h) : m_h.to(dev);
    bt::Tensor s = (dev == bt::Device::CPU) ? std::move(s_h) : s_h.to(dev);
    bt::image_normalize(rgb01, m, s, 1, 3, H, W, out);
}

void planar_bicubic_norm(const bt::Tensor& src_255,
                         int in_w, int in_h, int out_w, int out_h,
                         bool round_u8, bt::Tensor& out) {
    const bt::Device dev = src_255.device;
    if (dev.is_gpu()) {
        out = bt::Tensor::empty_on(dev, 1, 3 * out_w * out_h, bt::Dtype::FP32);
        const auto gx = static_cast<std::uint32_t>((out_w + 15) / 16);
        const auto gy = static_cast<std::uint32_t>((out_h + 15) / 16);
        const PrepArgSlot args[7] = {
            PrepArgSlot::ptr(src_255),
            PrepArgSlot::ptr(out),
            PrepArgSlot::i32(in_w),
            PrepArgSlot::i32(in_h),
            PrepArgSlot::i32(out_w),
            PrepArgSlot::i32(out_h),
            PrepArgSlot::i32(round_u8 ? 1 : 0),
        };
        dispatch_prep_mir(dev, PrepKernelId::PlanarBicubicNorm, gx, gy, args, 7);
        return;
    }

    // CPU reference path.
    out = bt::Tensor::mat(1, 3 * out_w * out_h);
    std::vector<float> resized(static_cast<std::size_t>(3) * out_w * out_h);
    broimage::resize_chw_f32(src_255.host_f32(), in_w, in_h, 3,
                             resized.data(), out_w, out_h, broimage::Filter::Bicubic);
    float* dst = out.host_f32_mut();
    const std::size_t plane = static_cast<std::size_t>(out_w) * out_h;
    for (int c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < plane; ++i) {
            float v = std::clamp(resized[static_cast<std::size_t>(c) * plane + i], 0.0f, 255.0f);
            if (round_u8) v = std::floor(v + 0.5f);
            dst[static_cast<std::size_t>(c) * plane + i] =
                (v * (1.0f / 255.0f) - kImageNetMean[c]) / kImageNetStd[c];
        }
    }
}

void planar_area_downscale(const bt::Tensor& src,
                           int in_w, int in_h, int out_w, int out_h,
                           bt::Tensor& out) {
    const bt::Device dev = src.device;
    if (dev.is_gpu()) {
        out = bt::Tensor::empty_on(dev, 1, 3 * out_w * out_h, bt::Dtype::FP32);
        const auto gx = static_cast<std::uint32_t>((out_w + 15) / 16);
        const auto gy = static_cast<std::uint32_t>((out_h + 15) / 16);
        const PrepArgSlot args[6] = {
            PrepArgSlot::ptr(src),
            PrepArgSlot::ptr(out),
            PrepArgSlot::i32(in_w),
            PrepArgSlot::i32(in_h),
            PrepArgSlot::i32(out_w),
            PrepArgSlot::i32(out_h),
        };
        dispatch_prep_mir(dev, PrepKernelId::PlanarAreaDownscale, gx, gy, args, 6);
        return;
    }

    out = bt::Tensor::mat(1, 3 * out_w * out_h);
    broimage::resize_chw_f32(src.host_f32(), in_w, in_h, 3,
                             out.host_f32_mut(), out_w, out_h, broimage::Filter::Area);
}

// ── Model-specific preprocessors ────────────────────────────────────────────

bt::Tensor preprocess_dpt(const ImageInput& in, bt::Device dev,
                          int input_size, int multiple, bool keep_aspect,
                          int& out_w, int& out_h) {
    dpt::resize_output_size(in.width, in.height, input_size, multiple,
                            keep_aspect, out_w, out_h);
    bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
    bt::Tensor out;
    planar_bicubic_norm(rgb255, in.width, in.height, out_w, out_h, /*round_u8=*/true, out);
    return out;
}

dsine::PreprocessedImage preprocess_dsine(const ImageInput& in, bt::Device dev,
                                          float fov_deg, int max_resolution,
                                          int& work_w, int& work_h) {
    const int orig_w = in.width, orig_h = in.height;
    work_w = orig_w;
    work_h = orig_h;
    bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
    if (max_resolution > 0 && std::max(orig_w, orig_h) > max_resolution) {
        const float s = static_cast<float>(max_resolution) /
                        static_cast<float>(std::max(orig_w, orig_h));
        work_w = std::max(1, static_cast<int>(std::lround(orig_w * s)));
        work_h = std::max(1, static_cast<int>(std::lround(orig_h * s)));
        bt::Tensor down;
        planar_area_downscale(rgb255, orig_w, orig_h, work_w, work_h, down);
        rgb255 = std::move(down);
    }

    const int pad_w = ((work_w + 31) / 32) * 32;
    const int pad_h = ((work_h + 31) / 32) * 32;
    const int gap_w = pad_w - work_w;
    const int gap_h = pad_h - work_h;
    const int pad_l = gap_w / 2, pad_r = gap_w - pad_l;
    const int pad_t = gap_h / 2, pad_b = gap_h - pad_t;

    // DSINE pads with 0 in [0..255] BEFORE ImageNet normalize.
    bt::Tensor padded = pad2d_constant(rgb255, 3, work_h, work_w, pad_t, pad_b, pad_l, pad_r, 0.0f);
    bt::scale_inplace(padded, 1.0f / 255.0f);
    bt::Tensor norm;
    normalize_nchw(padded, pad_h, pad_w, kImageNetMean, kImageNetStd, norm);

    dsine::PreprocessedImage pp;
    pp.pixels = std::move(norm);
    pp.transform.orig_w = work_w;
    pp.transform.orig_h = work_h;
    pp.transform.pad_l = pad_l;
    pp.transform.pad_r = pad_r;
    pp.transform.pad_t = pad_t;
    pp.transform.pad_b = pad_b;
    pp.transform.pad_w = pad_w;
    pp.transform.pad_h = pad_h;
    pp.intrins = dsine::intrins_from_fov(work_h, work_w, fov_deg);
    pp.intrins.cx += static_cast<float>(pad_l);
    pp.intrins.cy += static_cast<float>(pad_t);
    return pp;
}

bt::Tensor preprocess_sam(const ImageInput& in, bt::Device dev,
                          int img_size, sam::ImageTransform& out_tr) {
    const int orig_w = in.width, orig_h = in.height;
    int new_w = 0, new_h = 0;
    sam::preprocess_shape(orig_w, orig_h, img_size, new_w, new_h);

    out_tr.orig_w = orig_w;
    out_tr.orig_h = orig_h;
    out_tr.resized_w = new_w;
    out_tr.resized_h = new_h;
    out_tr.input_size = img_size;
    out_tr.scale = static_cast<float>(img_size) /
                   static_cast<float>(std::max(orig_w, orig_h));

    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor rs;
    if (orig_w == new_w && orig_h == new_h) {
        rs = std::move(rgb01);
    } else {
        bt::interp2d_forward(rgb01, 1, 3, orig_h, orig_w, new_h, new_w, /*bilinear*/ 1, rs);
    }
    bt::Tensor norm;
    normalize_nchw(rs, new_h, new_w, kImageNetMean, kImageNetStd, norm);
    return pad2d_constant(norm, 3, new_h, new_w, 0, img_size - new_h, 0, img_size - new_w, 0.0f);
}

bt::Tensor preprocess_sam2(const ImageInput& in, bt::Device dev, int img_size) {
    const int orig_w = in.width, orig_h = in.height;
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor rs;
    if (orig_w == img_size && orig_h == img_size) {
        rs = std::move(rgb01);
    } else if (orig_w > img_size || orig_h > img_size) {
        planar_area_downscale(rgb01, orig_w, orig_h, img_size, img_size, rs);
    } else {
        bt::interp2d_forward(rgb01, 1, 3, orig_h, orig_w, img_size, img_size, /*bilinear*/ 1, rs);
    }
    bt::Tensor out;
    normalize_nchw(rs, img_size, img_size, kImageNetMean, kImageNetStd, out);
    return out;
}

bt::Tensor preprocess_birefnet(const ImageInput& in, bt::Device dev, int model_size) {
    const int orig_w = in.width, orig_h = in.height;
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor rs;
    if (orig_w == model_size && orig_h == model_size) {
        rs = std::move(rgb01);
    } else {
        bt::interp2d_align_corners_forward(rgb01, 1, 3, orig_h, orig_w, model_size, model_size, 1, rs);
    }
    bt::Tensor out;
    normalize_nchw(rs, model_size, model_size, kImageNetMean, kImageNetStd, out);
    return out;
}

hed::PreprocessedImage preprocess_hed(const ImageInput& in, bt::Device dev, int detect_resolution) {
    const int orig_w = in.width, orig_h = in.height;
    int proc_w = orig_w, proc_h = orig_h;
    if (detect_resolution > 0) {
        const float s = static_cast<float>(detect_resolution) /
                        static_cast<float>(std::max(orig_w, orig_h));
        proc_w = std::max(1, static_cast<int>(std::lround(orig_w * s)));
        proc_h = std::max(1, static_cast<int>(std::lround(orig_h * s)));
    }
    bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
    bt::Tensor px;
    if (proc_w == orig_w && proc_h == orig_h) {
        px = std::move(rgb255);
    } else {
        bt::interp2d_forward(rgb255, 1, 3, orig_h, orig_w, proc_h, proc_w, 1, px);
    }
    hed::PreprocessedImage pp;
    pp.pixels = std::move(px);
    pp.transform.orig_w = orig_w;
    pp.transform.orig_h = orig_h;
    pp.transform.proc_w = proc_w;
    pp.transform.proc_h = proc_h;
    return pp;
}

lineart::PreprocessedImage preprocess_lineart(const ImageInput& in, bt::Device dev, int detect_resolution) {
    const int orig_w = in.width, orig_h = in.height;
    int proc_w = orig_w, proc_h = orig_h;
    if (detect_resolution > 0) {
        const float s = static_cast<float>(detect_resolution) /
                        static_cast<float>(std::max(orig_w, orig_h));
        proc_w = std::max(1, static_cast<int>(std::lround(orig_w * s)));
        proc_h = std::max(1, static_cast<int>(std::lround(orig_h * s)));
    }
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor px;
    if (proc_w == orig_w && proc_h == orig_h) {
        px = std::move(rgb01);
    } else {
        bt::interp2d_forward(rgb01, 1, 3, orig_h, orig_w, proc_h, proc_w, 1, px);
    }
    lineart::PreprocessedImage pp;
    pp.pixels = std::move(px);
    pp.transform.orig_w = orig_w;
    pp.transform.orig_h = orig_h;
    pp.transform.proc_w = proc_w;
    pp.transform.proc_h = proc_h;
    return pp;
}

bt::Tensor preprocess_mlsd(const ImageInput& in, bt::Device dev, int model_size) {
    bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
    bt::Tensor rs;
    if (in.width == model_size && in.height == model_size) {
        rs = std::move(rgb255);
    } else {
        bt::interp2d_forward(rgb255, 1, 3, in.height, in.width, model_size, model_size, 1, rs);
    }
    bt::scale_inplace(rs, 1.0f / 127.5f);
    bt::add_scalar_inplace(rs, -1.0f);
    // 4th channel = constant (1 / 127.5 - 1) matching mlsd_preprocess.cpp.
    bt::Tensor ones = bt::Tensor::zeros_on(dev, 1, model_size * model_size, bt::Dtype::FP32);
    bt::add_scalar_inplace(ones, 1.0f / 127.5f - 1.0f);
    bt::Tensor out;
    bt::concat_nchw_channels({&rs, &ones}, 1, model_size, model_size, {3, 1}, out);
    return out;
}

openpose::PreprocessedImage preprocess_openpose(const ImageInput& in, bt::Device dev, int detect_resolution) {
    const int orig_w = in.width, orig_h = in.height;
    const double k = static_cast<double>(detect_resolution) /
                     static_cast<double>(std::min(orig_h, orig_w));
    const int det_h = std::max(64, static_cast<int>(std::lround(orig_h * k / 64.0)) * 64);
    const int det_w = std::max(64, static_cast<int>(std::lround(orig_w * k / 64.0)) * 64);
    const float scale = 184.0f / static_cast<float>(det_h);
    const int net_h = std::max(1, static_cast<int>(std::lround(det_h * scale)));
    const int net_w = std::max(1, static_cast<int>(std::lround(det_w * scale)));
    const int pad_b = (8 - (net_h % 8)) % 8;
    const int pad_r = (8 - (net_w % 8)) % 8;
    const int pad_h = net_h + pad_b;
    const int pad_w = net_w + pad_r;

    // Composite RGBA over white, flip RGB -> BGR, in [0..255].
    bt::Tensor bgr255 = to_planar_rgb_f32(in, dev, /*range_255=*/true,
                                          /*composite_white=*/true, /*bgr=*/true);
    bt::Tensor rs;
    if (orig_w == net_w && orig_h == net_h) {
        rs = std::move(bgr255);
    } else if (orig_w > net_w || orig_h > net_h) {
        planar_area_downscale(bgr255, orig_w, orig_h, net_w, net_h, rs);
    } else {
        bt::interp2d_forward(bgr255, 1, 3, orig_h, orig_w, net_h, net_w, 1, rs);
    }
    bt::Tensor padded = pad2d_constant(rs, 3, net_h, net_w, 0, pad_b, 0, pad_r, 128.0f);
    bt::scale_inplace(padded, 1.0f / 256.0f);
    bt::add_scalar_inplace(padded, -0.5f);

    openpose::PreprocessedImage pp;
    pp.pixels = std::move(padded);
    pp.transform.detect_w = det_w;
    pp.transform.detect_h = det_h;
    pp.transform.test_w = net_w;
    pp.transform.test_h = net_h;
    pp.transform.pad_down = pad_b;
    pp.transform.pad_right = pad_r;
    pp.transform.pad_w = pad_w;
    pp.transform.pad_h = pad_h;
    pp.transform.scale = scale;
    return pp;
}

bt::Tensor preprocess_segformer(const ImageInput& in, bt::Device dev, int model_size) {
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor rs;
    if (in.width == model_size && in.height == model_size) {
        rs = std::move(rgb01);
    } else {
        bt::interp2d_forward(rgb01, 1, 3, in.height, in.width, model_size, model_size, 1, rs);
    }
    bt::Tensor out;
    normalize_nchw(rs, model_size, model_size, kImageNetMean, kImageNetStd, out);
    return out;
}

owlv2::Pixels preprocess_owlv2(const ImageInput& in, bt::Device dev, int image_size) {
    const int W = in.width, H = in.height;
    const int S = std::max(W, H);
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor sq = pad2d_constant(rgb01, 3, H, W, 0, S - H, 0, S - W, 0.5f);

    const double factor = static_cast<double>(S) / static_cast<double>(image_size);
    const double sigma = std::max((factor - 1.0) / 2.0, 0.0);
    if (sigma > 0.0) {
        const int radius = static_cast<int>(std::ceil(3.0 * sigma));
        const int k = 2 * radius + 1;
        // Reflect pad requires radius < S; if S is tiny, fall back to direct area/bilinear.
        if (radius > 0 && radius < S) {
            std::vector<float> g(static_cast<std::size_t>(k));
            double sum = 0.0;
            for (int i = 0; i < k; ++i) {
                const double x = static_cast<double>(i - radius) / sigma;
                g[i] = static_cast<float>(std::exp(-0.5 * x * x));
                sum += g[i];
            }
            for (float& v : g) v = static_cast<float>(v / sum);

            bt::Tensor kw_h = bt::Tensor::mat(3, k);
            for (int c = 0; c < 3; ++c) {
                std::memcpy(kw_h.host_f32_mut() + c * k, g.data(), static_cast<std::size_t>(k) * sizeof(float));
            }
            bt::Tensor kw = (dev == bt::Device::CPU) ? std::move(kw_h) : kw_h.to(dev);

            // Vertical 1D depthwise conv (k x 1), then horizontal 1D depthwise conv (1 x k).
            bt::Tensor vp, vout, hp, hout;
            bt::pad2d_forward(sq, 1, 3, S, S, radius, radius, 0, 0, /*reflect*/ 1, vp);
            bt::conv2d_forward(vp, kw, nullptr, 1, 3, S + 2 * radius, S,
                               3, k, 1, 1, 1, 0, 0, 1, 1, /*groups=*/3, vout);
            bt::pad2d_forward(vout, 1, 3, S, S, 0, 0, radius, radius, /*reflect*/ 1, hp);
            bt::conv2d_forward(hp, kw, nullptr, 1, 3, S, S + 2 * radius,
                               3, 1, k, 1, 1, 0, 0, 1, 1, /*groups=*/3, hout);
            sq = std::move(hout);
        }
    }

    bt::Tensor rs;
    if (S == image_size) {
        rs = std::move(sq);
    } else {
        bt::interp2d_forward(sq, 1, 3, S, S, image_size, image_size, /*bilinear*/ 1, rs);
    }
    bt::clamp(rs, 0.0f, 1.0f);
    bt::Tensor norm;
    normalize_nchw(rs, image_size, image_size, kClipMean, kClipStd, norm);

    owlv2::Pixels out;
    out.nchw = std::move(norm);
    out.width = W;
    out.height = H;
    out.padded = S;
    return out;
}

bt::Tensor preprocess_dino(const ImageInput& in, bt::Device dev, int size, bool bicubic) {
    if (bicubic) {
        bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
        bt::Tensor out;
        planar_bicubic_norm(rgb255, in.width, in.height, size, size, /*round_u8=*/true, out);
        return out;
    }
    bt::Tensor rgb01 = to_planar_rgb_f32(in, dev, /*range_255=*/false);
    bt::Tensor rs;
    if (in.width == size && in.height == size) {
        rs = std::move(rgb01);
    } else {
        bt::interp2d_forward(rgb01, 1, 3, in.height, in.width, size, size, /*bilinear*/ 1, rs);
    }
    bt::Tensor out;
    normalize_nchw(rs, size, size, kImageNetMean, kImageNetStd, out);
    return out;
}

bt::Tensor preprocess_stylegan3(const ImageInput& in, bt::Device dev, int resolution) {
    if (in.width != resolution || in.height != resolution) {
        fail("stylegan3 invert: target dimensions must match generator resolution");
    }
    bt::Tensor rgb255 = to_planar_rgb_f32(in, dev, /*range_255=*/true);
    bt::add_scalar_inplace(rgb255, -128.0f);
    bt::scale_inplace(rgb255, 1.0f / 127.5f);
    return rgb255;
}

std::vector<detail::MirAuditShader> compile_preprocess_mir_for_audit() {
    static constexpr std::pair<const char*, PrepKernelId> kAll[] = {
        {"planar_bicubic_norm",   PrepKernelId::PlanarBicubicNorm},
        {"planar_area_downscale", PrepKernelId::PlanarAreaDownscale},
    };
    std::vector<detail::MirAuditShader> out;
    out.reserve(2);
    for (const auto& [name, id] : kAll) {
        const CompiledPrepKernel& vk_ck = get_prep_kernel(id, BackendKind::Vulkan);
        const CompiledPrepKernel& cu_ck = get_prep_kernel(id, BackendKind::Cuda);
        if (cu_ck.ptx.empty()) fail(std::string("PTX emit failed for ") + name);
        const CompiledPrepKernel& mtl_ck = get_prep_kernel(id, BackendKind::Metal);
        if (mtl_ck.msl.source.empty()) fail(std::string("MSL emit failed for ") + name);
        out.push_back(detail::MirAuditShader{name, vk_ck.spv.words});
    }
    return out;
}

}  // namespace gpu_preproc

}  // namespace brovisionml
