// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/prefill/act_contract.hpp - W0-2 activation dtype, layout, rotation state, and FP32 reference switch.
//
// Prevents silent FP16/BF16 uint16_t* mixups, rotation-state confusion, and element-vs-byte stride mismatches across
// prefill engines and shared GEMM / row / activation kernels.
#pragma once

#include "strata/platform/env.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::prefill {

/// Storage dtype for activation and intermediate tensors (forbids untyped uint16_t* interpretation).
enum class ActDtype : uint8_t {
    None     = 0,
    FP32     = 1,   // 4 bytes/elem (IEEE 754 binary32)
    FP16     = 2,   // 2 bytes/elem (IEEE 754 binary16, finite max 65504)
    BF16     = 3,   // 2 bytes/elem (bfloat16, RNE)
    I8       = 4,   // 1 byte/elem  (signed int8, paired with external scale)
    FP8_E4M3 = 5,   // 1 byte/elem  (OCP E4M3FN, max 448.0, paired with external scale)
};

constexpr size_t act_dtype_bytes(ActDtype dt) noexcept {
    switch (dt) {
        case ActDtype::FP32:     return 4;
        case ActDtype::FP16:
        case ActDtype::BF16:     return 2;
        case ActDtype::I8:
        case ActDtype::FP8_E4M3: return 1;
        default:                 return 0;
    }
}

constexpr const char* act_dtype_name(ActDtype dt) noexcept {
    switch (dt) {
        case ActDtype::FP32:     return "fp32";
        case ActDtype::FP16:     return "fp16";
        case ActDtype::BF16:     return "bf16";
        case ActDtype::I8:       return "i8";
        case ActDtype::FP8_E4M3: return "fp8_e4m3";
        default:                 return "none";
    }
}

/// Internal accumulation precision contract.
enum class AccumDtype : uint8_t {
    FP32  = 0,   // Default (Norm / Softmax / GDN / RoPE / Residual / standard GEMM)
    INT32 = 1,   // W8A8 / iq_mmq / iqr_mma integer dot -> FP32 scale restore
    FP16  = 2,   // Conditional only (dense_half_sums_ && half_ok() && !fp32_ref)
};

/// FWHT / Hadamard rotation state (replaces single bool x16_rotated).
enum class RotState : uint8_t {
    None                  = 0,
    GgufHadamard          = 1,   // GGUF w.hdmd_block + w.hdmd_signs
    RadFwht128Orthonormal = 2,   // .rad: (1/sqrt(128)) * fwht128 (paired with weight * sqrt(128))
    RadFwht128UnnormI8    = 3,   // .rad iqr: unnormalized fwht128 + int8 quantized
    W8A8Sylvester256      = 4,   // rows_i8: Sylvester Hadamard 256 / 16
    W8A8Regular256        = 5,   // rows_i8: Regular Hadamard 256 / 16
    KvI4rSigned           = 6,   // kv_i4r: H_D / sqrt(HD)
    KvTcq256Signed        = 7,   // kv_tcq: signed 256-pt Hadamard
    KvQ4256               = 8,   // kv_q4:  unsigned 256-pt Hadamard
};

/// Scale granularity for quantized activations (I8 / FP8_E4M3).
enum class ScaleGranularity : uint8_t {
    None      = 0,   // FP32 / FP16 / BF16
    PerTensor = 1,   // scalar 1 float
    PerRow    = 2,   // [rows] float (W8A8 rows_i8, FP8 rows_fp8, iqr PerRow)
    Group32   = 3,   // [rows, cols/32] float (MMQ Q8_1, MXFP4 Q8_32)
    Group128  = 4,   // [rows, cols/128] float (IQR Group128, FP8 blockwise)
    Group256  = 5,   // [rows, cols/256] float (IQR Group256)
};

/// Typed 2D row-major activation view [rows, cols]; `ld_elems` is always in elements (never bytes).
struct ActView {
    void*            data       = nullptr;
    int64_t          rows       = 0;
    int64_t          cols       = 0;
    int64_t          ld_elems   = 0;
    ActDtype         dtype      = ActDtype::None;
    RotState         rot        = RotState::None;
    uint16_t         rot_block  = 0;
    const float*     rot_signs  = nullptr;
    float*           scale      = nullptr;
    ScaleGranularity scale_gran = ScaleGranularity::None;
    bool             saturated  = false;
    uint64_t         cap_bytes  = 0;

    size_t row_bytes() const noexcept { return static_cast<size_t>(ld_elems) * act_dtype_bytes(dtype); }
    size_t used_bytes() const noexcept { return static_cast<size_t>(rows) * row_bytes(); }
    bool   valid() const noexcept {
        return data != nullptr && dtype != ActDtype::None && rows >= 0 && cols >= 0 && ld_elems >= cols &&
               (cap_bytes == 0 || used_bytes() <= cap_bytes);
    }

    float*    as_f32() const { require(ActDtype::FP32);     return static_cast<float*>(data); }
    uint16_t* as_f16() const { require(ActDtype::FP16);     return static_cast<uint16_t*>(data); }
    uint16_t* as_bf16() const { require(ActDtype::BF16);    return static_cast<uint16_t*>(data); }
    int8_t*   as_i8() const  { require(ActDtype::I8);       return static_cast<int8_t*>(data); }
    uint8_t*  as_fp8() const { require(ActDtype::FP8_E4M3); return static_cast<uint8_t*>(data); }

    void require(ActDtype expect) const {
        if (dtype != expect)
            throw std::logic_error(std::string("ActView dtype mismatch: expected ") + act_dtype_name(expect) +
                                   ", got " + act_dtype_name(dtype));
    }
    void require_rot(RotState expect, uint16_t blk = 0, const float* signs = nullptr) const {
        if (rot != expect || (blk != 0 && rot_block != blk) ||
            (expect == RotState::GgufHadamard && rot_signs != signs))
            throw std::logic_error("ActView rotation state mismatch");
    }
};

/// Binds a typed ActView onto an untyped physical device slot (e.g. PromptBufs / Prefill::Impl).
struct ActSlot {
    void*    base      = nullptr;
    uint64_t cap_bytes = 0;

    ActView bind(ActDtype dt, int64_t rows, int64_t cols, int64_t ld_elems = 0,
                 RotState rot = RotState::None, uint16_t rot_block = 0, const float* rot_signs = nullptr) const {
        const int64_t ld = ld_elems > 0 ? ld_elems : cols;
        ActView v;
        v.data = base;
        v.rows = rows;
        v.cols = cols;
        v.ld_elems = ld;
        v.dtype = dt;
        v.rot = rot;
        v.rot_block = rot_block;
        v.rot_signs = rot_signs;
        v.cap_bytes = cap_bytes;
        if (cap_bytes > 0 && static_cast<uint64_t>(rows) * static_cast<uint64_t>(ld) * act_dtype_bytes(dt) > cap_bytes)
            throw std::logic_error("ActSlot overflow: requested view exceeds slot capacity");
        return v;
    }
};

/// True when XESTRATA_PREFILL_FP32_REF=1 is set. Disables low-precision/fused prefill optimizations (C2/C3/C4/C7/C8/D2/D5/F3)
/// and forces the shared FP32 reference path for KL/PPL isolation.
inline bool prefill_fp32_ref_enabled() noexcept {
    static const bool on = [] {
        const char* v = strata::env_get("PREFILL_FP32_REF");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

/// Logs the FP32 reference path notice once per process when XESTRATA_PREFILL_FP32_REF=1 is active.
inline void log_prefill_fp32_ref_once() noexcept {
    if (!prefill_fp32_ref_enabled()) return;
    static std::once_flag once;
    std::call_once(once, [] {
        std::fprintf(stderr, "xestrata prefill: FP32 reference path enabled (XESTRATA_PREFILL_FP32_REF=1)\n");
    });
}

}  // namespace strata::prefill
