// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/prefill/act_contract.hpp - shared activation dtype, layout, rotation-state, and FP32 reference
// fallback contract for prefill pipelines (plain_prompt, prefill, kernels, rad_ops, iqr).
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

/// Explicit storage type of an activation or intermediate tensor (forbids untyped uint16_t* reinterpretation).
enum class ActDtype : uint8_t {
    None = 0,
    FP32 = 1,       // 4 bytes/elem (IEEE 754 binary32)
    FP16 = 2,       // 2 bytes/elem (IEEE 754 binary16, finite max 65504)
    BF16 = 3,       // 2 bytes/elem (bfloat16, IEEE RNE)
    I8 = 4,         // 1 byte/elem  (signed int8, paired with external scale)
    FP8_E4M3 = 5,   // 1 byte/elem  (OCP E4M3FN, max 448.0, paired with external scale)
};

constexpr size_t act_dtype_bytes(ActDtype dt) noexcept {
    switch (dt) {
        case ActDtype::FP32: return 4;
        case ActDtype::FP16:
        case ActDtype::BF16: return 2;
        case ActDtype::I8:
        case ActDtype::FP8_E4M3: return 1;
        default: return 0;
    }
}

constexpr const char* act_dtype_name(ActDtype dt) noexcept {
    switch (dt) {
        case ActDtype::FP32: return "fp32";
        case ActDtype::FP16: return "fp16";
        case ActDtype::BF16: return "bf16";
        case ActDtype::I8: return "i8";
        case ActDtype::FP8_E4M3: return "fp8_e4m3";
        default: return "none";
    }
}

/// Internal arithmetic accumulation contract.
enum class AccumDtype : uint8_t {
    FP32 = 0,    // default (Norm / Softmax / GDN / RoPE / Residual / standard GEMM)
    INT32 = 1,   // W8A8 / iq_mmq / iqr_mma integer dot product -> immediate FP32 scale restore
    FP16 = 2,    // conditional only (dense_half_sums_ && half_ok() && !prefill_fp32_ref_enabled())
};

/// Explicit FWHT / Hadamard rotation state (replaces single bool x16_rotated).
enum class RotState : uint8_t {
    None = 0,                    // unrotated
    GgufHadamard = 1,            // GGUF w.hdmd_block + w.hdmd_signs
    RadFwht128Orthonormal = 2,   // .rad: (1/sqrt(128)) * fwht128 (paired with weight-side sqrt(128))
    RadFwht128UnnormI8 = 3,      // .rad iqr: unnormalized fwht128 + int8 quantized
    W8A8Sylvester256 = 4,        // rows_i8: Sylvester Hadamard 256 / 16
    W8A8Regular256 = 5,          // rows_i8: Regular Hadamard 256 / 16
    KvI4rSigned = 6,             // kv_i4r: H_D / sqrt(HD) (kI4rSigns)
    KvTcq256Signed = 7,          // kv_tcq: signed 256-pt Hadamard
    KvQ4256 = 8,                 // kv_q4: unsigned 256-pt Hadamard
};

/// Scale granularity for quantized activations (I8 / FP8_E4M3).
enum class ScaleGranularity : uint8_t {
    None = 0,       // FP32 / FP16 / BF16
    PerTensor = 1,  // scalar 1 float
    PerRow = 2,     // [rows] float (W8A8 rows_i8, iqr PerRow)
    Group32 = 3,    // [rows, cols/32] float (MMQ Q8_1, MXFP4 Q8_32)
    Group128 = 4,   // [rows, cols/128] float (IQR Group128, FP8 blockwise)
    Group256 = 5,   // [rows, cols/256] float (IQR Group256)
};

/// Typed row-major 2D activation view ([rows, cols]); strides are always in elements.
struct ActView {
    void* data = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t ld_elems = 0;                 // required: elements (>= cols)
    ActDtype dtype = ActDtype::None;
    RotState rot = RotState::None;
    uint16_t rot_block = 0;               // GgufHadamard: hdmd_block; RadFwht128*: 128; W8A8*: 256; Kv*: HD
    const float* rot_signs = nullptr;     // GgufHadamard only (w.hdmd_signs)
    float* scale = nullptr;               // I8 / FP8_E4M3 scale buffer
    ScaleGranularity scale_gran = ScaleGranularity::None;
    bool saturated = false;               // true when FP16 values were saturated to [-65504, 65504]
    uint64_t cap_bytes = 0;               // owning slot byte capacity for bounds checking (0: unchecked)

    size_t row_bytes() const noexcept { return static_cast<size_t>(ld_elems) * act_dtype_bytes(dtype); }
    size_t used_bytes() const noexcept { return static_cast<size_t>(rows) * row_bytes(); }
    bool valid() const noexcept {
        return data != nullptr && dtype != ActDtype::None && rows >= 0 && cols >= 0 && ld_elems >= cols &&
               (cap_bytes == 0 || used_bytes() <= cap_bytes);
    }

    float* as_f32() const {
        require(ActDtype::FP32);
        return static_cast<float*>(data);
    }
    uint16_t* as_f16() const {
        require(ActDtype::FP16);
        return static_cast<uint16_t*>(data);
    }
    uint16_t* as_bf16() const {
        require(ActDtype::BF16);
        return static_cast<uint16_t*>(data);
    }
    int8_t* as_i8() const {
        require(ActDtype::I8);
        return static_cast<int8_t*>(data);
    }
    uint8_t* as_fp8() const {
        require(ActDtype::FP8_E4M3);
        return static_cast<uint8_t*>(data);
    }

    void require(ActDtype expect) const {
        if (dtype != expect)
            throw std::logic_error(std::string("ActView dtype mismatch: expected ") + act_dtype_name(expect) +
                                   ", got " + act_dtype_name(dtype));
    }

    bool matches_rot(RotState expect, uint16_t blk = 0, const float* signs = nullptr) const noexcept {
        return rot == expect && (blk == 0 || rot_block == blk) &&
               (expect != RotState::GgufHadamard || rot_signs == signs);
    }

    void require_rot(RotState expect, uint16_t blk = 0, const float* signs = nullptr) const {
        if (!matches_rot(expect, blk, signs)) throw std::logic_error("ActView rotation state mismatch");
    }

    /// Sub-view starting at column offset `col0` with width `sub_cols` (same rows and `ld_elems`).
    ActView subcols(int64_t col0, int64_t sub_cols) const {
        if (col0 < 0 || sub_cols < 0 || col0 + sub_cols > ld_elems)
            throw std::logic_error("ActView::subcols out of bounds");
        ActView v = *this;
        const size_t byte_off = static_cast<size_t>(col0) * act_dtype_bytes(dtype);
        v.data = data != nullptr ? static_cast<uint8_t*>(data) + byte_off : nullptr;
        v.cols = sub_cols;
        v.cap_bytes = (cap_bytes > byte_off) ? (cap_bytes - byte_off) : 0;
        return v;
    }
};

/// Physical untyped device buffer slot that binds typed ActViews with capacity checking.
struct ActSlot {
    void* base = nullptr;
    uint64_t cap_bytes = 0;

    ActView bind(ActDtype dt, int64_t rows, int64_t cols, int64_t ld_elems = 0, RotState rot = RotState::None,
                 uint16_t rot_block = 0, const float* rot_signs = nullptr) const {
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
        if (rows < 0 || cols < 0 || ld < cols)
            throw std::logic_error("ActSlot invalid shape");
        if (cap_bytes > 0 &&
            static_cast<uint64_t>(rows) * static_cast<uint64_t>(ld) * act_dtype_bytes(dt) > cap_bytes)
            throw std::logic_error("ActSlot overflow: requested view exceeds slot capacity");
        return v;
    }

    ActView bind_i8(int64_t rows, int64_t cols, float* scale_ptr, ScaleGranularity gran,
                    RotState rot = RotState::None, uint16_t rot_block = 0) const {
        ActView v = bind(ActDtype::I8, rows, cols, cols, rot, rot_block);
        v.scale = scale_ptr;
        v.scale_gran = gran;
        return v;
    }
};

/// True when XESTRATA_PREFILL_FP32_REF=1.
/// Disables low-precision/fused prefill optimizations (C2/C3/C4/C7/C8/D2/D5/F3) and falls back to the FP32 reference
/// path so Served KL and accuracy regressions can be isolated cleanly.
inline bool prefill_fp32_ref_enabled() noexcept {
    static const bool on = [] {
        const char* v = strata::env_get("PREFILL_FP32_REF");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

/// Logs the FP32 reference path notice once per process on first prefill initialization.
inline void log_prefill_fp32_ref_once() noexcept {
    if (!prefill_fp32_ref_enabled()) return;
    static std::once_flag once;
    std::call_once(once, [] {
        std::fprintf(stderr, "xestrata prefill: FP32 reference path enabled (XESTRATA_PREFILL_FP32_REF=1)\n");
    });
}

}  // namespace strata::prefill
