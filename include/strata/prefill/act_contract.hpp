// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/prefill/act_contract.hpp - shared activation dtype/layout contract and FP32 reference switch (W0-2).
#pragma once

#include "strata/platform/env.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::prefill {

/// Stored dtype of activation / intermediate buffers (prevents silent FP16/BF16 mix-ups on raw uint16_t*).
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
    FP32  = 0,
    INT32 = 1,
    FP16  = 2,
};

/// FWHT / Hadamard rotation state of an activation view.
enum class RotState : uint8_t {
    None                  = 0,
    GgufHadamard          = 1,
    RadFwht128Orthonormal = 2,
    RadFwht128UnnormI8    = 3,
    W8A8Sylvester256      = 4,
    W8A8Regular256        = 5,
    KvI4rSigned           = 6,
    KvTcq256Signed        = 7,
    KvQ4256               = 8,
};

/// Quantized activation scale granularity.
enum class ScaleGranularity : uint8_t {
    None      = 0,
    PerTensor = 1,
    PerRow    = 2,
    Group32   = 3,
    Group128  = 4,
    Group256  = 5,
};

/// Typed 2D row-major activation view [rows, cols]; stride is always in elements.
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
    int8_t*   as_i8() const { require(ActDtype::I8);        return static_cast<int8_t*>(data); }
    uint8_t*  as_fp8() const { require(ActDtype::FP8_E4M3); return static_cast<uint8_t*>(data); }

    void require(ActDtype expect) const {
        if (dtype != expect)
            throw std::logic_error(std::string("ActView dtype mismatch: expected ") + act_dtype_name(expect) +
                                   ", got " + act_dtype_name(dtype));
    }
    void require_rot(RotState expect, uint16_t blk = 0, const float* signs = nullptr) const {
        if (rot != expect || (blk != 0 && rot_block != blk) || (expect == RotState::GgufHadamard && rot_signs != signs))
            throw std::logic_error("ActView rotation state mismatch");
    }
};

/// Untyped device slot bound to a typed ActView with capacity check.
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
        if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(ld) * act_dtype_bytes(dt) > cap_bytes)
            throw std::logic_error("ActSlot overflow: requested view exceeds slot capacity");
        return v;
    }
};

/// True when XESTRATA_PREFILL_FP32_REF=1 is set: disables low-precision/fused prefill paths (C2/C3/C4/C7/C8/D2/D5/F3)
/// and falls back to the unfused FP32 reference path.
inline bool prefill_fp32_ref_enabled() noexcept {
    static const bool on = [] {
        const char* v = strata::env_get("PREFILL_FP32_REF");
        const bool enabled = v != nullptr && std::strtol(v, nullptr, 10) != 0;
        if (enabled) std::fprintf(stderr, "xestrata prefill: FP32 reference path enabled (XESTRATA_PREFILL_FP32_REF=1)\n");
        return enabled;
    }();
    return on;
}

}  // namespace strata::prefill
