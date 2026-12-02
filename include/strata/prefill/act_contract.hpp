// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include "strata/platform/env.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::prefill {

enum class ActDtype : uint8_t {
    None     = 0,
    FP32     = 1,
    FP16     = 2,
    BF16     = 3,
    I8       = 4,
    FP8_E4M3 = 5,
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

enum class AccumDtype : uint8_t {
    FP32  = 0,
    INT32 = 1,
    FP16  = 2,
};

enum class RotState : uint8_t {
    None                 = 0,
    GgufHadamard         = 1,
    RadFwht128Orthonormal= 2,
    RadFwht128UnnormI8   = 3,
    W8A8Sylvester256     = 4,
    W8A8Regular256       = 5,
    KvI4rSigned          = 6,
    KvTcq256Signed       = 7,
    KvQ4256              = 8,
};

enum class ScaleGranularity : uint8_t {
    None     = 0,
    PerTensor= 1,
    PerRow   = 2,
    Group32  = 3,
    Group128 = 4,
    Group256 = 5,
};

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
    uint16_t* as_bf16() const{ require(ActDtype::BF16);     return static_cast<uint16_t*>(data); }
    int8_t*   as_i8() const  { require(ActDtype::I8);       return static_cast<int8_t*>(data); }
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

inline bool prefill_fp32_ref_enabled() noexcept {
    static const bool on = [] {
        const char* v = strata::env_get("PREFILL_FP32_REF");
        if (v == nullptr || std::strtol(v, nullptr, 10) == 0) return false;
        std::fputs("xestrata prefill: FP32 reference path enabled (XESTRATA_PREFILL_FP32_REF=1)\n", stderr);
        return true;
    }();
    return on;
}

}  // namespace strata::prefill
