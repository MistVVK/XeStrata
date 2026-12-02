// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/prefill/gemm.hpp"

#include <algorithm>
#include <stdexcept>

namespace strata::prefill {

inline bool other_prefill_opt() noexcept {
    static const bool on = strata::env_auto("OTHER_PREFILL_OPT") != 0;
    return on && !prefill_fp32_ref_enabled();
}

inline bool other_prefill_matrix(void* stream) {
    return other_prefill_opt() && (kernels::has_form(kernels::MatrixForm::f16_grouped) || Gemm::half_ok(stream));
}

// Use FP32 operands for a reference projection without allocating another dense weight. The caller owns the
// scratch for the duration of the submissions and can use a narrow strip even on a small configuration.
inline void other_project_f32(int type, const void* w, const float* x, int64_t ldx, float* y, int64_t ldy,
                              int64_t t, int64_t n, int64_t k, float* scratch, int64_t elems, void* stream) {
    if (type == 0) {
        kernels::f32_gemm_rows(x, ldx, static_cast<const float*>(w), y, ldy, k, n, t, stream);
        return;
    }
    const int64_t strip = elems / k;
    if (strip == 0) throw std::runtime_error("prefill: FP32 projection scratch is too small");
    for (int64_t i = 0; i < n; i += strip) {
        const int64_t rows = std::min(strip, n - i);
        kernels::dequant_f32(type, w, i, rows, k, scratch, stream);
        kernels::f32_gemm_rows(x, ldx, scratch, y + i, ldy, k, rows, t, stream);
    }
}

// Only ask for the shared accelerated 16-bit output forms when the consumer can immediately widen the compact
// rows. Do not round the legacy FP32 sums simply to produce FP16 output in the absence of those forms.
inline bool other_project_16(Gemm& gm, const ActView& x, int type, const void* w, const ActSlot& slot,
                             float* y, int64_t n) {
    if (x.rows < Gemm::kLlmFp8Rows || n < 1024 || slot.cap_bytes / 2 / n < static_cast<uint64_t>(x.rows))
        return false;
    auto out = slot.bind(ActDtype::FP16, x.rows, n);
    out.dtype = gm.native_llm_16(x.as_f16(), type, w, out.as_f16(), x.rows, n, x.cols, false, n, false);
    if (out.dtype == ActDtype::BF16) {
        kernels::dequant_f32(30, out.as_bf16(), 0, x.rows, n, y, gm.stream());
        return true;
    }
    if (out.dtype == ActDtype::FP16) {
        kernels::f16_to_f32_bulk(out.as_f16(), y, x.rows * n, gm.stream());
        return true;
    }
    return false;
}

}  // namespace strata::prefill
