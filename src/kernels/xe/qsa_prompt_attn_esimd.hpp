// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/qsa_prompt_attn_esimd.hpp - the QSA prompt attention on Xe2's int8 DPAS (qsa_prompt_attn_esimd.cpp).
#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>

namespace strata::kernels::xe {

/// Whether device `d`'s matrix engines take int8 8 x 16 x 32 tiles on 16 lanes (Xe2's DPAS), the ESIMD kernel's form.
bool int8_dpas16(const sycl::device& d);

/// flash_attn.cpp's selection form for INT8 K and V (12 query heads a KV head, 256 dims): q [n_q][n_kv * 12][256],
/// ids [n_q][cap] with steps' widths, attn as q.  False, nothing launched, where the page size is not a power of
/// two; `e` the last launch's event.
bool prompt_attn_esimd(sycl::queue& q, const float* qv, const QsaAttnPools& pools, const int32_t* ids,
                       const int32_t* steps, int64_t cap, int64_t n_kv, int64_t page_size, float* attn, int64_t n_q,
                       sycl::event& e);

}  // namespace strata::kernels::xe
