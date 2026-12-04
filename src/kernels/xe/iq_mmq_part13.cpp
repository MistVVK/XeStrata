// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/iq_mmq_part13.cpp - the int8 expert products of part 13's types (STRATA_IQ_MMQ_TYPES_13:
// iq_mmq_kernels.hpp), a source of their own so that their compile for every target runs beside the others'.
#include "iq_mmq_kernels.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_iq_mmq_part13
#include "strata/kernels/device_arch_tag.hpp"

namespace strata::kernels::iq_mmq_xe {
sycl::event part13(sycl::queue& q, int t, const Product& p, const IqMmqSwiglu* ep, bool* declined) {
#define STRATA_MMQ_CASE(TY) case TY: return product_of<TY>(q, p, ep, declined);
    switch (t) {
        STRATA_IQ_MMQ_TYPES_13(STRATA_MMQ_CASE)
        default:
            if (ep != nullptr) *declined = true;
            return {};
    }
#undef STRATA_MMQ_CASE
}
}  // namespace strata::kernels::iq_mmq_xe
