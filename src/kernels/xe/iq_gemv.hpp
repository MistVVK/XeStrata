// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/iq_gemv.hpp - the decode GEMV bodies of the formats whose dot products live in iq_kernels.cpp (the
// i-quants, Q4_1 and Q5_1).  Not an entry: native_mmvq (native_mmvq.hpp) is the one entry and dispatches here by type.
#pragma once

namespace strata::kernels {

/// y[c][r] = W[r] . x[c] for `ncols` (1 or more) columns of q8_1 activations; instantiated in iq_kernels.cpp for the
/// types native_mmvq hands here.
template<int TY>
void iq_gemv(const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

}  // namespace strata::kernels
