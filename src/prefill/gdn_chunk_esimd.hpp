// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/gdn_chunk_esimd.hpp - Intel Xe2/XMX ESIMD FP16 DPAS CK=32 chunked DeltaNet scan (called by
// gdn_chunk.cpp on devices reporting Intel FP16 XMX matrix engines).
#pragma once

#include "gdn_chunk.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace strata::prefill {

/// Whether device `d` supports the Intel ESIMD FP16 DPAS CK=32 chunked DeltaNet path (hardware-capability check only).
bool gdn_chunk_esimd_available(const sycl::device& d);

/// Probes which scan forms (0, 1, 2) and fused-norm (form 0) compile and fit on `q`'s device for (h_k, h_v).
void gdn_chunk_esimd_fit(sycl::queue& q, int64_t h_k, int64_t h_v, std::vector<int>& forms, bool& norm);

/// Executes one super-block sequence of CK=32 ESIMD prep + scan kernels for (h_k, h_v); returns whether output norm was
/// fused into y16.
bool gdn_chunk_esimd_run(sycl::queue& q, int form, bool norm_fits, int64_t h_k, int64_t h_v, sycl::half* tp, float* sc,
                         int nb, float* state, const float* h, const float* gate, const float* beta, float* y,
                         const GdnChunkNorm* nm, int64_t T);

}  // namespace strata::prefill
