// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// src/kernels/xe/yskn_mma.hpp - the decode's .yskn product on the int8 matrix units (yskn_mma.cpp), the parts
// strata/kernels/yskn.hpp's yskn_proj and yskn_mma_proj call.  The form (the device's report, XESTRATA_NO_XMX) and the
// row boundary (timed at the load) are chosen once a device; the sums are yskn_sum.hpp's, the DP4a form's own.
#pragma once

#include "strata/kernels/yskn.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>

namespace strata::kernels::xe {

/// The int8 matrix form the device's report gives: 0 none (DP4a), 1 Intel Xe2's 8 x 16 x 32 on 16 lanes, 2 Intel
/// Xe-HPG's 8 x 8 x 32 on 8, 3 the 16 x 16 x 16 on 32 lanes (NVIDIA's tensor cores from sm_72, RDNA3's and RDNA4's
/// WMMA).  XESTRATA_NO_XMX=1: 0.  Once a device
int yskn_mma_shape(sycl::queue& q);

/// The matrix form's int64 partial sums of T <= kYsknMmaRows rows: part [n_workers][T][rows], as yskn_gemv's.  `shape`
/// yskn_mma_shape's (the caller has it); the activations and the finish are yskn_proj's
sycl::event yskn_mma_gemv(sycl::queue& q, const YsknDev& w, const int8_t* xq, const float* alpha, int T, int64_t* part,
                          int shape);

/// Direct compressed .yskn INT8 tensor-core GEMM for medium prompt batches (16 < T <= 128, shape == 4): accumulates
/// each 512-group's int32 m16n8k32 dots directly into FP32 (scaled by alpha and tau) with BM=64 tokens/WG.
sycl::event yskn_nv_gemm_direct(sycl::queue& q, const YsknDev& w, const int8_t* xq, const float* alpha, int T,
                                float* y, int64_t ldy, bool direct_out);

/// Pre-decode compressed .yskn weights into m16n8k32-native INT8 tiles (`rows * cols` bytes) for large-T INT8 GEMM.
sycl::event yskn_nv_dequant_i8(sycl::queue& q, const YsknDev& w, uint8_t* w8);

/// High-throughput double-buffered cp.async INT8 tensor-core GEMM (BM=64, BN=128, BK=64) over pre-decoded `w8` tiles.
sycl::event yskn_nv_i8_gemm(sycl::queue& q, const YsknDev& w, const uint8_t* w8, const int8_t* xq, const float* alpha,
                            int T, float* y, int64_t ldy, bool direct_out);

}  // namespace strata::kernels::xe
