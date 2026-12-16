// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/router_top10_token.hpp - one token's top-k by one sub-group, the body of router.cpp's native router
// (the pinned ggml topk-moe contract, see router.cpp), shared by the router's launches and resident_plan_top10
// (verify_kernels.cpp).
//
// native_router follows ggml-cuda's topk-moe at llama.cpp 3cf03257; MIT License, Copyright (c) 2023-2026 The ggml
// authors, see third_party/main/ggml/LICENSE.
#pragma once

#include "xe_shuffle.hpp"

#include <sycl/sycl.hpp>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::kernels::router_detail {

// The argmax order of both routers: the larger probability wins, a tie keeps the lower expert index.  It is a total
// order, so the xor butterflies below reach the same winner as CUDA's shuffle-down trees.
inline void better(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// One token's top k (k <= 32) by one sub-group of width SG (16 or 32; the pinned kernel's 32 x 8 block has only its
// first warp active), NPL values a lane (<= 32, constrained by `picked` bitmask), the experts past n_expert (<= NPL x SG)
// never picked: `ids2` and `weights2`, when given, get the same values (the doorbell's mapped copies, written here
// instead of copied after). When `lane_id_out` is non-null, lanes `< k` also receive their winning expert ID directly
// in registers/private memory for fused small-batch MoE routing+packing.
template <int NPL, int SG = 32>
inline void top10_token(const sycl::sub_group& sg, const float* logits, int32_t* ids, float* weights, int32_t* ids2,
                        float* weights2, int n_expert = NPL * SG, int k = 10, bool norm = true, float scale = 1.0f,
                        int ced_native_k = 0, float ced_theta = 0.0f, int32_t* lane_id_out = nullptr) {
    static_assert(SG == 16 || SG == 32, "top10_token requires SG=16 or SG=32");
    static_assert(NPL >= 1 && NPL <= 32, "top10_token picked bitmask requires NPL <= 32");
    const int lane = (int) sg.get_local_linear_id();
    const bool full = n_expert == NPL * SG;
    const int k_sel = (ced_native_k > k) ? ced_native_k : k;
    const bool ced_dyn = (ced_theta > 0.0f && ced_theta < 0.99f);
    float values[NPL];
    for (int i = 0; i < NPL; ++i) values[i] = full || lane + i * SG < n_expert ? logits[lane + i * SG] : -INFINITY;
    float maximum = -INFINITY;
    for (int i = 0; i < NPL; ++i) maximum = sycl::max(maximum, values[i]);
    for (unsigned mask = static_cast<unsigned>(SG / 2); mask; mask >>= 1u)
        maximum = sycl::fmax(maximum, strata_shfl_xor(sg, maximum, mask));
    float sum = 0.0f;
    for (int i = 0; i < NPL; ++i) {
        values[i] = (full || lane + i * SG < n_expert) ? sycl::native::exp(values[i] - maximum) : 0.0f;
        sum += values[i];
    }
    for (unsigned mask = static_cast<unsigned>(SG / 2); mask; mask >>= 1u) sum += strata_shfl_xor(sg, sum, mask);
    const float reciprocal = 1.0f / sum;
    for (int i = 0; i < NPL; ++i) {
        values[i] *= reciprocal;
        if (sycl::isnan(values[i])) values[i] = -FLT_MAX;
        if (!full && lane + i * SG >= n_expert) values[i] = -INFINITY;
    }
    // The rows already picked are a bit mask, not -INFINITY stored back into `values`: IGC 2.38.2 drops every store
    // of this kernel when it stores at a run-time index into the private array the butterfly just read (#45, Arc
    // Pro B70: the routing table kept its old contents).  The picks, their order and the ties are the same.
    uint32_t picked = 0;
    float selected = 0.0f, selected_sum = 0.0f;
    int32_t my_id = -1;
    for (int rank = 0; rank < k_sel; ++rank) {
        float best = -INFINITY;
        int expert = lane;
        for (int i = 0; i < NPL; ++i) {
            if (((picked >> i) & 1u) == 0 && values[i] > best) { best = values[i]; expert = lane + i * SG; }
        }
        for (unsigned mask = static_cast<unsigned>(SG / 2); mask; mask >>= 1u)
            better(best, expert, strata_shfl_xor(sg, best, mask), strata_shfl_xor(sg, expert, mask));
        if ((expert % SG) == lane) {
            picked |= 1u << (unsigned) (expert / SG);
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) {
            selected = best;
            my_id = expert;
        }
    }
    for (unsigned mask = static_cast<unsigned>(SG / 2); mask; mask >>= 1u)
        selected_sum += strata_shfl_xor(sg, selected_sum, mask);
    selected_sum = sycl::max(selected_sum, 6.103515625e-5f);
    const float mult = norm ? (scale / selected_sum) : scale;
    if (ced_dyn) {
        const float p_cum = sycl::inclusive_scan_over_group(sg, lane < k_sel ? selected : 0.0f, sycl::plus<float>());
        const float s_score = selected / (p_cum + 1e-9f);
        const int fail = (lane > 0 && lane < k && s_score < ced_theta) ? 1 : 0;
        const int cum_fail = sycl::inclusive_scan_over_group(sg, fail, sycl::plus<int>());
        const bool keep = (cum_fail == 0);
        if (lane < k) {
            const int32_t out_id = keep ? my_id : -1;
            const float out_w = keep ? (selected * mult) : 0.0f;
            ids[lane] = out_id;
            weights[lane] = out_w;
            if (ids2 != nullptr) ids2[lane] = out_id;
            if (weights2 != nullptr) weights2[lane] = out_w;
            if (lane_id_out != nullptr) *lane_id_out = out_id;
        }
    } else if (lane < k) {
        ids[lane] = my_id;
        weights[lane] = selected * mult;
        if (ids2 != nullptr) ids2[lane] = my_id;
        if (weights2 != nullptr) weights2[lane] = selected * mult;
        if (lane_id_out != nullptr) *lane_id_out = my_id;
    }
}

}  // namespace strata::kernels::router_detail
