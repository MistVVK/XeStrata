// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/plain_prompt.hpp - PlainModel::PromptGemm, the state of the prompt's products, shared by plain_prompt.cpp
// and plain_prompt_glm5.cpp.
#pragma once

#include "strata/core/gpu.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <cstdint>
#include <vector>

namespace strata::core {

/// The products' state: Gemm over the dequantization scratch carved with the other buffers.
struct PlainModel::PromptGemm {
    prefill::Gemm gemm;
    prefill::mmq::Context mmq;
    bool identity = false;   // pb_.identity written
    // the int8 products' copies from RAM on a stream of their own, into the staging's two halves in turn: ready[h]
    // when half h holds its group, used[h] when that group's products are done with it
    strata::gpu::Stream xs = nullptr;
    strata::gpu::Event *ready[2] = {}, *used[2] = {};
    bool used_live[2] = {};
    bool ready_live[2] = {};   // ready[h] recorded: a pinned bounce half (h_stage) is free once it completes
    // E1 GPU router-grouping scratch & cached per-layer resident expert pointer table (zero host sync when resident).
    int32_t *grp_cnt_d = nullptr, *grp_off_d = nullptr, *grp_cur_d = nullptr;
    int32_t *grp_cnt_h = nullptr, *grp_off_h = nullptr;
    int64_t grp_e_cap = 0;
    const uint8_t** res_wtab_d = nullptr;
    int64_t res_wtab_cap = 0;
    const uint8_t* res_cache_base = nullptr;
    uint64_t res_off_epoch = 0;
    std::vector<int32_t> res_wtab_shadow;

    bool ensure_grp_bufs(int64_t E) {
        if (E <= 0) return false;
        if (grp_e_cap >= E && grp_cnt_d && grp_off_d && grp_cur_d && grp_cnt_h && grp_off_h) return true;
        free_grp_bufs();
        const bool ok =
            strata::gpu::alloc_device(&grp_cnt_d, static_cast<size_t>(E + 1) * sizeof(int32_t)) &&
            strata::gpu::alloc_device(&grp_off_d, static_cast<size_t>(E) * sizeof(int32_t)) &&
            strata::gpu::alloc_device(&grp_cur_d, static_cast<size_t>(E) * sizeof(int32_t)) &&
            strata::gpu::alloc_host(&grp_cnt_h, static_cast<size_t>(E + 1) * sizeof(int32_t)) &&
            strata::gpu::alloc_host(&grp_off_h, static_cast<size_t>(E) * sizeof(int32_t));
        if (!ok) {
            free_grp_bufs();
            return false;
        }
        grp_e_cap = E;
        return true;
    }

    bool ensure_res_wtab(const std::vector<int32_t>& res, const ExpertCache& cache, int64_t n_moe, int64_t E,
                         strata::gpu::Stream cs) {
        const int64_t total = n_moe * E;
        if (total <= 0 || static_cast<int64_t>(res.size()) < total) return false;
        const uint8_t* base0 = cache.slots() > 0 ? cache.device_slot(0) : nullptr;
        const uint64_t off_ep = cache.off_epoch();
        if (res_wtab_d != nullptr && res_wtab_cap >= total && res_cache_base == base0 && res_off_epoch == off_ep &&
            res_wtab_shadow == res)
            return true;
        if (res_wtab_cap < total || res_wtab_d == nullptr) {
            if (cs != nullptr) strata::gpu::stream_sync(cs);
            if (res_wtab_d != nullptr) {
                strata::gpu::free(static_cast<const void*>(res_wtab_d));
                res_wtab_d = nullptr;
                res_wtab_cap = 0;
                strata::core::graph_epoch_bump();
            }
            if (!strata::gpu::alloc_device(&res_wtab_d, static_cast<size_t>(total) * sizeof(void*))) {
                res_wtab_d = nullptr;
                return false;
            }
            res_wtab_cap = total;
        }
        std::vector<const uint8_t*> h(static_cast<size_t>(total), nullptr);
        for (int64_t i = 0; i < total; ++i) {
            const int32_t sl = res[static_cast<size_t>(i)];
            if (sl >= 0) h[static_cast<size_t>(i)] = cache.device_slot(sl);
        }
        if (cs != nullptr) strata::gpu::stream_sync(cs);
        if (!strata::gpu::copy(static_cast<void*>(res_wtab_d), static_cast<const void*>(h.data()),
                               h.size() * sizeof(void*)))
            return false;
        res_cache_base = base0;
        res_off_epoch = off_ep;
        res_wtab_shadow = res;
        return true;
    }

    void free_grp_bufs() {
        bool freed_dev = false;
        for (int32_t** p : {&grp_cnt_d, &grp_off_d, &grp_cur_d}) {
            if (*p != nullptr) {
                strata::gpu::free(*p);
                *p = nullptr;
                freed_dev = true;
            }
        }
        for (int32_t** p : {&grp_cnt_h, &grp_off_h}) {
            if (*p != nullptr) {
                strata::gpu::free(*p);
                *p = nullptr;
            }
        }
        grp_e_cap = 0;
        if (freed_dev) strata::core::graph_epoch_bump();
    }

    ~PromptGemm() {
        if (xs != nullptr) strata::gpu::stream_sync(xs);
        for (int h = 0; h < 2; ++h) {
            if (ready[h] != nullptr) strata::gpu::event_destroy(ready[h]);
            if (used[h] != nullptr) strata::gpu::event_destroy(used[h]);
        }
        if (xs != nullptr) strata::gpu::stream_destroy(xs);
        free_grp_bufs();
        if (res_wtab_d != nullptr) {
            strata::gpu::free(static_cast<const void*>(res_wtab_d));
            res_wtab_d = nullptr;
            strata::core::graph_epoch_bump();
        }
    }
    bool overlap() const { return xs != nullptr && ready[0] && ready[1] && used[0] && used[1]; }
};

}  // namespace strata::core
