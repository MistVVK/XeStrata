// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/plain_prompt_ernie.cpp - Batched ERNIE 5.5 Flash Preview prefill inside PlainModel:
//   - Track H Step 4 (ERNIE_WIRING_SPEC.md): Layer-major MoeWavePlan (pe128 + Order A) with pinned prompt-end
//     residents, Wave 0 VRAM hits, Wave 1 DRAM hits, and cold NVMe waves overlapped via TwoPriorityExpertScheduler
//     and async copy_s H2D transfers.
//   - GGUF IQ / quant experts: shared prefill::mmq (iq_mmq + kActSitu), native_expert_grouped (m <= 8, kActSitu),
//     and FP16 dequant + prefill::Gemm::f16 fallback.
//   - Secondary MXFP4 safetensors experts: direct MXFP4 GEMV (m <= 8) and BF16 dequant + prefill::Gemm::bf16.
#include "../core/plain_ernie_internal.hpp"

#include "strata/core/gpu.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/ernie5_5.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qsa.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core {

namespace {

namespace k = strata::kernels;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void dequant_matrix_to_f16(int gtype, const void* src, int64_t n_out, int64_t n_in, uint16_t* dst, gpu::Stream cs) {
    if (k::iq_supported(gtype)) {
        k::iq_dequant_f16(gtype, src, n_out * n_in, dst, cs);
    } else {
        k::dequant_f16(gtype, src, 0, n_out, n_in, dst, cs);
    }
}

}  // namespace

void PlainModel::ErnieState::compute_expert_prefill_mxfp4(const uint8_t* blob, const int32_t* d_tok_idx,
                                                          const float* d_w, int64_t m) {
    const int64_t LT = d.latent;
    const int64_t IF = d.expert_ffn;
    const uint8_t* w1_c = blob;
    const uint8_t* w3_c = blob + mx_cb;
    const uint8_t* w2_c = blob + 2 * mx_cb;
    const uint8_t* w1_s = blob + 3 * mx_cb;
    const uint8_t* w3_s = blob + 3 * mx_cb + mx_sb;
    const uint8_t* w2_s = blob + 3 * mx_cb + 2 * mx_sb;
    if (m <= 8) {
        k::ernie5_5_gather_rows(lat, d_tok_idx, m, LT, xs, cs);
        const float* xin = xs;
        if (act_fp8) {
            k::ernie5_5_fp8_act_quant_f32(xs, x_pack, m, LT, cs);
            xin = x_pack;
        }
        k::ernie5_5_mxfp4_situ_gemv(xin, LT, w1_c, w1_s, w3_c, w3_s, as, IF, IF, LT, m, situ_beta, situ_linear_beta, cs);
        if (act_fp8) k::ernie5_5_fp8_act_quant_f32(as, as, m, IF, cs);
        k::ernie5_5_mxfp4_down_gemv(as, IF, w2_c, w2_s, ys, LT, LT, IF, m, nullptr, false, cs);
        k::ernie5_5_moe_scatter_add(ys, d_tok_idx, d_w, m, LT, r, cs);
        return;
    }
    uint16_t* w1_b = w_bf16;
    uint16_t* w3_b = w_bf16 + IF * LT;
    uint16_t* w2_b = w_bf16 + 2 * IF * LT;
    k::ernie5_5_mxfp4_bf16(w1_c, w1_s, IF, LT, w1_b, cs);
    k::ernie5_5_mxfp4_bf16(w3_c, w3_s, IF, LT, w3_b, cs);
    k::ernie5_5_mxfp4_bf16(w2_c, w2_s, LT, IF, w2_b, cs);
    for (int64_t r0 = 0; r0 < m; r0 += EXP_MICRO) {
        const int64_t rm = std::min<int64_t>(EXP_MICRO, m - r0);
        k::ernie5_5_gather_rows(lat, d_tok_idx + r0, rm, LT, xs, cs);
        if (act_fp8) k::ernie5_5_fp8_act_quant_bf16(xs, x_bf16, rm, LT, cs);
        else k::ernie5_5_f32_to_bf16(xs, x_bf16, rm * LT, cs);
        gemm.bf16(x_bf16, w1_b, gus, rm, IF, LT, 2 * IF);
        gemm.bf16(x_bf16, w3_b, gus + IF, rm, IF, LT, 2 * IF);
        k::ernie5_5_situ_glu(gus, as, IF, rm, situ_beta, situ_linear_beta, cs);
        if (act_fp8) k::ernie5_5_fp8_act_quant_bf16(as, x_bf16, rm, IF, cs);
        else k::ernie5_5_f32_to_bf16(as, x_bf16, rm * IF, cs);
        gemm.bf16(x_bf16, w2_b, ys, rm, LT, IF, LT);
        k::ernie5_5_moe_scatter_add(ys, d_tok_idx + r0, d_w + r0, rm, LT, r, cs);
    }
}

void PlainModel::ErnieState::compute_expert_prefill_gguf(const ErnieLayer& L, const uint8_t* blob,
                                                         const int32_t* d_tok_idx, const float* d_w, int64_t m) {
    const int64_t LT = d.latent;
    const int64_t IF = d.expert_ffn;
    const int gu_type = L.dev_fmt.gu_type;
    const int up_type = L.dev_fmt.up_type >= 0 ? L.dev_fmt.up_type : gu_type;
    const int d_type = L.dev_fmt.d_type;

    // Small batch (m <= 8): direct native_expert_grouped with SiTU activation (no weight dequantization)
    if (m <= 8) {
        k::ernie5_5_gather_rows(lat, d_tok_idx, m, LT, xs, cs);
        k::quantize_q8_1(xs, d_q8_1, LT, m, k::Q81Rule::Decode, cs);
        int stage_slot = 0;
        GrpStageSlot& st = acquire_grp_stage(stage_slot);
        st.ptrs[0] = reinterpret_cast<unsigned long long>(blob);
        st.starts[0] = 0;
        st.starts[1] = static_cast<int32_t>(m);
        for (int64_t i = 0; i < m; ++i) {
            st.dsts[i] = static_cast<int32_t>(i);
            st.toks[i] = static_cast<int32_t>(i);
        }
        st.cnt = 1;
        if (!gpu::copy_async(d_grp_ptr, st.ptrs, sizeof(unsigned long long), cs) ||
            !gpu::copy_async(d_grp_start, st.starts, 2 * sizeof(int32_t), cs) ||
            !gpu::copy_async(d_grp_dst, st.dsts, static_cast<size_t>(m) * sizeof(int32_t), cs) ||
            !gpu::copy_async(d_grp_tok, st.toks, static_cast<size_t>(m) * sizeof(int32_t), cs) ||
            !gpu::copy_async(d_grp_cnt, &st.cnt, sizeof(int32_t), cs))
            throw std::runtime_error(std::string("ernie5_5 prefill grp copy: ") + gpu::last_error());
        release_grp_stage(stage_slot);
        k::native_expert_grouped(L.dev_fmt, d_grp_ptr, d_grp_start, d_grp_cnt, d_grp_dst, d_grp_tok, 1, m, d_q8_1,
                                 d_exp_scratch, ys, cs);
        k::ernie5_5_moe_scatter_add(ys, d_tok_idx, d_w, m, LT, r, cs);
        return;
    }

    // Shared iq_mmq path (int8 matrix engines / DP4a directly on compressed GGUF blocks + SiTU)
    if (use_mmq && prefill::mmq::supported(gu_type) && prefill::mmq::supported(up_type) &&
        prefill::mmq::supported(d_type)) {
        for (int64_t r0 = 0; r0 < m; r0 += EXP_MICRO) {
            const int64_t rm = std::min<int64_t>(EXP_MICRO, m - r0);
            int stage_slot = 0;
            GrpStageSlot& st = acquire_grp_stage(stage_slot);
            st.mmq_bounds[0] = 0;
            st.mmq_bounds[1] = static_cast<int32_t>(rm);
            if (!gpu::copy_async(d_mmq_bounds, st.mmq_bounds, 2 * sizeof(int32_t), cs))
                throw std::runtime_error(std::string("ernie5_5 prefill mmq bounds copy: ") + gpu::last_error());
            release_grp_stage(stage_slot);

            prefill::mmq::quantize(lat, d_tok_idx + r0, d_mmq_xq, gu_type, LT, LT, rm, cs);
            if (gu_type == up_type) {
                prefill::mmq::Product gu_p{};
                gu_p.w = blob;
                gu_p.type = gu_type;
                gu_p.w_rows = 2 * IF;
                gu_p.w_cols = LT;
                gu_p.expert_bytes = L.blob_bytes;
                gu_p.n = 1;
                gu_p.xq = d_mmq_xq;
                gu_p.bounds = d_mmq_bounds;
                gu_p.ids = d_mmq_iota;
                gu_p.total_rows = rm;
                gu_p.max_rows = rm;
                gu_p.rows = rm;
                gu_p.dst = gus;
                gu_p.ld_dst = 2 * IF;
                mmq_ctx.run(gu_p, cs);
            } else {
                prefill::mmq::Product gp{};
                gp.w = blob;
                gp.type = gu_type;
                gp.w_rows = IF;
                gp.w_cols = LT;
                gp.expert_bytes = L.blob_bytes;
                gp.n = 1;
                gp.xq = d_mmq_xq;
                gp.bounds = d_mmq_bounds;
                gp.ids = d_mmq_iota;
                gp.total_rows = rm;
                gp.max_rows = rm;
                gp.rows = rm;
                gp.dst = gus;
                gp.ld_dst = 2 * IF;
                mmq_ctx.run(gp, cs);

                prefill::mmq::quantize(lat, d_tok_idx + r0, d_mmq_xq, up_type, LT, LT, rm, cs);
                prefill::mmq::Product up_p = gp;
                up_p.w = blob + L.cpu_fmt.up_off;
                up_p.type = up_type;
                up_p.dst = gus + IF;
                mmq_ctx.run(up_p, cs);
            }

            prefill::mmq::swiglu(gus, as, rm, IF, /*interleaved=*/false, cs, /*canon=*/false, k::kActSitu, situ_beta,
                                 situ_linear_beta);
            prefill::mmq::quantize(as, nullptr, d_mmq_hq, d_type, IF, IF, rm, cs);

            prefill::mmq::Product dn_p{};
            dn_p.w = blob + L.cpu_fmt.down_off;
            dn_p.type = d_type;
            dn_p.w_rows = LT;
            dn_p.w_cols = IF;
            dn_p.expert_bytes = L.blob_bytes;
            dn_p.n = 1;
            dn_p.xq = d_mmq_hq;
            dn_p.bounds = d_mmq_bounds;
            dn_p.ids = d_mmq_iota;
            dn_p.total_rows = rm;
            dn_p.max_rows = rm;
            dn_p.rows = rm;
            dn_p.dst = ys;
            dn_p.ld_dst = LT;
            mmq_ctx.run(dn_p, cs);

            k::ernie5_5_moe_scatter_add(ys, d_tok_idx + r0, d_w + r0, rm, LT, r, cs);
        }
        return;
    }

    // Fallback FP16 dequant + shared prefill::Gemm::f16 + SiTU
    uint16_t* w1_f16 = w_bf16;
    uint16_t* w3_f16 = w_bf16 + IF * LT;
    uint16_t* w2_f16 = w_bf16 + 2 * IF * LT;
    dequant_matrix_to_f16(gu_type, blob, IF, LT, w1_f16, cs);
    dequant_matrix_to_f16(up_type, blob + L.cpu_fmt.up_off, IF, LT, w3_f16, cs);
    dequant_matrix_to_f16(d_type, blob + L.cpu_fmt.down_off, LT, IF, w2_f16, cs);
    for (int64_t r0 = 0; r0 < m; r0 += EXP_MICRO) {
        const int64_t rm = std::min<int64_t>(EXP_MICRO, m - r0);
        k::ernie5_5_gather_rows(lat, d_tok_idx + r0, rm, LT, xs, cs);
        k::f32_to_f16_bulk(xs, x_bf16, rm * LT, cs);
        gemm.f16(x_bf16, w1_f16, gus, rm, IF, LT, 2 * IF);
        gemm.f16(x_bf16, w3_f16, gus + IF, rm, IF, LT, 2 * IF);
        k::ernie5_5_situ_glu(gus, as, IF, rm, situ_beta, situ_linear_beta, cs);
        k::f32_to_f16_bulk(as, x_bf16, rm * IF, cs);
        gemm.f16(x_bf16, w2_f16, ys, rm, LT, IF, LT);
        k::ernie5_5_moe_scatter_add(ys, d_tok_idx + r0, d_w + r0, rm, LT, r, cs);
    }
}

void PlainModel::ErnieState::run_moe_prefill(int l, int T, ErnieStageProfile& sp) {
    const auto tm0 = Clock::now();
    const ErnieLayer& L = layers[static_cast<size_t>(l)];
    const int64_t N = d.hidden;
    const int64_t ml = l - 1;
    const int64_t E_cnt = d.experts;
    const int64_t LT = d.latent;
    constexpr int K = 10;

    // Launch router first and queue async D2H to pinned h_grp_tok / h_grp_w so host sync overlaps
    // shared expert + fc1 projection on the compute stream (cs ordering also ensures prior layer's
    // H2D copies from h_grp_tok / h_grp_w have completed before D2H writes them).
    mv(L.router, x, N, rlog, 2 * E_cnt, T);
    k::ernie5_5_router(rlog, L.r_bias, L.r_scale, T, static_cast<int>(E_cnt), K, d_rid, rw, cs);
    const size_t route_elems = static_cast<size_t>(T) * K;
    if (!gpu::copy_async(h_grp_tok, d_rid, route_elems * sizeof(int32_t), cs, "ernie5_5 prefill rid") ||
        !gpu::copy_async(h_grp_w, rw, route_elems * sizeof(float), cs, "ernie5_5 prefill rw") ||
        !gpu::event_record(ev_route, cs))
        throw std::runtime_error(std::string("ernie5_5 prefill route copy: ") + gpu::last_error());

    // Shared expert (microbatched by GLU_MICRO) + fc1 latent projection while router D2H completes
    const int64_t SW = L.f_gate.n_out;
    for (int64_t t0 = 0; t0 < T; t0 += GLU_MICRO) {
        const int64_t nt = std::min<int64_t>(GLU_MICRO, T - t0);
        mv(L.f_gate, x + t0 * N, N, gu, 2 * SW, nt);
        mv(L.f_up, x + t0 * N, N, gu + SW, 2 * SW, nt);
        k::ernie5_5_situ_glu(gu, act, SW, nt, situ_beta, situ_linear_beta, cs);
        mv(L.f_down, act, SW, shared + t0 * N, N, nt);
    }
    mv(L.fc1, x, N, lat, LT, T);

    if (!gpu::event_sync(ev_route))
        throw std::runtime_error(std::string("ernie5_5 prefill route sync: ") + gpu::last_error());
    h_rid.resize(route_elems);
    h_rw.resize(route_elems);
    std::memcpy(h_rid.data(), h_grp_tok, route_elems * sizeof(int32_t));
    std::memcpy(h_rw.data(), h_grp_w, route_elems * sizeof(float));

    // Group token occurrences per active expert and update IdlePreloader frequency table
    std::vector<std::vector<int32_t>> exp_toks(static_cast<size_t>(E_cnt));
    std::vector<std::vector<float>> exp_w(static_cast<size_t>(E_cnt));
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < K; ++j) {
            const size_t ridx = static_cast<size_t>(t) * K + static_cast<size_t>(j);
            const int32_t e = h_rid[ridx];
            if (e < 0 || e >= E_cnt) continue;
            exp_toks[static_cast<size_t>(e)].push_back(t);
            exp_w[static_cast<size_t>(e)].push_back(h_rw[ridx]);
            const size_t freq_idx = static_cast<size_t>(ml * E_cnt + e);
            if (freq_idx < expert_freq.size()) expert_freq[freq_idx].fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Build contiguous device scatter lists for each active expert
    std::vector<int32_t> active_ids;
    std::vector<int32_t> exp_off(static_cast<size_t>(E_cnt), 0);
    std::vector<int32_t> exp_cnt(static_cast<size_t>(E_cnt), 0);
    std::vector<uint8_t> is_vram_res(static_cast<size_t>(E_cnt), 0);
    int64_t flat = 0;
    for (int32_t e = 0; e < static_cast<int32_t>(E_cnt); ++e) {
        const auto& tv = exp_toks[static_cast<size_t>(e)];
        if (tv.empty()) continue;
        active_ids.push_back(e);
        exp_off[static_cast<size_t>(e)] = static_cast<int32_t>(flat);
        exp_cnt[static_cast<size_t>(e)] = static_cast<int32_t>(tv.size());
        std::memcpy(h_grp_tok + flat, tv.data(), tv.size() * sizeof(int32_t));
        std::memcpy(h_grp_w + flat, exp_w[static_cast<size_t>(e)].data(), tv.size() * sizeof(float));
        flat += static_cast<int64_t>(tv.size());
        if (vram_tier.lookup(ml, e) >= 0) is_vram_res[static_cast<size_t>(e)] = 1;
    }

    gpu::memset_async(r, 0, static_cast<size_t>(T * LT) * 4, cs);
    if (flat > 0) {
        gpu::copy_async(d_rows, h_grp_tok, static_cast<size_t>(flat) * sizeof(int32_t), cs);
        gpu::copy_async(d_tok_w, h_grp_w, static_cast<size_t>(flat) * sizeof(float), cs);
    }

    auto dispatch_compute = [&](const uint8_t* blob, int32_t e) {
        const int32_t off = exp_off[static_cast<size_t>(e)];
        const int32_t cnt = exp_cnt[static_cast<size_t>(e)];
        if (L.experts_mxfp4) compute_expert_prefill_mxfp4(blob, d_rows + off, d_tok_w + off, cnt);
        else compute_expert_prefill_gguf(L, blob, d_rows + off, d_tok_w + off, cnt);
    };

    // ---- Track H Step 4: Layer-Major MoeWavePlan (pe128 + Order A) ----
    const std::vector<float> w_pe = compute_pe128_scores(h_rid.data(), T, K, E_cnt);
    const int layer_vram_slots = (ml < static_cast<int64_t>(vram_tier.lo.size()))
                                     ? static_cast<int>(vram_tier.hi[static_cast<size_t>(ml)] -
                                                        vram_tier.lo[static_cast<size_t>(ml)])
                                     : 0;
    const int cache_slots = std::max(1, layer_vram_slots > 0 ? layer_vram_slots : D_RING);
    const int max_wave_slots = std::max(RING, cache_slots / 2);
    const MoeWavePlan plan = plan_moe_waves(active_ids, is_vram_res, w_pe, cache_slots, max_wave_slots);

    // Split misses in Order A into DRAM hits and SSD cold waves while preserving Order A ascending w_pe order!
    std::vector<int32_t> ordered_misses;
    ordered_misses.reserve(plan.total_misses);
    for (const auto& wave : plan.cold_waves) {
        for (int32_t e : wave) ordered_misses.push_back(e);
    }

    // Track pinned prompt-end residents so cold waves never evict them from VRAM
    std::vector<int32_t> pinned = plan.pinned_residents;

    // 1. Pre-launch async direct SSD reads for the first batch of cold misses while Wave 0 VRAM hits execute!
    struct PendingMiss {
        int32_t e = -1;
        int32_t ring_i = -1;
        int32_t dslot = -1;
        int sched_slot = -1;
        const uint8_t* dram_ptr = nullptr;
        bool wait_sched = false;
        bool is_dram = false;
    };

    const uint64_t gen = decode_gen.fetch_add(1, std::memory_order_relaxed) + 1;
    const bool dram_holds_all = (dram_tier.n_slots >= total_experts);
    int64_t vram_free_rem = vram_tier.free_in_layer(ml);
    size_t next_miss = 0;
    std::array<PendingMiss, RING> inflight{};
    bool ring_copy_busy[RING] = {};
    int ring_head = 0;
    int ring_tail = 0;
    int ring_used = 0;

    auto enqueue_next_misses = [&]() {
        while (next_miss < ordered_misses.size() && ring_used < RING) {
            const int32_t e = ordered_misses[next_miss++];
            const int32_t key = static_cast<int32_t>(ml * E_cnt + e);
            const int rslot = ring_tail % RING;
            if (ring_copy_busy[rslot]) {
                gpu::event_sync(ev_copy[rslot]);
                ring_copy_busy[rslot] = false;
            }
            PendingMiss pm{};
            pm.e = e;
            pm.ring_i = rslot;

            // Check Tier 2 DRAM cache first; any unstarted prefetch for `key` is promoted cleanly onto a bound
            // destination by enqueue_demand() below (avoiding unbound promote_to_demand with dst=nullptr).
            const uint8_t* dptr = dram_tier.lookup_ptr(key);
            if (dptr) {
                pm.is_dram = true;
                pm.dram_ptr = dptr;
                ++sp.dram_hits;
                ++stat_ram_reads;
                ++stat_misses;
            } else {
                // Cold NVMe read through Track H Step 2 TwoPriorityExpertScheduler -> DramCache or pinned h_ring.
                // When DRAM holds all experts, always populate DRAM once so future VRAM evictions need zero D2H
                // copyback and zero SSD re-reads; otherwise skip duplicating experts filling empty VRAM slots.
                uint8_t* read_dst = h_ring[rslot];
                if (!dram_holds_all && vram_free_rem > 0) {
                    --vram_free_rem;
                } else if (dram_tier.n_slots > 0 && !drop_os_cache) {
                    int32_t ds = -1;
                    uint8_t* dp = dram_tier.reserve_slot(key, ml, /*allow_evict=*/true, /*for_prefetch=*/false, ds);
                    if (dp && ds >= 0) {
                        pm.dslot = ds;
                        read_dst = dp;
                    }
                }
                const int req_slot = (pm.dslot >= 0) ? pm.dslot : (static_cast<int>(dram_tier.n_slots) + rslot);
                StreamExpertReq req = build_expert_req(ml, e, gen, req_slot, read_dst);
                ssd_sched.enqueue_demand(req);
                pm.sched_slot = req_slot;
                pm.wait_sched = true;
                pm.dram_ptr = read_dst;
                ++sp.ssd_misses;
                ++stat_file_reads;
                stat_file_bytes += L.blob_bytes;
                ++stat_misses;
            }
            inflight[static_cast<size_t>(rslot)] = pm;
            ring_tail = (ring_tail + 1) % RING;
            ++ring_used;
        }
    };

    // Start cold NVMe reads immediately BEFORE running Wave 0 VRAM hits (full I/O-compute overlap!)
    enqueue_next_misses();

    // 2. Wave 0: all currently VRAM-resident active experts (0 disk reads!)
    for (int32_t e : plan.wave0_residents) {
        const int32_t slot = vram_tier.lookup(ml, e);
        if (slot < 0) continue;
        ++sp.vram_hits;
        ++stat_hits;
        dispatch_compute(vram_tier.ptr(slot), e);
    }

    // 3. Process DRAM hits and cold NVMe waves in Order A (coldest first -> hottest prompt-end misses last,
    //    so the hottest prompt-end experts stay resident in VRAM for decode token 1!)
    int d_ring_i = 0;
    bool d_ring_used[D_RING] = {};
    while (ring_used > 0) {
        const PendingMiss pm = inflight[static_cast<size_t>(ring_head)];
        ring_head = (ring_head + 1) % RING;
        --ring_used;

        const auto tio0 = Clock::now();
        if (pm.wait_sched && pm.sched_slot >= 0) {
            const SlotProjState* stp = ssd_sched.slot_state(pm.sched_slot);
            if (stp && !stp->wait_all())
                throw std::runtime_error("ernie5_5: prefill SSD demand read failed");
        }
        const uint8_t* host_src = pm.dram_ptr;
        // If DRAM buffer isn't pinned, stage through dedicated pinned h_dram_stage for fast async DMA
        if ((pm.is_dram || pm.dslot >= 0) && !dram_tier.pinned) {
            std::memcpy(h_dram_stage[pm.ring_i], host_src, L.blob_bytes);
            host_src = h_dram_stage[pm.ring_i];
        }

        // Choose VRAM target: prefer empty VRAM slot, then evict unpinned VRAM victim (Order A guarantees
        // final-wave prompt-end experts displace early cold ones while pinned_residents stay untouched!)
        int32_t vslot = vram_tier.claim_empty(ml, pm.e);
        if (vslot < 0 && layer_vram_slots > 0) {
            int32_t evicted_e = -1;
            const int32_t cand = vram_tier.admit_lru(ml, pm.e, pinned.data(), static_cast<int>(pinned.size()), evicted_e);
            if (cand >= 0) {
                vslot = cand;
                ++stat_swaps;
                if (evicted_e >= 0) {
                    // Ensure compute stream has finished reading the evicted VRAM slot before copy_s overwrites it.
                    // Skip D2H copyback during prefill: when DRAM holds all experts, every resident already has a
                    // pinned DRAM copy; otherwise Order A evicts the coldest victims and D2H only stalls copy_s.
                    gpu::event_record(ev_prefill_evict, cs);
                    gpu::stream_wait_event(copy_s, ev_prefill_evict);
                }
            }
        }

        uint8_t* dev_dst = nullptr;
        int used_dring = -1;
        if (vslot >= 0) {
            dev_dst = vram_tier.ptr(vslot);
        } else {
            used_dring = d_ring_i % D_RING;
            ++d_ring_i;
            if (d_ring_used[used_dring]) gpu::stream_wait_event(copy_s, ev_comp[used_dring]);
            dev_dst = d_ring[used_dring];
        }

        // Async H2D copy on copy_s, wait on compute stream cs, then compute expert
        gpu::copy_async(dev_dst, host_src, L.blob_bytes, copy_s, "ernie5_5 prefill H2D");
        gpu::event_record(ev_copy[pm.ring_i], copy_s);
        gpu::stream_wait_event(cs, ev_copy[pm.ring_i]);
        if (profile) sp.moe_io_ms += ms_since(tio0);

        dispatch_compute(dev_dst, pm.e);
        if (used_dring >= 0) {
            gpu::event_record(ev_comp[used_dring], cs);
            d_ring_used[used_dring] = true;
        }
        // Mark pinned staging slot busy so it is synced only when that ring slot wraps around (overlaps up to RING
        // H2D copies with compute instead of serializing every expert).
        if (host_src == h_ring[pm.ring_i] || host_src == h_dram_stage[pm.ring_i]) {
            ring_copy_busy[pm.ring_i] = true;
        }

        enqueue_next_misses();
    }

    // Drain any remaining staging-ring copies before the next layer reuses h_ring / h_dram_stage
    for (int i = 0; i < RING; ++i) {
        if (ring_copy_busy[i]) gpu::event_sync(ev_copy[i]);
    }

    // Ensure the next layer's copy_s waits for any in-flight compute reads from shared d_ring slots
    for (int i = 0; i < D_RING; ++i) {
        if (d_ring_used[i]) gpu::stream_wait_event(copy_s, ev_comp[i]);
    }

    rms(r, L.latent_norm, r, LT, T);
    mv(L.fc2, r, LT, f, N, T);
    k::add_inplace(f, shared, static_cast<int64_t>(T) * N, cs);

    if (profile) {
        sync_for_prof();
        sp.moe_ms += ms_since(tm0);
    }
}

bool PlainModel::ernie_prompt(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                              std::string& err) {
    if (!ernie_) {
        err = "ernie5_5: model not loaded";
        return false;
    }
    ErnieState& E = *ernie_;
    if (n <= 0) return true;
    const int64_t chunk_cap = std::max<int64_t>(1, std::min<int64_t>(E.max_t, opt_.prompt_chunk > 0 ? opt_.prompt_chunk : E.max_t));
    int64_t done = 0;
    while (done < n) {
        const int take = static_cast<int>(std::min<int64_t>(chunk_cap, n - done));
        const bool is_last = (done + take == n);
        if (!E.forward_window(tokens + done, take, pos + done, /*want_all_logits=*/false, is_last ? out : nullptr,
                              is_last ? logits : nullptr, err)) {
            return false;
        }
        done += take;
        if (prompt_progress_) prompt_progress_(done, n);
    }
    return true;
}

bool PlainModel::ernie_prompt_warm(std::string& err) {
    (void) err;
    if (!ernie_) return true;
    // prefill::Gemm was already prepared & settled at load_ernie(); nothing extra needed.
    return true;
}

}  // namespace strata::core
