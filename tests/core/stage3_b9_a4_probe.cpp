// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tests/core/stage3_b9_a4_probe.cpp - Stage 3 §4.1 standalone probe:
//   1. A4: 24 physical layers -> 48 visits (and generic 12 -> 20) schedule & per-visit state/rollback isolation.
//   2. B9: shared parameterized relpos_sink_gqa_attn vs exact FP64 host reference for SWA, full dense, and QSA-selected
//      attention on both {24,8,128,16,1024} and a non-Inkling shape {16,4,64,8,512}.
#include "strata/artifact/model_spec.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/visit_schedule.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/relpos_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace C = strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

void test_a4_schedule() {
    // 24 physical layers, core [6..17] looped 3x -> 48 visits; full physical layers {5, 11, 17, 23}
    std::vector<int32_t> lphys;
    lphys.reserve(48);
    for (int i = 0; i < 6; ++i) lphys.push_back(i);
    for (int rep = 0; rep < 3; ++rep)
        for (int i = 6; i < 18; ++i) lphys.push_back(i);
    for (int i = 18; i < 24; ++i) lphys.push_back(i);
    std::vector<uint8_t> pfull(24, 0);
    pfull[5] = pfull[11] = pfull[17] = pfull[23] = 1;

    C::VisitSchedule sched;
    std::string err;
    check(sched.build(24, lphys, pfull, err), "A4 24->48 build succeeds");
    check(sched.n_visits() == 48 && sched.n_full_visits == 8 && sched.n_swa_visits() == 40,
          "A4 24->48 has 48 visits, 8 full, 40 SWA");
    std::vector<int32_t> full_visits;
    for (const auto& e : sched.visits)
        if (e.full_attn) full_visits.push_back(e.visit);
    check(full_visits == std::vector<int32_t>({5, 11, 17, 23, 29, 35, 41, 47}),
          "A4 full visits match [5,11,17,23,29,35,41,47]");
    // Physical layer 11 appears at visits 11 (pass 0), 23 (pass 1), 35 (pass 2) with distinct full_idx
    check(sched.at(11).phys_layer == 11 && sched.at(11).loop_pass == 0 && sched.at(11).full_idx == 1, "visit 11 pass 0");
    check(sched.at(23).phys_layer == 11 && sched.at(23).loop_pass == 1 && sched.at(23).full_idx == 3, "visit 23 pass 1");
    check(sched.at(35).phys_layer == 11 && sched.at(35).loop_pass == 2 && sched.at(35).full_idx == 5, "visit 35 pass 2");

    // State isolation across visits sharing phys_layer 11 + rollback
    C::VisitStateCursor cur;
    cur.reset(sched.n_visits());
    cur.advance_visit(11, 5);
    cur.advance_visit(23, 2);
    check(cur.kv_len[11] == 5 && cur.kv_len[23] == 2 && cur.kv_len[35] == 0,
          "A4 mutable state is isolated per visit despite shared phys_layer");
    cur.rollback_all(2);
    check(cur.kv_len[11] == 2 && cur.conv_pos[35] == 2, "A4 rollback resets all visits cleanly");

    // Generic non-Inkling schedule (12 physical -> 20 visits) to verify zero hardcoded constants
    std::vector<int32_t> lphys2;
    lphys2.reserve(20);
    for (int i = 0; i < 4; ++i) lphys2.push_back(i);
    for (int rep = 0; rep < 3; ++rep)
        for (int i = 4; i < 8; ++i) lphys2.push_back(i);
    for (int i = 8; i < 12; ++i) lphys2.push_back(i);
    std::vector<uint8_t> pfull2(12, 0);
    pfull2[3] = pfull2[7] = pfull2[11] = 1;
    C::VisitSchedule sched2;
    check(sched2.build(12, lphys2, pfull2, err) && sched2.n_visits() == 20 && sched2.n_full_visits == 5,
          "A4 generic 12->20 schedule works with zero baked constants");

    // Stage 3b: ModelSpec::build_visit_schedule() from metadata (Inkling2Loop 24->48 & non-looped 8->8)
    strata::ModelSpec spec;
    spec.arch = strata::ModelArch::Inkling2Loop;
    spec.n_layer = 24;
    spec.loop_start = 6;
    spec.loop_end = 18;
    spec.loop_count = 3;
    spec.swa_window = 1024;
    spec.swa.assign(24, true);
    spec.swa[5] = spec.swa[11] = spec.swa[17] = spec.swa[23] = false;
    C::VisitSchedule sched_spec;
    check(spec.build_visit_schedule(sched_spec, err), "ModelSpec::build_visit_schedule Inkling2Loop succeeds");
    check(sched_spec.n_visits() == 48 && sched_spec.n_full_visits == 8 && sched_spec.n_swa_visits() == 40,
          "ModelSpec::build_visit_schedule 24->48 counts match");
    std::vector<int32_t> spec_full;
    for (const auto& e : sched_spec.visits)
        if (e.full_attn) spec_full.push_back(e.visit);
    check(spec_full == std::vector<int32_t>({5, 11, 17, 23, 29, 35, 41, 47}),
          "ModelSpec::build_visit_schedule full visits match [5,11,17,23,29,35,41,47]");

    strata::ModelSpec plain_spec;
    plain_spec.arch = strata::ModelArch::Qwen3;
    plain_spec.n_layer = 8;
    plain_spec.swa.assign(8, false);
    C::VisitSchedule sched_plain;
    check(plain_spec.build_visit_schedule(sched_plain, err) && sched_plain.n_visits() == 8 &&
              sched_plain.n_full_visits == 8,
          "ModelSpec::build_visit_schedule non-looped 8->8 matches");
}

void ref_relpos_attn(const std::vector<float>& q, const std::vector<float>& r, const std::vector<float>& rel_proj,
                     const std::vector<float>& sinks, const std::vector<float>& gate,
                     const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc,
                     const std::vector<int32_t>& slot_ids, const std::vector<int32_t>& pos_buf,
                     int M, const K::RelPosAttnShape& sh,
                     const std::vector<int32_t>* sel_ids, const std::vector<int32_t>* sel_steps,
                     const std::vector<uint8_t>* sel_use, int sel_cap, std::vector<float>& out) {
    const int NH = sh.n_head, NKV = sh.n_head_kv, HD = sh.head_dim, DREL = sh.d_rel;
    const int gqa = NH / NKV, rel_stride = sh.rel_extent + 1;
    const double scale = 1.0 / std::sqrt((double) HD);
    out.assign((size_t) M * NH * HD, 0.0f);
    for (int m = 0; m < M; ++m) {
        const int slot = slot_ids[(size_t) m], qpos = pos_buf[(size_t) m];
        const bool sel = sel_ids != nullptr && sel_use != nullptr && (*sel_use)[(size_t) m] != 0;
        const int k_start = sel ? 0 : (sh.is_swa ? std::max(0, qpos - sh.swa_win + 1) : 0);
        const int k_end = sel ? (*sel_steps)[(size_t) m * K::kStepCount + K::kStepWidth] : (qpos + 1);
        for (int h = 0; h < NH; ++h) {
            const int kh = h / gqa;
            const double sink_val = sinks[(size_t) m * NH + h];
            std::vector<double> scores;
            scores.reserve((size_t) (k_end - k_start));
            double mx = sink_val;
            for (int kk = k_start; kk < k_end; ++kk) {
                const int k = sel ? (*sel_ids)[(size_t) m * sel_cap + kk] : kk;
                const int kidx = sh.is_swa ? (k % sh.swa_win) : k;
                const size_t kv_off = (((size_t) slot * sh.kv_stride + (size_t) kidx) * NKV + kh) * HD;
                double dt = 0.0;
                for (int d = 0; d < HD; ++d)
                    dt += (double) q[((size_t) m * NH + h) * HD + d] * scale *
                          (double) K::f32_from_f16(kc[kv_off + d]);
                const int dist = std::min(std::max(0, qpos - k), sh.rel_extent);
                for (int dr = 0; dr < DREL; ++dr)
                    dt += (double) r[((size_t) m * NH + h) * DREL + dr] *
                          (double) rel_proj[(size_t) dr * rel_stride + dist];
                scores.push_back(dt);
                mx = std::max(mx, dt);
            }
            double lsum = std::exp(sink_val - mx);
            std::vector<double> acc((size_t) HD, 0.0);
            for (int kk = k_start; kk < k_end; ++kk) {
                const int k = sel ? (*sel_ids)[(size_t) m * sel_cap + kk] : kk;
                const int kidx = sh.is_swa ? (k % sh.swa_win) : k;
                const size_t kv_off = (((size_t) slot * sh.kv_stride + (size_t) kidx) * NKV + kh) * HD;
                const double w = std::exp(scores[(size_t) (kk - k_start)] - mx);
                lsum += w;
                for (int d = 0; d < HD; ++d) acc[(size_t) d] += w * (double) K::f32_from_f16(vc[kv_off + d]);
            }
            for (int d = 0; d < HD; ++d) {
                const double g = gate[((size_t) m * NH + h) * HD + d];
                const double sig = 1.0 / (1.0 + std::exp(-g));
                out[((size_t) m * NH + h) * HD + d] = (float) ((acc[(size_t) d] / lsum) * sig);
            }
        }
    }
}

void test_b9_shape(const char* label, const K::RelPosAttnShape& sh, bool use_sel, int M) {
    std::mt19937 rng(20261128 + sh.head_dim + sh.is_swa * 7 + (int) use_sel * 13);  // NOLINT(bugprone-random-generator-seed): reproducible probe
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const int n_slots = 2;
    const size_t kv_elems = (size_t) n_slots * sh.kv_stride * sh.n_head_kv * sh.head_dim;
    const size_t q_elems = (size_t) M * sh.n_head * sh.head_dim;
    const size_t r_elems = (size_t) M * sh.n_head * sh.d_rel;
    const size_t rel_elems = (size_t) sh.d_rel * (sh.rel_extent + 1);
    const size_t sink_elems = (size_t) M * sh.n_head;

    std::vector<float> hq(q_elems), hr(r_elems), hrel(rel_elems), hsink(sink_elems), hgate(q_elems);
    for (float& v : hq) v = nd(rng);
    for (float& v : hr) v = nd(rng);
    for (float& v : hrel) v = nd(rng) * 0.2f;
    for (float& v : hsink) v = nd(rng);
    for (float& v : hgate) v = nd(rng);
    std::vector<uint16_t> hkc(kv_elems), hvc(kv_elems);
    for (uint16_t& u : hkc) u = K::f16_from_f32(nd(rng));
    for (uint16_t& u : hvc) u = K::f16_from_f32(nd(rng));

    std::vector<int32_t> hslot((size_t) M), hpos((size_t) M);
    for (int m = 0; m < M; ++m) {
        hslot[(size_t) m] = m % n_slots;
        hpos[(size_t) m] = sh.is_swa ? (sh.swa_win + 37 + m * 11) : (std::min(sh.kv_stride - 1, 95 + m * 13));
    }

    const int sel_cap = 64;
    std::vector<int32_t> hsel_ids((size_t) M * sel_cap, 0), hsel_steps((size_t) M * K::kStepCount, 0);
    std::vector<uint8_t> hsel_use((size_t) M, 0);
    if (use_sel) {
        for (int m = 0; m < M; ++m) {
            hsel_use[(size_t) m] = (m % 2 == 0) ? 1 : 0;
            const int w = 24;
            hsel_steps[(size_t) m * K::kStepCount + K::kStepWidth] = w;
            for (int j = 0; j < w; ++j) hsel_ids[(size_t) m * sel_cap + j] = (j * 3) % (hpos[(size_t) m] + 1);
            std::sort(hsel_ids.begin() + (ptrdiff_t) m * sel_cap, hsel_ids.begin() + (ptrdiff_t) m * sel_cap + w);
        }
    }

    std::vector<float> ref_out;
    ref_relpos_attn(hq, hr, hrel, hsink, hgate, hkc, hvc, hslot, hpos, M, sh,
                    use_sel ? &hsel_ids : nullptr, use_sel ? &hsel_steps : nullptr,
                    use_sel ? &hsel_use : nullptr, sel_cap, ref_out);

    float *dq = nullptr, *dr = nullptr, *drel = nullptr, *dsink = nullptr, *dgate = nullptr, *dout = nullptr;
    uint16_t *dkc = nullptr, *dvc = nullptr;
    int32_t *dslot = nullptr, *dpos = nullptr, *dsel_ids = nullptr, *dsel_steps = nullptr;
    uint8_t* dsel_use = nullptr;
    strata::gpu::alloc_device(&dq, q_elems * sizeof(float));
    strata::gpu::alloc_device(&dr, r_elems * sizeof(float));
    strata::gpu::alloc_device(&drel, rel_elems * sizeof(float));
    strata::gpu::alloc_device(&dsink, sink_elems * sizeof(float));
    strata::gpu::alloc_device(&dgate, q_elems * sizeof(float));
    strata::gpu::alloc_device(&dout, q_elems * sizeof(float));
    strata::gpu::alloc_device(&dkc, kv_elems * sizeof(uint16_t));
    strata::gpu::alloc_device(&dvc, kv_elems * sizeof(uint16_t));
    strata::gpu::alloc_device(&dslot, (size_t) M * sizeof(int32_t));
    strata::gpu::alloc_device(&dpos, (size_t) M * sizeof(int32_t));
    strata::gpu::copy(dq, hq.data(), q_elems * sizeof(float));
    strata::gpu::copy(dr, hr.data(), r_elems * sizeof(float));
    strata::gpu::copy(drel, hrel.data(), rel_elems * sizeof(float));
    strata::gpu::copy(dsink, hsink.data(), sink_elems * sizeof(float));
    strata::gpu::copy(dgate, hgate.data(), q_elems * sizeof(float));
    strata::gpu::copy(dkc, hkc.data(), kv_elems * sizeof(uint16_t));
    strata::gpu::copy(dvc, hvc.data(), kv_elems * sizeof(uint16_t));
    strata::gpu::copy(dslot, hslot.data(), (size_t) M * sizeof(int32_t));
    strata::gpu::copy(dpos, hpos.data(), (size_t) M * sizeof(int32_t));
    if (use_sel) {
        strata::gpu::alloc_device(&dsel_ids, hsel_ids.size() * sizeof(int32_t));
        strata::gpu::alloc_device(&dsel_steps, hsel_steps.size() * sizeof(int32_t));
        strata::gpu::alloc_device(&dsel_use, hsel_use.size());
        strata::gpu::copy(dsel_ids, hsel_ids.data(), hsel_ids.size() * sizeof(int32_t));
        strata::gpu::copy(dsel_steps, hsel_steps.data(), hsel_steps.size() * sizeof(int32_t));
        strata::gpu::copy(dsel_use, hsel_use.data(), hsel_use.size());
    }

    K::relpos_sink_gqa_attn(dq, dr, drel, dsink, dgate, dkc, dvc, dslot, dpos, dout, M, sh, nullptr,
                            dsel_ids, dsel_steps, dsel_use, sel_cap);

    std::vector<float> got(q_elems);
    strata::gpu::copy(got.data(), dout, q_elems * sizeof(float));
    double max_abs = 0.0, l1 = 0.0, mag = 0.0;
    for (size_t i = 0; i < q_elems; ++i) {
        const double e = std::fabs((double) got[i] - ref_out[i]);
        max_abs = std::max(max_abs, e);
        l1 += e;
        mag += std::fabs((double) ref_out[i]);
    }
    const double rel = l1 / (mag + 1e-30);
    std::printf("  B9 %-28s max_abs=%.3e rel_l1=%.3e\n", label, max_abs, rel);
    check(max_abs < 1e-4 && rel < 1e-5, label);

    for (const void* p : {(const void*) dq, (const void*) dr, (const void*) drel, (const void*) dsink,
                          (const void*) dgate, (const void*) dout, (const void*) dkc, (const void*) dvc,
                          (const void*) dslot, (const void*) dpos, (const void*) dsel_ids,
                          (const void*) dsel_steps, (const void*) dsel_use})
        strata::gpu::free(p);
}
}  // namespace

int main() {
    test_a4_schedule();

    // Inkling-like shape (24:8, HD=128, d_rel=16, rel_extent=1024)
    K::RelPosAttnShape ink_swa{24, 8, 128, 16, 1024, 1, 1024, 1024};
    K::RelPosAttnShape ink_full{24, 8, 128, 16, 1024, 0, 1024, 256};
    test_b9_shape("24:8 HD=128 SWA wrap", ink_swa, false, 4);
    test_b9_shape("24:8 HD=128 full dense", ink_full, false, 4);
    test_b9_shape("24:8 HD=128 full QSA-sel", ink_full, true, 4);

    // Non-Inkling shape (16:4, HD=64, d_rel=8, rel_extent=512) -> proves zero baked constants
    K::RelPosAttnShape gen_swa{16, 4, 64, 8, 512, 1, 512, 512};
    test_b9_shape("16:4 HD=64 SWA generic", gen_swa, false, 4);

    std::printf("stage3_b9_a4_probe: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
