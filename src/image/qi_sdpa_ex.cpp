// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/qi_sdpa_ex.cpp - see include/strata/image/qi_sdpa_ex.hpp: attention of any shape the auxiliary models
// ask for, through a GPU maker's kernel where qi_sdpa's contract takes the shape (no mask, no bias; one call a batch
// where the batches' keys differ), else the engine's own:
//   * rows: a work-item a query row and a work-group a block of rows of one (batch, head), the keys in tiles through
//     local memory, the softmax online (the windows' and the encoders' many rows);
//   * few: a work-group a query row, its items over the keys and then over the head's channels (a decoder's step).

#include "strata/image/qi_sdpa_ex.hpp"

#include "strata/image/qi_kernels.hpp"

#include "strata/image/aux_attn.hpp"
#include "strata/image/aux_kernels.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/timed_choice.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/flash_attn.hpp"
#include "strata/prefill/gemm.hpp"
#include "../kernels/xe/attn_parts.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <map>
#include <tuple>
#include <unordered_map>
#include <stdexcept>
#include <string>

namespace strata::image {

namespace {

using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

// Few query rows (more than a decoder step's): the engine's own work-group-a-row kernel, and no maker's kernel
// measured against it.  A maker's kernel builds a plan a shape (cuDNN ~40 ms a small one on the RTX 4070, oneDNN
// ~6 ms on the B70), paid once a shape a process; a few rows' attention is under a millisecond, so a shape run once
// (Anima's adapter, a prompt's ids over the states) never earns the plan back.  Anima's adapter_s: the maker's choice
// took the B70 0.011->0.017 s and the RTX 4070 0.014->0.053 s (single), 0.019->0.094 s (guided); the own kernel alone
// restores it (0.011 / 0.014, 2026-11-11).  A decoder step (lq <= 4) is excepted: it runs every generated token, so
// its plan amortizes and the maker is the faster (Florence-2's decoder, 64 steps: skipping the maker took its
// decoder_s 0.165->0.210 s on the B70 and 0.167->0.209 s on the RTX 4070).
constexpr int64_t kFewRows = 64;

void finish(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

// the keys query row i of batch b reads (key_len, causal) and the additive terms of key j
struct Masks {
    const int32_t* key_len;
    const float *bias, *mask, *rel_h, *rel_w;
    int64_t heads, lq, lk, mask_n, causal_off, rel_h_dim, rel_w_dim;
    bool causal;
    int64_t keys(int64_t b, int64_t i) const {
        int64_t n = key_len != nullptr ? (int64_t) key_len[b] : lk;
        if (causal) n = sycl::min(n, i + causal_off + 1);
        return n > 0 ? n : 0;
    }
    float add(int64_t b, int64_t h, int64_t i, int64_t j) const {
        float a = 0.f;
        if (bias != nullptr) a += bias[(h * lq + i) * lk + j];
        if (mask != nullptr) a += mask[((b % mask_n) * lq + i) * lk + j];
        if (rel_h != nullptr && rel_w != nullptr) {
            const int64_t bh = b * heads + h;
            const int64_t kh = j / rel_w_dim, kw = j - kh * rel_w_dim;
            a += rel_h[(bh * lq + i) * rel_h_dim + kh] + rel_w[(bh * lq + i) * rel_w_dim + kw];
        }
        return a;
    }
};

// S > 1: the keys in S parts, part p of each row's into part[((row's (batch, head, i)) * S + p) * (HD + 2)]: its
// running maximum, its sum and its HD weighted values, which split_combine joins
template <int HD> void rows_kernel(const QiSdpa& a, int64_t qb, void* stream, int64_t S = 1, float* part = nullptr) {
    constexpr int64_t KT = 32;
    const int64_t hd = a.hd, nb = (a.lq + qb - 1) / qb, heads = a.heads;
    const Masks mk{a.key_len, a.bias, a.mask, a.rel_h, a.rel_w, a.heads, a.lq, a.lk,
                   std::max<int64_t>(a.mask_n, 1), a.causal_off, a.rel_h_dim, a.rel_w_dim, a.causal};
    const uint16_t *Q = a.q, *K = a.k, *V = a.v;
    uint16_t* O = a.out;
    const int64_t qr = a.q_row, qbs = a.q_batch, kr = a.k_row, kbs = a.k_batch, vr = a.v_row, vbs = a.v_batch,
                  orw = a.o_row, obs = a.o_batch, div = std::max<int64_t>(a.kv_div, 1), lq = a.lq;
    const float scale = a.scale;
    const auto e = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ks(KT * HD, h), vs(KT * HD, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (a.batch * heads * nb * S * qb)), sycl::range<1>((size_t) qb)),
                       [=](sycl::nd_item<1> it) {
            const auto gs = static_cast<int64_t>(it.get_group_linear_id());
            const auto lid = static_cast<int64_t>(it.get_local_linear_id());
            const int64_t sp = gs % S, g = gs / S;
            const int64_t blk = g % nb, bh = g / nb, hh = bh % heads, b = bh / heads, kb = b / div;
            const int64_t i = blk * qb + lid;
            const bool live = i < lq;
            float qv[HD], acc[HD];
            for (int d = 0; d < HD; ++d) {
                qv[d] = live && d < hd ? f32_from_f16(Q[b * qbs + i * qr + hh * hd + d]) * scale : 0.f;
                acc[d] = 0.f;
            }
            // the block's keys: the most any of its rows reads
            const int64_t last = sycl::min(lq - 1, blk * qb + qb - 1);
            const int64_t all = sycl::max(mk.keys(b, last), mk.keys(b, blk * qb));
            // this part's keys: whole tiles of the block's
            const int64_t per = (all + S * KT - 1) / (S * KT) * KT, k0 = sp * per;
            const int64_t nk = sycl::min(all, k0 + per);
            const int64_t mine = live ? mk.keys(b, i) : 0;
            float m = -INFINITY, l = 0.f;
            for (int64_t j0 = k0; j0 < nk; j0 += KT) {
                const int64_t n = sycl::min(KT, nk - j0);
                for (int64_t x = lid; x < KT * HD; x += qb) {
                    const int64_t jj = x / HD, d = x - jj * HD;
                    const bool in = jj < n && d < hd;
                    ks[x] = in ? f32_from_f16(K[kb * kbs + (j0 + jj) * kr + hh * hd + d]) : 0.f;
                    vs[x] = in ? f32_from_f16(V[kb * vbs + (j0 + jj) * vr + hh * hd + d]) : 0.f;
                }
                sycl::group_barrier(it.get_group());
                for (int64_t jj = 0; jj < n; ++jj) {
                    const int64_t j = j0 + jj;
                    if (j >= mine) break;
                    float s = 0.f;
                    for (int d = 0; d < HD; ++d) s += qv[d] * ks[jj * HD + d];
                    s += mk.add(b, hh, i, j);
                    if (s > m) {
                        const float c = sycl::exp(m - s);
                        l *= c;
                        for (int d = 0; d < HD; ++d) acc[d] *= c;
                        m = s;
                    }
                    const float p = sycl::exp(s - m);
                    l += p;
                    for (int d = 0; d < HD; ++d) acc[d] += p * vs[jj * HD + d];
                }
                sycl::group_barrier(it.get_group());
            }
            if (!live) return;
            if (part != nullptr) {
                float* pr = part + (((b * heads + hh) * lq + i) * S + sp) * (HD + 2);
                pr[0] = m;
                pr[1] = l;
                for (int d = 0; d < HD; ++d) pr[2 + d] = acc[d];
                return;
            }
            const float r = l > 0.f ? 1.f / l : 0.f;   // a row that reads no key: zero
            for (int64_t d = 0; d < hd; ++d) O[b * obs + i * orw + hh * hd + d] = f16_from_f32(acc[d] * r);
        });
    });
    finish(stream, e, "qi_sdpa_ex (rows)");
}

// rows_kernel's S parts of each row joined: the parts' sums rescaled to the largest maximum
void split_combine(const QiSdpa& a, int64_t S, int64_t HDP, const float* part, void* stream) {
    const int64_t hd = a.hd, heads = a.heads, lq = a.lq, orw = a.o_row, obs = a.o_batch;
    uint16_t* O = a.out;
    const auto e = queue_for(stream).parallel_for(sycl::range<2>((size_t) (a.batch * heads * lq), (size_t) hd),
                                                  [=](sycl::id<2> id) {
        const auto r = static_cast<int64_t>(id[0]), d = static_cast<int64_t>(id[1]);
        const int64_t i = r % lq, bh = r / lq, hh = bh % heads, b = bh / heads;
        const float* pr = part + r * S * (HDP + 2);
        float m = -INFINITY;
        for (int64_t p = 0; p < S; ++p) m = sycl::fmax(m, pr[p * (HDP + 2)]);
        float l = 0.f, acc = 0.f;
        for (int64_t p = 0; p < S; ++p) {
            const float* q = pr + p * (HDP + 2);
            if (q[0] == -INFINITY) continue;
            const float c = sycl::exp(q[0] - m);
            l += q[1] * c;
            acc += q[2 + d] * c;
        }
        O[b * obs + i * orw + hh * hd + d] = f16_from_f32(l > 0.f ? acc / l : 0.f);
    });
    finish(stream, e, "qi_sdpa_ex (combine)");
}

// rows_kernel over S parts of the keys, then joined
// A buffer of `need` floats kept per queue, grown to the largest (null when it does not fit).  The keys' parts and
// the matrix-engine paths' scratch share it: a call uses one or the other, never both at once.  The queue's own
// belonging (Runtime::queue_item), freed when its stream is destroyed - keyed by the bare queue address it would
// outlive the queue and meet the next one there.
struct ScratchBuf {
    explicit ScratchBuf(sycl::queue& q) : q(q) {}
    ~ScratchBuf() {
        if (p != nullptr) {
            sycl::free(p, q);
            core::graph_epoch_bump();   // a recorded step may hold the old one
        }
    }
    sycl::queue q;
    std::mutex mu;
    float* p = nullptr;
    size_t n = 0;
};
float* queue_scratch(size_t need, void* stream) {
    sycl::queue& q = queue_for(stream);
    ScratchBuf& c = core::Runtime::of_queue(q).queue_item<ScratchBuf>(q);
    std::lock_guard<std::mutex> lock(c.mu);
    if (c.n < need) {
        q.wait();
        if (c.p != nullptr) {
            sycl::free(c.p, q);
            core::graph_epoch_bump();   // a recorded step may hold the old one
        }
        c.p = sycl::malloc_device<float>(need, q);
        c.n = c.p != nullptr ? need : 0;
    }
    return c.p;
}

float* parts(const QiSdpa& a, int64_t S, int64_t stride, void* stream) {
    float* p = queue_scratch((size_t) (a.batch * a.heads * a.lq * S * (stride + 2)), stream);
    if (p == nullptr) throw std::runtime_error("qi_sdpa_ex: no GPU memory for the keys' parts");
    return p;
}

// The matrix engines' Gemm for the biased attention, one a queue (init once: f16_batch needs no dequant scratch):
// the queue's own belonging, as the scratch above
struct QueueGemm {
    explicit QueueGemm(sycl::queue& q) : q(q) {}
    sycl::queue q;
    std::mutex mu;
    std::unique_ptr<prefill::Gemm> g;
};
prefill::Gemm& matrix_gemm(void* stream) {
    sycl::queue& q = queue_for(stream);
    QueueGemm& mg = core::Runtime::of_queue(q).queue_item<QueueGemm>(q);
    std::lock_guard<std::mutex> lock(mg.mu);
    if (mg.g == nullptr) {
        mg.g = std::make_unique<prefill::Gemm>();
        std::string err;
        if (!mg.g->init(stream, 0, err)) throw std::runtime_error("qi_sdpa_ex: " + err);
    }
    return *mg.g;
}

// The biased large shapes on the matrix engines: the shared Gemm attention (aux_attn_matrix), the heads split apart
// and the scores held in the queue's scratch.  False (the caller keeps the FMA kernel) for the small heads (hd < 32)
// or few query rows (lq < 256, BiRefNet's 144-row windows measured slower on the B70) or where the scores would not
// fit: the FMA kernel holds none, this one holds [batch heads][lq][lk].  Each batch its own keys (kv_div 1), no
// key_len or causal (a row's key count the scores' softmax here does not mask).
bool matrix_biased(const QiSdpa& a, void* stream) {
    const int64_t B = a.batch * a.heads, lq = a.lq, lk = a.lk, hd = a.hd;
    // the small heads and the few query rows keep the FMA kernel: the heads' split/merge and the scores this form
    // holds outweigh the matrix product there.  BiRefNet's Swin (hd 32, 144-row windows) measured slower on the B70
    // (backbone 0.124 -> 0.127 s over 5 warms, 2026-11-11); the RTX 4070 was faster (0.200 -> 0.186 s) but the form
    // is chosen by shape, not by maker, so the small windows stay FMA on every GPU.
    if (hd < 32 || lq < 256) return false;
    const int64_t h16 = (B * lq * hd + 1) / 2 + (B * lk * hd + 1) / 2 + (B * hd * lk + 1) / 2;
    const int64_t need = h16 + B * lq * lk + (B * lq * lk + 1) / 2 + B * lq * hd;   // qh,kh,vt; sc; p16; o (floats)
    if (need > (int64_t) (128 << 20) / 4) return false;   // a 128 MiB scratch bound
    float* buf = queue_scratch((size_t) need, stream);
    if (buf == nullptr) return false;
    auto* qh = reinterpret_cast<uint16_t*>(buf);
    auto* kh = qh + B * lq * hd;
    auto* vt = kh + B * lk * hd;
    auto* sc = reinterpret_cast<float*>(vt + B * hd * lk);
    auto* p16 = reinterpret_cast<uint16_t*>(sc + B * lq * lk);
    auto* o = reinterpret_cast<float*>(p16 + B * lq * lk);
    aux_heads_batch16(a.q, a.batch, lq, a.heads, hd, a.q_row, a.q_batch, false, qh, stream);
    aux_heads_batch16(a.k, a.batch, lk, a.heads, hd, a.k_row, a.k_batch, false, kh, stream);
    aux_heads_batch16(a.v, a.batch, lk, a.heads, hd, a.v_row, a.v_batch, true, vt, stream);
    aux_attn_matrix(matrix_gemm(stream), qh, kh, vt, a.batch, a.heads, lq, lk, hd, lq, hd, false, a.scale, a.bias,
                    a.mask, std::max<int64_t>(a.mask_n, 1), nullptr, 0, 0, sc, p16, o, stream);
    aux_heads_merge_batch16(o, a.batch, lq, a.heads, hd, a.o_row, a.o_batch, a.out, stream);
    return true;
}

// Native head_dim == 64 FlashAttention on the FP16 matrix engines (Intel XMX Xe2 / Alchemist, NVIDIA joint_matrix,
// AMD RDNA WMMA): halves FLOPs, K/V bandwidth, GRF tiles and SLM footprint relative to padding to 128, handles
// arbitrary batches / kv_div / strides / non-multiple lq and lk directly with zero global pad/unpad scratch.
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;

template<int P, bool HasRel = false>
struct FlashHd64Kernel {
    using Ops = typename kernels::xe::attn::Path<P>::Ops;
    static constexpr int D = 64;
    static constexpr int CH = 64;
    static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    // At D=64, qa (4 tiles) + o (4 tiles) fit in 48 GRFs, so QM=1 keeps 128-GRF occupancy (8 threads/XVE on Xe2)
    // and keeps per-SG SLM small enough for 8 sub-groups per work-group even with WG K/V staging.
    static constexpr int QM = 1;
    static constexpr int L = SG / TM;
    static constexpr int CW = CH / L;
    static constexpr int NT = D / TN;
    static constexpr int SLD = CH + 4, PLD = CH + 8, KLD = D + 8;
    static constexpr int SREG = TM * SLD;   // 68 >= 64, so TM x D fits whole in st with no extra SLM
    static_assert(SG % TM == 0 && CW % 8 == 0 && SREG >= TM * D && SREG * 4 >= TM * PLD * 2, "hd=64 tile geometry");
    // P (FP16) aliases st (FP32) and V reuses the K local slab after Q @ K^T finishes, so nsg=8 fits in 48 KiB SLM.
    static constexpr size_t SG_BYTES = (size_t) QM * SREG * 4 + (size_t) QM * 2 * TM * 4;
    static constexpr size_t WG_KV_BYTES = (size_t) CH * KLD * 2;
    // Path 2 (32-wide 16x16x16 joint_matrix without L1 block prefetch) has no global-memory block-load prefetch;
    // staging K/V once per work-group into local memory cuts global traffic by nsg (8x) and enables ldmatrix loads.
    static constexpr bool STAGE_KV = (P == 2);

    QiSdpa a;
    int64_t div;
    bool direct_kv;
    bool use_wg_kv;
    sycl::local_accessor<float, 1> st;
    sycl::local_accessor<float, 1> rows;
    sycl::local_accessor<sycl::half, 1> kv;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }

    void operator()(sycl::nd_item<2> it) const {
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!kernels::xe::attn::built(P)) {
            return;
        } else {
            using kernels::xe::attn::at;
            using kernels::xe::attn::h8;
            constexpr float kLog2E = 1.4426950408889634f;
            constexpr float TAU_L2 = 8.0f * kLog2E;
            const float scale_l2 = a.scale * kLog2E;
            sycl::sub_group sg = it.get_sub_group();
            const int g = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int nsg = (int) (it.get_local_range(1) / SG);
            const int64_t bh = (int64_t) it.get_group(0);
            const int64_t hh = bh % a.heads, b = bh / a.heads, kb = b / div;
            const int64_t wg0 = (int64_t) it.get_group(1) * nsg * QM * TM, my0 = wg0 + (int64_t) g * QM * TM;
            const bool active = my0 < a.lq;
            if (!use_wg_kv && !active) return;

            const size_t soff0 = (size_t) g * QM * SREG;
            const size_t roff0 = (size_t) g * QM * 2 * TM;
            typename Ops::A qa[QM][D / TK];
            if (active) {
#pragma unroll
                for (int qm = 0; qm < QM; ++qm) {
                    const size_t soff = soff0 + (size_t) qm * SREG;
                    const size_t roff = roff0 + (size_t) qm * 2 * TM;
                    const int64_t qbase = my0 + (int64_t) qm * TM;
                    for (int e = lane; e < TM; e += SG) {
                        rows[roff + e] = -INFINITY;
                        rows[roff + TM + e] = 0.0f;
                    }
                    sycl::half* qh = reinterpret_cast<sycl::half*>(at(st, soff).get());
                    for (int e = lane; e < TM * D; e += SG) {
                        const int rr = e / D, dd = e % D;
                        const int64_t row = qbase + rr;
                        qh[e] = row < a.lq
                                    ? sycl::bit_cast<sycl::half>(a.q[b * a.q_batch + row * a.q_row + hh * D + dd])
                                    : sycl::half(0.0f);
                    }
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int kk = 0; kk < D / TK; ++kk)
                        Ops::load(sg, qa[qm][kk],
                                  sycl::address_space_cast<sycl::access::address_space::local_space,
                                                           sycl::access::decorated::no>(qh + (size_t) kk * TK),
                                  D);
                    sycl::group_barrier(sg);
                }
            }

            typename Ops::C o[QM][NT];
#pragma unroll
            for (int qm = 0; qm < QM; ++qm)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) Ops::zero(sg, o[qm][nt]);

            const int r = lane / L, part = lane % L;
            const int c0 = part * CW;
            const int wg_tid = (int) it.get_local_linear_id();
            const int wg_nt = (int) it.get_local_range(1);
            sycl::half* kv_slm = use_wg_kv ? at(kv, 0).get() : nullptr;

            auto stage_kv_tile = [&](const uint16_t* base, int64_t batch_off, int64_t row_stride, int64_t j0) {
                if (direct_kv) {
                    for (int i = wg_tid; i < CH * (D / 8); i += wg_nt) {
                        const int j = i / (D / 8), dd = (i - j * (D / 8)) * 8;
                        const int64_t key = j0 + j;
                        h8 val(0);
                        if (key < a.lk)
                            val = *reinterpret_cast<const h8*>(base + kb * batch_off + key * row_stride + hh * D + dd);
                        *reinterpret_cast<h8*>(kv_slm + (size_t) j * KLD + dd) = val;
                    }
                } else {
                    for (int i = wg_tid; i < CH * D; i += wg_nt) {
                        const int j = i / D, dd = i - j * D;
                        const int64_t key = j0 + j;
                        kv_slm[(size_t) j * KLD + dd] =
                            key < a.lk ? sycl::bit_cast<sycl::half>(base[kb * batch_off + key * row_stride + hh * D + dd])
                                       : sycl::half(0.0f);
                    }
                }
            };

            auto run_chunk = [&](int64_t j0, int64_t j_next, bool use_rw_cache, int64_t kh_fixed,
                                 const float (*rw_cache)[CW]) {
                const bool full_direct = !STAGE_KV && direct_kv && (j0 + CH <= a.lk);
                const uint16_t* kc0 = nullptr;
                const uint16_t* vc0 = nullptr;
                if (!full_direct) {
                    sycl::group_barrier(it.get_group());
                    stage_kv_tile(a.k, a.k_batch, a.k_row, j0);
                    sycl::group_barrier(it.get_group());
                } else {
                    if (!active) return;
                    kc0 = a.k + kb * a.k_batch + j0 * a.k_row + hh * D;
                    vc0 = a.v + kb * a.v_batch + j0 * a.v_row + hh * D;
                    if constexpr (P == 0) {
                        if (j_next >= 0 && j_next + CH <= a.lk) {
                            constexpr int PR = 32, PC = 32, NB = (CH / PR) * (D / PC);
                            const uint16_t* kn = a.k + kb * a.k_batch + j_next * a.k_row + hh * D;
                            const uint16_t* vn = a.v + kb * a.v_batch + j_next * a.v_row + hh * D;
                            for (int bi = g; bi < 2 * NB; bi += nsg) {
                                const uint16_t* base =
                                    (bi < NB ? kn : vn) +
                                    (int64_t) ((bi % NB) / (D / PC)) * PR * (bi < NB ? a.k_row : a.v_row) +
                                    (int64_t) ((bi % NB) % (D / PC)) * PC;
                                const size_t pld = (size_t) (bi < NB ? a.k_row : a.v_row);
                                mx::joint_matrix_prefetch<PR, PC>(
                                    sg, const_cast<sycl::half*>(reinterpret_cast<const sycl::half*>(base)), pld,
                                    mx::layout::row_major, syclex::properties{syclex::prefetch_hint_L1});
                            }
                        }
                    }
                }

                if (active) {
#pragma unroll
                    for (int nt = 0; nt < CH / TN; ++nt) {
                        typename Ops::C c[QM];
#pragma unroll
                        for (int qm = 0; qm < QM; ++qm) Ops::zero(sg, c[qm]);
#pragma unroll
                        for (int kk = 0; kk < D / TK; ++kk) {
                            typename Ops::Bc bm;
                            if (full_direct)
                                Ops::load(sg, bm, kc0 + (int64_t) nt * TN * a.k_row + (int64_t) kk * TK,
                                          (size_t) a.k_row);
                            else
                                Ops::load(sg, bm, at(kv, (size_t) nt * TN * KLD + (size_t) kk * TK), KLD);
#pragma unroll
                            for (int qm = 0; qm < QM; ++qm) Ops::mad(sg, c[qm], qa[qm][kk], bm);
                        }
#pragma unroll
                        for (int qm = 0; qm < QM; ++qm)
                            Ops::store(sg, c[qm], at(st, soff0 + (size_t) qm * SREG + (size_t) nt * TN), SLD);
                    }
                }

                if (!full_direct) {
                    sycl::group_barrier(it.get_group());
                    stage_kv_tile(a.v, a.v_batch, a.v_row, j0);
                    sycl::group_barrier(it.get_group());
                    if (!active) return;
                } else {
                    sycl::group_barrier(sg);
                }

#pragma unroll
                for (int qm = 0; qm < QM; ++qm) {
                    const size_t soff = soff0 + (size_t) qm * SREG;
                    const size_t roff = roff0 + (size_t) qm * 2 * TM;
                    const int64_t qrow = my0 + (int64_t) qm * TM + r;
                    const float* rh_row = nullptr;
                    const float* rw_row = nullptr;
                    if constexpr (HasRel) {
                        if (qrow < a.lq) {
                            rh_row = a.rel_h + (bh * a.lq + qrow) * a.rel_h_dim;
                            rw_row = a.rel_w + (bh * a.lq + qrow) * a.rel_w_dim;
                        }
                    }
                    float s[CW];
                    float mx_ = -INFINITY;
                    if constexpr (HasRel) {
                        if (use_rw_cache && rh_row != nullptr) {
                            const float rh_l2 = rh_row[kh_fixed] * kLog2E;
                            for (int i = 0; i < CW; i += 4) {
                                const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(
                                    &st[soff + (size_t) r * SLD + c0 + i]);
                                for (int u = 0; u < 4; ++u) {
                                    const float sc = sycl::fma(v[u], scale_l2, rh_l2 + rw_cache[qm][i + u]);
                                    s[i + u] = sc;
                                    mx_ = sycl::fmax(mx_, sc);
                                }
                            }
                        } else {
                            const int32_t rw_dim = static_cast<int32_t>(a.rel_w_dim);
                            int32_t kh_cur = 0, kw_cur = 0;
                            bool rel_fast = false;
                            if (rh_row != nullptr && j0 + c0 < a.lk) {
                                const int32_t k0_32 = static_cast<int32_t>(j0 + c0);
                                kh_cur = k0_32 / rw_dim;
                                kw_cur = k0_32 - kh_cur * rw_dim;
                                rel_fast = (j0 + c0 + CW <= a.lk);
                            }
                            if (rel_fast && kw_cur + CW <= rw_dim) {
                                const float rh_l2 = rh_row[kh_cur] * kLog2E;
                                const bool rw_vec = (rw_dim % 4 == 0) && (kw_cur % 4 == 0);
                                for (int i = 0; i < CW; i += 4) {
                                    const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(
                                        &st[soff + (size_t) r * SLD + c0 + i]);
                                    if (rw_vec) {
                                        const auto rwv =
                                            *reinterpret_cast<const sycl::vec<float, 4>*>(rw_row + kw_cur + i);
                                        for (int u = 0; u < 4; ++u) {
                                            const float sc =
                                                sycl::fma(v[u], scale_l2, sycl::fma(rwv[u], kLog2E, rh_l2));
                                            s[i + u] = sc;
                                            mx_ = sycl::fmax(mx_, sc);
                                        }
                                    } else {
                                        for (int u = 0; u < 4; ++u) {
                                            const float sc = sycl::fma(
                                                v[u], scale_l2, sycl::fma(rw_row[kw_cur + i + u], kLog2E, rh_l2));
                                            s[i + u] = sc;
                                            mx_ = sycl::fmax(mx_, sc);
                                        }
                                    }
                                }
                            } else if (rel_fast) {
                                for (int i = 0; i < CW; i += 4) {
                                    const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(
                                        &st[soff + (size_t) r * SLD + c0 + i]);
                                    for (int u = 0; u < 4; ++u) {
                                        const float sc = sycl::fma(
                                            v[u], scale_l2, (rh_row[kh_cur] + rw_row[kw_cur]) * kLog2E);
                                        s[i + u] = sc;
                                        mx_ = sycl::fmax(mx_, sc);
                                        if (++kw_cur == rw_dim) { kw_cur = 0; ++kh_cur; }
                                    }
                                }
                            } else {
                                for (int i = 0; i < CW; i += 4) {
                                    const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(
                                        &st[soff + (size_t) r * SLD + c0 + i]);
                                    const int64_t key0 = j0 + c0 + i;
                                    for (int u = 0; u < 4; ++u) {
                                        const int64_t key = key0 + u;
                                        float sc = key < a.lk ? v[u] * scale_l2 : -INFINITY;
                                        if (key < a.lk && rh_row != nullptr) {
                                            sc += (rh_row[kh_cur] + rw_row[kw_cur]) * kLog2E;
                                            if (++kw_cur == rw_dim) { kw_cur = 0; ++kh_cur; }
                                        }
                                        s[i + u] = sc;
                                        mx_ = sycl::fmax(mx_, sc);
                                    }
                                }
                            }
                        }
                    } else {
                        for (int i = 0; i < CW; i += 4) {
                            const auto v =
                                *reinterpret_cast<const sycl::vec<float, 4>*>(&st[soff + (size_t) r * SLD + c0 + i]);
                            const int64_t key0 = j0 + c0 + i;
                            for (int u = 0; u < 4; ++u) {
                                const int64_t key = key0 + u;
                                const float sc = key < a.lk ? v[u] * scale_l2 : -INFINITY;
                                s[i + u] = sc;
                                mx_ = sycl::fmax(mx_, sc);
                            }
                        }
                    }
                    for (int off = 1; off < L; off <<= 1) mx_ = sycl::fmax(mx_, sycl::permute_group_by_xor(sg, mx_, off));
                    const float m_old = rows[roff + r];
                    const bool move = mx_ > m_old + TAU_L2 || (m_old == -INFINITY && mx_ > -INFINITY);
                    const float m_new = move ? mx_ : m_old;
                    if (sycl::any_of_group(sg, move)) {
                        const float corr = move && m_old > -INFINITY ? sycl::exp2(m_old - m_new) : 1.0f;
                        sycl::group_barrier(sg);
                        if (part == 0) rows[roff + TM + r] *= corr;
                        float f[TM];
                        for (int i = 0; i < TM; ++i) f[i] = sycl::select_from_group(sg, corr, (size_t) i * L);
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) Ops::store(sg, o[qm][nt], at(st, soff + (size_t) nt * TN), D);
                        sycl::group_barrier(sg);
                        for (int e = lane; e < TM * D; e += SG) st[soff + e] *= f[e / D];
                        sycl::group_barrier(sg);
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) Ops::load_acc(sg, o[qm][nt], at(st, soff + (size_t) nt * TN), D);
                    }
                    sycl::group_barrier(sg);
                    sycl::half* ps_buf = reinterpret_cast<sycl::half*>(at(st, soff).get());
                    float sum = 0.0f;
                    for (int i = 0; i < CW; i += 8) {
                        sycl::vec<sycl::half, 8> pv;
                        for (int u = 0; u < 8; ++u) {
                            const float p = m_new == -INFINITY ? 0.0f : sycl::exp2(s[i + u] - m_new);
                            sum += p;
                            pv[u] = sycl::half(p);
                        }
                        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(ps_buf + (size_t) r * PLD + c0 + i) = pv;
                    }
                    for (int off = 1; off < L; off <<= 1) sum += sycl::permute_group_by_xor(sg, sum, off);
                    if (part == 0) {
                        rows[roff + r] = m_new;
                        rows[roff + TM + r] += sum;
                    }
                }
                sycl::group_barrier(sg);

                if constexpr (P == 0 || P == 1 || QM == 1) {
#pragma unroll
                    for (int kc = 0; kc < CH / TK; ++kc) {
                        typename Ops::A pa[QM];
#pragma unroll
                        for (int qm = 0; qm < QM; ++qm) {
                            sycl::half* ps_buf =
                                reinterpret_cast<sycl::half*>(at(st, soff0 + (size_t) qm * SREG).get());
                            Ops::load(sg, pa[qm],
                                      sycl::address_space_cast<sycl::access::address_space::local_space,
                                                               sycl::access::decorated::no>(ps_buf + (size_t) kc * TK),
                                      PLD);
                        }
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            typename Ops::Br vm;
                            if (full_direct)
                                Ops::load(sg, vm, vc0 + (int64_t) kc * TK * a.v_row + (int64_t) nt * TN,
                                          (size_t) a.v_row);
                            else
                                Ops::load(sg, vm, at(kv, (size_t) kc * TK * KLD + (size_t) nt * TN), KLD);
#pragma unroll
                            for (int qm = 0; qm < QM; ++qm) Ops::mad(sg, o[qm][nt], pa[qm], vm);
                        }
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                        for (int kc = 0; kc < CH / TK; ++kc) {
                            typename Ops::Br vm;
                            if (full_direct)
                                Ops::load(sg, vm, vc0 + (int64_t) kc * TK * a.v_row + (int64_t) nt * TN,
                                          (size_t) a.v_row);
                            else
                                Ops::load(sg, vm, at(kv, (size_t) kc * TK * KLD + (size_t) nt * TN), KLD);
#pragma unroll
                            for (int qm = 0; qm < QM; ++qm) {
                                typename Ops::A pa;
                                sycl::half* ps_buf =
                                    reinterpret_cast<sycl::half*>(at(st, soff0 + (size_t) qm * SREG).get());
                                Ops::load(sg, pa,
                                          sycl::address_space_cast<sycl::access::address_space::local_space,
                                                                   sycl::access::decorated::no>(
                                              ps_buf + (size_t) kc * TK),
                                          PLD);
                                Ops::mad(sg, o[qm][nt], pa, vm);
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);
            };

            // When rel_w_dim is a multiple of CH (e.g. 128 in SAM global attention), walk kw blocks in the outer loop
            // and kh in the inner loop so each lane caches its CW rel_w entries once in registers for all kh rows.
            const bool rel_tiled =
                HasRel && a.rel_w_dim >= CH && (a.rel_w_dim % CH == 0) && (a.lk == a.rel_h_dim * a.rel_w_dim);
            if constexpr (HasRel) {
                if (rel_tiled) {
                    const int64_t rw_dim = a.rel_w_dim;
                    for (int64_t kw_blk = 0; kw_blk < rw_dim; kw_blk += CH) {
                        float rw_cache[QM][CW];
                        if (active) {
#pragma unroll
                            for (int qm = 0; qm < QM; ++qm) {
                                const int64_t qrow = my0 + (int64_t) qm * TM + r;
                                if (qrow < a.lq) {
                                    const float* rw_row = a.rel_w + (bh * a.lq + qrow) * rw_dim + kw_blk + c0;
                                    for (int i = 0; i < CW; i += 4) {
                                        const auto rwv = *reinterpret_cast<const sycl::vec<float, 4>*>(rw_row + i);
                                        for (int u = 0; u < 4; ++u) rw_cache[qm][i + u] = rwv[u] * kLog2E;
                                    }
                                } else {
                                    for (int i = 0; i < CW; ++i) rw_cache[qm][i] = 0.0f;
                                }
                            }
                        }
                        for (int64_t kh = 0; kh < a.rel_h_dim; ++kh) {
                            const int64_t j0 = kh * rw_dim + kw_blk;
                            const int64_t j_next = (kh + 1 < a.rel_h_dim) ? ((kh + 1) * rw_dim + kw_blk) : -1;
                            run_chunk(j0, j_next, true, kh, rw_cache);
                        }
                    }
                } else {
                    for (int64_t j0 = 0; j0 < a.lk; j0 += CH)
                        run_chunk(j0, j0 + CH < a.lk ? j0 + CH : -1, false, 0, nullptr);
                }
            } else {
                for (int64_t j0 = 0; j0 < a.lk; j0 += CH)
                    run_chunk(j0, j0 + CH < a.lk ? j0 + CH : -1, false, 0, nullptr);
            }

            if (!active) return;
#pragma unroll
            for (int qm = 0; qm < QM; ++qm) {
                const size_t soff = soff0 + (size_t) qm * SREG;
                const size_t roff = roff0 + (size_t) qm * 2 * TM;
                const int64_t qbase = my0 + (int64_t) qm * TM;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) Ops::store(sg, o[qm][nt], at(st, soff + (size_t) nt * TN), D);
                sycl::group_barrier(sg);
                for (int e = lane; e < TM * D; e += SG) {
                    const int rr = e / D, dd = e % D;
                    const int64_t row = qbase + rr;
                    if (row < a.lq) {
                        const float lval = rows[roff + TM + rr];
                        const float x = lval > 0.0f ? st[soff + e] / lval : 0.0f;
                        a.out[b * a.o_batch + row * a.o_row + hh * D + dd] = sycl::bit_cast<uint16_t>(sycl::half(x));
                    }
                }
                sycl::group_barrier(sg);
            }
        }
#else
        (void) it;
#endif
    }
};

template<bool HasRel = false>
struct FlashHd64WmmaKernel {
    static constexpr int D = 64, BK = 32;
    [[maybe_unused]] static constexpr int DT = D / 16, CT = BK / 16;
    static constexpr int KS = D + 8, VS = BK + 8, PS = BK + 8;
    static constexpr size_t WG_BYTES = (size_t) (BK * KS + D * VS) * 2;
    static constexpr size_t WAVE_BYTES = (size_t) 16 * PS * 2;

    QiSdpa a;
    int64_t div;
    bool direct_kv;
    sycl::local_accessor<uint16_t, 1> ks, vs, ps;

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(32)>}; }

    void operator()(sycl::nd_item<2> it) const {
#if STRATA_AMD_WMMA
        namespace w = kernels::xe::wmma;
        using frag = w::h16;
        using kernels::xe::attn::h8;
        constexpr float NEG = -INFINITY;
        const auto sg = it.get_sub_group();
        const int t = (int) it.get_local_id(1), nt = (int) it.get_local_range(1);
        const int wave = t / 32, lane = t % 32, lo = lane & 15, hi = lane >> 4, nw = nt / 32;
        const int64_t bh = (int64_t) it.get_group(0);
        const int64_t hh = bh % a.heads, b = bh / a.heads, kb = b / div;
        const int64_t wg0 = (int64_t) it.get_group(1) * nw * 16, my0 = wg0 + (int64_t) wave * 16;
        uint16_t* K = ks.get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* Vt = vs.get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* P = ps.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t) wave * 16 * PS;
        auto frag_at = [](const uint16_t* p) { return *reinterpret_cast<const frag*>(p); };

        frag qh[DT];
        {
            const int64_t row = my0 + lo;
            const bool live = row < a.lq;
            for (int k = 0; k < DT; ++k)
                for (int e = 0; e < w::KN; ++e) {
                    const int64_t off =
                        b * a.q_batch + row * a.q_row + hh * D + (int64_t) (k * 16) + (int64_t) (hi * w::KOFF) + e;
                    qh[k][e] = live ? sycl::bit_cast<_Float16>(a.q[off]) : (_Float16) 0.0f;
                }
        }
        float m[8], l[8];
        w::fv8 o[DT];
        for (int e = 0; e < 8; ++e) {
            m[e] = NEG;
            l[e] = 0.0f;
        }
        for (int k = 0; k < DT; ++k) o[k] = w::fv8{0, 0, 0, 0, 0, 0, 0, 0};

        for (int64_t c0 = 0; c0 < a.lk; c0 += BK) {
            sycl::group_barrier(it.get_group());
            if (direct_kv) {
                for (int i = t; i < BK * (D / 8); i += nt) {
                    const int j = i / (D / 8), dd = (i - j * (D / 8)) * 8;
                    const int64_t c = c0 + j;
                    h8 k8(0), v8(0);
                    if (c < a.lk) {
                        k8 = *reinterpret_cast<const h8*>(a.k + kb * a.k_batch + c * a.k_row + hh * D + dd);
                        v8 = *reinterpret_cast<const h8*>(a.v + kb * a.v_batch + c * a.v_row + hh * D + dd);
                    }
                    *reinterpret_cast<h8*>(K + (ptrdiff_t) (j * KS) + dd) = k8;
                    for (int e = 0; e < 8; ++e) Vt[(dd + e) * VS + j] = v8[e];
                }
            } else {
                for (int i = t; i < BK * D; i += nt) {
                    const int j = i / D, dd = i - j * D;
                    const int64_t c = c0 + j;
                    const uint16_t kv_ = c < a.lk ? a.k[kb * a.k_batch + c * a.k_row + hh * D + dd] : 0u;
                    const uint16_t vv_ = c < a.lk ? a.v[kb * a.v_batch + c * a.v_row + hh * D + dd] : 0u;
                    K[j * KS + dd] = kv_;
                    Vt[dd * VS + j] = vv_;
                }
            }
            sycl::group_barrier(it.get_group());
            w::fv8 sc[CT];
            for (int ct = 0; ct < CT; ++ct) {
                w::C acc;
                acc.v = w::fv8{0, 0, 0, 0, 0, 0, 0, 0};
                for (int k = 0; k < DT; ++k) {
                    w::Bc<sycl::half> bm;
                    bm.v = frag_at(K + (ptrdiff_t) ((ct * 16 + lo) * KS) + (ptrdiff_t) (k * 16) +
                                   (ptrdiff_t) (hi * w::KOFF));
                    w::A<sycl::half> qa;
                    qa.v = qh[k];
                    w::mad(sg, acc, qa, bm, acc);
                }
                sc[ct] = acc.v;
            }
            float alpha[8];
            for (int e = 0; e < 8; ++e) {
                float mx_ = m[e];
                const int64_t qrow = my0 + w::row_of(hi, e);
                const float* rh_row = nullptr;
                const float* rw_row = nullptr;
                if constexpr (HasRel) {
                    if (qrow < a.lq) {
                        rh_row = a.rel_h + (bh * a.lq + qrow) * a.rel_h_dim;
                        rw_row = a.rel_w + (bh * a.lq + qrow) * a.rel_w_dim;
                    }
                }
                const int32_t rw_dim = static_cast<int32_t>(a.rel_w_dim);
                for (int ct = 0; ct < CT; ++ct) {
                    const int64_t c = c0 + (int64_t) (ct * 16) + lo;
                    float sv = c < a.lk ? sc[ct][e] * a.scale : NEG;
                    if constexpr (HasRel) {
                        if (c < a.lk && rh_row != nullptr) {
                            const int32_t c32 = static_cast<int32_t>(c);
                            const int32_t kh = c32 / rw_dim;
                            const int32_t kw = c32 - kh * rw_dim;
                            sv += rh_row[kh] + rw_row[kw];
                        }
                    }
                    sc[ct][e] = sv;
                    mx_ = sycl::fmax(mx_, sv);
                }
                for (int x = 1; x < 16; x <<= 1) mx_ = sycl::fmax(mx_, sycl::permute_group_by_xor(sg, mx_, x));
                alpha[e] = m[e] == NEG ? 0.0f : sycl::exp(m[e] - mx_);
                float sum = 0.0f;
                for (int ct = 0; ct < CT; ++ct) {
                    const _Float16 p = (_Float16) (sc[ct][e] == NEG ? 0.0f : sycl::exp(sc[ct][e] - mx_));
                    P[w::row_of(hi, e) * PS + ct * 16 + lo] = sycl::bit_cast<uint16_t>(p);
                    sum += (float) p;
                }
                for (int x = 1; x < 16; x <<= 1) sum += sycl::permute_group_by_xor(sg, sum, x);
                l[e] = l[e] * alpha[e] + sum;
                m[e] = mx_;
            }
            sycl::group_barrier(sg);
            for (int k = 0; k < DT; ++k) {
                for (int e = 0; e < 8; ++e) o[k][e] *= alpha[e];
                for (int k0 = 0; k0 < BK; k0 += 16) {
                    w::A<sycl::half> pa;
                    w::Bc<sycl::half> bm;
                    w::C acc;
                    pa.v = frag_at(P + (ptrdiff_t) (lo * PS) + k0 + (ptrdiff_t) (hi * w::KOFF));
                    bm.v = frag_at(Vt + (ptrdiff_t) ((k * 16 + lo) * VS) + k0 + (ptrdiff_t) (hi * w::KOFF));
                    acc.v = o[k];
                    w::mad(sg, acc, pa, bm, acc);
                    o[k] = acc.v;
                }
            }
        }
        if (my0 >= a.lq) return;
        for (int k = 0; k < DT; ++k)
            for (int e = 0; e < 8; ++e) {
                const int64_t row = my0 + w::row_of(hi, e);
                if (row >= a.lq) continue;
                const float x = l[e] > 0.0f ? o[k][e] / l[e] : 0.0f;
                a.out[b * a.o_batch + row * a.o_row + hh * D + (int64_t) (k * 16) + lo] =
                    sycl::bit_cast<uint16_t>(sycl::half(x));
            }
#else
        (void) it;
#endif
    }
};

template<int P, bool HasRel>
bool run_hd64_jm(sycl::queue& q, const QiSdpa& a, void* stream) {
    using K = FlashHd64Kernel<P, HasRel>;
    const sycl::device dev = q.get_device();
    const bool direct_kv = (a.k_row % 8 == 0) && (a.v_row % 8 == 0);
    const bool use_wg_kv = K::STAGE_KV || !direct_kv || (a.lk % K::CH != 0);
    const size_t wg_bytes = use_wg_kv ? K::WG_KV_BYTES : 0;
    const size_t local = dev.get_info<sycl::info::device::local_mem_size>();
    const size_t wg_max = dev.get_info<sycl::info::device::max_work_group_size>();
    int nsg = 8;
    while (nsg > 1 && ((size_t) nsg * K::SG_BYTES + wg_bytes > local || (size_t) nsg * K::SG > wg_max)) nsg /= 2;
    if ((size_t) nsg * K::SG_BYTES + wg_bytes > local || (size_t) nsg * K::SG > wg_max) return false;
    const int64_t bq = (int64_t) nsg * K::QM * K::TM;
    const size_t groups = (size_t) ((a.lq + bq - 1) / bq);
    const int64_t div = std::max<int64_t>(a.kv_div, 1);
    const auto e = q.submit([&](sycl::handler& h) {
        K k{a,
            div,
            direct_kv,
            use_wg_kv,
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) nsg * K::QM * K::SREG), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) nsg * K::QM * 2 * K::TM), h),
            sycl::local_accessor<sycl::half, 1>(sycl::range<1>(use_wg_kv ? (size_t) K::CH * K::KLD : 1), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) (a.batch * a.heads), groups * (size_t) nsg * K::SG},
                                         {1, (size_t) nsg * K::SG}),
                       k);
    });
    finish(stream, e, "qi_sdpa_ex (hd64)");
    return true;
}

template<bool HasRel>
bool run_hd64_wmma(sycl::queue& q, const QiSdpa& a, void* stream) {
    using K = FlashHd64WmmaKernel<HasRel>;
    const sycl::device dev = q.get_device();
    const size_t local = dev.get_info<sycl::info::device::local_mem_size>();
    const size_t wg_max = dev.get_info<sycl::info::device::max_work_group_size>();
    int nw = 4;
    while (nw > 1 && (K::WG_BYTES + (size_t) nw * K::WAVE_BYTES > local || (size_t) nw * 32 > wg_max)) nw /= 2;
    if (K::WG_BYTES + (size_t) nw * K::WAVE_BYTES > local || (size_t) nw * 32 > wg_max) return false;
    const int64_t bq = (int64_t) nw * 16;
    const size_t groups = (size_t) ((a.lq + bq - 1) / bq);
    const int64_t div = std::max<int64_t>(a.kv_div, 1);
    const bool direct_kv = (a.k_row % 8 == 0) && (a.v_row % 8 == 0);
    const auto e = q.submit([&](sycl::handler& h) {
        K k{a,
            div,
            direct_kv,
            sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) K::BK * K::KS), h),
            sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) K::D * K::VS), h),
            sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) nw * 16 * K::PS), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) (a.batch * a.heads), groups * (size_t) nw * 32},
                                         {1, (size_t) nw * 32}),
                       k);
    });
    finish(stream, e, "qi_sdpa_ex (hd64 wmma)");
    return true;
}

bool flash_hd64(const QiSdpa& a, void* stream) {
    if (a.hd != 64) return false;
    sycl::queue& q = queue_for(stream);
    const sycl::device dev = q.get_device();
    static core::PerDevice<int> paths;
    const int p = paths.get(dev, [&dev] { return kernels::xe::attn::path(dev); });
    const bool has_rel = (a.rel_h != nullptr && a.rel_w != nullptr);
    switch (p) {
        case 0: return has_rel ? run_hd64_jm<0, true>(q, a, stream) : run_hd64_jm<0, false>(q, a, stream);
        case 1: return has_rel ? run_hd64_jm<1, true>(q, a, stream) : run_hd64_jm<1, false>(q, a, stream);
        case 2: return has_rel ? run_hd64_jm<2, true>(q, a, stream) : run_hd64_jm<2, false>(q, a, stream);
        case 3: return has_rel ? run_hd64_wmma<true>(q, a, stream) : run_hd64_wmma<false>(q, a, stream);
        default: return false;
    }
}

// The unmasked large shape of one batch on the matrix engines: the shared flash_attn, the head dim padded to 128
// (the channels past hd zero, so the scores are the head's own; the scale stays 1/sqrt(hd)).  False where flash_attn
// takes it not (the caller keeps the FMA kernel).  The maker's library still competes through qi_sdpa_ex's choice.
bool flash_padded(const QiSdpa& a, void* stream) {
    const int64_t lq = a.lq, lk = a.lk, heads = a.heads, hd = a.hd;
    if (a.o_row != heads * hd) return false;   // the unpad writes contiguous rows
    const int64_t Tp = qi_attn_rows(lq), Kp = qi_attn_rows(lk), C = heads * 128;
    const int64_t need = (Tp * C + Kp * C + Kp * C + Tp * C + 1) / 2;   // q,k,v,out FP16 (floats)
    float* buf = queue_scratch((size_t) need, stream);
    if (buf == nullptr) return false;
    auto* qp = reinterpret_cast<uint16_t*>(buf);
    auto* kp = qp + Tp * C;
    auto* vp = kp + Kp * C;
    auto* op = vp + Kp * C;
    gpu::memset_async(qp, 0, (size_t) need * 4, stream);   // the rows past lq / lk zero (whole chunks read)
    qi_pad_heads16(a.q, lq, heads, hd, a.q_row, qp, stream);
    qi_pad_heads16(a.k, lk, heads, hd, a.k_row, kp, stream);
    qi_pad_heads16(a.v, lk, heads, hd, a.v_row, vp, stream);
    kernels::FlashAttnArgs fa;
    fa.q = qp;
    fa.q_ld = C;
    fa.k = kp;
    fa.v = vp;
    fa.kv_ld = C;
    fa.n_head = fa.n_kv = heads;
    fa.head_dim = 128;
    fa.rows = lq;
    fa.keys = lk;
    fa.first = 0;
    fa.row_end = lq;
    fa.out = op;
    fa.out_ld = C;
    fa.scale = a.scale;
    if (!kernels::flash_attn(fa, stream)) return false;
    qi_unpad_heads16(op, lq, heads, hd, a.out, stream);
    return true;
}

template <int HD> void rows_split(const QiSdpa& a, int64_t qb, int64_t S, void* stream) {
    float* part = parts(a, S, HD, stream);
    rows_kernel<HD>(a, qb, stream, S, part);
    split_combine(a, S, HD, part, stream);
}

// S > 1: the keys in S parts of ceil(lk / S) (lk, not a row's key_len: a recorded step's parts stay as recorded),
// part p of each row's into part[(row * S + p) * (hd + 2)] as rows_kernel's
void few_kernel(const QiSdpa& a, int64_t L, void* stream, int64_t S = 1, float* part = nullptr) {
    const int64_t hd = a.hd, heads = a.heads, lq = a.lq;
    const Masks mk{a.key_len, a.bias, a.mask, a.rel_h, a.rel_w, a.heads, a.lq, a.lk,
                   std::max<int64_t>(a.mask_n, 1), a.causal_off, a.rel_h_dim, a.rel_w_dim, a.causal};
    const uint16_t *Q = a.q, *K = a.k, *V = a.v;
    uint16_t* O = a.out;
    const int64_t qr = a.q_row, qbs = a.q_batch, kr = a.k_row, kbs = a.k_batch, vr = a.v_row, vbs = a.v_batch,
                  orw = a.o_row, obs = a.o_batch, div = std::max<int64_t>(a.kv_div, 1);
    const int64_t per = (a.lk + S - 1) / S;
    const float scale = a.scale;
    const auto e = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs((size_t) hd, h), ps((size_t) L, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (a.batch * heads * lq * S * L)),
                                         sycl::range<1>((size_t) L)),
                       [=](sycl::nd_item<1> it) {
            const auto g = static_cast<int64_t>(it.get_group_linear_id());
            const auto lid = static_cast<int64_t>(it.get_local_linear_id());
            const int64_t sp = g % S, row = g / S;
            const int64_t i = row % lq, bh = row / lq, hh = bh % heads, b = bh / heads, kb = b / div;
            for (int64_t d = lid; d < hd; d += L) qs[d] = f32_from_f16(Q[b * qbs + i * qr + hh * hd + d]) * scale;
            sycl::group_barrier(it.get_group());
            const int64_t nk = sycl::min(mk.keys(b, i), (sp + 1) * per);
            float m = -INFINITY, l = 0.f, acc = 0.f;
            for (int64_t j0 = sp * per; j0 < nk; j0 += L) {
                const int64_t j = j0 + lid;
                float s = -INFINITY;
                if (j < nk) {
                    const uint16_t* kp = K + kb * kbs + j * kr + hh * hd;
                    s = 0.f;
                    for (int64_t d = 0; d < hd; ++d) s += qs[d] * f32_from_f16(kp[d]);
                    s += mk.add(b, hh, i, j);
                }
                const float nm = sycl::fmax(m, sycl::reduce_over_group(it.get_group(), s, sycl::maximum<float>()));
                const float p = j < nk ? sycl::exp(s - nm) : 0.f;
                const float c = m == -INFINITY ? 0.f : sycl::exp(m - nm);
                l = l * c + sycl::reduce_over_group(it.get_group(), p, sycl::plus<float>());
                ps[lid] = p;
                sycl::group_barrier(it.get_group());
                acc *= c;
                const int64_t n = sycl::min(L, nk - j0);
                if (lid < hd)
                    for (int64_t jj = 0; jj < n; ++jj) acc += ps[jj] * f32_from_f16(V[kb * vbs + (j0 + jj) * vr + hh * hd + lid]);
                sycl::group_barrier(it.get_group());
                m = nm;
            }
            if (part != nullptr) {
                float* pr = part + (row * S + sp) * (hd + 2);
                if (lid == 0) {
                    pr[0] = m;
                    pr[1] = l;
                }
                if (lid < hd) pr[2 + lid] = acc;
                return;
            }
            if (lid < hd) O[b * obs + i * orw + hh * hd + lid] = f16_from_f32(l > 0.f ? acc / l : 0.f);
        });
    });
    finish(stream, e, "qi_sdpa_ex (few)");
}

}  // namespace

bool qi_sdpa_ex_library(const QiSdpa& a, void* stream) {
    const int64_t row = a.heads * a.hd;
    if (a.key_len != nullptr || a.bias != nullptr || a.mask != nullptr || a.rel_h != nullptr || a.rel_w != nullptr)
        return false;
    // causal rows the libraries take: each row its own position among as many keys (a text tower's)
    if (a.causal && (a.causal_off != 0 || a.lq != a.lk || a.batch != 1 || !qi_sdpa_causal(stream))) return false;
    if (a.q_row != row || a.k_row != row || a.v_row != row || a.o_row != row) return false;
    if (std::abs(a.scale * std::sqrt((float) a.hd) - 1.f) > 1e-6f) return false;
    // every batch reads the same keys and the rows lie one after another: one attention of batch x lq rows
    const bool shared = a.batch == 1 || (a.kv_div >= a.batch && a.q_batch == a.lq * row && a.o_batch == a.lq * row);
    if (shared) return qi_sdpa(a.q, a.k, a.v, 0, a.batch * a.lq, a.lk, a.heads, a.hd, a.out, stream, a.causal);
    // each batch its own keys (the windows of a ViT): one call where the batches lie one after another in each tensor,
    // else one call each, the first telling whether the library takes it
    if (a.kv_div != 1) return false;
    if (!a.causal && a.q_batch == a.lq * row && a.o_batch == a.lq * row && a.k_batch == a.lk * row &&
        a.v_batch == a.lk * row)
        return qi_sdpa(a.q, a.k, a.v, 0, a.lq, a.lk, a.heads, a.hd, a.out, stream, false, a.batch);
    for (int64_t b = 0; b < a.batch; ++b)
        if (!qi_sdpa(a.q + b * a.q_batch, a.k + b * a.k_batch, a.v + b * a.v_batch, 0, a.lq, a.lk, a.heads, a.hd,
                     a.out + b * a.o_batch, stream)) {
            if (b == 0) return false;
            throw std::runtime_error("qi_sdpa_ex: the library took a batch's attention and not the next one's");
        }
    return true;
}

void qi_sdpa_ex_own(const QiSdpa& a, void* stream) {
    if (a.batch <= 0 || a.lq <= 0 || a.heads <= 0) return;
    if (a.hd <= 0 || a.hd > 128) throw std::invalid_argument("qi_sdpa_ex: head size " + std::to_string(a.hd));
    if (a.lk <= 0) throw std::invalid_argument("qi_sdpa_ex: no keys");
    const bool has_rel = (a.rel_h != nullptr || a.rel_w != nullptr);
    if (has_rel && (a.rel_h == nullptr || a.rel_w == nullptr || a.rel_h_dim <= 0 || a.rel_w_dim <= 0 ||
                    a.rel_h_dim * a.rel_w_dim != a.lk))
        throw std::invalid_argument("qi_sdpa_ex: decomposed rel_h/rel_w dimensions must satisfy rel_h_dim * rel_w_dim == lk");
    const sycl::device dev = queue_for(stream).get_device();
    const auto wg = (int64_t) dev.get_info<sycl::info::device::max_work_group_size>();
    const auto units = (int64_t) dev.get_info<sycl::info::device::max_compute_units>();
    // a step's few rows: a work-group each, its items over the keys (more of the GPU than a block of rows would use),
    // and the keys in parts, a work-group's L at least, while the groups are fewer than 16 a compute unit (Florence-2
    // large's decoder, 3 beams of 16 heads over up to 1,025 keys: the RTX 4070 4.87 s in one part, 3.98 at 4 groups a
    // unit, 3.46 at 16; the B70 6.45 s, 3.97 from 2 on, 2026-11-07).  A work-item a row (below) spills its 2 hd
    // registers at hd 64-128: Anima's 31 rows over 31 keys took 0.8 ms on the RX 9060 XT that way, so the few rows
    // take this work-group form (kFewRows).
    if (a.lq <= kFewRows) {
        const int64_t L = std::min<int64_t>(wg, 128);
        if (a.hd <= L) {
            const int64_t rows = a.batch * a.heads * a.lq;
            const int64_t S = std::min((16 * units + rows - 1) / rows, (a.lk + L - 1) / L);
            if (S > 1) {
                float* part = parts(a, S, a.hd, stream);
                few_kernel(a, L, stream, S, part);
                split_combine(a, S, a.hd, part, stream);
            } else {
                few_kernel(a, L, stream);
            }
            return;
        }
    }
    // the large shapes on a GPU with matrix engines: the biased through the shared Gemm attention, the unmasked
    // hd == 64 through the native hd=64 matrix-engine FlashAttention (no 128-wide padding, any batch), and other
    // unmasked one-batch shapes through the shared flash_attn padded to 128.  Else (no matrix engines, or a shape
    // these do not take) the FMA kernel below.  The maker's library, where it takes the shape, is still chosen by
    // qi_sdpa_ex's measuring against this own path.
    if (kernels::flash_attn_path(&dev) >= 0 && a.key_len == nullptr && !a.causal) {
        if (a.bias != nullptr || a.mask != nullptr) {
            if (!has_rel && a.kv_div == 1 && matrix_biased(a, stream)) return;
        } else if ((a.hd == 64 && flash_hd64(a, stream)) || (!has_rel && a.batch == 1 && flash_padded(a, stream))) {
            return;
        }
    }
    const int64_t qb = std::min<int64_t>(wg, 64);
    // fewer blocks of rows than the GPU has compute units, and many keys: the keys in parts, so the parts fill it (SAM
    // 3's 201 queries over 5,184 patches: 32 blocks, 4.1 ms a layer on the B70 in one part; its detection 0.042 s,
    // 0.022 in parts, 2026-11-07); a part at least 4 tiles of keys
    const int64_t blocks = a.batch * a.heads * ((a.lq + qb - 1) / qb);
    const int64_t S = blocks >= units ? 1 : std::min((units + blocks - 1) / blocks, std::max<int64_t>(1, a.lk / 128));
    if (S > 1) {
        if (a.hd <= 32) rows_split<32>(a, qb, S, stream);
        else if (a.hd <= 64) rows_split<64>(a, qb, S, stream);
        else rows_split<128>(a, qb, S, stream);
        return;
    }
    if (a.hd <= 32) rows_kernel<32>(a, qb, stream);
    else if (a.hd <= 64) rows_kernel<64>(a, qb, stream);
    else rows_kernel<128>(a, qb, stream);
}

void qi_sdpa_ex(const QiSdpa& a, void* stream) {
    if (a.batch <= 0 || a.lq <= 0 || a.heads <= 0) return;
    if (a.hd <= 0 || a.hd > 128 || a.lk <= 0 || a.key_len || a.bias || a.mask || a.rel_h || a.rel_w ||
        (a.lq > 4 && a.lq <= kFewRows)) {
        qi_sdpa_ex_own(a, stream);   // the few rows past a decoder step: the own kernel, no maker's plan (kFewRows)
        return;
    }
    sycl::queue& q = queue_for(stream);
    const auto dev = q.get_device();
    using Shape = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                             int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, float>;
    const Shape key{a.batch, a.lq, a.lk, a.heads, a.hd, a.q_row, a.k_row, a.v_row, a.o_row,
                    a.q_batch, a.k_batch, a.v_batch, a.o_batch, a.causal, a.kv_div, a.causal_off, a.scale};
    static core::TimedCache<sycl::device, Shape, bool> choices;
    const auto cached = choices.get(dev, key);
    int maker = cached ? (int) *cached : -1;
    namespace sx = sycl::ext::oneapi::experimental;
    if (maker < 0 && q.ext_oneapi_get_state() == sx::queue_state::recording) {
        if (!qi_sdpa_ex_library(a, stream)) qi_sdpa_ex_own(a, stream);
        return;
    }
    if (maker < 0) {
        const auto measured = core::timed_choice({{[&] { return qi_sdpa_ex_library(a, stream); }},
                                                  {[&] { qi_sdpa_ex_own(a, stream); return true; }}},
                                                 [&] { q.wait_and_throw(); });
        maker = measured.pick == 0;
        maker = choices.put(dev, key, maker != 0);
    }
    if (!maker || !qi_sdpa_ex_library(a, stream)) qi_sdpa_ex_own(a, stream);
}

}  // namespace strata::image
