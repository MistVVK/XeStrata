// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/verify.cpp - see include/strata/core/verify.hpp.
#include "strata/core/coupled_draft.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/auto_pick.hpp"
#include "strata/core/constraint_upload.hpp"
#include "strata/core/window_evict.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/mix_loader.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/twindex.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/kv_i4r.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/progress.hpp"
#include "strata/platform/spin_wait.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/flash_loop_adapter.hpp"
#include "strata/kernels/loop_ops.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <immintrin.h>

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = strata::env_get("VERIFY_DEBUG") != nullptr;
// STRATA_ROUTE_RESIDENT=<margin logits> (+ STRATA_ROUTE_RESIDENT_RANKS=lo-hi, default 6-9; upstream 5df35dcb, 8bf203f5):
// residency-biased routing (opt-in, changes the output).
struct RouteResidentCfg;
RouteResidentCfg& route_resident_cfg();
struct RouteResidentCfg {
    float margin = 0.0f;
    int lo = 6, hi = 9;
    // #1578: one counter block per GPU.  A layer split inits a verifier per stage; the Verifier asks for its device's
    // block in init (outside graph capture) and keeps the pointer, so a launch never picks the block by the host
    // thread's current device.  nullptr (the allocation failed): the kernel runs without counters.
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    unsigned long long* stats_on(int dev) {
        if (margin <= 0.0f || dev < 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        const auto it = blocks.find(dev);
        if (it != blocks.end()) return it->second;
        unsigned long long* p = nullptr;
        {
            const OnDevice on(dev);
            if (!strata::gpu::alloc_device(&p, 8 * sizeof(unsigned long long)) ||
                !strata::gpu::memset(p, 0, 8 * sizeof(unsigned long long))) {
                if (p != nullptr) strata::gpu::free(p);
                p = nullptr;
                std::fprintf(stderr, "route-resident: the counters could not be allocated on GPU %d; it runs without them\n", dev);
            }
        }
        if (blocks.empty()) {
            std::atexit([] {
                RouteResidentCfg& c = route_resident_cfg();
                for (const auto& kv : c.blocks) {
                    if (kv.second == nullptr) continue;
                    unsigned long long h[8] = {};
                    const OnDevice on(kv.first);
                    if (!strata::gpu::device_sync() || !strata::gpu::copy(h, kv.second, sizeof(h))) continue;
                    char who[32] = "";
                    if (c.blocks.size() > 1) std::snprintf(who, sizeof who, " (GPU %d)", kv.first);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T>8 (prompt reads): tail_nonres=%llu "
                                         "swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[0], h[1], h[0] ? 100.0 * (double) h[1] / (double) h[0] : 0.0, h[2], h[3]);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T<=8 (decode): tail_nonres=%llu "
                                         "swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[4], h[5], h[4] ? 100.0 * (double) h[5] / (double) h[4] : 0.0, h[6], h[7]);
                }
            });
        }
        blocks[dev] = p;
        return p;
    }
};
// STRATA_ROUTE_PRIOR=<lambda> (upstream 2de9ae06, opt-in, changes the output; router.cpp).  STRATA_ROUTE_PRIOR_COUNT=picked
// feeds the expert adaptation the edited picks, as upstream does; by default it counts the router's own, so the cache
// follows the text and not the bias it causes (a loop that could lock a long session onto the same experts).
struct RoutePriorCfg {
    float lambda = 0.0f;
    bool count_router = true;
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;   // one counter block per GPU, as RouteResidentCfg's
    unsigned long long* stats_on(int dev);
    static void report();
};
RoutePriorCfg& route_prior_cfg() {
    static RoutePriorCfg c;
    static const bool parsed = [] {
        const auto num = [](const char* name, double dflt) {
            const char* v = strata::env_get(name);
            return v != nullptr && *v != '\0' ? std::strtod(v, nullptr) : dflt;
        };
        c.lambda = (float) num("ROUTE_PRIOR", 0.0);
        const char* cnt = strata::env_get("ROUTE_PRIOR_COUNT");
        c.count_router = cnt == nullptr || std::string(cnt) != "picked";
        return true;
    }();
    (void) parsed;
    return c;
}
unsigned long long* RoutePriorCfg::stats_on(int dev) {
    if (lambda <= 0.0f || dev < 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    const auto it = blocks.find(dev);
    if (it != blocks.end()) return it->second;
    unsigned long long* p = nullptr;
    {
        const OnDevice on(dev);
        if (!strata::gpu::alloc_device(&p, 4 * sizeof(unsigned long long)) ||
            !strata::gpu::memset(p, 0, 4 * sizeof(unsigned long long))) {
            if (p != nullptr) strata::gpu::free(p);
            p = nullptr;
        }
    }
    if (blocks.empty()) std::atexit(report);
    blocks[dev] = p;
    return p;
}
void RoutePriorCfg::report() {
    RoutePriorCfg& c = route_prior_cfg();
    for (const auto& kv : c.blocks) {
        if (kv.second == nullptr) continue;
        unsigned long long h[4] = {};
        const OnDevice on(kv.first);
        if (!strata::gpu::device_sync() || !strata::gpu::copy(h, kv.second, sizeof(h))) continue;
        const std::string who = c.blocks.size() > 1 ? " (GPU " + std::to_string(kv.first) + ")" : "";
        std::fprintf(stderr, "route-prior%s: lambda=%g count=%s: token-layers=%llu with swaps=%llu (%.1f%%) swaps=%llu, "
                             "dropped router probability %.3f%% a token-layer\n",
                     who.c_str(), c.lambda, c.count_router ? "router" : "picked", h[0], h[1],
                     h[0] ? 100.0 * (double) h[1] / (double) h[0] : 0.0, h[2],
                     h[0] ? 100.0 * (double) h[3] * 1e-6 / (double) h[0] : 0.0);
    }
}
RouteResidentCfg& route_resident_cfg() {
    static RouteResidentCfg c;
    static const bool parsed = [] {
        if (const char* v = strata::env_get("ROUTE_RESIDENT")) c.margin = (float) std::strtod(v, nullptr);
        if (const char* v = strata::env_get("ROUTE_RESIDENT_RANKS")) {   // lo-hi
            char* end = nullptr;
            const long lo = std::strtol(v, &end, 10);
            if (end != v && *end == '-') {
                const char* h = end + 1;
                const long hi = std::strtol(h, &end, 10);
                if (end != h) { c.lo = (int) lo; c.hi = (int) hi; }
            }
        }
        return true;
    }();
    (void) parsed;
    return c;
}
// STRATA_ROUTE_DUMP=<path>: every verify window's routed experts and weights, after the router and every option that
// changes them; STRATA_ROUTE_REPLAY=<path> (opt-in, changes the output): a dump's experts and weights in place of the
// router's, so a quant is scored with the reference's routing and its KL is the rounding alone (tools/quant_quality.py
// --route-lock).  Record: int32 request, int32 position, int32 layer, int32 k, k int32 ids, k float weights; a request
// begins where a window's position does not pass the last one's (pos0 rises within one).  Windows of one request at a
// time only (not the batch slots, not the pipelined windows), and only the windows: positions the prompt path read
// have no records, and replaying them is an error.
struct RouteTrace {
    std::FILE* dump = nullptr;
    std::mutex mu;
    bool replay = false;
    std::string error;
    struct Req {
        int64_t k = 0, layers = 0;
        std::vector<int32_t> ids;
        std::vector<float> w;
        std::vector<uint8_t> have;   // [pos * layers + layer]
    };
    std::vector<Req> reqs;

    bool load(const char* path) {
        std::FILE* f = std::fopen(path, "rb");
        if (f == nullptr) { error = std::string("XESTRATA_ROUTE_REPLAY: cannot read ") + path; return false; }
        int32_t h[4];
        std::vector<int32_t> ids;
        std::vector<float> w;
        while (std::fread(h, sizeof h, 1, f) == 1) {
            const int32_t r = h[0], pos = h[1], l = h[2], k = h[3];
            if (r < 0 || r > 1 << 20 || pos < 0 || l < 0 || l >= 1024 || k < 1 || k > 64) {
                error = std::string("XESTRATA_ROUTE_REPLAY: ") + path + ": a malformed record";
                break;
            }
            ids.resize((size_t) k);
            w.resize((size_t) k);
            if (std::fread(ids.data(), 4, (size_t) k, f) != (size_t) k || std::fread(w.data(), 4, (size_t) k, f) != (size_t) k) {
                error = std::string("XESTRATA_ROUTE_REPLAY: ") + path + ": a truncated record";
                break;
            }
            if ((size_t) r >= reqs.size()) reqs.resize((size_t) r + 1);
            Req& q = reqs[(size_t) r];
            if (q.k == 0) q.k = k;
            if (q.k != k) { error = std::string("XESTRATA_ROUTE_REPLAY: ") + path + ": records of two k"; break; }
            if (l >= q.layers) {   // re-strided to the deeper layer count
                const int64_t L2 = l + 1, P = q.layers > 0 ? (int64_t) q.have.size() / q.layers : 0;
                Req n;
                n.k = k; n.layers = L2;
                n.ids.assign((size_t) (P * L2 * k), 0); n.w.assign(n.ids.size(), 0.0f); n.have.assign((size_t) (P * L2), 0);
                for (int64_t p = 0; p < P; ++p)
                    for (int64_t j = 0; j < q.layers; ++j) {
                        const size_t a = (size_t) (p * q.layers + j), b = (size_t) (p * L2 + j);
                        n.have[b] = q.have[a];
                        std::memcpy(&n.ids[b * (size_t) k], &q.ids[a * (size_t) k], (size_t) k * 4);
                        std::memcpy(&n.w[b * (size_t) k], &q.w[a * (size_t) k], (size_t) k * 4);
                    }
                q = std::move(n);
            }
            const size_t slot = (size_t) pos * (size_t) q.layers + (size_t) l;
            if (slot >= q.have.size()) {
                q.have.resize(slot + 1, 0);
                q.ids.resize((slot + 1) * (size_t) k, 0);
                q.w.resize((slot + 1) * (size_t) k, 0.0f);
            }
            q.have[slot] = 1;   // a position read again (a rejected draft) keeps its last routing
            std::memcpy(&q.ids[slot * (size_t) k], ids.data(), (size_t) k * 4);
            std::memcpy(&q.w[slot * (size_t) k], w.data(), (size_t) k * 4);
        }
        std::fclose(f);
        return error.empty();
    }

    /// rows [0, T) of layers [lb, le) of request `r` from position pos0 into the window's staging (stride MT rows)
    bool fill(int r, int64_t pos0, int T, int64_t lb, int64_t le, int64_t K, int64_t MT, int32_t* ids, float* w,
              std::string& err) const {
        const Req* q = r >= 0 && (size_t) r < reqs.size() ? &reqs[(size_t) r] : nullptr;
        if (q != nullptr && q->k != K) {
            err = "XESTRATA_ROUTE_REPLAY: the dump routes " + std::to_string(q->k) + " experts a token, this model " +
                  std::to_string(K);
            return false;
        }
        for (int64_t l = lb; l < le; ++l)
            for (int t = 0; t < T; ++t) {
                const size_t slot = (size_t) (pos0 + t) * (size_t) (q ? q->layers : 0) + (size_t) l;
                if (q == nullptr || l >= q->layers || slot >= q->have.size() || !q->have[slot]) {
                    err = "XESTRATA_ROUTE_REPLAY: no routing for request " + std::to_string(r) + ", position " +
                          std::to_string(pos0 + t) + ", layer " + std::to_string(l);
                    return false;
                }
                const size_t d = ((size_t) l * (size_t) MT + (size_t) t) * (size_t) K;
                std::memcpy(ids + d, &q->ids[slot * (size_t) K], (size_t) K * 4);
                std::memcpy(w + d, &q->w[slot * (size_t) K], (size_t) K * 4);
            }
        return true;
    }

    void write(int r, int64_t pos0, int T, int64_t lb, int64_t le, int64_t K, int64_t MT, const int32_t* ids,
               const float* w) {
        std::lock_guard<std::mutex> lk(mu);
        for (int t = 0; t < T; ++t)
            for (int64_t l = lb; l < le; ++l) {
                const size_t s = ((size_t) l * (size_t) MT + (size_t) t) * (size_t) K;
                const int32_t h[4] = {r, (int32_t) (pos0 + t), (int32_t) l, (int32_t) K};
                std::fwrite(h, sizeof h, 1, dump);
                std::fwrite((const void*) (ids + s), 4, (size_t) K, dump);
                std::fwrite((const void*) (w + s), 4, (size_t) K, dump);
            }
        std::fflush(dump);
    }
};
RouteTrace& route_trace() {
    static RouteTrace t;
    static const bool parsed = [] {
        if (const char* p = strata::env_get("ROUTE_DUMP"); p != nullptr && *p) {
            t.dump = std::fopen(p, "wb");
            if (t.dump == nullptr) t.error = std::string("XESTRATA_ROUTE_DUMP: cannot write ") + p;
        }
        if (const char* p = strata::env_get("ROUTE_REPLAY"); p != nullptr && *p) {
            t.replay = t.load(p);
            if (t.replay)
                std::fprintf(stderr, "route replay: %zu requests from %s (the reference's experts and weights)\n",
                             t.reqs.size(), p);
        }
        return true;
    }();
    (void) parsed;
    return t;
}
// A one-token window always keeps its token, so its graph advances the GDN conv history and recurrence state itself
// (its indexer append and PLE history are final already) and Verifier::commit launches no commit graph after it
// (upstream 352cad8f): the draft round then runs alone instead of beside the commit's kernels, which read and write
// each GDN layer's state.  STRATA_ONE_TOKEN_COMMIT=0: the commit graph after every window.
bool one_token_self_commit() {
    static const bool on = [] {
        const char* v = strata::env_get("ONE_TOKEN_COMMIT");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
// XeStrata-890M: the GDN commit folded into the next window (Verifier::set_gdn_defer).  Unset: measured once at init
// on a 1-layer GDN step+commit microbenchmark; XESTRATA_GDN_DEFER=0/1 forces off or on.
int gdn_defer_cfg() {
    static const int cfg = [] {
        const char* v = strata::env_get("GDN_DEFER");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::strtol(v, nullptr, 10) != 0 ? 1 : 0;
    }();
    return cfg;
}
// the head's hyper-connection read for the window's tokens in one fused_gr_read_multi (upstream edc592b1: its sums
// are gr_read's); STRATA_HEAD_MIX_MULTI=0: gr_read per token
bool head_mix_multi_enabled() {
    static const bool on = [] {
        const char* v = strata::env_get("HEAD_MIX_MULTI");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? reinterpret_cast<T*>(base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (!strata::gpu::alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return strata::gpu::device_pointer(d, *h);
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    return s;
}

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr && w->iq == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

void verify_iqr_proj(const WeightRef* w, const float* x_f32, float* y, int64_t n_in, int64_t n_out, int n_tok,
                     void* stream, bool xq_ready) {
    namespace iqr = strata::kernels::iqr;
    if (w->iq->form.is_mix_v2()) {
        if (!xq_ready) {
            iqr::had_quant_act_v2_i8(x_f32, n_in, n_tok, (int) n_in, w->iq->form.fwht_block, w->iq->xform_smooth_inv,
                                     w->iq->xform_sign, w->iq_xq, w->iq_xs, stream);
        }
        iqr::gemm(*w->iq, w->iq_xq, w->iq_xs, n_tok, y, n_out, stream, false, strata::kernels::kWindowMaxT);
        return;
    }
    if (w->iq->form.rotated) {
        if (!xq_ready) {
            const auto sm = w->iq->form.has_256_group() ? iqr::ActScaleMode::Group256 : iqr::ActScaleMode::Group128;
            iqr::had_quant_act_i8(x_f32, n_in, n_tok, (int) n_in, w->iq_xq, w->iq_xs, sm, stream);
        }
        iqr::gemm(*w->iq, w->iq_xq, w->iq_xs, n_tok, y, n_out, stream, false, strata::kernels::kWindowMaxT);
    } else {
        iqr::logits_i8(*w->iq, x_f32, n_in, n_tok, y, n_out, stream);
    }
}

bool verify_iqr_pair(const WeightRef* w0, const WeightRef* w1, const float* x_f32, float* y0, int64_t n_out0,
                     float* y1, int64_t n_out1, int64_t n_in, int n_tok, void* stream, bool xq_ready) {
    namespace iqr = strata::kernels::iqr;
    static const bool pair_on = [] {
        const char* v = strata::env_get("LFUSE_PAIR");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    if (!pair_on || !w0 || !w1 || !w0->iq || !w1->iq || w0->iq->cols != w1->iq->cols ||
        !w0->iq->form.same_act_contract(w1->iq->form) || !w0->iq_xq || !w0->iq_xs) {
        return false;
    }
    if (w0->iq->form.is_mix_v2()) {
        if (!xq_ready) {
            iqr::had_quant_act_v2_i8(x_f32, n_in, n_tok, (int) n_in, w0->iq->form.fwht_block, w0->iq->xform_smooth_inv,
                                     w0->iq->xform_sign, w0->iq_xq, w0->iq_xs, stream);
        }
    } else {
        if (!w0->iq->form.rotated) return false;
        const auto sm = w0->iq->form.has_256_group() ? iqr::ActScaleMode::Group256 : iqr::ActScaleMode::Group128;
        if (!xq_ready) {
            iqr::had_quant_act_i8(x_f32, n_in, n_tok, (int) n_in, w0->iq_xq, w0->iq_xs, sm, stream);
        }
    }
    if ((w0->iq->rows % 128) != 0 && (w1->iq->rows % 128) == 0) {
        iqr::gemm_pair_ex(*w1->iq, *w0->iq, w0->iq_xq, w0->iq_xs, n_tok, y1, n_out1, 0, y0, n_out0, 0, stream,
                          strata::kernels::kWindowMaxT);
    } else {
        iqr::gemm_pair_ex(*w0->iq, *w1->iq, w0->iq_xq, w0->iq_xs, n_tok, y0, n_out0, 0, y1, n_out1, 0, stream,
                          strata::kernels::kWindowMaxT);
    }
    return true;
}

}  // namespace

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
std::atomic<Verifier*> g_release_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
void release_active_verifier(std::FILE* f) {
    if (Verifier* v = g_release_verifier.load()) {
        if (f != nullptr) std::fprintf(f, "  verify window: releasing GPU waits (WINDOW_REDO)\n");
        v->release_gpu_waits();
    }
}
}  // namespace

void Verifier::diag(std::FILE* f) const {
    uint32_t at = 0, rang = 0, served = 0, fa = 0, fb = 0;
    win_.diag(at, rang, served, fa, fb);
    // outside a verify stage these are the last window's numbers (it finished), not the stalled work's (upstream
    // 9631c96)
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, at, rang, served, fa, fb);
}

void Verifier::taps_off() {
    if (tap_layers_.empty() && tap_req_.empty()) return;
    if (cs_) strata::gpu::stream_sync(cs_);
    tap_req_.clear();
    tap_layers_.clear();
    tap_next_attn_mix_ = false;
    std::fill(tap_slot_.begin(), tap_slot_.end(), -1);
    for (auto& e : exec_)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    for (auto& e : exec_res_)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    std::fill_n(exec_tw_, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    std::fill_n(exec_res_tw_, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    for (auto& v : segs_) {
        for (auto* e : v) strata::gpu::graph_destroy(e);
        v.clear();
    }
    for (auto& e : bypass_bank_.exec)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    for (auto& e : bypass_bank_.exec_res)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    std::fill_n(bypass_bank_.exec_tw, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    std::fill_n(bypass_bank_.exec_res_tw, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    for (auto& v : bypass_bank_.segs) {
        for (auto* e : v) strata::gpu::graph_destroy(e);
        v.clear();
    }
    for (auto& kv : exec_bm_)
        if (kv.second) strata::gpu::graph_destroy(kv.second);
    exec_bm_.clear();
    for (auto& e : tree_exec_)
        if (e.g) strata::gpu::graph_destroy(e.g);
    tree_exec_.clear();
}

void Verifier::qsa_sel_taps_off() {
    if (qsa_sel_layers_.empty() && qsa_sel_req_.empty()) return;
    if (cs_) strata::gpu::stream_sync(cs_);
    qsa_sel_req_.clear();
    qsa_sel_layers_.clear();
    std::fill(qsa_sel_slot_.begin(), qsa_sel_slot_.end(), -1);
    for (auto& e : exec_)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    for (auto& e : exec_res_)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    std::fill_n(exec_tw_, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    std::fill_n(exec_res_tw_, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    for (auto& v : segs_) {
        for (auto* e : v) strata::gpu::graph_destroy(e);
        v.clear();
    }
    for (auto& e : bypass_bank_.exec)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    for (auto& e : bypass_bank_.exec_res)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    std::fill_n(bypass_bank_.exec_tw, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    std::fill_n(bypass_bank_.exec_res_tw, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    for (auto& v : bypass_bank_.segs) {
        for (auto* e : v) strata::gpu::graph_destroy(e);
        v.clear();
    }
    for (auto& kv : exec_bm_)
        if (kv.second) strata::gpu::graph_destroy(kv.second);
    exec_bm_.clear();
    for (auto& e : tree_exec_)
        if (e.g) strata::gpu::graph_destroy(e.g);
    tree_exec_.clear();
}

Verifier::~Verifier() {
    const OnDevice on_device(device_);
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    Verifier* self_mut = this;
    g_release_verifier.compare_exchange_strong(self_mut, nullptr);
    if (cs_) strata::gpu::stream_sync(cs_);
    if (bypass_loaded_) select_loop_bypass(false);
    for (auto& e : exec_)
        if (e) strata::gpu::graph_destroy(e);
    for (auto& e : exec_res_)
        if (e) strata::gpu::graph_destroy(e);
    for (auto& v : segs_)
        for (auto* e : v) strata::gpu::graph_destroy(e);
    if (commit_exec_) strata::gpu::graph_destroy(commit_exec_);
    if (commit_def_exec_) strata::gpu::graph_destroy(commit_def_exec_);
    for (auto& e : bypass_bank_.exec)
        if (e) strata::gpu::graph_destroy(e);
    for (auto& e : bypass_bank_.exec_res)
        if (e) strata::gpu::graph_destroy(e);
    for (auto& v : bypass_bank_.segs)
        for (auto* e : v) strata::gpu::graph_destroy(e);
    if (bypass_bank_.commit_exec) strata::gpu::graph_destroy(bypass_bank_.commit_exec);
    for (auto& kv : exec_bm_)
        if (kv.second) strata::gpu::graph_destroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) strata::gpu::graph_destroy(kv.second);
    if (arena_b_) strata::gpu::free(arena_b_);
    if (h_commitb_) strata::gpu::free(h_commitb_);
    for (auto* m : {&save_bm_, &dcommit_bm_})
        for (auto& kv : *m)
            if (kv.second) strata::gpu::graph_destroy(kv.second);
    if (dc_arena_) strata::gpu::free(dc_arena_);
    if (h_commitd_) strata::gpu::free(h_commitd_);
    if (logit_bias_device_) strata::gpu::free(logit_bias_device_);
    if (logit_bias_alt_device_) strata::gpu::free(logit_bias_alt_device_);
    for (float* b : slot_bias_dev_)
        if (b != nullptr) strata::gpu::free(b);
    if (slot_hist_d_) strata::gpu::free(slot_hist_d_);
    if (slot_params_d_) strata::gpu::free(slot_params_d_);
    if (allowed_device_) strata::gpu::free(allowed_device_);
    if (rp_lambda_d_) strata::gpu::free(rp_lambda_d_);
    if (tree_mask_dev_) strata::gpu::free(tree_mask_dev_);
    if (tree_save_R_) strata::gpu::free(tree_save_R_);
    if (tree_save_tap_) strata::gpu::free(tree_save_tap_);
    for (float* p : tree_gdn_tmp_)
        if (p != nullptr) strata::gpu::free(p);
    for (float* p : tree_conv_tmp_)
        if (p != nullptr) strata::gpu::free(p);
    for (auto& e : tree_exec_)
        if (e.g) strata::gpu::graph_destroy(e.g);
    tree_exec_.clear();
    if (cs_ && cs_ != ext_stream_) strata::gpu::stream_destroy(cs_);   // set_stream: the stage's stream, shared
    kv_split_.free_all();
    if (ev_done_) strata::gpu::event_destroy(ev_done_);
    if (ev_commit_) strata::gpu::event_destroy(ev_commit_);
    if (ev_batch_) strata::gpu::event_destroy(ev_batch_);
    if (prof_pin_) strata::gpu::free(prof_pin_);
    for (strata::gpu::Stream s : df_side_)
        if (s) strata::gpu::stream_destroy(s);
    if (fetch_side_) strata::gpu::stream_destroy(fetch_side_);
    if (pf_cs_) strata::gpu::stream_destroy(pf_cs_);
    if (pf_ready_ev_) strata::gpu::event_destroy(pf_ready_ev_);
    if (pf_done_ev_) strata::gpu::event_destroy(pf_done_ev_);
    if (pf_arena_) strata::gpu::free(pf_arena_);
    if (commit_done_) strata::gpu::event_destroy(commit_done_);
    if (arena_) strata::gpu::free(arena_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_cand_, h_nf_, h_route_,
                     h_rw_, h_rpl_ids_, h_rpl_w_, h_cd_omega_};
    for (void* h : hosts)
        if (h) strata::gpu::free(h);
    if (h_ple_flag_) strata::gpu::free_signal_u32(h_ple_flag_);
}

namespace {
bool verify_eager_env() {
    static const bool on = [] {
        const char* e = strata::env_get("VERIFY_EAGER");
        return e != nullptr && std::strtol(e, nullptr, 10) != 0;
    }();
    return on;
}
}  // namespace

void Verifier::tune_device(const ModelGeometry& g, void* stream) {
    // When XESTRATA_VERIFY_EAGER=1 is set, avoid command-graph probes during startup (e.g. tight VRAM / i915 DG2
    // command-buffer host-OOM); kernels fall back to their default forms.
    const bool skip_graphs = verify_eager_env();
    // the GDN step's fastest form on this device for each window size
    if (!skip_graphs && g.ssm_v_heads > 0 && g.ssm_k_heads > 0) {
        try {
            strata::kernels::gdn_step_tune((int) g.ssm_conv_channels, (int) g.ssm_k_heads, (int) g.ssm_v_heads, stream,
                                           strata::kernels::gdn_state_bf16_for(g.ssm_state_size));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "xestrata verify: GDN step tuning failed (%s); keeping default kernel form\n", e.what());
        }
    }
    // and the PCIe share's fetch: the work-groups that fill this device's link
    try {
        strata::kernels::fetch_blobs_tune(stream);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata verify: PCIe fetch tuning failed (%s); keeping default work-group count\n", e.what());
    }
    // and the multi-row BF16 GEMV's form for the window's shapes: the router, the indexer's key and query, the PLE
    // block's key and value
    if (!skip_graphs) {
        for (const int64_t n_out : {(int64_t) g.n_expert, (int64_t) g.idx_key_dim, (int64_t) g.idx_q_heads * g.idx_key_dim,
                                    (int64_t) g.hc_dim(), (int64_t) g.n_embd}) {
            try {
                strata::kernels::bf16_gemv_fp32_mmvf_multi_tune(g.n_embd, n_out, stream);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "xestrata verify: BF16 GEMV tuning failed (%s); keeping default kernel forms\n",
                             e.what());
                break;
            }
        }
    }
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (le_ < g_->n_layers) return true;
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if (!constraint_upload(logit_bias_device_, bias.data(), bytes, bytes)) {
            err = "cannot upload logit_bias"; return false;
        }
    }
    logit_bias_host_ = bias;
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

bool Verifier::set_logit_bias_alt(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias_alt(bias, err)) return false;
    if (le_ < g_->n_layers) return true;
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias_alt vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_alt_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if (!constraint_upload(logit_bias_alt_device_, bias.data(), bytes, bytes)) {
            err = "cannot upload logit_bias_alt"; return false;
        }
    }
    logit_bias_alt_host_ = bias;
    sampling_.logit_bias_alt = bias.empty() ? nullptr : logit_bias_alt_device_;
    if (bias.empty()) {
        logit_bias_alt_mask_ = 0;
        sampling_.logit_bias_alt_mask = 0;
    }
    return true;
}

void Verifier::set_logit_bias_alt_mask(uint64_t mask) {
    if (next_) next_->set_logit_bias_alt_mask(mask);
    logit_bias_alt_mask_ = mask;
    sampling_.logit_bias_alt_mask = mask;
}

bool Verifier::set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_slot_logit_bias(slot, bias, err)) return false;
    if (le_ < g_->n_layers) return true;          // only the stage with the head draws the rows
    if (slot < 0 || slot >= (int) slot_bias_dev_.size()) return true;
    if (bias.empty()) {   // its array stays for the slot's next bias; only this row's pointer is cleared
        slot_sp_[(size_t) slot].logit_bias = nullptr;
        return true;
    }
    if (bias.size() != (size_t) n_vocab_) { err = "logit_bias vocabulary size mismatch"; return false; }
    const OnDevice on_device(device_);
    float*& dev = slot_bias_dev_[(size_t) slot];
    const size_t bytes = bias.size() * sizeof(float);
    if (dev == nullptr && !strata::gpu::alloc_device(&dev, bytes)) {
        err = "cannot allocate the slot's logit_bias";
        return false;
    }
    if (!strata::gpu::copy(dev, bias.data(), bytes)) {   // its own array: a request's bias is its row's alone
        err = "cannot upload the slot's logit_bias";
        return false;
    }
    slot_sp_[(size_t) slot].logit_bias = dev;
    return true;
}

bool Verifier::set_allowed(const uint32_t* rows, int T, std::string& err) {
    if (next_ && !next_->set_allowed(rows, T, err)) return false;
    if (le_ < g_->n_layers) return true;
    allowed_on_ = rows != nullptr;
    if (rows != nullptr) {
        // (the mask's rows: the window's, at least the 8 a window always had)
        const int cap_rows = std::max(max_t_, (int) strata::kernels::kVerifyNarrowT);
        if (T < 1 || T > cap_rows) { err = "grammar mask: window rows out of range"; return false; }
        const OnDevice on_device(device_);
        const size_t row = (size_t) ((n_vocab_ + 31) / 32) * sizeof(uint32_t);
        if (!constraint_upload(allowed_device_, rows, row * (size_t) cap_rows, row * (size_t) T)) {
            err = "cannot upload the grammar's token masks"; return false;
        }
    }
    sampling_.allowed = allowed_on_ ? allowed_device_ : nullptr;
    return true;
}

bool Verifier::set_route_prior(bool on, std::string& err) {
    if (next_ && !next_->set_route_prior(on, err)) return false;
    if (rp_lambda_d_ == nullptr || on == rp_on_) return true;
    const float v = on ? route_prior_cfg().lambda : 0.0f;
    const OnDevice on_device(device_);
    if (!strata::gpu::copy(rp_lambda_d_, &v, sizeof(float))) { err = "cannot set the route prior"; return false; }
    rp_on_ = on;
    return true;
}

void Verifier::select_loop_bypass(bool bypass) {
    if (bypass == bypass_loaded_) return;
    for (int t = 0; t <= strata::kernels::kWindowMaxT; ++t) {
        std::swap(exec_[t], bypass_bank_.exec[t]);
        std::swap(exec_res_[t], bypass_bank_.exec_res[t]);
        std::swap(exec_tw_[t], bypass_bank_.exec_tw[t]);
        std::swap(exec_res_tw_[t], bypass_bank_.exec_res_tw[t]);
        std::swap(segs_[t], bypass_bank_.segs[t]);
        std::swap(groups_[t], bypass_bank_.groups[t]);
    }
    std::swap(commit_exec_, bypass_bank_.commit_exec);
    bypass_loaded_ = bypass;
}

bool Verifier::set_loop_request(int passes, float cd_omega, bool cd_thinking, bool in_thinking, std::string& err) {
    if (!wait_commit(err)) return false;
    const auto& la = strata::kernels::flash_loop::adapter();
    const bool bypass = la.loaded() && passes == 1;
    if (bypass != bypass_loaded_) select_loop_bypass(bypass);
    loop_req_set_ = true;
    loop_cd_omega_ = cd_omega;
    loop_cd_thinking_ = cd_thinking;
    loop_cd_in_thinking_ = in_thinking;
    if (next_ != nullptr) return next_->set_loop_request(passes, cd_omega, cd_thinking, in_thinking, err);
    return true;
}

void Verifier::set_loop_cd_in_thinking(bool in_thinking) {
    loop_cd_in_thinking_ = in_thinking;
    if (next_ != nullptr) next_->set_loop_cd_in_thinking(in_thinking);
}

void Verifier::stage_loop_cd_omega(int T, const int32_t* tokens) {
    const auto& la = strata::kernels::flash_loop::adapter();
    if (!la.loaded() || bypass_loaded_ || h_cd_omega_ == nullptr) return;
    const float eff_omega = loop_req_set_ ? loop_cd_omega_ : la.cd_omega;
    const bool eff_thinking = loop_req_set_ ? loop_cd_thinking_ : la.cd_thinking;
    strata::kernels::flash_loop::cd_fill_omega(tokens, T, eff_omega, eff_thinking, la.think_start_id, la.think_end_id,
                                               loop_cd_in_thinking_, h_cd_omega_);
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    g_release_verifier.store(this);
    release_gpu_fn().store(&release_active_verifier);
    device_ = current_device();   // a layer split's stage on another GPU: init runs on it (OnDevice)
    rr_stats_ = route_resident_cfg().stats_on(device_);   // STRATA_ROUTE_RESIDENT: this GPU's counters, outside graph capture
    rp_stats_ = route_prior_cfg().stats_on(device_);
    if (route_prior_cfg().lambda > 0.0f && rp_lambda_d_ == nullptr) {   // the kernel reads lambda here (set_route_prior)
        if (!strata::gpu::alloc_device(&rp_lambda_d_, sizeof(float)) ||
            !strata::gpu::copy(rp_lambda_d_, &route_prior_cfg().lambda, sizeof(float))) {
            err = "cannot allocate the route prior's lambda"; return false;
        }
    }
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    // (the CPU experts take a wider window than cpu::MAXT tokens as jobs of at most MAXT)
    if (max_t < 2 || max_t > strata::kernels::kVerifyMaxT) {
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (mix_loader_ == nullptr && (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0)) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k < 1 || ss.k > 15 || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr && in_handoff_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr && out_handoff_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    // the DFlash2 drafter's taps (set_taps): this stage's share of the layers, below the last
    tap_layers_.clear();
    tap_slot_.assign((size_t) g.n_layers, -1);
    std::fill_n(exec_tw_, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    std::fill_n(exec_res_tw_, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    use_tw_ = false;
    qsa_below_bound_ = false;
    qsa_slm_bound_ = false;
    for (int l : tap_req_) {
        const int l_exec = tap_next_attn_mix_ ? (l + 1) : l;
        if (l >= 0 && l < g.n_layers - 1 && l_exec >= lb_ && l_exec < le_ && l_exec < g.n_layers) {
            tap_slot_[(size_t) l_exec] = (int) tap_layers_.size();
            tap_layers_.push_back(l);
        }
    }
    qsa_sel_layers_.clear();
    qsa_sel_slot_.assign((size_t) g.n_layers, -1);
    for (int l : qsa_sel_req_)
        if (l >= lb_ && l < le_ && is_qsa_layer(g, l)) {
            qsa_sel_slot_[(size_t) l] = (int) qsa_sel_layers_.size();
            qsa_sel_layers_.push_back(l);
        }
    const WeightRef* wo = wt.find("output.weight");
    if (wo != nullptr) {
        n_vocab_ = wo->ne1;
    } else if ((le_ < g.n_layers || (tp_degree_ > 1 && tp_rank_ > 0)) && mix_loader_ != nullptr &&
               mix_loader_->vocab_size() > 0) {
        n_vocab_ = mix_loader_->vocab_size();
    } else {
        err = "verify: output.weight is missing";
        return false;
    }

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) (g.n_gdn_layers() +
                                    strata::kernels::flash_loop::extra_gdn_slots(lb_, le_ < 0 ? g.n_layers : le_, g.qsa_interval));
    const uint64_t nQ = (uint64_t) (g.n_qsa_layers() +
                                    strata::kernels::flash_loop::extra_qsa_slots(lb_, le_ < 0 ? g.n_layers : le_, g.qsa_interval));
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * (uint64_t) g.hc_dim();
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);
    max_in_ = max_in;
    dyn_scratch_ = dynamic_mmvq_scratch_on();

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped((size_t) std::max(max_t, (int) strata::kernels::kVerifyNarrowT) *
                         strata::kernels::kNonfiniteBlocks * 4,
                     (void**) &h_nf_, (void**) &m_nf_) &&
              mapped((size_t) g.n_layers * T * K * 4, (void**) &h_route_, (void**) &m_route_);
    if (ok && strata::kernels::flash_loop::adapter().loaded()) {
        const size_t cd_cap = ((size_t) T + 3u) & ~3u;
        ok = mapped(cd_cap * 4, (void**) &h_cd_omega_, (void**) &m_cd_omega_);
        if (ok && h_cd_omega_ != nullptr) std::memset(h_cd_omega_, 0, cd_cap * 4);
    }
    if (ok && mix_loader_ != nullptr) {
        ok = strata::gpu::alloc_signal_u32(&h_ple_flag_, &m_ple_flag_);
        if (ok && h_ple_flag_ != nullptr) *(volatile uint32_t*) h_ple_flag_ = 0;
    }
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    if (mix_loader_ == nullptr) {   // the routed experts' window (moe_window.hpp)
        MoeWindowShape ws;
        ws.n_embd = g.n_embd;
        ws.n_expert = g.n_expert;
        ws.k = ss.k;
        ws.max_t = max_t;
        ws.has_helpers = has_helpers_;
        if (has_helpers_) {
            const auto max_plan = strata::kernels::flash_loop::schedule(g.n_layers, g.qsa_interval, lb_, le_);
            ws.max_rings = (int) std::max<size_t>(1, max_plan.size() * 2);
        }
        MoeWindowTier tier;
        tier.cache_base = hits.cache_base;
        tier.blob = hits.blob;
        tier.slot_off = hits.slot_off;
        tier.n_slots = hits.n_slots;
        win_.set_layer_range(lb_, le_);
        if (!win_.init(ws, tier, err)) return false;
    }
    {
        RouteTrace& rt = route_trace();
        if (!rt.error.empty()) { err = rt.error; return false; }
        rt_dump_ = rt.dump != nullptr;
        rt_replay_ = rt.replay;
        const size_t lk = (size_t) g.n_layers * (size_t) T * (size_t) K * 4;
        if ((rt_dump_ && !mapped(lk, (void**) &h_rw_, (void**) &m_rw_)) ||
            (rt_replay_ && (!mapped(lk, (void**) &h_rpl_ids_, (void**) &m_rpl_ids_) ||
                            !mapped(lk, (void**) &h_rpl_w_, (void**) &m_rpl_w_)))) {
            err = "verify: the route trace's staging allocation failed";
            return false;
        }
    }
    // ---- the device arena: the same sequence counted, then carved
    // APR: the rotated copy of the expert input (nat_xr_, T x N floats) only where a layer's gate/up is
    // Hadamard-folded; its one reader is that layer's had_gu branch of the expert input in pre()
    bool had_gu_any = false;
    {
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any = had_gu_any || lay.fmt[l].had_gu;
    }
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        if (strata::kernels::flash_loop::adapter().loaded()) {
            R_anchor_ = b.take<float>(T * HC * N);
            R_mprev_ = b.take<float>(T * HC * N);
            R_m0_ = b.take<float>(T * HC * N);
            ab_alpha_ = b.take<float>(T * HV);
            ab_beta_ = b.take<float>(T * HV);
            cd_omega_ = b.take<float>(((uint64_t) T + 3ull) & ~3ull);
        }
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        if (!dyn_scratch_) xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); y_dummy_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N);
        nat_xr_ = had_gu_any ? b.take<float>(T * N) : nullptr;
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        iqr_moe_xq_ = b.take<int8_t>(T * N);
        iqr_moe_xs_ = b.take<float>(T * ((N + 127) / 128));
        if (mix_loader_ != nullptr) {
            pre_dedup_n_ = b.take<uint32_t>(4);
            pre_dedup_entries_ = b.take<uint8_t>(T * K * 16);
        }
        head_logits_ = b.take<float>((tp_degree_ > 1 && tp_rank_ > 0) ? 16 : T * (uint64_t) n_vocab_);
        if (head_ != nullptr && head_->sketch() != nullptr) {
            head_cand_cap_ = head_->sketch_max_cand();
            head_cand_ = b.take<int32_t>((uint64_t) head_cand_cap_);
            head_cand_logits_ = b.take<float>(T * (uint64_t) head_cand_cap_);
            head_sketch_scratch_ = b.take<uint32_t>(strata::kernels::head_sketch_multi_scratch_u32(n_vocab_));
        }
        one_ = b.take<int32_t>(4);
        hist_snap_ = b.take<float>(T * HS);
        redo_hist_ = b.take<float>(HS);
        ple_key_ = b.take<float>(T * (uint64_t) g.hc_dim()); ple_val_ = b.take<float>(T * N);
        if (mix_loader_ != nullptr) {
            ple_qnorm_ = b.take<float>(T * (uint64_t) g.hc_dim());
            ple_gated_ = b.take<float>(T * (uint64_t) g.hc_dim());
        }
        tap_dev_ = tap_layers_.empty() ? nullptr : b.take<float>(T * tap_layers_.size() * N);
        qsa_sel_tap_ = qsa_sel_layers_.empty() ? nullptr : b.take<int32_t>(qsa_sel_layers_.size() * T * (uint64_t) cap_);
        if (gdn_defer_cfg() != 0 && nG > 0) {
            pend_h_ = b.take<float>(nG * T * C);
            pend_g_ = b.take<float>(nG * T * HV);
            pend_b_ = b.take<float>(nG * T * HV);
            pend_n_ = b.take<int32_t>(4);
        }
    };
    Bump count;
    carve(count);
    if (!strata::gpu::alloc_device(&arena_, count.used)) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    arena_bytes_ = count.used;
    strata::gpu::memset(arena_, 0, count.used);
    prof_on_ = strata::env_get("VERIFY_PROFILE") != nullptr;
    // The stamps are recorded in the window graph, so they need a clock a kernel reads: without one the profile is off
    // rather than the capture failing.  Level Zero native commands and profiling tags cannot be recorded in a graph.
    if (prof_on_ && !strata::kernels::gpu_stamp_available()) {
        std::fprintf(stderr, "xestrata verify: XESTRATA_VERIFY_PROFILE needs a device-scope clock (ext_oneapi_clock_device), "
                             "which this device does not have; the stage profile is off\n");
        prof_on_ = false;
    }
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (!strata::gpu::alloc_device((void**) &prof_, np * 8)) { prof_on_ = false; prof_ = nullptr; }
        else { strata::gpu::memset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    if (dyn_scratch_) {
        // Pre-size through narrow verify + suffix draft widths (<= 8 rows, ~55 KiB for xq_) so the first 6-token
        // suffix window does not resize the scratch and drop/re-capture all earlier window graphs mid-decode.
        if (!ensure_batch_scratch(std::min(max_t_, 8), err)) return false;
    }
    {
        const int32_t one = 1;
        if (!strata::gpu::copy(one_, &one, sizeof one)) { err = "verify: the arena could not be set"; return false; }
    }
    try {   // APR (prism.hadamard, hadamard.txt): the sign vectors on this device, before any graph is recorded
        had_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd);
        had_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
    } catch (const std::exception& e) {
        err = std::string("verify: ") + e.what();
        return false;
    }
    (void) TS;
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else cs_ = strata::gpu::stream_create();
    if (!cs_) {
        err = "verify: stream create failed";
        return false;
    }
    eager_graph_ = verify_eager_env() || tp_degree_ > 1;
    eager_fallback_logged_ = eager_graph_;
    try {   // before any graph is recorded
        tune_device(g, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify: ") + e.what();
        return false;
    }
    if (eager_graph_) {
        df_branch_ = false;
        res_branch_ = false;
        fetch_branch_ = false;
        std::fprintf(stderr, "xestrata verify: command graphs disabled (XESTRATA_VERIFY_EAGER=1); running windows eagerly\n");
    } else {   // the mixer's side branches (upstream 2e4ddf6e) where they pay on this device: measured once (the RTX 4070
        // +0.7%; the B70 lost 4%, its graphs' forks and joins cost more than the overlap gave).  STRATA_DF_BRANCH=0|1
        // fixes the choice.
        const char* v = strata::env_get("DF_BRANCH");
        for (int i = 0; i < 2; ++i)
            if (!df_side_[i]) df_side_[i] = strata::gpu::stream_create();
        // the window waits for the CPU inside its graph: no branch where that wait would hold up the launch itself.
        // Host-wait-free all-resident graphs (res_branch_, e.g. all-resident MIX2 with !ple_late) still measure and
        // adopt side branches whenever graph_branch_pays() wins.
        const bool no_branch = !strata::gpu::graph_branches_may_wait_for_host();
        bool branch_pays = false;
        if (df_side_[0] && df_side_[1]) {
            if (v != nullptr) branch_pays = std::strtol(v, nullptr, 10) != 0;
            else {
                try {
                    branch_pays = strata::kernels::graph_branch_pays(cs_, df_side_[0], df_side_[1]);
                } catch (const std::exception&) {
                    branch_pays = false;   // a device that cannot record such a graph keeps one queue
                }
            }
        }
        res_branch_ = branch_pays;
        df_branch_ = !no_branch && branch_pays;
        // the PCIe share's fetch on a side branch of the window graph, beside the VRAM hits (post()): the fetch waits
        // on the link, the hits on the GPU, so side by side the hits' time hides under the fetch.  Where the graph's
        // branches pay (df_branch_) unless STRATA_FETCH_BRANCH=0|1 fixes it.
        if (!fetch_side_) fetch_side_ = strata::gpu::stream_create();
        const char* fv = strata::env_get("FETCH_BRANCH");
        fetch_branch_ = fetch_side_ != nullptr && !no_branch &&
                        (fv != nullptr ? std::strtol(fv, nullptr, 10) != 0 : df_branch_);
        if (no_branch && (v != nullptr || fv != nullptr))
            std::fprintf(stderr, "xestrata verify: no host-waiting graph branches on this device: its graph launch "
                                 "would wait behind the window's wait for the CPU (host-wait-free resident branches "
                                 "remain enabled)\n");
    }
    // Decide XESTRATA_GDN_DEFER: explicit 0/1 overrides; unset measures 1-layer GDN step+commit (T=8, keep=4) on this
    // device so deferred commit turns off where extra pending-kernel register pressure slows it down.
    gdn_defer_pays_ = false;
    const int gd_cfg = gdn_defer_cfg();
    if (gd_cfg == 1) {
        gdn_defer_pays_ = pend_n_ != nullptr;
    } else if (gd_cfg < 0 && pend_n_ != nullptr && nG > 0 && max_t_ >= 2) {
        const bool gdn_bf16 = ss_->gdn_state_bf16;
        const uint64_t state_floats = strata::kernels::gdn_recurrent_slots(
            (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, gdn_bf16);
        const uint64_t conv_floats = (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
        const uint64_t gdn_floats = state_floats + conv_floats;
        float* d_state = nullptr;
        float* d_norm = nullptr;
        if (strata::gpu::alloc_device(&d_state, (size_t) gdn_floats * sizeof(float)) &&
            strata::gpu::alloc_device(&d_norm, (size_t) g.ssm_state_size * sizeof(float))) {
            try {
                const int bm_t = std::min(max_t_, 8);
                const int bm_keep = std::max(1, bm_t / 2);
                std::vector<int32_t> h_c((size_t) (2 + max_t_), 0);
                h_c[0] = bm_keep;
                h_c[1] = 0;
                const int32_t h_pn[4] = {bm_keep, 0, 0, 0};
                (void) strata::gpu::memset_async(d_state, 0, (size_t) gdn_floats * sizeof(float), cs_);
                (void) strata::gpu::memset_async(d_norm, 0, (size_t) g.ssm_state_size * sizeof(float), cs_);
                (void) strata::gpu::memset_async(h_L_, 0, (size_t) max_t_ * (size_t) C * sizeof(float), cs_);
                (void) strata::gpu::memset_async(qkv_L_, 0, (size_t) max_t_ * (size_t) C * sizeof(float), cs_);
                (void) strata::gpu::memset_async(gate_L_, 0, (size_t) max_t_ * (size_t) HV * sizeof(float), cs_);
                (void) strata::gpu::memset_async(beta_L_, 0, (size_t) max_t_ * (size_t) HV * sizeof(float), cs_);
                (void) strata::gpu::memset_async(z_, 0, (size_t) max_t_ * (size_t) ZV * sizeof(float), cs_);
                (void) strata::gpu::memset_async(pend_h_, 0, (size_t) max_t_ * (size_t) C * sizeof(float), cs_);
                (void) strata::gpu::memset_async(pend_g_, 0, (size_t) max_t_ * (size_t) HV * sizeof(float), cs_);
                (void) strata::gpu::memset_async(pend_b_, 0, (size_t) max_t_ * (size_t) HV * sizeof(float), cs_);
                (void) strata::gpu::copy_async(commit_, h_c.data(), h_c.size() * sizeof(int32_t), cs_);
                (void) strata::gpu::copy_async(pend_n_, h_pn, sizeof(h_pn), cs_);
                (void) strata::gpu::stream_sync(cs_);

                constexpr int kInner = 8;
                constexpr int kWarm = 2;
                constexpr int kReps = 5;
                const int64_t c_stride = (int64_t) max_t_ * (int64_t) C;
                const int64_t hv_stride = (int64_t) max_t_ * (int64_t) HV;
                auto run_split = [&] {
                    for (int i = 0; i < kInner; ++i) {
                        strata::kernels::gdn_step_norm_multi(d_state, h_L_, (int) C, gate_L_, beta_L_, z_, d_norm,
                                                             1e-6f, y_, (int) g.ssm_k_heads, (int) HV, bm_t,
                                                             nullptr, cs_, 0, nullptr, nullptr, nullptr, gdn_bf16);
                        (void) strata::kernels::gdn_commit_layers(
                            d_state, (int64_t) gdn_floats, (int64_t) state_floats, qkv_L_, c_stride,
                            h_L_, c_stride, gate_L_, beta_L_, hv_stride, (int) C,
                            (int) g.ssm_k_heads, (int) HV, max_t_, 1, commit_, cs_, gdn_bf16);
                    }
                };
                auto run_defer = [&] {
                    const strata::kernels::GdnPending pd{pend_h_, pend_g_, pend_b_, pend_n_, 1};
                    for (int i = 0; i < kInner; ++i) {
                        strata::kernels::gdn_step_norm_pending(d_state, h_L_, (int) C, gate_L_, beta_L_, z_, d_norm,
                                                               1e-6f, y_, (int) g.ssm_k_heads, (int) HV, bm_t,
                                                               nullptr, cs_, 0, nullptr, pd, nullptr, gdn_bf16);
                        strata::kernels::gdn_commit_layers_deferred(
                            d_state, (int64_t) gdn_floats, (int64_t) state_floats, qkv_L_, c_stride,
                            h_L_, gate_L_, beta_L_, (int) C, (int) g.ssm_k_heads, (int) HV, max_t_, 1, commit_,
                            pend_h_, pend_g_, pend_b_, pend_n_, cs_);
                    }
                };
                auto time_arm = [&](auto&& fn) -> double {
                    for (int w = 0; w < kWarm; ++w) {
                        fn();
                        (void) strata::gpu::stream_sync(cs_);
                    }
                    double best = 1e30;
                    for (int r = 0; r < kReps; ++r) {
                        const auto t0 = Clock::now();
                        fn();
                        if (!strata::gpu::stream_sync(cs_)) return -1.0;
                        const double us = ms_since(t0) * 1000.0 / (double) kInner;
                        if (us < best) best = us;
                    }
                    return best;
                };
                const double split_us = time_arm(run_split);
                const double defer_us = time_arm(run_defer);
                const int32_t h_zero[4] = {0, 0, 0, 0};
                (void) strata::gpu::copy_async(pend_n_, h_zero, sizeof(h_zero), cs_);
                (void) strata::gpu::stream_sync(cs_);
                if (split_us > 0.0 && defer_us > 0.0) {
                    gdn_defer_pays_ = defer_us <= split_us * 0.99;
                    std::fprintf(stderr,
                                 "xestrata verify: XESTRATA_GDN_DEFER (1-layer T=%d keep=%d): split %.1f us, deferred "
                                 "%.1f us -> %s (XESTRATA_GDN_DEFER=0/1 picks one)\n",
                                 bm_t, bm_keep, split_us, defer_us, gdn_defer_pays_ ? "deferred" : "split");
                }
            } catch (const std::exception&) {
                gdn_defer_pays_ = false;
            }
        }
        strata::gpu::free(d_state);
        strata::gpu::free(d_norm);
    }
    if (!strata::gpu::event_create(&commit_done_)) {
        err = "verify: event create failed";
        return false;
    }
    {
        if (win_.segmented())
            std::fprintf(stderr, "xestrata verify: the GPU's running kernels do not see the host's writes: each window "
                                 "runs as segments the host launches (slower)\n");
    }
    // E-6: a layer whose routed experts are all resident is planned on the device (XESTRATA_VERIFY_DEVICE_PLAN=1: on;
    // exact, but neutral on RIBPC 1-2 GPUs, and the window graph keeps the choice, so auto (the default) is off and the
    // switch is the A/B's other side)
    {
        // (not with set_always_publish: the device table may lag the host's while windows are in flight;
        // not with has_helpers_: non-resident rings must always be answered by the host so helper-ready is raised)
        device_plan_ = !always_publish_ && !has_helpers_ &&
                       strata::core::pick_from_env("VERIFY_DEVICE_PLAN") == strata::core::Pick::On;
    }
    if (mix_loader_ != nullptr) {
        if (!mix_loader_->reserve_moe_scratch(max_t, (int) ss.k, err)) return false;
        // Do not latch res_graph_ = false at startup when MIX helper is initially ON (v5 §3.2.2 V4M05);
        // decode_mapped_for_t(T) is checked dynamically per window so HELPER off restores resident/tree graphs.
        res_graph_ = tp_degree_ <= 1 && !always_publish_ && MoeWindow::resident_graph_on();
        device_plan_ = false;
    } else {
        res_graph_ = tp_degree_ <= 1 && !always_publish_ && hits.h_res != nullptr && hits.d_res != nullptr &&
                     MoeWindow::resident_graph_on();
        if (!win_.device_plans()) { device_plan_ = false; res_graph_ = false; }
        // a latent pack keeps the host plan: the plan's activation-row rewrite reads the doorbell's mapped ids, which
        // the resident / device-plan graphs do not write (their speed is a later measurement)
        if (win_.latent()) { device_plan_ = false; res_graph_ = false; }
    }
    std::fprintf(stderr, "xestrata verify: window up to %d tokens, %.1f MiB of device buffers\n", max_t,
                 (double) count.used / 1048576.0);
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
bool Verifier::record_window(int T, strata::gpu::Stream cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_state_slots =
        gdn_recurrent_slots((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, ss.gdn_state_bf16);
    const uint64_t gdn_floats = gdn_state_slots + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * g.hc_dim();
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    const auto& la = strata::kernels::flash_loop::adapter();
    const bool loop_on = la.loaded() && !bypass_loaded_;
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    const bool eager_host = eager_pool_ != nullptr;
    const bool tp_active = tp_degree_ > 1;
    const bool eager_mode =
        eager_graph_ || eager_host || tp_active || (mix_loader_ != nullptr && !mix_loader_->decode_mapped_for_t(T));
    const int G = (split_ && T >= 2 && !batch_rec_ && !eager_mode && !tp_active) ? 2 : 1;   // a batch window is one group
    // STRATA_DF_BRANCH: mixer work that reads only the layer's input on a side branch of the graph.  fork(i): side i
    // after everything on cs so far; join(i): cs after everything on side i - a branch never races with what came
    // before its fork or after its join.  Not in a split or batch window, nor under the profiler (its stamps are on cs).
    const bool br = df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !eager_mode && !loop_on &&
                    !tp_active && mix_loader_ == nullptr;
    auto fork = [&](int i) { return strata::gpu::stream_fork(cs, df_side_[i]); };
    auto join = [&](int i) { return strata::gpu::stream_join(cs, df_side_[i]); };
    // see Verifier::commit; not in a pipelined window (always_publish_), which a misprediction rolls back
    const bool self_commit = !tp_active && T == 1 && !batch_rec_ && !always_publish_ && one_token_self_commit();
    static const bool dec_batch = [] { const char* v = strata::env_get("DEC_BATCH"); return v == nullptr || std::strtol(v, nullptr, 10) != 0; }();
    auto stamp = [&](int64_t l, int i, int grp) { if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs); };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    bool gate_later_[2] = {false, false};   // the group's shared rows still to be scaled by the combine (pre -> post)
    // XeStrata-890M (XESTRATA_SH_BRANCH, default on with side branches): the shared expert's GEMVs on side branch 0
    // beside the routed experts (upstream's SH_STREAM), joined before the combine reads its rows; identical kernels and
    // bits.  XESTRATA_SH_BRANCH=0 disables; =1 forces it where a side stream is safe.
    static const int sh_branch_cfg = [] {
        const char* v = strata::env_get("SH_BRANCH");
        if (v == nullptr) return -1;
        return std::strtol(v, nullptr, 10) != 0 ? 1 : 0;
    }();
    static const bool sh_early_on = [] {
        const char* e = strata::env_get("SH_EARLY");
        return e == nullptr || std::strtol(e, nullptr, 10) != 0;
    }();
    bool sh_side_[2] = {false, false};      // the group's shared expert runs on side branch 0 (pre -> post)
    bool iqr_pre_ready_[2] = {false, false};
    bool iqr_pre_rot_[2] = {false, false};
    bool iqr_pre_g256_[2] = {false, false};
    bool iqr_pre_v2_[2] = {false, false};
    int iqr_pre_fwht_[2] = {0, 0};
    uint64_t iqr_pre_xform_[2] = {0, 0};
    int pre_dedup_kcap_[2] = {0, 0};
    if (!batch_rec_) groups_[T] = G;
    const int64_t nQall = g.n_qsa_layers();
    // a batch window: row t is slot t, whose state lives in its own session (upstream PR #559)
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };

    // XeStrata-890M (XESTRATA_WINDOW_GLUE_FUSE, default on): launches that run once a window on its serial chain are
    // merged, with the same bytes: the window's inputs come from the mapped staging in one copy launch, and the greedy
    // pick writes the rows' non-finite flags from its own pass over the logits (the tail, below).
    // XESTRATA_WINDOW_GLUE_FUSE=0: a launch each, as before.
    static const bool window_glue = [] {
        const char* v = strata::env_get("WINDOW_GLUE_FUSE");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    // ---- the window's inputs, from mapped staging
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);
    // The window's PLE rows: read from the table by the host after the launch, while the GPU runs layer 0, and
    // copied in at layer 1 after the GPU's wait for served_flag() >= 1 (upstream a36be1db reads them at layer 0's
    // ring): the reads no longer hold the window's launch back (0.35 ms a window on the RTX 4070; ~0.25 ms hidden
    // on resident B70 windows too, where the host raises served_flag() right after gather_batch).  Not where a
    // branched graph cannot wait for the host (HIP), a batch window, eager mode, or a stage that starts after layer 0.
    const uint32_t* ple_flag_dev = (mix_loader_ != nullptr) ? m_ple_flag_ : win_.served_flag();
    const bool ple_late = !tp_active && ple_on && !batch_rec_ && !eager_mode && ple_flag_dev != nullptr &&
                          tree_cur_ == nullptr && lb_ == 0 &&
                          (!recording_res_ || strata::gpu::graph_branches_may_wait_for_host());
    const int64_t HB = Verifier::handoff_floats(g);
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows (batch_launch)
    if (tp_phase_ == TpWinPhase::Full || tp_phase_ == TpWinPhase::InitInputs) {
    if (window_glue) {
        const strata::kernels::MappedCopy in[4] = {{tok_, m_tok_, T}, {step_, m_step_, (int64_t) T * kStepCount},
                                                   {pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ)},
                                                   {ple_, m_ple_, (int64_t) T * N}};
        try {
            strata::kernels::copy_from_mapped_multi(in, ple_on && !ple_late ? 4 : 3, cs);
        } catch (const std::exception& e) { err = std::string("verify inputs: ") + e.what(); return false; }
    } else {
        copy_i32_from_mapped(tok_, m_tok_, T, cs);
        copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, cs);
        copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), cs);
        if (ple_on && !ple_late) copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
    }
    if (loop_on && cd_omega_ != nullptr && m_cd_omega_ != nullptr)
        copy_from_mapped(cd_omega_, m_cd_omega_, (int64_t) (((size_t) T + 3u) & ~3u), cs);
    // Below the QSA exactness bound (pos + 1 <= idx_top_k + idx_block - 1 = 2051), every row selects all cells
    // 0 .. pos regardless of block scores: fill sel_ once per window and share it across every QSA layer.
    if (qsa_below_bound_) qsa_fill_exact_sel(step_, T, cap_, sel_, cs);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage / set_handoffs)
    if (lb_ > 0) {
        if (in_handoff_ != nullptr && in_handoff_->initialized()) {
            const auto& sp = in_handoff_->spec();
            decode_handoff_unpack(in_handoff_->d_in(), hrow0, T, sp.row_stride_bytes,
                                  sp.codec == HandoffCodec::Bf16, R_, bo_, inj2_, N, (int) HC, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                const float* hin = hand_in_ + (size_t) (hrow0 + t) * HB;
                copy_from_mapped(Rt(t), hin, HC * N, cs);
                copy_from_mapped(bo_ + (size_t) t * N, hin + HC * N, N, cs);
                copy_from_mapped(inj2_ + (size_t) t * HC, hin + HC * N + N, HC, cs);
            }
        }
    } else if (!tp_active || tp_rank_ == 0) {
        if (!embed_rows(wt, g, tok_, 0, T, emb_, cs, err)) {
            err = "verify: " + err;
            return false;
        }
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }
    if (tp_phase_ == TpWinPhase::InitInputs) return true;
    }

    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }

    // execution schedule (0..n_layers-1 when the loop adapter is off or bypassed; expands the core passes when on)
    const auto loop_plan = strata::kernels::flash_loop::schedule(g.n_layers, g.qsa_interval, lb_, le_, bypass_loaded_);

    // ---------------------------------------------------------------- pre(sidx, group): up to the ring
    auto pre = [&](size_t sidx, int grp) -> bool {
        const strata::kernels::flash_loop::Step& stp = loop_plan[sidx];
        const int64_t l = stp.layer;
        const int pass = stp.pass;
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        stamp(l, 0, grp);
        // the core's anchor / previous-pass checkpoints and the pass's entry & mixer, before this step's read
        if (stp.save_anchor_before)
            strata::gpu::copy_async(R_anchor_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * 4, cs);
        if (stp.run_workspace_entry)
            strata::kernels::flash_loop::workspace_entry(R_anchor_ + (size_t) tb * HC * N,
                                                         R_mprev_ + (size_t) tb * HC * N, Rt(tb), pass - 1, n, cs);
        if (stp.run_cross_pass_mixer)
            strata::kernels::flash_loop::cross_pass_mixer(Rt(tb), R_mprev_ + (size_t) tb * HC * N, Rt(tb), pass - 1,
                                                          stp.core_step, n, cs);
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = loop_on ? (stp.pending_before && sidx > 0 && !cvec().covers(loop_plan[sidx - 1].layer))
                               : (l > 0 && !cvec().covers(l - 1));
        if (tp_pending_override_ >= 0) pending = (tp_pending_override_ != 0);
        const bool run_ple_block = (tp_phase_ == TpWinPhase::Full || tp_phase_ == TpWinPhase::Layer1Ple);
        if (run_ple_block && l == 1 && pass == 0 && ple_on) {
            if (ple_late && grp == 0) {
                if (!strata::gpu::stream_wait_u32_ge(ple_flag_dev, 1, cs))
                    wait_flag_ge(ple_flag_dev, 1, cs);   // the host answered ring 1 after the late PLE rows
                copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes((int) N));
            // the window's residual writes in one launch (each row its own R, block output and injection)
            if (dec_batch) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            // The key and value projections depend only on each row's n-gram embedding: the group's rows go through
            // the multi-row forms of the same kernels, the weights read once, each row's arithmetic the single-row
            // call's (upstream d92c9feb).  The history-dependent rest stays row by row.  STRATA_PLE_BATCH=0: row by row.
            static const bool ple_batch = [] {
                const char* v = strata::env_get("PLE_BATCH");
                return v == nullptr || std::strtol(v, nullptr, 10) != 0;
            }();
            PleWeights pw = ss.ple.w;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool batched = (ple_batch || tree_cur_ != nullptr) && n > 1 && (pw.key_bf16 != nullptr || nkey);
            const int64_t HD_PLE = g.hc_dim();
            if (batched) {
                try {
                    if (pw.key_q8 != nullptr && (N % 128) == 0) {
                        q8_rows_gemv_fp32_multi(ple_ + tb * N, N, pw.key_q8, ple_key_ + (size_t) tb * HD_PLE,
                                                HD_PLE, N, HD_PLE, n, cs);
                    } else if (pw.key_bf16 != nullptr) {
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * HD_PLE,
                                                  HD_PLE, N, HD_PLE, n, cs);
                    } else {
                        quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, Q81Rule::Decode, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * HD_PLE,
                                    (int) N, (int) HD_PLE, n, cs);
                    }
                    if (pw.value_q8 != nullptr && (N % 128) == 0)
                        q8_rows_gemv_fp32_multi(ple_ + tb * N, N, pw.value_q8, ple_val_ + tb * N, N, N, N, n, cs);
                    else
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // with the batched projections and the native post-ops, the rows' post-ops in one pass that also writes
            // the commit's history snapshots: native_ple_postops_batch's arithmetic is the rows' calls with the history
            // advanced after each (upstream 2e4ddf6e's STRATA_DF_PLE).  Scratch: the group's expert rows (the
            // window's parts and hits, combined by now) and lo_ (the next read rewrites it).  STRATA_DF_PLE=0: row by row.
            static const bool df_ple = [] {
                const char* e = strata::env_get("DF_PLE");
                return e == nullptr || std::strtol(e, nullptr, 10) != 0;
            }();
            const bool tree_ple_pass =
                tree_cur_ != nullptr && batched && !batch_rec_ &&
                (mix_loader_ == nullptr || (ple_qnorm_ != nullptr && ple_gated_ != nullptr));
            const bool ple_pass =
                !tree_ple_pass && df_ple && batched && dec_batch && !batch_rec_ &&
                (mix_loader_ == nullptr || (ple_qnorm_ != nullptr && ple_gated_ != nullptr));
            if (tree_ple_pass) {
                try {
                    if (!dec_batch) {
                        for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                    }
                    float* qn_scr = (mix_loader_ == nullptr) ? win_.parts(tb) : (ple_qnorm_ + (size_t) tb * HD_PLE);
                    float* gt_scr = (mix_loader_ == nullptr) ? win_.hit_out(tb) : (ple_gated_ + (size_t) tb * HD_PLE);
                    native_ple_postops_tree_snap(ple_key_ + (size_t) tb * HD_PLE, Rt(tb), ple_val_ + tb * N,
                                                 ss.ple.hist, ss.ple.w, qn_scr, gt_scr,
                                                 lo_ + (size_t) tb * g.hc_lr, n, tree_cur_->parent,
                                                 hist_snap_ + (size_t) tb * HS, cs, (int) N);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (tree): ") + e.what();
                    return false;
                }
            } else if (ple_pass) {
                try {
                    float* qn_scr = (mix_loader_ == nullptr) ? win_.parts(tb) : (ple_qnorm_ + (size_t) tb * HD_PLE);
                    float* gt_scr = (mix_loader_ == nullptr) ? win_.hit_out(tb) : (ple_gated_ + (size_t) tb * HD_PLE);
                    native_ple_postops_batch_snap(ple_key_ + (size_t) tb * HD_PLE, Rt(tb), ple_val_ + tb * N,
                                                  ss.ple.hist, ss.ple.w, qn_scr, gt_scr,
                                                  lo_ + (size_t) tb * g.hc_lr, n,
                                                  hist_snap_ + (size_t) tb * HS, cs, (int) N);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
            }
            for (int t = tb; t < te && !ple_pass && !tree_ple_pass; ++t) {
                if (batched) {
                    pw.pre_key = ple_key_ + (size_t) t * HD_PLE;
                    pw.pre_value = ple_val_ + t * N;
                }
                if (!dec_batch) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs, (int) N);
                    ple_history_advance(hist, normalized, cs, (int) N);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
            if (tp_phase_ == TpWinPhase::Layer1Ple) return true;
        }
        if (tp_phase_ == TpWinPhase::Layer1Ple) return true;
        // (in reads of at most kFusedGrMaxT rows: a wider window's rows in two, each row's arithmetic its own)
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            for (int c0 = tb; c0 < te; c0 += kFusedGrMaxT) {
            const int c1 = std::min(te, c0 + kFusedGrMaxT);
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = c0; t < c1; ++t) {
                FusedGrArgs& a = fa[t - c0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                if (wd[half]->hc_q8 != nullptr && wu[half]->hc_q8 != nullptr) {   // STRATA_HC_Q8
                    a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                    a.hc_fmt = static_cast<HcQuantFmt>(wd[half]->hc_q8_fmt);
                    // the first half's mixed as q8_1 too, for the GDN / QSA projections (no quantize launch);
                    // MIX2 quantizes directly from FP32 mixed, so skip writing unused q8_1 blocks there.
                    if (half == 0 && mix_loader_ == nullptr && wd[half]->hc_q8_fmt == 0 && wu[half]->hc_q8_fmt == 0 &&
                        fused_gr_q8_fuse())
                        a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                }
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                a.n_embd = (int) N; a.hc_lr = (int) g.hc_lr;
            }
            fused_gr_read_multi(fa, c1 - c0, xn_ + (size_t) c0 * HC * N, cs, (prof_on_ && grp == 0) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
            }
        };
        float* xm = mixed_ + tb * N;
        if (tp_phase_ == TpWinPhase::Full || tp_phase_ == TpWinPhase::LayerAttn) {
        gr_read_group(0, pending, inj2_, inj_);
        // the read wrote mixed's q8_1 into xq_ itself (STRATA_HC_Q8's 32-column up)
        const bool mixed_q8 = mix_loader_ == nullptr && wd[0]->hc_q8 != nullptr && wu[0]->hc_q8 != nullptr &&
                              wd[0]->hc_q8_fmt == 0 && wu[0]->hc_q8_fmt == 0 && fused_gr_q8_fuse();
        stamp(l, 1, grp);
        if (tap_next_attn_mix_ && !tap_layers_.empty() && !batch_rec_ && l < (int64_t) tap_slot_.size() &&
            tap_slot_[(size_t) l] >= 0 && strata::kernels::flash_loop::tap_pass(stp, la, bypass_loaded_)) {
            const int64_t nt = (int64_t) tap_layers_.size();
            float* dst = tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N;
            strata::kernels::df2_tap_rows(xm, dst, nt * N, N, 1, n, cs);
        }
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = loop_on ? stp.gdn_slot : gdn_idx[(size_t) l];
                const bool has_gdn_l = loop_on && la.has_gdn_lora(pass, l);
                const bool has_ab_l = loop_on && (la.has_lora(pass, l, strata::kernels::flash_loop::Target::GdnA) ||
                                                  la.has_lora(pass, l, strata::kernels::flash_loop::Target::GdnB));
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + gdn_state_slots;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                if (!mixed_q8 && (!wqkv->iq || !wg->iq)) quantize_q8_1(xm, xq_, (int) N, n, Q81Rule::Decode, cs);
                if (br) {   // a/b and z beside q/k/v and the conv: they read only this layer's input (xm, xq_)
                    if (!fork(0)) { err = std::string("verify branch: ") + strata::gpu::last_error(); return false; }
                    if (wa->bf16_q8 != nullptr && wb->bf16_q8 != nullptr)
                        gdn_ab_multi(xm, (const uint8_t*) wa->bf16_q8, (const uint8_t*) wb->bf16_q8,
                                     (const float*) wdt->data, (const float*) wsa->data, gate + (size_t) tb * HV,
                                     beta + (size_t) tb * HV, (int) N, (int) HV, n, df_side_[0]);
                    else
                        gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                     (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                     (int) HV, n, df_side_[0]);
                    if (!fork(1)) { err = std::string("verify branch: ") + strata::gpu::last_error(); return false; }
                    native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n,
                                df_side_[1]);
                }
                bool qkv_z_paired = false;
                if (wqkv->iq) {
                    if (!br && wg->iq) {
                        qkv_z_paired = verify_iqr_pair(wqkv, wg, xm, qkv + (size_t) tb * C, C,
                                                       z_ + (size_t) tb * ZV, ZV, N, n, cs, false);
                    }
                    if (!qkv_z_paired) verify_iqr_proj(wqkv, xm, qkv + (size_t) tb * C, N, C, n, cs, false);
                } else {
                    if (!br && !wg->iq) {
                        qkv_z_paired = native_mmvq_pair2(wqkv->native_type, wqkv->native_data, wg->native_type,
                                                         wg->native_data, xq_, qkv + (size_t) tb * C, z_ + (size_t) tb * ZV,
                                                         (int) N, (int) C, n, cs, (int) ZV);
                    }
                    if (!qkv_z_paired)
                        native_mmvq(wqkv->native_type, wqkv->native_data, xq_, qkv + (size_t) tb * C, (int) N, (int) C,
                                    n, cs);
                }
                if (has_gdn_l)
                    strata::kernels::flash_loop::lora_add(xm, (int) N, qkv + (size_t) tb * C, (int) C, pass, l,
                                                          strata::kernels::flash_loop::Target::GdnQkv, n, cs);
                stamp(l, 2, grp);
                bool ab_done = false;
                if (tree_cur_ != nullptr) {
                    // Tree GDN conv runs in the topological parent loop below once gate/beta/z are ready.
                } else if (batch_rec_) {   // each slot's rows from its own conv history (--batch-mtp: a slot's rows are contiguous)
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        const float* cx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats + gdn_state_slots;
                        gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data, hb + (size_t) first * C,
                                          (int) C, (int) (2 * HK), EPS, t - first, cs, 0);
                    }
                } else if (!br && !has_ab_l && n == 1 && tb == 0 && self_commit &&
                           (wa->bf16_q8 == nullptr || wb->bf16_q8 == nullptr)) {
                    gdn_conv_l2_and_ab_t1(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, xm,
                                          (const uint16_t*) wa->data, (const uint16_t*) wb->data,
                                          (const float*) wdt->data, (const float*) wsa->data, gate, beta, (int) N,
                                          (int) HV, cs);
                    ab_done = true;
                } else if (!br && !has_ab_l && !self_commit && n >= 1 && n <= kVerifyNarrowT) {
                    if (wa->bf16_q8 != nullptr && wb->bf16_q8 != nullptr && (N % 32) == 0) {
                        gdn_conv_l2_and_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS,
                                                 n, tb, xm, (const uint8_t*) wa->bf16_q8, (const uint8_t*) wb->bf16_q8,
                                                 (const float*) wdt->data, (const float*) wsa->data,
                                                 gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                                                 cs);
                    } else {
                        gdn_conv_l2_and_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS,
                                                 n, tb, xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data,
                                                 (const float*) wdt->data, (const float*) wsa->data,
                                                 gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                                                 cs);
                    }
                    ab_done = true;
                } else
                // a one-token window keeps its token: it advances the conv history and the state itself (commit)
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                  self_commit);
                stamp(l, 3, grp);
                if (br) {   // gate, beta and z, before the recurrence reads them
                    if (!join(0) || !join(1)) { err = std::string("verify branch: ") + strata::gpu::last_error(); return false; }
                } else {
                    if (has_ab_l) {   // alpha/beta LoRA before the gates' nonlinearities
                        bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wa->data, ab_alpha_ + (size_t) tb * HV,
                                                  HV, N, HV, n, cs);
                        bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wb->data, ab_beta_ + (size_t) tb * HV,
                                                  HV, N, HV, n, cs);
                        strata::kernels::flash_loop::lora_add(xm, (int) N, ab_alpha_ + (size_t) tb * HV, (int) HV,
                                                              pass, l, strata::kernels::flash_loop::Target::GdnA, n, cs);
                        strata::kernels::flash_loop::lora_add(xm, (int) N, ab_beta_ + (size_t) tb * HV, (int) HV,
                                                              pass, l, strata::kernels::flash_loop::Target::GdnB, n, cs);
                        strata::kernels::loop_gdn_ab_gates(ab_alpha_ + (size_t) tb * HV, ab_beta_ + (size_t) tb * HV,
                                                           (const float*) wdt->data, (const float*) wsa->data,
                                                           gate + (size_t) tb * HV, beta + (size_t) tb * HV, n,
                                                           (int) HV, cs);
                    } else if (!ab_done && wa->bf16_q8 != nullptr && wb->bf16_q8 != nullptr) {
                        gdn_ab_multi(xm, (const uint8_t*) wa->bf16_q8, (const uint8_t*) wb->bf16_q8,
                                     (const float*) wdt->data, (const float*) wsa->data, gate + (size_t) tb * HV,
                                     beta + (size_t) tb * HV, (int) N, (int) HV, n, cs);
                    } else if (!ab_done)
                        gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                     (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                     (int) HV, n, cs);
                    stamp(l, 4, grp);
                    if (!qkv_z_paired) {
                        if (wg->iq) {
                            const bool xq_ok = wqkv->iq && (wqkv->iq->form.is_mix_v2() || wqkv->iq->form.rotated) &&
                                               wqkv->iq->form.same_act_contract(wg->iq->form) &&
                                               wqkv->iq_xq == wg->iq_xq && wqkv->iq_xs == wg->iq_xs;
                            verify_iqr_proj(wg, xm, z_ + (size_t) tb * ZV, N, ZV, n, cs, xq_ok);
                        } else {
                            native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV,
                                        n, cs);
                        }
                    }
                    if (has_gdn_l)
                        strata::kernels::flash_loop::lora_add(xm, (int) N, z_ + (size_t) tb * ZV, (int) ZV, pass, l,
                                                              strata::kernels::flash_loop::Target::GdnZ, n, cs);
                    stamp(l, 5, grp);
                }
                // the output norm also writes ssm_out's q8_1 input (the same bytes, a launch fewer; upstream
                // 22abb92d, 0a22c467 for the batch's rows).  STRATA_QFUSE=0: a quantize launch of its own.
                static const bool qfuse = [] {
                    const char* e = strata::env_get("QFUSE");
                    return e == nullptr || std::strtol(e, nullptr, 10) != 0;
                }();
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                bool gdn_hq_fused = false;
                if (tree_cur_ != nullptr) {
                    const strata::spec::SpecTree& tr = *tree_cur_;
                    const size_t q8_row = (size_t) (ZV / 32) * 36;
                    GdnStepHadQuantV2 hq_tree{};
                    if (qfuse && te <= strata::kernels::kVerifyNarrowT && wout->iq != nullptr &&
                        wout->iq->form.is_mix_v2() && wout->iq_xq != nullptr && wout->iq_xs != nullptr &&
                        (wout->iq->form.fwht_block == 0 || wout->iq->form.fwht_block == 128)) {
                        hq_tree.smooth_inv = wout->iq->xform_smooth_inv;
                        hq_tree.sign_u8 = wout->iq->xform_sign;
                        hq_tree.fwht_block = wout->iq->form.fwht_block;
                        hq_tree.write_y = has_gdn_l;
                        gdn_hq_fused = true;
                    }
                    // Zero-copy chain replay: group contiguous parent->child chains into one read-only
                    // gdn_conv_l2_multi + gdn_step_norm_multi launch and snapshot only branch points that have
                    // external children (bitwise identical to per-node copy_async replay).
                    int child_cnt[strata::spec::SpecTree::kMaxNodes] = {};
                    for (int i = 1; i < te; ++i) {
                        const int p = tr.parent[i];
                        if (p >= 0 && p < te) ++child_cnt[p];
                    }
                    for (int i0 = 0; i0 < te;) {
                        int len = 1;
                        while (i0 + len < te && tr.parent[i0 + len] == i0 + len - 1) ++len;
                        float* src_s = i0 == 0 ? state : tree_gdn_tmp_[(size_t) tr.parent[i0]];
                        const float* src_c = i0 == 0 ? conv : tree_conv_tmp_[(size_t) tr.parent[i0]];
                        GdnRowCopies conv_snaps{}, st_snaps{};
                        for (int k = 0; k < len; ++k) {
                            const int u = i0 + k;
                            const bool need = (k + 1 < len) ? (child_cnt[u] > 1) : (child_cnt[u] > 0);
                            if (need) {
                                conv_snaps.p[k] = tree_conv_tmp_[(size_t) u];
                                st_snaps.p[k] = tree_gdn_tmp_[(size_t) u];
                                conv_snaps.n = st_snaps.n = k + 1;
                            }
                        }
                        GdnStepHadQuantV2 hq_sub = hq_tree;
                        if (gdn_hq_fused) {
                            hq_sub.xq = wout->iq_xq + (size_t) i0 * ZV;
                            hq_sub.xs = wout->iq_xs + (size_t) i0 * HV;
                        }
                        gdn_conv_l2_multi(src_c, qkv + (size_t) i0 * C, (const float*) wc->data,
                                          hb + (size_t) i0 * C, (int) C, (int) (2 * HK), EPS, len, cs, 0, false,
                                          conv_snaps.n > 0 ? &conv_snaps : nullptr);
                        gdn_step_norm_multi(
                            src_s, hb + (size_t) i0 * C, (int) C, gate + (size_t) i0 * HV,
                            beta + (size_t) i0 * HV, z_ + (size_t) i0 * ZV, (const float*) wnm->data, EPS,
                            y_ + (size_t) i0 * ZV, (int) HK, (int) HV, len, nullptr, cs, 0,
                            (!wout->iq && qfuse) ? (void*) (reinterpret_cast<uint8_t*>(xq_) + (size_t) i0 * q8_row)
                                                 : nullptr,
                            st_snaps.n > 0 ? &st_snaps : nullptr, gdn_hq_fused ? &hq_sub : nullptr,
                            ss.gdn_state_bf16);
                        i0 += len;
                    }
                } else if (batch_rec_) {   // each slot's recurrence over its own rows, from its own state
                    GdnGroups gg;
                    for (int t = tb; t < te; ++t) {
                        if (t == tb || brow_[t] != brow_[t - 1]) {
                            SessionState& sx = slot_ss(t);
                            gg.state[gg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                            gg.first[gg.n] = t;
                            gg.ntok[gg.n] = 0;
                            gg.y_q8_1[gg.n] = qfuse ? reinterpret_cast<uint8_t*>(xq_) + (size_t) (t - tb) * (ZV / 32) * 36
                                                    : nullptr;
                            ++gg.n;
                        }
                        ++gg.ntok[gg.n - 1];
                    }
                    for (int i = 0; i < gg.n; ++i) {
                        const int first = gg.first[i];
                        gdn_step_norm_multi(gg.state[i], hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV, (int) HK,
                                            (int) HV, gg.ntok[i], nullptr, cs, 0, gg.y_q8_1[i], nullptr, nullptr,
                                            slot_ss(first).gdn_state_bf16);
                    }
                } else {
                    GdnStepHadQuantV2 hq_gdn{};
                    if (qfuse && wout->iq != nullptr && wout->iq->form.is_mix_v2() && wout->iq_xq != nullptr &&
                        wout->iq_xs != nullptr &&
                        (wout->iq->form.fwht_block == 0 || wout->iq->form.fwht_block == 128)) {
                        hq_gdn.smooth_inv = wout->iq->xform_smooth_inv;
                        hq_gdn.sign_u8 = wout->iq->xform_sign;
                        hq_gdn.xq = wout->iq_xq;
                        hq_gdn.xs = wout->iq_xs;
                        hq_gdn.fwht_block = wout->iq->form.fwht_block;
                        hq_gdn.write_y = has_gdn_l;
                        gdn_hq_fused = true;
                    }
                    if (defer_ok() && !self_commit) {   // the previous window's kept rows first (set_gdn_defer)
                        const GdnPending pd{pend_h_ + (size_t) gi * MT * C, pend_g_ + (size_t) gi * MT * HV,
                                            pend_b_ + (size_t) gi * MT * HV, pend_n_, 1};
                        gdn_step_norm_pending(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_,
                                              (int) HK, (int) HV, te, self_commit ? one_ : nullptr, cs, tb,
                                              (!wout->iq && qfuse) ? (void*) xq_ : nullptr, pd,
                                              gdn_hq_fused ? &hq_gdn : nullptr, ss.gdn_state_bf16);
                    } else {
                        gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_,
                                            (int) HK, (int) HV, te, self_commit ? one_ : nullptr, cs, tb,
                                            (!wout->iq && qfuse) ? (void*) xq_ : nullptr, nullptr,
                                            gdn_hq_fused ? &hq_gdn : nullptr, ss.gdn_state_bf16);
                    }
                }
                stamp(l, 6, grp);
                if (wout->iq) {
                    verify_iqr_proj(wout, y_ + (size_t) tb * ZV, bo_ + tb * N, ZV, N, n, cs, gdn_hq_fused);
                } else {
                    if (!qfuse) quantize_q8_1(y_ + (size_t) tb * ZV, xq_, (int) ZV, n, Q81Rule::Decode, cs);
                    native_mmvq(wout->native_type, wout->native_data, xq_, bo_ + tb * N, (int) ZV, (int) N, n, cs);
                }
                if (has_gdn_l)
                    strata::kernels::flash_loop::lora_add(y_ + (size_t) tb * ZV, (int) ZV, bo_ + tb * N, (int) N, pass,
                                                          l, strata::kernels::flash_loop::Target::GdnOut, n, cs);
            } else {
                // ======================= QSA =======================
                const int64_t qi = loop_on ? stp.qsa_slot : qsa_idx[(size_t) l];
                const bool has_qsa_l = loop_on && (la.has_lora(pass, l, strata::kernels::flash_loop::Target::QsaQ) ||
                                                   la.has_lora(pass, l, strata::kernels::flash_loop::Target::QsaK) ||
                                                   la.has_lora(pass, l, strata::kernels::flash_loop::Target::QsaV) ||
                                                   la.has_lora(pass, l, strata::kernels::flash_loop::Target::QsaO));
                const QsaState& st = ss.qsa_states[qi];
                const bool tp_skip_idx = tp_active && tp_rank_ > 0;
                const WeightRef *wik = tp_skip_idx ? nullptr : need(v, "indexer.k_proj.weight", err),
                                *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                *wiq = tp_skip_idx ? nullptr : need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = tp_skip_idx ? nullptr : need(v, "indexer.q_norm.weight", err),
                                *wikn = tp_skip_idx ? nullptr : need(v, "indexer.k_norm.weight", err);
                if (!wq || !wk || !wv || !wo || !wqn || !wkn) return false;
                if (!tp_skip_idx && (!wik || !wiq || !wiqn || !wikn)) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        strata::gpu::Stream on) {
                    if (native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, on);
                        return;
                    }
                    native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, on);
                    native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, on);
                };
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    norm_rope_on(data, norm, rows, cols, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (STRATA_DEC_BATCH=0: token by token)
                // a Q4_0 K/V takes the batched rows too: they rotate the query as the per-token path does (upstream
                // 2e4ddf6e's STRATA_DF_QB_Q4; =0: Q4_0 token by token)
                static const bool qb_q4 = [] {
                    const char* e = strata::env_get("DF_QB_Q4");
                    return e == nullptr || std::strtol(e, nullptr, 10) != 0;
                }();
                const bool qb = dec_batch && (!st.kv_q4 || qb_q4);
                // XeStrata-890M: the gate and the q8_1 image of the gated rows as the tail of the attention's merge
                // launch (qsa_decode_attn_gate_q8_batch: two launches a QSA layer less; the same bytes in xq_), where
                // nothing sits between the three: no rotated/i4r K/V (its transform back runs on attn_), no IQR wo,
                // no QSA LoRA, no split GPU+CPU KV decode, and no stage stamps.  XESTRATA_QSA_MERGE_FUSE=0: separate.
                static const bool merge_fuse = [] {
                    const char* e = strata::env_get("QSA_MERGE_FUSE");
                    return e == nullptr || std::strtol(e, nullptr, 10) != 0;
                }();
                const bool split_kv_now = eager_kv_split_ && st.kv_mode == 2 && st.host.present() && qsa_kv_vram() > 0;
                const bool merge_gq = merge_fuse && qb && !st.kv_rot && !st.kv_hybrid && st.kv_i4r == 0 &&
                                      wo->iq == nullptr && !has_qsa_l && !prof_on_ && !batch_rec_ && !split_kv_now;
                if (!mixed_q8 && (!wk->iq || !wv->iq || !wq->iq)) quantize_q8_1(xm, xq_, (int) N, n, Q81Rule::Decode, cs);
                // the query side on branches (upstream 2e4ddf6e): q with its split, norm, RoPE and rotation on side 0, the
                // indexer query on side 1, beside the K/V side; side 1 joins before the block scores, side 0 before
                // attention (xq_ and mixed_ are not rewritten before then)
                const bool qbr = br && qb;
                // XeStrata-890M (XESTRATA_QSA_SKIP_IDENTITY, default on): while the window's last row selects every
                // cell of the cache (n_kv <= width), every row's top-k is the identity and reads no score, so the
                // indexer's query GEMV (and qsa_block_scores_rows) return immediately.
                static const bool sel_skip = [] {
                    const char* e = strata::env_get("QSA_SKIP_IDENTITY");
                    return e == nullptr || std::strtol(e, nullptr, 10) != 0;
                }();
                const int32_t* sel_last = step_ + (ptrdiff_t) (te - 1) * kStepCount;
                const int32_t* sel_all_a = sel_skip && qb && !batch_rec_ ? sel_last + kStepNKv : nullptr;
                const int32_t* sel_all_b = sel_all_a != nullptr ? sel_last + kStepWidth : nullptr;
                // q out of the q|gate rows, normed and rotated: one launch where the fused kernel applies, else the
                // split copy and norm_rope (the batched rows only)
                auto q_split_norm_rope = [&](strata::gpu::Stream on) -> bool {
                    if (native_norm_rope_usable((int) HD, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                 qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos_ + tb * NH, on);
                        return true;
                    }
                    if (!strata::gpu::copy2d_async(qcur_ + tb * NH * HD, (size_t) HD * 4, qfull_ + tb * NH * 2 * HD,
                                                   (size_t) HD * 2 * 4, (size_t) HD * 4, (size_t) (n * NH), on)) {
                        err = std::string("verify: the q/gate split failed: ") + strata::gpu::last_error();
                        return false;
                    }
                    norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, on);
                    return true;
                };
                if (qbr) {
                    if (!fork(0)) { err = std::string("verify branch: ") + strata::gpu::last_error(); return false; }
                    native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                (int) (NH * 2 * HD), n, df_side_[0]);
                    if (!q_split_norm_rope(df_side_[0])) return false;
                    if (st.kv_i4r != 0) fwht_i4r(qcur_ + tb * NH * HD, (int64_t) n * NH, (int) HD, false, df_side_[0]);
                    else if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);
                    if (!qsa_below_bound_) {
                        if (!fork(1)) { err = std::string("verify branch: ") + strata::gpu::last_error(); return false; }
                        if (wiq->bf16_q8 != nullptr && (N % 128) == 0)
                            q8_rows_gemv_fp32_multi(mixed_ + tb * N, N, (const uint8_t*) wiq->bf16_q8,
                                                    qidx_ + tb * IQ * ID, IQ * ID, N, IQ * ID, n, df_side_[1],
                                                    sel_all_a, sel_all_b);
                        else
                            bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data,
                                                      qidx_ + tb * IQ * ID, IQ * ID, N, IQ * ID, n, df_side_[1],
                                                      sel_all_a, sel_all_b);
                        norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ,
                                     df_side_[1]);
                    }
                }
                bool wiq_done = tp_skip_idx;
                bool wk_xq_ready = false;
                const bool want_wk_hq = n >= 1 && n <= kVerifyNarrowT && !qbr && wk->iq != nullptr &&
                                        wk->iq->form.is_mix_v2() && wk->iq_xq != nullptr && wk->iq_xs != nullptr;
                if (tp_skip_idx) {
                    // TP peers reuse Rank-0 broadcast sel_ and do not hold indexer weights (B13).
                } else if (qb) {
                    bool wik_done = false;
                    if (n == 1 && !qbr && !qsa_below_bound_ && wiq != nullptr && wiq->data != nullptr &&
                        wiq->bf16_q8 == nullptr && wik != nullptr && wik->data != nullptr && wik->bf16_q8 == nullptr) {
                        if (want_wk_hq &&
                            bf16_gemv_fp32_mmvf_t1_hadquant_v2(
                                xm, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, N, IQ * ID,
                                (const uint16_t*) wik->data, idx_raw + tb * ID, ID, wk->iq->form.fwht_block,
                                wk->iq->xform_smooth_inv, wk->iq->xform_sign, wk->iq_xq, wk->iq_xs, cs)) {
                            wiq_done = true;
                            wik_done = true;
                            wk_xq_ready = true;
                        } else {
                            wiq_done = bf16_gemv_fp32_mmvf_multi_aux(
                                mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID, N,
                                IQ * ID, n, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, cs, ID);
                            wik_done = wiq_done;
                        }
                    } else if (want_wk_hq && wik != nullptr &&
                               ((wik->bf16_q8 != nullptr && (N % 128) == 0 &&
                                 q8_rows_gemv_fp32_multi_hadquant_v2(
                                     xm, N, (const uint8_t*) wik->bf16_q8, idx_raw + tb * ID, ID, N, ID, n, nullptr,
                                     nullptr, 0, wk->iq->form.fwht_block, wk->iq->xform_smooth_inv, wk->iq->xform_sign,
                                     wk->iq_xq, wk->iq_xs, cs)) ||
                                (wik->data != nullptr && wik->bf16_q8 == nullptr &&
                                 bf16_gemv_fp32_mmvf_multi_hadquant_v2(
                                     xm, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, nullptr,
                                     nullptr, 0, 0, wk->iq->form.fwht_block, wk->iq->xform_smooth_inv,
                                     wk->iq->xform_sign, wk->iq_xq, wk->iq_xs, cs)))) {
                        wik_done = true;
                        wk_xq_ready = true;
                    }
                    if (!wik_done) {
                        if (wik->bf16_q8 != nullptr && (N % 128) == 0)
                            q8_rows_gemv_fp32_multi(mixed_ + tb * N, N, (const uint8_t*) wik->bf16_q8, idx_raw + tb * ID,
                                                    ID, N, ID, n, cs);
                        else
                            bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID,
                                                      ID, N, ID, n, cs);
                    }
                } else for (int t = tb; t < te; ++t)
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, cs);
                stamp(l, 7, grp);
                // K and V in one launch where the pair's layout applies (including heterogeneous quant pairs)
                const strata::kernels::iqr::Form* kv_iqr_form = nullptr;
                const int8_t* kv_iqr_xq_ptr = nullptr;
                const float* kv_iqr_xs_ptr = nullptr;
                if (wk->iq || wv->iq) {
                    if (verify_iqr_pair(wk, wv, xm, kcur_ + tb * NKV * HD, NKV * HD, vcur_ + tb * NKV * HD, NKV * HD,
                                        N, n, cs, wk_xq_ready)) {
                        kv_iqr_form = &wk->iq->form;
                        kv_iqr_xq_ptr = wk->iq_xq;
                        kv_iqr_xs_ptr = wk->iq_xs;
                    } else {
                        if (wk->iq) {
                            verify_iqr_proj(wk, xm, kcur_ + tb * NKV * HD, N, NKV * HD, n, cs, wk_xq_ready);
                            if (wk->iq->form.is_mix_v2() || wk->iq->form.rotated) {
                                kv_iqr_form = &wk->iq->form;
                                kv_iqr_xq_ptr = wk->iq_xq;
                                kv_iqr_xs_ptr = wk->iq_xs;
                            }
                        } else {
                            native_mmvq(wk->native_type, wk->native_data, xq_, kcur_ + tb * NKV * HD, (int) N,
                                        (int) (NKV * HD), n, cs);
                        }
                        if (wv->iq) {
                            const bool reuse_k = kv_iqr_form != nullptr &&
                                                 kv_iqr_form->same_act_contract(wv->iq->form) &&
                                                 wv->iq_xq == kv_iqr_xq_ptr && wv->iq_xs == kv_iqr_xs_ptr;
                            verify_iqr_proj(wv, xm, vcur_ + tb * NKV * HD, N, NKV * HD, n, cs, reuse_k);
                            if (wv->iq->form.is_mix_v2() || wv->iq->form.rotated) {
                                kv_iqr_form = &wv->iq->form;
                                kv_iqr_xq_ptr = wv->iq_xq;
                                kv_iqr_xs_ptr = wv->iq_xs;
                            }
                        } else {
                            native_mmvq(wv->native_type, wv->native_data, xq_, vcur_ + tb * NKV * HD, (int) N,
                                        (int) (NKV * HD), n, cs);
                        }
                    }
                } else if (!native_mmvq_pair2(wk->native_type, wk->native_data, wv->native_type, wv->native_data, xq_,
                                              kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n, cs)) {
                    native_mmvq(wk->native_type, wk->native_data, xq_, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n, cs);
                    native_mmvq(wv->native_type, wv->native_data, xq_, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n, cs);
                }
                if (has_qsa_l) {
                    strata::kernels::flash_loop::lora_add(xm, (int) N, kcur_ + tb * NKV * HD, (int) (NKV * HD), pass, l,
                                                          strata::kernels::flash_loop::Target::QsaK, n, cs);
                    strata::kernels::flash_loop::lora_add(xm, (int) N, vcur_ + tb * NKV * HD, (int) (NKV * HD), pass, l,
                                                          strata::kernels::flash_loop::Target::QsaV, n, cs);
                }
                const bool kv_steps = dec_batch && !batch_rec_;
                bool kv_prep_appended = false;
                if (qb && kv_steps && st.kv_i4r != 0 && st.k_sink == nullptr &&
                    native_norm_rope_usable((int) HD, (int) s.n_rot)) {
                    kv_prep_appended = qsa_kv_prep_append_i4r(
                        kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD, (const float*) wkn->data, EPS, rope_scaling(),
                        pos_k + tb * NKV, st.k_i4r, st.v_i4r, st.kv_i4r, st.page_table,
                        step_ + (ptrdiff_t) tb * kStepCount, (int) kStepCount, n, s, &st.host,
                        (!tp_skip_idx && grp == 0) ? (tail_snap_ + (size_t) qi * TS) : nullptr,
                        (!tp_skip_idx && grp == 0) ? st.idx_tail : nullptr, (!tp_skip_idx && grp == 0) ? TS : 0, cs);
                }
                if (!kv_prep_appended) {
                    if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                    else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                    if (st.kv_i4r != 0) {
                        fwht_i4r_pair(kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD, (int64_t) n * NKV, (int) HD, false, cs);
                    } else if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                        fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                        fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                        fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    }
                    stamp(l, 8, grp);
                    if (batch_rec_) {   // every slot's indexer tail before its first row, restored by its commit
                        for (int t = tb; t < te; ++t)
                            if (t == tb || brow_[t] != brow_[t - 1])
                                copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                                 slot_ss(t).qsa_states[qi].idx_tail, TS, cs);
                    } else if (grp == 0 && !tp_skip_idx) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, cs);
                    // the window's cells in one launch per pool (a batch's rows each have their own K/V: one per row)
                    if (kv_steps) {
                        const int32_t* step_b = step_ + (ptrdiff_t) tb * kStepCount;
                        const float* kc_b = kcur_ + tb * NKV * HD;
                        const float* vc_b = vcur_ + tb * NKV * HD;
                        if (st.kv_i4r != 0)
                            kv_append_i4r_steps(st.k_i4r, st.v_i4r, st.kv_i4r, st.page_table, step_b, (int) kStepCount, n,
                                                kc_b, vc_b, s, cs, &st.host, st.k_sink, st.v_sink);
                        else if (st.kv_hybrid) {   // K8V4: the used pool for both halves (layer.cpp)
                            const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                            const bool mirror = st.host.present();   // streamed: the host copy too
                            kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b,
                                               (int) kStepCount, kc_b, kc_b, (int) (NKV * HD), n, s, cs,
                                               mirror ? &hk : nullptr);
                            kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, (int) kStepCount, n, vc_b, vc_b,
                                               s, cs, mirror ? &hv : nullptr);
                        } else if (st.kv_q4)
                            kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, (int) kStepCount, n, kc_b, vc_b, s,
                                               cs, &st.host);
                        else if (st.kv_int8)
                            kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b,
                                               (int) kStepCount, kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                        else
                            for (int t = tb; t < te; ++t)
                                kv_append_step(st.k_pool, st.v_pool, st.page_table, step_ + (ptrdiff_t) t * kStepCount,
                                               kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                    } else
                    for (int t = tb; t < te; ++t) {
                        const QsaState& st = slot_ss(t).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                        const int32_t* step_t = step_ + (size_t) t * kStepCount;
                        if (st.kv_i4r != 0)
                            kv_append_i4r_step(st.k_i4r, st.v_i4r, st.kv_i4r, st.page_table, step_t, kcur_ + t * NKV * HD,
                                               vcur_ + t * NKV * HD, s, cs, &st.host, st.k_sink, st.v_sink);
                        else if (st.kv_hybrid) {   // K8V4: the used pool for both halves (layer.cpp)
                            const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                            const bool mirror = st.host.present();   // streamed: the host copy too
                            kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                              kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, mirror ? &hk : nullptr);
                            kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur_ + t * NKV * HD,
                                              vcur_ + t * NKV * HD, s, cs, mirror ? &hv : nullptr);
                        } else if (st.kv_q4)
                            kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                              vcur_ + t * NKV * HD, s, cs, &st.host);
                        else if (st.kv_int8)
                            kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                              kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                        else
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur_ + t * NKV * HD,
                                           vcur_ + t * NKV * HD, s, cs, &st.host);
                    }
                } else {
                    stamp(l, 8, grp);
                }
                if (tp_skip_idx) {
                    // Indexer append runs on Rank 0 only under TP (B13).
                } else if (kv_steps) {
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                           st.idx_pooled_q8, st.idx_pooled_q8_s, st.idx_dead_q8, st.idx_dead_q8_s};
                    native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + (ptrdiff_t) tb * kStepCount + kStepPos,
                                                    (int) kStepCount, n, 0, (const float*) wikn->data, EPS, ib, s,
                                                    st.max_cells, rope_scaling(), cs);
                    if (st.twindex != nullptr && st.twindex_layer >= 0)
                        st.twindex->compress_steps(st.twindex_layer, step_ + (ptrdiff_t) tb * kStepCount + kStepPos,
                                                   (int) kStepCount, n, st.max_cells, cs);
                } else
                for (int t = tb; t < te; ++t) {
                    const QsaState& sx = slot_ss(t).qsa_states[qi];
                    const QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos,
                           sx.idx_pooled_q8, sx.idx_pooled_q8_s, sx.idx_dead_q8, sx.idx_dead_q8_s};
                    native_qsa_indexer_append(idx_raw + t * ID, step_ + (size_t) t * kStepCount + kStepPos, 0,
                                              (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                              rope_scaling(), cs);
                    if (sx.twindex != nullptr && sx.twindex_layer >= 0)
                        sx.twindex->compress_steps(sx.twindex_layer, step_ + (size_t) t * kStepCount + kStepPos, 0, 1,
                                                   sx.max_cells, cs);
                }
                stamp(l, 9, grp);
                if (!qbr) {
                    if (wq->iq) {
                        const bool reuse_kv = kv_iqr_form != nullptr &&
                                              kv_iqr_form->same_act_contract(wq->iq->form) &&
                                              wq->iq_xq == kv_iqr_xq_ptr && wq->iq_xs == kv_iqr_xs_ptr;
                        verify_iqr_proj(wq, xm, qfull_ + tb * NH * 2 * HD, N, NH * 2 * HD, n, cs, reuse_kv);
                    } else {
                        native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                    (int) (NH * 2 * HD), n, cs);
                    }
                }
                if (has_qsa_l)
                    strata::kernels::flash_loop::lora_add(xm, (int) N, qfull_ + tb * NH * 2 * HD, (int) (NH * 2 * HD),
                                                          pass, l, strata::kernels::flash_loop::Target::QsaQ, n, cs);
                if (qbr) {
                    // the query side runs on the branches
                } else if (qb) {
                    if (!qsa_below_bound_ && !tp_skip_idx && !wiq_done) {
                        if (wiq->bf16_q8 != nullptr && (N % 128) == 0)
                            q8_rows_gemv_fp32_multi(mixed_ + tb * N, N, (const uint8_t*) wiq->bf16_q8,
                                                    qidx_ + tb * IQ * ID, IQ * ID, N, IQ * ID, n, cs, sel_all_a,
                                                    sel_all_b);
                        else
                            bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data,
                                                      qidx_ + tb * IQ * ID, IQ * ID, N, IQ * ID, n, cs, sel_all_a,
                                                      sel_all_b);
                    }
                    bool q_prep_done = false;
                    const bool do_idx_q = !qsa_below_bound_ && !tp_skip_idx;
                    if (st.kv_i4r != 0 && native_norm_rope_usable((int) HD, (int) s.n_rot) &&
                        (!do_idx_q || native_norm_rope_usable((int) ID, (int) s.n_rot))) {
                        q_prep_done = qsa_q_prep_i4r(
                            qfull_ + tb * NH * 2 * HD, (const float*) wqn->data, qcur_ + tb * NH * HD, pos_ + tb * NH,
                            (int) (n * NH), do_idx_q ? (qidx_ + tb * IQ * ID) : nullptr,
                            do_idx_q ? (const float*) wiqn->data : nullptr,
                            do_idx_q ? (pos_i + tb * IQ) : nullptr, do_idx_q ? (int) (n * IQ) : 0,
                            (int) HD, (int) ID, (int) s.n_rot, EPS, rope_scaling(), cs);
                    }
                    if (!q_prep_done) {
                        if (!q_split_norm_rope(cs)) return false;
                        if (st.kv_i4r != 0) fwht_i4r(qcur_ + tb * NH * HD, (int64_t) n * NH, (int) HD, false, cs);
                        else if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, cs);
                        if (do_idx_q) {
                            norm_rope(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ);
                        }
                    }
                } else {
                for (int t = tb; t < te; ++t) {
                    float* qc = qcur_ + t * NH * HD;
                    if (!strata::gpu::copy2d_async(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4, (size_t) HD * 4, (size_t) NH, cs)) {
                        err = std::string("verify: the q/gate split failed: ") + strata::gpu::last_error();
                        return false;
                    }
                    norm_rope(qc, wqn, (int) NH, (int) HD, pos_ + t * NH);
                    if (st.kv_i4r != 0) fwht_i4r(qc, NH, (int) HD, false, cs);
                    else if (st.kv_rot) fwht256_inplace_cuda(qc, NH, cs);   // <Hq, Hk> = <q, k>
                }
                if (!qsa_below_bound_ && !tp_skip_idx) {
                    for (int t = tb; t < te; ++t) {
                        float* qx = qidx_ + t * IQ * ID;
                        bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), cs);
                        norm_rope(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH);
                    }
                }
                }
                stamp(l, 10, grp);
                if (batch_rec_) {   // each row selects and attends over its own slot's K/V
                    const int nrows = te - tb;
                    bool same = nrows > 1;
                    for (int t = tb; same && t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        same = sx.kv_mode != 1 && sx.twindex == nullptr &&  // a streamed/twindex slot runs per row
                               qsa_kv_format(sx) == qsa_kv_format(slot_ss(tb).qsa_states[qi]);
                    }
                    // every slot's rows in one launch (upstream 7a9245b6c); auto times the scores' two forms.  A
                    // launch takes kQsaRowsMax rows: a wider window's rows go in launches of that many
                    const core::Pick ar = core::pick_from_env("BATCH_ATTN_ROWS");
                    const bool one = same &&
                                     (ar == core::Pick::On ||
                                      (ar == core::Pick::Auto &&
                                       qsa_rows_pays(std::min(nrows, kQsaRowsMax), max_blocks_, s, cs)));
                    if (one)
                    for (int c0 = tb; c0 < te; c0 += kQsaRowsMax) {
                        const int c1 = std::min(te, c0 + kQsaRowsMax), cn = c1 - c0;
                        QsaScoreRows sr;
                        QsaAttnPoolsRows pr;
                        sr.n = pr.n = cn;
                        for (int t = c0; t < c1; ++t) {
                            const QsaState& sx = slot_ss(t).qsa_states[qi];
                            sr.pooled[t - c0] = sx.idx_pooled;
                            sr.dead[t - c0] = sx.idx_dead;
                            pr.p[t - c0] = qsa_attn_pools(sx);
                        }
                        if (!qsa_below_bound_) {
                            qsa_block_scores_rows(sr, qidx_ + (size_t) c0 * IQ * ID, step_ + (size_t) c0 * kStepCount,
                                                  cn, max_blocks_, s, scores_ + (size_t) c0 * max_blocks_, cs);
                            qsa_block_topk(scores_ + (size_t) c0 * max_blocks_, step_ + (size_t) c0 * kStepCount, cn,
                                           max_blocks_, cap_, s, sel_ + (size_t) c0 * cap_, cs);
                        }
                        qsa_decode_attn_batch_rows(qcur_ + (size_t) c0 * NH * HD, pr, sel_ + (size_t) c0 * cap_,
                                                   step_ + (size_t) c0 * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) c0 * attn_scratch_floats_,
                                                   attn_ + (size_t) c0 * NH * HD, cn, cs);
                    }
                    else
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        const int32_t* step_t = step_ + (size_t) t * kStepCount;
                        if (!qsa_below_bound_) {
                            if (sx.twindex != nullptr && sx.twindex_layer >= 0) {
                                sx.twindex->select_const_steps(sx.twindex_layer, sx.idx_dead,
                                                               qidx_ + (size_t) t * IQ * ID, step_t, 1, cap_, s,
                                                               sel_ + (size_t) t * cap_, cs);
                            } else {
                                static const bool idx_q8_on = strata::env_auto("QSA_IDX_Q8") != 0;
                                if (idx_q8_on && sx.idx_pooled_q8 != nullptr && sx.idx_pooled_q8_s != nullptr &&
                                    sx.idx_dead_q8 != nullptr && sx.idx_dead_q8_s != nullptr) {
                                    qsa_block_scores_q8(sx.idx_pooled_q8, sx.idx_pooled_q8_s, sx.idx_dead_q8,
                                                        sx.idx_dead_q8_s, qidx_ + (size_t) t * IQ * ID, step_t, 1,
                                                        max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                                } else {
                                    qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + (size_t) t * IQ * ID, step_t, 1,
                                                     max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                                }
                                qsa_block_topk(scores_ + (size_t) t * max_blocks_, step_t, 1, max_blocks_, cap_, s,
                                               sel_ + (size_t) t * cap_, cs);
                            }
                        }
                        qsa_kv_resolve(sx, *g_, sel_ + (size_t) t * cap_, step_t, 1, cap_, cs);
                        const QsaAttnPools px = qsa_attn_pools(sx);
                        qsa_decode_attn_batch(qcur_ + (size_t) t * NH * HD, px, sel_ + (size_t) t * cap_, step_t,
                                              cap_, s, attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                              attn_ + t * NH * HD, 1, cs);
                    }
                } else {
                if (qbr && !qsa_below_bound_ && !join(1)) { err = std::string("verify branch: ") + strata::gpu::last_error(); return false; }
                // the window's rows read each block's key once (upstream 5b6c9398's STRATA_QSA_ROWS; the same bits).
                // STRATA_QSA_ROWS=0: a sub-group per row and block, as before
                static const bool qsa_rows = [] {
                    const char* v = strata::env_get("QSA_ROWS");
                    return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                }();
                if (!qsa_below_bound_ && !tp_skip_idx) {
                    const float* q_win = qidx_ + (ptrdiff_t) tb * IQ * ID;
                    const int32_t* st_win = step_ + (ptrdiff_t) tb * kStepCount;
                    float* sc_win = scores_ + (size_t) tb * max_blocks_;
                    if (use_tw_ && st.twindex != nullptr && st.twindex_layer >= 0) {
                        st.twindex->select_const_steps(st.twindex_layer, st.idx_dead, q_win, st_win, n, cap_, s,
                                                       sel_ + (size_t) tb * cap_, cs);
                    } else {
                        static const bool idx_q8_on = strata::env_auto("QSA_IDX_Q8") != 0;
                        const bool has_idx_q8 = idx_q8_on && st.idx_pooled_q8 != nullptr &&
                                                st.idx_pooled_q8_s != nullptr && st.idx_dead_q8 != nullptr &&
                                                st.idx_dead_q8_s != nullptr;
                        const int64_t qsa_ab = qsa_slm_bound_ ? std::min<int64_t>(max_blocks_, 4096) : -1;
                        if (qsa_rows && n > 1 && has_idx_q8)
                            qsa_block_scores_rows_q8(st.idx_pooled_q8, st.idx_pooled_q8_s, st.idx_dead_q8,
                                                     st.idx_dead_q8_s, q_win, st_win, n, max_blocks_, s, sc_win, cs,
                                                     qsa_ab);
                        else if (qsa_rows && n > 1)
                            qsa_block_scores_rows(st.idx_pooled, st.idx_dead, q_win, st_win, n, max_blocks_, s, sc_win,
                                                  cs);
                        else if (has_idx_q8)
                            qsa_block_scores_q8(st.idx_pooled_q8, st.idx_pooled_q8_s, st.idx_dead_q8, st.idx_dead_q8_s,
                                                q_win, st_win, n, max_blocks_, s, sc_win, cs, qsa_ab);
                        else
                            qsa_block_scores(st.idx_pooled, st.idx_dead, q_win, st_win, n, max_blocks_, s, sc_win, cs,
                                             qsa_ab);
                        qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + (size_t) tb * kStepCount, n,
                                       max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, cs, qsa_ab);
                    }
                }
                stamp(l, 11, grp);
                if (!qsa_sel_layers_.empty() && l < (int64_t) qsa_sel_slot_.size() && qsa_sel_slot_[(size_t) l] >= 0 &&
                    strata::kernels::flash_loop::tap_pass(stp, la, bypass_loaded_)) {
                    const int slot = qsa_sel_slot_[(size_t) l];
                    int32_t* dst = qsa_sel_tap_ + ((size_t) slot * (size_t) max_t_ + (size_t) tb) * (size_t) cap_;
                    if (!strata::gpu::copy_async(dst, sel_ + (size_t) tb * (size_t) cap_,
                                                 (size_t) n * (size_t) cap_ * sizeof(int32_t), cs)) {
                        err = "verify: qsa_sel_tap copy failed";
                        return false;
                    }
                }
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + (size_t) tb * kStepCount, n, cap_, cs);
                stamp(l, 12, grp);
                QsaAttnPools pools = qsa_attn_pools(st);
                if (tree_cur_ != nullptr && tree_mask_dev_ != nullptr) {
                    pools.tree_mask = tree_mask_dev_;
                    pools.tree_pos0 = tree_pos0_;
                }
                if (qbr && !join(0)) { err = std::string("verify branch: ") + strata::gpu::last_error(); return false; }
                if (split_kv_now) {
                    if (!kv_split_.attend_sparse(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                 step_ + (size_t) tb * kStepCount, h_step_ + (size_t) tb * kStepCount,
                                                 cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                 attn_ + tb * NH * HD, n, cs, err))
                        return false;
                } else if (merge_gq) {
                    qsa_decode_attn_gate_q8_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                  step_ + (size_t) tb * kStepCount, cap_, s,
                                                  attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                  qfull_ + tb * NH * 2 * HD, xq_, n, cs);
                } else {
                    qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                          step_ + (size_t) tb * kStepCount, cap_, s,
                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n,
                                          cs);
                }
                }
                stamp(l, 13, grp);
                bool wo_xq_ready = false;
                if (!merge_gq && st.kv_i4r != 0 && qb && wo->iq != nullptr && wo->iq->form.is_mix_v2() &&
                    wo->iq_xq != nullptr && wo->iq_xs != nullptr) {
                    wo_xq_ready = fwht_i4r_inv_gate_hadquant_v2(
                        attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, has_qsa_l ? (attn32_ + tb * NH * HD) : nullptr,
                        n, (int) NH, (int) HD, wo->iq->form.fwht_block, wo->iq->xform_smooth_inv, wo->iq->xform_sign,
                        wo->iq_xq, wo->iq_xs, cs);
                }
                if (!merge_gq && !wo_xq_ready) {
                    if (st.kv_i4r != 0) fwht_i4r(attn_ + tb * NH * HD, (int64_t) n * NH, (int) HD, true, cs);
                    else if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                    if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                                  (int) (n * NH), (int) HD, cs);
                    else
                    for (int t = tb; t < te; ++t)
                        native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                              (int) NH, (int) HD, cs);
                }
                stamp(l, 14, grp);
                if (wo->iq) {
                    verify_iqr_proj(wo, attn32_ + tb * NH * HD, bo_ + tb * N, NH * HD, N, n, cs, wo_xq_ready);
                } else {
                    if (!merge_gq) quantize_q8_1(attn32_ + tb * NH * HD, xq_, (int) (NH * HD), n, Q81Rule::Decode, cs);
                    native_mmvq(wo->native_type, wo->native_data, xq_, bo_ + tb * N, (int) (NH * HD), (int) N, n, cs);
                }
                if (has_qsa_l)
                    strata::kernels::flash_loop::lora_add(attn32_ + tb * NH * HD, (int) (NH * HD), bo_ + tb * N, (int) N,
                                                          pass, l, strata::kernels::flash_loop::Target::QsaO, n, cs);
            }
            if (loop_on && la.dual_coda)
                strata::kernels::flash_loop::lora_add_gated(xm, (int) N, bo_ + (size_t) tb * N, (int) N, pass, l,
                                                            strata::kernels::flash_loop::Target::Attn, n, cs,
                                                            cd_omega_ + tb);
            if ((!tp_active || tp_rank_ == 0) && cvec().covers_block_out(l, 0))
                cvec_apply_block_out(bo_ + tb * N, l, n, N, cs, 0);
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        if (tp_phase_ == TpWinPhase::LayerAttn) return true;
        }
        stamp(l, 16, grp);
        // STRATA_LFUSE_GATE=0: the shared expert's scalar gate in a launch of its own, and its sigmoid scale too
        static const bool lfuse_gate = [] {
            const char* e = strata::env_get("LFUSE_GATE");
            return e == nullptr || std::strtol(e, nullptr, 10) != 0;
        }();
        static const bool qdedup_on = [] {
            const char* e = strata::env_get("VERIFY_QDEDUP");
            return e == nullptr || std::strtol(e, nullptr, 10) != 0;
        }();
        bool g_ready = false;   // the shared expert's raw gates came with the router's launch
        bool qdedup = false;    // the experts' q8_1 image of the input was made before the shared expert
        bool mlp_hq_fused = false;
        const bool native_rows = mix_loader_ == nullptr && strata::kernels::cpu::expert_layout().native;
        const bool had_gu_layer = native_rows && strata::kernels::cpu::expert_layout().fmt[(size_t) l].had_gu;
        const bool bf16_layer = native_rows && strata::kernels::cpu::expert_layout().fmt[(size_t) l].gu_type == 30;
        const bool sh_branch_on = sh_branch_cfg != 0;
        const bool sh_branch_forced = sh_branch_cfg == 1;
        const bool sh_br_gguf = !tp_active && G == 1 && !batch_rec_ && !prof_on_ && !eager_mode && !loop_on &&
                                mix_loader_ == nullptr && !had_gu_layer && df_side_[0] != nullptr &&
                                ((df_branch_ && sh_branch_on) ||
                                 (recording_res_ && !ple_late && res_branch_ && sh_branch_on) ||
                                 (sh_branch_forced &&
                                  (recording_res_ || strata::gpu::graph_branches_may_wait_for_host())));
        const bool sh_br_mix = !tp_active && G == 1 && !batch_rec_ && !prof_on_ && !eager_mode && !loop_on &&
                               mix_loader_ != nullptr && mix_loader_->decode_mapped_for_t(T) && n >= 1 &&
                               df_side_[0] != nullptr &&
                               (!ple_late || strata::gpu::graph_branches_may_wait_for_host()) &&
                               ((res_branch_ && sh_branch_on) || sh_branch_forced);
        const bool sh_early = sh_early_on && sh_br_gguf && dec_batch && n > 1 && qdedup_on && native_rows &&
                              !win_.latent() && !bf16_layer && lfuse_gate;
        bool q8_in_plan = false;
        if (tp_phase_ == TpWinPhase::Full || tp_phase_ == TpWinPhase::LayerPreFfn) {
        gr_read_group(1, true, inj_, inj2_);
        if (tp_phase_ == TpWinPhase::LayerPreFfn && tp_rank_ > 0) return true;
        // the latent MoE's D stage (Edge0): the whole window's rows through D before the router, so the pool's
        // expert work has the router + plan + doorbell stretch of head start (the pool waits on the D doorbell)
        if (win_.latent() && grp == 0) {
            const int n_all = te_[G - 1] - tb_[0];
            if (!win_.latent_d_stage(l, tb_[0], n_all, mixed_ + (size_t) tb_[0] * N, cs, err)) return false;
        }
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (STRATA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        // XeStrata-890M (XESTRATA_PLAN_FUSE / XESTRATA_Q8_PLAN): fuse router top-10 into resident_plan, and when
        // sh_early is active also piggyback the experts' Canon<256> q8_1 input quantization onto extra work-groups of
        // that launch (the shared branch quantizes its own copy on df_side_[0] in parallel).
        static const bool plan_fuse = [] {
            const char* e = strata::env_get("PLAN_FUSE");
            return e == nullptr || std::strtol(e, nullptr, 10) != 0;
        }();
        static const bool q8_plan_on = [] {
            const char* e = strata::env_get("Q8_PLAN");
            return e == nullptr || std::strtol(e, nullptr, 10) != 0;
        }();
        // STRATA_ROUTE_PRIOR=lambda (upstream 2de9ae06, opt-in, changes the output): the top-10 picked again with a
        // logit bonus for the resident experts; the weights stay the router's (router.cpp)
        const float route_prior = rp_lambda_d_ != nullptr ? route_prior_cfg().lambda : 0.0f;
        const bool want_route_publish = mix_loader_ == nullptr && !recording_res_ && route_prior <= 0.0f &&
                                        route_resident_cfg().margin <= 0.0f && !rt_replay_;
        const bool top10_in_plan = plan_fuse && mix_loader_ == nullptr && !win_.latent() && dec_batch && n > 1 &&
                                   w_router != nullptr && native_router_takes((int) NE, (int) K) &&
                                   (recording_res_ || (device_plan_ && !want_route_publish)) && hits_.d_res != nullptr &&
                                   route_prior <= 0.0f && route_resident_cfg().margin <= 0.0f && !rt_replay_ &&
                                   resident_plan_top10_takes(n, (int) NE, (int) K);
        q8_in_plan = q8_plan_on && sh_early && top10_in_plan && G == 1 && (N % 256) == 0;
        if (sh_early) {
            if (!q8_in_plan) {
                try {
                    win_.expert_input(tb, n, xm, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify shared expert: ") + e.what();
                    return false;
                }
            }
            if (!fork(0)) {
                err = std::string("verify shared branch: ") + strata::gpu::last_error();
                return false;
            }
        }
        const strata::kernels::iqr::WeightDev* mlp_v2_ref = nullptr;
        if (!tp_active && mix_loader_ != nullptr && qdedup_on && iqr_moe_xq_ != nullptr && iqr_moe_xs_ != nullptr) {
            const WeightRef *wsg_pre = v.get("ffn_gate_shexp.weight"), *wsu_pre = v.get("ffn_up_shexp.weight"),
                            *wsd_pre = v.get("ffn_down_shexp.weight");
            if (wsg_pre && wsu_pre && wsd_pre && wsg_pre->iq && wsu_pre->iq && wsd_pre->iq &&
                (wsg_pre->iq->form.is_mix_v2() || wsg_pre->iq->form.rotated || wsu_pre->iq->form.rotated)) {
                const auto* w_cand =
                    (wsg_pre->iq->form.is_mix_v2() || wsg_pre->iq->form.rotated) ? wsg_pre->iq : wsu_pre->iq;
                if (w_cand->form.is_mix_v2()) mlp_v2_ref = w_cand;
            }
        }
        // the top-10 and the doorbell in one launch where nothing changes the routing between them (48 nodes fewer a
        // window; the plan's kernel runs after the doorbell, which the host does not read; MoeWindow::route_publish)
        pre_dedup_kcap_[grp] = 0;
        bool published = false;
        const bool batch_router_ok =
            native_router_takes((int) NE, (int) K) || (K >= 1 && K <= 32 && K < NE && NE <= 1024);
        if ((loop_on || dec_batch) && w_router != nullptr && batch_router_ok) {
            try {
                // the shared expert's scalar gate as one more work-group of the router's launch (upstream b08cf3e1)
                const WeightRef* w_sg = v.get("ffn_gate_inp_shexp.weight");
                bool router_done = false;
                if (w_router->bf16_q8 != nullptr && (N % 128) == 0) {
                    const bool use_sg = lfuse_gate && w_sg != nullptr && w_sg->kind == WeightKind::Bf16InF32;
                    if (n >= 1 && n <= kVerifyNarrowT && mlp_v2_ref != nullptr) {
                        const int64_t ngrp = N / strata::kernels::iqr::kBlockK;
                        int8_t* xq_dst = iqr_moe_xq_ + (size_t) tb * (size_t) N;
                        float* xs_dst = iqr_moe_xs_ + (size_t) tb * (size_t) ngrp;
                        if (q8_rows_gemv_fp32_multi_hadquant_v2(
                                xm, N, (const uint8_t*) w_router->bf16_q8, logits_ + tb * NE, NE, N, NE, n,
                                use_sg ? (const uint16_t*) w_sg->data : nullptr, use_sg ? (sh_g_ + tb) : nullptr,
                                use_sg ? 1 : 0, mlp_v2_ref->form.fwht_block, mlp_v2_ref->xform_smooth_inv,
                                mlp_v2_ref->xform_sign, xq_dst, xs_dst, cs)) {
                            router_done = true;
                            g_ready = use_sg;
                            mlp_hq_fused = true;
                        }
                    }
                    if (!router_done) {
                        if (use_sg) {
                            q8_rows_gemv_fp32_multi_aux(mixed_ + tb * N, N, (const uint8_t*) w_router->bf16_q8,
                                                        logits_ + tb * NE, NE, N, NE, n, (const uint16_t*) w_sg->data,
                                                        sh_g_ + tb, 1, cs);
                            g_ready = true;
                        } else {
                            q8_rows_gemv_fp32_multi(mixed_ + tb * N, N, (const uint8_t*) w_router->bf16_q8,
                                                    logits_ + tb * NE, NE, N, NE, n, cs);
                        }
                        router_done = true;
                    }
                }
                if (!router_done && n >= 1 && n <= kVerifyNarrowT && mlp_v2_ref != nullptr) {
                    const int64_t ngrp = N / strata::kernels::iqr::kBlockK;
                    int8_t* xq_dst = iqr_moe_xq_ + (size_t) tb * (size_t) N;
                    float* xs_dst = iqr_moe_xs_ + (size_t) tb * (size_t) ngrp;
                    const bool use_sg = lfuse_gate && w_sg != nullptr && w_sg->kind == WeightKind::Bf16InF32;
                    if (bf16_gemv_fp32_mmvf_multi_hadquant_v2(
                            xm, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N, NE, n,
                            use_sg ? (const uint16_t*) w_sg->data : nullptr, use_sg ? (sh_g_ + tb) : nullptr,
                            use_sg ? 1 : 0, use_sg ? 1 : 0, mlp_v2_ref->form.fwht_block, mlp_v2_ref->xform_smooth_inv,
                            mlp_v2_ref->xform_sign, xq_dst, xs_dst, cs)) {
                        router_done = true;
                        g_ready = use_sg;
                        mlp_hq_fused = true;
                    }
                }
                if (!router_done && lfuse_gate && n >= 1 && w_sg != nullptr && w_sg->kind == WeightKind::Bf16InF32) {
                    g_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                            logits_ + tb * NE, NE, N, NE, n, (const uint16_t*) w_sg->data,
                                                            sh_g_ + tb, 1, cs);
                    router_done = g_ready;
                }
                if (!router_done)
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE,
                                              N, NE, n, cs);
                if (loop_on && la.has_lora(pass, l, strata::kernels::flash_loop::Target::MoeGate))
                    strata::kernels::flash_loop::lora_add(mixed_ + tb * N, (int) N, logits_ + tb * NE, (int) NE, pass, l,
                                                          strata::kernels::flash_loop::Target::MoeGate, n, cs);
                if (want_route_publish)
                    published = win_.route_publish(tb, n, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, xm, cs);
                if (!published && !top10_in_plan) {
                    bool routed_and_packed = false;
                    if (mix_loader_ != nullptr && route_prior <= 0.0f && route_resident_cfg().margin <= 0.0f &&
                        !rt_replay_ && pre_dedup_n_ != nullptr && pre_dedup_entries_ != nullptr) {
                        const int dk = mix_loader_->small_batch_dedup_kcap(l, n, K, cs);
                        if (dk > 0) {
                            routed_and_packed = strata::kernels::iqr::moe_route_and_pack_dedup(
                                logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, pre_dedup_n_ + grp,
                                pre_dedup_entries_ + (size_t) tb * (size_t) K * 16u, n, (int) NE, (int) K, dk, cs);
                            if (routed_and_packed) pre_dedup_kcap_[grp] = dk;
                        }
                    }
                    if (!routed_and_packed) {
                        if (native_router_takes((int) NE, (int) K))
                            native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs, (int) NE);
                        else
                            router_top10(logits_ + tb * NE, n, (int) NE, (int) K, ids_ + tb * K, w_ + tb * K, cs);
                    }
                }
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        const bool prior_on = route_prior > 0.0f && native_router_takes((int) NE, (int) K) && hits_.d_res != nullptr;
        // the expert adaptation counts the router's own picks, taken before the prior edits them (RoutePriorCfg)
        const bool count_before = prior_on && route_prior_cfg().count_router && route_rec_ && !rt_dump_ && !batch_rec_;
        if (count_before)
            copy_i32_from_mapped(m_route_ + ((size_t) l * (size_t) MT + (size_t) tb) * (size_t) K, ids_ + tb * K,
                                 (int64_t) n * K, cs);
        if (prior_on) {
            try {
                route_prior_top10(logits_ + tb * NE, hits_.d_res + l * g.n_expert, rp_lambda_d_, ids_ + tb * K, w_ + tb * K, n,
                                  rp_stats_, cs, (int) NE);
            } catch (const std::exception& e) { err = "verify route-prior: " + std::string(e.what()); return false; }
        }
        if (route_resident_cfg().margin > 0.0f && native_router_takes((int) NE, (int) K) && hits_.d_res != nullptr) {
            // STRATA_ROUTE_RESIDENT: after the router, before the plan/doorbell read ids_/w_ (opt-in, changes the output)
            try {
                native_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n,
                                      route_resident_cfg().margin, route_resident_cfg().lo, route_resident_cfg().hi,
                                      rr_stats_ != nullptr ? rr_stats_ + (n <= kVerifyMaxT ? 4 : 0) : nullptr, cs,
                                      (int) NE);
            } catch (const std::exception& e) { err = "verify route-resident: " + std::string(e.what()); return false; }
        }
        if (rt_replay_ && !batch_rec_) {   // STRATA_ROUTE_REPLAY: the dump's experts and weights for these rows (RouteTrace)
            copy_i32_from_mapped(ids_ + tb * K, m_rpl_ids_ + ((size_t) l * (size_t) MT + (size_t) tb) * (size_t) K,
                                 (int64_t) n * K, cs);
            copy_i32_from_mapped((int32_t*) (w_ + tb * K),
                                 (const int32_t*) (m_rpl_w_ + ((size_t) l * (size_t) MT + (size_t) tb) * (size_t) K),
                                 (int64_t) n * K, cs);
        }
        if (top10_in_plan)
            win_.resident_plan_top10(hits_.d_res + l * g.n_expert, grp, tb, n, logits_ + tb * NE, ids_ + tb * K,
                                     w_ + tb * K, (uint32_t) ((l - lb_) * G + grp + 1), cs,
                                     q8_in_plan ? xm : nullptr);
        else if (mix_loader_ == nullptr && (device_plan_ || recording_res_) && hits_.d_res != nullptr)   // E-6: every routed expert resident: this group's plan without the host
            win_.resident_plan(hits_.d_res + l * g.n_expert, grp, n, ids_ + tb * K, (uint32_t) ((l - lb_) * G + grp + 1),
                               cs);
        if (mix_loader_ == nullptr && !recording_res_ && !published)   // the resident graph asks the host nothing
            win_.doorbell(tb, n, xm, ids_ + tb * K, w_ + tb * K, cs);
        if ((route_rec_ || rt_dump_) && !batch_rec_ && !count_before)   // add_routing's ids: every layer's, also where the host is not asked
            copy_i32_from_mapped(m_route_ + ((size_t) l * (size_t) MT + (size_t) tb) * (size_t) K, ids_ + tb * K,
                                 (int64_t) n * K, cs);
        if (rt_dump_ && !batch_rec_)   // STRATA_ROUTE_DUMP: the weights beside them
            copy_i32_from_mapped((int32_t*) (m_rw_ + ((size_t) l * (size_t) MT + (size_t) tb) * (size_t) K),
                                 (const int32_t*) (w_ + tb * K), (int64_t) n * K, cs);
        if (tp_phase_ == TpWinPhase::LayerPreFfn) return true;
        }
        stamp(l, 17, grp);
        {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = xq_;
            nsw.iqr_gate = wsg->iq; nsw.iqr_up = wsu->iq; nsw.iqr_down = wsd->iq;
            nsw.iqr_xq = wsg->iq_xq ? wsg->iq_xq : (wsu->iq_xq ? wsu->iq_xq : wsd->iq_xq);
            nsw.iqr_xs = wsg->iq_xs ? wsg->iq_xs : (wsu->iq_xs ? wsu->iq_xs : wsd->iq_xs);
            nsw.iqr_xq_rows_cap = strata::kernels::kWindowMaxT;
            // the experts' q8_1 image of the input first: the shared expert's gate and up read it instead of quantizing
            // the same rows again (the same bytes), and the BF16 copy only for a gate that reads it (upstream
            // be7889ed).  STRATA_VERIFY_QDEDUP=0: as before.  (sh_early: already recorded ahead of the fork.)
            qdedup = mix_loader_ == nullptr && qdedup_on && native_rows && !bf16_layer;
            if (qdedup && !sh_early) win_.expert_input(tb, n, xm, cs);
            iqr_pre_ready_[grp] = false;
            iqr_pre_rot_[grp] = false;
            iqr_pre_g256_[grp] = false;
            iqr_pre_v2_[grp] = false;
            iqr_pre_fwht_[grp] = 0;
            iqr_pre_xform_[grp] = 0;
            try {
                if (mix_loader_ != nullptr && qdedup_on && iqr_moe_xq_ != nullptr && iqr_moe_xs_ != nullptr &&
                    wsg->iq != nullptr && wsu->iq != nullptr && wsd->iq != nullptr &&
                    (wsg->iq->form.is_mix_v2() || wsg->iq->form.rotated || wsu->iq->form.rotated)) {
                    namespace iqr = strata::kernels::iqr;
                    const iqr::WeightDev* w_ref =
                        (wsg->iq->form.is_mix_v2() || wsg->iq->form.rotated) ? wsg->iq : wsu->iq;
                    if (w_ref->form.is_mix_v2()) {
                        const int64_t ngrp = N / iqr::kBlockK;
                        int8_t* xq_dst = iqr_moe_xq_ + (size_t) tb * (size_t) N;
                        float* xs_dst = iqr_moe_xs_ + (size_t) tb * (size_t) ngrp;
                        if (!mlp_hq_fused) {
                            iqr::had_quant_act_v2_i8(xm, N, n, (int) N, w_ref->form.fwht_block,
                                                     w_ref->xform_smooth_inv, w_ref->xform_sign, xq_dst, xs_dst, cs);
                        }
                        nsw.iqr_in_xq = xq_dst;
                        nsw.iqr_in_xs = xs_dst;
                        nsw.iqr_in_rows_cap = max_t_ - tb;
                        nsw.iqr_in_g256 = false;
                        nsw.iqr_in_is_v2 = true;
                        nsw.iqr_in_fwht_block = w_ref->form.fwht_block;
                        nsw.iqr_in_xform_id = w_ref->form.xform_id;
                        iqr_pre_ready_[grp] = true;
                        iqr_pre_rot_[grp] = w_ref->form.rotated;
                        iqr_pre_g256_[grp] = false;
                        iqr_pre_v2_[grp] = true;
                        iqr_pre_fwht_[grp] = w_ref->form.fwht_block;
                        iqr_pre_xform_[grp] = w_ref->form.xform_id;
                    } else {
                        const bool g256 = w_ref->form.has_256_group();
                        const auto sm = g256 ? iqr::ActScaleMode::Group256 : iqr::ActScaleMode::Group128;
                        const int64_t ngrp = N / (g256 ? 256 : iqr::kBlockK);
                        int8_t* xq_dst = iqr_moe_xq_ + (size_t) tb * (size_t) N;
                        float* xs_dst = iqr_moe_xs_ + (size_t) tb * (size_t) ngrp;
                        iqr::had_quant_act_i8(xm, N, n, (int) N, xq_dst, xs_dst, sm, cs);
                        nsw.iqr_in_xq = xq_dst;
                        nsw.iqr_in_xs = xs_dst;
                        nsw.iqr_in_rows_cap = max_t_ - tb;
                        nsw.iqr_in_g256 = g256;
                        iqr_pre_ready_[grp] = true;
                        iqr_pre_rot_[grp] = true;
                        iqr_pre_g256_[grp] = g256;
                    }
                }
                sh_side_[grp] = sh_br_gguf || sh_br_mix;
                if (sh_side_[grp] && !sh_early && !fork(0)) {
                    err = std::string("verify shared branch: ") + strata::gpu::last_error();
                    return false;
                }
                // the window's combine scales the shared rows itself (upstream b08cf3e1; the same bits, a launch fewer)
                // q8_in_plan: passing nullptr lets shared_expert_multi quantize into its own xq_ on df_side_[0] while
                // resident_plan_top10 writes nat_xq(tb) on cs.
                const int64_t sh_ff = (wsg->iq != nullptr) ? (int64_t) wsg->iq->rows : g.n_ff;
                gate_later_[grp] = shared_expert_multi(n, xm, nsw, (const uint16_t*) wgi->data,
                                                       sh_gate_ + (size_t) tb * sh_ff, sh_up_ + (size_t) tb * sh_ff,
                                                       sh_g_ + tb, shared_ + tb * N, N, sh_ff,
                                                       sh_side_[grp] ? df_side_[0] : cs,
                                                       lfuse_gate && dec_batch,
                                                       g_ready,
                                                       (qdedup && !q8_in_plan) ? (const void*) win_.nat_xq(tb) : nullptr,
                                                       loop_on ? pass : -1, loop_on ? l : -1);
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
        }
        // APR: Hadamard-folded gate/up take H (s * x); xm itself stays as it is (the shared expert above and the
        // doorbell copy for the CPU pool, which rotates its own in native_quant_act).  The q8_1 image qdedup wrote for
        // the shared expert is of the unrotated input, so a folded layer rewrites it from the rotated rows (the same
        // stream, after the shared expert has read it).
        if (mix_loader_ != nullptr) {
            // MIX1 routed experts read FP32 activations directly inside MixLoader::run_moe.
        } else if (const auto& lay = strata::kernels::cpu::expert_layout(); lay.native && lay.fmt[(size_t) l].had_gu) {
            hadamard_rows(xm, nat_xr_ + (size_t) tb * N, n, N, lay.fmt[(size_t) l].had_block, had_sx_, cs);
            quantize_q8_1(nat_xr_ + (size_t) tb * N, win_.nat_xq(tb), N, n, Q81Rule::Canon, cs);
        } else if (!qdedup) {
            win_.expert_input(tb, n, xm, cs);
        }
        stamp(l, 18, grp);
        return true;
    };

    // ---------------------------------------------------------------- post(sidx, group): experts, combine
    auto post = [&](size_t sidx, int grp) -> bool {
        const strata::kernels::flash_loop::Step& stp = loop_plan[sidx];
        const int64_t l = stp.layer;
        const int pass = stp.pass;
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const uint32_t ring = (uint32_t) (sidx * G + grp + 1);
        const bool direct_res = recording_res_ && !win_.latent() && dec_batch;
        MoeExpertsMode mode;
        mode.resident = recording_res_;
        mode.direct_combine = direct_res;
        mode.device_plan = device_plan_;
        mode.rows_only = dec_batch;
        mode.fetch_side = (fetch_branch_ && !eager_mode) ? fetch_side_ : nullptr;   // the PCIe share's fetch beside the VRAM hits
        mode.had_signs = had_sh_;
        if (prof_on_ && grp == 0) mode.stamp = [&stamp, l, grp](int i) { stamp(l, i, grp); };
        if (mix_loader_ != nullptr) {
            const int8_t* pre_xq = nullptr;
            const float* pre_xs = nullptr;
            bool pre_rot = false;
            bool pre_g256 = false;
            bool pre_v2 = false;
            int pre_fwht = 0;
            uint64_t pre_xform = 0;
            if (iqr_pre_ready_[grp]) {
                const int64_t ngrp = N / ((!iqr_pre_v2_[grp] && iqr_pre_g256_[grp]) ? 256 : strata::kernels::iqr::kBlockK);
                pre_xq = iqr_moe_xq_ + (size_t) tb * (size_t) N;
                pre_xs = iqr_moe_xs_ + (size_t) tb * (size_t) ngrp;
                pre_rot = iqr_pre_rot_[grp];
                pre_g256 = iqr_pre_g256_[grp];
                pre_v2 = iqr_pre_v2_[grp];
                pre_fwht = iqr_pre_fwht_[grp];
                pre_xform = iqr_pre_xform_[grp];
            }
            void* const sh_join = sh_side_[grp] ? df_side_[0] : nullptr;
            sh_side_[grp] = false;
            const uint32_t* pre_dn = pre_dedup_kcap_[grp] > 0 ? (pre_dedup_n_ + grp) : nullptr;
            const void* pre_de =
                pre_dedup_kcap_[grp] > 0 ? (pre_dedup_entries_ + (size_t) tb * (size_t) K * 16u) : nullptr;
            MixLoader::DecodeStats mix_st{};
            if (!mix_loader_->run_moe(l, mixed_ + (size_t) tb * N, ids_ + tb * K, w_ + tb * K, n, K, bo_ + tb * N,
                                      shared_ + tb * N, gate_later_[grp] ? sh_g_ + tb : nullptr, cs, err,
                                      MixExecMode::Decode, /*ext_scratch=*/nullptr, /*ext_scratch_bytes=*/0, pre_xq,
                                      pre_xs, pre_rot, pre_g256, nullptr, false, pre_v2, pre_fwht, pre_xform, sh_join,
                                      pre_dn, pre_de, pre_dedup_kcap_[grp], &mix_st))
                return false;
            ms_wait += mix_st.wait_ms;
            ms_pool += mix_st.cpu_ms;
            last_win_wait_ms_ += mix_st.wait_ms;
            last_win_pool_ms_ += mix_st.cpu_ms;
            mix_cpu_distinct += mix_st.cpu_distinct;
            mix_cpu_routed += mix_st.cpu_routed;
        } else {
            if (eager_host && !recording_res_) {
                if (!strata::gpu::stream_sync(cs)) {
                    err = std::string("verify eager sync: ") + strata::gpu::last_error();
                    return false;
                }
                if (!win_.answer(ring, grp, G, tb, n, l, eager_pool_, eager_user_, err)) {
                    if (ss_ != nullptr) ss_->mark_corrupt(err);
                    return false;
                }
                if (!win_.sync_copies()) {
                    err = std::string("verify eager copy sync: ") + strata::gpu::last_error();
                    return false;
                }
            }
            if (!win_.experts(l, ring, grp, G, tb, n, cs, err, mode)) return false;
            if (sh_side_[grp]) {   // join the shared expert's side branch before the combine reads its rows
                sh_side_[grp] = false;
                if (!join(0)) {
                    err = std::string("verify shared branch: ") + strata::gpu::last_error();
                    return false;
                }
            }
            if (dec_batch) {   // one launch for the window's rows
                try {
                    win_.combine(grp, tb, n, w_ + tb * K, shared_ + tb * N, bo_ + tb * N,
                                 gate_later_[grp] ? sh_g_ + tb : nullptr, cs, direct_res);
                } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
            } else {
                win_.add_hits(grp, tb, n, cs);
                for (int t = tb; t < te; ++t) {
                    MoEBuffers mb = ss.moe;
                    mb.helper_tok_base = nullptr;
                    mb.m_helper_flag = nullptr;
                    mb.m_abort_flag = nullptr;
                    mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
                    if (!moe_combine_parts(g, l, K, mb, win_.parts(t), bo_ + t * N, cs, err)) return false;
                }
                if (!recording_res_ && !win_.wait_and_add_helper_tok(ring, tb, n, bo_ + tb * N, cs, err)) return false;
            }
        }
        if (loop_on && la.dual_coda) {
            try {
                strata::kernels::flash_loop::lora_add_gated(mixed_ + (size_t) tb * N, (int) N, bo_ + (size_t) tb * N,
                                                            (int) N, pass, l, strata::kernels::flash_loop::Target::Mlp,
                                                            n, cs, cd_omega_ + tb);
            } catch (const std::exception& e) {
                err = "verify layer " + std::to_string(l) + ": " + e.what();
                return false;
            }
        }
        if ((!tp_active || tp_rank_ == 0) && cvec().covers_block_out(l, 1)) {
            try {
                cvec_apply_block_out(bo_ + tb * N, l, n, N, cs, 1);
            } catch (const std::exception& e) {
                err = "verify layer " + std::to_string(l) + ": " + e.what();
                return false;
            }
        }
        stamp(l, 24, grp);
        if (tp_phase_ == TpWinPhase::LayerMoe) return true;
        // the core's materialized checkpoints after this step's write (and LoopCD on the last pass)
        const bool last_step = sidx + 1 == loop_plan.size();
        const bool loop_mat = loop_on && stp.materialize_after;
        const bool cd_here = loop_on && !la.dual_coda && stp.save_mprev_after && pass == la.num_passes - 1;
        auto loop_after = [&] {
            if (stp.save_anchor_after)
                strata::gpu::copy_async(R_anchor_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * 4, cs);
            if (stp.save_mprev_after) {
                if (pass == 0 && !la.dual_coda)
                    strata::gpu::copy_async(R_m0_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * 4, cs);
                if (cd_here)
                    strata::kernels::flash_loop::cd_hidden_per_tok(Rt(tb), R_m0_ + (size_t) tb * HC * N, Rt(tb),
                                                                   cd_omega_ + tb, n, cs);
                strata::gpu::copy_async(R_mprev_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * 4, cs);
            }
        };
        auto write_materialized = [&] {
            if (dec_batch) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
            if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
        };
        if (l == g.n_layers - 1 && last_step) {
            write_materialized();
            if (loop_mat) loop_after();
        } else if (loop_mat) {
            write_materialized();
            loop_after();
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        // the DFlash2 tap: a looped core taps only its final pass; the write has landed in R when a control vector
        // applied it or the step materialized (LoopCD included), else it is pending and the tap applies it itself
        if (!tap_next_attn_mix_ && !tap_layers_.empty() && !batch_rec_ && l < (int64_t) tap_slot_.size() &&
            tap_slot_[(size_t) l] >= 0 &&
            strata::kernels::flash_loop::tap_pass(stp, la, bypass_loaded_)) {
            const int64_t nt = (int64_t) tap_layers_.size();
            float* dst = tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N;
            if (cvec().covers(l) || loop_mat)
                strata::kernels::df2_tap_rows(Rt(tb), dst, nt * N, N, (int) HC, n, cs);
            else
                strata::kernels::df2_tap_gr(Rt(tb), HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, dst, nt * N, n, N,
                                            (int) HC, cs);
        }
        return true;
    };

    // segmented: a graph ends where the host must answer a ring (before each group's experts)
    auto cut = [&]() -> bool {
        if (!win_.segmented() || recording_res_ || eager_mode || seg_out_ == nullptr) return true;
        strata::gpu::Graph* e = nullptr;
        if (!strata::gpu::end_capture(cs, &e)) {
            err = std::string("verify: segment capture: ") + strata::gpu::last_error();
            return false;
        }
        seg_out_->push_back(e);
        if (!strata::gpu::begin_capture(cs)) { err = "verify: begin capture failed"; return false; }
        return true;
    };
    if (tp_phase_ == TpWinPhase::Layer1Ple || tp_phase_ == TpWinPhase::LayerAttn ||
        tp_phase_ == TpWinPhase::LayerPreFfn) {
        for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx) {
            if (tp_only_layer_ >= 0 && loop_plan[sidx].layer != tp_only_layer_) continue;
            if (!pre(sidx, 0)) return false;
        }
        return true;
    }
    if (tp_phase_ == TpWinPhase::LayerMoe) {
        for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx) {
            if (tp_only_layer_ >= 0 && loop_plan[sidx].layer != tp_only_layer_) continue;
            if (!pre(sidx, 0) || !post(sidx, 0)) return false;
        }
        return true;
    }
    if (tp_phase_ == TpWinPhase::Head) {
        if (dec_batch) gr_write_multi(Rt(0), bo_, inj2_, gs, Rt(0), T, cs);
        else for (int t = 0; t < T; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
        if (cvec().covers(g.n_layers - 1)) cvec_apply(Rt(0), g.n_layers - 1, T, HC * N, nullptr, 0, nullptr, 0, false, cs);
        if (tp_rank_ > 0) return true;
    } else {
        for (int grp = 0; grp < G; ++grp)
            if (!pre(0, grp)) return false;
        for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx)
            for (int grp = 0; grp < G; ++grp) {
                if (!cut() || !post(sidx, grp)) return false;
                if (sidx + 1 < loop_plan.size() && !pre(sidx + 1, grp)) return false;
            }
    }
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        if (out_handoff_ != nullptr && out_handoff_->initialized()) {
            const auto& sp = out_handoff_->spec();
            decode_handoff_pack(out_handoff_->d_out(), hrow0, T, sp.row_stride_bytes,
                                sp.codec == HandoffCodec::Bf16, R_, bo_, inj2_, N, (int) HC, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                float* hout = hand_out_ + (size_t) (hrow0 + t) * HB;
                copy_from_mapped(hout, Rt(t), HC * N, cs);
                copy_from_mapped(hout + HC * N, bo_ + (size_t) t * N, N, cs);
                copy_from_mapped(hout + HC * N + N, inj2_ + (size_t) t * HC, HC, cs);
            }
        }
        return true;
    }

    // ---- the head, T columns, and the argmax of each
    stamp(g.n_layers, 0, 0);
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        // STRATA_HC_Q8=1: the final mixer's Q8_0 projections are read in this form only
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr;
        const bool mix_multi = (head_mix_multi_enabled() || mix_q8) && head_ != nullptr && head_->loaded() &&
                               fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
        if (mix_multi) {
            // the final mixer, the window's tokens in one read (no pending write: the last layer's was done above)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            try {
                for (int c0 = 0; c0 < T; c0 += kFusedGrMaxT) {   // (reads of at most kFusedGrMaxT rows)
                    const int c1 = std::min(T, c0 + kFusedGrMaxT);
                    FusedGrArgs fa[kFusedGrMaxT];
                    for (int t = c0; t < c1; ++t) {
                        FusedGrArgs& a = fa[t - c0];
                        a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                        a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                        a.w_up = (const uint16_t*) hu->data; a.eps = EPS;
                        if (mix_q8) {
                            a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                            a.hc_fmt = static_cast<HcQuantFmt>(hd->hc_q8_fmt);
                        }
                        a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC; a.mixed = head_mixed_ + t * N;
                        a.n_embd = (int) N; a.hc_lr = (int) g.hc_lr;
                    }
                    fused_gr_read_multi(fa, c1 - c0, xn_ + (size_t) c0 * HC * N, cs);
                }
            } catch (const std::exception& e) {
                err = std::string("verify head mixer: ") + e.what();
                return false;
            }
        }
        for (int t = 0; t < T && !mix_multi; ++t) {
            BlockBuffers bb = ss.block;
            bb.R = Rt(t);
            bb.mixed = head_mixed_ + t * N;
            if (head_ != nullptr && head_->loaded()) {
                if (!lm_head_mix(wt, g, bb, cs, err)) return false;
            } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                return false;
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                if (const auto* iq_h = head_->iqr_weight()) {
                    if (iq_h->form.is_mix_v2()) {
                        strata::kernels::iqr::had_quant_act_v2_i8(head_mixed_, N, T, (int) N, 0, nullptr, nullptr,
                                                                  head_->iqr_xq(), head_->iqr_xs(), cs);
                        strata::kernels::iqr::gemm(*iq_h, head_->iqr_xq(), head_->iqr_xs(), T, head_logits_, n_vocab_,
                                                   cs, false, strata::kernels::kWindowMaxT);
                    } else {
                        strata::kernels::iqr::logits_i8(*iq_h, head_mixed_, N, T, head_logits_, n_vocab_, cs);
                    }
                } else {
                    quantize_q8_1(head_mixed_, xq_, (int) N, T, Q81Rule::Decode, cs);
                    if (const auto* sk = head_->sketch();
                        sk != nullptr && head_cand_ != nullptr && head_cand_logits_ != nullptr &&
                        head_sketch_scratch_ != nullptr && T <= 8 && T <= max_t_) {
                        const int n_cand = head_cand_cap_;
                        head_sketch_candidates_multi(*sk, xq_, T, head_logits_, head_cand_, n_cand,
                                                     head_sketch_scratch_, cs);
                        native_mmvq_indexed(head_->type(), head_->weights(), xq_, head_cand_logits_, (int) N, n_cand,
                                            head_cand_, nullptr, cs, T);
                        scatter_indexed_rows(head_cand_logits_, head_cand_, n_cand, T, head_logits_, (int) n_vocab_, cs);
                    } else {
                        native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                    }
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        // #879: whether each row's logits are all finite, beside the pick (read after the window's own sync)
        if (window_glue && nan_guard_on())
            strata::kernels::sample_tokens_nonfinite(head_logits_, T, (int) n_vocab_, sp, m_out_, m_nf_,
                                                     strata::kernels::kNonfiniteBlocks, cs);
        else {
            sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
            if (nan_guard_on()) strata::kernels::logits_nonfinite_rows(head_logits_, T, (int) n_vocab_, m_nf_, cs);
        }
    }
    if (!batch_rec_ && tree_cur_ == nullptr && defer_ok() && !self_commit) gdn_pending_clear(pend_n_, cs);
    stamp(g.n_layers, 1, 0);
    return true;
}

bool Verifier::defer_ok() {
    if (defer_graphs_ < 0)
        defer_graphs_ = tp_degree_ <= 1 && gdn_defer_pays_ && pend_n_ != nullptr && g_ != nullptr && lb_ == 0 &&
                        le_ == g_->n_layers && next_ == nullptr && !split_ && !win_.segmented() &&
                        !strata::kernels::flash_loop::adapter().loaded() ? 1 : 0;
    return defer_graphs_ == 1;
}

bool Verifier::flush_gdn(std::string& err) {
    if (!gdn_pend_) return true;
    const OnDevice on_device(device_);
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, MT = max_t_;
    const uint64_t gdn_state_slots =
        gdn_recurrent_slots((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, ss.gdn_state_bf16);
    const uint64_t gdn_floats = gdn_state_slots + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    try {   // every layer's (defer_ok: one stage holds them all)
        const GdnPending pd{pend_h_, pend_g_, pend_b_, pend_n_, 1};
        gdn_pending_flush(ss.gdn_state - (size_t) ss.gdn_ord0 * gdn_floats, (int64_t) gdn_floats, (int) C,
                          (int) g.ssm_k_heads, (int) HV, (int) MT, (int) g.n_gdn_layers(), pd, cs_,
                          ss.gdn_state_bf16);
    } catch (const std::exception& e) {
        err = std::string("verify: GDN flush: ") + e.what();
        ss.mark_corrupt(err);
        return false;
    }
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("verify: GDN flush: ") + strata::gpu::last_error();
        ss.mark_corrupt(err);
        return false;
    }
    gdn_pend_ = false;
    return true;
}

bool Verifier::set_gdn_defer(bool on, std::string& err) {
    if (!on && !flush_gdn(err)) return false;
    gdn_defer_ = on && pend_n_ != nullptr;
    return true;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "hc-read1+router", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "", "", ""};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f M ticks/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

bool Verifier::window_fits(int T) const {
    if (T < 1 || T > max_t_) return false;
    if (eager_graph_ || exec_[T] != nullptr || !segs_[T].empty() || exec_res_[T] != nullptr || graph_bytes_max_ == 0)
        return true;
    size_t free_b = 0, total_b = 0;
    if (!strata::gpu::mem_info(&free_b, &total_b)) return true;
    return free_b >= graph_bytes_max_ / 2 * 3 + ((size_t) 64 << 20);
}

int Verifier::snap_tight_window(int T, int max_avail) const {
    if (!graph_tight_ || T <= 1 || eager_graph_ || !res_graph_ || !all_resident()) return T;
    const int hi = std::clamp(max_avail, 1, max_t_);
    const int cur = std::min(T, hi);
    if (exec_res_[cur] != nullptr) return cur;
    for (int t = cur + 1; t <= hi; ++t) {
        if (exec_res_[t] != nullptr) return t;
    }
    for (int t = cur - 1; t >= 2; --t) {
        if (exec_res_[t] != nullptr) return t;
    }
    return cur;
}

bool Verifier::drop_window_graphs(int& dropped, std::string& err) {
    dropped = 0;
    if (fl_active_) {
        err = "verify: a pipelined window is in flight; its graph cannot be dropped";
        return false;
    }
    const OnDevice dev(device_);
    if (cs_ != nullptr && !strata::gpu::stream_sync(cs_)) {
        err = "verify: synchronizing before dropping the window graphs failed";
        return false;
    }
    for (int t = 1; t <= strata::kernels::kWindowMaxT; ++t) {
        if (exec_[t] != nullptr) {
            strata::gpu::graph_destroy(exec_[t]);
            exec_[t] = nullptr;
            ++dropped;
        }
        if (!segs_[t].empty()) {
            for (auto* e : segs_[t]) strata::gpu::graph_destroy(e);
            segs_[t].clear();
            ++dropped;
        }
        if (exec_res_[t] != nullptr) {
            strata::gpu::graph_destroy(exec_res_[t]);
            exec_res_[t] = nullptr;
            ++dropped;
        }
        exec_tw_[t] = -1;
        exec_res_tw_[t] = -1;
    }
    return true;
}

void Verifier::drop_all_graphs() {
    const OnDevice dev(device_);
    if (cs_ != nullptr) (void) strata::gpu::stream_sync(cs_);
    for (int i = 0; i < 2; ++i)
        if (df_side_[i] != nullptr) (void) strata::gpu::stream_sync(df_side_[i]);
    if (fetch_side_ != nullptr) (void) strata::gpu::stream_sync(fetch_side_);
    for (auto& e : exec_)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    for (auto& e : exec_res_)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    std::fill_n(exec_tw_, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    std::fill_n(exec_res_tw_, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    for (auto& v : segs_) {
        for (auto* e : v) strata::gpu::graph_destroy(e);
        v.clear();
    }
    if (commit_exec_) { strata::gpu::graph_destroy(commit_exec_); commit_exec_ = nullptr; }
    if (commit_def_exec_) { strata::gpu::graph_destroy(commit_def_exec_); commit_def_exec_ = nullptr; }
    for (auto& e : tree_exec_)
        if (e.g) strata::gpu::graph_destroy(e.g);
    tree_exec_.clear();
    for (auto& e : bypass_bank_.exec)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    for (auto& e : bypass_bank_.exec_res)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    std::fill_n(bypass_bank_.exec_tw, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    std::fill_n(bypass_bank_.exec_res_tw, strata::kernels::kWindowMaxT + 1, int8_t{-1});
    for (auto& v : bypass_bank_.segs) {
        for (auto* e : v) strata::gpu::graph_destroy(e);
        v.clear();
    }
    if (bypass_bank_.commit_exec) {
        strata::gpu::graph_destroy(bypass_bank_.commit_exec);
        bypass_bank_.commit_exec = nullptr;
    }
    for (auto* m : {&exec_bm_, &commit_bm_, &save_bm_, &dcommit_bm_}) {
        for (auto& kv : *m)
            if (kv.second) strata::gpu::graph_destroy(kv.second);
        m->clear();
    }
}

bool Verifier::drain_and_drop_graphs(std::string& err) {
    const OnDevice dev(device_);
    if (!wait_commit(err)) return false;
    if (cs_ != nullptr && !strata::gpu::stream_sync(cs_)) {
        err = std::string("verify: drain cs_ failed: ") + strata::gpu::last_error();
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        if (df_side_[i] != nullptr && !strata::gpu::stream_sync(df_side_[i])) {
            err = std::string("verify: drain df_side_ failed: ") + strata::gpu::last_error();
            return false;
        }
    }
    if (fetch_side_ != nullptr && !strata::gpu::stream_sync(fetch_side_)) {
        err = std::string("verify: drain fetch_side_ failed: ") + strata::gpu::last_error();
        return false;
    }
    if (pf_cs_ != nullptr && !strata::gpu::stream_sync(pf_cs_)) {
        err = std::string("verify: drain pf_cs_ failed: ") + strata::gpu::last_error();
        return false;
    }
    pf_in_flight_ = false;
    pf_done_recorded_ = false;
    drop_all_graphs();
    return next_ == nullptr || next_->drain_and_drop_graphs(err);
}

bool Verifier::sync_slot_offsets(const uint64_t* host_off, int64_t count) {
    const OnDevice dev(device_);
    return win_.sync_slot_offsets(host_off, count);
}

bool Verifier::evict_window_graph(int keep_t, bool& evicted, std::string& err, bool protect_t1) {
    evicted = false;
    if (no_window_eviction_ || keep_t < 1) return true;
    if (!tree_exec_.empty()) {
        if (cs_ != nullptr && !strata::gpu::stream_sync(cs_)) {
            err = "verify: synchronizing before tree graph eviction failed";
            return false;
        }
        if (tree_exec_.back().g != nullptr) strata::gpu::graph_destroy(tree_exec_.back().g);
        tree_exec_.pop_back();
        evicted = true;
        return true;
    }
    bool have[strata::kernels::kWindowMaxT + 1] = {};
    const int top = std::min<int>(max_t_, strata::kernels::kWindowMaxT);
    for (int t = 1; t <= top; ++t)
        have[t] = exec_[t] != nullptr || !segs_[t].empty() || exec_res_[t] != nullptr;
    // Never evict the 1-token fallback graph during proactive window_fits() eviction for T > 1: if T still does not
    // fit afterwards, falling back to T = 1 would recapture T = 1 on every decode step.
    if (protect_t1 && keep_t > 1) have[1] = false;
    const int pinned = fl_active_ ? fl_T_ : 0;
    const int victim = strata::core::pick_window_victim(have, top, keep_t, pinned);
    if (victim == 0) return true;
    if (cs_ != nullptr && !strata::gpu::stream_sync(cs_)) {
        err = "verify: synchronizing before window graph eviction failed";
        return false;
    }
    if (exec_[victim] != nullptr) {
        strata::gpu::graph_destroy(exec_[victim]);
        exec_[victim] = nullptr;
    }
    for (auto* e : segs_[victim]) strata::gpu::graph_destroy(e);
    segs_[victim].clear();
    exec_tw_[victim] = -1;
    if (exec_res_[victim] != nullptr) {
        strata::gpu::graph_destroy(exec_res_[victim]);
        exec_res_[victim] = nullptr;
    }
    exec_res_tw_[victim] = -1;
    evicted = true;
    return true;
}

bool Verifier::evict_windows_for(int keep_t, int& evicted_count, std::string& err) {
    evicted_count = 0;
    if (no_window_eviction_ || keep_t < 1 || keep_t > max_t_) return true;
    const OnDevice dev(device_);
    while (!window_fits(keep_t)) {
        bool evicted = false;
        if (!evict_window_graph(keep_t, evicted, err, /*protect_t1=*/keep_t > 1)) return false;
        if (!evicted) break;
        ++evicted_count;
    }
    return true;
}

bool Verifier::ensure_qsa_prefetch() {
    if (pf_arena_ != nullptr && pf_cs_ != nullptr && pf_ready_ev_ != nullptr && pf_done_ev_ != nullptr) return true;
    if (pf_oom_ || g_ == nullptr || ss_ == nullptr || max_t_ <= 0) return false;
    const ModelGeometry& g = *g_;
    const int64_t MT = max_t_, N = g.n_embd, HC = g.hc, IQ = g.idx_q_heads, ID = g.idx_key_dim;
    auto carve_pf = [&](Bump& b) {
        pf_R_ = b.take<float>(MT * HC * N);
        pf_mixed_ = b.take<float>(MT * N);
        pf_lo_ = b.take<float>(MT * g.hc_lr);
        pf_rs_ = b.take<float>(MT * HC);
        pf_inj_ = b.take<float>(MT * HC);
        pf_xn_ = b.take<float>(MT * HC * N);
        pf_qidx_ = b.take<float>(MT * IQ * ID);
        pf_scores_ = b.take<float>(MT * std::max<int64_t>(max_blocks_, 1));
        pf_sel_ = b.take<int32_t>(MT * std::max<int64_t>(cap_, 1));
    };
    Bump sz;
    carve_pf(sz);
    if (pf_cs_ == nullptr) pf_cs_ = strata::gpu::stream_create();
    if (pf_ready_ev_ == nullptr) (void) strata::gpu::event_create(&pf_ready_ev_);
    if (pf_done_ev_ == nullptr) (void) strata::gpu::event_create(&pf_done_ev_);
    if (pf_cs_ == nullptr || pf_ready_ev_ == nullptr || pf_done_ev_ == nullptr ||
        !strata::gpu::alloc_device(&pf_arena_, (size_t) sz.used)) {
        if (pf_arena_ != nullptr) { strata::gpu::free(pf_arena_); pf_arena_ = nullptr; }
        pf_oom_ = true;
        return false;
    }
    Bump b;
    b.base = static_cast<uint8_t*>(pf_arena_);
    carve_pf(b);
    return true;
}

bool Verifier::launch_qsa_prefetch(int64_t next_layer, int T, bool segmented, std::string& err) {
    using namespace strata::kernels;
    static const bool enabled = strata::env_auto("KV_PREFETCH") != 0;
    if (!enabled || pf_in_flight_ || g_ == nullptr || wt_ == nullptr || ss_ == nullptr || T <= 0 || T > max_t_)
        return true;
    // Non-segmented monolithic graphs spin on flag B on the GPU; waiting on pf_cs_ before flag B deadlocks,
    // and skipping pf_ready_ev_ also risks reading R_ before cs_ finishes writing it.
    if (!segmented || tp_degree_ > 1 || batch_rec_ || qsa_below_bound_ || mix_loader_ != nullptr) return true;
    const ModelGeometry& g = *g_;
    if (next_layer < lb_ || next_layer >= le_ || !is_qsa_layer(g, next_layer)) return true;
    int64_t qi = 0;
    for (int64_t j = 0; j < next_layer; ++j)
        if (is_qsa_layer(g, j)) ++qi;
    if (ss_->qsa_states == nullptr || qi < ss_->qsa_ord0 || qi >= ss_->qsa_ord0 + ss_->qsa_alloc) return true;
    const QsaState& st = ss_->qsa_states[(size_t) qi];
    if (st.kv_mode != 1 || !st.host.present() || st.map.page_table == nullptr) return true;
    const LayerView v(*wt_, next_layer);
    const WeightRef* wn = v.get("hc_attn_norm.weight");
    const WeightRef* wd = v.get("hc_attn_down.weight");
    const WeightRef* wu = v.get("hc_attn_up.weight");
    const WeightRef* wi = v.get("hc_attn_inject.weight");
    const WeightRef* wiq = v.get("indexer.q_proj.weight");
    const WeightRef* wiqn = v.get("indexer.q_norm.weight");
    if (!wn || !wd || !wu || !wi || !wiq || !wiqn) return true;
    if (!ensure_qsa_prefetch()) return true;
    if (segmented) {
        if (!strata::gpu::event_record(pf_ready_ev_, cs_) || !strata::gpu::stream_wait_event(pf_cs_, pf_ready_ev_))
            return true;
    }
    bool kv_mutated = false;
    try {
        pf_in_flight_ = true;
        pf_done_recorded_ = false;
        const int64_t N = g.n_embd, HC = g.hc, IQ = g.idx_q_heads, ID = g.idx_key_dim;
        const int64_t MT = max_t_;
        const QsaShapes s = shapes_of(g);
        for (int c0 = 0; c0 < T; c0 += kFusedGrMaxT) {
            const int c1 = std::min(T, c0 + kFusedGrMaxT);
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = c0; t < c1; ++t) {
                FusedGrArgs& a = fa[t - c0];
                a.R = R_ + (size_t) t * HC * N;
                a.R_out = pf_R_ + (size_t) t * HC * N;
                a.apply = false;
                a.bo_prev = nullptr;
                a.inj_prev = nullptr;
                a.w_norm = (const float*) wn->data;
                a.w_down = (const uint16_t*) wd->data;
                a.w_up = (const uint16_t*) wu->data;
                a.w_inject = (const uint16_t*) wi->data;
                if (wd->hc_q8 != nullptr && wu->hc_q8 != nullptr) {
                    a.q8_down = (const uint8_t*) wd->hc_q8;
                    a.q8_up = (const uint8_t*) wu->hc_q8;
                    a.hc_fmt = static_cast<HcQuantFmt>(wd->hc_q8_fmt);
                }
                a.eps = EPS;
                a.lo = pf_lo_ + (size_t) t * g.hc_lr;
                a.rs = pf_rs_ + (size_t) t * HC;
                a.inject_out = pf_inj_ + (size_t) t * HC;
                a.mixed = pf_mixed_ + (size_t) t * N;
                a.n_embd = (int) N;
                a.hc_lr = (int) g.hc_lr;
            }
            fused_gr_read_multi(fa, c1 - c0, pf_xn_ + (size_t) c0 * HC * N, pf_cs_);
        }
        if (wiq->bf16_q8 != nullptr && (N % 128) == 0)
            q8_rows_gemv_fp32_multi(pf_mixed_, N, (const uint8_t*) wiq->bf16_q8, pf_qidx_, IQ * ID, N, IQ * ID, T,
                                    pf_cs_);
        else
            bf16_gemv_fp32_mmvf_multi(pf_mixed_, N, (const uint16_t*) wiq->data, pf_qidx_, IQ * ID, N, IQ * ID, T,
                                      pf_cs_);
        const int32_t* pos_i = pos_ + MT * (g.n_head + g.n_head_kv);
        if (native_norm_rope_usable((int) ID, (int) s.n_rot)) {
            native_qsa_rms_norm_rope(pf_qidx_, (int) ID, (const float*) wiqn->data, pf_qidx_, (int) (T * IQ), (int) ID,
                                     (int) s.n_rot, EPS, rope_scaling(), pos_i, pf_cs_);
        } else {
            native_qsa_rms_norm_weighted(pf_qidx_, (const float*) wiqn->data, pf_qidx_, (int) ID, (int) (T * IQ), EPS,
                                         pf_cs_);
            native_rope_apply(pf_qidx_, pf_qidx_, (int) (T * IQ), (int) ID, (int) s.n_rot, rope_scaling(), pos_i,
                              pf_cs_);
        }
        if (use_tw_ && st.twindex != nullptr && st.twindex_layer >= 0) {
            st.twindex->select_const_steps(st.twindex_layer, st.idx_dead, pf_qidx_, step_, T, cap_, s, pf_sel_, pf_cs_);
        } else {
            static const bool idx_q8_on = strata::env_auto("QSA_IDX_Q8") != 0;
            const bool has_idx_q8 = idx_q8_on && st.idx_pooled_q8 != nullptr && st.idx_pooled_q8_s != nullptr &&
                                    st.idx_dead_q8 != nullptr && st.idx_dead_q8_s != nullptr;
            const int64_t qsa_ab = qsa_slm_bound_ ? std::min<int64_t>(max_blocks_, 4096) : -1;
            if (T > 1 && has_idx_q8)
                qsa_block_scores_rows_q8(st.idx_pooled_q8, st.idx_pooled_q8_s, st.idx_dead_q8, st.idx_dead_q8_s,
                                         pf_qidx_, step_, T, max_blocks_, s, pf_scores_, pf_cs_, qsa_ab);
            else if (T > 1)
                qsa_block_scores_rows(st.idx_pooled, st.idx_dead, pf_qidx_, step_, T, max_blocks_, s, pf_scores_,
                                      pf_cs_);
            else if (has_idx_q8)
                qsa_block_scores_q8(st.idx_pooled_q8, st.idx_pooled_q8_s, st.idx_dead_q8, st.idx_dead_q8_s, pf_qidx_,
                                    step_, T, max_blocks_, s, pf_scores_, pf_cs_, qsa_ab);
            else
                qsa_block_scores(st.idx_pooled, st.idx_dead, pf_qidx_, step_, T, max_blocks_, s, pf_scores_, pf_cs_,
                                 qsa_ab);
            qsa_block_topk(pf_scores_, step_, T, max_blocks_, cap_, s, pf_sel_, pf_cs_, qsa_ab);
        }
        kv_mutated = true;
        kv_stream_prefetch(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), pf_sel_, step_, T, cap_, s, pf_cs_);
        if (segmented) pf_done_recorded_ = strata::gpu::event_record(pf_done_ev_, pf_cs_);
        return true;
    } catch (const std::exception& e) {
        const bool synced = (pf_cs_ == nullptr) || strata::gpu::stream_sync(pf_cs_);
        pf_in_flight_ = false;
        pf_done_recorded_ = false;
        if (kv_mutated || !synced) {
            err = std::string("verify: QSA prefetch failed mid-launch: ") + e.what();
            return false;
        }
        return true;
    }
}

bool Verifier::wait_qsa_prefetch_stream(std::string& err) {
    if (!pf_in_flight_) return true;
    bool ok = false;
    if (pf_done_recorded_ && pf_done_ev_ != nullptr && cs_ != nullptr) {
        ok = strata::gpu::stream_wait_event(cs_, pf_done_ev_);
    }
    if (!ok && pf_cs_ != nullptr) {
        ok = strata::gpu::stream_sync(pf_cs_);
    }
    pf_in_flight_ = false;
    pf_done_recorded_ = false;
    if (!ok) {
        err = std::string("verify: QSA prefetch stream sync failed: ") + strata::gpu::last_error();
    }
    return ok;
}

bool Verifier::wait_qsa_prefetch_host(std::string& err) {
    if (!pf_in_flight_) return true;
    const bool ok = (pf_cs_ == nullptr) || strata::gpu::stream_sync(pf_cs_);
    pf_in_flight_ = false;
    pf_done_recorded_ = false;
    if (!ok) {
        err = std::string("verify: QSA prefetch host sync failed: ") + strata::gpu::last_error();
    }
    return ok;
}

bool Verifier::ensure_batch_scratch(int batch_t, std::string& err) {
    const int want_t = std::clamp(batch_t, 1, max_t_);
    bool moved_xq = false;
    if (dyn_scratch_ && xq_dyn_.batch_cap() < want_t) {
        if (cs_ != nullptr && !strata::gpu::stream_sync(cs_)) {
            err = std::string("verify: sync before dynamic MMVQ scratch resize failed: ") + strata::gpu::last_error();
            return false;
        }
        const size_t need = strata::kernels::native_q8_1_bytes(max_in_, want_t);
        if (!xq_dyn_.ensure(need, err, &moved_xq)) {
            err = "verify dynamic MMVQ scratch: " + err;
            return false;
        }
        xq_ = xq_dyn_.data();
        xq_dyn_.set_batch_cap(want_t);
    }
    bool moved_win = false;
    if (mix_loader_ == nullptr && !win_.ensure_batch_scratch(want_t, err, &moved_win)) return false;
    if (moved_xq || moved_win) {
        // Invalidate all graphs including tree_exec_ and bypass_bank_.* (v5 §2.2.1 V4M02).
        drop_all_graphs();
    }
    return true;
}

void Verifier::release_gpu_waits() {
    win_.release_async();
    if (h_ple_flag_ != nullptr) {
        *(volatile uint32_t*) h_ple_flag_ = 1u << 30;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    if (next_ != nullptr) next_->release_gpu_waits();
}

bool Verifier::was_released() const {
    return win_.was_released() || (next_ != nullptr && next_->was_released());
}

bool Verifier::redo_safe(int T) const {
    return tp_degree_ <= 1 && !(T == 1 && !batch_rec_ && !always_publish_ && one_token_self_commit());
}

bool Verifier::recover_after_release(std::string& err) {
    if (!win_.was_released()) return next_ == nullptr || next_->recover_after_release(err);
    const OnDevice on_device(device_);
    if (pf_cs_ != nullptr) (void) strata::gpu::stream_sync(pf_cs_);
    pf_in_flight_ = false;
    pf_done_recorded_ = false;
    if (!win_.recover_after_release(cs_, err)) return false;
    if (g_ != nullptr && ss_ != nullptr) {
        const strata::kernels::QsaShapes s = shapes_of(*g_);
        const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim;
        int64_t qi = 0;
        for (int64_t l = 0; l < lb_; ++l)
            if (is_qsa_layer(*g_, l)) ++qi;
        for (int64_t l = lb_; l < le_; ++l) {
            if (!is_qsa_layer(*g_, l)) continue;
            if (ss_->qsa_states != nullptr && ss_->qsa_states[qi].idx_tail != nullptr && tail_snap_ != nullptr) {
                strata::kernels::copy_from_mapped(ss_->qsa_states[qi].idx_tail, tail_snap_ + (size_t) qi * TS, TS,
                                                  cs_);
            }
            ++qi;
        }
        if (ss_->ple.ready() && ple_stage() && redo_hist_ != nullptr && window_redo_on()) {
            const int64_t HS = (int64_t) strata::kernels::NG_HIST * g_->hc_dim();
            strata::kernels::copy_from_mapped(ss_->ple.hist, redo_hist_, HS, cs_);
        }
        if (!strata::gpu::stream_sync(cs_)) {
            err = std::string("verify: restoring state after release failed: ") + strata::gpu::last_error();
            return false;
        }
    }
    return next_ == nullptr || next_->recover_after_release(err);
}

bool Verifier::capture(int T, std::string& err) {
    if (!ensure_batch_scratch(T, err)) return false;
    if (exec_[T] != nullptr || !segs_[T].empty()) return true;
    int freed_sizes = 0;
    if (!window_fits(T)) {
        if (!evict_windows_for(T, freed_sizes, err)) return false;
    }
    for (;;) {
        size_t free0 = 0;
        {   // said before the capture: a process that exits inside it leaves this line as the trace (upstream 0f931943)
            size_t total_b = 0;
            if (strata::gpu::mem_info(&free0, &total_b))
                std::fprintf(stderr, "xestrata verify: capturing the %d-token window (%zu MiB of VRAM free)\n", T, free0 >> 20);
        }
        if (!strata::gpu::begin_capture(cs_)) {
            err = "verify: begin capture failed";
            return false;
        }
        std::string rerr;
        bool ok = false;
        seg_out_ = &segs_[T];
        try {
            ok = record_window(T, cs_, rerr);
        } catch (const std::exception& e) {
            rerr = std::string("verify: window capture: ") + e.what();
        }
        seg_out_ = nullptr;
        if (!ok) {
            strata::gpu::abandon_capture(cs_);
            for (auto* e : segs_[T]) strata::gpu::graph_destroy(e);
            segs_[T].clear();
            err = rerr;
            return false;
        }
        strata::gpu::Graph* last = nullptr;
        if (strata::gpu::end_capture(cs_, &last)) {
            if (freed_sizes > 0)
                std::fprintf(stderr, "xestrata verify: no VRAM for the %d-token window graph: freed the graphs of %d "
                                     "other window sizes (they are captured again when used; a larger "
                                     "--vram-reserve-mib or --vram-reserve-later-mib keeps them)\n", T, freed_sizes);
            if (win_.segmented()) segs_[T].push_back(last);
            else exec_[T] = last;
            exec_tw_[T] = use_tw_ ? int8_t{1} : (qsa_below_bound_ ? int8_t{2} : (qsa_slm_bound_ ? int8_t{3} : int8_t{0}));
            if (strata::env_get("VERIFY_NODES") != nullptr)   // what the window graph holds (SYCL names no kernels)
                std::fprintf(stderr, "xestrata verify: the %d-token window graph has %zu nodes\n", T,
                             strata::gpu::graph_nodes(win_.segmented() ? segs_[T].back() : exec_[T]));
            const bool synced = strata::gpu::stream_sync(cs_);
            std::fprintf(stderr, "xestrata verify: captured the %d-token window (sync %s)\n", T,
                         synced ? "ok" : strata::gpu::last_error());
            // Skip the initial T=1 capture when estimating per-graph VRAM: its first run absorbs one-time driver
            // kernel/pool initialization (up to ~500 MiB on Level Zero) rather than marginal graph size.
            if (T > 1) graph_free0_ = free0;
            return true;
        }
        for (auto* e : segs_[T]) strata::gpu::graph_destroy(e);
        segs_[T].clear();
        const std::string cap_err = std::string("verify: end capture: ") + strata::gpu::last_error();
        // #3702: free another window size's graph and retry once per evicted victim
        bool evicted = false;
        std::string eerr;
        if (!evict_window_graph(T, evicted, eerr)) { err = eerr; return false; }
        if (!evicted) { err = cap_err; return false; }
        ++freed_sizes;
    }
}

bool Verifier::all_resident() const {
    if (mix_loader_ != nullptr) return mix_loader_->decode_mapped_for_t(1);
    const int64_t ne = g_->n_expert;
    for (int64_t i = lb_ * ne; i < le_ * ne; ++i)
        if (hits_.h_res[i] < 0) return false;
    return true;
}

bool Verifier::capture_res(int T, std::string& err) {
    if (!ensure_batch_scratch(T, err)) return false;
    if (exec_res_[T] != nullptr) return true;
    int freed_sizes = 0;
    if (!window_fits(T)) {
        if (!evict_windows_for(T, freed_sizes, err)) return false;
    }
    for (;;) {
        if (!strata::gpu::begin_capture(cs_)) {
            err = "verify: begin capture failed";
            return false;
        }
        std::string rerr;
        bool ok = false;
        recording_res_ = true;
        try {
            ok = record_window(T, cs_, rerr);
        } catch (const std::exception& e) {
            rerr = std::string("verify: window capture: ") + e.what();
        }
        recording_res_ = false;
        if (!ok) {
            strata::gpu::abandon_capture(cs_);
            err = rerr;
            return false;
        }
        if (strata::gpu::end_capture(cs_, &exec_res_[T])) {
            if (freed_sizes > 0) {
                graph_tight_ = true;
                std::fprintf(stderr, "xestrata verify: no VRAM for the %d-token resident window graph: freed the graphs "
                                     "of %d other window sizes\n", T, freed_sizes);
            }
            exec_res_tw_[T] = use_tw_ ? int8_t{1} : (qsa_below_bound_ ? int8_t{2} : (qsa_slm_bound_ ? int8_t{3} : int8_t{0}));
            const bool synced = strata::gpu::stream_sync(cs_);
            std::fprintf(stderr, "xestrata verify: captured the %d-token window with every expert resident (sync %s)\n", T,
                         synced ? "ok" : strata::gpu::last_error());
            return true;
        }
        const std::string cap_err = std::string("verify: end capture: ") + strata::gpu::last_error();
        bool evicted = false;
        std::string eerr;
        if (!evict_window_graph(T, evicted, eerr)) { err = eerr; return false; }
        if (!evicted) { err = cap_err; return false; }
        graph_tight_ = true;
        ++freed_sizes;
    }
}

bool Verifier::prepare_resident_graphs(int max_t, int64_t pos0, std::string& err) {
    if (ss_ == nullptr || g_ == nullptr || eager_graph_ || !res_graph_ || !all_resident()) return true;
    // Capture the small commit graph(s) first so tight-VRAM GPUs never starve commit capture after window graphs.
    if (!capture_commit(err)) return false;
    if (defer_ok() && !capture_commit(err, true)) return false;
    const int cap_t = (mix_loader_ != nullptr) ? mix_loader_->decode_mapped_max_t() : max_t_;
    const int hi = std::clamp(std::min(max_t, cap_t), 0, max_t_);
    if (hi <= 0) return true;
    // Capture anchor sizes first (T=1, T=6 when hi>=6, T=(hi+1)/2, T=hi) so tight-VRAM GPUs retain the
    // high-throughput mid-block speculative widths (T=4..6) before hitting the headroom guard instead of snapping
    // every decode round up to T=8.
    int order[strata::kernels::kWindowMaxT] = {};
    int n_ord = 0;
    auto push_t = [&](int t) {
        if (t < 1 || t > hi) return;
        for (int i = 0; i < n_ord; ++i)
            if (order[i] == t) return;
        order[n_ord++] = t;
    };
    push_t(1);
    if (hi >= 6) push_t(6);
    push_t((hi + 1) / 2);
    push_t(hi);
    for (int t = hi - 1; t >= 2; --t) push_t(t);
    for (int idx = 0; idx < n_ord; ++idx) {
        const int T = order[idx];
        const bool kv_cpu_split = qsa_kv_vram() > 0 && (pos0 + T) > qsa_kv_vram() &&
                                  ss_->qsa_states[ss_->qsa_primary()].kv_mode == 2 &&
                                  ss_->qsa_states[ss_->qsa_primary()].host.present();
        if (kv_cpu_split) continue;
        // Stop precapturing once remaining free VRAM is tight (< 256 MiB) so small-VRAM GPUs retain headroom for
        // runtime scratch and avoid OOM / recapture thrashing.
        size_t free_b = 0, total_b = 0;
        if (T > 1 && (!window_fits(T) || (strata::gpu::mem_info(&free_b, &total_b) && free_b < ((size_t) 256 << 20)))) {
            graph_tight_ = true;
            break;
        }
        if (!ensure_batch_scratch(T, err)) return false;
        if (!prepare_twindex_graph(T, pos0, true, err)) return false;
        if (!capture_res(T, err)) return false;
    }
    return true;
}

bool Verifier::stage_qsa_below_bound(int64_t max_n_kv, bool want_tw) const {
    if (want_tw || g_ == nullptr || ss_ == nullptr) return false;
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    if (!strata::kernels::qsa_below_exact_bound(max_n_kv, s)) return false;
    bool has_qsa = false;
    for (int64_t l = 0; l < le_; ++l) {
        if (!is_qsa_layer(*g_, l)) continue;
        if (l >= lb_) has_qsa = true;
    }
    return has_qsa;
}

bool Verifier::batch_qsa_below_bound(const int* rows, int S, const int64_t* pos) const {
    if (g_ == nullptr || S <= 0) return false;
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    if (!strata::kernels::qsa_rows_below_exact_bound(pos, S, s)) return false;
    bool has_qsa = false;
    int64_t qi = 0;
    for (int64_t l = 0; l < le_; ++l) {
        if (!is_qsa_layer(*g_, l)) continue;
        if (l >= lb_) {
            has_qsa = true;
            for (int t = 0; t < S; ++t) {
                const QsaState& sx = slots_[(size_t) rows[t]]->qsa_states[qi];
                if (sx.twindex != nullptr && sx.twindex_layer >= 0) return false;
            }
        }
        ++qi;
    }
    return has_qsa;
}

bool Verifier::stage_qsa_slm_bound(int64_t max_n_kv, bool want_tw, bool want_below) const {
    if (want_tw || want_below || g_ == nullptr || ss_ == nullptr || max_blocks_ <= 4096) return false;
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    if (s.idx_block <= 0) return false;
    const int64_t n_blocks = (max_n_kv / s.idx_block) + 1;
    return max_n_kv > 0 && n_blocks <= 4096;
}

bool Verifier::prepare_twindex_graph(int T, int64_t pos0, bool res, std::string& err) {
    const auto& tw = ss_->twindex;
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const bool has_tw = tw != nullptr && tw->ready();
    const bool want_tw = has_tw && tw->should_select(pos0 + T, T, s.idx_top_k);
    const bool want_below = stage_qsa_below_bound(pos0 + T, want_tw);
    const bool want_slm = stage_qsa_slm_bound(pos0 + T, want_tw, want_below);
    use_tw_ = want_tw;
    qsa_below_bound_ = want_below;
    qsa_slm_bound_ = want_slm;
    const int8_t target = want_tw ? int8_t{1} : (want_below ? int8_t{2} : (want_slm ? int8_t{3} : int8_t{0}));
    if (res) {
        if (exec_res_[T] != nullptr && exec_res_tw_[T] != target) {
            if (!wait_commit(err)) return false;
            if (!strata::gpu::stream_sync(cs_)) {
                err = std::string("verify: QSA mode switch sync: ") + strata::gpu::last_error();
                return false;
            }
            strata::gpu::graph_destroy(exec_res_[T]);
            exec_res_[T] = nullptr;
            exec_res_tw_[T] = -1;
            if (want_tw)
                std::fprintf(stderr,
                             "xestrata verify: twindex switched on for %d-token resident window at pos %lld "
                             "(%lld blocks >= %lld)\n",
                             T, (long long) pos0, (long long) ((pos0 + T) / 4), (long long) tw->runtime_threshold(T));
        }
    } else {
        if ((exec_[T] != nullptr || !segs_[T].empty()) && exec_tw_[T] != target) {
            if (!wait_commit(err)) return false;
            if (!strata::gpu::stream_sync(cs_)) {
                err = std::string("verify: QSA mode switch sync: ") + strata::gpu::last_error();
                return false;
            }
            if (exec_[T] != nullptr) {
                strata::gpu::graph_destroy(exec_[T]);
                exec_[T] = nullptr;
            }
            for (auto* e : segs_[T]) strata::gpu::graph_destroy(e);
            segs_[T].clear();
            exec_tw_[T] = -1;
            if (want_tw)
                std::fprintf(stderr,
                             "xestrata verify: twindex switched on for %d-token window at pos %lld "
                             "(%lld blocks >= %lld)\n",
                             T, (long long) pos0, (long long) ((pos0 + T) / 4), (long long) tw->runtime_threshold(T));
        }
    }
    return true;
}

void Verifier::switch_to_eager(const char* stage, const std::string& reason) {
    if (!eager_fallback_logged_) {
        std::fprintf(stderr, "xestrata verify: %s failed (%s); falling back to eager window execution "
                             "(set XESTRATA_VERIFY_EAGER=1 to skip command graphs from start)\n",
                     stage, reason.c_str());
        eager_fallback_logged_ = true;
    }
    eager_graph_ = true;
    df_branch_ = false;
    res_branch_ = false;
    fetch_branch_ = false;
    graph_free0_ = 0;
    if (cs_ != nullptr) (void) strata::gpu::stream_sync(cs_);
    for (int t = 1; t <= strata::kernels::kWindowMaxT; ++t) {
        if (exec_[t] != nullptr) {
            strata::gpu::graph_destroy(exec_[t]);
            exec_[t] = nullptr;
        }
        for (auto* e : segs_[t]) strata::gpu::graph_destroy(e);
        segs_[t].clear();
        if (exec_res_[t] != nullptr) {
            strata::gpu::graph_destroy(exec_res_[t]);
            exec_res_[t] = nullptr;
        }
        exec_tw_[t] = -1;
        exec_res_tw_[t] = -1;
    }
    if (commit_exec_ != nullptr) {
        strata::gpu::graph_destroy(commit_exec_);
        commit_exec_ = nullptr;
    }
    if (commit_def_exec_ != nullptr) {
        strata::gpu::graph_destroy(commit_def_exec_);
        commit_def_exec_ = nullptr;
    }
    for (auto& e : tree_exec_)
        if (e.g) strata::gpu::graph_destroy(e.g);
    tree_exec_.clear();
}

bool Verifier::record_commit(std::string& err, bool defer) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_state_slots =
        gdn_recurrent_slots((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, ss.gdn_state_bf16);
    const uint64_t gdn_floats = gdn_state_slots + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * g.hc_dim();
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // STRATA_COMMIT_BATCH (default on; =0 keeps the per-layer loop, upstream 6f3e3810): every GDN layer's conv
        // history and state in two launches, and every QSA layer's tail restore and indexer append in one, instead of
        // two or three per layer.  The same arithmetic per layer, bitwise.  The commit runs between a window and the
        // draft round.
        static const bool commit_batch = [] {
            const char* e = strata::env_get("COMMIT_BATCH");
            return e == nullptr || std::strtol(e, nullptr, 10) != 0;
        }();
        const bool loop_on = strata::kernels::flash_loop::adapter().loaded() && !bypass_loaded_;
        const bool commit_batch_eff = commit_batch && !loop_on;   // the batched commit walks layers, not the schedule
        bool gdn_batched = false, qsa_batched = false;
        if (commit_batch_eff || (defer && !loop_on)) {
            int64_t n_gdn = 0;
            for (int64_t l = lb_; l < le_ && ok; ++l)   // the per-layer loop's check of each layer's ssm_norm.weight
                if (!is_qsa_layer(g, l)) {
                    ++n_gdn;
                    ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
                }
            if (ok && n_gdn > 0 && defer) {   // the state is the next window's (set_gdn_defer)
                gdn_commit_layers_deferred(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) gdn_state_slots, qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, pend_h_ + (size_t) gdn_index * MT * C,
                    pend_g_ + (size_t) gdn_index * MT * HV, pend_b_ + (size_t) gdn_index * MT * HV, pend_n_, cs_);
                gdn_batched = true;
            } else if (ok && n_gdn > 0)
                gdn_batched = gdn_commit_layers(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) gdn_state_slots, qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, cs_, ss.gdn_state_bf16);
        }
        const bool tp_skip_idx_commit = (tp_degree_ > 1 && tp_rank_ > 0);
        if (tp_skip_idx_commit) qsa_batched = true;
        if (!tp_skip_idx_commit && commit_batch_eff && ok) {
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                if (nq >= QsaIndexerLayers::kMax || (mc >= 0 && st.max_cells != mc)) { fits = false; break; }
                mc = st.max_cells;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail;
                il.dead[nq] = st.idx_dead;
                il.pooled[nq] = st.idx_pooled;
                il.block_pos[nq] = st.idx_block_pos;
                il.pooled_q8[nq] = st.idx_pooled_q8;
                il.pooled_q8_s[nq] = st.idx_pooled_q8_s;
                il.dead_q8[nq] = st.idx_dead_q8;
                il.dead_q8_s[nq] = st.idx_dead_q8_s;
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                if (ss.twindex && ss.twindex->ready()) {
                    int64_t tw_layers[QsaIndexerLayers::kMax] = {};
                    for (int i = 0; i < nq; ++i) tw_layers[i] = qsa_index + i;
                    ss.twindex->compress_steps_layers(tw_layers, nq, commit_ + 2, 1, (int) MT, mc, cs_);
                }
                qsa_batched = true;
            }
        }
        const auto commit_plan = strata::kernels::flash_loop::schedule(g.n_layers, g.qsa_interval, lb_, le_, bypass_loaded_);
        for (size_t sidx = 0; sidx < commit_plan.size() && ok; ++sidx) {
            const strata::kernels::flash_loop::Step& stp = commit_plan[sidx];
            const int64_t l = stp.layer;
            const LayerView v(*wt_, l);
            if (is_qsa_layer(g, l) ? qsa_batched : gdn_batched) {
                ++(is_qsa_layer(g, l) ? qsa_index : gdn_index);
            } else if (!is_qsa_layer(g, l)) {
                const int64_t gi = loop_on ? stp.gdn_slot : gdn_index;
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + gdn_state_slots;
                const float* qkv = qkv_L_ + (size_t) gi * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gi * MT * C, (int) C, gate_L_ + (size_t) gi * MT * HV,
                                    beta_L_ + (size_t) gi * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                    (int) MT, nullptr, nullptr, nullptr,
                                    ss.gdn_state_bf16);   // the state only: no token's output is read (upstream 22abb92d)
                ++gdn_index;
            } else {
                const int64_t qi = loop_on ? stp.qsa_slot : qsa_index;
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qi * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                           st.idx_pooled_q8, st.idx_pooled_q8_s, st.idx_dead_q8, st.idx_dead_q8_s};
                native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qi * MT * ID, commit_ + 2, 1, (int) MT, 0,
                                                (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                rope_scaling(), cs_);
                if (st.twindex != nullptr && st.twindex_layer >= 0)
                    st.twindex->compress_steps(st.twindex_layer, commit_ + 2, 1, (int) MT, st.max_cells, cs_);
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    return ok;
}

bool Verifier::capture_commit(std::string& err, bool defer) {
    strata::gpu::Graph*& exec = defer ? commit_def_exec_ : commit_exec_;
    if (exec != nullptr) return true;
    if (!strata::gpu::begin_capture(cs_)) {
        err = "verify: begin commit capture failed";
        return false;
    }
    if (!record_commit(err, defer)) {
        strata::gpu::abandon_capture(cs_);
        return false;
    }
    if (!strata::gpu::end_capture(cs_, &exec)) {
        err = std::string("verify: commit capture: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    using namespace strata::kernels;
    if (ss_ == nullptr || g_ == nullptr) { err = "verify: run before init"; return false; }
    if (ss_->is_corrupt()) {
        err = "verify: session is corrupt (" + ss_->corrupt_reason() + ")";
        return false;
    }
    if (tp_degree_ > 1 && tp_rank_ == 0 && !tp_internal_call_) {
        return run_tp(T, tokens, pos0, pool, user, out, err);
    }
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) {
        err = "verify: the window runs past the context";
        return false;
    }
    if (rt_dump_ || rt_replay_) {   // RouteTrace: a window whose position does not pass the last one's begins a request
        if (pos0 <= rt_pos0_) ++rt_req_;
        rt_pos0_ = pos0;
        if (rt_replay_ && !route_trace().fill(rt_req_, pos0, T, lb_, le_, ss.k, max_t_, h_rpl_ids_, h_rpl_w_, err))
            return false;
    }
    if (!ensure_batch_scratch(T, err)) return false;
    const bool kv_cpu_split = qsa_kv_vram() > 0 && (pos0 + T) > qsa_kv_vram() &&
                              ss.qsa_states[ss.qsa_primary()].kv_mode == 2 &&
                              ss.qsa_states[ss.qsa_primary()].host.present();
    bool run_eager = eager_graph_ || kv_cpu_split ||
                     (mix_loader_ != nullptr && (!mix_loader_->decode_mapped_for_t(T) || !res_graph_));
    bool res = !run_eager && res_graph_ &&
               (mix_loader_ != nullptr ? mix_loader_->decode_mapped_for_t(T) : all_resident());
    if (!run_eager) {
        if (!prepare_twindex_graph(T, pos0, res, err)) return false;
    } else {
        const auto& tw = ss.twindex;
        const bool want_tw = tw != nullptr && tw->ready() && tw->should_select(pos0 + T, T, shapes_of(g).idx_top_k);
        use_tw_ = want_tw;
        qsa_below_bound_ = stage_qsa_below_bound(pos0 + T, want_tw);
        qsa_slm_bound_ = stage_qsa_slm_bound(pos0 + T, want_tw, qsa_below_bound_);
    }
    captured_last_ = !run_eager && (res ? exec_res_[T] == nullptr : exec_[T] == nullptr && segs_[T].empty());
    const bool need_commit_cap = !run_eager && (commit_exec_ == nullptr || (defer_ok() && commit_def_exec_ == nullptr));
    last_capture_ms_ = 0.0;
    if (captured_last_ || need_commit_cap) {
        const Clock::time_point tc0 = Clock::now();
        if (!run_eager && !(res ? capture_res(T, err) : capture(T, err))) {
            switch_to_eager("window capture", err);
            err.clear();
            run_eager = true;
            res = false;
            captured_last_ = false;
        }
        if (!run_eager && (!capture_commit(err) || (defer_ok() && !capture_commit(err, true)))) {
            switch_to_eager("commit capture", err);
            err.clear();
            run_eager = true;
            res = false;
            captured_last_ = false;
        }
        last_capture_ms_ = ms_since(tc0);
    }
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + (size_t) t * kStepCount, pos0 + t, s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) (pos0 + t);
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) (pos0 + t);
    }
    stage_loop_cd_omega(T, tokens);
    const bool do_ple = ss.ple.ready() && ple_stage();
    const bool ple_late = do_ple && !run_eager &&
                          ((mix_loader_ == nullptr) ? (win_.served_flag() != nullptr) : (m_ple_flag_ != nullptr)) &&
                          lb_ == 0 && (!res || strata::gpu::graph_branches_may_wait_for_host());   // read after launch (record_window's ple_late)
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + (size_t) t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(ple_rows + (size_t) t * PLE_N_HEADS);   // the rows the drafter did not read ahead
        }
        if (!ple_late && !ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
    }
    if (mix_loader_ == nullptr) win_.reset();
    else if (h_ple_flag_ != nullptr) {
        *(volatile uint32_t*) h_ple_flag_ = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    ms_host += ms_since(t0);
    last_win_wait_ms_ = 0.0;
    last_win_pool_ms_ = 0.0;
    if (do_ple && redo_hist_ != nullptr && window_redo_on()) {
        const int64_t HS = (int64_t) NG_HIST * g.hc_dim();
        copy_from_mapped(redo_hist_, ss.ple.hist, HS, cs_);
    }
    auto exec_eager_window = [&]() -> bool {
        const bool eager_res = !kv_cpu_split && mix_loader_ == nullptr && res_graph_ && all_resident();
        eager_kv_split_ = kv_cpu_split;
        eager_pool_ = (mix_loader_ == nullptr && !eager_res) ? pool : nullptr;
        eager_user_ = (mix_loader_ == nullptr && !eager_res) ? user : nullptr;
        recording_res_ = eager_res;
        const bool ok_eager = record_window(T, cs_, err);
        recording_res_ = false;
        eager_pool_ = nullptr;
        eager_user_ = nullptr;
        eager_kv_split_ = false;
        return ok_eager;
    };
    // T=1 self-commit windows use the lighter gdn_step_norm_multi kernel (no pending-row read), so flush any stashed
    // GDN rows from a preceding multi-token window before launching a self-commit T=1 window.
    const bool will_self_commit = T == 1 && !always_publish_ && one_token_self_commit();
    if (will_self_commit && gdn_pend_ && !flush_gdn(err)) return false;
    if (le_ < g.n_layers && out_handoff_ != nullptr && !out_handoff_->before_pack(0, T, err)) {
        ss.mark_corrupt(err);
        return false;
    }
    if (run_eager) {
        if (!exec_eager_window()) { ss.mark_corrupt(err); return false; }
        gdn_pend_ = false;   // the window runs the stashed GDN rows (set_gdn_defer)
    } else {
    VDBG("staged; launching\n");
    const bool le = strata::gpu::graph_launch(res ? exec_res_[T] : win_.segmented() ? segs_[T][0] : exec_[T], cs_,
                                              res ? nullptr : win_.wait_event());
    if (!le) {
        switch_to_eager("window graph launch", strata::gpu::last_error());
        run_eager = true;
        if (ple_late && !ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
        if (mix_loader_ == nullptr) win_.reset();
        if (!exec_eager_window()) { ss.mark_corrupt(err); return false; }
        gdn_pend_ = false;
    } else {
    gdn_pend_ = false;   // the window runs the stashed GDN rows (set_gdn_defer)
    if (!res) win_.mark_launched();   // wait_ring reads DEVICE_LOST from the launch's own event (#78)
    (void) strata::gpu::stream_idle(cs_);
    VDBG("launched\n");
    if (ple_late) {   // while the GPU runs layer 0; layer 1 waits for ple_flag >= 1
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
            // the window is running: an empty plan and every flag raised let it finish before the error returns
            if (mix_loader_ == nullptr) {
                win_.release(cs_);
            } else if (h_ple_flag_ != nullptr) {
                *(volatile uint32_t*) h_ple_flag_ = 1;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                strata::gpu::stream_sync(cs_);
            }
            return false;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (res) {
            if (mix_loader_ == nullptr) win_.signal_served(1);
            else if (h_ple_flag_ != nullptr) {
                *(volatile uint32_t*) h_ple_flag_ = 1;
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }
        }
        ms_host += ms_since(tp);
    }
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const auto run_plan = strata::kernels::flash_loop::schedule(g.n_layers, g.qsa_interval, lb_, le_, bypass_loaded_);
    struct PfPoolWrap {
        PoolMultiFn orig = nullptr;
        void* orig_user = nullptr;
        Verifier* self = nullptr;
        bool sync_pf = false;
        bool sync_ok = true;
        std::string* err = nullptr;
    };
    auto pf_pool_trampoline = [](void* u, const float* x_f, const int32_t* ids, const float* w, int64_t n_tok,
                                 int64_t k_used, float* out, int64_t tb_in, int64_t layer) {
        auto* wrap = static_cast<PfPoolWrap*>(u);
        wrap->orig(wrap->orig_user, x_f, ids, w, n_tok, k_used, out, tb_in, layer);
        if (wrap->sync_pf && !wrap->self->wait_qsa_prefetch_host(*wrap->err)) wrap->sync_ok = false;
    };
    for (size_t k = 0; !res && k < run_plan.size() * (size_t) G; ++k) {   // the resident graph rings nothing
        const int64_t l = run_plan[k / (size_t) G].layer;
        const int grp = (int) (k % (size_t) G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        progress_at("verify window: waiting for the GPU to reach layer", l);
        if (!win_.wait_ring(want, cs_, "verify", l, err)) return false;
        const Clock::time_point b = Clock::now();
        VDBG("layer %lld rang\n", (long long) l);
        if (grp == G - 1 && (k / (size_t) G) + 1 < run_plan.size()) {
            const int64_t l_next = run_plan[(k / (size_t) G) + 1].layer;
            if (!launch_qsa_prefetch(l_next, T, win_.segmented(), err)) {
                ss.mark_corrupt(err);
                win_.release(cs_);
                return false;
            }
        }
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        PfPoolWrap pf_wrap{pool, user, this, !win_.segmented() && pf_in_flight_, true, &err};
        PoolMultiFn call_pool = pf_wrap.sync_pf ? static_cast<PoolMultiFn>(pf_pool_trampoline) : pool;
        void* call_user = pf_wrap.sync_pf ? static_cast<void*>(&pf_wrap) : user;
        if (!win_.answer(want, grp, G, tb, n, l, call_pool, call_user, err) || !pf_wrap.sync_ok) {
            std::string pf_cleanup_err;
            (void) wait_qsa_prefetch_host(pf_cleanup_err);
            ss.mark_corrupt(err);
            win_.release(cs_);
            return false;
        }
        VDBG("layer %lld served\n", (long long) l);
        progress_tick();
        if (win_.segmented() && !wait_qsa_prefetch_stream(err)) {
            ss.mark_corrupt(err);
            win_.release(cs_);
            return false;
        }
        // the PCIe share's copies too, then the next segment
        if (win_.segmented() && !win_.next_segment(want, segs_[T][(size_t) k + 1], cs_, "verify", l, err)) return false;
        const double dw = std::chrono::duration<double, std::milli>(b - a).count();
        const double dp = ms_since(b);
        ms_wait += dw;
        ms_pool += dp;
        last_win_wait_ms_ += dw;
        last_win_pool_ms_ += dp;
    }
    if (!wait_qsa_prefetch_host(err)) {
        ss.mark_corrupt(err);
        win_.release(cs_);
        return false;
    }
    }
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    if (lb_ > 0 && in_handoff_ != nullptr && !in_handoff_->mark_rx_read_done(0, cs_, err)) {
        ss.mark_corrupt(err);
        return false;
    }
    const bool se = strata::gpu::stream_sync(cs_);
    if (!se) {
        err = std::string("verify: ") + strata::gpu::last_error();
        ss.mark_corrupt(err);
        return false;
    }
    if (mix_loader_ == nullptr && win_.was_released()) {
        ++windows;
        err = "verify: window GPU waits were released (WINDOW_REDO)";
        return false;
    }
    if (mix_loader_ == nullptr) {
        progress_at("verify window: waiting for the expert copies", (int64_t) T);
        win_.sync_copies();   // no host function of this window may raise flag B in the next one
    }
    if (rt_dump_) route_trace().write(rt_req_, pos0, T, lb_, le_, ss.k, max_t_, h_route_, h_rw_);
    if (prof_on_ && !run_eager && (groups_[T] <= 1)) {       // the window's GPU stage stamps
        strata::gpu::copy(prof_h_.data(), prof_, prof_h_.size() * 8);
        accumulate_profile(prof_h_.data());
    }
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        if (next_ == nullptr) {
            err = "verify: non-final stage missing next StageLink";
            ss.mark_corrupt(err);
            return false;
        }
        if (!next_->transfer_rows(0, T, err)) {
            ss.mark_corrupt(err);
            return false;
        }
        return next_->run(T, tokens, pos0, pool, out, err);
    }
    const bool split_bonus = bonus_sampling_on_ && T >= 2;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool bonus_sampled = split_bonus && !bonus_sampling_.greedy && bonus_sampling_.temperature > 0.0f;
    bool used_traversal = false;
    if (head_sampling_ && (sampled || bonus_sampled || split_bonus || hist_d_ != nullptr ||
                           sampling_.logit_bias != nullptr || sampling_.logit_bias_alt != nullptr ||
                           sampling_.allowed != nullptr)) {
        if (sampled && T > 1 && draft_dists_n_ > 0 && strata::core::draft_verify_traversal_active()) {
            if (!try_traversal_verify(T, tokens, pos0, out, err)) {
                if (!err.empty()) return false;
            } else {
                used_traversal = true;
            }
        }
        if (!used_traversal) {
            SamplerParams sp = sampling_;
            sp.counter = (uint64_t) pos0;
            const int32_t* main_hist = (hist_d_ != nullptr && hist_len_ > 0 && sp.penalty_last_n > 0) ? hist_d_ : nullptr;
            const int main_hlen = main_hist != nullptr ? hist_len_ : 0;
            if (split_bonus) {
                sample_tokens(head_logits_, T - 1, (int) n_vocab_, main_hist, main_hlen, sp, m_out_, cs_);
                SamplerParams bsp = bonus_sampling_;
                bsp.counter = (uint64_t) (pos0 + T - 1);
                bsp.logit_bias = sampling_.logit_bias;
                bsp.logit_bias_alt = sampling_.logit_bias_alt;
                bsp.logit_bias_alt_mask = (T - 1 < 64) ? ((sampling_.logit_bias_alt_mask >> (T - 1)) & 1ull) : 0ull;
                const size_t words = ((size_t) n_vocab_ + 31) / 32;
                bsp.allowed = allowed_on_ && allowed_device_ != nullptr
                                  ? allowed_device_ + (size_t) (T - 1) * words
                                  : nullptr;
                const int32_t* b_hist = (hist_d_ != nullptr && hist_len_ > 0 && bsp.penalty_last_n > 0)
                                            ? hist_d_ + (size_t) (T - 1) * hist_len_
                                            : nullptr;
                const int b_hlen = b_hist != nullptr ? hist_len_ : 0;
                sample_tokens(head_logits_ + (size_t) (T - 1) * n_vocab_, 1, (int) n_vocab_, b_hist, b_hlen, bsp,
                              m_out_ + (T - 1), cs_);
            } else {
                sample_tokens(head_logits_, T, (int) n_vocab_, main_hist, main_hlen, sp, m_out_, cs_);
            }
            if (!strata::gpu::stream_sync(cs_)) {   // m_out_ is the mapped h_out_: synced, it is readable
                err = "verify: the head sampling failed";
                return false;
            }
        }
    }
    draft_dists_n_ = 0;
    bonus_sampling_on_ = false;
    if (!used_traversal) {
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    }
    note_nonfinite(T, nullptr);
    if (static const bool dbg = strata::env_get("DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            strata::gpu::copy(h.data(), head_logits_, h.size() * 4);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "xestrata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    if (graph_free0_ > 0) {
        size_t free1 = 0, total_b = 0;
        if (strata::gpu::mem_info(&free1, &total_b) && free1 < graph_free0_) {
            const size_t delta = std::min<size_t>(graph_free0_ - free1, (size_t) 128 << 20);
            graph_bytes_max_ = std::max(graph_bytes_max_, delta);
        }
        graph_free0_ = 0;
    }
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::run_tp(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                      std::string& err) {
    using namespace strata::kernels;
    if (tp_group_ == nullptr || !tp_group_->initialized() || tp_ranks_ == nullptr ||
        static_cast<int>(tp_ranks_->size()) != tp_degree_) {
        err = "verify TP: collective group or rank table not initialized";
        return false;
    }
    if (tp_group_->aborted()) {
        err = "verify TP: collective group aborted: " + tp_group_->abort_reason();
        return false;
    }
    if (T < 1 || T > max_t_) { err = "verify TP: window size out of range"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) {
        err = "verify TP: the window runs past the context";
        return false;
    }
    const int N = tp_degree_;
    const int64_t H = g.n_embd;
    const int64_t HC = g.hc;
    const int64_t K = ss.k;
    const QsaShapes s = shapes_of(g);

    const bool want_tw = ss.twindex != nullptr && ss.twindex->ready() &&
                         ss.twindex->should_select(pos0 + T, T, s.idx_top_k);
    const bool want_below = stage_qsa_below_bound(pos0 + T, want_tw);
    const bool want_slm = stage_qsa_slm_bound(pos0 + T, want_tw, want_below);

    // Stage inputs on all N ranks identically (PLE gathered on Rank 0 only).
    const Clock::time_point t0 = Clock::now();
    std::array<gpu::Stream, CollectiveGroup::kMaxRanks> streams{};
    for (int r = 0; r < N; ++r) {
        Verifier* rk = (*tp_ranks_)[static_cast<size_t>(r)];
        if (rk == nullptr || rk->ss_ == nullptr || rk->g_ == nullptr) {
            err = "verify TP: null rank verifier";
            return false;
        }
        const OnDevice on_r(rk->device_);
        if (!rk->ensure_batch_scratch(T, err)) return false;
        rk->last_batch_ = false;
        rk->use_tw_ = want_tw;
        rk->qsa_below_bound_ = want_below;
        rk->qsa_slm_bound_ = want_slm;
        rk->captured_last_ = false;
        rk->last_capture_ms_ = 0.0;
        rk->last_t_ = T;
        rk->last_pos0_ = pos0;
        for (int t = 0; t < T; ++t) {
            rk->last_tokens_[t] = tokens[t];
            rk->h_tok_[t] = tokens[t];
            qsa_step_fill(rk->h_step_ + static_cast<size_t>(t) * kStepCount, pos0 + t, s);
            const ModelGeometry& rg = *rk->g_;
            for (int64_t h = 0; h < rg.n_head; ++h) rk->h_pos_[t * rg.n_head + h] = static_cast<int32_t>(pos0 + t);
            int32_t* pk = rk->h_pos_ + static_cast<size_t>(rk->max_t_) * static_cast<size_t>(rg.n_head);
            int32_t* pi = pk + static_cast<size_t>(rk->max_t_) * static_cast<size_t>(rg.n_head_kv);
            for (int64_t h = 0; h < rg.n_head_kv; ++h) pk[t * rg.n_head_kv + h] = static_cast<int32_t>(pos0 + t);
            for (int64_t h = 0; h < rg.idx_q_heads; ++h) pi[t * rg.idx_q_heads + h] = static_cast<int32_t>(pos0 + t);
        }
        if (rk->mix_loader_ == nullptr) rk->win_.reset();
        streams[static_cast<size_t>(r)] = rk->cs_;
    }
    if (ss.ple.ready()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + static_cast<size_t>(t) * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(ple_rows + static_cast<size_t>(t) * PLE_N_HEADS);
        }
        if (!ss.ple.table->gather_batch(ple_rows, static_cast<size_t>(T), h_ple_, err)) return false;
    }
    ms_host += ms_since(t0);
    last_win_wait_ms_ = 0.0;
    last_win_pool_ms_ = 0.0;

    const uint64_t win_id = ++tp_win_seq_;
    auto make_key = [&](uint64_t layer, uint32_t phase, CollectiveOpKind kind, int64_t rows, int64_t cols,
                        OpKey& out_k) -> bool {
        uint64_t seq = 0;
        if (!tp_group_->next_seq(seq, err)) return false;
        out_k = OpKey{};
        out_k.epoch = tp_group_->epoch();
        out_k.request = tp_req_id_;
        out_k.window = win_id;
        out_k.visit = layer;
        out_k.phase = phase;
        out_k.seq = seq;
        out_k.rows = rows;
        out_k.cols = cols;
        out_k.dtype = (kind == CollectiveOpKind::AllReduceSum) ? tp_group_->codec() : CollectiveCodec::Fp32;
        out_k.kind = kind;
        out_k.root_rank = 0;
        return true;
    };

    auto run_rank_phase = [&](int r, TpWinPhase ph, int64_t only_layer, int8_t pending_ovr) -> bool {
        Verifier* rk = (*tp_ranks_)[static_cast<size_t>(r)];
        const OnDevice on_r(rk->device_);
        rk->tp_phase_ = ph;
        rk->tp_only_layer_ = only_layer;
        rk->tp_pending_override_ = pending_ovr;
        rk->eager_pool_ = (rk->mix_loader_ == nullptr) ? pool : nullptr;
        rk->eager_user_ = (rk->mix_loader_ == nullptr) ? user : nullptr;
        rk->recording_res_ = false;
        const bool ok = rk->record_window(T, rk->cs_, err);
        rk->tp_phase_ = TpWinPhase::Full;
        rk->tp_only_layer_ = -1;
        rk->tp_pending_override_ = -1;
        rk->eager_pool_ = nullptr;
        rk->eager_user_ = nullptr;
        return ok;
    };

    auto abort_and_fail = [&](const std::string& msg) -> bool {
        err = msg;
        tp_group_->abort(msg);
        for (int r = 0; r < N; ++r) {
            if ((*tp_ranks_)[static_cast<size_t>(r)]->ss_ != nullptr) {
                (*tp_ranks_)[static_cast<size_t>(r)]->ss_->mark_corrupt(msg);
            }
        }
        return false;
    };

    // 1. InitInputs on all ranks, then broadcast R_[T, HC, N] from Rank 0 -> all peers.
    for (int r = 0; r < N; ++r) {
        if (!run_rank_phase(r, TpWinPhase::InitInputs, -1, -1)) return abort_and_fail(err);
    }
    {
        OpKey bk;
        if (!make_key(0, 0, CollectiveOpKind::Broadcast, T, HC * H, bk)) return abort_and_fail(err);
        std::array<void*, CollectiveGroup::kMaxRanks> r_dsts{};
        for (int r = 0; r < N; ++r) r_dsts[static_cast<size_t>(r)] = (*tp_ranks_)[static_cast<size_t>(r)]->R_;
        if (!tp_group_->broadcast_bytes_lockstep(bk, R_, true, r_dsts.data(), true,
                                                 static_cast<size_t>(T * HC * H) * sizeof(float), streams.data(),
                                                 err)) {
            return abort_and_fail(err);
        }
    }

    // 2. Per-layer lockstep Attn/GDN -> AllReduce #1 -> PreFfn/Router broadcast -> Shared+MoE -> AllReduce #2.
    std::array<const void*, CollectiveGroup::kMaxRanks> bo_srcs{};
    std::array<void*, CollectiveGroup::kMaxRanks> bo_dsts{};
    for (int r = 0; r < N; ++r) {
        bo_srcs[static_cast<size_t>(r)] = (*tp_ranks_)[static_cast<size_t>(r)]->bo_;
        bo_dsts[static_cast<size_t>(r)] = (*tp_ranks_)[static_cast<size_t>(r)]->bo_;
    }

    struct RouterHdr {
        uint64_t epoch = 0;
        int32_t t_rows = 0;
        int32_t k_top = 0;
    };
    const size_t ids_bytes = static_cast<size_t>(T * K) * sizeof(int32_t);
    const size_t w_bytes = static_cast<size_t>(T * K) * sizeof(float);
    const size_t router_pkt_bytes = sizeof(RouterHdr) + ids_bytes + w_bytes;
    std::vector<uint8_t> router_root_pkt(router_pkt_bytes);
    std::array<std::vector<uint8_t>, CollectiveGroup::kMaxRanks> router_rx_pkts;
    std::array<void*, CollectiveGroup::kMaxRanks> router_rx_ptrs{};
    for (int r = 0; r < N; ++r) {
        router_rx_pkts[static_cast<size_t>(r)].resize(router_pkt_bytes);
        router_rx_ptrs[static_cast<size_t>(r)] = router_rx_pkts[static_cast<size_t>(r)].data();
    }

    for (int64_t l = 0; l < g.n_layers; ++l) {
        int8_t attn_pending_ovr = -1;
        if (l == 1 && ss.ple.ready()) {
            // Rank 0 applies layer 0's pending write + PLE and broadcasts updated R_ to all peers (B14).
            if (!run_rank_phase(0, TpWinPhase::Layer1Ple, 1, -1)) return abort_and_fail(err);
            OpKey pk;
            if (!make_key(1, 1, CollectiveOpKind::Broadcast, T, HC * H, pk)) return abort_and_fail(err);
            std::array<void*, CollectiveGroup::kMaxRanks> r_dsts{};
            for (int r = 0; r < N; ++r) r_dsts[static_cast<size_t>(r)] = (*tp_ranks_)[static_cast<size_t>(r)]->R_;
            if (!tp_group_->broadcast_bytes_lockstep(pk, R_, true, r_dsts.data(), true,
                                                     static_cast<size_t>(T * HC * H) * sizeof(float), streams.data(),
                                                     err)) {
                return abort_and_fail(err);
            }
            attn_pending_ovr = 0;  // gr_write already applied into R_
        }

        if (is_qsa_layer(g, l)) {
            // Rank 0 runs QSA indexer + its local heads, then broadcasts sel_ to peers (B13).
            if (!run_rank_phase(0, TpWinPhase::LayerAttn, l, attn_pending_ovr)) return abort_and_fail(err);
            OpKey sk;
            if (!make_key(static_cast<uint64_t>(l), 2, CollectiveOpKind::Broadcast, T, cap_, sk)) {
                return abort_and_fail(err);
            }
            std::array<void*, CollectiveGroup::kMaxRanks> sel_dsts{};
            for (int r = 0; r < N; ++r) sel_dsts[static_cast<size_t>(r)] = (*tp_ranks_)[static_cast<size_t>(r)]->sel_;
            if (!tp_group_->broadcast_bytes_lockstep(sk, sel_, true, sel_dsts.data(), true,
                                                     static_cast<size_t>(T * cap_) * sizeof(int32_t), streams.data(),
                                                     err)) {
                return abort_and_fail(err);
            }
            for (int r = 1; r < N; ++r) {
                if (!run_rank_phase(r, TpWinPhase::LayerAttn, l, attn_pending_ovr)) return abort_and_fail(err);
            }
        } else {
            for (int r = 0; r < N; ++r) {
                if (!run_rank_phase(r, TpWinPhase::LayerAttn, l, attn_pending_ovr)) return abort_and_fail(err);
            }
        }

        // AllReduce #1: reduce partial attention/GDN bo_[T, H] across ranks 0..N-1 in fixed FP32 order.
        {
            OpKey ar1;
            if (!make_key(static_cast<uint64_t>(l), 3, CollectiveOpKind::AllReduceSum, T, H, ar1)) {
                return abort_and_fail(err);
            }
            if (!tp_group_->allreduce_sum_lockstep(ar1, bo_srcs.data(), bo_dsts.data(), streams.data(), err)) {
                return abort_and_fail(err);
            }
        }

        // PreFfn: gr_read_group(1) on all ranks + MoE router on Rank 0.
        for (int r = 0; r < N; ++r) {
            if (!run_rank_phase(r, TpWinPhase::LayerPreFfn, l, -1)) return abort_and_fail(err);
        }

        // Rank 0 copies router ids/weights, validates, and broadcasts packet {epoch, ids, w} to all peers (B15).
        {
            const OnDevice on0(device_);
            if (!strata::gpu::stream_sync(cs_)) {
                return abort_and_fail(std::string("verify TP: router sync: ") + strata::gpu::last_error());
            }
            RouterHdr hdr{tp_group_->epoch(), T, static_cast<int32_t>(K)};
            std::memcpy(router_root_pkt.data(), &hdr, sizeof(hdr));
            if (!strata::gpu::copy(router_root_pkt.data() + sizeof(hdr), ids_, ids_bytes) ||
                !strata::gpu::copy(router_root_pkt.data() + sizeof(hdr) + ids_bytes, w_, w_bytes)) {
                return abort_and_fail(std::string("verify TP: router D2H copy: ") + strata::gpu::last_error());
            }
            OpKey rk_op;
            if (!make_key(static_cast<uint64_t>(l), 4, CollectiveOpKind::Broadcast, T, K, rk_op)) {
                return abort_and_fail(err);
            }
            if (!tp_group_->broadcast_bytes_lockstep(rk_op, router_root_pkt.data(), false, router_rx_ptrs.data(), false,
                                                     router_pkt_bytes, streams.data(), err)) {
                return abort_and_fail(err);
            }
            for (int r = 1; r < N; ++r) {
                const uint8_t* pkt = router_rx_pkts[static_cast<size_t>(r)].data();
                RouterHdr rx_hdr{};
                std::memcpy(&rx_hdr, pkt, sizeof(rx_hdr));
                if (rx_hdr.epoch != tp_group_->epoch() || rx_hdr.t_rows != T || rx_hdr.k_top != static_cast<int32_t>(K)) {
                    return abort_and_fail("verify TP: router broadcast header mismatch");
                }
                const auto* rx_ids = reinterpret_cast<const int32_t*>(pkt + sizeof(hdr));
                const auto* rx_w = reinterpret_cast<const float*>(pkt + sizeof(hdr) + ids_bytes);
                for (int t = 0; t < T; ++t) {
                    for (int64_t j = 0; j < K; ++j) {
                        const int32_t eid = rx_ids[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(j)];
                        const float wt_v = rx_w[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(j)];
                        if (eid < 0 || eid >= g.n_expert || !std::isfinite(wt_v)) {
                            return abort_and_fail("verify TP: invalid routed expert id or non-finite weight");
                        }
                        for (int64_t p = 0; p < j; ++p) {
                            if (rx_ids[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(p)] == eid) {
                                return abort_and_fail("verify TP: duplicate routed expert id in row");
                            }
                        }
                    }
                }
                Verifier* peer = (*tp_ranks_)[static_cast<size_t>(r)];
                const OnDevice on_r(peer->device_);
                if (!strata::gpu::copy_async(peer->ids_, rx_ids, ids_bytes, peer->cs_) ||
                    !strata::gpu::copy_async(peer->w_, rx_w, w_bytes, peer->cs_)) {
                    return abort_and_fail(std::string("verify TP: peer router H2D copy: ") + strata::gpu::last_error());
                }
            }
        }

        // LayerMoe: shared expert (1/N sliced) + owned routed experts on every rank.
        for (int r = 0; r < N; ++r) {
            if (!run_rank_phase(r, TpWinPhase::LayerMoe, l, -1)) return abort_and_fail(err);
        }

        // AllReduce #2: reduce partial shared + disjoint EP routed bo_[T, H] across ranks 0..N-1.
        {
            OpKey ar2;
            if (!make_key(static_cast<uint64_t>(l), 5, CollectiveOpKind::AllReduceSum, T, H, ar2)) {
                return abort_and_fail(err);
            }
            if (!tp_group_->allreduce_sum_lockstep(ar2, bo_srcs.data(), bo_dsts.data(), streams.data(), err)) {
                return abort_and_fail(err);
            }
        }
    }

    // 3. Head: materialize final R_ on all ranks + lm_head / greedy / nonfinite on Rank 0.
    for (int r = 0; r < N; ++r) {
        if (!run_rank_phase(r, TpWinPhase::Head, -1, -1)) return abort_and_fail(err);
    }

    // Sync all ranks and perform lockstep commit vote.
    std::array<bool, CollectiveGroup::kMaxRanks> rank_ok{};
    for (int r = 0; r < N; ++r) {
        Verifier* rk = (*tp_ranks_)[static_cast<size_t>(r)];
        const OnDevice on_r(rk->device_);
        rank_ok[static_cast<size_t>(r)] = strata::gpu::stream_sync(rk->cs_);
    }
    {
        OpKey vk;
        if (!make_key(static_cast<uint64_t>(g.n_layers), 6, CollectiveOpKind::CommitVote, T, 1, vk)) {
            return abort_and_fail(err);
        }
        bool all_ok = false;
        if (!tp_group_->commit_vote_lockstep(vk, rank_ok.data(), all_ok, err) || !all_ok) {
            return abort_and_fail(err.empty() ? "verify TP: commit vote failed on a rank" : err);
        }
    }

    // Rank 0 host-side sampling / non-finite tracking / output extraction.
    const OnDevice on0(device_);
    const bool split_bonus = bonus_sampling_on_ && T >= 2;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool bonus_sampled = split_bonus && !bonus_sampling_.greedy && bonus_sampling_.temperature > 0.0f;
    bool used_traversal = false;
    if (head_sampling_ && (sampled || bonus_sampled || split_bonus || hist_d_ != nullptr ||
                           sampling_.logit_bias != nullptr || sampling_.logit_bias_alt != nullptr ||
                           sampling_.allowed != nullptr)) {
        if (sampled && T > 1 && draft_dists_n_ > 0 && strata::core::draft_verify_traversal_active()) {
            if (!try_traversal_verify(T, tokens, pos0, out, err)) {
                if (!err.empty()) return false;
            } else {
                used_traversal = true;
            }
        }
        if (!used_traversal) {
            SamplerParams sp = sampling_;
            sp.counter = static_cast<uint64_t>(pos0);
            const int32_t* main_hist = (hist_d_ != nullptr && hist_len_ > 0 && sp.penalty_last_n > 0) ? hist_d_ : nullptr;
            const int main_hlen = main_hist != nullptr ? hist_len_ : 0;
            if (split_bonus) {
                sample_tokens(head_logits_, T - 1, static_cast<int>(n_vocab_), main_hist, main_hlen, sp, m_out_, cs_);
                SamplerParams bsp = bonus_sampling_;
                bsp.counter = static_cast<uint64_t>(pos0 + T - 1);
                bsp.logit_bias = sampling_.logit_bias;
                bsp.logit_bias_alt = sampling_.logit_bias_alt;
                bsp.logit_bias_alt_mask = (T - 1 < 64) ? ((sampling_.logit_bias_alt_mask >> (T - 1)) & 1ull) : 0ull;
                const size_t words = (static_cast<size_t>(n_vocab_) + 31u) / 32u;
                bsp.allowed = allowed_on_ && allowed_device_ != nullptr
                                  ? allowed_device_ + static_cast<size_t>(T - 1) * words
                                  : nullptr;
                const int32_t* b_hist = (hist_d_ != nullptr && hist_len_ > 0 && bsp.penalty_last_n > 0)
                                            ? hist_d_ + static_cast<size_t>(T - 1) * static_cast<size_t>(hist_len_)
                                            : nullptr;
                const int b_hlen = b_hist != nullptr ? hist_len_ : 0;
                sample_tokens(head_logits_ + static_cast<size_t>(T - 1) * static_cast<size_t>(n_vocab_), 1,
                              static_cast<int>(n_vocab_), b_hist, b_hlen, bsp, m_out_ + (T - 1), cs_);
            } else {
                sample_tokens(head_logits_, T, static_cast<int>(n_vocab_), main_hist, main_hlen, sp, m_out_, cs_);
            }
            if (!strata::gpu::stream_sync(cs_)) {
                err = "verify TP: the head sampling failed";
                return false;
            }
        }
    }
    draft_dists_n_ = 0;
    bonus_sampling_on_ = false;
    if (!used_traversal && out != nullptr) {
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    }
    note_nonfinite(T, nullptr);
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_tp(int n_keep, std::string& err) {
    if (tp_group_ == nullptr || !tp_group_->initialized() || tp_ranks_ == nullptr ||
        static_cast<int>(tp_ranks_->size()) != tp_degree_) {
        err = "verify TP commit: collective group or rank table not initialized";
        return false;
    }
    if (tp_group_->aborted()) {
        err = "verify TP commit: collective group aborted: " + tp_group_->abort_reason();
        return false;
    }
    const int N = tp_degree_;
    struct CommitPkt {
        uint64_t epoch = 0;
        int32_t n_keep = 0;
    };
    CommitPkt root_pkt{tp_group_->epoch(), n_keep};
    std::array<CommitPkt, CollectiveGroup::kMaxRanks> rx_pkts{};
    std::array<void*, CollectiveGroup::kMaxRanks> rx_ptrs{};
    std::array<gpu::Stream, CollectiveGroup::kMaxRanks> streams{};
    for (int r = 0; r < N; ++r) {
        rx_ptrs[static_cast<size_t>(r)] = &rx_pkts[static_cast<size_t>(r)];
        streams[static_cast<size_t>(r)] = (*tp_ranks_)[static_cast<size_t>(r)]->cs_;
    }
    uint64_t seq = 0;
    if (!tp_group_->next_seq(seq, err)) return false;
    OpKey bk{};
    bk.epoch = tp_group_->epoch();
    bk.request = tp_req_id_;
    bk.window = tp_win_seq_;
    bk.visit = 0;
    bk.phase = 7;
    bk.seq = seq;
    bk.rows = 1;
    bk.cols = 1;
    bk.kind = CollectiveOpKind::Broadcast;
    if (!tp_group_->broadcast_bytes_lockstep(bk, &root_pkt, false, rx_ptrs.data(), false, sizeof(CommitPkt),
                                             streams.data(), err)) {
        tp_group_->abort(err);
        return false;
    }
    std::array<bool, CollectiveGroup::kMaxRanks> rank_ok{};
    for (int r = 0; r < N; ++r) {
        Verifier* rk = (*tp_ranks_)[static_cast<size_t>(r)];
        rank_ok[static_cast<size_t>(r)] = (rx_pkts[static_cast<size_t>(r)].epoch == tp_group_->epoch()) &&
                                          (rx_pkts[static_cast<size_t>(r)].n_keep >= 1) &&
                                          (rx_pkts[static_cast<size_t>(r)].n_keep <= rk->last_t_);
    }
    if (!tp_group_->next_seq(seq, err)) return false;
    OpKey vk = bk;
    vk.phase = 8;
    vk.seq = seq;
    vk.kind = CollectiveOpKind::CommitVote;
    bool all_ok = false;
    if (!tp_group_->commit_vote_lockstep(vk, rank_ok.data(), all_ok, err) || !all_ok) {
        err = err.empty() ? "verify TP commit: invalid n_keep or rank mismatch" : err;
        tp_group_->abort(err);
        return false;
    }
    for (int r = 0; r < N; ++r) {
        Verifier* rk = (*tp_ranks_)[static_cast<size_t>(r)];
        rk->tp_internal_call_ = true;
        const bool ok = rk->commit(rx_pkts[static_cast<size_t>(r)].n_keep, err);
        rk->tp_internal_call_ = false;
        if (!ok) {
            tp_group_->abort(err);
            return false;
        }
        const OnDevice on_r(rk->device_);
        if (!strata::gpu::stream_sync(rk->cs_)) {
            err = std::string("verify TP commit sync: ") + strata::gpu::last_error();
            tp_group_->abort(err);
            return false;
        }
        rk->commit_pending_ = false;
    }
    return true;
}

bool Verifier::can_run_tree_stage(int M, int64_t pos0, bool sampled, bool trav_ready) const {
    if (tp_degree_ > 1) return false;
    if (g_ == nullptr || ss_ == nullptr || ss_->is_corrupt()) return false;
    if (tree_oom_ || !res_graph_ || max_t_ < 2 || rt_dump_ || rt_replay_) return false;
    if (strata::kernels::flash_loop::adapter().loaded()) return false;
    if (M < 1 || M > max_t_ || pos0 < 0) return false;
    if (mix_loader_ != nullptr) {
        if (!mix_loader_->decode_mapped_for_t(M)) return false;
    } else {
        if (!all_resident()) return false;
    }
    if (!window_fits(M) || (!tree_graph_ready() && !eager_graph_)) return false;
    const ModelGeometry& g = *g_;
    const SessionState& ss = *ss_;
    // Check stage-local QSA layers only ([q0, q0 + nQ)); empty-QSA stages never touch qsa_states.
    int64_t q0 = 0, nQ = 0;
    for (int64_t l = 0; l < lb_; ++l)
        if (is_qsa_layer(g, l)) ++q0;
    for (int64_t l = lb_; l < le_; ++l)
        if (is_qsa_layer(g, l)) ++nQ;
    if (nQ > 0) {
        const int64_t kv_vram = qsa_kv_vram();
        const int64_t sink_n = strata::kernels::kv_sink_tokens();
        for (int64_t qi = q0; qi < q0 + nQ; ++qi) {
            if (ss.qsa_states == nullptr || qi < ss.qsa_ord0 || qi >= ss.qsa_ord0 + ss.qsa_alloc) return false;
            const QsaState& st = ss.qsa_states[(size_t) qi];
            if (M > st.max_cells || pos0 > st.max_cells - M) return false;
            if (kv_vram > 0 && st.kv_mode == 2 && st.host.present() && pos0 + M > kv_vram) return false;
            if (st.k_sink != nullptr && pos0 < sink_n) return false;
        }
    } else {
        if (ss.max_cells > 0 && (M > ss.max_cells || pos0 > ss.max_cells - M)) return false;
    }
    if (le_ < g.n_layers) {
        if (next_ == nullptr) return false;
        if (out_handoff_ != nullptr && (!out_handoff_->initialized() || out_handoff_->corrupt() ||
                                        M > out_handoff_->spec().max_rows))
            return false;
        return next_->can_run_tree_stage(M, pos0, sampled, trav_ready);
    }
    // Final stage checks sampling, bias, penalty, and grammar masks.
    if (hist_d_ != nullptr || sampling_.logit_bias != nullptr || sampling_.logit_bias_alt != nullptr ||
        sampling_.allowed != nullptr)
        return false;
    if (sampled && !trav_ready) return false;
    if (!sampling_.greedy && sampling_.temperature <= 0.0f) return false;
    return true;
}

bool Verifier::can_run_tree(int M, int64_t pos0) const {
    if (g_ == nullptr || ss_ == nullptr || ss_->is_corrupt()) return false;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool trav_ready = sampled && draft_dists_n_ >= M && strata::core::draft_verify_traversal_active();
    return can_run_tree_stage(M, pos0, sampled, trav_ready);
}

bool Verifier::tree_verify_supported() const {
    if (g_ == nullptr || ss_ == nullptr || ss_->is_corrupt()) return false;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool trav_ready = !sampled || strata::core::draft_verify_traversal_active();
    return can_run_tree_stage(std::min(2, max_t_), 0, sampled, trav_ready);
}

bool Verifier::ensure_tree_bufs(std::string& err) {
    if (tree_oom_) {
        err = "verify: tree scratch disabled after prior VRAM exhaustion";
        return false;
    }
    if (tree_mask_dev_ == nullptr) {
        // Extra slot [kWindowMaxT] holds dynamic pos0 so captured tree graphs reuse across decode positions.
        if (!strata::gpu::alloc_device(&tree_mask_dev_, (size_t) (strata::kernels::kWindowMaxT + 1) * sizeof(uint32_t))) {
            tree_oom_ = true;
            err = std::string("verify: tree mask allocation failed: ") + strata::gpu::last_error();
            return false;
        }
    }
    if (tree_save_R_ == nullptr && g_ != nullptr) {
        const size_t rb = (size_t) max_t_ * (size_t) (g_->hc * g_->n_embd) * sizeof(float);
        if (!strata::gpu::alloc_device(&tree_save_R_, rb)) {
            tree_oom_ = true;
            err = std::string("verify: tree R scratch allocation failed: ") + strata::gpu::last_error();
            return false;
        }
    }
    if (tree_save_tap_ == nullptr && g_ != nullptr && tap_dev_ != nullptr && !tap_layers_.empty()) {
        const size_t tb = (size_t) max_t_ * tap_layers_.size() * (size_t) g_->n_embd * sizeof(float);
        if (!strata::gpu::alloc_device(&tree_save_tap_, tb)) {
            tree_oom_ = true;
            err = std::string("verify: tree tap scratch allocation failed: ") + strata::gpu::last_error();
            return false;
        }
    }
    if (tree_gdn_tmp_.empty() && g_ != nullptr) {
        const ModelGeometry& g = *g_;
        const size_t state_b =
            (size_t) strata::kernels::gdn_recurrent_slots(
                (uint64_t) g.ssm_state_size * (uint64_t) g.ssm_v_heads * (uint64_t) g.ssm_state_size,
                ss_ != nullptr && ss_->gdn_state_bf16) *
            4;
        const size_t conv_b = (size_t) (g.ssm_d_conv - 1) * (size_t) g.ssm_conv_channels * 4;
        const int slots = std::clamp(max_t_, 2, strata::kernels::kWindowMaxT);
        tree_gdn_tmp_.assign((size_t) slots, nullptr);
        tree_conv_tmp_.assign((size_t) slots, nullptr);
        for (int i = 0; i < slots; ++i) {
            if (!strata::gpu::alloc_device(&tree_gdn_tmp_[(size_t) i], state_b) ||
                !strata::gpu::alloc_device(&tree_conv_tmp_[(size_t) i], conv_b)) {
                for (float* p : tree_gdn_tmp_)
                    if (p != nullptr) strata::gpu::free(p);
                for (float* p : tree_conv_tmp_)
                    if (p != nullptr) strata::gpu::free(p);
                tree_gdn_tmp_.clear();
                tree_conv_tmp_.clear();
                tree_oom_ = true;
                err = std::string("verify: tree GDN scratch allocation failed: ") + strata::gpu::last_error();
                return false;
            }
        }
    }
    return true;
}

bool Verifier::prepare_tree_graphs(int cap, int64_t pos0, std::string& err) {
    if (g_ == nullptr || ss_ == nullptr || cap < 6 || cap > max_t_ || !tree_verify_supported() ||
        eager_graph_ || prof_on_ || eager_kv_split_ || !res_graph_ || !all_resident()) {
        return true;
    }
    const OnDevice on_device(device_);
    if (!ensure_batch_scratch(cap, err) || !capture_commit(err)) return false;
    if (!ensure_tree_bufs(err)) {
        err.clear();
        return true;
    }
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const auto& tw = ss_->twindex;
    const bool prev_res_rec = recording_res_;
    const bool prev_tw = use_tw_;
    const bool prev_below = qsa_below_bound_;
    const bool prev_slm = qsa_slm_bound_;
    use_tw_ = tw != nullptr && tw->ready() && tw->should_select(pos0 + cap, cap, s.idx_top_k);
    qsa_below_bound_ = stage_qsa_below_bound(pos0 + cap, use_tw_);
    qsa_slm_bound_ = stage_qsa_slm_bound(pos0 + cap, use_tw_, qsa_below_bound_);
    recording_res_ = true;
    struct TreeGuard {
        Verifier& v;
        bool prev_res, prev_tw, prev_below, prev_slm;
        ~TreeGuard() {
            v.tree_cur_ = nullptr;
            v.recording_res_ = prev_res;
            v.use_tw_ = prev_tw;
            v.qsa_below_bound_ = prev_below;
            v.qsa_slm_bound_ = prev_slm;
        }
    } guard{*this, prev_res_rec, prev_tw, prev_below, prev_slm};
    const int trunk_d = cap - 3;   // trunk_n = cap - 2, branch_len = 2 -> total M = cap
    int32_t dummy_trunk[strata::kernels::kWindowMaxT] = {};
    int32_t dummy_br[2] = {1000, 1001};
    int32_t dummy_br2[1] = {1002};
    for (int i = 0; i < cap; ++i) dummy_trunk[i] = i + 1;
    int captured = 0;
    const size_t min_tree_free = std::max<size_t>(graph_bytes_max_ / 2 * 3, (size_t) 128 << 20) + ((size_t) 128 << 20);
    auto try_capture_topo = [&](const strata::spec::SpecTree& tr) {
        if (tr.n_nodes != cap || tree_exec_.size() >= 16) return;
        size_t free_b = 0, total_b = 0;
        if (strata::gpu::mem_info(&free_b, &total_b) && free_b < min_tree_free) return;
        for (const auto& e : tree_exec_) {
            if (e.M == cap && e.use_tw == use_tw_ && e.below == qsa_below_bound_ && e.slm == qsa_slm_bound_ &&
                std::memcmp(e.parent, tr.parent, (size_t) cap * sizeof(int16_t)) == 0) {
                return;
            }
        }
        tree_cur_ = &tr;
        tree_pos0_ = -1;
        if (!strata::gpu::begin_capture(cs_)) return;
        std::string rerr;
        bool cap_ok = false;
        try {
            cap_ok = record_window(cap, cs_, rerr);
        } catch (const std::exception& e) {
            rerr = e.what();
        }
        strata::gpu::Graph* g_new = nullptr;
        if (cap_ok && strata::gpu::end_capture(cs_, &g_new) && g_new != nullptr) {
            TreeGraphEntry ent;
            ent.M = cap;
            ent.use_tw = use_tw_;
            ent.below = qsa_below_bound_;
            ent.slm = qsa_slm_bound_;
            std::memcpy(ent.parent, tr.parent, (size_t) cap * sizeof(int16_t));
            ent.g = g_new;
            tree_exec_.push_back(ent);
            ++captured;
        } else if (!cap_ok) {
            strata::gpu::abandon_capture(cs_);
        }
    };
    for (int sp = 0; sp < 4 && sp < trunk_d; ++sp) {
        strata::spec::SpecTree tr;
        tr.reset(0);
        tr.add_trunk(dummy_trunk, trunk_d);
        tr.add_branch_chain(sp, dummy_br, 2, cap, cap);
        try_capture_topo(tr);
    }
    if (cap >= 6) {
        strata::spec::SpecTree tr;
        tr.reset(0);
        tr.add_trunk(dummy_trunk, cap - 3);
        tr.add_branch_chain(0, dummy_br, 1, cap, cap);
        tr.add_branch_chain(1, dummy_br2, 1, cap, cap);
        try_capture_topo(tr);
    }
    if (cap >= 7) {
        for (int sp : {0, 1}) {
            strata::spec::SpecTree tr;
            tr.reset(0);
            tr.add_trunk(dummy_trunk, cap - 4);
            tr.add_branch_chain(sp, dummy_br, 2, cap, cap);
            tr.add_branch_chain(1 - sp, dummy_br2, 1, cap, cap);
            try_capture_topo(tr);
        }
    }
    if (captured > 0) (void) strata::gpu::stream_sync(cs_);
    return true;
}

bool Verifier::ensure_cand_buf(std::string& err) {
    if (h_cand_ != nullptr) return true;
    const size_t bytes = (size_t) std::max(max_t_, (int) strata::kernels::kWindowMaxT) *
                         sizeof(strata::kernels::SampleCandidates);
    if (!mapped(bytes, (void**) &h_cand_, (void**) &m_cand_)) {
        err = "verify: mapped candidate staging allocation failed";
        return false;
    }
    return true;
}

bool Verifier::try_traversal_verify(int T, const int32_t* tokens, int64_t pos0, int32_t* out, std::string& err) {
    using namespace strata::kernels;
    if (tokens == nullptr || out == nullptr || T < 2 || draft_dists_n_ <= 0) return false;
    int valid_nd = 0;
    const int cap = std::min(T - 1, draft_dists_n_);
    while (valid_nd < cap &&
           strata::spec::draft_dist_binds(draft_dists_[valid_nd], sampling_.seed,
                                          (uint64_t) (pos0 + valid_nd), tokens[valid_nd + 1], n_vocab_)) {
        ++valid_nd;
    }
    if (valid_nd <= 0) return false;
    if (!ensure_cand_buf(err)) return false;
    SamplerParams sp = sampling_;
    sp.counter = (uint64_t) pos0;
    const int32_t* main_hist = (hist_d_ != nullptr && hist_len_ > 0 && sp.penalty_last_n > 0) ? hist_d_ : nullptr;
    const int main_hlen = main_hist != nullptr ? hist_len_ : 0;
    if (bonus_sampling_on_ && T >= 2) {
        sample_candidates(head_logits_, T - 1, (int) n_vocab_, main_hist, main_hlen, sp, m_cand_, nullptr, cs_);
        SamplerParams bsp = bonus_sampling_;
        bsp.counter = (uint64_t) (pos0 + T - 1);
        bsp.logit_bias = sampling_.logit_bias;
        bsp.logit_bias_alt = sampling_.logit_bias_alt;
        bsp.logit_bias_alt_mask = (T - 1 < 64) ? ((sampling_.logit_bias_alt_mask >> (T - 1)) & 1ull) : 0ull;
        const size_t words = ((size_t) n_vocab_ + 31) / 32;
        bsp.allowed = allowed_on_ && allowed_device_ != nullptr
                          ? allowed_device_ + (size_t) (T - 1) * words
                          : nullptr;
        const int32_t* b_hist = (hist_d_ != nullptr && hist_len_ > 0 && bsp.penalty_last_n > 0)
                                    ? hist_d_ + (size_t) (T - 1) * hist_len_
                                    : nullptr;
        const int b_hlen = b_hist != nullptr ? hist_len_ : 0;
        sample_candidates(head_logits_ + (size_t) (T - 1) * n_vocab_, 1, (int) n_vocab_, b_hist, b_hlen, bsp,
                          m_cand_ + (T - 1), nullptr, cs_);
    } else {
        sample_candidates(head_logits_, T, (int) n_vocab_, main_hist, main_hlen, sp, m_cand_, nullptr, cs_);
    }
    if (!strata::gpu::stream_sync(cs_)) {
        err = "verify: traversal candidate extraction failed";
        return false;
    }
    strata::spec::TargetRowView rows[strata::kernels::kWindowMaxT];
    for (int t = 0; t < T; ++t) {
        rows[t].ids = h_cand_[t].ids;
        rows[t].val = h_cand_[t].val;
        rows[t].n = h_cand_[t].count;
    }
    return strata::spec::trav_verify_chain(tokens, T, draft_dists_, valid_nd, rows, n_vocab_, sampling_.seed,
                                           (uint64_t) pos0, out);
}

bool Verifier::run_tree(const strata::spec::SpecTree& tree, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                        std::string& err) {
    if (ss_ == nullptr || g_ == nullptr) { err = "verify: run_tree before init"; return false; }
    if (ss_->is_corrupt()) {
        err = "verify: session is corrupt (" + ss_->corrupt_reason() + ")";
        return false;
    }
    if (!tree.has_branches()) {
        err = "verify: run_tree requires a branched tree (caller must dispatch linear windows to run())";
        return false;
    }
    const int M = tree.n_nodes;
    if (M < 1 || M > max_t_ || tree.trunk_len < 1 || tree.trunk_len > M) {
        err = "verify: tree window size out of range";
        return false;
    }
    for (int t = 0; t < M; ++t) {
        if (t == 0) {
            if (tree.parent[0] != -1 || tree.depth[0] != 0) {
                err = "verify: invalid tree root";
                return false;
            }
        } else if (tree.parent[t] < 0 || tree.parent[t] >= t || tree.depth[t] != tree.depth[tree.parent[t]] + 1) {
            err = "verify: invalid tree parent/depth invariant";
            return false;
        }
    }
    if (!can_run_tree(M, pos0)) {
        err = "verify: run_tree called when multi-stage tree verification is unsupported";
        return false;
    }
    // Arm failure guard before waiting on the previous commit; single recursive wait_commit (includes flush_gdn).
    if (!wait_commit(err)) {
        ss_->mark_corrupt(err);
        return false;
    }
    if (!run_tree_stage(tree, pos0, pool, user, out, err)) {
        ss_->mark_corrupt(err);
        return false;
    }
    return true;
}

bool Verifier::run_tree_stage(const strata::spec::SpecTree& tree, int64_t pos0, PoolMultiFn pool, void* user,
                              int32_t* out, std::string& err) {
    (void) user;
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    if (ss_ == nullptr || g_ == nullptr) { err = "verify: run_tree_stage before init"; return false; }
    if (ss_->is_corrupt()) {
        err = "verify: session is corrupt (" + ss_->corrupt_reason() + ")";
        return false;
    }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const bool is_final = (le_ == g.n_layers);
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool trav_tree = is_final && sampled && draft_dists_n_ >= tree.n_nodes &&
                           strata::core::draft_verify_traversal_active();
    last_batch_ = false;
    const int M = tree.n_nodes;
    if (M < 1 || M > max_t_) { err = "verify: tree window size out of range"; return false; }
    if (!ensure_batch_scratch(M, err) || !ensure_tree_bufs(err)) return false;
    if (!eager_graph_ && !capture_commit(err)) {
        switch_to_eager("commit capture", err);
        err.clear();
    }
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < M; ++t) {
        h_tok_[t] = tree.token[t];
        qsa_step_fill(h_step_ + (size_t) t * kStepCount, pos0 + t, s);
        const int32_t rope_p = (int32_t) (pos0 + tree.depth[t]);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_p;
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_p;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_p;
    }
    if (ss.ple.ready() && ple_stage()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];
        for (int t = 0; t < M; ++t) {
            int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            const int par = tree.parent[t];
            if (par >= 0) {
                const int gpar = tree.parent[par];
                prev[0] = gpar >= 0 ? tree.token[gpar] : ss.ple_prev[1];
                prev[1] = tree.token[par];
            }
            ngram_rows(&tree.token[t], prev, 1, ss.ple.consts, ple_rows + (size_t) t * PLE_N_HEADS);
        }
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) M, h_ple_, err)) return false;
    }
    uint32_t h_tmask[strata::kernels::kWindowMaxT + 1] = {};
    for (int t = 0; t < M; ++t) h_tmask[t] = tree.ancestor_mask[t];
    h_tmask[strata::kernels::kWindowMaxT] = static_cast<uint32_t>(pos0);
    if (!strata::gpu::copy_async(tree_mask_dev_, h_tmask, sizeof(h_tmask), cs_)) {
        err = std::string("verify: uploading tree ancestor masks: ") + strata::gpu::last_error();
        return false;
    }
    last_t_ = M;
    last_pos0_ = pos0;
    for (int t = 0; t < M; ++t) last_tokens_[t] = tree.token[t];
    tree_cur_ = &tree;
    tree_pos0_ = (int32_t) pos0;
    const bool prev_res_rec = recording_res_;
    const bool prev_tw = use_tw_;
    const bool prev_below = qsa_below_bound_;
    const bool prev_slm = qsa_slm_bound_;
    const auto& tw = ss.twindex;
    use_tw_ = tw != nullptr && tw->ready() && tw->should_select(pos0 + M, M, s.idx_top_k);
    qsa_below_bound_ = stage_qsa_below_bound(pos0 + M, use_tw_);
    qsa_slm_bound_ = stage_qsa_slm_bound(pos0 + M, use_tw_, qsa_below_bound_);
    recording_res_ = true;
    struct TreeGuard {
        Verifier& v;
        bool prev_res, prev_tw, prev_below, prev_slm;
        ~TreeGuard() {
            v.tree_cur_ = nullptr;
            v.recording_res_ = prev_res;
            v.use_tw_ = prev_tw;
            v.qsa_below_bound_ = prev_below;
            v.qsa_slm_bound_ = prev_slm;
        }
    } guard{*this, prev_res_rec, prev_tw, prev_below, prev_slm};
    const uint64_t in_gen = in_handoff_ != nullptr ? in_handoff_->spec().generation : 0;
    const uint64_t out_gen = out_handoff_ != nullptr ? out_handoff_->spec().generation : 0;
    const int codec_id = (in_handoff_ != nullptr && in_handoff_->spec().codec == HandoffCodec::Bf16 ? 1 : 0) |
                         (out_handoff_ != nullptr && out_handoff_->spec().codec == HandoffCodec::Bf16 ? 2 : 0);
    const bool stage_res_ok = mix_loader_ != nullptr ? mix_loader_->decode_mapped_for_t(M) : all_resident();
    const bool can_graph = !eager_graph_ && !prof_on_ && !batch_rec_ && !trav_tree && !eager_kv_split_ &&
                           res_graph_ && stage_res_ok;
    strata::gpu::Graph* tree_g = nullptr;
    if (can_graph) {
        for (const auto& e : tree_exec_) {
            if (e.M == M && e.use_tw == use_tw_ && e.below == qsa_below_bound_ && e.slm == qsa_slm_bound_ &&
                e.in_gen == in_gen && e.out_gen == out_gen && e.codec == codec_id &&
                std::memcmp(e.parent, tree.parent, (size_t) M * sizeof(int16_t)) == 0) {
                tree_g = e.g;
                break;
            }
        }
        if (tree_g == nullptr && tree_exec_.size() < 16) {
            size_t free_b = 0, total_b = 0;
            const size_t min_tree_free =
                std::max<size_t>(graph_bytes_max_ / 2 * 3, (size_t) 128 << 20) + ((size_t) 64 << 20);
            const bool tree_fits = !strata::gpu::mem_info(&free_b, &total_b) || free_b >= min_tree_free;
            if (tree_fits) {
                tree_pos0_ = -1;
                if (strata::gpu::begin_capture(cs_)) {
                    std::string rerr;
                    bool cap_ok = false;
                    try {
                        cap_ok = record_window(M, cs_, rerr);
                    } catch (const std::exception& e) {
                        rerr = e.what();
                    }
                    if (cap_ok && strata::gpu::end_capture(cs_, &tree_g) && tree_g != nullptr) {
                        TreeGraphEntry ent;
                        ent.M = M;
                        ent.use_tw = use_tw_;
                        ent.below = qsa_below_bound_;
                        ent.slm = qsa_slm_bound_;
                        ent.in_gen = in_gen;
                        ent.out_gen = out_gen;
                        ent.codec = codec_id;
                        std::memcpy(ent.parent, tree.parent, (size_t) M * sizeof(int16_t));
                        ent.g = tree_g;
                        tree_exec_.push_back(ent);
                    } else {
                        if (!cap_ok) strata::gpu::abandon_capture(cs_);
                        tree_g = nullptr;
                    }
                }
                tree_pos0_ = (int32_t) pos0;
            }
        }
    }
    if (!is_final && out_handoff_ != nullptr && !out_handoff_->before_pack(0, M, err)) return false;
    bool ran_ok = false;
    if (tree_g != nullptr) {
        ran_ok = strata::gpu::graph_launch(tree_g, cs_);
        if (!ran_ok) {
            err = std::string("verify: tree graph launch: ") + strata::gpu::last_error();
            return false;
        }
    } else {
        ran_ok = record_window(M, cs_, err);
        if (!ran_ok) return false;
    }
    if (lb_ > 0 && in_handoff_ != nullptr && !in_handoff_->mark_rx_read_done(0, cs_, err)) return false;
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("verify: tree window sync: ") + strata::gpu::last_error();
        return false;
    }
    ++windows;
    if (!is_final) {
        if (next_ == nullptr) {
            err = "verify: non-final tree stage missing next StageLink";
            return false;
        }
        if (!next_->transfer_rows(0, M, err)) return false;
        return next_->run_tree_stage(tree, pos0, pool, out, err);
    }
    if (trav_tree) {
        if (!ensure_cand_buf(err)) return false;
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        sample_candidates(head_logits_, M, (int) n_vocab_, nullptr, 0, sp, m_cand_, m_out_, cs_);
        if (!strata::gpu::stream_sync(cs_)) {
            err = "verify: tree traversal candidate extraction failed";
            return false;
        }
        for (int t = 0; t < M; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        strata::spec::TargetRowView rows[strata::kernels::kWindowMaxT];
        for (int t = 0; t < M; ++t) {
            rows[t].ids = h_cand_[t].ids;
            rows[t].val = h_cand_[t].val;
            rows[t].n = h_cand_[t].count;
        }
        (void) tree.walk_traversal(rows, draft_dists_, n_vocab_, sampling_.seed, (uint64_t) pos0, {}, M, out);
        draft_dists_n_ = 0;
    } else {
        for (int t = 0; t < M; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    }
    note_nonfinite(M, nullptr);
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::compact_tree_stage(const strata::spec::SpecTree& tree, const strata::spec::SpecTree::WalkResult& walk,
                                  std::string& err) {
    if (ss_ == nullptr || g_ == nullptr) { err = "verify: compact_tree_stage before init"; return false; }
    if (ss_->is_corrupt()) {
        err = "verify: session is corrupt (" + ss_->corrupt_reason() + ")";
        return false;
    }
    if (walk.off_trunk) {
        int d_split = walk.n_rows;
        for (int d = 0; d < walk.n_rows; ++d) {
            if (walk.accepted_rows[d] != d) {
                d_split = d;
                break;
            }
        }
        const int64_t pos0 = last_pos0_;
        const ModelGeometry& g = *g_;
        int64_t g0 = 0, q0 = 0, nG = 0, nQ = 0;
        for (int64_t l = 0; l < lb_; ++l) {
            if (is_qsa_layer(g, l)) ++q0;
            else ++g0;
        }
        for (int64_t l = lb_; l < le_; ++l) {
            if (is_qsa_layer(g, l)) ++nQ;
            else ++nG;
        }
        const OnDevice on_device(device_);
        strata::kernels::TreeRowsCompactArgs ra;
        if (nG > 0 && qkv_L_ != nullptr && h_L_ != nullptr && gate_L_ != nullptr && beta_L_ != nullptr) {
            ra.qkv_l = qkv_L_ + (size_t) g0 * (size_t) max_t_ * (size_t) g.ssm_conv_channels;
            ra.h_l = h_L_ + (size_t) g0 * (size_t) max_t_ * (size_t) g.ssm_conv_channels;
            ra.gate_l = gate_L_ + (size_t) g0 * (size_t) max_t_ * (size_t) g.ssm_v_heads;
            ra.beta_l = beta_L_ + (size_t) g0 * (size_t) max_t_ * (size_t) g.ssm_v_heads;
            ra.n_gdn = nG;
        }
        ra.mt = max_t_;
        ra.c_dim = g.ssm_conv_channels;
        ra.hv_dim = g.ssm_v_heads;
        if (nQ > 0 && idx_raw_L_ != nullptr) {
            ra.idx_raw_l = idx_raw_L_ + (size_t) q0 * (size_t) max_t_ * (size_t) g.idx_key_dim;
            ra.n_qsa = nQ;
        }
        ra.id_dim = g.idx_key_dim;
        ra.r_buf = R_;
        ra.r_dim = g.hc * g.n_embd;
        ra.tap_buf = (!tap_layers_.empty() && tap_dev_ != nullptr) ? tap_dev_ : nullptr;
        ra.tap_dim = (int64_t) tap_layers_.size() * g.n_embd;
        if (ple_stage() && ss_->ple.ready() && hist_snap_ != nullptr) {
            ra.hist_snap = hist_snap_;
            ra.hist_snap_dim = (int64_t) strata::kernels::NG_HIST * g.hc_dim();
        }
        for (int d = d_split; d < walk.n_rows; ++d) {
            const int r = walk.accepted_rows[d];
            if (r == d) continue;
            ra.dst[ra.n_pairs] = d;
            ra.src[ra.n_pairs] = r;
            ++ra.n_pairs;
        }
        if (ra.n_pairs > 0) {
            try {
                strata::kernels::tree_compact_rows(ra, cs_);
                if (nQ > 0) {
                    const strata::kernels::QsaShapes s = shapes_of(g);
                    const int64_t hd = s.head_dim;
                    const uint32_t fp16_u16 = (uint32_t) hd;
                    const uint32_t q8_u16 = (uint32_t) (hd / 2);
                    const uint32_t sc_u16 = (uint32_t) (hd / strata::kernels::KV_Q8_GROUP);
                    const uint32_t q4_u16 = (uint32_t) (strata::kernels::kv_q4_bytes_per_head((int) hd) / 2);
                    auto fill_planes = [&](const QsaState& st, uint16_t* dp[4], uint16_t* hp[4],
                                           uint32_t pu[4]) -> int {
                        int np = 0;
                        auto add = [&](void* dptr, void* hptr, uint32_t u16) {
                            if ((dptr == nullptr && hptr == nullptr) || u16 == 0 || np >= 4) return;
                            dp[np] = static_cast<uint16_t*>(dptr);
                            hp[np] = static_cast<uint16_t*>(hptr);
                            pu[np] = u16;
                            ++np;
                        };
                        if (st.kv_i4r != 0) {
                            const uint32_t k_u16 = (uint32_t) (
                                strata::kernels::kv_i4r_plane_bytes_per_head((int) hd, st.kv_i4r, false) / 2);
                            const uint32_t v_u16 = (uint32_t) (
                                strata::kernels::kv_i4r_plane_bytes_per_head((int) hd, st.kv_i4r, true) / 2);
                            add(st.k_i4r, st.host.k_i4r, k_u16);
                            add(st.v_i4r, st.host.v_i4r, v_u16);
                        } else if (st.kv_hybrid) {
                            add(st.k_q, st.host.k_q, q8_u16);
                            add(st.k_scale, st.host.k_scale, sc_u16);
                            add(st.v_q4, st.host.v_q4, q4_u16);
                        } else if (st.kv_q4) {
                            add(st.k_q4, st.host.k_q4, q4_u16);
                            add(st.v_q4, st.host.v_q4, q4_u16);
                        } else if (st.kv_int8) {
                            add(st.k_q, st.host.k_q, q8_u16);
                            add(st.v_q, st.host.v_q, q8_u16);
                            add(st.k_scale, st.host.k_scale, sc_u16);
                            add(st.v_scale, st.host.v_scale, sc_u16);
                        } else {
                            add(st.k_pool, st.host.k_pool, fp16_u16);
                            add(st.v_pool, st.host.v_pool, fp16_u16);
                        }
                        return np;
                    };
                    int64_t qi = q0;
                    const int64_t q_end = q0 + nQ;
                    while (qi < q_end) {
                        const QsaState& st0 = ss_->qsa_states[(size_t) qi];
                        strata::kernels::TreeKvCompactArgs ka;
                        ka.n_pairs = ra.n_pairs;
                        ka.kv_mode = st0.kv_mode;
                        ka.page_size = s.page_size;
                        ka.n_head_kv = s.n_head_kv;
                        ka.n_slots = st0.n_slots;
                        for (int p = 0; p < ra.n_pairs; ++p) {
                            ka.dst_cell[p] = pos0 + ra.dst[p];
                            ka.src_cell[p] = pos0 + ra.src[p];
                        }
                        uint16_t* dp0[4] = {};
                        uint16_t* hp0[4] = {};
                        uint32_t pu0[4] = {};
                        ka.n_planes = fill_planes(st0, dp0, hp0, pu0);
                        for (int pl = 0; pl < ka.n_planes; ++pl) ka.plane_u16[pl] = pu0[pl];
                        while (qi < q_end && ka.n_layers < strata::kernels::TreeKvCompactArgs::kMaxLayers) {
                            const QsaState& st = ss_->qsa_states[(size_t) qi];
                            uint16_t* dp[4] = {};
                            uint16_t* hp[4] = {};
                            uint32_t pu[4] = {};
                            const int np = fill_planes(st, dp, hp, pu);
                            if (st.kv_mode != ka.kv_mode || st.n_slots != ka.n_slots || np != ka.n_planes ||
                                std::memcmp(pu, ka.plane_u16, (size_t) np * sizeof(uint32_t)) != 0) {
                                break;
                            }
                            for (int pl = 0; pl < np; ++pl) {
                                ka.dev_planes[ka.n_layers][pl] = dp[pl];
                                ka.host_planes[ka.n_layers][pl] = hp[pl];
                            }
                            ka.page_table[ka.n_layers] = st.page_table;
                            ++ka.n_layers;
                            ++qi;
                        }
                        if (ka.n_layers > 0 && ka.n_planes > 0) strata::kernels::tree_compact_kv_layers(ka, cs_);
                    }
                }
            } catch (const std::exception& e) {
                err = std::string("verify: compacting tree state: ") + e.what();
                ss_->mark_corrupt(err);
                return false;
            }
        }
    }
    return next_ == nullptr || next_->compact_tree_stage(tree, walk, err);
}

bool Verifier::sync_tree_stage_done(std::string& err) {
    const OnDevice on_device(device_);
    strata::gpu::Event* ev = nullptr;
    if (!strata::gpu::event_create(&ev)) {
        err = std::string("verify: tree done event create: ") + strata::gpu::last_error();
        return false;
    }
    const bool ok = strata::gpu::event_record(ev, cs_) && strata::gpu::event_sync(ev);
    const std::string e_msg = ok ? std::string() : std::string(strata::gpu::last_error());
    strata::gpu::event_destroy(ev);
    if (!ok) {
        err = "verify: tree stage completion sync: " + e_msg;
        if (ss_ != nullptr) ss_->mark_corrupt(err);
        return false;
    }
    return next_ == nullptr || next_->sync_tree_stage_done(err);
}

void Verifier::set_tree_accepted_tokens(const strata::spec::SpecTree& tree,
                                        const strata::spec::SpecTree::WalkResult& walk) {
    for (int d = 0; d < walk.n_rows; ++d) last_tokens_[d] = tree.token[walk.accepted_rows[d]];
    if (next_ != nullptr) next_->set_tree_accepted_tokens(tree, walk);
}

bool Verifier::commit_tree(const strata::spec::SpecTree& tree, const strata::spec::SpecTree::WalkResult& walk,
                           PoolMultiFn /*pool*/, void* /*user*/, std::string& err) {
    if (ss_ == nullptr || g_ == nullptr) { err = "verify: commit_tree before init"; return false; }
    if (ss_->is_corrupt()) {
        err = "verify: session is corrupt (" + ss_->corrupt_reason() + ")";
        return false;
    }
    if (walk.n_rows < 1 || walk.n_rows > last_t_) {
        err = "verify: commit_tree n_rows out of range";
        ss_->mark_corrupt(err);
        return false;
    }
    if (strata::kernels::flash_loop::adapter().loaded()) {
        err = "verify: commit_tree unsupported with flash_loop adapter";
        ss_->mark_corrupt(err);
        return false;
    }
    // Single publication chain (v5 §2.2.2):
    // 1. Compact every stage (when off_trunk) using stage-local g0/q0 offsets
    if (walk.off_trunk && !compact_tree_stage(tree, walk, err)) {
        ss_->mark_corrupt(err);
        return false;
    }
    // 2. Sync completion events on every stage device before updating last_tokens_ and committing
    if (!sync_tree_stage_done(err)) {
        ss_->mark_corrupt(err);
        return false;
    }
    // 3. Update accepted input tokens across all stages
    set_tree_accepted_tokens(tree, walk);
    // 4. Single recursive commit(walk.n_rows) from Stage 0, then single recursive wait_commit to collect async errors
    if (!commit(walk.n_rows, err)) {
        ss_->mark_corrupt(err);
        return false;
    }
    if (!wait_commit(err)) {
        ss_->mark_corrupt(err);
        return false;
    }
    return true;
}

void Verifier::add_routing(float* usage, int64_t n_expert, int rows) const {
    if (h_route_ == nullptr || !route_rec_) return;
    const int64_t K = ss_->k;
    rows = std::min(rows, last_t_);
    for (int64_t l = lb_; l < le_; ++l)
        for (int t = 0; t < rows; ++t) {
            const volatile int32_t* ids = h_route_ + ((size_t) l * (size_t) max_t_ + (size_t) t) * (size_t) K;
            for (int64_t j = 0; j < K; ++j) {
                const int32_t e = ids[j];
                if (e >= 0 && e < n_expert) usage[(size_t) l * (size_t) n_expert + (size_t) e] += 1.0f;
            }
        }
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // The derived columns read stamps the hc-read kernels write themselves or the next layer's first.  A slot no
    // kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns; a missing or out-of-order stamp now
    // contributes nothing (upstream e5b47dd).
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: norm
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

bool Verifier::read_logits(int rows, float* host, std::string& err) const {
    if (le_ < g_->n_layers) return next_ != nullptr && next_->read_logits(rows, host, err);
    const OnDevice on_device(device_);   // a layer split's last stage: its GPU's queue, not the caller's
    if (!strata::gpu::copy(host, head_logits_, (size_t) rows * (size_t) n_vocab_ * 4)) {
        err = "verify: reading the head's logits back failed";
        return false;
    }
    return true;
}

bool Verifier::wait_commit(std::string& err) {
    if (!flush_gdn(err)) return false;   // (a stream sync: the commit before it has run too)
    if (commit_pending_) {
        const OnDevice on_device(device_);
        if (!strata::gpu::event_sync(commit_done_)) {
            err = std::string("verify: commit: ") + strata::gpu::last_error();
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            return false;
        }
        commit_pending_ = false;
    }
    if (tp_degree_ > 1 && tp_rank_ == 0 && tp_ranks_ != nullptr && !tp_internal_call_) {
        for (int r = 1; r < tp_degree_; ++r) {
            Verifier* rk = (*tp_ranks_)[static_cast<size_t>(r)];
            if (rk == nullptr) continue;
            rk->tp_internal_call_ = true;
            const bool ok = rk->wait_commit(err);
            rk->tp_internal_call_ = false;
            if (!ok) return false;
        }
    }
    return next_ == nullptr || next_->wait_commit(err);
}

// ================================ BATCH WINDOWS (see init_slots; upstream PR #559) ================================

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (strata::kernels::flash_loop::adapter().loaded()) {
        err = "verify: batch windows do not support the looped adapter yet";
        return false;
    }
    if (win_.segmented()) { err = "verify: batch windows need a GPU whose running kernels see the host's writes"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
    for (SessionState* x : slots)
        if (x == nullptr || x->max_cells != ss_->max_cells) {
            err = "verify: a slot's session is not carved like the verifier's own (context)";
            return false;
        }
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (!strata::gpu::alloc_device(&arena_b_, a + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4)) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    commitb_ = (int32_t*) arena_b_;
    tail_snap_b_ = reinterpret_cast<float*>(static_cast<uint8_t*>(arena_b_) + a);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    std::fprintf(stderr, "xestrata verify: batch windows of up to %lld sequences\n", (long long) S);
    return true;
}

bool Verifier::capture_batch(const int* rows, int S, int hbase, bool below_bound, std::string& err) {
    if (!ensure_batch_scratch(S, err)) return false;
    strata::gpu::Graph*& ex = exec_bm_[exec_batch_key(rows, S, hbase, below_bound)];
    if (ex != nullptr) return true;
    {   // auto: time the batch window's block scores here, before the graph holds one
        if (strata::core::pick_from_env("BATCH_ATTN_ROWS") == strata::core::Pick::Auto && g_ != nullptr &&
            g_->n_qsa_layers() > 0)
            strata::kernels::qsa_rows_pays(S, max_blocks_, shapes_of(*g_), cs_);
    }
    if (!strata::gpu::begin_capture(cs_)) { err = "verify: begin batch capture failed"; return false; }
    const bool prev_below = qsa_below_bound_;
    const bool prev_slm = qsa_slm_bound_;
    qsa_below_bound_ = below_bound;
    qsa_slm_bound_ = false;
    batch_rec_ = true;
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
    std::string rerr;
    bool ok = false;
    try {
        ok = record_window(S, cs_, rerr);
    } catch (const std::exception& e) {
        rerr = std::string("verify: batch capture: ") + e.what();
    }
    batch_rec_ = false;
    qsa_below_bound_ = prev_below;
    qsa_slm_bound_ = prev_slm;
    row_base_ = 0;
    if (!ok) {
        strata::gpu::abandon_capture(cs_);
        err = rerr;
        return false;
    }
    if (!strata::gpu::end_capture(cs_, &ex)) {
        err = std::string("verify: end batch capture: ") + strata::gpu::last_error();
        return false;
    }
    const bool synced = strata::gpu::stream_sync(cs_);
    std::string list;
    for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
    std::fprintf(stderr, "xestrata verify: captured the batch window over slots %s (sync %s)\n", list.c_str(),
                 synced ? "ok" : strata::gpu::last_error());
    return true;
}

bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) {
    strata::gpu::Graph*& cex = commit_bm_[batch_key(rows, S, hbase)];
    if (cex != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const bool gdn_bf16 = ss_->gdn_state_bf16;
    const uint64_t gdn_state_slots =
        gdn_recurrent_slots((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, gdn_bf16);
    const uint64_t gdn_floats = gdn_state_slots + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * g.hc_dim();
    if (!strata::gpu::begin_capture(cs_)) { err = "verify: begin batch commit capture failed"; return false; }    bool ok = true;
    try {
        for (int t = 0; t < S; ++t)
            if (t == 0 || rows[t] != rows[t - 1])
                copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                GdnGroups gg;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + gdn_state_slots;
                    gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C, keep, cs_);
                    gg.state[gg.n] = state;
                    gg.keep[gg.n] = keep;
                    gg.first[gg.n] = first;
                    gg.ntok[gg.n] = t - first;
                    ++gg.n;
                }
                for (int i = 0; i < gg.n; ++i)
                    gdn_step_norm_multi(gg.state[i], h_L_ + (size_t) gdn_index * MT * C + (size_t) gg.first[i] * C,
                                        (int) C, gate_L_ + (size_t) gdn_index * MT * HV + (size_t) gg.first[i] * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) gg.first[i] * HV,
                                        z_ + (size_t) gg.first[i] * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) gg.first[i] * ZV, (int) g.ssm_k_heads, (int) HV,
                                        gg.ntok[i], gg.keep[i], cs_, gg.ntok[i] > 1 ? gg.ntok[i] : 0, nullptr, nullptr,
                                        nullptr, gdn_bf16);
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS, TS, cs_);
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                           st.idx_pooled_q8, st.idx_pooled_q8_s, st.idx_dead_q8, st.idx_dead_q8_s};
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first), 0,
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs_);
                    if (st.twindex != nullptr && st.twindex_layer >= 0)
                        st.twindex->compress_steps(st.twindex_layer, commitb_ + (size_t) rows[first] * CB + 2, 1,
                                                   t - first, st.max_cells, cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS, HS,
                             commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    if (!ok) {
        strata::gpu::abandon_capture(cs_);
        return false;
    }
    if (!strata::gpu::end_capture(cs_, &cex)) {
        err = std::string("verify: batch commit capture: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    if (!flush_gdn(err)) return false;   // set_gdn_defer: their graphs carry no stashed rows
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err) {
    using namespace strata::kernels;
    if (rt_dump_ || rt_replay_) { err = "XESTRATA_ROUTE_DUMP / XESTRATA_ROUTE_REPLAY: one request at a time (no batch slots)"; return false; }
    // a slot may own a contiguous group of rows (--batch-mtp), also across the stages of a layer split, whose hand-off
    // buffers hold kVerifyNarrowT rows (a stage that hands rows on or takes them; upstream 48f2c47d)
    // (STRATA_PIPED_MTP: set_handoff_rows holds more)
    const int hand_rows = handoff_rows_ > 0 ? handoff_rows_ : (int) kVerifyNarrowT;
    if (S < 1 || S > max_t_ || hbase < 0 || ((next_ != nullptr || lb_ > 0) && hbase + S > hand_rows)) {
        err = "verify: batch rows out of range (init_slots)";
        return false;
    }
    const ModelGeometry& g = *g_;
    for (int t = 0; t < S; ++t) {
        if (rows[t] < 0 || rows[t] >= (int) slots_.size()) {
            err = "verify: a batch row's slot is out of range";
            return false;
        }
        for (int u = 0; u < t - 1; ++u)
            if (rows[u] == rows[t] && rows[t - 1] != rows[t]) {
                err = "verify: a slot's proposed rows must be contiguous";
                return false;
            }
        if (t > 0 && rows[t] == rows[t - 1] && pos[t] != pos[t - 1] + 1) {
            err = "verify: proposed rows must have consecutive positions";
            return false;
        }
        if (pos[t] < 0 || pos[t] + 1 > slots_[(size_t) rows[t]]->max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
    }
    // --batch-mtp (a limit): slot rotation creates new layouts; bound the captured graph pairs, evicting the least
    // recently used layout.  Without a limit every layout is kept.
    const bool below_bound = batch_qsa_below_bound(rows, S, pos);
    const std::vector<int> key = exec_batch_key(rows, S, hbase, below_bound);
    if (batch_graph_limit_ > 0) {
        if (exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= batch_graph_limit_) {
            if (!strata::gpu::stream_sync(cs_)) {
                err = "verify: synchronizing before batch graph eviction failed";
                return false;
            }
            auto old = exec_bm_.begin();
            uint64_t oldest = UINT64_MAX;
            for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
                const auto u = bm_used_.find(it->first);
                const uint64_t used = u == bm_used_.end() ? 0 : u->second;
                if (used < oldest) { oldest = used; old = it; }
            }
            const std::vector<int> old_key = old->first;
            if (old->second) strata::gpu::graph_destroy(old->second);
            exec_bm_.erase(old);
            bm_used_.erase(old_key);
            if (!old_key.empty()) {
                std::vector<int> base_key(old_key.begin(), old_key.end() - 1);
                std::vector<int> other_key = old_key;
                other_key.back() = other_key.back() ? 0 : 1;
                if (exec_bm_.find(other_key) == exec_bm_.end()) {
                    for (auto* m : {&commit_bm_, &save_bm_, &dcommit_bm_}) {   // (the last two: STRATA_PIPED_MTP's)
                        const auto it = m->find(base_key);
                        if (it == m->end()) continue;
                        if (it->second) strata::gpu::graph_destroy(it->second);
                        m->erase(it);
                    }
                }
            }
        }
        bm_used_[key] = ++bm_tick_;
    }
    // (a pipelined window that commits after the verdict has its own commit graph: capture_deferred)
    if (!capture_batch(rows, S, hbase, below_bound, err) ||
        (!staging_deferred_ && !capture_commit_batch(rows, S, hbase, err)))
        return false;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + (size_t) t * kStepCount, pos[t], s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos[t];
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos[t];
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos[t];
    }
    if (ss_->ple.ready() && ple_stage()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
        for (int t = 0; t < S; ++t) {
            const SessionState& sx = *slots_[(size_t) rows[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {   // a proposal row follows its slot's row before it
                prev[0] = t > 1 && rows[t - 2] == rows[t] ? tokens[t - 2] : sx.ple_prev[1];
                prev[1] = tokens[t - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + (size_t) t * PLE_N_HEADS);
        }
        if (!ss_->ple.table->gather_batch(ple_rows, (size_t) S, h_ple_, err)) return false;
    }
    // the commit's rows: each slot owns a contiguous group, all of it kept unless commit_slot_prefixes says less
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        int32_t* c = h_commitb_ + (size_t) rows[first] * CB;
        c[0] = t - first;
        c[1] = t - first - 1;
        for (int64_t j = 0; j < max_t_; ++j) c[2 + j] = j < t - first ? (int32_t) pos[first + j] : -1;
    }
    win_.reset();
    last_t_ = S;
    row_base_ = hbase;   // commit_slots' graph key until the next stage_batch
    last_batch_ = true;
    last_batch_below_bound_ = below_bound;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; last_rows_[t] = rows[t]; }
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err) {
    if (ss_ == nullptr || g_ == nullptr) { err = "verify batch: run_slot_rows before init"; return false; }
    if (ss_->is_corrupt()) {
        err = "verify batch: session is corrupt (" + ss_->corrupt_reason() + ")";
        return false;
    }
    if (!flush_gdn(err)) return false;   // set_gdn_defer: their graphs carry no stashed rows
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    if (!stage_batch(rows, S, 0, tokens, pos, err)) return false;
    if (le_ < g.n_layers && out_handoff_ != nullptr && !out_handoff_->before_pack(0, S, err)) {
        ss_->mark_corrupt(err);
        return false;
    }
    if (!strata::gpu::graph_launch(exec_bm_[exec_batch_key(rows, S, 0, last_batch_below_bound_)], cs_, win_.wait_event())) {
        err = std::string("verify: batch launch: ") + strata::gpu::last_error();
        ss_->mark_corrupt(err);
        return false;
    }
    if (lb_ > 0 && in_handoff_ != nullptr && !in_handoff_->mark_rx_read_done(0, cs_, err)) {
        ss_->mark_corrupt(err);
        return false;
    }
    win_.mark_launched();
    (void) strata::gpu::stream_idle(cs_);
    for (int64_t k = 0; k < le_ - lb_; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        if (!win_.wait_ring(want, cs_, "verify batch", l, err)) return false;
        const Clock::time_point b = Clock::now();
        progress_at("verify batch: the CPU experts of layer", l);
        if (!win_.answer(want, 0, 1, 0, S, l, pool, user, err)) {
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            win_.release(cs_);
            return false;
        }
        progress_tick();
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("verify batch: ") + strata::gpu::last_error();
        if (ss_ != nullptr) ss_->mark_corrupt(err);
        return false;
    }
    win_.sync_copies();   // no host function of this window may raise flag B in the next one
    ++windows;
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the rows go on to the next stage, as in run()
        if (next_ == nullptr) {
            err = "verify batch: non-final stage missing next StageLink";
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            return false;
        }
        if (!next_->transfer_rows(0, S, err)) {
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            return false;
        }
        return next_->run_slot_rows(rows, S, tokens, pos, pool, out, err);
    }
    if (!sample_rows(S, err)) return false;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(std::string& err) {
    std::vector<int> keep(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err) {
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    const int S = last_t_;
    const Clock::time_point t0 = Clock::now();
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S;) {   // one prefix a slot: rejected draft rows must not enter the recurrent state
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            err = "verify: an accepted prefix outside its slot group";
            return false;
        }
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int j = 0; j < max_t_; ++j) c[2 + j] = j < n ? (int32_t) last_pos_b_[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!strata::gpu::graph_launch(commit_bm_[batch_key(last_rows_, S, row_base_)], cs_) ||
        !strata::gpu::stream_sync(cs_)) {
        err = std::string("verify: batch commit: ") + strata::gpu::last_error();
        return false;
    }
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit_slot_prefixes(keep, err);
}

bool Verifier::ensure_batch_event(std::string& err) {
    if (ev_batch_ == nullptr && !strata::gpu::event_create(&ev_batch_)) {
        err = std::string("verify: batch event create: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    if (!flush_gdn(err)) return false;   // set_gdn_defer: their graphs carry no stashed rows
    const OnDevice on_device(device_);
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = base + t;
    if (!stage_batch(rows, S, base, tokens, pos, err) || !ensure_batch_event(err)) return false;
    if (le_ < g_->n_layers && out_handoff_ != nullptr && !out_handoff_->before_pack(base, S, err)) {
        if (ss_ != nullptr) ss_->mark_corrupt(err);
        return false;
    }
    // the commit right behind the window: every row of a batch window is kept
    if (!strata::gpu::graph_launch(exec_bm_[exec_batch_key(rows, S, base, last_batch_below_bound_)], cs_) ||
        !strata::gpu::graph_launch(commit_bm_[batch_key(rows, S, base)], cs_, ev_batch_)) {
        err = std::string("verify: batch launch: ") + strata::gpu::last_error();
        if (ss_ != nullptr) ss_->mark_corrupt(err);
        return false;
    }
    if (lb_ > 0 && in_handoff_ != nullptr && !in_handoff_->mark_rx_read_done(base, cs_, err)) {
        if (ss_ != nullptr) ss_->mark_corrupt(err);
        return false;
    }
    (void) strata::gpu::stream_idle(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    b_running_ = true;
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    b_last_ = Clock::now();
    return true;
}

// ---- STRATA_PIPED_MTP: commits after the verdict (see the header; upstream 17878ac57)

bool Verifier::init_deferred_commit(int rows, std::string& err) {
    const OnDevice on_device(device_);
    if (slots_.empty()) { err = "verify: init_deferred_commit before init_slots"; return false; }
    if (rows < 1) { err = "verify: init_deferred_commit needs at least one row"; return false; }
    const ModelGeometry& g = *g_;
    const uint64_t R = (uint64_t) rows, C = (uint64_t) g.ssm_conv_channels, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) std::max<int64_t>(g.n_gdn_layers(), 1), nQ = (uint64_t) std::max<int64_t>(g.n_qsa_layers(), 1);
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * (uint64_t) g.hc_dim();
    const uint64_t CB = 2 + (uint64_t) max_t_, nS = (uint64_t) slots_.size();
    const uint64_t floats[6] = {nG * R * C, nG * R * C, nG * R * HV, nG * R * HV, nQ * R * ID, R * HS};
    uint64_t bytes = (nS * CB * 4 + 255) & ~255ull;
    for (uint64_t f : floats) bytes += (f * 4 + 255) & ~255ull;
    if (!strata::gpu::alloc_device(&dc_arena_, bytes)) {
        err = "verify: the saved commit rows (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return false;
    }
    uint8_t* p = static_cast<uint8_t*>(dc_arena_);
    commitd_ = reinterpret_cast<int32_t*>(p);
    p += (nS * CB * 4 + 255) & ~255ull;
    float** dst[6] = {&dc_qkv_, &dc_h_, &dc_gate_, &dc_beta_, &dc_idx_, &dc_hist_};
    for (int i = 0; i < 6; ++i) {
        *dst[i] = reinterpret_cast<float*>(p);
        p += (floats[i] * 4 + 255) & ~255ull;
    }
    if (!mapped((size_t) (nS * CB * 4 + 16), (void**) &h_commitd_, (void**) &m_commitd_)) {
        err = "verify: the deferred commit staging failed";
        return false;
    }
    dc_rows_ = rows;
    std::fprintf(stderr, "xestrata verify: pipelined batch windows commit after the verdict (layers [%lld, %lld), %d rows, "
                         "%.1f MiB saved rows)\n", (long long) lb_, (long long) le_, rows, (double) bytes / 1048576.0);
    return true;
}

bool Verifier::capture_deferred(const int* rows, int S, int hbase, std::string& err) {
    using namespace strata::kernels;
    if (!ensure_batch_scratch(S, err)) return false;
    const std::vector<int> key = batch_key(rows, S, hbase);
    strata::gpu::Graph*& sex = save_bm_[key];
    strata::gpu::Graph*& cex = dcommit_bm_[key];
    if (sex != nullptr && cex != nullptr) return true;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t R = dc_rows_, CB = 2 + MT, nQ = g.n_qsa_layers();
    const bool gdn_bf16 = ss_->gdn_state_bf16;
    const uint64_t gdn_state_slots =
        gdn_recurrent_slots((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, gdn_bf16);
    const uint64_t gdn_floats = gdn_state_slots + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * g.hc_dim();
    const bool ple = ss_->ple.ready() && ple_stage();
    auto layer_index = [&](int64_t& qsa_index, int64_t& gdn_index) {
        qsa_index = gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
    };
    auto finish = [&](strata::gpu::Graph*& ex, bool ok, const char* what) {
        if (!ok) {
            strata::gpu::abandon_capture(cs_);
            if (err.empty()) err = std::string(what) + "failed";
            return false;
        }
        if (!strata::gpu::end_capture(cs_, &ex)) {
            err = std::string(what) + strata::gpu::last_error();
            return false;
        }
        return true;
    };
    // the save: the window's rows [0, S) of the scratch the commit replays -> the group's saved rows [hbase, +S)
    if (sex == nullptr) {
        if (!strata::gpu::begin_capture(cs_)) { err = "verify: begin save capture failed"; return false; }
        bool ok = true;
        try {
            int64_t qsa_index = 0, gdn_index = 0;
            layer_index(qsa_index, gdn_index);
            for (int64_t l = lb_; l < le_; ++l) {
                if (!is_qsa_layer(g, l)) {
                    copy_from_mapped(dc_qkv_ + (size_t) (gdn_index * R + hbase) * C, qkv_L_ + (size_t) gdn_index * MT * C,
                                     S * C, cs_);
                    copy_from_mapped(dc_h_ + (size_t) (gdn_index * R + hbase) * C, h_L_ + (size_t) gdn_index * MT * C,
                                     S * C, cs_);
                    copy_from_mapped(dc_gate_ + (size_t) (gdn_index * R + hbase) * HV,
                                     gate_L_ + (size_t) gdn_index * MT * HV, S * HV, cs_);
                    copy_from_mapped(dc_beta_ + (size_t) (gdn_index * R + hbase) * HV,
                                     beta_L_ + (size_t) gdn_index * MT * HV, S * HV, cs_);
                    ++gdn_index;
                } else {
                    copy_from_mapped(dc_idx_ + (size_t) (qsa_index * R + hbase) * ID,
                                     idx_raw_L_ + (size_t) qsa_index * MT * ID, S * ID, cs_);
                    ++qsa_index;
                }
            }
            if (ple) copy_from_mapped(dc_hist_ + (size_t) hbase * HS, hist_snap_, S * HS, cs_);
        } catch (const std::exception& e) {
            err = std::string("verify save: ") + e.what();
            ok = false;
        }
        if (!finish(sex, ok, "verify: save capture: ")) return false;
    }
    // the commit: as capture_commit_batch, replaying the saved rows; the accepted prefixes come from commitd_
    if (cex == nullptr) {
        if (!strata::gpu::begin_capture(cs_)) { err = "verify: begin deferred commit capture failed"; return false; }
        bool ok = true;
        try {
            for (int t = 0; t < S; ++t)
                if (t == 0 || rows[t] != rows[t - 1])
                    copy_i32_from_mapped(commitd_ + (size_t) rows[t] * CB, m_commitd_ + (size_t) rows[t] * CB, CB, cs_);
            int64_t qsa_index = 0, gdn_index = 0;
            layer_index(qsa_index, gdn_index);
            for (int64_t l = lb_; l < le_ && ok; ++l) {
                const LayerView v(*wt_, l);
                if (!is_qsa_layer(g, l)) {
                    const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                    if (!wnm) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        SessionState& sx = *slots_[(size_t) rows[first]];
                        const int32_t* keep = commitd_ + (size_t) rows[first] * CB;
                        float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                        float* conv = state + gdn_state_slots;
                        const int64_t row = gdn_index * R + hbase + first;
                        gdn_conv_commit(conv, dc_qkv_ + (size_t) row * C, (int) C, keep, cs_);
                        // z only feeds the norm's output, which the commit discards (y_dummy_): the window scratch will do
                        gdn_step_norm_multi(state, dc_h_ + (size_t) row * C, (int) C, dc_gate_ + (size_t) row * HV,
                                            dc_beta_ + (size_t) row * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_dummy_ + (size_t) first * ZV,
                                            (int) g.ssm_k_heads, (int) HV, t - first, keep, cs_,
                                            t - first > 1 ? t - first : 0, nullptr, nullptr, nullptr,
                                            sx.gdn_state_bf16);
                    }
                    ++gdn_index;
                } else {
                    const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wikn) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                        copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS, TS, cs_);
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                           st.idx_pooled_q8, st.idx_pooled_q8_s, st.idx_dead_q8, st.idx_dead_q8_s};
                        for (int u = first; u < t; ++u)
                            native_qsa_indexer_append(dc_idx_ + (size_t) (qsa_index * R + hbase + u) * ID,
                                                      commitd_ + (size_t) rows[first] * CB + 2 + (u - first), 0,
                                                      (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                      rope_scaling(), cs_);
                        if (st.twindex != nullptr && st.twindex_layer >= 0)
                            st.twindex->compress_steps(st.twindex_layer, commitd_ + (size_t) rows[first] * CB + 2, 1,
                                                       t - first, st.max_cells, cs_);
                    }
                    ++qsa_index;
                }
            }
            if (ok && ple)
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    copy_indexed(slots_[(size_t) rows[first]]->ple_hist, dc_hist_ + (size_t) (hbase + first) * HS, HS,
                                 commitd_ + (size_t) rows[first] * CB + 1, HS, cs_);
                }
        } catch (const std::exception& e) {
            err = std::string("verify deferred commit: ") + e.what();
            ok = false;
        }
        if (!finish(cex, ok, "verify: deferred commit capture: ")) return false;
    }
    return true;
}

bool Verifier::batch_launch_rows(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                                 std::string& err) {
    const OnDevice on_device(device_);
    if (dc_rows_ < 1) { err = "verify: batch_launch_rows without init_deferred_commit"; return false; }
    if (b_running_) { err = "verify: batch_launch_rows while this stage is busy"; return false; }
    if (S < 1 || hbase < 0 || hbase + S > dc_rows_) { err = "verify: a pipelined window outside the saved rows"; return false; }
    staging_deferred_ = true;
    const bool staged = stage_batch(rows, S, hbase, tokens, pos, err);
    staging_deferred_ = false;
    if (!staged || !capture_deferred(rows, S, hbase, err) || !ensure_batch_event(err)) return false;
    if (le_ < g_->n_layers && out_handoff_ != nullptr && !out_handoff_->before_pack(hbase, S, err)) {
        if (ss_ != nullptr) ss_->mark_corrupt(err);
        return false;
    }
    const std::vector<int> key = batch_key(rows, S, hbase);
    const std::vector<int> ekey = exec_batch_key(rows, S, hbase, last_batch_below_bound_);
    // the save right behind the window, as batch_launch queues its commit: both before the host serves a layer
    if (!strata::gpu::graph_launch(exec_bm_[ekey], cs_) || !strata::gpu::graph_launch(save_bm_[key], cs_, ev_batch_)) {
        err = std::string("verify: batch launch: ") + strata::gpu::last_error();
        if (ss_ != nullptr) ss_->mark_corrupt(err);
        return false;
    }
    if (lb_ > 0 && in_handoff_ != nullptr && !in_handoff_->mark_rx_read_done(hbase, cs_, err)) {
        if (ss_ != nullptr) ss_->mark_corrupt(err);
        return false;
    }
    (void) strata::gpu::stream_idle(cs_);
    b_running_ = true;
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    b_last_ = Clock::now();
    return true;
}

bool Verifier::batch_commit_rows(const int* rows, int S, int hbase, const int* keep, const int32_t* tokens,
                                 const int64_t* pos, std::string& err) {
    const auto it = dcommit_bm_.find(batch_key(rows, S, hbase));
    if (it == dcommit_bm_.end() || it->second == nullptr) { err = "verify: a deferred commit without its window"; return false; }
    const int64_t CB = 2 + max_t_;
    // Each slot's accepted prefix.  The graph reads it from mapped memory when it runs; this slot's entry is written
    // again only at its next verdict, which comes after its next window has passed this stage - behind this commit.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        const int n = keep[rows[first]];
        if (n < 1 || n > t - first) { err = "verify: accepted prefix is outside its slot group"; return false; }
        int32_t* c = h_commitd_ + (size_t) rows[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < max_t_; ++j) c[2 + j] = j < n ? (int32_t) pos[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens), the accepted rows only
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            SessionState& sx = *slots_[(size_t) rows[first]];
            for (int u = first; u < first + keep[rows[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = tokens[u];
            }
        }
    return true;
}

bool Verifier::batch_commit_rows_submit(const int* rows, int S, int hbase, std::string& err) {
    const OnDevice on_device(device_);
    if (b_running_) { err = "verify: a deferred commit while this stage runs a window"; return false; }
    const auto it = dcommit_bm_.find(batch_key(rows, S, hbase));
    if (it == dcommit_bm_.end() || it->second == nullptr) { err = "verify: a deferred commit without its window"; return false; }
    if (!strata::gpu::graph_launch(it->second, cs_)) {
        err = std::string("verify: deferred commit launch: ") + strata::gpu::last_error();
        return false;
    }
    (void) strata::gpu::stream_idle(cs_);
    return true;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    // Check corruption BEFORE returning idle 1 so re-polling after failure never masks corruption (v5 §2.1.2).
    if (ss_ != nullptr && ss_->is_corrupt()) {
        b_running_ = false;
        err = "verify batch: session is corrupt (" + ss_->corrupt_reason() + ")";
        return -1;
    }
    if (!b_running_) return 1;
    const OnDevice on_device(device_);
    const int S = last_t_;
    while (b_k_ < b_steps_) {
        const uint32_t want = (uint32_t) (b_k_ + 1);
        if (win_.rung() < want) {
            const auto now = Clock::now();
            if (now - b_last_ > std::chrono::milliseconds(2)) {
                const strata::gpu::Status st = strata::gpu::event_status(ev_batch_);
                if (st == strata::gpu::Status::Failed) {
                    err = "verify batch: layer " + std::to_string(lb_ + b_k_) + ": " + strata::gpu::last_error();
                    b_running_ = false;
                    if (ss_ != nullptr) ss_->mark_corrupt(err);
                    return -1;
                }
                if (st == strata::gpu::Status::Done && win_.rung() < want) {
                    err = "verify batch: layer " + std::to_string(lb_ + b_k_) + " never rang (graph finished)";
                    b_running_ = false;
                    if (ss_ != nullptr) ss_->mark_corrupt(err);
                    return -1;
                }
                if (now - b_last_ > std::chrono::seconds(20)) {
                    err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_);
                    b_running_ = false;
                    if (ss_ != nullptr) ss_->mark_corrupt(err);
                    return -1;
                }
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        if (!win_.answer(want, 0, 1, 0, S, lb_ + b_k_, pool, user, err)) {
            b_running_ = false;
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            win_.release(cs_);
            return -1;
        }
        progress_tick();
        ms_pool += ms_since(b);
        b_last_ = Clock::now();
        ++b_k_;
    }
    strata::gpu::Status st = strata::gpu::event_status(ev_batch_);
    if (st == strata::gpu::Status::Done) st = win_.copies_status();   // (the copies: no host function of this
    if (st == strata::gpu::Status::Failed) {                                         // window may raise flag B in the next)
        err = std::string("verify batch: the window's commit: ") + strata::gpu::last_error();
        b_running_ = false;
        if (ss_ != nullptr) ss_->mark_corrupt(err);
        return -1;
    }
    if (st == strata::gpu::Status::Pending) {
        if (Clock::now() - b_last_ > std::chrono::seconds(20)) {
            err = "verify batch: the window's commit did not finish";
            b_running_ = false;
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            return -1;
        }
        return 0;
    }
    if (last_stage()) {
        if (!sample_rows(S, err)) {
            b_running_ = false;
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            return -1;
        }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    } else if (next_ != nullptr) {   // non-blocking transfer for --batch-groups single-thread pump (v5 §2.1.2 V4B02)
        int xfer_st = -1;
        if (!next_->transfer_rows_nb(row_base_, S, xfer_st, err)) {
            b_running_ = false;
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            return -1;
        }
        if (xfer_st == 0) {
            if (Clock::now() - b_last_ > std::chrono::seconds(20)) {
                err = "verify batch: timed out waiting for previous handoff slot rx_read_done";
                b_running_ = false;
                if (ss_ != nullptr) ss_->mark_corrupt(err);
                return -1;
            }
            return 0;
        }
    } else {
        err = "verify batch: non-final stage missing next StageLink";
        b_running_ = false;
        if (ss_ != nullptr) ss_->mark_corrupt(err);
        return -1;
    }
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

// A batch window's rows sampled outside the graph: a sampled slot's, a penalised one's (its reply tail and the
// tokens this window fed to it, `slot_penalty_rows`), one whose request has a logit bias of its own
// (set_slot_logit_bias), and with a grammar's masks set (set_allowed: a slot with a grammar, the engine's
// batch_step) every row, each with its own row of the masks - the graph's argmax knows no mask, and a slot without a
// grammar has a row that allows every token.  A plain greedy slot with none of these keeps the window's argmax
// token, untouched.  Every row is drawn as a solo window draws it: Philox(seed, position), its own parameters.
bool Verifier::sample_rows(int S, std::string& err) {
    const auto penalised = [](const strata::kernels::SamplerParams& sp) {
        return sp.penalty_last_n > 0 &&
               (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
    };
    bool any = false;
    const size_t words = (size_t) ((n_vocab_ + 31) / 32);
    // the penalty-history rows of this window, built once: the widest of its windows is every row's stride, and a
    // row counts only its own penalty_last_n of it
    int h = 0;
    for (int t = 0; t < S; ++t) {
        const strata::kernels::SamplerParams& sp = slot_sp_[(size_t) last_rows_[t]];
        if (penalised(sp)) h = std::max(h, std::min(sp.penalty_last_n, strata::kernels::kPenaltyWindowCap));
    }
    if (h > 0) {
        std::vector<const int32_t*> tails(slots_.size(), nullptr);
        std::vector<int64_t> n_tails(slots_.size(), 0);
        for (size_t b = 0; b < slots_.size() && b < slot_tail_.size(); ++b) {
            tails[b] = slot_tail_[b].data();
            n_tails[b] = (int64_t) slot_tail_[b].size();
        }
        std::vector<int32_t> hrows((size_t) S * (size_t) h, -1);
        strata::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails.data(), n_tails.data(), h, hrows.data());
        const OnDevice on_hist(device_);
        const size_t need = (size_t) S * (size_t) h;
        if (slot_hist_cap_ < need) {
            if (slot_hist_d_ != nullptr) strata::gpu::free(slot_hist_d_);
            slot_hist_d_ = nullptr;
            if (!strata::gpu::alloc_device(&slot_hist_d_, need * sizeof(int32_t))) {
                err = "verify batch: the penalty history's allocation failed";
                return false;
            }
            slot_hist_cap_ = need;
        }
        if (!strata::gpu::copy(slot_hist_d_, hrows.data(), need * sizeof(int32_t))) {
            err = "verify batch: the penalty history's upload failed";
            return false;
        }
    }
    std::vector<strata::kernels::SamplerParams> params((size_t) S);
    for (int t = 0; t < S; ++t) {
        auto& sp = params[(size_t) t];
        sp = slot_sp_[(size_t) last_rows_[t]];
        const bool pen = h > 0 && penalised(sp);
        if (!allowed_on_ && !sp.logit_bias && !pen && (sp.greedy || sp.temperature <= 0.0f)) {
            sp.penalty_last_n = -1;  // keep the window's argmax
            continue;
        }
        sp.counter = (uint64_t) last_pos_b_[t];
        if (!pen) sp.penalty_last_n = 0;
        sp.allowed = allowed_on_ ? allowed_device_ + (size_t) t * words : nullptr;
        any = true;
    }
    if (any) {
        const OnDevice on_params(device_);
        if (slot_params_cap_ < (size_t) S) {
            if (slot_params_d_) strata::gpu::free(slot_params_d_);
            slot_params_d_ = nullptr;
            slot_params_cap_ = 0;
            if (!strata::gpu::alloc_device(&slot_params_d_, (size_t) S * sizeof(params[0]))) {
                err = "verify batch: the sampler parameters' allocation failed";
                return false;
            }
            slot_params_cap_ = (size_t) S;
        }
        if (!strata::gpu::copy(slot_params_d_, params.data(), (size_t) S * sizeof(params[0]))) {
            err = "verify batch: the sampler parameters' upload failed";
            return false;
        }
        strata::kernels::sample_token_rows(head_logits_, S, (int) n_vocab_, h ? slot_hist_d_ : nullptr, h,
                                           slot_params_d_, m_out_, cs_);
    }
    if (any && !strata::gpu::stream_sync(cs_)) { err = "verify batch: the row sampling failed"; return false; }
    return true;
}

// #879: STRATA_NAN_GUARD=0 turns the guard off (no kernel is recorded; the graphs are captured once, so it is read once)
bool Verifier::nan_guard_on() {
    static const bool on = [] {
        const char* v = strata::env_get("NAN_GUARD");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

namespace {
// STRATA_NAN_INJECT=<n>[,<n>...] (debug): the windows (counted from 1 over the process) the guard reports as non-finite
const std::vector<long long>& nan_inject_list() {
    static const std::vector<long long> list = [] {
        std::vector<long long> v;
        if (const char* e = strata::env_get("NAN_INJECT"))
            for (const char* q = e; *q != 0;) {
                char* end = nullptr;
                const long long n = std::strtoll(q, &end, 10);
                if (end == q) break;
                if (n > 0) v.push_back(n);
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return list;
}
std::atomic<long long> g_nf_windows{0};
}  // namespace

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    nf_row_ = -1;
    nf_pos_ = -1;
    nf_mask_ = 0;
    if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;   // (a stage without the head checks nothing)
    const volatile uint32_t* f = h_nf_;
    for (int t = 0; t < T && t < std::max(max_t_, (int) strata::kernels::kVerifyNarrowT); ++t)
        for (int b = 0; b < strata::kernels::kNonfiniteBlocks; ++b)
            if (f[t * strata::kernels::kNonfiniteBlocks + b] != 0) { nf_mask_ |= 1u << t; break; }
    const std::vector<long long>& inject = nan_inject_list();
    if (!inject.empty()) {
        const long long k = g_nf_windows.fetch_add(1) + 1;
        if (nf_mask_ == 0 && std::find(inject.begin(), inject.end(), k) != inject.end()) {
            nf_mask_ = 1u;
            std::fprintf(stderr, "xestrata verify: XESTRATA_NAN_INJECT: window %lld reported as non-finite\n", k);
        }
    }
    for (int t = 0; t < T && nf_row_ < 0; ++t)
        if ((nf_mask_ >> t) & 1u) nf_row_ = t;
    if (nf_row_ >= 0) nf_pos_ = pos_b != nullptr ? pos_b[nf_row_] : last_pos0_ + nf_row_;
}

bool Verifier::copy_logits(int t, float* host) const {
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    const OnDevice on_device(device_);   // as read_logits
    return strata::gpu::copy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float));
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    // run() synchronized its stream before returning, so the head of this window is complete
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    const OnDevice on_device(device_);   // as read_logits
    if (!strata::gpu::copy(h.data(), head_logits_, h.size() * sizeof(float))) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
    // STRATA_FORCE_FAULT=<m>:<bias> (test only, off by default): adds <bias> to the logit of every token id divisible
    // by <m> before the rows are scored, so the token-forcing checker (tools/force_check.py) can be shown to reject a
    // faulty build
    struct Fault { long long every = 0; float bias = 0.0f; };
    static const Fault fault = [] {
        Fault f;
        if (const char* v = strata::env_get("FORCE_FAULT"); v != nullptr) {
            char* end = nullptr;
            const long long e = std::strtol(v, &end, 10);
            bool ok = false;
            if (end != v && *end == ':') {
                char* bend = nullptr;
                const float b = std::strtof(end + 1, &bend);
                if (bend != end + 1) { f.bias = b; ok = true; }
            }
            f.every = ok ? e : 0;
        }
        if (f.every < 0) f.every = 0;
        return f;
    }();
    if (fault.every > 0)
        for (int t = 0; t < T; ++t)
            for (int64_t v = 0; v < n_vocab_; v += fault.every)
                h[(size_t) t * (size_t) n_vocab_ + (size_t) v] += fault.bias;
    static const int topk = [] {
        const char* v = strata::env_get("LOGPOS_TOPK");
        return v != nullptr ? (int) std::clamp(std::strtol(v, nullptr, 10), 0L, 256L) : 0;
    }();
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(std::max(sum, 1.0));   // sum holds the top token's exp(0) = 1
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) pos0 + t, (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

namespace { bool g_commit_async = false; }
void Verifier::set_commit_async(bool on) { g_commit_async = on && strata::env_get("COMMIT_SYNC") == nullptr; }

bool Verifier::commit(int n_keep, std::string& err) {
    if (tp_degree_ > 1 && tp_rank_ == 0 && !tp_internal_call_) {
        return commit_tp(n_keep, err);
    }
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    const Clock::time_point t0 = Clock::now();
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    if (tp_degree_ <= 1 && last_t_ == 1 && !last_batch_ && !always_publish_ && one_token_self_commit()) {
        // a one-token window has advanced the state itself (record_window): no commit graph
        const auto& la = strata::kernels::flash_loop::adapter();
        if (la.loaded() && !bypass_loaded_)
            loop_cd_in_thinking_ = strata::kernels::flash_loop::think_state_after(
                last_tokens_, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
        if (ple_stage())
            for (int t = 0; t < n_keep; ++t) {
                ss_->ple_prev[0] = ss_->ple_prev[1];
                ss_->ple_prev[1] = last_tokens_[t];
            }
        ms_commit += ms_since(t0);
        return next_ == nullptr || next_->commit(n_keep, err);
    }
    // set_gdn_defer: the GDN state is left to the next window (its graph runs the stashed rows); not after a batch
    // window, whose graph carries none
    const bool defer = gdn_defer_ && !last_batch_ && defer_ok();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata::gpu::Graph* const& commit_g = defer ? commit_def_exec_ : commit_exec_;
    if (!eager_graph_ && commit_g == nullptr) {
        if (!capture_commit(err, defer)) {
            switch_to_eager("commit capture", err);
            err.clear();
        }
    }
    bool commit_marked = false;
    if (eager_graph_ || commit_g == nullptr) {
        if (!record_commit(err, defer)) return false;
    } else {
        const bool le = strata::gpu::graph_launch(commit_g, cs_, g_commit_async ? commit_done_ : nullptr);
        if (!le) {
            switch_to_eager("commit graph launch", strata::gpu::last_error());
            if (!record_commit(err, defer)) return false;
        } else if (g_commit_async) {
            commit_marked = true;
        }
    }
    gdn_pend_ = defer;
    // set_commit_async: no wait here - the next window runs on the same queue after it, and the drafter (its own
    // queue) reads only this window's final rows and its own K/V.  h_commit_ is next written after the next window's
    // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit, which
    // goes on into a layer split's later stages).  Each stage's commit graph writes its own layers' state on its own
    // queue, so a layer split's stages commit without a wait as well (upstream kept the wait there).
    if (!g_commit_async) {
        if (!strata::gpu::stream_sync(cs_)) { err = std::string("verify: commit: ") + strata::gpu::last_error(); return false; }
    } else {
        if (!commit_marked && !strata::gpu::event_record(commit_done_, cs_)) {
            err = std::string("verify: commit event: ") + strata::gpu::last_error();
            return false;
        }
        commit_pending_ = true;
    }
    const auto& la = strata::kernels::flash_loop::adapter();
    if (la.loaded() && !bypass_loaded_)
        loop_cd_in_thinking_ = strata::kernels::flash_loop::think_state_after(
            last_tokens_, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit(n_keep, err);
}

// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service, the same commit
// graph.  Only the waits are split up: the host polls instead of spinning, so it can serve the other stage's window in
// between.  A one-token window does not commit itself here (always_publish_): a speculative window may be rolled back.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
// Issue #78: a lost device leaves a commit's event Pending for ever.  The old spin had neither an end nor a read of
// Failed, so host threads stayed in R until the server's silence timer.  Use the same 20 s bound as the window waits
// (wait_ring, service, done) and report the driver's error when the query fails.
bool wait_commit_event(const char* what, const strata::gpu::Event* ev, std::string& err) {
    const Clock::time_point since = Clock::now();
    strata::gpu::Status st;
    while ((st = strata::gpu::event_status(ev)) == strata::gpu::Status::Pending) {
        strata::platform::spin_pause(4096, 1);
        if (ms_since(since) > 20000.0) {
            err = std::string("verify: timed out waiting for ") + what;
            return false;
        }
    }
    if (st == strata::gpu::Status::Failed) {
        err = std::string("verify: ") + what + ": " + strata::gpu::last_error();
        return false;
    }
    return true;
}
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    // host-side state only: a GPU call from the watchdog's thread can wait behind a window that waits for the host
    uint32_t at = 0, rang = 0, served = 0, fa = 0, fb = 0;
    win_.diag(at, rang, served, fa, fb);
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; commit launched %d\n",
                 name, fl_active_ ? "IN FLIGHT" : "idle", last_t_, (long long) last_pos0_, (long long) fl_k_,
                 (long long) fl_total_, rang, served, fa, fb, (int) commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    if (!flush_gdn(err)) return false;   // set_gdn_defer: their graphs carry no stashed rows
    const OnDevice on_device(device_);
    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (win_.segmented()) { err = "verify: pipelined windows need a GPU whose running kernels see the host's writes"; return false; }
    if (!always_publish_) { err = "verify: pipelined windows need set_always_publish before init"; return false; }
    if (rt_dump_ || rt_replay_) { err = "XESTRATA_ROUTE_DUMP / XESTRATA_ROUTE_REPLAY: not with pipelined windows"; return false; }
    use_tw_ = ss_->twindex != nullptr && ss_->twindex->ready() && ss_->twindex->force_on();
    qsa_below_bound_ = stage_qsa_below_bound(1, use_tw_);
    qsa_slm_bound_ = false;
    if (!ensure_batch_scratch(max_t_, err)) return false;
    for (int T = 1; T <= max_t_; ++T)
        if (!capture(T, err)) return false;
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr && !strata::gpu::event_create(&ev_done_)) ||
        (ev_commit_ == nullptr && !strata::gpu::event_create(&ev_commit_))) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr && !strata::gpu::alloc_host(&prof_pin_, prof_h_.size() * 8))
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
    return true;
}

// The host staging of a pipelined window: run()'s, with the PLE rows from `ple_prev` (the window's verifier is idle,
// so its mapped rows are free to write)
bool Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + (size_t) t * kStepCount, pos0 + t, s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) (pos0 + t);
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) (pos0 + t);
    }
    stage_loop_cd_omega(T, tokens);
    if (ss.ple.ready() && ple_stage()) {
        uint32_t rows[kVerifyMaxT * PLE_N_HEADS];
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows + (size_t) t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        if (!ss.ple.table->gather_batch(rows, (size_t) T, h_ple_, err)) return false;
    }
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
    return true;
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if (!flush_gdn(err)) return false;   // set_gdn_defer: their graphs carry no stashed rows
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (!pl_stage(T, tokens, pos0, ple_prev, err)) return false;
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    if (!flush_gdn(err)) return false;   // set_gdn_defer: their graphs carry no stashed rows
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (exec_[T] == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
    if (!staged && !pl_stage(T, tokens, pos0, ss.ple_prev, err)) return false;
    // the previous commit's words (h_commit_) are rewritten by this window's: wait for that graph here, before this
    // window is launched, never in pl_commit_async behind it (on the B70 that wait did not return while the window
    // waited for this thread)
    if (commit_live_) {
        if (!wait_commit_event("the previous commit", ev_commit_, err)) return false;
        commit_live_ = false;
    }
    if (!prepare_twindex_graph(T, pos0, /*res=*/false, err) || !capture(T, err)) return false;
    win_.reset();
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ms_host += ms_since(t0);
    if (ss.is_corrupt()) {
        err = "verify: session is corrupt (" + ss.corrupt_reason() + ")";
        return false;
    }
    if (le_ < g_->n_layers && out_handoff_ != nullptr && !out_handoff_->before_pack(0, T, err)) {
        ss.mark_corrupt(err);
        return false;
    }
    if (!strata::gpu::graph_launch(exec_[T], cs_, fl_prof_ ? nullptr : ev_done_)) {
        err = std::string("verify: launch: ") + strata::gpu::last_error();
        ss.mark_corrupt(err);
        return false;
    }
    if (lb_ > 0 && in_handoff_ != nullptr && !in_handoff_->mark_rx_read_done(0, cs_, err)) {
        ss.mark_corrupt(err);
        return false;
    }
    if (fl_prof_) {
        strata::gpu::copy_async(prof_pin_, prof_, prof_h_.size() * 8, cs_);
        if (!strata::gpu::event_record(ev_done_, cs_)) { err = "verify: event record failed"; return false; }
    }
    (void) strata::gpu::stream_idle(cs_);
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

int Verifier::service(PoolMultiFn pool, void* user, std::string& err) {
    if (!fl_active_ || fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the dead-graph check nor the timeout below is due: return before the device switch
    // (upstream 6b392641).  The pipelined loop asks both stages' windows this millions of times a second while they
    // wait on their doorbells; upstream's host stalled inside one of those device switches with both stages waiting
    // on it.  The same answer as the loop below gives.  (A pipelined window always rings: always_publish_ keeps the
    // zero-doorbell graph off, see init.)
    if (win_.rung() < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
    }
    const OnDevice on_device(device_);
    const int T = fl_T_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = lb_ + fl_k_ / G;
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (win_.rung() < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const strata::gpu::Status st = strata::gpu::event_status(ev_done_);
                if (st == strata::gpu::Status::Failed) {
                    err = "verify: layer " + std::to_string(l) + ": " + strata::gpu::last_error();
                    return -1;
                }
                if (st == strata::gpu::Status::Done && win_.rung() < want) {
                    err = "verify: layer " + std::to_string(l) + " never rang (graph finished)";
                    return -1;
                }
            }
            if (now - fl_since_ms_ > 20000.0) {
                err = "verify: timed out at layer " + std::to_string(l);
                return -1;
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        if (!win_.answer(want, grp, G, tb, n, l, pool, user, err)) {
            fl_active_ = false;
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            win_.release(cs_);
            return -1;
        }
        progress_tick();
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

bool Verifier::done(std::string& err) {
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    strata::gpu::Status st = strata::gpu::event_status(ev_done_);
    if (st == strata::gpu::Status::Pending) {
        if (now_ms() - fl_since_ms_ > 20000.0) err = "verify: the window never finished";
        return false;
    }
    // no host function of this window may raise flag B in the next one
    if (st == strata::gpu::Status::Done) st = win_.copies_status();
    if (st == strata::gpu::Status::Failed) err = std::string("verify: the window: ") + strata::gpu::last_error();
    return st == strata::gpu::Status::Done;
}

bool Verifier::pl_finish(int32_t* out, std::string& err, bool emit_handoff) {
    using namespace strata::kernels;
    if (ss_ != nullptr && ss_->is_corrupt()) {
        fl_active_ = false;
        err = "verify: session is corrupt (" + ss_->corrupt_reason() + ")";
        return false;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
    const int T = fl_T_;
    if (le_ < g.n_layers) {   // an earlier stage: the hand-off is written
        if (!emit_handoff) return true;   // doomed window D / pl_drain: never emit unconsumed handoff ticket
        if (next_ == nullptr) {
            err = "verify: pipelined non-final stage missing next StageLink";
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            return false;
        }
        if (!next_->transfer_rows(0, T, err)) {
            if (ss_ != nullptr) ss_->mark_corrupt(err);
            return false;
        }
        return true;
    }
    const bool split_bonus = bonus_sampling_on_ && T >= 2;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool bonus_sampled = split_bonus && !bonus_sampling_.greedy && bonus_sampling_.temperature > 0.0f;
    bool used_traversal = false;
    if (head_sampling_ && (sampled || bonus_sampled || split_bonus || hist_d_ != nullptr ||
                           sampling_.logit_bias != nullptr || sampling_.logit_bias_alt != nullptr ||
                           sampling_.allowed != nullptr)) {   // run()'s host-side sampling, Philox(seed, pos0 + t)
        if (sampled && out != nullptr && T > 1 && draft_dists_n_ > 0 && strata::core::draft_verify_traversal_active()) {
            if (!try_traversal_verify(T, last_tokens_, last_pos0_, out, err)) {
                if (!err.empty()) return false;
            } else {
                used_traversal = true;
            }
        }
        if (!used_traversal) {
            SamplerParams sp = sampling_;
            sp.counter = (uint64_t) last_pos0_;
            const int32_t* main_hist = (hist_d_ != nullptr && hist_len_ > 0 && sp.penalty_last_n > 0) ? hist_d_ : nullptr;
            const int main_hlen = main_hist != nullptr ? hist_len_ : 0;
            if (split_bonus) {
                sample_tokens(head_logits_, T - 1, (int) n_vocab_, main_hist, main_hlen, sp, m_out_, cs_);
                SamplerParams bsp = bonus_sampling_;
                bsp.counter = (uint64_t) (last_pos0_ + T - 1);
                bsp.logit_bias = sampling_.logit_bias;
                bsp.logit_bias_alt = sampling_.logit_bias_alt;
                bsp.logit_bias_alt_mask = (T - 1 < 64) ? ((sampling_.logit_bias_alt_mask >> (T - 1)) & 1ull) : 0ull;
                const size_t words = ((size_t) n_vocab_ + 31) / 32;
                bsp.allowed = allowed_on_ && allowed_device_ != nullptr
                                  ? allowed_device_ + (size_t) (T - 1) * words
                                  : nullptr;
                const int32_t* b_hist = (hist_d_ != nullptr && hist_len_ > 0 && bsp.penalty_last_n > 0)
                                            ? hist_d_ + (size_t) (T - 1) * hist_len_
                                            : nullptr;
                const int b_hlen = b_hist != nullptr ? hist_len_ : 0;
                sample_tokens(head_logits_ + (size_t) (T - 1) * n_vocab_, 1, (int) n_vocab_, b_hist, b_hlen, bsp,
                              m_out_ + (T - 1), cs_);
            } else {
                sample_tokens(head_logits_, T, (int) n_vocab_, main_hist, main_hlen, sp, m_out_, cs_);
            }
            if (!strata::gpu::stream_sync(cs_)) {
                err = "verify: the head sampling failed";
                return false;
            }
        }
    }
    draft_dists_n_ = 0;
    bonus_sampling_on_ = false;
    if (out != nullptr && !used_traversal)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    progress_beat();
    return true;
}

bool Verifier::pl_commit_async(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // a replay (pl_launch waited for the one before): its graph reads the words below
        if (!wait_commit_event("the commit before", ev_commit_, err)) return false;
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!strata::gpu::graph_launch(commit_exec_, cs_, ev_commit_)) {
        err = std::string("verify: commit launch: ") + strata::gpu::last_error();
        return false;
    }
    commit_live_ = true;
    const auto& la = strata::kernels::flash_loop::adapter();
    if (la.loaded() && !bypass_loaded_)
        loop_cd_in_thinking_ = strata::kernels::flash_loop::think_state_after(
            last_tokens_, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
    if (ple_stage())
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    mix_cpu_distinct += o.mix_cpu_distinct; mix_cpu_routed += o.mix_cpu_routed;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.mix_cpu_distinct = o.mix_cpu_routed = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}

// ================================ THE NEXT STAGE IN THIS PROCESS (StageLink) ================================

bool InProcessStage::transfer_rows(int row0, int n, std::string& err) {
    if (next_ == nullptr || src_ == nullptr) {
        err = "InProcessStage::transfer_rows: unbound stage link";
        return false;
    }
    if (handoff_ != nullptr && handoff_->initialized()) {
        int st = -1;
        return handoff_->transfer_rows(row0, n, src_->stream(), next_->stream(), /*nonblocking=*/false, st, err) &&
               st == 1;
    }
    err = "InProcessStage::transfer_rows: StageHandoff not initialized";
    return false;
}

bool InProcessStage::transfer_rows_nb(int row0, int n, int& status_out, std::string& err) {
    status_out = -1;
    if (next_ == nullptr || src_ == nullptr) {
        err = "InProcessStage::transfer_rows_nb: unbound stage link";
        return false;
    }
    if (handoff_ != nullptr && handoff_->initialized()) {
        return handoff_->transfer_rows(row0, n, src_->stream(), next_->stream(), /*nonblocking=*/true, status_out, err);
    }
    err = "InProcessStage::transfer_rows_nb: StageHandoff not initialized";
    return false;
}

bool InProcessStage::can_run_tree_stage(int M, int64_t pos0, bool sampled, bool trav_ready) const {
    return next_ != nullptr && next_->can_run_tree_stage(M, pos0, sampled, trav_ready);
}

bool InProcessStage::run_tree_stage(const strata::spec::SpecTree& tree, int64_t pos0, PoolMultiFn pool, int32_t* out,
                                    std::string& err) {
    return next_ != nullptr && next_->run_tree_stage(tree, pos0, pool, user_, out, err);
}

bool InProcessStage::compact_tree_stage(const strata::spec::SpecTree& tree,
                                        const strata::spec::SpecTree::WalkResult& walk, std::string& err) {
    return next_ != nullptr && next_->compact_tree_stage(tree, walk, err);
}

bool InProcessStage::sync_tree_stage_done(std::string& err) {
    return next_ != nullptr && next_->sync_tree_stage_done(err);
}

void InProcessStage::set_tree_accepted_tokens(const strata::spec::SpecTree& tree,
                                              const strata::spec::SpecTree::WalkResult& walk) {
    if (next_ != nullptr) next_->set_tree_accepted_tokens(tree, walk);
}

bool InProcessStage::drain_and_drop_graphs(std::string& err) {
    return next_ == nullptr || next_->drain_and_drop_graphs(err);
}
bool InProcessStage::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, int32_t* out,
                         std::string& err) {
    return next_->run(T, tokens, pos0, pool, user_, out, err);
}
bool InProcessStage::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos,
                                   PoolMultiFn pool, int32_t* out, std::string& err) {
    return next_->run_slot_rows(rows, S, tokens, pos, pool, user_, out, err);
}
bool InProcessStage::commit(int n_keep, std::string& err) { return next_->commit(n_keep, err); }
bool InProcessStage::commit_slot_prefixes(const int* keep, std::string& err) {
    return next_->commit_slot_prefixes(keep, err);
}
bool InProcessStage::wait_commit(std::string& err) { return next_->wait_commit(err); }
void InProcessStage::set_sampling(const strata::kernels::SamplerParams& sp) { next_->set_sampling(sp); }
void InProcessStage::set_draft_dists(const strata::spec::DraftDist* dists, int n) { next_->set_draft_dists(dists, n); }
void InProcessStage::set_bonus_sampling(const strata::kernels::SamplerParams* sp) { next_->set_bonus_sampling(sp); }
void InProcessStage::set_slot_sampling(int slot, const strata::kernels::SamplerParams& sp) {
    next_->set_slot_sampling(slot, sp);
}

void InProcessStage::set_slot_history(int slot, const int32_t* tail, int64_t n) {
    next_->set_slot_history(slot, tail, n);
}

bool InProcessStage::set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err) {
    return next_->set_slot_logit_bias(slot, bias, err);
}
void InProcessStage::set_head_sampling(bool on) { next_->set_head_sampling(on); }
bool InProcessStage::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    return next_->set_logit_bias(bias, err);
}
bool InProcessStage::set_logit_bias_alt(const std::vector<float>& bias, std::string& err) {
    return next_->set_logit_bias_alt(bias, err);
}
void InProcessStage::set_logit_bias_alt_mask(uint64_t mask) {
    next_->set_logit_bias_alt_mask(mask);
}
bool InProcessStage::set_allowed(const uint32_t* rows, int T, std::string& err) {
    return next_->set_allowed(rows, T, err);
}
bool InProcessStage::set_route_prior(bool on, std::string& err) { return next_->set_route_prior(on, err); }
bool InProcessStage::set_loop_request(int passes, float cd_omega, bool cd_thinking, bool in_thinking,
                                      std::string& err) {
    return next_->set_loop_request(passes, cd_omega, cd_thinking, in_thinking, err);
}
void InProcessStage::set_loop_cd_in_thinking(bool in_thinking) { next_->set_loop_cd_in_thinking(in_thinking); }
void InProcessStage::set_history(const int32_t* history, int history_len) { next_->set_history(history, history_len); }
bool InProcessStage::read_logits(int rows, float* host, std::string& err) const {
    return next_->read_logits(rows, host, err);
}
bool InProcessStage::copy_logits(int t, float* host) const { return next_->copy_logits(t, host); }
int InProcessStage::nonfinite_row() const { return next_->nonfinite_row(); }
int64_t InProcessStage::nonfinite_pos() const { return next_->nonfinite_pos(); }
bool InProcessStage::nonfinite_in(int t) const { return next_->nonfinite_in(t); }
bool InProcessStage::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                                     std::string& err) {
    return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
}
const float* InProcessStage::final_R_all() const { return next_->final_R_all(); }
void InProcessStage::release_gpu_waits() { if (next_ != nullptr) next_->release_gpu_waits(); }
bool InProcessStage::recover_after_release(std::string& err) {
    return next_ == nullptr || next_->recover_after_release(err);
}
bool InProcessStage::was_released() const { return next_ != nullptr && next_->was_released(); }

}  // namespace strata::core
