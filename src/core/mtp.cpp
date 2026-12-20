// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/mtp.cpp - see include/strata/core/mtp.hpp.
#include "strata/core/mtp.hpp"
#include "strata/kernels/draft_head.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/progress.hpp"

#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/kv_i4r.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/spin_wait.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <immintrin.h>
#include <new>
#include <sstream>
#include <vector>

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;

// STRATA_MTP_CATCHUP_ALL=1 catches the drafter's K/V up for the whole verified window, rejected rows included
bool mtp_catchup_all() {
    static const bool on = [] {
        const char* v = strata::env_get("MTP_CATCHUP_ALL");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

// XESTRATA_MTP_DEVICE_CHAIN=0 disables back-to-back device-side draft chain bursting (default: 1 = on)
bool mtp_device_chain_enabled() {
    static const bool on = [] {
        const char* v = strata::env_get("MTP_DEVICE_CHAIN");
        return v == nullptr || v[0] == '\0' || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
constexpr int GGML_Q8_0 = 8;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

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

uint64_t s2_blob_bytes(const ModelGeometry& g) {
    return 3ull * (uint64_t) g.n_embd * (uint64_t) g.n_ff * 18ull / 64ull;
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

// 64-bit seek/tell on a `FILE*`: `fseek`/`ftell` take a 32-bit `long` on Windows and would wrap past 2 GiB.
#if defined(_WIN32)
#define STRATA_FILE_SEEK64(f, o, w) _fseeki64((f), (long long) (o), (w))
#define STRATA_FILE_TELL64(f) _ftelli64(f)
#else
#define STRATA_FILE_SEEK64(f, o, w) fseeko((f), (off_t) (o), (w))
#define STRATA_FILE_TELL64(f) ftello(f)
#endif

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    // Read the dense blob in large chunks through fread.
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    // A `FILE*` has no destructor and the short-read path below returns early: the guard closes on every path.
    struct Closer {
        FILE* f;
        ~Closer() { if (f != nullptr) std::fclose(f); }
    } closer{f};
    if (STRATA_FILE_SEEK64(f, 0, SEEK_END) != 0) return false;
    const long long n = (long long) STRATA_FILE_TELL64(f);
    if (n < 0 || STRATA_FILE_SEEK64(f, 0, SEEK_SET) != 0) return false;
#if !defined(_WIN32)
    strata::platform::advise_willneed(fileno(f), 0, (uint64_t) n);
#endif
    out.resize((size_t) n);
    return n == 0 || std::fread(out.data(), 1, (size_t) n, f) == (size_t) n;
}

}  // namespace

MtpDrafter::~MtpDrafter() {
    if (cs_) strata::gpu::stream_sync(cs_);
    for (auto& e : prefill_exec_) if (e) strata::gpu::graph_destroy(e);
    for (auto& e : prefill_dev_exec_) if (e) strata::gpu::graph_destroy(e);
    if (pf_dev_) strata::gpu::free(pf_dev_);
    if (pf_ev_) strata::gpu::event_destroy(pf_ev_);
    if (pf_r_done_) strata::gpu::event_destroy(pf_r_done_);
    if (pf_host_) strata::gpu::free(pf_host_);
    for (auto& e : round_exec_) if (e) strata::gpu::graph_destroy(e);
    for (auto& e : step_exec_) if (e) strata::gpu::graph_destroy(e);
    for (auto& e : round_exec_c_) if (e) strata::gpu::graph_destroy(e);
    for (auto& e : step_exec_c_) if (e) strata::gpu::graph_destroy(e);
    if (cparams_) strata::gpu::free(cparams_);
    if (cring_) strata::gpu::free(cring_);
    if (dinv_) strata::gpu::free(dinv_);
    if (cscratch_) strata::gpu::free(cscratch_);
    if (h_cparams_) strata::gpu::free(h_cparams_);
    if (h_chist_) strata::gpu::free(h_chist_);
    if (h_cdist_) strata::gpu::free(h_cdist_);
    if (ev_chain_) strata::gpu::event_destroy(ev_chain_);
    for (strata::gpu::Event* e : ev_step_) if (e) strata::gpu::event_destroy(e);
    if (ev_draft_) strata::gpu::event_destroy(ev_draft_);
    if (h_force_) strata::gpu::free(h_force_);
    if (cs_) strata::gpu::stream_destroy(cs_);
    if (side_) strata::gpu::stream_destroy(side_);
    if (owns_weights_ && dense_) strata::gpu::free(dense_);
    if (owns_weights_ && hc_q8_) strata::gpu::free(hc_q8_);
    if (owns_weights_ && experts_) strata::gpu::free(experts_);
    if (state_arena_) strata::gpu::free(state_arena_);
    if (arena_) strata::gpu::free(arena_);
    if (head_logits_) strata::gpu::free(head_logits_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_};
    for (void* h : hosts) if (h) strata::gpu::free(h);
}

void MtpDrafter::release() {
    this->~MtpDrafter();
    new (this) MtpDrafter();
}

void MtpDrafter::release_weights(bool keep_head) {
    if (dense_ == nullptr) return;
    const OnDevice on_device(device_);
    if (cs_) strata::gpu::stream_sync(cs_);
    if (side_) strata::gpu::stream_sync(side_);
    for (strata::gpu::Graph** arr : {prefill_exec_, prefill_dev_exec_, round_exec_, step_exec_, round_exec_c_, step_exec_c_})
        for (int i = 0; i < 9; ++i)
            if (arr[i]) { strata::gpu::graph_destroy(arr[i]); arr[i] = nullptr; }
    auto drop = [](auto*& p) {
        if (p) strata::gpu::free(p);
        p = nullptr;
    };
    drop(pf_dev_);
    drop(pf_host_);
    drop(cparams_);
    drop(cring_);
    drop(dinv_);
    drop(cscratch_);
    drop(h_cparams_);
    drop(h_chist_);
    drop(h_cdist_);
    m_cdist_ = nullptr;
    n_draft_dists_ = 0;
    drop(h_force_);
    drop(arena_);
    drop(head_logits_);
    if (owns_weights_) {
        drop(dense_);
        drop(hc_q8_);
        drop(experts_);
    }
    dense_ = nullptr;
    hc_q8_ = nullptr;
    router_q8_ = nullptr;
    experts_ = nullptr;
    drop(h_tok_);
    drop(h_step_);
    drop(h_pos_);
    drop(h_row_);
    drop(h_out_);
    drop(h_prob_);
    if (pf_ev_) { strata::gpu::event_destroy(pf_ev_); pf_ev_ = nullptr; }
    if (pf_r_done_) { strata::gpu::event_destroy(pf_r_done_); pf_r_done_ = nullptr; }
    pf_r_done_live_ = false;
    if (ev_chain_) { strata::gpu::event_destroy(ev_chain_); ev_chain_ = nullptr; }
    for (strata::gpu::Event*& e : ev_step_)
        if (e) { strata::gpu::event_destroy(e); e = nullptr; }
    if (ev_draft_) { strata::gpu::event_destroy(ev_draft_); ev_draft_ = nullptr; }
    sketch_.reset();
    int2_.reset();
    if (!keep_head) {
        subset_.reset();
        shortlist_.reset();
        dhead_ = nullptr;
        dvocab_ = nullptr;
        zero_copy_sub_ = false;
    }
    tensors_.clear();
}

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "bf16") return (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const uint8_t* MtpDrafter::hc_q8(const char* name) const {
    if (hc_q8_ == nullptr) return nullptr;
    for (const auto& t : tensors_)
        if (t.name == name && t.hc_q8_off != ~uint64_t{0}) return hc_q8_ + t.hc_q8_off;
    return nullptr;
}
int MtpDrafter::q8_type(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "q8_0")
            return t.q4_1 ? 3 : (t.q8_rows ? (int) strata::kernels::kNativeQ8Rows : GGML_Q8_0);
    return GGML_Q8_0;
}

const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}

bool mtp_kv_snap_enabled() {
    static const bool on = [] {
        const char* v = strata::env_get("MTP_KV_SNAP");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

bool MtpDrafter::load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
                      int64_t window, const MtpDrafter* shared) {
    device_ = current_device();   // with a layer split, the last stage's GPU (OnDevice)
    g_ = &g;
    ss_ = &ss;
    max_t_ = max_t;
    rt_dir_ = rt_dir;
    if (max_t < 1 || max_t > strata::kernels::kVerifyNarrowT) { err = "mtp: max_t out of range"; return false; }
    if (shared != nullptr) {   // --batch-mtp: a slot's drafter on the main one's weights
        if (shared->device_ != device_ || shared->g_ != &g || shared->dense_ == nullptr || shared->experts_ == nullptr ||
            shared->rt_dir_ != rt_dir) {
            err = "mtp: incompatible shared weights";
            return false;
        }
        dense_ = shared->dense_;
        hc_q8_ = shared->hc_q8_;
        hc_q8_fmt_ = shared->hc_q8_fmt_;
        router_q8_ = shared->router_q8_;
        experts_ = shared->experts_;
        experts_host_ = shared->experts_host_;
        tensors_ = shared->tensors_;
        owns_weights_ = false;
        owns_draft_head_ = false;
    }
    // Loader fix (0.1.15+loaderfix.2): the two reads below are the whole “drafter files” cost; reporting
    // them apart from the rest of the stage is what makes the next regression visible.
    const auto t_files = std::chrono::steady_clock::now();
    // ---- the index and the dense weights
    if (shared == nullptr) {
        std::ifstream idx(rt_dir + "/dense.txt");
        if (!idx) { err = "mtp: cannot open " + rt_dir + "/dense.txt (run tools/mtp_rt.py)"; return false; }
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            Tensor t;
            is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
            if (!is) { err = "mtp: malformed dense.txt line: " + line; return false; }
            tensors_.push_back(t);
        }
        std::vector<uint8_t> blob;
        if (!read_file(rt_dir + "/dense.bin", blob)) { err = "mtp: cannot read dense.bin"; return false; }
        if (!strata::gpu::alloc_device((void**) &dense_, blob.size())) {
            size_t free_bytes = 0, total_bytes = 0;
            const bool info = strata::gpu::mem_info(&free_bytes, &total_bytes);
            err = "mtp: dense weights allocation failed (" + std::string(strata::gpu::last_error()) +
                  "), requested " + std::to_string(blob.size() >> 20) + " MiB, device free " +
                  (info ? std::to_string(free_bytes >> 20) + " MiB" : "unknown");
            return false;
        }
        strata::gpu::copy(dense_, blob.data(), blob.size());
        vram_ += blob.size();
        // The projections native_mmvq reads go into kNativeQ8Rows' layout (each row's values, then its scales: every
        // load 32-bit aligned), as the main layers' Q8_0 matrices do at load: the Q8_0 blocks' 2-byte alignment read
        // 2560 x 10240 at 176 us a call against 34 in the rows layout (B70, 2026-10-24).  The same values reach the
        // same dot in the same order, so the drafts are the same.  The prompt path's MTP pass reads four of them too,
        // with the type tensor_q8_type gives (its dequantization knows the layout).  The shared expert's matrices
        // too: its kernel reads them through native_mmvq.
        {
            static const char* const rows_names[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.k_proj.weight",
                                                     "self_attn.v_proj.weight", "self_attn.q_proj.weight",
                                                     "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                                                     "mlp.shared_expert.up_proj.weight",
                                                     "mlp.shared_expert.down_proj.weight"};
            static const bool mtp_q4 = [] {
                const char* v = strata::env_get("MTP_Q4");
                if (v != nullptr && v[0] != '\0') return std::strtol(v, nullptr, 10) != 0;
                const sycl::device& d = Runtime::get().device();
                return d.get_backend() == sycl::backend::ext_oneapi_hip && integrated_gpu(d);
            }();
            void* const cs0 = &Runtime::get().compute();
            uint64_t max_q4_bytes = 0;
            if (mtp_q4) {
                for (const Tensor& t : tensors_) {
                    if (t.kind != "q8_0" || t.cols <= 0 || t.rows <= 0 || t.cols % 32 != 0 || t.cols > INT_MAX ||
                        t.rows > INT_MAX)
                        continue;
                    bool wanted = false;
                    for (const char* n : rows_names) wanted = wanted || t.name == n;
                    if (!wanted) continue;
                    const uint64_t q4b = (uint64_t) (t.cols / 32) * 20u * (uint64_t) t.rows;
                    if (q4b > max_q4_bytes) max_q4_bytes = q4b;
                }
            }
            uint8_t* q4_tmp = nullptr;
            if (max_q4_bytes > 0 && !strata::gpu::alloc_device((void**) &q4_tmp, max_q4_bytes)) q4_tmp = nullptr;
            uint64_t q4_saved = 0;
            int q4_cnt = 0;
            for (Tensor& t : tensors_) {
                if (t.kind != "q8_0" || t.cols > INT_MAX || t.rows > INT_MAX ||
                    !strata::kernels::native_q8_0_rows_ok((int) t.cols))
                    continue;
                bool wanted = false;
                for (const char* n : rows_names) wanted = wanted || t.name == n;
                if (!wanted) continue;
                if (q4_tmp != nullptr) {
                    const int64_t nb = (t.cols / 32) * t.rows;
                    const uint64_t q4b = (uint64_t) nb * 20u;
                    strata::kernels::native_q8_0_to_q4_1(dense_ + t.off, q4_tmp, nb, cs0);
                    if (strata::gpu::copy_async(dense_ + t.off, q4_tmp, q4b, cs0)) {
                        t.q4_1 = true;
                        q4_saved += t.bytes > q4b ? (t.bytes - q4b) : 0;
                        ++q4_cnt;
                        continue;
                    }
                }
                strata::kernels::native_q8_0_to_rows(dense_ + t.off, (int) t.cols, (int) t.rows, cs0);
                t.q8_rows = true;
            }
            Runtime::get().finish(Runtime::get().compute());
            if (q4_tmp != nullptr) strata::gpu::free(q4_tmp);
            if (q4_cnt > 0) {
                std::fprintf(stderr, "xestrata mtp: %d dense projections quantized to Q4_1 (%.1f MiB less per step; "
                                     "XESTRATA_MTP_Q4=0 keeps Q8_0)\n", q4_cnt, (double) q4_saved / 1048576.0);
            }
        }
        // Quantize the draft layer's six hyper-connection down/up projections from BF16 into a compact Q8_0
        // (kNativeQ8Rows) copy when XESTRATA_HC_Q8 is enabled and VRAM allows (~13 MiB for 35B), halving HC traffic
        // on every draft step while keeping dense_'s BF16 intact for Prefill::draft_kv.
        if (NativeDense::hc_q8_wanted() && strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) &&
            strata::kernels::native_q8_0_rows_ok((int) g.hc_lr) &&
            strata::kernels::native_q8_0_rows_ok((int) (g.hc * g.n_embd))) {
            static const char* const hc_names[] = {
                "attn_hyper_connection.input_mix_weight_down.weight",
                "attn_hyper_connection.input_mix_weight_up.weight",
                "mlp_hyper_connection.input_mix_weight_down.weight",
                "mlp_hyper_connection.input_mix_weight_up.weight",
                "hyper_connection_mixer.input_mix_weight_down.weight",
                "hyper_connection_mixer.input_mix_weight_up.weight",
            };
            const auto mtp_hc_fmt = [&]() {
                const char* v = strata::env_get("MTP_HC_FMT");
                if (v != nullptr && *v != '\0') {
                    if (std::strcmp(v, "q4_1") == 0 || std::strcmp(v, "41") == 0) return strata::kernels::HcQuantFmt::Q4_1;
                    if (std::strcmp(v, "q4_0") == 0 || std::strcmp(v, "40") == 0 || std::strcmp(v, "4") == 0)
                        return strata::kernels::HcQuantFmt::Q4_0;
                    if (std::strcmp(v, "q5_0") == 0 || std::strcmp(v, "5") == 0) return strata::kernels::HcQuantFmt::Q5_0;
                    if (std::strcmp(v, "q6_0") == 0 || std::strcmp(v, "6") == 0) return strata::kernels::HcQuantFmt::Q6_0;
                    return strata::kernels::HcQuantFmt::Q8_0;
                }
                return strata::kernels::hc_quant_fmt();
            }();
            std::vector<Tensor*> hc_list;
            Tensor* router_t = nullptr;
            uint64_t total_q8 = 0;
            for (Tensor& t : tensors_) {
                if (t.kind != "bf16" || t.cols <= 0 || t.rows <= 0 || t.cols % 32 != 0 || t.cols > INT_MAX ||
                    t.rows > INT_MAX || !strata::kernels::native_q8_0_rows_ok((int) t.cols))
                    continue;
                if (t.name == "mlp.gate.weight" && (t.cols % 128) == 0) {
                    router_t = &t;
                    continue;
                }
                bool wanted = false;
                for (const char* n : hc_names) wanted = wanted || t.name == n;
                if (!wanted) continue;
                const uint64_t q8_bytes = strata::kernels::hc_quant_row_bytes(t.cols, mtp_hc_fmt) * (uint64_t) t.rows;
                total_q8 = (total_q8 + 255u) & ~uint64_t{255};
                t.hc_q8_off = total_q8;
                total_q8 += q8_bytes;
                hc_list.push_back(&t);
            }
            const bool want_router_q8 = [&]() {
                const char* v = strata::env_get("BF16_Q8");
                if (v != nullptr && *v != '\0') return std::strtol(v, nullptr, 10) != 0;
                const sycl::device& d = Runtime::get().device();
                return d.get_backend() == sycl::backend::ext_oneapi_hip && integrated_gpu(d);
            }();
            uint64_t router_off = ~uint64_t{0};
            if (router_t != nullptr && want_router_q8) {
                total_q8 = (total_q8 + 255u) & ~uint64_t{255};
                router_off = total_q8;
                total_q8 += (uint64_t) router_t->cols / 32 * 34 * (uint64_t) router_t->rows;
            }
            const bool forced = strata::env_auto("HC_Q8") == 1 || integrated_gpu(Runtime::get().device());
            size_t free_b = 0, total_b = 0;
            const bool vram_ok = forced || (strata::gpu::mem_info(&free_b, &total_b) &&
                                            free_b > total_q8 && (double) total_q8 / (double) free_b <= 0.05);
            if (hc_list.size() == 6 && total_q8 > 0 && vram_ok && strata::gpu::alloc_device((void**) &hc_q8_, total_q8)) {
                void* const cs0 = &Runtime::get().compute();
                for (Tensor* t : hc_list) {
                    uint8_t* dst = hc_q8_ + t->hc_q8_off;
                    strata::kernels::fused_gr_quantize_hc_bf16(reinterpret_cast<const uint16_t*>(dense_ + t->off), dst,
                                                               t->cols, t->rows, mtp_hc_fmt, cs0);
                }
                if (router_t != nullptr && router_off != ~uint64_t{0}) {
                    uint8_t* dst = hc_q8_ + router_off;
                    strata::kernels::fused_gr_quantize_hc_bf16(reinterpret_cast<const uint16_t*>(dense_ + router_t->off),
                                                               dst, router_t->cols, router_t->rows,
                                                               strata::kernels::HcQuantFmt::Q8_0, cs0);
                    router_q8_ = dst;
                }
                Runtime::get().finish(Runtime::get().compute());
                hc_q8_fmt_ = static_cast<uint8_t>(mtp_hc_fmt);
                vram_ += total_q8;
            } else {
                for (Tensor* t : hc_list) t->hc_q8_off = ~uint64_t{0};
            }
        }
    }
    // ---- the 512 routed experts, one blob each
    if (shared == nullptr) {
        const uint64_t bytes = (uint64_t) g.n_expert * s2_blob_bytes(g);
        FILE* f = std::fopen((rt_dir + "/experts.bin").c_str(), "rb");
        if (f == nullptr) { err = "mtp: cannot open experts.bin"; return false; }
        struct Closer {
            FILE* f;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } closer{f};
        if (!strata::gpu::alloc_device((void**) &experts_, bytes)) { err = "mtp: the routed experts do not fit in VRAM"; return false; }
#if !defined(_WIN32)
        strata::platform::advise_willneed(fileno(f), 0, bytes);
#endif
        std::vector<uint8_t> chunk(64u << 20);
        for (uint64_t off = 0; off < bytes;) {
            const uint64_t n = std::min<uint64_t>(chunk.size(), bytes - off);
            if (std::fread(chunk.data(), 1, (size_t) n, f) != (size_t) n) { err = "mtp: experts.bin is truncated"; return false; }
            strata::gpu::copy(experts_ + off, chunk.data(), n);
            off += n;
        }
        vram_ += bytes;
    }
    const char* required[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                              "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};
    for (const char* n : required) if (!q8(n)) { err = std::string("mtp: ") + n + " is missing (q8_0)"; return false; }

    // ---- the layer's own K/V (dense attention: no indexer state is read)
    const strata::kernels::QsaShapes s = shapes_of(g);
    const int64_t max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    // KV streaming: the drafter only reads its last `window` cells, so with streaming on its K/V is a ring of the
    // window (plus the cells a round writes ahead of its queries) over a host copy, refilled on a resume. The host copy
    // is pinned after the expert arena has pinned what it could: if it does not fit, the K/V stays whole in VRAM.
    // Without a window shorter than the context there is no ring, and the K/V stays whole in VRAM: ring 0 would
    // plan the main layers' streamed map, whose blocks only kv_stream_resolve makes resident, and the drafter
    // never resolves.
    int64_t ring = (window > 0 && window < max_cells) ? window + 4 * (int64_t) max_t + 64 : -1;
    // K8V4 never applies to the drafter (its attention paths take whole formats only): under --kv k8v4 its state is
    // plain INT8, whatever ring shape it takes (upstream 2aa8f72)
    const bool kv_hybrid_was = qsa_kv_hybrid(), kv_int8_was = qsa_kv_int8();
    qsa_set_kv_hybrid(false);
    if (kv_hybrid_was) qsa_set_kv_int8(true);
    struct Restore {
        bool h, i;
        ~Restore() { qsa_set_kv_int8(i); qsa_set_kv_hybrid(h); }
    } restore{kv_hybrid_was, kv_int8_was};
    uint64_t sb = qsa_state_bytes(g, max_cells, false, ring);
    if (!strata::gpu::alloc_device(&state_arena_, sb)) { err = "mtp: the K/V state does not fit"; return false; }
    if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) {
        if (st_.kv_mode == 0) { err = "mtp: state init failed"; return false; }
        std::fprintf(stderr, "xestrata mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM\n");
        strata::gpu::free(state_arena_);
        st_ = QsaState{};
        ring = -1;   // fully resident
        sb = qsa_state_bytes(g, max_cells, false, ring);
        if (!strata::gpu::alloc_device(&state_arena_, sb)) { err = "mtp: the K/V state does not fit"; return false; }
        if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) {
            err = "mtp: state init failed";
            return false;
        }
    }
    qsa_set_kv_int8(kv_int8_was);
    qsa_set_kv_hybrid(kv_hybrid_was);
    qsa_state_zero(st_, g, nullptr);
    strata::gpu::device_sync();
    kv_vram_bytes_ = sb;
    vram_ += sb;

    // ---- buffers
    window_ = (window > 0 && window < max_cells) ? window : 0;
    cap_ = (((window_ > 0 ? window_ : max_cells) + 63) / 64) * 64;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t R2 = 2 * T;   // step/pos rows: T catch-up rows + up to T-2 chain steps
    bool ok = mapped(T * 4 + 64, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(R2 * 4 * 4 + 64, (void**) &h_step_, (void**) &m_step_) &&
              mapped(R2 * NH * 4 + 64, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(64, (void**) &h_row_, (void**) &m_row_) &&
              mapped(T * 4 + 64, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 64, (void**) &h_prob_, (void**) &m_prob_) &&
              (!force_on_ || mapped(64, (void**) &h_force_, (void**) &m_force_));
    if (!ok) { err = "mtp: mapped staging failed"; return false; }
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(R2 * 4); pos_ = b.take<int32_t>(R2 * NH); row_ = b.take<int32_t>(4);
        Rin_ = b.take<float>(T * HC * N); R_ = b.take<float>(T * HC * N);
        emb_ = b.take<float>(T * N); en_ = b.take<float>(T * N); e2_ = b.take<float>(T * N);
        hn_ = b.take<float>(T * HC * N); h2_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); bo_ = b.take<float>(T * N);
        xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes((int) (NH * HD), 8));
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>((uint64_t) attn_scratch_floats_);   // the full layer runs one row at a time
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); y_ = b.take<float>(T * N);
        sample_ = b.take<float>(T * N);
        {
            const strata::kernels::GrShapes gsh{g.n_embd, g.hc, g.hc_lr};
            uint8_t* gr_mem = b.take<uint8_t>(strata::kernels::gr_workspace_bytes(gsh));
            if (gr_mem != nullptr) strata::kernels::gr_workspace_init(gsh, gr_mem, own_gr_);
        }
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        grp_ptr_ = b.take<unsigned long long>(T * K); grp_start_ = b.take<int32_t>(T * K + 1);
        grp_counts_ = b.take<int32_t>(4);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        hit_scratch_ = b.take<uint8_t>(strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff));
        sh_scratch_ = (float*) b.take<uint8_t>(strata::kernels::shared_expert_scratch_bytes(g.n_ff));
        out_ids_ = b.take<int32_t>(T + 4);
        verify_ids_dev_ = b.take<int32_t>(T + 4);
        probs_ = b.take<float>(T + 4);
        dummy_inj_ = b.take<float>(HC);
    };
    Bump count;
    carve(count);
    if (!strata::gpu::alloc_device(&arena_, count.used)) { err = "mtp: buffers do not fit"; return false; }
    strata::gpu::memset(arena_, 0, count.used);
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    vram_ += count.used;
    cs_ = strata::gpu::stream_create();
    side_ = cs_ ? strata::gpu::stream_create() : nullptr;
    if (!cs_ || !side_) {
        err = "mtp: stream";
        return false;
    }
    const double files_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_files).count();
    if (shared != nullptr)
        std::fprintf(stderr, "xestrata mtp: shared draft weights, %.0f MiB of private state and buffers\n",
                     (double) vram_ / 1048576.0);
    else
        std::fprintf(stderr, "xestrata mtp: draft layer loaded, %.0f MiB of VRAM (experts %.0f, dense %.0f), files read in "
                             "%.2f s (%.0f MiB/s)\n",
                     (double) vram_ / 1048576.0, (double) g.n_expert * (double) s2_blob_bytes(g) / 1048576.0,
                     (double) tensors_.back().off / 1048576.0, files_s,
                     files_s > 0 ? ((double) g.n_expert * (double) s2_blob_bytes(g) + (double) tensors_.back().off) /
                                       1048576.0 / files_s : 0.0);
    return true;
}

namespace {
// STRATA_MTP_FULL_HEAD=1 (a diagnostic): draft over the whole vocabulary (the main head itself) instead of
// rt/draft_vocab.bin's subset - the reference head, to measure what the subset costs in acceptance
bool full_head_env() {
    static const bool on = [] { const char* v = strata::env_get("MTP_FULL_HEAD"); return v && v[0] == '1'; }();
    return on;
}
}  // namespace

bool MtpDrafter::top2_env() {
    static const bool on = [] { const char* v = strata::env_get("MTP_TOP2"); return v && v[0] == '1'; }();
    return on;
}

// STRATA_MTP_TOP2=1 (a diagnostic for tree drafts): draft j's runner-up under the draft layer, from the head logits
// the step just wrote (row 0), on the host.  Slow; only for measuring what a second branch would have caught.
void MtpDrafter::record_top2(int j) {
    const int64_t nv = has_subset() ? n_dvocab_ : n_vocab_;
    if ((int64_t) lg_host_.size() < nv) lg_host_.resize((size_t) nv);
    if ((int) top2_.size() < max_t_) top2_.assign((size_t) max_t_, -1);
    if (j < 0 || j >= max_t_) return;
    if (!strata::gpu::copy(lg_host_.data(), head_logits_, (size_t) nv * sizeof(float))) {
        top2_[(size_t) j] = -1;
        return;
    }
    int64_t b1 = -1, b2 = -1;
    for (int64_t i = 0; i < nv; ++i) {
        const float v = lg_host_[(size_t) i];
        if (b1 < 0 || v > lg_host_[(size_t) b1]) { b2 = b1; b1 = i; }
        else if (b2 < 0 || v > lg_host_[(size_t) b2]) b2 = i;
    }
    top2_[(size_t) j] = b2 < 0 ? -1 : has_subset() ? dvocab_host_[(size_t) b2] : (int32_t) b2;
}

namespace {
// STRATA_DRAFT_INT2=0: never the draft head at 2 bits (1: always, 0 or 1 skips the measurement)
bool int2_allowed(int64_t n_embd) {
    const char* v = strata::env_get("DRAFT_INT2");
    return n_embd % strata::kernels::kInt2Group == 0 && (v == nullptr || v[0] == 0 || std::strtol(v, nullptr, 10) != 0);
}
}  // namespace

bool MtpDrafter::experts_to_host(std::string& err) {
    if (experts_host_) return true;
    if (!owns_weights_ || experts_ == nullptr || g_ == nullptr) {
        err = "mtp: no routed experts of its own to move";
        return false;
    }
    const OnDevice on(device_);
    const uint64_t bytes = (uint64_t) g_->n_expert * s2_blob_bytes(*g_);
    uint8_t* h = nullptr;
    if (!strata::gpu::alloc_host((void**) &h, bytes)) {
        err = "mtp: " + std::to_string(bytes >> 20) + " MiB of pinned memory for the routed experts: " +
              strata::gpu::last_error();
        return false;
    }
    if (!strata::gpu::kernels_read_host(h)) {
        strata::gpu::free(h);
        err = "mtp: this GPU's kernels do not read pinned host memory in place";
        return false;
    }
    if (!strata::gpu::copy(h, experts_, bytes)) {
        strata::gpu::free(h);
        err = std::string("mtp: the routed experts' copy to pinned memory: ") + strata::gpu::last_error();
        return false;
    }
    strata::gpu::free(experts_);
    experts_ = h;
    experts_host_ = true;
    vram_ -= std::min<uint64_t>(vram_, bytes);
    return true;
}

bool MtpDrafter::use_vocab_file(const std::string& name) {
    if (has_subset() || full_head_env()) return false;
    const int64_t now = DraftSubset::file_tokens(rt_dir_ + "/" + vocab_file_);
    const int64_t then = DraftSubset::file_tokens(rt_dir_ + "/" + name);
    if (then <= 0 || (now > 0 && then >= now)) return false;
    vocab_file_ = name;
    return true;
}

uint64_t MtpDrafter::bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const {
    uint64_t bytes = head_logits_ ? 0 : (uint64_t) max_t_ * (uint64_t) n_vocab * sizeof(float);
    const int64_t sub = full_head_env() ? 0 : DraftSubset::file_tokens(rt_dir_ + "/" + vocab_file_);
    const bool zc_plan = sub > 0 && DraftSubset::zero_copy_enabled() && !parkable_head_ && !coupled_draft_env();
    if (!has_subset() && owns_draft_head_ && sub > 0) {
        if (zc_plan)
            bytes += (uint64_t) std::min<int64_t>(n_vocab, sub + DraftSubset::kDynamicSlots) * sizeof(int32_t);
        else
            bytes += (uint64_t) sub * (head_row_bytes + 4);
    }
    // the draft head's fast path (2-stage sketch or 2-bit), an upper bound (dropped where it does not measure faster);
    // greedy drafting uses it even when coupled sampling is enabled for sampled requests.
    if (!zc_plan && sketch_ == nullptr && int2_ == nullptr && owns_draft_head_ && g_ != nullptr) {
        const int64_t rows = sub > 0 ? sub : n_vocab;
        const char* int2_env = strata::env_get("DRAFT_INT2");
        const bool force_int2 = int2_env != nullptr && int2_env[0] != 0 && std::strtol(int2_env, nullptr, 10) != 0;
        const int sk_mode = DraftHeadSketch::env_mode();
        const bool try_sketch = !force_int2 && sk_mode != 0 && (sk_mode == 1 || rows >= DraftHeadSketch::kMinVocab);
        uint64_t fast_bytes = 0;
        if (try_sketch) {
            fast_bytes = DraftHeadSketch::estimate_bytes(rows, (int) g_->n_embd, (size_t) head_row_bytes);
        } else if (int2_allowed(g_->n_embd)) {
            constexpr int kMaxCand = strata::kernels::kTopKMax;
            fast_bytes = (uint64_t) rows * strata::kernels::int2_row_bytes((int) g_->n_embd) +
                         (uint64_t) kMaxCand * (8 + head_row_bytes) +
                         strata::kernels::topk_scratch_bytes(rows, kMaxCand);
        }
        bytes += fast_bytes;
    }
    // coupled draft sampling (STRATA_SPEC_COUPLED=1 only): an upper bound - the id -> subset map, the penalty ring,
    // the split scratch (64 lists of 64 entries at most) and the parameters
    if (coupled_draft_env() && cparams_ == nullptr)
        bytes += (uint64_t) n_vocab * 4 + (uint64_t) (kCoupledHistCap + max_t_) * 4 + strata::kernels::coupled_draft_scratch_bytes((int) n_vocab) + 4096;
    return bytes;
}

bool MtpDrafter::setup_coupled(std::string& err) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    const size_t scratch = strata::kernels::coupled_draft_scratch_bytes((int) nv);
    if (scratch == 0) {
        std::fprintf(stderr, "xestrata mtp: XESTRATA_SPEC_COUPLED: %lld draft logits are too wide for the coupled sampler; "
                             "argmax drafts\n", (long long) nv);
        return true;
    }
    const size_t ring = (size_t) (kCoupledHistCap + max_t_) * sizeof(int32_t);
    if (strata::gpu::alloc_device((void**) &cparams_, sizeof(strata::kernels::SamplerParams)) != true ||
        strata::gpu::alloc_device((void**) &cring_, ring) != true || strata::gpu::alloc_device(&cscratch_, scratch) != true ||
        !mapped(sizeof(strata::kernels::SamplerParams), (void**) &h_cparams_, (void**) &m_cparams_) ||
        !mapped((size_t) kCoupledHistCap * sizeof(int32_t), (void**) &h_chist_, (void**) &m_chist_) ||
        !mapped((size_t) max_t_ * sizeof(strata::spec::DraftDeviceOut), (void**) &h_cdist_, (void**) &m_cdist_)) {
        err = "mtp: the coupled draft sampler's buffers do not fit";
        return false;
    }
    strata::gpu::memset(cring_, 0xff, ring);   // -1: no token
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
    std::fill(h_cdist_, h_cdist_ + max_t_, strata::spec::DraftDeviceOut{});
    vram_ += sizeof(strata::kernels::SamplerParams) + ring + scratch;
    if (dhead_ != nullptr) {   // token id -> subset index (-1: not in the draft head), for the penalties
        std::vector<int32_t> sub((size_t) n_dvocab_), inv((size_t) n_vocab_, -1);
        strata::gpu::copy(sub.data(), dvocab_, sub.size() * sizeof(int32_t));
        for (size_t i = 0; i < sub.size(); ++i)
            if (sub[i] >= 0 && sub[i] < n_vocab_ && inv[(size_t) sub[i]] < 0) inv[(size_t) sub[i]] = (int32_t) i;
        if (strata::gpu::alloc_device((void**) &dinv_, inv.size() * sizeof(int32_t)) != true) {
            err = "mtp: the coupled draft sampler's token map does not fit";
            return false;
        }
        strata::gpu::copy(dinv_, inv.data(), inv.size() * sizeof(int32_t));
        vram_ += inv.size() * sizeof(int32_t);
    }
    if (strata::gpu::device_sync() != true) {
        err = std::string("mtp: coupled setup: ") + strata::gpu::last_error();
        return false;
    }
    coupled_ok_ = true;
    std::fprintf(stderr, "xestrata mtp: coupled draft sampling on (XESTRATA_SPEC_COUPLED, verify=%s): sampled requests "
                         "draft over %lld tokens\n",
                 draft_verify_traversal_active() ? "traversal" : "token", (long long) nv);
    return true;
}

void MtpDrafter::set_draft_sampling(const strata::kernels::SamplerParams& sp) {
    coupled_active_ = coupled_ok_ && !sp.greedy && sp.temperature > 0.0f;
    n_draft_dists_ = 0;
    if (!coupled_active_) return;
    *h_cparams_ = sp;   // read by the next round graph (after the previous one has synced)
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
}

void MtpDrafter::set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next) {
    if (!coupled_active_) return;
    const int h = coupled_hist_len(h_cparams_->penalty_last_n, kCoupledHistCap);
    coupled_hist_base(tail, n_tail, next, h, h_chist_ + (kCoupledHistCap - h));
}


MtpDrafter::SharedHead MtpDrafter::shared_head() const {
    return {dhead_, dvocab_, n_dvocab_, head_ != nullptr ? head_->type() : -1, subset_};
}

bool MtpDrafter::seed_dynamic_tokens(const int32_t* ids, int64_t n, std::vector<int32_t>* dirty_out) {
    if (!owns_draft_head_ || !subset_ || !subset_->zero_copy() || ids == nullptr || n <= 0) return true;
    const OnDevice on_device(device_);
    const bool ok = subset_->seed_tokens(ids, n, cs_, dirty_out);
    if (ok && top2_env()) dvocab_host_ = subset_->ids();
    return ok;
}

bool MtpDrafter::observe_dynamic_tokens(const int32_t* toks, int64_t n, std::vector<int32_t>* dirty_out) {
    if (!owns_draft_head_ || !subset_ || !subset_->zero_copy() || toks == nullptr || n <= 0) return true;
    const OnDevice on_device(device_);
    const bool ok = subset_->observe_tokens(toks, n, cs_, dirty_out);
    if (ok && top2_env()) dvocab_host_ = subset_->ids();
    return ok;
}

bool MtpDrafter::ensure_subset_ids_synced(std::string& err) {
    if (!subset_ || !subset_->zero_copy() || !subset_->gpu_ids_dirty()) return true;
    const OnDevice on_device(device_);
    if (!subset_->flush_dirty_ids(cs_)) {
        err = std::string("mtp: failed to sync dynamic draft vocab IDs to GPU: ") + strata::gpu::last_error();
        return false;
    }
    if (top2_env()) dvocab_host_ = subset_->ids();
    return true;
}

bool MtpDrafter::bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
                      const MtpDrafter* shared, bool prompt_only) {
    const OnDevice on_device(device_);
    wt_ = &wt;
    head_ = head;
    window_R_ = window_R;
    const WeightRef* wo = wt.find("output.weight");
    if (!wo) { err = "mtp: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;
    if (head == nullptr || !head->loaded()) { err = "mtp: the draft layer needs the native head (--native)"; return false; }
    if (prompt_only) return true;
    if (head_logits_ == nullptr &&
        !strata::gpu::alloc_device((void**) &head_logits_, (size_t) max_t_ * (size_t) n_vocab_ * sizeof(float))) {
        err = "mtp: the draft logits do not fit";
        return false;
    }
    if (shared != nullptr) {   // --batch-mtp: the main drafter's draft head
        if (shared->head_ != head || shared->device_ != device_ || shared->n_vocab_ != n_vocab_) {
            err = "mtp: incompatible shared draft head";
            return false;
        }
        subset_ = shared->subset_;
        shortlist_ = shared->shortlist_;
        dhead_ = shared->dhead_;
        zero_copy_sub_ = shared->zero_copy_sub_;
        dvocab_ = shared->dvocab_;
        dvocab_host_ = shared->dvocab_host_;
        n_dvocab_ = shared->n_dvocab_;
        owns_draft_head_ = false;
    }
    // the draft head's token subset, when tools/draft_vocab.py wrote one (the shared part: core/draft_head)
    const std::string vocab = rt_dir_ + "/" + vocab_file_;
    if (!has_subset() && shared == nullptr && !full_head_env() && DraftSubset::file_tokens(vocab) > 0) {
        const bool try_zc = DraftSubset::zero_copy_enabled() && !parkable_head_ && !coupled_draft_env();
        if (head->weights() != nullptr) {
            const bool zc_ok = try_zc && (head->type() == 30 || head->type() == 0 ||
                                          strata::kernels::native_mmvq_indexed_supported(head->type()));
            auto sub = std::make_shared<DraftSubset>();
            if (zc_ok) {
                if (!sub->load_zero_copy(vocab, n_vocab_, DraftSubset::kDynamicSlots, "xestrata mtp", err))
                    return false;
                if (sub->size() > 0) {
                    subset_ = sub;
                    dhead_ = nullptr;
                    zero_copy_sub_ = true;
                    dvocab_ = const_cast<int32_t*>(sub->ids_device());
                    dvocab_host_ = sub->ids();
                    n_dvocab_ = sub->size();
                    vram_ += sub->bytes();
                }
            } else {
                if (!sub->load(vocab, n_vocab_, head->weights(), head->row_bytes(), nullptr, "xestrata mtp", err,
                               parkable_head_))
                    return false;
                if (sub->size() > 0) {
                    subset_ = sub;
                    dhead_ = const_cast<uint8_t*>(sub->rows());
                    dvocab_ = const_cast<int32_t*>(sub->ids_device());
                    dvocab_host_ = sub->ids();
                    n_dvocab_ = sub->size();
                    vram_ += sub->bytes();
                }
            }
        } else if (head->iqr_weight() != nullptr &&
                   head->iqr_weight()->form.kind == strata::kernels::iqr::Kind::SignedI8) {
            auto sub = std::make_shared<DraftSubset>();
            if (try_zc && !head->iqr_weight()->form.rotated) {
                if (sub->load_zero_copy(vocab, n_vocab_, DraftSubset::kDynamicSlots, "xestrata mtp", err) &&
                    sub->size() > 0 && sub->size() <= n_vocab_) {
                    subset_ = sub;
                    dhead_ = nullptr;
                    zero_copy_sub_ = true;
                    dvocab_ = const_cast<int32_t*>(sub->ids_device());
                    dvocab_host_ = sub->ids();
                    n_dvocab_ = sub->size();
                    vram_ += sub->bytes();
                } else {
                    err.clear();
                }
            } else if (DraftHeadSketch::env_mode() != 0) {
                if (sub->load_ids(vocab, n_vocab_, "xestrata mtp", err) && sub->size() > 0 && sub->size() <= n_vocab_) {
                    subset_ = sub;
                    dvocab_ = const_cast<int32_t*>(sub->ids_device());
                    dvocab_host_ = sub->ids();
                    n_dvocab_ = sub->size();
                    vram_ += sub->bytes();
                } else {
                    err.clear();
                }
            }
        }
    }
    if (shared != nullptr) {
        sketch_ = shared->sketch_;
        int2_ = shared->int2_;
    } else if (!zero_copy_sub_) {
        if (DraftShortlist::env_cap() > 0 && dhead_ == nullptr && !full_head_env() && !coupled_draft_env() &&
            setup_shortlist()) {
            // Explicit XESTRATA_MTP_SHORTLIST=N requested; skip sketch and 2-bit heads.
        } else {
            if (sketch_ == nullptr && int2_ == nullptr) setup_fast_head();   // used by greedy graphs; coupled uses full logits
            if (sketch_ == nullptr && int2_ == nullptr && dhead_ == nullptr && !full_head_env() && !coupled_draft_env())
                (void) setup_shortlist();
        }
    }
    if (coupled_draft_env() && cparams_ == nullptr && !setup_coupled(err)) return false;
    return true;
}

bool MtpDrafter::setup_shortlist() {
    using namespace strata::kernels;
    if (head_ == nullptr || head_->weights() == nullptr || head_->row_bytes() == 0) return false;
    strata::gpu::Stream s = strata::gpu::stream_create();
    if (s == nullptr) return false;
    auto sl = std::make_shared<DraftShortlist>();
    std::string e;
    bool on = false;
    if (sl->init(n_vocab_, head_->weights(), head_->row_bytes(), s, "xestrata mtp", e)) {
        const int type = head_->type();
        const int N = (int) g_->n_embd;
        if (strata::gpu::memset(sample_, 0, (size_t) N * 4)) {
            quantize_q8_1(sample_, xq_, N, 1, Q81Rule::Decode, s);
            on = sl->choose(
                [&](float* out, void* st) { native_mmvq(type, sl->rows(), xq_, out, N, (int) sl->count(), 1, st); },
                [&](float* out, void* st) { native_mmvq(type, head_->weights(), xq_, out, N, (int) n_vocab_, 1, st); },
                head_logits_, s, "xestrata mtp");
        }
    }
    strata::gpu::stream_destroy(s);
    if (!on) return false;
    shortlist_ = sl;
    dhead_ = const_cast<uint8_t*>(sl->rows());
    dvocab_ = const_cast<int32_t*>(sl->ids_device());
    n_dvocab_ = sl->count();
    vram_ += sl->bytes();
    return true;
}

// Builds the 2-stage exact sketch draft head (vocab >= 64K) and/or falls back to the 2-bit head, reusing a single
// pinned host copy of the head rows so startup never transfers the head over PCIe twice.
void MtpDrafter::setup_fast_head() {
    if (head_ == nullptr) return;
    if (head_->iqr_weight() != nullptr) {
        using namespace strata::kernels;
        const auto* iq_w = head_->iqr_weight();
        const int sk_mode = DraftHeadSketch::env_mode();
        const bool has_sub = (subset_ != nullptr && dvocab_ != nullptr && !dvocab_host_.empty());
        const int64_t nv = has_sub ? n_dvocab_ : n_vocab_;
        if (sk_mode == 0 || iq_w->form.kind != iqr::Kind::SignedI8 ||
            (sk_mode < 0 && nv < DraftHeadSketch::kMinVocab)) {
            if (has_sub) {
                vram_ -= subset_->bytes();
                subset_.reset();
                dvocab_ = nullptr;
                dvocab_host_.clear();
                n_dvocab_ = n_vocab_;
            }
            return;
        }
        strata::gpu::Stream s = strata::gpu::stream_create();
        bool on = false;
        auto h = std::make_shared<DraftHeadSketch>();
        std::string e;
        if (s != nullptr && h->build_from_iqr(*iq_w, has_sub ? dvocab_host_.data() : nullptr, nv, s, e)) {
            const DraftHeadSketch::Exact exact{};
            const DraftHeadSketch::ExactIndexed exact_idx = [this, iq_w](const uint8_t*, const int32_t* cand,
                                                                         const int32_t* vmap, int n, float* y,
                                                                         void* st) {
                iqr::logits_i8_indexed(*iq_w, sample_, cand, vmap, n, y, st);
                return true;
            };
            const auto full_greedy = [this](int32_t* out_id, float* out_p, void* st) {
                std::string herr;
                if (!head_->run(sample_, head_logits_, st, herr)) {
                    throw std::runtime_error(herr.empty() ? "mtp: IQR head failed" : herr);
                }
                SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                sample_tokens(head_logits_, 1, (int) n_vocab_, nullptr, 0, sp, out_id, st);
                row_top_prob(head_logits_, 1, (int) n_vocab_, out_id, out_p, st);
            };
            if (strata::gpu::memset(sample_, 0, (size_t) g_->n_embd * sizeof(float))) {
                on = h->choose(sample_, nullptr, exact, full_greedy, has_sub ? dvocab_ : nullptr, out_ids_, probs_, s,
                               "xestrata mtp", has_sub, exact_idx);
            }
        } else if (!e.empty()) {
            std::fprintf(stderr, "xestrata mtp: IQR draft sketch head skipped (%s)\n", e.c_str());
        }
        if (s != nullptr) strata::gpu::stream_destroy(s);
        if (on) {
            sketch_ = h;
            vram_ += h->bytes();
        } else if (has_sub) {
            vram_ -= subset_->bytes();
            subset_.reset();
            dvocab_ = nullptr;
            dvocab_host_.clear();
            n_dvocab_ = n_vocab_;
        }
        return;
    }
    if (head_->weights() == nullptr || head_->row_bytes() == 0) return;
    const int64_t N = g_->n_embd;
    const bool sub = dhead_ != nullptr;
    const int64_t nv = sub ? n_dvocab_ : n_vocab_;
    const char* int2_env = strata::env_get("DRAFT_INT2");
    const bool force_int2 = int2_env != nullptr && int2_env[0] != 0 && std::strtol(int2_env, nullptr, 10) != 0;
    const int sk_mode = DraftHeadSketch::env_mode();
    const bool try_sketch = !force_int2 && sk_mode != 0 && (sk_mode == 1 || nv >= DraftHeadSketch::kMinVocab);
    const bool try_int2 = int2_allowed(N);
    if (!try_sketch && !try_int2) return;

    const size_t rb = head_->row_bytes();
    const auto* rows = (const uint8_t*) (sub ? (const void*) dhead_ : head_->weights());
    // the head comes back through pinned memory: into pageable memory the B70's Level Zero copied a whole head (Gyro-M's
    // 675 MB Q5_K one) at under 1 MB/s, pinning and mapping it piece by piece (16 minutes of a start, 2026-10-28)
    const size_t bytes = (size_t) nv * rb;
    uint8_t* host = nullptr;
    if (!strata::gpu::alloc_host(&host, bytes)) {
        std::fprintf(stderr, "xestrata mtp: the drafts' head stays as it is (no pinned memory for its copy)\n");
        return;
    }
    if (!strata::gpu::copy(host, rows, bytes)) {
        strata::gpu::free(host);
        std::fprintf(stderr, "xestrata mtp: the drafts' head stays as it is (copy)\n");
        return;
    }
    if (try_sketch && setup_sketch(host)) {
        strata::gpu::free(host);
        return;
    }
    if (try_int2) setup_int2(host);
    strata::gpu::free(host);
}

bool MtpDrafter::setup_sketch(const uint8_t* host_rows) {
    using namespace strata::kernels;
    if (host_rows == nullptr) return false;
    const int64_t N = g_->n_embd;
    const bool sub = dhead_ != nullptr;
    const int64_t nv = sub ? n_dvocab_ : n_vocab_;
    const size_t rb = head_->row_bytes();
    const auto* rows = (const uint8_t*) (sub ? (const void*) dhead_ : head_->weights());
    std::string e;
    auto h = std::make_shared<DraftHeadSketch>();
    if (!h->build(head_->type(), nv, (int) N, [&](int64_t i) { return host_rows + (size_t) i * rb; }, rb, e)) {
        std::fprintf(stderr, "xestrata mtp: draft sketch head skipped (%s)\n", e.empty() ? "build" : e.c_str());
        return false;
    }
    const int type = head_->type();
    const DraftHeadSketch::Exact exact = [this, type, N](const uint8_t* r, int n, float* y, void* s) {
        native_mmvq(type, r, xq_, y, (int) N, n, 1, s);
    };
    const DraftHeadSketch::ExactIndexed exact_idx = [this, type, N](const uint8_t* w, const int32_t* cand,
                                                                    const int32_t* vmap, int n, float* y, void* s) {
        return native_mmvq_indexed(type, w, xq_, y, (int) N, n, cand, vmap, s);
    };
    const auto full_greedy = [this, type, N, rows, nv, sub](int32_t* out_id, float* out_p, void* s) {
        native_mmvq(type, rows, xq_, head_logits_, (int) N, (int) nv, 1, s);
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sample_tokens(head_logits_, 1, (int) nv, nullptr, 0, sp, out_id, s);
        row_top_prob(head_logits_, 1, (int) nv, out_id, out_p, s);
        if (sub) map_ids(out_id, dvocab_, 1, s);
    };
    strata::gpu::Stream s = strata::gpu::stream_create();
    bool on = false;
    if (s != nullptr && strata::gpu::memset(sample_, 0, (size_t) N * sizeof(float))) {
        quantize_q8_1(sample_, xq_, (int) N, 1, Q81Rule::Decode, s);
        on = h->choose(sample_, rows, exact, full_greedy, sub ? dvocab_ : nullptr, out_ids_, probs_, s, "xestrata mtp",
                       false, exact_idx);
    }
    if (s != nullptr) strata::gpu::stream_destroy(s);
    if (!on) return false;
    sketch_ = h;
    vram_ += h->bytes();
    return true;
}

// The draft head at 2 bits: its rows (the subset, or the whole head) copied to the host, packed, and kept when this
// device drafts faster with them.  A failure keeps the head as it is.
void MtpDrafter::setup_int2(const uint8_t* host_rows) {
    using namespace strata::kernels;
    const int64_t N = g_->n_embd;
    if (!int2_allowed(N)) return;
    const bool sub = dhead_ != nullptr;
    const int64_t nv = sub ? n_dvocab_ : n_vocab_;
    const size_t rb = head_->row_bytes();
    const auto* rows = (const uint8_t*) (sub ? (const void*) dhead_ : head_->weights());
    uint8_t* owned_host = nullptr;
    const uint8_t* host = host_rows;
    if (host == nullptr) {
        const size_t bytes = (size_t) nv * rb;
        if (!strata::gpu::alloc_host(&owned_host, bytes)) {
            std::fprintf(stderr, "xestrata mtp: the drafts' head stays as it is (no pinned memory for its copy)\n");
            return;
        }
        if (!strata::gpu::copy(owned_host, rows, bytes)) {
            strata::gpu::free(owned_host);
            std::fprintf(stderr, "xestrata mtp: the drafts' head stays as it is (copy)\n");
            return;
        }
        host = owned_host;
    }
    std::string e;
    auto h = std::make_shared<DraftHeadInt2>();
    const bool built = h->build(head_->type(), nv, (int) N, [&](int64_t i) { return host + (size_t) i * rb; }, rb, e);
    if (owned_host != nullptr) strata::gpu::free(owned_host);
    if (!built) {
        std::fprintf(stderr, "xestrata mtp: the drafts' head stays as it is (%s)\n", e.empty() ? "copy" : e.c_str());
        return;
    }
    const int type = head_->type();
    const DraftHeadInt2::Exact exact = [this, type, N](const uint8_t* r, int n, float* y, void* s) {
        native_mmvq(type, r, xq_, y, (int) N, n, 1, s);
    };
    strata::gpu::Stream s = strata::gpu::stream_create();
    const bool on = s != nullptr &&
                    h->choose(sample_, rows, exact, [&](float* out, void* st) { native_mmvq(type, rows, xq_, out, (int) N, (int) nv, 1, st); },
                              head_logits_, s, "xestrata mtp");
    if (s != nullptr) strata::gpu::stream_destroy(s);
    if (!on) return;
    int2_ = h;
    vram_ += h->bytes();
}

// The layer for T rows.  full = false stops after the K/V append (the prompt only needs the cache).
bool MtpDrafter::record_forward(int T, int step_row0, strata::gpu::Stream cs, std::string& err, bool rest_only) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    // step_row0 >= 0: the full layer on step rows [step_row0, +T); step_row0 < 0: K/V only on rows [-1 - step_row0, +T).
    // rest_only: the layer from the q projection on, for row 0 at step row step_row0, on the front's R_, inj_ and
    // mixed_ (its q8_1 in xq_) left in row 0 (upstream ca833116: the round graph runs the front once)
    const bool full = step_row0 >= 0;
    const int row0 = full ? step_row0 : -1 - step_row0;
    if (full && T != 1) { err = "mtp: the full layer runs one row at a time (its attention scratch is sized for one)"; return false; }
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int32_t* step = step_ + (int64_t) row0 * 4;
    const int32_t* pos = pos_ + (int64_t) row0 * NH;
    const bool fused_nr = native_norm_rope_usable((int) HD, (int) s.n_rot);
    auto norm_rope = [&](float* data, const float* gamma, int rows, int cols, const int32_t* p) {
        if (fused_nr && cols == (int) HD) {
            native_qsa_rms_norm_rope(data, cols, gamma, data, rows, cols, (int) s.n_rot, EPS, rope_scaling(), p, cs);
            return;
        }
        native_qsa_rms_norm_weighted(data, gamma, data, cols, rows, EPS, cs);
        native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), p, cs);
    };
    try {
      if (!rest_only) {
        // ---- the two input branches
        if (!embed_rows(*wt_, g, tok_, 0, T, emb_, cs, err)) {
            err = "mtp: " + err;
            return false;
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, cs);
        quantize_q8_1(en_, xq_, (int) N, T, Q81Rule::Decode, cs);
        native_mmvq(q8_type("fc_embedding.weight"), q8("fc_embedding.weight"), xq_, e2_, (int) N, (int) N, T, cs);
        if (hnorm_stream_)   // --mtp-hnorm stream: one RMS per stream, each scaled by its slice of the weight
            native_qsa_rms_norm_grouped(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, (int) HC, (int) (T * HC), EPS, cs);
        else
            native_qsa_rms_norm_weighted(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, Q81Rule::Decode, cs);
            native_mmvq(q8_type("fc_hidden.weight"), q8("fc_hidden.weight"), xq_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        // ---- the attention hyper-connection
        const uint8_t* attn_q8_d = hc_q8("attn_hyper_connection.input_mix_weight_down.weight");
        const uint8_t* attn_q8_u = hc_q8("attn_hyper_connection.input_mix_weight_up.weight");
        const bool attn_q8_fused = attn_q8_d != nullptr && attn_q8_u != nullptr && hc_q8_fmt_ == 0 && fused_gr_q8_fuse();
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                if (attn_q8_d != nullptr && attn_q8_u != nullptr) {
                    fa[t].q8_down = attn_q8_d; fa[t].q8_up = attn_q8_u;
                    fa[t].hc_fmt = static_cast<HcQuantFmt>(hc_q8_fmt_);
                    if (attn_q8_fused) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
                }
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj_ + t * HC; fa[t].mixed = mixed_ + t * N;
                fa[t].n_embd = (int) N; fa[t].hc_lr = (int) g.hc_lr;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        }
        // ---- attention: K/V into the layer's own cache, then (full) dense attention over every cell
        if (!attn_q8_fused) quantize_q8_1(mixed_, xq_, (int) N, T, Q81Rule::Decode, cs);
        const int kt = q8_type("self_attn.k_proj.weight"), vt = q8_type("self_attn.v_proj.weight");
        const void *kw = q8("self_attn.k_proj.weight"), *vw = q8("self_attn.v_proj.weight");
        if (!native_mmvq_pair2(kt, kw, vt, vw, xq_, kcur_, vcur_, (int) N, (int) (NKV * HD), T, cs)) {
            native_mmvq(kt, kw, xq_, kcur_, (int) N, (int) (NKV * HD), T, cs);
            native_mmvq(vt, vw, xq_, vcur_, (int) N, (int) (NKV * HD), T, cs);
        }
        // the T tokens' K norm, rotation and K/V append each run once over all T rows (the rope keeps each token's
        // positions)
        if (fused_nr && T == 1) {
            norm_rope(kcur_, f32("self_attn.k_norm.weight"), (int) NKV, (int) HD, pos);
        } else {
            native_qsa_rms_norm_weighted(kcur_, f32("self_attn.k_norm.weight"), kcur_, (int) HD, (int) (T * NKV), EPS, cs);
            for (int t = 0; t < T; ++t) {
                float* kc = kcur_ + t * NKV * HD;
                native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), pos + t * NH, cs);
            }
        }
        if (st_.kv_i4r != 0) {
            fwht_i4r(kcur_, (int64_t) T * NKV, (int) HD, false, cs);
            fwht_i4r(vcur_, (int64_t) T * NKV, (int) HD, false, cs);
        } else if (st_.kv_rot) {   // rotated K and V (kv_q4.hpp)
            fwht256_inplace_cuda(kcur_, (int64_t) T * NKV, cs);
            fwht256_inplace_cuda(vcur_, (int64_t) T * NKV, cs);
        }
        if (st_.kv_i4r != 0)
            kv_append_i4r_steps(st_.k_i4r, st_.v_i4r, st_.kv_i4r, st_.page_table, step, 4, T, kcur_, vcur_, s, cs,
                                &st_.host, st_.k_sink, st_.v_sink);
        else if (st_.kv_q4)
            kv_append_q4_steps(st_.k_q4, st_.v_q4, st_.page_table, step, 4, T, kcur_, vcur_, s, cs, &st_.host);
        else if (st_.kv_int8)
            kv_append_q8_steps(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step, 4, kcur_, vcur_,
                               (int) (NKV * HD), T, s, cs, &st_.host);
        else
        for (int t = 0; t < T; ++t) {
            if (st_.kv_i4r != 0) {
                kv_append_i4r_step(st_.k_i4r, st_.v_i4r, st_.kv_i4r, st_.page_table, step + (int64_t) t * 4,
                                   kcur_ + (int64_t) t * NKV * HD, vcur_ + (int64_t) t * NKV * HD, s, cs, &st_.host,
                                   st_.k_sink, st_.v_sink);
            } else if (st_.kv_q4) {
                kv_append_q4_step(st_.k_q4, st_.v_q4, st_.page_table, step + (int64_t) t * 4, kcur_ + (int64_t) t * NKV * HD,
                                  vcur_ + (int64_t) t * NKV * HD, s, cs, &st_.host);
            } else if (st_.kv_int8)
                kv_append_q8_step(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step + (int64_t) t * 4,
                                  kcur_ + (int64_t) t * NKV * HD, vcur_ + (int64_t) t * NKV * HD, s, cs, &st_.host);
            else
                kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + (int64_t) t * 4, kcur_ + (int64_t) t * NKV * HD,
                               vcur_ + (int64_t) t * NKV * HD, s, cs, &st_.host);
        }
      }
        if (!full) return true;
        native_mmvq(q8_type("self_attn.q_proj.weight"), q8("self_attn.q_proj.weight"), xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        if (fused_nr) {   // every token's q at once, read out of its q|gate rows (row-independent)
            native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) (T * NH), (int) HD,
                                     (int) s.n_rot, EPS, rope_scaling(), pos, cs);
            if (st_.kv_i4r != 0) fwht_i4r(qcur_, (int64_t) T * NH, (int) HD, false, cs);
            else if (st_.kv_rot) fwht256_inplace_cuda(qcur_, (int64_t) T * NH, cs);
        } else
        for (int t = 0; t < T; ++t) {
            float* qc = qcur_ + t * NH * HD;
            if (!strata::gpu::copy2d_async(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4, (size_t) HD * 4, (size_t) NH, cs)) {
                err = "mtp: q split failed";
                return false;
            }
            norm_rope(qc, f32("self_attn.q_norm.weight"), (int) NH, (int) HD, pos + t * NH);
            if (st_.kv_i4r != 0) fwht_i4r(qc, NH, (int) HD, false, cs);
            else if (st_.kv_rot) fwht256_inplace_cuda(qc, NH, cs);
        }
        const QsaAttnPools pools = qsa_attn_pools(st_);
        qsa_dense_attn_batch(qcur_, pools, step, cap_, s, attn_scratch_, attn_, T, cs, window_);
        if (st_.kv_i4r != 0) fwht_i4r(attn_, (int64_t) T * NH, (int) HD, true, cs);
        else if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
        quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, Q81Rule::Decode, cs);
        native_mmvq(q8_type("self_attn.o_proj.weight"), q8("self_attn.o_proj.weight"), xq_, bo_, (int) (NH * HD), (int) N, T, cs);
        // ---- the MLP hyper-connection (the attention write folded in)
        {
            const uint8_t* mlp_q8_d = hc_q8("mlp_hyper_connection.input_mix_weight_down.weight");
            const uint8_t* mlp_q8_u = hc_q8("mlp_hyper_connection.input_mix_weight_up.weight");
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                if (mlp_q8_d != nullptr && mlp_q8_u != nullptr) {
                    fa[t].q8_down = mlp_q8_d; fa[t].q8_up = mlp_q8_u;
                    fa[t].hc_fmt = static_cast<HcQuantFmt>(hc_q8_fmt_);
                }
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
                fa[t].n_embd = (int) N; fa[t].hc_lr = (int) g.hc_lr;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        }
        // ---- MoE: router, the 512 resident experts, the shared expert, the combine, the write.  A window of more than
        // one token routes in two launches (one router GEMV, one top-10 over all rows; each row bitwise the single
        // call) and combines in one (upstream 868f2ef0)
        const bool multi = T > 1 && (native_router_takes((int) g.n_expert, (int) K) ||
                                     (K >= 1 && K <= 32 && K < g.n_expert && g.n_expert <= 1024));
        // The shared expert reads mixed_ (and xq_, its scratch) and writes shared_ only: a branch beside the
        // router and the routed experts, joined before the combine (upstream 4a5713fb).  STRATA_MTP_SHARED_BRANCH=0:
        // one queue.
        static const bool branch_on = [] {
            const char* v = strata::env_get("MTP_SHARED_BRANCH");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        const bool branch = branch_on && side_ != nullptr;
        if (branch && !strata::gpu::stream_fork(cs, side_)) {
            err = std::string("mtp: the shared expert's branch: ") + strata::gpu::last_error();
            return false;
        }
        strata::gpu::Stream sh_cs = branch ? side_ : cs;
        NativeSharedWeights nsw;
        nsw.gate_type = q8_type("mlp.shared_expert.gate_proj.weight"); nsw.gate_data = q8("mlp.shared_expert.gate_proj.weight");
        nsw.up_type = q8_type("mlp.shared_expert.up_proj.weight"); nsw.up_data = q8("mlp.shared_expert.up_proj.weight");
        nsw.down_type = q8_type("mlp.shared_expert.down_proj.weight"); nsw.down_data = q8("mlp.shared_expert.down_proj.weight");
        nsw.q8_1 = xq_;
        const SForm none{};
        for (int t = 0; t < T; ++t) {
            shared_expert(nullptr, nullptr, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, none,
                          nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_, shared_ + t * N,
                          N, g.n_ff, 32, sh_cs, mixed_ + t * N, &nsw);
        }
        if (multi) {
            if (router_q8_ != nullptr && (N % 128) == 0)
                q8_rows_gemv_fp32_multi(mixed_, N, router_q8_, logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            else
                bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N,
                                          (int) g.n_expert, T, cs);
            if (native_router_takes((int) g.n_expert, (int) K))
                native_router_top10_multi(logits_, ids_, w_, T, cs, (int) g.n_expert);
            else
                router_top10(logits_, T, (int) g.n_expert, (int) K, ids_, w_, cs);
        } else
        for (int t = 0; t < T; ++t) {
            if (router_q8_ != nullptr && (N % 128) == 0)
                q8_rows_gemv_fp32_multi(mixed_ + t * N, N, router_q8_, logits_ + t * g.n_expert, g.n_expert, (int) N,
                                        (int) g.n_expert, 1, cs);
            else
                bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
            if (native_router_takes((int) g.n_expert, (int) K))
                native_router_top10(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, cs, (int) g.n_expert);
            else router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
        }
        moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) s2_blob_bytes(g), grp_ptr_,
                           grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
        quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
        moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                       hit_xs_, hit_scratch_, parts_, cs, (int) N, (int) g.n_ff);
        if (branch && !strata::gpu::stream_join(cs, side_)) {
            err = std::string("mtp: the shared expert's branch: ") + strata::gpu::last_error();
            return false;
        }
        for (int t = 0; t < T && !multi; ++t)
            native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
        if (multi) native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);   // the T residual writes in one launch
        // ---- the final mixer and the main model's head: the rows in one fused read (upstream edc592b1; the layers'
        // read without an injection weight); STRATA_HEAD_MIX_MULTI=0: gr_read per row
        static const bool head_mix_multi_on = [] {
            const char* v = strata::env_get("HEAD_MIX_MULTI");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        bool head_q8_fused = false;
        if (head_mix_multi_on && fused_gr_supported(N, HC, g.hc_lr)) {
            const uint8_t* mix_q8_d = hc_q8("hyper_connection_mixer.input_mix_weight_down.weight");
            const uint8_t* mix_q8_u = hc_q8("hyper_connection_mixer.input_mix_weight_up.weight");
            head_q8_fused = mix_q8_d != nullptr && mix_q8_u != nullptr && hc_q8_fmt_ == 0 && fused_gr_q8_fuse();
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                if (mix_q8_d != nullptr && mix_q8_u != nullptr) {
                    fa[t].q8_down = mix_q8_d; fa[t].q8_up = mix_q8_u;
                    fa[t].hc_fmt = static_cast<HcQuantFmt>(hc_q8_fmt_);
                    if (head_q8_fused) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
                }
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = sample_ + t * N;
                fa[t].n_embd = (int) N; fa[t].hc_lr = (int) g.hc_lr;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        } else
        for (int t = 0; t < T; ++t)
            gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                    bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                    bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                    sample_ + t * N, dummy_inj_, cs);
        if (head_->iqr_weight() != nullptr) {
            const auto* iq_w = head_->iqr_weight();
            if (zero_copy_sub_ && dvocab_ != nullptr) {
                if (iq_w->form.is_mix_v2())
                    iqr::logits_i8_indexed_multi(*iq_w, sample_, N, T, dvocab_, (int) n_dvocab_, head_logits_, n_dvocab_,
                                                 cs, xq_);
                else
                    iqr::logits_i8_indexed(*iq_w, sample_, dvocab_, nullptr, (int) n_dvocab_, head_logits_, cs);
            } else if (sketch_ != nullptr && T == 1 && !coupled_rec_) {
                const bool has_sub = (dvocab_ != nullptr);
                const DraftHeadSketch::Exact exact{};
                const DraftHeadSketch::ExactIndexed exact_idx = [this, iq_w](const uint8_t*, const int32_t* cand,
                                                                             const int32_t* vmap, int n, float* y,
                                                                             void* s) {
                    iqr::logits_i8_indexed(*iq_w, sample_, cand, vmap, n, y, s);
                    return true;
                };
                if (!top2_env()) {
                    sketch_->greedy_pick(sample_, nullptr, exact, has_sub ? dvocab_ : nullptr, out_ids_, probs_, cs,
                                         false, has_sub, exact_idx);
                    return true;
                }
                sketch_->logits(sample_, nullptr, exact, head_logits_, cs, pos, has_sub ? dvocab_ : nullptr, has_sub,
                                exact_idx);
            } else {
                if (!head_->run(sample_, head_logits_, cs, err)) return false;
            }
        } else if (zero_copy_sub_ && dvocab_ != nullptr) {
            const int type = head_->type();
            if (type == 30) {
                bf16_gemv_fp32_indexed(sample_, N, reinterpret_cast<const uint16_t*>(head_->weights()), dvocab_,
                                       n_dvocab_, head_logits_, n_dvocab_, N, n_vocab_, T, cs);
            } else if (type == 0) {
                f32_gemv_fp32_indexed(sample_, N, reinterpret_cast<const float*>(head_->weights()), dvocab_, n_dvocab_,
                                      head_logits_, n_dvocab_, N, n_vocab_, T, cs);
            } else {
                if (!head_q8_fused) quantize_q8_1(sample_, xq_, (int) N, T, Q81Rule::Decode, cs);
                native_mmvq_indexed(type, head_->weights(), xq_, head_logits_, (int) N, (int) n_dvocab_, dvocab_,
                                    nullptr, cs, T);
            }
        } else {
            if (!head_q8_fused) quantize_q8_1(sample_, xq_, (int) N, T, Q81Rule::Decode, cs);
            const bool sub = dhead_ != nullptr;
            const int64_t nv = sub ? n_dvocab_ : n_vocab_;
            if (sketch_ != nullptr && T == 1 && !coupled_rec_) {   // 2-stage exact sketch head (id mod 64 stratified + exact rerank)
                const int type = head_->type();
                const auto* rows = (const uint8_t*) (sub ? (const void*) dhead_ : head_->weights());
                const DraftHeadSketch::Exact exact = [this, type, N](const uint8_t* r, int n, float* y, void* s) {
                    native_mmvq(type, r, xq_, y, (int) N, n, 1, s);
                };
                const DraftHeadSketch::ExactIndexed exact_idx = [this, type, N](const uint8_t* w, const int32_t* cand,
                                                                                const int32_t* vmap, int n, float* y,
                                                                                void* s) {
                    return native_mmvq_indexed(type, w, xq_, y, (int) N, n, cand, vmap, s);
                };
                if (!top2_env()) {
                    sketch_->greedy_pick(sample_, rows, exact, sub ? dvocab_ : nullptr, out_ids_, probs_, cs, false, false,
                                         exact_idx);
                    return true;
                }
                sketch_->logits(sample_, rows, exact, head_logits_, cs, pos, nullptr, false, exact_idx);
            } else if (int2_ != nullptr && T == 1 && !coupled_rec_) {   // the head at 2 bits, its best rows taken again from the head
                const int type = head_->type();
                int2_->logits(sample_, (const uint8_t*) (sub ? (const void*) dhead_ : head_->weights()),
                              [this, type, N](const uint8_t* r, int n, float* y, void* s) {
                                  native_mmvq(type, r, xq_, y, (int) N, n, 1, s);
                              },
                              head_logits_, cs, pos);
            } else {
                native_mmvq(head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N, (int) nv, T, cs);
            }
        }
        const bool sub = has_subset();
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        if (coupled_rec_) {
            // coupled draft sampling: the target's chain for the row that will verify this draft
            // (counter = this cell + 1, from its step record), penalties over the ring; T == 1 (full layer)
            const bool trav = draft_verify_traversal_active() && m_cdist_ != nullptr && coupled_j_ < max_t_;
            coupled_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                 cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, cs,
                                 trav ? (m_cdist_ + coupled_j_) : nullptr, trav, mtp_kv_snap_enabled());
            return true;
        }
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp, out_ids_, cs);
        row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        if (sub) map_ids(out_ids_, dvocab_, T, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

namespace {
bool finish_capture(strata::gpu::Stream cs, bool ok, strata::gpu::Graph*& exec, const char* what, std::string& err) {
    if (!ok) {
        strata::gpu::abandon_capture(cs);
        return false;
    }
    if (!strata::gpu::end_capture(cs, &exec)) {
        err = std::string("mtp: ") + what + " capture: " + strata::gpu::last_error();
        return false;
    }
    strata::gpu::stream_sync(cs);
    return true;
}
}  // namespace

bool MtpDrafter::capture_prefill(int T, std::string& err) {
    if (T < 1 || T >= (int) std::size(prefill_exec_)) { err = "mtp: no prefill graph for " + std::to_string(T) + " rows"; return false; }
    if (prefill_exec_[T]) return true;
    using namespace strata::kernels;
    if (!strata::gpu::begin_capture(cs_)) { err = "mtp: begin capture"; return false; }
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) T * g_->n_head, cs_);
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T)
    return finish_capture(cs_, ok, prefill_exec_[T], "prefill", err);
}

bool MtpDrafter::capture_prefill_dev(int T, std::string& err) {
    if (T < 1 || T >= (int) std::size(prefill_dev_exec_)) { err = "mtp: no prefill graph for " + std::to_string(T) + " rows"; return false; }
    if (prefill_dev_exec_[T]) return true;
    if (!strata::gpu::begin_capture(cs_)) { err = "mtp: begin capture"; return false; }
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T); tok_/step_/pos_ filled before launch
    return finish_capture(cs_, ok, prefill_dev_exec_[T], "prefill (device inputs)", err);
}

bool MtpDrafter::capture_round(int T, bool coupled, std::string& err) {
    strata::gpu::Graph*& exec = coupled ? round_exec_c_[T] : round_exec_[T];
    if (exec) return true;
    using namespace strata::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    if (!strata::gpu::begin_capture(cs_)) { err = "mtp: begin capture"; return false; }
    bool ok = true;
    // coupled: the request's chain and the penalty history's base, for this round's drafts
    if (coupled) coupled_draft_stage(m_cparams_, m_chist_, cparams_, cring_, kCoupledHistCap, cs_);
    const int ra = 2 * max_t_ - 1;
    const int64_t NH = g_->n_head;
    // the round's small inputs in one launch (upstream 4a5713fb), row a's cell (step row ra) among them; the window's
    // residuals keep a launch of their own, a work-item a word (in the one launch they took twice as long on CUDA)
    const int64_t sa = (int64_t) ra * 4, pa = ra * NH;
    const MappedCopy in[6] = {{tok_, m_tok_, T}, {step_, m_step_, (int64_t) 2 * T * 4}, {pos_, m_pos_, NH * 2 * T},
                              {row_, m_row_, 2}, {step_ + sa, m_step_ + sa, 4}, {pos_ + pa, m_pos_ + pa, NH}};
    copy_from_mapped_multi(in, 6, cs_);
    mtp_write_verify_anchor(tok_, row_, verify_ids_dev_, cs_);
    copy_from_mapped(Rin_, window_R_, T * HCN, cs_);
    // the catch-up: the layer's front for the window's T cells (their K/V), then its rest for row a only, on row
    // a's intermediates copied to row 0, at the cell the host staged in step row 2*max_t - 1 (upstream ca833116: the
    // full layer for row a ran its front again); the draft chain is one graph per step (`capture_step`) so the host
    // can stop it when a draft is unlikely
    ok = record_forward(T, -1, cs_, err);
    if (ok && T > 1) {
        copy_row_to_first(row_, R_, HCN, inj_, g_->hc, mixed_, g_->n_embd, cs_);
        quantize_q8_1(mixed_, xq_, (int) g_->n_embd, 1, Q81Rule::Decode, cs_);
    }
    if (ok) {
        coupled_rec_ = coupled;
        coupled_j_ = 0;
        ok = record_forward(1, ra, cs_, err, /*rest_only=*/true);
        coupled_rec_ = false;
    }
    if (ok) {
        mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs_, probs_, m_prob_);
        mtp_write_verify_draft(tok_, verify_ids_dev_, 1, cs_);
    }
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, 0, cs_);   // chain_launch: step 1's input
    return finish_capture(cs_, ok, exec, coupled ? "round (coupled)" : "round", err);
}

// Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's
// residual and token (left in Rin_[0] / tok_[0] by mtp_select); draft j and its probability to the mapped outputs.
bool MtpDrafter::capture_step(int j, bool coupled, std::string& err) {
    strata::gpu::Graph*& exec = coupled ? step_exec_c_[j] : step_exec_[j];
    if (exec) return true;
    using namespace strata::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int row = max_t_ + j - 1;
    if (!strata::gpu::begin_capture(cs_)) { err = "mtp: begin capture"; return false; }
    const int64_t sr = (int64_t) row * 4, pr = (int64_t) row * g_->n_head;
    const MappedCopy in[2] = {{step_ + sr, m_step_ + sr, 4}, {pos_ + pr, m_pos_ + pr, g_->n_head}};
    copy_from_mapped_multi(in, 2, cs_);
    coupled_rec_ = coupled;
    coupled_j_ = j;
    bool ok = record_forward(1, row, cs_, err);
    coupled_rec_ = false;
    if (ok) {
        mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, j, cs_, probs_, m_prob_);
        mtp_write_verify_draft(tok_, verify_ids_dev_, j + 1, cs_);
    }
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, j, cs_);   // chain_launch: step j+1's input
    return finish_capture(cs_, ok, exec, coupled ? "step (coupled)" : "step", err);
}

void MtpDrafter::kv_restore(int64_t upto) {
    const OnDevice on_device(device_);
    if (st_.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = std::max<int64_t>(0, b1 - st_.n_slots);
    strata::kernels::kv_ring_restore(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_), b0, b1, st_.n_slots, s, cs_);
    strata::gpu::stream_sync(cs_);
}

bool MtpDrafter::idle(std::string& err) {
    const OnDevice on_device(device_);
    if (cs_ && !strata::gpu::stream_sync(cs_)) {
        err = std::string("mtp: its stream failed: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool MtpDrafter::prepare_prefill(std::string& err) {
    const OnDevice on_device(device_);
    const int64_t per_row = 1 + 4 + g_->n_head;
    if (pf_cap_ < (int64_t) max_t_ * per_row) {
        if (pf_dev_) strata::gpu::free(pf_dev_);
        pf_dev_ = nullptr;
        pf_cap_ = 0;
        if (!strata::gpu::alloc_device((void**) &pf_dev_, (size_t) (max_t_ * per_row) * sizeof(int32_t))) {
            err = "mtp prefill: the input records do not fit";
            return false;
        }
        pf_cap_ = max_t_ * per_row;
    }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_prefill_dev(T, err)) return false;
    return true;
}

bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                         bool sync) {
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const int64_t HCN = g_->hc * g_->n_embd;
    // cells the window can never reach again need no K/V
    const int64_t skip_below = first_needed();
    // E-4: every group's token / step / position records uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end (a group of <= max_t rows used to be staged in mapped
    // memory and synced before the next: ~5,500 host round trips on a 32K prompt).  The same work in the same
    // order.  STRATA_MTP_PREFILL_SYNC=1 keeps the old loop, =0 forces E-4.
    // HIP defaults to the old loop.  This pass runs whenever E-9 (Prefill::draft_kv) declines, which it does for the
    // drafter's ring (KV streaming, --kv-resident), and on gfx1201 / ROCm 7.2.4 the E-4 queue (a graph launch and four
    // device copies per group, ~2,000 groups per 8192-token chunk, no sync) sometimes never completes: the prompt hangs
    // in hipGraphLaunch or the final sync until the watchdog ends the engine.  R9700, full IQ3_XXS, --kv-resident
    // 32768, mixed load (chats, 32K and 7K prompts, deep follow-ups): E-4 hung in the first round on 2 of 2 tries,
    // the old loop ran 30 of 30 rounds clean, prompt speed unchanged.
    static const bool per_group_sync = [] {
        if (const char* v = strata::env_get("MTP_PREFILL_SYNC")) return std::strtol(v, nullptr, 10) != 0;
#if defined(STRATA_USE_HIP)
        return true;
#else
        return false;
#endif
    }();
    const int64_t NHp = g_->n_head, per_row = 1 + 4 + NHp;
    if (!per_group_sync && n > 0) {
        if (pf_cap_ < n * per_row) {
            if (pf_dev_) strata::gpu::free(pf_dev_);
            pf_dev_ = nullptr;
            pf_cap_ = 0;
            if (!strata::gpu::alloc_device((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t))) {
                err = "mtp prefill: the input records do not fit";
                return false;
            }
            pf_cap_ = n * per_row;
        }
        // the records go up from pinned memory (upstream #1996): with !sync this returns before the copy has read
        // them, and a pageable vector would be gone by then.  Without pinned memory, the copy is waited for.
        const int64_t need = n * per_row;
        if (pf_host_ != nullptr && strata::gpu::event_recorded(pf_ev_) && !strata::gpu::event_sync(pf_ev_)) {   // the last copy read it
            err = std::string("mtp prefill: ") + strata::gpu::last_error();
            return false;
        }
        if (pf_host_cap_ < need) {
            if (pf_host_) strata::gpu::free(pf_host_);
            pf_host_ = nullptr;
            pf_host_cap_ = 0;
            if (strata::gpu::alloc_host(&pf_host_, (size_t) need * sizeof(int32_t))) pf_host_cap_ = need;
            else pf_host_ = nullptr;
        }
        if (pf_host_ != nullptr && pf_ev_ == nullptr && !strata::gpu::event_create(&pf_ev_)) pf_ev_ = nullptr;
        const bool pinned = pf_host_ != nullptr && pf_ev_ != nullptr;
        std::vector<int32_t> rec(pinned ? 0 : (size_t) need);
        int32_t* tk = pinned ? pf_host_ : rec.data();
        int32_t* stp = tk + n;
        int32_t* ps = stp + 4 * n;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t cell = cell0 + i;
            tk[i] = next_tokens[i];
            stp[i * 4 + 0] = (int32_t) cell;
            stp[i * 4 + 1] = (int32_t) (cell + 1);
            stp[i * 4 + 2] = (int32_t) ((cell + 1) / 4);
            stp[i * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < NHp; ++h) ps[i * NHp + h] = (int32_t) cell;
        }
        if (!strata::gpu::copy_async(pf_dev_, tk, (size_t) need * sizeof(int32_t), cs_) ||
            !(pinned ? strata::gpu::event_record(pf_ev_, cs_) : strata::gpu::stream_sync(cs_))) {
            err = "mtp prefill: the input records upload failed";
            return false;
        }
        const int32_t* d_tk = pf_dev_;
        const int32_t* d_stp = d_tk + n;
        const int32_t* d_ps = d_stp + 4 * n;
        if (shortlist_ && shortlist_->active() && head_ != nullptr)
            shortlist_->seed_tokens(next_tokens, n, head_->weights(), cs_);
        for (int64_t c = 0; c < n; c += max_t_) {
            const int T = (int) std::min<int64_t>(max_t_, n - c);
            if (cell0 + c + T <= skip_below) continue;
            if (!capture_prefill_dev(T, err)) return false;
            if (!strata::gpu::copy_async(tok_, d_tk + c, (size_t) T * 4, cs_) ||
                !strata::gpu::copy_async(step_, d_stp + c * 4, (size_t) T * 16, cs_) ||
                !strata::gpu::copy_async(pos_, d_ps + c * NHp, (size_t) (T * NHp) * 4, cs_) ||
                !strata::gpu::copy_async(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cs_)) {
                err = std::string("mtp prefill: ") + strata::gpu::last_error();
                return false;
            }
            if (!sync) {
                if (pf_r_done_ == nullptr && !strata::gpu::event_create(&pf_r_done_)) {
                    err = std::string("mtp prefill: read-done event create: ") + strata::gpu::last_error();
                    return false;
                }
                if (!strata::gpu::event_record(pf_r_done_, cs_)) {
                    err = std::string("mtp prefill: read-done event record: ") + strata::gpu::last_error();
                    return false;
                }
                pf_r_done_live_ = true;
            }
            if (!strata::gpu::graph_launch(prefill_dev_exec_[T], cs_)) {
                err = std::string("mtp prefill: ") + strata::gpu::last_error();
                return false;
            }
        }
        if (!sync) {   // the caller orders on stream() / wait_prefill_read(); the records are staged
            committed_kv_cells_ = std::max(committed_kv_cells_, cell0 + n);
            ms_prefill += ms_since(t0);
            return true;
        }
        if (!strata::gpu::stream_sync(cs_)) {
            err = std::string("mtp prefill: ") + strata::gpu::last_error();
            return false;
        }
        pf_r_done_live_ = false;
        committed_kv_cells_ = std::max(committed_kv_cells_, cell0 + n);
        ms_prefill += ms_since(t0);
        return true;
    }
    for (int64_t c = 0; c < n; c += max_t_) {
        const int T = (int) std::min<int64_t>(max_t_, n - c);
        if (cell0 + c + T <= skip_below) continue;
        if (!capture_prefill(T, err)) return false;
        for (int t = 0; t < T; ++t) {
            const int64_t cell = cell0 + c + t;
            h_tok_[t] = next_tokens[c + t];
            h_step_[t * 4 + 0] = (int32_t) cell;
            h_step_[t * 4 + 1] = (int32_t) (cell + 1);
            h_step_[t * 4 + 2] = (int32_t) ((cell + 1) / 4);
            h_step_[t * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < g_->n_head; ++h) h_pos_[t * g_->n_head + h] = (int32_t) cell;
        }
        if (!strata::gpu::copy_async(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cs_) ||
            !strata::gpu::graph_launch(prefill_exec_[T], cs_) ||
            !strata::gpu::stream_sync(cs_)) {
            err = std::string("mtp prefill: ") + strata::gpu::last_error();
            return false;
        }
    }
    committed_kv_cells_ = std::max(committed_kv_cells_, cell0 + n);
    ms_prefill += ms_since(t0);
    return true;
}

bool MtpDrafter::wait_prefill_read(strata::gpu::Stream verify_stream, int verify_dev, std::string& err) {
    if (!pf_r_done_live_ || pf_r_done_ == nullptr || !strata::gpu::event_recorded(pf_r_done_)) {
        pf_r_done_live_ = false;
        return true;
    }
    bool ok = false;
    if (verify_stream != nullptr && verify_dev == device_) {
        const OnDevice on_device(device_);
        ok = strata::gpu::stream_wait_event(verify_stream, pf_r_done_);
    } else {
        ok = strata::gpu::event_sync(pf_r_done_);
    }
    pf_r_done_live_ = false;
    if (!ok) {
        err = std::string("mtp wait_prefill_read: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                       float* probs, const More& more, int* n_drafts) {
    const OnDevice on_device(device_);
    if (T > max_t_ && a >= 0 && a < T && T <= strata::kernels::kVerifyMaxT && !chain_live_) {
        // A window wider than the draft layer's rows (a lookup's or DFlash2's window past 8, window_rows.hpp): the
        // cells before the accepted row are caught up as a prompt's are (in batches of max_t rows), and the round
        // drafts from the accepted row alone.  The rejected rows' cells are not caught up (the next round writes them
        // first), as a round does without STRATA_MTP_CATCHUP_ALL.
        const float* src = src_R_ != nullptr ? src_R_ : window_R_;
        if (a == 0) return draft(1, tokens, p, 0, drafts, err, probs, more, n_drafts);
        if (!prefill(src, tokens, a, p, err)) return false;
        return draft_first(1, src + (size_t) a * (size_t) (g_->hc * g_->n_embd), tokens[a], p + a, drafts, err, probs,
                           more, n_drafts);
    }
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    if (chain_live_) { err = "mtp: a pipelined chain is still in flight"; return false; }
    // the round runs for the cells up to the accepted row a (T = a + 1): the K/V of the rejected rows is not caught
    // up - no later read reaches a cell past the one being drafted and the next round writes it first (zero rollback)
    if (!mtp_catchup_all()) T = a + 1;
    committed_kv_cells_ = p + a + 1;
    const bool cp = coupled_active_;   // coupled draft sampling for this request: its own graphs
    if (!capture_round(T, cp, err)) return false;
    // Draft j writes its K/V at cell p + a + j, and the K/V ends at max_cells (its page table has no page past it):
    // near the context's end the round drafts only the cells that exist
    const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), st_.max_cells - (p + a));
    for (int j = 1; j < max_steps; ++j)
        if (!capture_step(j, cp, err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, coupled_draft_cell(p, a, 0));   // p + a: draft 0's cell
    for (int j = 1; j < max_steps; ++j) put(max_t_ + j - 1, coupled_draft_cell(p, a, j));   // p + a + j
    for (int j = 0; j < max_t_ - 1; ++j) ((volatile int32_t*) h_out_)[j] = -1;   // mtp_select writes each token last
    h_row_[0] = a;
    h_row_[1] = 0;
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;   // the forcing kernels: no-ops here
    if (shortlist_ && shortlist_->active() && head_ != nullptr)
        shortlist_->observe_tokens(tokens, a + 1, head_->weights(), cs_);
    if (owns_draft_head_ && subset_ && subset_->zero_copy()) {
        if (!observe_dynamic_tokens(tokens, a + 1)) {
            err = std::string("mtp: failed to upload dynamic draft vocab IDs: ") + strata::gpu::last_error();
            return false;
        }
    }
    if (!ensure_subset_ids_synced(err)) return false;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;
    // The next verify window's PLE rows are read while the GPU drafts (upstream a36be1db): its first token is tokens[a],
    // the drafts follow; the window's gather_batch takes them when they are its rows.
    const bool do_ple = ss_ != nullptr && ss_->ple.ready() && ss_->ple.table != nullptr;
    int32_t ple_prev[2] = {do_ple ? ss_->ple_prev[0] : 0, do_ple ? ss_->ple_prev[1] : 0};
    auto prefetch_ple = [&](int32_t tok) {
        if (!do_ple || tok < 0) return;
        uint32_t rows16[strata::kernels::PLE_N_HEADS];
        strata::kernels::ngram_rows(&tok, ple_prev, 1, ss_->ple.consts, rows16);
        ple_prev[0] = ple_prev[1];
        ple_prev[1] = tok;
        ss_->ple.table->prefetch_rows(rows16);
    };
    // each draft is read once its token reaches the mapped row (written after its probability), not after a stream
    // sync: the next step starts sooner.  Issue #78: the wait reads the event recorded after the launch, not
    // stream_status (ext_oneapi_empty cannot report a banned queue, and this loop then spun without end), and gives
    // up after 20 s as the verify windows' waits do.
    auto mark = [&]() {
        if ((ev_draft_ == nullptr && !strata::gpu::event_create(&ev_draft_)) ||
            !strata::gpu::event_record(ev_draft_, cs_)) {
            err = std::string("mtp draft: event record: ") + strata::gpu::last_error();
            return false;
        }
        return true;
    };
    auto wait_step = [&](int j) {
        const Clock::time_point w0 = Clock::now();
        uint32_t spins = 0;
        const uint32_t check_mask = strata::platform::spin_check_mask();
        const volatile int32_t* const out_slot = static_cast<const volatile int32_t*>(h_out_) + j;
        while (*out_slot < 0) {
            strata::platform::spin_wait_i32_neg(out_slot);
            if ((++spins & check_mask) != 0) continue;
            const strata::gpu::Status st = strata::gpu::event_status(ev_draft_);
            if (st == strata::gpu::Status::Failed) {
                err = std::string("mtp draft: ") + strata::gpu::last_error();
                return false;
            }
            if (st == strata::gpu::Status::Done) break;
            if (Clock::now() - w0 > std::chrono::seconds(20)) {
                err = "mtp draft: timed out waiting for draft " + std::to_string(j);
                return false;
            }
        }
        return true;
    };
    // Device-side chaining: submit round + (burst - 1) dependent steps back-to-back on device with zero intermediate
    // host syncs. Any extra drafted steps discarded by `more` live in uncommitted KV slots (>= committed_kv_cells_)
    // and are overwritten on the next round with zero rollback cost.
    const bool dev_chain = mtp_device_chain_enabled() && !top2_env();
    const int step_cap = std::max(1, max_steps);
    const int burst = !dev_chain ? 1 : (!more ? step_cap : std::clamp(eager_depth_, 1, step_cap));
    if (!strata::gpu::graph_launch(cp ? round_exec_c_[T] : round_exec_[T], cs_)) {
        err = std::string("mtp draft: ") + strata::gpu::last_error();
        return false;
    }
    for (int j = 1; j < burst; ++j) {
        if (!strata::gpu::graph_launch(cp ? step_exec_c_[j] : step_exec_[j], cs_)) {
            err = std::string("mtp draft step: ") + strata::gpu::last_error();
            return false;
        }
    }
    if (!mark()) return false;
    (void) strata::gpu::stream_idle(cs_);
    prefetch_ple(tokens[a]);
    progress_at("mtp draft: waiting for the GPU");   // upstream #2065: a stall here read as the verify window before it
    if (!wait_step(burst - 1)) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    drafts[0] = ((volatile int32_t*) h_out_)[0];
    if (top2_env()) { strata::gpu::stream_sync(cs_); record_top2(0); }
    float pl[strata::kernels::kVerifyNarrowT];   // the drafts' probabilities for `more`, where the caller keeps none
    float* pr = probs != nullptr ? probs : pl;
    pr[0] = ((volatile float*) h_prob_)[0];
    int n = 1;
    bool stopped_early = false;
    for (int j = 1; j < burst; ++j) {
        if (more && !more(j, pr)) {
            stopped_early = true;
            break;
        }
        drafts[j] = ((volatile int32_t*) h_out_)[j];
        pr[j] = ((volatile float*) h_prob_)[j];
        ++n;
    }
    for (int j = 0; j < n - 1; ++j) prefetch_ple(drafts[j]);
    // the chain continues while the window's rule wants another draft after the ones made
    if (!stopped_early) {
        for (int j = burst; j < max_steps && (!more || more(j, pr)); ++j) {
            if (!strata::gpu::graph_launch(cp ? step_exec_c_[j] : step_exec_[j], cs_)) {
                err = std::string("mtp draft step: ") + strata::gpu::last_error();
                return false;
            }
            if (!mark()) return false;
            (void) strata::gpu::stream_idle(cs_);
            prefetch_ple(drafts[j - 1]);
            if (!wait_step(j)) return false;
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            if (top2_env()) { strata::gpu::stream_sync(cs_); record_top2(j); }
            pr[j] = ((volatile float*) h_prob_)[j];
            ++n;
        }
    }
    prefetch_ple(drafts[n - 1]);
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("mtp draft: ") + strata::gpu::last_error();
        return false;
    }
    if (cp && h_cdist_ != nullptr && draft_verify_traversal_active()) {
        n_draft_dists_ = std::min(n, strata::kernels::kVerifyNarrowT);
        for (int j = 0; j < n_draft_dists_; ++j) strata::spec::draft_dist_from_device(h_cdist_[j], draft_dists_[j]);
    } else {
        n_draft_dists_ = 0;
    }
    if (dev_chain && more) {
        ema_drafts_ = 0.75 * ema_drafts_ + 0.25 * (double) n;
        eager_depth_ = stopped_early ? std::max(1, n) : std::clamp((int) std::floor(ema_drafts_ + 0.25), 1, step_cap);
    }
    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
    if (n_drafts) *n_drafts = n;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::stage_source_R(int T, std::string& err) {
    if (src_R_ == nullptr || src_R_ == window_R_) return true;
    if (!strata::gpu::copy_async((void*) window_R_, src_R_, (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                                 cs_)) {
        err = "mtp: staging the window's residual rows failed";
        return false;
    }
    return true;
}

bool MtpDrafter::prepare_chain(std::string& err) {
    const OnDevice on_device(device_);
    if (!force_on_ || h_force_ == nullptr) { err = "mtp: chains need set_force_capture before load"; return false; }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_round(T, false, err)) return false;
    for (int j = 1; j <= max_t_ - 2; ++j)
        if (!capture_step(j, false, err)) return false;
    if (ev_chain_ == nullptr && !strata::gpu::event_create(&ev_chain_)) {
        err = "mtp: event creation failed";
        return false;
    }
    for (strata::gpu::Event*& e : ev_step_)
        if (e == nullptr && !strata::gpu::event_create(&e)) {
            err = "mtp: event creation failed";
            return false;
        }
    return true;
}

bool MtpDrafter::chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force,
                              int n_out, int n_early, std::string& err) {
    const OnDevice on_device(device_);
    if (chain_live_) { err = "mtp: a chain is already in flight"; return false; }
    if (!force_on_ || ev_chain_ == nullptr) { err = "mtp: chains need prepare_chain"; return false; }
    if (T < 1 || T > max_t_ || a < 0 || a >= T || n_out < 1 || n_out > max_t_ - 1 || n_force < 0 || n_force > n_out ||
        n_force > 16) {
        err = "mtp: chain arguments out of range";
        return false;
    }
    if (!mtp_catchup_all()) T = a + 1;   // as draft(): the catch-up up to the accepted row
    committed_kv_cells_ = p + a + 1;
    if (round_exec_[T] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    for (int j = 1; j < n_out; ++j)
        if (step_exec_[j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, p + a);                                      // output 0's cell
    // every step's cell, staged at once: the ones launched now and the ones chain_extend may add
    for (int j = 1; j < max_t_ - 1; ++j) put(max_t_ + j - 1, p + a + j);
    for (int j = 0; j < 16; ++j) h_force_[j] = j < n_force ? force[j] : -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    if (!ensure_subset_ids_synced(err)) return false;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;
    chain_early_ = std::max(0, std::min(n_early, n_out));
    bool ok = strata::gpu::graph_launch(round_exec_[T], cs_);
    if (ok && chain_early_ >= 1) ok = strata::gpu::event_record(ev_step_[0], cs_);
    for (int j = 1; ok && j < n_out; ++j) {
        ok = strata::gpu::graph_launch(step_exec_[j], cs_);
        if (ok && j < chain_early_) ok = strata::gpu::event_record(ev_step_[j], cs_);
    }
    if (!ok || !strata::gpu::event_record(ev_chain_, cs_)) {
        err = std::string("mtp chain: ") + strata::gpu::last_error();
        return false;
    }
    steps_seen_ = 0;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::chain_extend(int n_out, std::string& err) {
    const OnDevice on_device(device_);
    if (chain_n_ < 1 || n_out <= chain_n_) return true;
    if (n_out > max_t_ - 1 || chain_early_ != chain_n_) { err = "mtp: chain arguments out of range"; return false; }
    for (int j = chain_n_; j < n_out; ++j)
        if (step_exec_[j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (!chain_live_) steps_seen_ = chain_n_;   // an ended chain's outputs are all in chain_tok_ (chain_poll)
    bool ok = true;
    for (int j = chain_n_; ok && j < n_out; ++j)
        ok = strata::gpu::graph_launch(step_exec_[j], cs_) && strata::gpu::event_record(ev_step_[j], cs_);
    if (!ok || !strata::gpu::event_record(ev_chain_, cs_)) {
        err = std::string("mtp chain: ") + strata::gpu::last_error();
        return false;
    }
    chain_early_ = n_out;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    return true;
}

int MtpDrafter::chain_outputs_ready(std::string& err) {
    if (!chain_live_) return chain_n_;
    const OnDevice on_device(device_);
    while (steps_seen_ < chain_early_) {
        const strata::gpu::Status st = strata::gpu::event_status(ev_step_[steps_seen_]);
        if (st == strata::gpu::Status::Failed) {
            err = std::string("mtp chain: ") + strata::gpu::last_error();
            return -1;
        }
        if (st == strata::gpu::Status::Pending) break;
        chain_tok_[steps_seen_] = ((volatile int32_t*) h_out_)[steps_seen_];
        chain_prob_[steps_seen_] = ((volatile float*) h_prob_)[steps_seen_];
        ++steps_seen_;
    }
    return steps_seen_;
}

int MtpDrafter::chain_poll(std::string& err) {
    if (!chain_live_) return 1;
    const OnDevice on_device(device_);
    const strata::gpu::Status st = strata::gpu::event_status(ev_chain_);
    if (st == strata::gpu::Status::Failed) {
        err = std::string("mtp chain: ") + strata::gpu::last_error();
        return -1;
    }
    if (st == strata::gpu::Status::Pending) return 0;
    chain_live_ = false;
    for (int j = 0; j < chain_n_; ++j) {
        chain_tok_[j] = ((volatile int32_t*) h_out_)[j];
        chain_prob_[j] = ((volatile float*) h_prob_)[j];
    }
    for (int j = chain_n_; j < 8; ++j) { chain_tok_[j] = 0; chain_prob_[j] = 0.0f; }
    return 1;
}

bool MtpDrafter::draft_chain_submit(int T, const int32_t* tokens, int64_t p, int a, int n_drafts, std::string& err) {
    const OnDevice on_device(device_);
    if (chain_live_) { err = "mtp: a draft chain is already in flight"; return false; }
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft_chain_submit arguments out of range"; return false; }
    if (!mtp_catchup_all()) T = a + 1;
    committed_kv_cells_ = p + a + 1;
    const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), st_.max_cells - (p + a));
    const int n_out = std::clamp(n_drafts, 1, std::max(1, max_steps));
    const bool cp = coupled_active_;
    if (!capture_round(T, cp, err)) return false;
    for (int j = 1; j < n_out; ++j)
        if (!capture_step(j, cp, err)) return false;
    if (ev_chain_ == nullptr && !strata::gpu::event_create(&ev_chain_)) {
        err = "mtp: chain event creation failed";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, coupled_draft_cell(p, a, 0));
    for (int j = 1; j < n_out; ++j) put(max_t_ + j - 1, coupled_draft_cell(p, a, j));
    for (int j = 0; j < max_t_ - 1; ++j) ((volatile int32_t*) h_out_)[j] = -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;
    if (shortlist_ && shortlist_->active() && head_ != nullptr)
        shortlist_->observe_tokens(tokens, a + 1, head_->weights(), cs_);
    if (owns_draft_head_ && subset_ && subset_->zero_copy()) {
        if (!observe_dynamic_tokens(tokens, a + 1)) {
            err = std::string("mtp draft_chain_submit: failed to upload dynamic draft vocab IDs: ") +
                  strata::gpu::last_error();
            return false;
        }
    }
    if (!ensure_subset_ids_synced(err)) return false;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;
    bool ok = strata::gpu::graph_launch(cp ? round_exec_c_[T] : round_exec_[T], cs_);
    for (int j = 1; ok && j < n_out; ++j)
        ok = strata::gpu::graph_launch(cp ? step_exec_c_[j] : step_exec_[j], cs_);
    if (!ok || !strata::gpu::event_record(ev_chain_, cs_)) {
        err = std::string("mtp draft_chain_submit: ") + strata::gpu::last_error();
        return false;
    }
    chain_early_ = 0;
    steps_seen_ = 0;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::draft_chain_collect(int32_t* drafts, float* probs, int* n_drafts, std::string& err) {
    const OnDevice on_device(device_);
    if (chain_live_) {
        if (ev_chain_ != nullptr && !strata::gpu::event_sync(ev_chain_)) {
            err = std::string("mtp draft_chain_collect: ") + strata::gpu::last_error();
            return false;
        }
        chain_live_ = false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const int n = chain_n_;
    for (int j = 0; j < n; ++j) {
        const int32_t tok = ((volatile int32_t*) h_out_)[j];
        const float pr = ((volatile float*) h_prob_)[j];
        chain_tok_[j] = tok;
        chain_prob_[j] = pr;
        if (drafts != nullptr) drafts[j] = tok;
        if (probs != nullptr) probs[j] = pr;
    }
    for (int j = n; j < max_t_ - 1; ++j) {
        if (drafts != nullptr) drafts[j] = 0;
        if (probs != nullptr) probs[j] = 0.0f;
    }
    if (coupled_active_ && h_cdist_ != nullptr && draft_verify_traversal_active()) {
        n_draft_dists_ = std::min(n, strata::kernels::kVerifyNarrowT);
        for (int j = 0; j < n_draft_dists_; ++j) strata::spec::draft_dist_from_device(h_cdist_[j], draft_dists_[j]);
    } else {
        n_draft_dists_ = 0;
    }
    if (n_drafts != nullptr) *n_drafts = n;
    return true;
}

bool MtpDrafter::draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                             float* probs, const More& more, int* n_drafts) {
    const OnDevice on_device(device_);
    const int64_t HCN = g_->hc * g_->n_embd;
    if (!mtp_catchup_all()) {
        // Only row 0 is committed (zero rollback / no redundant dummy row staging).
        if (!strata::gpu::copy_async((void*) window_R_, R_row, (size_t) HCN * sizeof(float), cs_)) {
            err = "mtp: staging the first residual failed";
            return false;
        }
        return draft(1, &token, cell, 0, drafts, err, probs, more, n_drafts);
    }
    // row 0 is the real pair; rows 1.. repeat it and only write cells the next round overwrites
    for (int t = 0; t < T; ++t)
        if (!strata::gpu::copy((void*) (window_R_ + (size_t) t * HCN), R_row, (size_t) HCN * sizeof(float))) {
            err = "mtp: staging the first residual failed";
            return false;
        }
    std::vector<int32_t> toks((size_t) T, token);
    return draft(T, toks.data(), cell, 0, drafts, err, probs, more, n_drafts);
}

}  // namespace strata::core
