// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/moe_window.cpp - the routed experts of a decode window, for every MoE model (moe_window.hpp).
#include "strata/core/moe_window.hpp"

#include "strata/core/device.hpp"
#include "strata/core/latent_share.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/per_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/latent.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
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
#include <immintrin.h>

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;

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

// the plan's layout for `cap` entries: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) |
// ptr2(cap u64) | start2(cap+1) | pad | dst2(cap u64)
int64_t plan_ptr_off(int64_t cap) { return ((4 + (cap + 1) + 2 * cap) + 1) & ~1ll; }
int64_t plan_dst2_off(int64_t cap) { return ((plan_ptr_off(cap) + 4 * cap + (cap + 1) + 1) & ~1ll); }

}  // namespace

MoeWindow::~MoeWindow() {
    if (ev_wait_ != nullptr) strata::gpu::event_destroy(ev_wait_);
    for (strata::gpu::Stream& c : copies_) {
        if (c == nullptr) continue;
        strata::gpu::stream_sync(c);
        strata::gpu::stream_destroy(c);
    }
    if (helper_copy_ != nullptr) {
        strata::gpu::stream_sync(helper_copy_);
        strata::gpu::stream_destroy(helper_copy_);
    }
    for (void* p : {(void*) h_x_, (void*) h_ids_, (void*) h_w_, (void*) h_ymiss_, (void*) h_seq_,
                    (void*) h_plan_, (void*) h_helper_tok_, (void*) d_helper_tok_, arena_, (void*) skip_,
                    (void*) slot_off_d_, (void*) h_latxl_, (void*) h_latact0_, (void*) h_xlseq_,
                    (void*) lat_labels_dev_})
        if (p != nullptr) strata::gpu::free(p);
    strata::gpu::free_signal_u32(h_flag_);
    strata::gpu::free_signal_u32(h_flagA_);
    strata::gpu::free_signal_u32(h_flagB_);
    strata::gpu::free_signal_u32(h_helper_flag_);
    strata::gpu::free_signal_u32(h_abort_flag_);
    if (lat_du_owned_) {
        if (lat_d_ != nullptr) strata::gpu::free(lat_d_);
        if (lat_u_ != nullptr) strata::gpu::free(lat_u_);
    }
    if (lat_ring_ != nullptr) strata::gpu::free(lat_ring_);
    if (lat_src_ != nullptr) strata::gpu::free(lat_src_);
    if (lat_one_ != nullptr) strata::gpu::free(lat_one_);
}

bool MoeWindow::sync_slot_offsets(const uint64_t* host_off, int64_t count) {
    if (slot_off_d_ == nullptr || host_off == nullptr || count <= 0 || tier_.n_slots <= 0) return true;
    const int64_t n = std::min<int64_t>(count, tier_.n_slots);
    return strata::gpu::copy(slot_off_d_, host_off, (size_t) n * sizeof(unsigned long long));
}

bool MoeWindow::resident_graph_on() {
    static const bool on = [] {
        const char* v = strata::env_get("VERIFY_RESIDENT_GRAPH");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

bool MoeWindow::init(const MoeWindowShape& shape, const MoeWindowTier& tier, std::string& err) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    const int64_t embd_align = lay.native ? 32 : 256;
    if (shape.n_embd <= 0 || shape.n_embd % embd_align || shape.n_expert <= 0 || shape.k < 1 || shape.k > 64 ||
        shape.max_t < 1 || shape.max_t > strata::kernels::kVerifyMaxT) {   // (the CPU's jobs take it in parts)
        err = "moe window: the shape is out of range";
        return false;
    }
    if (lay.n_expert != shape.n_expert || lay.n_layers <= 0) {
        err = "moe window: the expert layout is not this model's";
        return false;
    }
    sh_ = shape;
    tier_ = tier;
    int64_t max_ff = 0;
    bf16_ = false;
    for (int64_t l = 0; l < lay.n_layers; ++l) {
        max_ff = std::max<int64_t>(max_ff, lay.native ? lay.fmt[(size_t) l].n_ff : strata::kernels::cpu::FF);
        bf16_ = bf16_ || (lay.native && lay.fmt[(size_t) l].gu_type == 30);
    }
    max_ff_ = max_ff;
    mixed_ = lay.mixed();
    dyn_scratch_ = dynamic_mmvq_scratch_on();
    {
        size_t fb = 0, tb = 0;
        strata::gpu::mem_info(&fb, &tb);
        const VramTierProfile vp = detect_vram_tier_profile(tb, fb);
        staging_blobs_ = std::clamp<int64_t>(vp.moe_staging_blobs, 2, kStagingBlobs);
    }

    // ---- the latent MoE (Edge0): the experts' width differs from the shell's.  D/U are one pair a layer,
    // shared by every window of the session when the driver passed them in (set_shared_latent).
    latent_ = lay.native && !lay.fmt.empty() && lay.fmt[0].n_embd != shape.n_embd;
    if (latent_) {
        lat_ELL_ = lay.fmt[0].n_embd;
        lat_I_ = lay.fmt[0].n_ff;
        lat_G_ = 8;
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            if (lay.fmt[(size_t) l].n_embd != lat_ELL_ || lay.fmt[(size_t) l].n_ff != lat_I_) {
                err = "moe window: latent layer " + std::to_string(l) + "'s experts differ from layer 0's";
                return false;
            }
        }
        if (lat_d_shared_ != nullptr) {
            lat_d_ = const_cast<uint8_t*>(lat_d_shared_);
            lat_u_ = const_cast<uint8_t*>(lat_u_shared_);
            lat_fmt_ = lat_fmt_shared_;
        } else if (const auto& sh = strata::core::latent_shared(); sh.on()) {
            // the session's pair on this device (the driver uploaded it once); a layer-split stage holds its own
            // layers from sh.layer0
            lat_d_ = const_cast<uint8_t*>(sh.d);
            lat_u_ = const_cast<uint8_t*>(sh.u);
            lat_fmt_ = sh.fmt;
            lat_layer0_ = sh.layer0;
            lat_sh_ = sh;
            if (sh.ring > 0 && !lat_stream_init(err)) return false;
        } else {
            const char* dense = strata::env_get("LATENT_DENSE");
            if (dense == nullptr || dense[0] == '\0') {
                err = "moe window: the latent layout needs XESTRATA_LATENT_DENSE=<latent_dense_q8.bin>";
                return false;
            }
            if (!lat_dense_.open(dense, lay.n_layers, lat_G_, shape.n_embd, lat_ELL_, err)) {
                err = "moe window latent dense: " + err;
                return false;
            }
            lat_fmt_ = lat_dense_.fmt();
            const uint64_t db = (uint64_t) lay.n_layers * lat_dense_.d_bytes();
            const uint64_t ub = (uint64_t) lay.n_layers * lat_dense_.u_bytes();
            if (!strata::gpu::alloc_device((void**) &lat_d_, db) || !strata::gpu::alloc_device((void**) &lat_u_, ub)) {
                err = "moe window: the latent D/U device buffers do not fit";
                return false;
            }
            lat_du_owned_ = true;
            for (int64_t l = 0; l < lay.n_layers; ++l) {
                if (!strata::gpu::copy(lat_d_ + (size_t) l * lat_dense_.d_bytes(), lat_dense_.d(l),
                                       lat_dense_.d_bytes()) ||
                    !strata::gpu::copy(lat_u_ + (size_t) l * lat_dense_.u_bytes(), lat_dense_.u(l),
                                       lat_dense_.u_bytes())) {
                    err = "moe window: the latent D/U upload failed at layer " + std::to_string(l);
                    return false;
                }
            }
        }
        const char* apack = strata::env_get("LATENT_A");
        if (apack == nullptr || apack[0] == '\0') {
            err = "moe window: the latent layout needs XESTRATA_LATENT_A=<experts.bin>";
            return false;
        }
        const std::string labels_path = strata::core::latent_labels_path(apack);
        if (!latent_labels_read(labels_path, lay.n_layers, lay.n_expert, lat_G_, lat_labels_, err)) {
            err = "moe window latent: " + err;
            return false;
        }
        if (!strata::gpu::alloc_device((void**) &lat_labels_dev_, lat_labels_.size() * sizeof(int32_t)) ||
            !strata::gpu::copy(lat_labels_dev_, lat_labels_.data(), lat_labels_.size() * sizeof(int32_t))) {
            err = "moe window: the latent labels upload failed";
            return false;
        }
        // XESTRATA_LATENT_U_GPU: auto (the default) computes the CPU share's U on the GPU from its q8_1 rows of h
        // (5x smaller across PCIe than the H-wide contributions, and the pool's U work moves to the device);
        // off keeps the CPU's U.  The auto choice is to be confirmed on the three GPUs.
        lat_u_gpu_ = strata::core::pick_from_env("LATENT_U_GPU") != strata::core::Pick::Off;
        // XESTRATA_LATENT_U_MMU: the U on the matrix units.  on takes it; off the dp4a U; auto follows the device
        // as iq_mmq's other products do (mmq::built): the matrix units where it reports them, else dp4a.
        const int ummu = strata::env_auto("LATENT_U_MMU");
        lat_u_mmu_ = ummu == 1 || (ummu < 0 && strata::prefill::mmq::built());
        if (lat_u_mmu_) {
            lat_mmq_ctx_ = std::make_unique<strata::prefill::mmq::Context>();
            strata::prefill::mmq::choose_forms(lat_fmt_ == 4 ? 2 : 8, shape.n_embd, lat_ELL_, lat_G_, nullptr);
        }
        // the column scales on the device NOW, in plain stream context: the D stage's first call can otherwise
        // land inside a graph capture, where an allocation is not permitted
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            int w = 0;
            if (strata::kernels::cpu::latent_gu_colscale((int) l, &w) != nullptr &&
                strata::kernels::latent_colscale_dev((int) l, (int) lat_ELL_) == nullptr) {
                err = "moe window: the column-scale vectors could not be uploaded";
                return false;
            }
        }
    }

    // The latent A's gate/up form (LPR / entries) is captured in a verify graph: timed beforehand, at the latent width
    if (lay.native && latent_ && !lay.fmt.empty()) {
        try {
            const auto& f0 = lay.fmt[0];
            const auto lat_layout = strata::kernels::native_expert_layout(f0.gu_type, f0.d_type, lat_ELL_, lat_I_, f0.up_type);
            strata::kernels::native_expert_latent_a_tune(lat_layout, nullptr);
        } catch (const std::exception& e) {
            err = std::string("moe window: gate/up timing: ") + e.what();
            return false;
        }
    }

    const uint64_t T = (uint64_t) shape.max_t, N = (uint64_t) shape.n_embd, K = (uint64_t) shape.k;
    bool ok = mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              strata::gpu::alloc_signal_u32(&h_flag_, &m_flag_) &&
              strata::gpu::alloc_signal_u32(&h_flagA_, &m_flagA_) &&
              strata::gpu::alloc_signal_u32(&h_flagB_, &m_flagB_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (ok && latent_) {
        const uint64_t ELL = (uint64_t) lat_ELL_, G = (uint64_t) lat_G_;
        ok = mapped(T * G * ELL * 4, (void**) &h_latxl_, (void**) &m_latxl_) &&
             mapped(T * G * (ELL / 32) * 34, (void**) &h_latact0_, (void**) &m_latact0_) &&
             mapped(64, (void**) &h_xlseq_, (void**) &m_xlseq_);
    }
    if (!ok) { err = "moe window: mapped staging allocation failed"; return false; }
    {   // a plan for each of the two token groups a window may be cut into
        const int64_t cap = (int64_t) (T * K);
        plan_i32_ = plan_dst2_off(cap) + 2 * cap;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "moe window: mapped plan allocation failed";
            return false;
        }
        sink_.cap = cap;
        sink_.publish = &MoeWindow::publish_plan;
        sink_.fetch = &MoeWindow::fetch_dma;
        sink_.ctx = this;
    }
    auto carve = [&](Bump& b) {
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        parts_ = b.take<float>(T * K * N);
        hit_out_ = b.take<float>(T * K * N);
        staging_ = b.take<uint8_t>((uint64_t) staging_blobs_ * lay.max_blob);
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        nat_xf_ = b.take<float>(bf16_ ? T * N : 0);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34);
        hit_xs_ = b.take<float>(T * (N / 32));
        if (!dyn_scratch_) {
            hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
                strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), shape.n_embd, max_ff),
                strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), max_ff)));
        }
        if (lay.mixed()) {
            bih3_types_ = b.take<uint8_t>((uint64_t) lay.n_layers * (uint64_t) lay.n_expert * 2);
            if (!dyn_scratch_) {
                bih3_scratch_ = b.take<uint8_t>(strata::kernels::bih3_r1q2_grouped_scratch_bytes(
                    (int64_t) (T * K), shape.n_embd, max_ff));
            }
        }
        if (latent_) {
            const uint64_t ELL = (uint64_t) lat_ELL_, G = (uint64_t) lat_G_;
            lat_xl_ = b.take<float>(T * G * ELL);
            lat_xlq_ = b.take<uint8_t>(T * G * (ELL / 32) * 36);
            lat_ylq_ = b.take<uint8_t>(T * K * (ELL / 32) * 36);
            lat_act0_ = b.take<uint8_t>(T * G * (ELL / 32) * 34);
            lat_u_mmq_ylq_ = b.take<uint8_t>(strata::prefill::mmq::q8_bytes((int64_t) (T * K), (int64_t) ELL));
            lat_u_mmq_ids_ = b.take<int32_t>(T * K);
            lat_u_mmq_bounds_ = b.take<int32_t>(G + 1);
        }
    };
    Bump count;
    carve(count);
    if (!strata::gpu::alloc_device(&arena_, count.used)) {
        err = "moe window: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    strata::gpu::memset(arena_, 0, count.used);
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    if (dyn_scratch_) {
        if (!ensure_batch_scratch(std::min(shape.max_t, 4), err)) return false;
    }
    if (lay.mixed()) {
        std::vector<uint8_t> types((size_t) lay.n_layers * (size_t) lay.n_expert * 2);
        for (int64_t l = 0; l < lay.n_layers; ++l) for (int64_t e = 0; e < lay.n_expert; ++e) {
            const auto& f = lay.format(l, e);
            if (!f.r1q2 || f.n_embd != shape.n_embd || f.n_ff != max_ff || f.gu_type < 182 || f.gu_type > 194 ||
                f.d_type < 182 || f.d_type > 194) {
                err = "moe window: invalid mixed R1Q2 geometry or expert type";
                return false;
            }
            const size_t i = lay.expert_index(l, e) * 2;
            types[i] = (uint8_t) (f.gu_type - 180);
            types[i + 1] = (uint8_t) (f.d_type - 180);
        }
        const char* path = strata::kernels::iq_mmq_path(strata::core::Runtime::get().compute());
        if (!strata::gpu::copy(bih3_types_, types.data(), types.size())) {
            err = "moe window: could not copy the R1Q2 expert type table";
            return false;
        }
        std::fprintf(stderr, "xestrata: R1Q2 grouped expert products: %s\n", path ? path : "scalar");
    }
    // The decode's A and U each have a matrix-unit form and a dp4a form; which is faster depends on the device and
    // the window's few rows, not the GPU's name.  Time both once per device (synthetic rows: the values do not change
    // the time) and keep the faster.  LATENT_A_MODE8 / LATENT_U_MMU = 0/1 still force a form.  Falls back to the
    // capability choice if the timing cannot run.
    if (latent_ && lay.native && !lay.fmt.empty()) {
        const int a_env = strata::env_auto("LATENT_A_MODE8");
        const int u_env = strata::env_auto("LATENT_U_MMU");
        if (a_env < 0 || u_env < 0) {
            static strata::core::PerDevice<std::pair<int, bool>> picks;
            auto& pick = picks.get(strata::core::Runtime::get().device(), [&] {
                std::pair<int, bool> best{-1, strata::prefill::mmq::built()};
                const auto& f0 = lay.fmt[0];
                const int64_t ELL = lat_ELL_, GN = (int64_t) shape.n_embd;
                const int64_t n_expert = lay.n_expert;
                // the real decode's row counts: the verify window's token counts × K (not one synthetic cap).
                // Time each form at these caps, a warmup then the median of 3 runs, and sum over the caps so the
                // choice does not flip on a single noisy timing.
                const int64_t cap_max = std::min<int64_t>((int64_t) (T * K), 6 * (int64_t) K);
                std::vector<int64_t> caps;
                for (int64_t c : {(int64_t) K, 2 * (int64_t) K, 4 * (int64_t) K, 6 * (int64_t) K})
                    if (c <= cap_max && (caps.empty() || caps.back() != c)) caps.push_back(c);
                if (caps.empty()) caps.push_back(cap_max);
                auto& q = strata::core::Runtime::get().compute();
                const size_t blob_b = (size_t) lay.blob_bytes(0);
                uint8_t* blob = sycl::malloc_device<uint8_t>(blob_b, q);
                float* out = sycl::malloc_device<float>((size_t) (cap_max * std::max(ELL, GN)), q);
                float* yl = sycl::malloc_device<float>((size_t) (cap_max * ELL), q);
                int32_t* ids = sycl::malloc_device<int32_t>((size_t) cap_max, q);
                unsigned long long* gp = sycl::malloc_device<unsigned long long>(1, q);
                int32_t* gs = sycl::malloc_device<int32_t>(2, q);
                int32_t* gn = sycl::malloc_device<int32_t>(1, q);
                int32_t* dst = sycl::malloc_device<int32_t>((size_t) cap_max, q);
                int32_t* tok = sycl::malloc_device<int32_t>((size_t) cap_max, q);
                if (blob && out && yl && ids && gp && gs && gn && dst && tok) {
                    try {
                        const strata::kernels::NativeExpertLayout L0 = strata::kernels::native_expert_layout(f0.gu_type, f0.d_type, ELL, lat_I_, f0.up_type);
                        q.memset(blob, 0x11, blob_b);
                        q.memset(out, 0, (size_t) (cap_max * std::max(ELL, GN)) * 4);
                        q.memset(yl, 0, (size_t) (cap_max * ELL) * 4);
                        const unsigned long long blob_p = (unsigned long long) blob;
                        q.memcpy(gp, &blob_p, 8);
                        const int32_t one = 1;
                        q.memcpy(gn, &one, 4);
                        q.parallel_for(sycl::range<1>((size_t) cap_max), [=](sycl::id<1> i) {
                            dst[i[0]] = (int32_t) i[0]; tok[i[0]] = (int32_t) i[0];
                            ids[i[0]] = (int32_t) (i[0] % (uint64_t) n_expert);
                        });
                        q.wait_and_throw();
                        auto median_ms = [&](auto run, int64_t cap) {
                            const int32_t start_h[2] = {0, (int32_t) cap};
                            q.memcpy(gs, start_h, 8).wait();
                            run(cap); q.wait_and_throw();   // warmup (JIT / caches)
                            double ts[3];
                            for (int r = 0; r < 3; ++r) {
                                const auto t0 = std::chrono::steady_clock::now();
                                run(cap); q.wait_and_throw();
                                ts[r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                            }
                            std::sort(ts, ts + 3);
                            return ts[1];
                        };
                        if (a_env < 0) {
                            double s1 = 0, s0 = 0;
                            for (int64_t c : caps) {
                                s1 += median_ms([&](int64_t cap) { strata::kernels::native_expert_grouped(L0, gp, gs, gn, dst, tok, 1, cap, lat_xlq_, hit_scratch_, out, nullptr, 1, 1); }, c);
                                s0 += median_ms([&](int64_t cap) { strata::kernels::native_expert_grouped(L0, gp, gs, gn, dst, tok, 1, cap, lat_xlq_, hit_scratch_, out, nullptr, 1, 0); }, c);
                            }
                            best.first = s0 < s1 ? 0 : 1;
                        }
                        // The U form: the synthetic timing picked the slower form on both B70 and RTX (the real
                        // decode U's cost is not the synthetic rows'), so keep the capability choice (mmq::built)
                        // for U; only the A form is timed.  best.second already defaults to mmq::built().
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "xestrata: timing the latent decode forms: %s\n", e.what());
                    }
                }
                for (void* p : {(void*) blob, (void*) out, (void*) yl, (void*) ids, (void*) gp, (void*) gs, (void*) gn, (void*) dst, (void*) tok})
                    if (p != nullptr) sycl::free(p, q);
                return best;
            });
            if (a_env >= 0) lat_a_mode8_ = a_env == 1 ? 1 : 0;
            else lat_a_mode8_ = pick.first;
            if (u_env >= 0) lat_u_mmu_ = u_env == 1;
            else lat_u_mmu_ = pick.second;
            std::fprintf(stderr, "xestrata: latent decode forms: A %s, U %s\n",
                         lat_a_mode8_ == 0 ? "dp4a" : lat_a_mode8_ == 1 ? "mode8" : "default",
                         lat_u_mmu_ ? "mmq" : "dp4a");
        }
    }
    set_plan_slot(0, 1);
    // the plan built on the device (resident_plan): its skip flags and the tier's slot offsets there
    if (tier.cache_base != nullptr) {
        bool ok2 = strata::gpu::alloc_device((void**) &skip_, 64) && strata::gpu::memset(skip_, 0, 64);
        if (ok2 && tier.slot_off != nullptr && tier.n_slots > 0)
            ok2 = strata::gpu::alloc_device((void**) &slot_off_d_, (size_t) tier.n_slots * sizeof(unsigned long long)) &&
                  strata::gpu::copy(slot_off_d_, tier.slot_off, (size_t) tier.n_slots * sizeof(unsigned long long));
        if (!ok2) {
            if (skip_ != nullptr) strata::gpu::free(skip_);
            if (slot_off_d_ != nullptr) strata::gpu::free(slot_off_d_);
            skip_ = nullptr;
            slot_off_d_ = nullptr;
        }
    }
    // XESTRATA_COPY_PRIO: the PCIe share's copies on a stream of high priority (upstream 728097fb6, opt-in there).
    // Auto (the default) is off: the RX 9060 XT's forced A/B (`--pcie-mode dma`, Qwen3.8, 32K) read 37.4 against 38.9
    // tok/s for it, inside the machine's 14% run-to-run spread (2026-11-13), so the window it was measured by does not
    // carry the decision; 1 turns it on.  A window the copy kernel stages (--pcie-mode kernel) has no copies here.
    {
        const strata::core::Pick prio = strata::core::pick_from_env("COPY_PRIO");
        const bool high = prio == strata::core::Pick::On;
        copies_[high ? 1 : 0] = strata::gpu::stream_create(high);
        if (copies_[high ? 1 : 0] == nullptr) { err = "moe window: copy stream create failed"; return false; }
        copy_ = copies_[high ? 1 : 0];
    }
    strata::gpu::Stream probe = strata::gpu::stream_create();
    if (!probe) { err = "moe window: stream create failed"; return false; }
    // segments also on the processor's own graphics, where the running kernels see the host's writes through the first
    // Level Zero adapter but wait on them slowly: llm-jp-4.1 Q4_K_M on the UHD 770 decoded 1.7 tok/s waiting, 5.3 in
    // segments (2026-10-19)
    const char* v = strata::env_get("VERIFY_SEGMENTED");
    segmented_ = v != nullptr ? std::strtol(v, nullptr, 10) != 0
                              : core::integrated_gpu(core::Runtime::get().device()) ||
                                    !strata::kernels::doorbell_visible(probe);
    if (sh_.has_helpers) {
        max_rings_ = sh_.max_rings > 0 ? sh_.max_rings : std::max<int>(1, (int) lay.n_layers * 2);
        const size_t bank_bytes =
            (size_t) max_rings_ * (size_t) sh_.max_t * (size_t) sh_.n_embd * sizeof(float);
        bool hok = strata::gpu::alloc_host((void**) &h_helper_tok_, bank_bytes) &&
                   strata::gpu::alloc_device((void**) &d_helper_tok_, bank_bytes) &&
                   strata::gpu::alloc_signal_u32(&h_helper_flag_, &m_helper_flag_) &&
                   strata::gpu::alloc_signal_u32(&h_abort_flag_, &m_abort_flag_);
        if (!hok) {
            strata::gpu::stream_destroy(probe);
            err = "moe window: helper reduction bank allocation failed";
            return false;
        }
        std::memset(h_helper_tok_, 0, bank_bytes);
        strata::gpu::memset(d_helper_tok_, 0, bank_bytes);
        std::atomic_ref<uint32_t>(*h_helper_flag_).store(0u, std::memory_order_seq_cst);
        std::atomic_ref<uint32_t>(*h_abort_flag_).store(0u, std::memory_order_seq_cst);
        helper_copy_ = strata::gpu::stream_create_copy();
        if (helper_copy_ == nullptr) {
            strata::gpu::stream_destroy(probe);
            err = "moe window: helper copy stream create failed";
            return false;
        }
        helper_copy_only_ = strata::gpu::stream_is_copy_only(helper_copy_);
        helper_async_copy_ok_ = false;

        // Warm up required kernels before any blocking wait (avoids CUDA cuModuleLoadDataEx deadlock behind wait)
        // and self-test whether helper_copy_ H2D + signal progresses concurrently while probe waits inside a graph.
        uint32_t *h_done = nullptr, *m_done = nullptr;
        float* d_test_out = nullptr;
        float* h_test_out = nullptr;
        strata::gpu::Graph* g_test = nullptr;
        const bool alloc_ok = strata::gpu::alloc_signal_u32(&h_done, &m_done) &&
                              strata::gpu::alloc_device((void**) &d_test_out, 16 * sizeof(float)) &&
                              strata::gpu::alloc_host((void**) &h_test_out, 16 * sizeof(float));
        if (alloc_ok) {
            try {
                // 1. Pre-warm wait_flag_ge, helper_tok_add_guarded, mapped_flag_store without blocking.
                std::atomic_ref<uint32_t>(*h_helper_flag_).store(1u, std::memory_order_seq_cst);
                std::atomic_ref<uint32_t>(*h_abort_flag_).store(0u, std::memory_order_seq_cst);
                std::atomic_ref<uint32_t>(*h_done).store(0u, std::memory_order_seq_cst);
                strata::gpu::memset(d_test_out, 0, 16 * sizeof(float));
                strata::kernels::wait_flag_ge(m_helper_flag_, 1u, probe);
                strata::kernels::helper_tok_add_guarded(d_test_out, d_helper_tok_, 16, m_abort_flag_, m_helper_flag_,
                                                        probe);
                strata::kernels::mapped_flag_store(m_done, 1u, probe);
                (void) strata::gpu::stream_sync(probe);
                if (!helper_copy_only_) {
                    strata::kernels::mapped_flag_store(m_done, 2u, helper_copy_);
                    (void) strata::gpu::stream_sync(helper_copy_);
                }

                // 2. Capture wait -> guarded add -> done marker on probe for Tests A and B.
                if (!segmented_ && strata::gpu::begin_capture(probe)) {
                    if (!strata::gpu::stream_wait_u32_ge(m_helper_flag_, 1u, probe))
                        strata::kernels::wait_flag_ge(m_helper_flag_, 1u, probe);
                    strata::kernels::helper_tok_add_guarded(d_test_out, d_helper_tok_, 16, m_abort_flag_,
                                                            m_helper_flag_, probe);
                    strata::kernels::mapped_flag_store(m_done, 1u, probe);
                    if (!strata::gpu::end_capture(probe, &g_test)) g_test = nullptr;
                }

                auto wait_done_ms = [&](int ms) -> bool {
                    const auto t0 = Clock::now();
                    while (std::atomic_ref<uint32_t>(*h_done).load(std::memory_order_acquire) != 1u) {
                        if (Clock::now() - t0 > std::chrono::milliseconds(ms)) return false;
                        strata::platform::spin_pause(1024, 16);
                    }
                    return true;
                };

                // Test A: H2D + stream_write_u32 (or mapped_flag_store if non-copy-only) on helper_copy_ while probe waits.
                if (!segmented_ && g_test != nullptr) {
                    std::atomic_ref<uint32_t>(*h_helper_flag_).store(0u, std::memory_order_seq_cst);
                    std::atomic_ref<uint32_t>(*h_abort_flag_).store(0u, std::memory_order_seq_cst);
                    std::atomic_ref<uint32_t>(*h_done).store(0u, std::memory_order_seq_cst);
                    strata::gpu::memset(d_test_out, 0, 16 * sizeof(float));
                    strata::gpu::memset(d_helper_tok_, 0, 16 * sizeof(float));
                    for (int i = 0; i < 16; ++i) h_helper_tok_[i] = 1.25f;
                    if (strata::gpu::graph_launch(g_test, probe)) {
                        (void) strata::gpu::stream_idle(probe);
                        bool sub = strata::gpu::copy_async(d_helper_tok_, h_helper_tok_, 16 * sizeof(float), helper_copy_);
                        if (sub) {
                            bool wrote = strata::gpu::stream_write_u32(m_helper_flag_, 1u, helper_copy_);
                            if (!wrote && !helper_copy_only_) {
                                strata::kernels::mapped_flag_store(m_helper_flag_, 1u, helper_copy_);
                                wrote = true;
                            }
                            sub = wrote;
                        }
                        if (sub && wait_done_ms(50)) {
                            const bool ok_a = strata::gpu::stream_sync(probe) &&
                                              strata::gpu::stream_sync(helper_copy_) &&
                                              strata::gpu::copy(h_test_out, d_test_out, 16 * sizeof(float)) &&
                                              std::fabs(h_test_out[0] - 1.25f) < 1e-4f;
                            helper_async_copy_ok_ = ok_a;
                        } else {
                            // Unblock probe before draining so single-engine contention never deadlocks.
                            std::atomic_ref<uint32_t>(*h_abort_flag_).store(1u, std::memory_order_seq_cst);
                            std::atomic_ref<uint32_t>(*h_helper_flag_).store(UINT32_MAX, std::memory_order_seq_cst);
                            (void) strata::gpu::stream_sync(probe);
                            (void) strata::gpu::stream_sync(helper_copy_);
                        }
                    }
                }

                // Test B: host-synced helper_copy_ + CPU atomic_ref release store while probe waits.
                if (!segmented_ && !helper_async_copy_ok_ && g_test != nullptr) {
                    std::atomic_ref<uint32_t>(*h_helper_flag_).store(0u, std::memory_order_seq_cst);
                    std::atomic_ref<uint32_t>(*h_abort_flag_).store(0u, std::memory_order_seq_cst);
                    std::atomic_ref<uint32_t>(*h_done).store(0u, std::memory_order_seq_cst);
                    strata::gpu::memset(d_test_out, 0, 16 * sizeof(float));
                    strata::gpu::memset(d_helper_tok_, 0, 16 * sizeof(float));
                    for (int i = 0; i < 16; ++i) h_helper_tok_[i] = 2.5f;
                    bool ok_b = false;
                    if (strata::gpu::graph_launch(g_test, probe)) {
                        (void) strata::gpu::stream_idle(probe);
                        if (strata::gpu::copy_async(d_helper_tok_, h_helper_tok_, 16 * sizeof(float), helper_copy_)) {
                            const auto t0 = Clock::now();
                            bool copy_done = false;
                            while (Clock::now() - t0 <= std::chrono::milliseconds(50)) {
                                const auto st = strata::gpu::stream_status(helper_copy_);
                                if (st == strata::gpu::Status::Done) { copy_done = true; break; }
                                if (st == strata::gpu::Status::Failed) break;
                                strata::platform::spin_pause(1024, 16);
                            }
                            if (copy_done) {
                                std::atomic_ref<uint32_t>(*h_helper_flag_).store(1u, std::memory_order_release);
                                if (wait_done_ms(50)) {
                                    ok_b = strata::gpu::stream_sync(probe) &&
                                           strata::gpu::stream_sync(helper_copy_) &&
                                           strata::gpu::copy(h_test_out, d_test_out, 16 * sizeof(float)) &&
                                           std::fabs(h_test_out[0] - 2.5f) < 1e-4f;
                                }
                            }
                        }
                        if (!ok_b) {
                            std::atomic_ref<uint32_t>(*h_abort_flag_).store(1u, std::memory_order_seq_cst);
                            std::atomic_ref<uint32_t>(*h_helper_flag_).store(UINT32_MAX, std::memory_order_seq_cst);
                            (void) strata::gpu::stream_sync(probe);
                            (void) strata::gpu::stream_sync(helper_copy_);
                            if (v == nullptr) segmented_ = true;
                        }
                    }
                }
            } catch (const std::exception&) {
                std::atomic_ref<uint32_t>(*h_abort_flag_).store(1u, std::memory_order_seq_cst);
                std::atomic_ref<uint32_t>(*h_helper_flag_).store(UINT32_MAX, std::memory_order_seq_cst);
                (void) strata::gpu::stream_sync(probe);
                (void) strata::gpu::stream_sync(helper_copy_);
                helper_async_copy_ok_ = false;
                if (v == nullptr) segmented_ = true;
            }
        }
        if (g_test != nullptr) strata::gpu::graph_destroy(g_test);
        if (d_test_out != nullptr) strata::gpu::free(d_test_out);
        if (h_test_out != nullptr) strata::gpu::free(h_test_out);
        strata::gpu::free_signal_u32(h_done);
        std::memset(h_helper_tok_, 0, 16 * sizeof(float));
        strata::gpu::memset(d_helper_tok_, 0, 16 * sizeof(float));
        std::atomic_ref<uint32_t>(*h_helper_flag_).store(0u, std::memory_order_seq_cst);
        std::atomic_ref<uint32_t>(*h_abort_flag_).store(0u, std::memory_order_seq_cst);
        std::fprintf(stderr, "xestrata: moe window helper sync: %s (%d banks, %.1f MiB)\n",
                     segmented_ ? "segmented"
                                : (helper_async_copy_ok_ ? "async-copy-signal" : "host-synced-copy"),
                     max_rings_, (double) bank_bytes / 1048576.0);
    }
    strata::gpu::stream_destroy(probe);
    if (!strata::gpu::event_create(&ev_wait_)) { err = "moe window: event create failed"; return false; }
    return true;
}

void MoeWindow::set_plan_slot(int grp, int groups) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t ptr_off = plan_ptr_off(cap);
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = reinterpret_cast<unsigned long long*>(base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.dst2 = reinterpret_cast<unsigned long long*>(base + plan_dst2_off(cap));
    const int64_t per = groups == 2 ? staging_blobs_ / 2 : staging_blobs_;   // a split window's groups halve staging
    sink_.staging = (unsigned long long) (staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob);
    sink_.staging_cap = per;
}

// Flag B only rises: a host function of an earlier ring may run after a later ring already raised it directly.
void MoeWindow::raise_flag(uint32_t* flag, uint32_t value) {
    uint32_t cur = __atomic_load_n(flag, __ATOMIC_SEQ_CST);
    while (cur < value && !__atomic_compare_exchange_n(flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
}

// Flag B for ring `want`, behind every copy queued on the copy stream (upstream #5096, @AlanJager).  The counter only
// rises and the graph waits for "flag B >= ring", so raising it on the spot for a ring with nothing to copy releases an
// earlier ring's (or the other token group's) uploads that have not landed: the graph then reads half-written staging.
void MoeWindow::raise_flag_b_ordered(uint32_t want) {
    if (!copy_used_ || copy_ == nullptr) {   // nothing queued: nothing to wait for
        raise_flag(h_flagB_, want);
        return;
    }
    // in stream order behind the copies, as fetch_dma raises it: once the stream holds copies every raise goes
    // through it, so the stores land in ring order and flag B only rises
    try {
        if (!strata::gpu::stream_write_u32(m_flagB_, want, copy_))
            strata::kernels::mapped_flag_store(m_flagB_, want, copy_);
    } catch (const std::exception& e) {
        // The flag was not raised: the consumers must not be released to staging that is still being written.
        std::fprintf(stderr, "xestrata DMA: ordered flag B completion failed: %s\n", e.what());
        std::fflush(stderr);
        std::abort();
    }
}

// The PCIe share by DMA: the copy engine moves the blobs while the CPU computes its share and the GPU its VRAM
// experts; a kernel behind them raises flag B when they have landed (the graph waits for it before the PCIe groups).
void MoeWindow::fetch_dma(void* ctx, const uint8_t* const* src, int n, const size_t* bytes, size_t stride) {
    MoeWindow* w = (MoeWindow*) ctx;
    const uint32_t want = w->cur_ring_;
    if (n <= 0) { w->raise_flag_b_ordered(want); return; }   // an empty plan stays behind the copies already queued
    uint8_t* stage = (uint8_t*) w->sink_.staging;   // this group's half in a split window
    for (int i = 0; i < n; ++i) strata::gpu::copy_async(stage + (size_t) i * stride, src[i], bytes[i], w->copy_);
    w->copy_used_ = true;
    // flag B in stream order behind the copies: hardware stream write op where usable, else a 1-thread store kernel
    // (a host function there cost the RTX 4070's SYCL ~0.2 ms of the pool's time a layer, 2026-11-15)
    if (!strata::gpu::stream_write_u32(w->m_flagB_, want, w->copy_))
        strata::kernels::mapped_flag_store(w->m_flagB_, want, w->copy_);
}

void MoeWindow::publish_plan(void* ctx) {
    MoeWindow* w = (MoeWindow*) ctx;
    _mm_sfence();
    *(volatile uint32_t*) w->h_flagA_ = w->cur_ring_;
}

// ---------------------------------------------------------------- recorded

void MoeWindow::doorbell(int tb, int n, const float* x, const int32_t* ids, const float* w, strata::gpu::Stream cs) {
    const int64_t N = sh_.n_embd, K = sh_.k;
    strata::kernels::doorbell_publish(x, ids, w, (int64_t) n * N, (int64_t) n * K, m_x_ + (size_t) tb * N,
                                      m_ids_ + (size_t) tb * K, m_w_ + (size_t) tb * K, m_seq_, cs);
}

bool MoeWindow::route_publish(int tb, int n, const float* logits, int32_t* ids, float* w, const float* x,
                              strata::gpu::Stream cs) {
    static const bool on = [] {   // STRATA_ROUTER_PUBLISH=0: the router and the doorbell apart
        const char* v = strata::env_get("ROUTER_PUBLISH");
        return v == nullptr || *v != '0';
    }();
    if (!on) return false;
    const int64_t N = sh_.n_embd, K = sh_.k;
    return strata::kernels::router_publish(logits, ids, w, n, (int) sh_.n_expert, (int) K, x, (int64_t) n * N,
                                           m_x_ + (size_t) tb * N, m_ids_ + (size_t) tb * K, m_w_ + (size_t) tb * K,
                                           m_seq_, cs);
}

void MoeWindow::expert_input(int tb, int n, const float* x, strata::gpu::Stream cs, bool q8_ready, bool direct_bf16) {
    using namespace strata::kernels;
    const int64_t N = sh_.n_embd;
    if (bf16_) {
        // BF16 experts read FP32 rows directly in native_expert_grouped_bf16; never quantize to Q8_1/Q8_0.
        if (direct_bf16 && tb == 0) {
            bf16_x_direct_ = x;
            return;
        }
        bf16_x_direct_ = nullptr;
        copy_from_mapped(nat_xf_ + (size_t) tb * N, x, (int64_t) n * N, cs);
        return;
    }
    if (cpu::expert_layout().native) {
        if (!q8_ready) quantize_q8_1(x, nat_xq(tb), N, n, Q81Rule::Canon, cs);
    } else {
        quantize_q8_0_scaled(x, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N,
                             cs);
    }
}

void MoeWindow::publish(int tb, int n, const float* x, const int32_t* ids, const float* w, strata::gpu::Stream cs) {
    doorbell(tb, n, x, ids, w, cs);
    expert_input(tb, n, x, cs);
}

const uint8_t* MoeWindow::lat_d_at(int64_t layer, size_t d_bytes) const {
    if (lat_ring_ != nullptr) return lat_sh_.streamed(layer) ? lat_slot(layer) : lat_sh_.res_d(layer);
    return lat_d_ + (size_t) (layer - lat_layer0_) * d_bytes;
}

const uint8_t* MoeWindow::lat_u_at(int64_t layer, size_t u_bytes) const {
    if (lat_ring_ != nullptr) return lat_sh_.streamed(layer) ? lat_slot(layer) + lat_sh_.d_bytes : lat_sh_.res_u(layer);
    return lat_u_ + (size_t) (layer - lat_layer0_) * u_bytes;
}

// A streamed layer's D/U is copied by a kernel in the window's own queue, the PCIe share's (fetch_blobs), while the
// GPU would otherwise wait for the CPU: in pieces, one at each layer from the streamed layer before it (or the
// window's first layer) up to the layer before it, right before that layer's wait for the pool's rows, which the pool
// has been computing since the layer's D doorbell.  The ring holds two layers: the next streamed layer's slot held
// the one before the last, whose U is done by then.  No branch in the graph: HIP launches a graph with branches a node
// at a time from the host, and a window whose copies ran on a branch hung there behind its first wait for the CPU,
// which the host serves only after the launch (RX 9060 XT, 2026-11-16: ManagedBuffer::Acquire).  A layer whose pieces
// did not all land (the window's first layer streamed) is copied whole at its D stage.
bool MoeWindow::lat_stream_init(std::string& err) {
    const LatentShared& sh = lat_sh_;
    const uint64_t L = sh.d_bytes + sh.u_bytes;
    if (sh.ring != 2 || L % 16 != 0) {
        err = "moe window: the streamed D/U layers take a ring of 2 and 16-byte layers";
        return false;
    }
    const int64_t l_end = sh.layer0 + (int64_t) sh.at.size();
    const int64_t lb = std::max(win_lb_, sh.layer0), le = std::min(win_le_, l_end);
    win_lb_ = lb;
    std::vector<unsigned long long> src;
    for (int64_t l = sh.layer0; l < l_end; ++l)
        if (sh.streamed(l)) src.push_back((unsigned long long) (uintptr_t) sh.host_du(l));
    lat_nstr_ = (int64_t) src.size();
    lat_chunk_.assign((size_t) std::max<int64_t>(le - lb, 0), LatChunk{});
    int64_t from = lb;   // the first layer a piece of the next streamed layer may land at
    for (int64_t n = lb; n < le; ++n) {
        if (!sh.streamed(n)) continue;
        const int64_t m = n - from;
        for (int64_t c = 0; c < m; ++c) {
            LatChunk& k = lat_chunk_[(size_t) (from + c - lb)];
            k.layer = n;
            k.off = (uint64_t) c * L / (uint64_t) m / 16 * 16;
            k.bytes = (c + 1 == m ? L : (uint64_t) (c + 1) * L / (uint64_t) m / 16 * 16) - k.off;
        }
        from = n;
    }
    for (const LatChunk& k : lat_chunk_)
        src.push_back(k.layer < 0 ? 0ull : (unsigned long long) (uintptr_t) (sh.host_du(k.layer) + k.off));
    const int32_t one = 1;
    if (!strata::gpu::alloc_device((void**) &lat_ring_, (size_t) (2 * L)) ||
        !strata::gpu::alloc_device((void**) &lat_src_, src.size() * sizeof(unsigned long long)) ||
        !strata::gpu::alloc_device((void**) &lat_one_, sizeof one) ||
        !strata::gpu::copy(lat_src_, src.data(), src.size() * sizeof(unsigned long long)) ||
        !strata::gpu::copy(lat_one_, &one, sizeof one)) {
        err = "moe window: the streamed D/U layers' ring (" + std::to_string((2 * L) >> 20) + " MiB): " +
              strata::gpu::last_error();
        return false;
    }
    return true;
}

void MoeWindow::lat_stream_in(int64_t layer, strata::gpu::Stream cs) {
    if (lat_ring_ == nullptr) return;
    // a capture starts with an empty ring (a layer not past the last one: another capture)
    if (layer == win_lb_ || layer <= lat_last_) {
        lat_slot_layer_[0] = lat_slot_layer_[1] = -1;
        lat_slot_end_[0] = lat_slot_end_[1] = 0;
    }
    lat_last_ = layer;
    if (!lat_sh_.streamed(layer)) return;
    const int s = (int) (lat_sh_.stream_index(layer) % 2);
    const uint64_t L = lat_sh_.d_bytes + lat_sh_.u_bytes;
    if (lat_slot_layer_[s] == layer && lat_slot_end_[s] == L) return;
    lat_slot_layer_[s] = layer;
    lat_slot_end_[s] = L;
    strata::kernels::fetch_blobs(lat_src_ + lat_sh_.stream_index(layer), lat_one_, lat_slot(layer), (int64_t) L, 1, cs);
}

void MoeWindow::lat_stream_ahead(int64_t layer, strata::gpu::Stream cs) {
    if (lat_ring_ == nullptr || layer < win_lb_ || layer - win_lb_ >= (int64_t) lat_chunk_.size()) return;
    const LatChunk& k = lat_chunk_[(size_t) (layer - win_lb_)];
    if (k.layer < 0) return;
    const int s = (int) (lat_sh_.stream_index(k.layer) % 2);
    // the pieces land in order; one out of order (a layer this capture skipped) leaves the rest to the D stage
    if (k.off == 0) { lat_slot_layer_[s] = k.layer; lat_slot_end_[s] = 0; }
    if (lat_slot_layer_[s] != k.layer || lat_slot_end_[s] != k.off) return;
    strata::kernels::fetch_blobs(lat_src_ + lat_nstr_ + (layer - win_lb_), lat_one_, lat_slot(k.layer) + k.off,
                                 (int64_t) k.bytes, 1, cs);
    lat_slot_end_[s] = k.off + k.bytes;
}

bool MoeWindow::latent_d_stage(int64_t layer, int tb, int n, const float* x, strata::gpu::Stream cs,
                               std::string& err) {
    using namespace strata::kernels;
    if (!latent_ || n <= 0) return true;
    try {
        lat_stream_in(layer, cs);
    } catch (const std::exception& e) {
        err = "moe window, latent MoE layer " + std::to_string(layer) + ": the D/U copy: " + e.what();
        return false;
    }
    const int64_t N = sh_.n_embd, ELL = lat_ELL_, G = lat_G_;
    const size_t row_b = lat_fmt_ == 4 ? 18 : 34;
    const size_t d_bytes = (size_t) G * (size_t) ELL * (size_t) (N / 32) * row_b;
    const size_t lq_row = (size_t) (ELL / 32) * 36;
    // the input's q8_1 rows (the same bytes expert_input writes; the window's first group runs this before the
    // router, so the pool's D rows have the router + plan + doorbell stretch of head start)
    quantize_q8_1(x, nat_xq(tb), N, n, Q81Rule::Canon, cs);
    native_mmvq(lat_fmt_ == 4 ? 2 : 8, lat_d_at(layer, d_bytes), nat_xq(tb), lat_xl_ + (size_t) tb * G * ELL,
            (int) N, (int) (G * ELL), n, cs);
    // the Q3_K pack's shared column scales: the D rows take 1/s once, before every consumer reads them
    latent_colscale_rows(lat_xl_ + (size_t) tb * G * ELL, (int64_t) n * G, (int) ELL,
                         latent_colscale_dev((int) layer, (int) ELL), cs);
    quantize_q8_1(lat_xl_ + (size_t) tb * G * ELL, lat_xlq_ + (size_t) tb * G * lq_row, ELL, (int64_t) n * G,
                  Q81Rule::Canon, cs);
    quantize_q8_0(lat_xl_ + (size_t) tb * G * ELL, lat_act0_ + (size_t) tb * G * (ELL / 32) * 34,
                  (int64_t) n * G * ELL, cs);
    // the f32 rows and their Q8_0 image to the pool's mapped memory, then the doorbell (layer + 1)
    latent_publish_d(lat_xl_ + (size_t) tb * G * ELL, lat_act0_ + (size_t) tb * G * (ELL / 32) * 34,
                     (int64_t) n * G, (int) ELL, m_latxl_ + (size_t) tb * G * ELL,
                     m_latact0_ + (size_t) tb * G * (ELL / 32) * 34, m_xlseq_, (uint32_t) (layer + 1), cs);
    return true;
}

void MoeWindow::resident_plan(const int32_t* res_layer, int grp, int n, const int32_t* ids, uint32_t ring,
                              strata::gpu::Stream cs) {
    strata::kernels::resident_plan(ids, n * (int) sh_.k, (int) sh_.k, res_layer, (int) sh_.n_expert, tier_.cache_base,
                                   slot_off_d_, (long long) tier_.blob, plan_dev(grp), (long long) sh_.max_t * sh_.k,
                                   skip_ + grp, ring, cs);
}

void MoeWindow::resident_plan_top10(const int32_t* res_layer, int grp, int tb, int n, const float* logits, int32_t* ids,
                                    float* w, uint32_t ring, strata::gpu::Stream cs, const float* q_x) {
    strata::kernels::resident_plan_top10(logits, ids, w, n, res_layer, (int) sh_.n_expert, tier_.cache_base,
                                         slot_off_d_, (long long) tier_.blob, plan_dev(grp),
                                         (long long) sh_.max_t * sh_.k, skip_ + grp, ring, cs, q_x, n, sh_.n_embd,
                                         q_x != nullptr ? nat_xq(tb) : nullptr);
}

bool MoeWindow::experts(int64_t layer, uint32_t ring, int grp, int groups, int tb, int n, strata::gpu::Stream cs,
                        std::string& err, const MoeExpertsMode& mode) {
    using namespace strata::kernels;
    const auto& lay = cpu::expert_layout();
    if (layer < 0 || layer >= lay.n_layers) { err = "moe window: the MoE layer is out of range"; return false; }
    cur_rec_ring_ = ring;
    if (sh_.has_helpers && !mode.resident && (ring == 0 || ring > (uint32_t) max_rings_)) {
        err = "moe window: helper ring " + std::to_string(ring) + " exceeds max_rings " + std::to_string(max_rings_);
        return false;
    }
    const int64_t N = sh_.n_embd, K = sh_.k;
    const int64_t cap = (int64_t) n * K, capx = (int64_t) sh_.max_t * K;
    const auto stamp = [&](int i) { if (mode.stamp) mode.stamp(i); };
    const auto wait_flag = [](const uint32_t* flag, uint32_t want, strata::gpu::Stream on) {
        if (!strata::gpu::stream_wait_u32_ge(flag, want, on))
            wait_flag_ge(flag, want, on);
    };
    int32_t* pl = plan_dev(grp);
    uint32_t* skip = skip_ != nullptr ? skip_ + grp : nullptr;
    const bool dp = mode.device_plan && skip != nullptr;
    if (mode.resident) {
        // the plan resident_plan built
    } else if (segmented_) {   // the host launched this segment after the plan was published
        if (dp) copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip, ring, cs);
        else copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
    } else if (dp) {           // skipped when the device planned this group (all its experts resident)
        wait_flag_ge_or(m_flagA_, ring, skip, cs);
        copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip, ring, cs);
    } else {
        wait_flag(m_flagA_, ring, cs);   // the pool published this group's GPU plan
        copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
    }
    stamp(19);
    const int32_t* p_counts = pl;
    const int32_t* p_start = pl + 4;
    const int32_t* p_dst = p_start + capx + 1;
    const int32_t* p_tok = p_dst + capx;
    const int64_t ptr_off = plan_ptr_off(capx);
    const auto* p_ptr = reinterpret_cast<const unsigned long long*>(pl + ptr_off);
    const unsigned long long* p_ptr2 = p_ptr + capx;
    const int32_t* p_start2 = pl + ptr_off + 4 * capx;
    const auto* p_dst2 = reinterpret_cast<const unsigned long long*>(pl + plan_dst2_off(capx));
    float* parts = parts_ + (size_t) tb * K * N;
    float* hit_out = hit_out_ + (size_t) tb * K * N;
    const float* ymiss = m_ymiss_ + (size_t) tb * K * N;
    const auto* fp = lay.native ? &lay.fmt[(size_t) layer] : nullptr;
    if (lay.mixed() && fp == nullptr) { err = "moe window: mixed experts require a native layout"; return false; }
    if (fp != nullptr && fp->had_d && mode.had_signs == nullptr) {
        err = "moe window: a Hadamard-folded expert layer without its signs";
        return false;
    }
    // the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.  grid_groups: the VRAM call
    // a row per possible group, the PCIe call kPcieGroupRows (it rarely has any group, and its rows stride over them)
    auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t grid_groups) {
        if (fp != nullptr) {   // the layer's GGUF formats
            const auto& f = *fp;
            if (lay.mixed()) {
                Bih3R1q2Layer L;
                L.n_embd = (int) f.n_embd; L.n_ff = (int) f.n_ff; L.n_expert = (int) lay.n_expert;
                L.k_pairs = bih3_types_ + (size_t) layer * (size_t) lay.n_expert * 2;
                L.route_ids = m_ids_ + (size_t) tb * K;
                L.had_block = f.had_d ? f.had_block : 0; L.d_signs = mode.had_signs;
                std::memcpy(L.p2, f.p2, sizeof L.p2);
                bih3_r1q2_grouped(L, gp, gs, gn, p_dst, p_tok, grid_groups, cap, nat_xq(tb), bih3_scratch_, hit_out, cs);
                return;
            }
            NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type, f.has_gate);
            L.act = f.act;
            L.situ_beta = f.situ_beta;
            L.situ_linear_beta = f.situ_linear_beta;
            if (f.gu_type == 30) {
                const float* xf = (tb == 0 && bf16_x_direct_ != nullptr) ? bf16_x_direct_ : (nat_xf_ + (size_t) tb * N);
                native_expert_grouped_bf16(L, gp, gs, gn, p_dst, p_tok, cap, cap, xf,
                                           hit_scratch_, hit_out, cs, grid_groups);
                return;
            }
            if (f.had_d) { L.had_block = f.had_block; L.d_signs = mode.had_signs; }   // APR: h is rotated in there
            native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap, nat_xq(tb), hit_scratch_, hit_out, cs,
                                  grid_groups);
        } else {
            moe_grouped_s2_window(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                                  hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, hit_out, cs, n, (int) N,
                                  (int) max_ff_);   // (<= n a group)
        }
    };
    // the PCIe share: its flag, and in the kernel mode the copy into staging
    auto pcie_share = [&](strata::gpu::Stream on) {
        if (segmented_) {}                                  // landed before the host launched this segment
        else if (dp) wait_flag_ge_or(m_flagB_, ring, skip, on);
        else wait_flag(m_flagB_, ring, on);                 // the PCIe share is in staging (DMA) or mapped
        if (sink_.pcie_mode == 2) {                         // stage it with a copy kernel, then point at staging
            const int64_t per = groups == 2 ? staging_blobs_ / 2 : staging_blobs_;
            uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
            const int64_t stride = (int64_t) (lay.mixed() ? lay.max_blob : lay.blob_bytes(layer));
            if (lay.mixed()) {
                const auto& f = lay.format(layer, 0);
                fetch_r1q2_blobs(p_ptr2, p_counts + 2, stage, stride, (int) per, p_start2, p_dst,
                                  m_ids_ + (size_t) tb * K,
                                  bih3_types_ + (size_t) layer * (size_t) lay.n_expert * 2,
                                  (int) f.n_embd, (int) f.n_ff, on);
            } else {
                fetch_blobs(p_ptr2, p_counts + 2, stage, stride, (int) per, on, p_dst2);
            }
            rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, stride, on, p_dst2);
        }
    };
    // ---- the latent MoE: A reads the D stage's q8_1 rows (row = token*G + label), U projects each route back
    // to the shell's width.  The window's resident / device-plan graphs are off for a latent pack (verify forces
    // the host plan), so the ids the plan rewrite reads are the doorbell's mapped ones.  A latent pack is native, so the
    // layer has its formats (fp).
    if (latent_ && fp != nullptr) {
        const int64_t ELL = lat_ELL_, G = lat_G_;
        const size_t row_b = lat_fmt_ == 4 ? 18 : 34;
        const size_t u_bytes = (size_t) G * (size_t) N * (size_t) (ELL / 32) * row_b;
        const size_t lq_row = (size_t) (ELL / 32) * 36;
        const auto& f = *fp;
        const int32_t* labels = lat_labels_dev_ + (size_t) layer * (size_t) lay.n_expert;
        const int32_t* ids = m_ids_ + (size_t) tb * K;
        uint8_t* xlq = lat_xlq_ + (size_t) tb * G * lq_row;
        uint8_t* ylq = lat_ylq_ + (size_t) tb * K * lq_row;
        float* yl = hit_out;   // A's output: cap rows of ELL (the buffer is N >= ELL wide)
        // the plan's activation rows: token*G + the expert's group label
        latent_plan_rows(const_cast<int32_t*>(p_tok), p_dst, p_counts, ids, labels, lay.n_expert, tb, (int) G, (int) K,
                         cs);
        const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, ELL, lat_I_, f.up_type);
        auto grouped_lat = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t grid) {
            native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap, xlq, hit_scratch_, yl, cs, grid, lat_a_mode8_);
        };
        try {
            const bool fb = mode.fetch_side != nullptr && !mode.resident;
            if (fb) {
                if (!strata::gpu::stream_fork(cs, mode.fetch_side)) {
                    err = std::string("moe window fetch branch: ") + strata::gpu::last_error();
                    return false;
                }
                pcie_share(mode.fetch_side);
            }
            grouped_lat(p_ptr, p_start, p_counts, cap);
            stamp(20);
            if (!mode.resident) {
                if (fb) {
                    if (!strata::gpu::stream_join(cs, mode.fetch_side)) {
                        err = std::string("moe window fetch branch: ") + strata::gpu::last_error();
                        return false;
                    }
                } else {
                    pcie_share(cs);
                }
                stamp(21);
                grouped_lat(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows);
            }
            stamp(22);
            // the A outputs' image, then U for the GPU's rows (hit_out, now H wide)
            if (lat_u_mmu_) {
                // the G groups as iq_mmq experts: bucket the routes by label on the device, so a captured verify
                // window replays with the doorbell's fresh ids (a host bucketing would bake the capture's).  The
                // product's ids map the group-order rows back to route order, so hit_out stays in the order the
                // combine adds.
                latent_u_bucket(ids, labels, lay.n_expert, cap, (int) G, lat_u_mmq_ids_, lat_u_mmq_bounds_, cs);
                // the U's ggml type: the latent fmt codes Q4_0 as 4, but ggml's Q4_0 is 2 (Q8_0 is 8)
                const int du_t = lat_fmt_ == 4 ? 2 : 8;
                strata::prefill::mmq::quantize(yl, lat_u_mmq_ids_, lat_u_mmq_ylq_, du_t, ELL, ELL, cap, cs);
                strata::prefill::mmq::Product up;
                up.w = lat_u_at(layer, u_bytes); up.type = du_t; up.w_rows = N; up.w_cols = ELL;
                up.expert_bytes = strata::prefill::mmq::matrix_bytes(du_t, N, ELL); up.n = (int) G;
                up.xq = lat_u_mmq_ylq_; up.bounds = lat_u_mmq_bounds_; up.ids = lat_u_mmq_ids_;
                // cap, not the largest group: the captured launch's row shape is fixed, the bounds count the rows
                up.total_rows = cap; up.max_rows = cap; up.rows = cap; up.dst = hit_out; up.ld_dst = N;
                lat_mmq_ctx_->run(up, cs);
            } else {
                quantize_q8_1(yl, ylq, ELL, cap, Q81Rule::Canon, cs);
                latent_u_grouped(lat_u_at(layer, u_bytes), ylq, ids, labels, lay.n_expert, cap, (int) ELL, (int) N,
                                 hit_out, cs, lat_fmt_);
            }
            // a piece of the next streamed D/U layer lands while the GPU would wait for the pool (lat_stream_init)
            if (grp == 0) lat_stream_ahead(layer, cs);
            if (mode.resident || dp) {   // no CPU share: its rows are zeros
                copy_or_zero_from_mapped(parts, ymiss, (long long) n * K * N, skip, ring, cs);
            } else if (lat_u_gpu_) {
                // the pool's q8_1 rows of h are in the mapped buffer (its U on the GPU, into parts; the GPU's own
                // rows zeroed there, the hit path adds their U product)
                if (!segmented_) wait_flag(m_flag_, ring, cs);
                stamp(23);
                // ylq (this group's rows) holds the pool's rows on the device: the GPU's U above read it before,
                // in stream order
                latent_u_matvec(lat_u_at(layer, u_bytes), reinterpret_cast<const uint8_t*>(ymiss), ylq,
                                ids, labels, p_dst, p_counts + 1, lay.n_expert, cap, (int) ELL, (int) N, parts, cs, lat_fmt_);
            } else {
                if (!segmented_) wait_flag(m_flag_, ring, cs);   // the CPU's H-wide contributions
                stamp(23);
                if (mode.rows_only)
                    copy_rows_from_mapped(parts, ymiss, (int64_t) n * K, N, p_dst, p_counts + 1, cs, p_counts + 3);
                else
                    copy_from_mapped(parts, ymiss, (int64_t) n * K * N, cs);
            }
        } catch (const std::exception& e) {
            err = "moe window, latent MoE layer " + std::to_string(layer) + ": " + e.what();
            return false;
        }
        return true;
    }
    try {
        // on a side branch beside the VRAM hits: the fetch waits on the link, the hits on the GPU (the fetch kernel
        // leaves the hits their work-groups)
        const bool fb = mode.fetch_side != nullptr && !mode.resident;
        if (fb) {
            if (!strata::gpu::stream_fork(cs, mode.fetch_side)) {
                err = std::string("moe window fetch branch: ") + strata::gpu::last_error();
                return false;
            }
            pcie_share(mode.fetch_side);
        }
        grouped(p_ptr, p_start, p_counts, cap);
        stamp(20);
        if (mode.resident) {   // no PCIe share and no CPU share: the CPU's rows are zeros (skipped when combine reads hit_out directly)
            if (!mode.direct_combine) copy_or_zero_from_mapped(parts, ymiss, (long long) n * K * N, skip, ring, cs);
            return true;
        }
        if (fb) {
            if (!strata::gpu::stream_join(cs, mode.fetch_side)) {
                err = std::string("moe window fetch branch: ") + strata::gpu::last_error();
                return false;
            }
        } else {
            pcie_share(cs);
        }
        stamp(21);
        grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows);
        stamp(22);
        if (dp) {   // no CPU share when the device planned the group: its rows are zeros
            if (!segmented_) wait_flag_ge_or(m_flag_, ring, skip, cs);
            copy_or_zero_from_mapped(parts, ymiss, (long long) n * K * N, skip, ring, cs);
        } else {
            if (!segmented_) wait_flag(m_flag_, ring, cs);   // the CPU's share is in the mapped rows
            stamp(23);
            if (mode.rows_only)   // only the CPU rows cross PCIe (p_dst[0, counts[1]+counts[3]) = GPU + helper-reduced)
                copy_rows_from_mapped(parts, ymiss, (int64_t) n * K, N, p_dst, p_counts + 1, cs, p_counts + 3);
            else
                copy_from_mapped(parts, ymiss, (int64_t) n * K * N, cs);
        }
    } catch (const std::exception& e) {
        err = "moe window, MoE layer " + std::to_string(layer) + ": " + e.what();
        return false;
    }
    return true;
}

void MoeWindow::add_hits(int grp, int tb, int n, strata::gpu::Stream cs) {
    const int64_t N = sh_.n_embd, K = sh_.k, capx = (int64_t) sh_.max_t * K;
    const int32_t* pl = plan_dev(grp);
    const int32_t* p_dst = pl + 4 + capx + 1;
    strata::kernels::moe_hit_add(parts(tb), hit_out(tb), p_dst, pl + 1, (int64_t) n * K, N, cs);
}

void MoeWindow::combine(int grp, int tb, int n, const float* w, const float* shared, float* out,
                        const float* shared_gate, strata::gpu::Stream cs, bool resident, bool add_out) {
    using namespace strata::kernels;
    const int64_t N = sh_.n_embd, K = sh_.k, capx = (int64_t) sh_.max_t * K;
    if (resident && !latent_) {
        native_moe_combine_multi(hit_out(tb), w, shared, out, N, K, n, cs, shared_gate, nullptr, add_out);
        return;
    }
    const int32_t* pl = plan_dev(grp);
    const int32_t* p_dst = pl + 4 + capx + 1;
    if (native_moe_fuse_hits()) {   // the hit rows added inside the combine (the same bits, a launch fewer)
        native_moe_combine_multi_hits(parts(tb), hit_out(tb), p_dst, pl + 1, w, shared, out, N, K, n, cs, shared_gate);
    } else {
        moe_hit_add(parts(tb), hit_out(tb), p_dst, pl + 1, (int64_t) n * K, N, cs);
        native_moe_combine_multi(parts(tb), w, shared, out, N, K, n, cs, shared_gate);
    }
    if (sh_.has_helpers && !resident && cur_rec_ring_ > 0 && cur_rec_ring_ <= (uint32_t) max_rings_) {
        if (!segmented_) {
            if (!strata::gpu::stream_wait_u32_ge(m_helper_flag_, cur_rec_ring_, cs))
                wait_flag_ge(m_helper_flag_, cur_rec_ring_, cs);
        }
        helper_tok_add_guarded(out, helper_tok_dev(cur_rec_ring_, tb), (int64_t) n * N, m_abort_flag_, m_helper_flag_,
                               cs);
    }
}

bool MoeWindow::wait_and_add_helper_tok(uint32_t ring, int tb, int n, float* out, strata::gpu::Stream cs,
                                        std::string& err) {
    if (!sh_.has_helpers || n <= 0) return true;
    if (ring == 0 || ring > (uint32_t) max_rings_) {
        err = "moe window: helper ring out of range";
        return false;
    }
    try {
        if (!segmented_) {
            if (!strata::gpu::stream_wait_u32_ge(m_helper_flag_, ring, cs))
                strata::kernels::wait_flag_ge(m_helper_flag_, ring, cs);
        }
        strata::kernels::helper_tok_add_guarded(out, helper_tok_dev(ring, tb), (int64_t) n * sh_.n_embd,
                                                m_abort_flag_, m_helper_flag_, cs);
    } catch (const std::exception& e) {
        err = std::string("moe window helper add: ") + e.what();
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- the host

void MoeWindow::reset() {
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    if (h_helper_flag_ != nullptr) std::atomic_ref<uint32_t>(*h_helper_flag_).store(0u, std::memory_order_seq_cst);
    if (h_abort_flag_ != nullptr) std::atomic_ref<uint32_t>(*h_abort_flag_).store(0u, std::memory_order_seq_cst);
    wait_marked_ = false;
    released_.store(false, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void MoeWindow::signal_served(uint32_t value) {
    if (h_flag_ != nullptr) raise_flag(h_flag_, value);
}

bool MoeWindow::ensure_batch_scratch(int batch_t, std::string& err, bool* reallocated) {
    if (reallocated != nullptr) *reallocated = false;
    if (!dyn_scratch_) return true;
    const int want_t = std::clamp(batch_t, 1, sh_.max_t);
    if (hit_scratch_dyn_.batch_cap() >= want_t && (!mixed_ || bih3_scratch_dyn_.batch_cap() >= want_t)) return true;
    const int64_t entries = static_cast<int64_t>(want_t) * sh_.k;
    const size_t hit_bytes = std::max<size_t>(
        static_cast<size_t>(strata::kernels::moe_hit_grouped_scratch_bytes(entries, sh_.n_embd, max_ff_)),
        strata::kernels::native_expert_scratch_bytes(entries, max_ff_));
    bool moved_hit = false;
    if (!hit_scratch_dyn_.ensure(hit_bytes, err, &moved_hit)) {
        err = "moe window hit scratch: " + err;
        return false;
    }
    hit_scratch_ = hit_scratch_dyn_.data();
    hit_scratch_dyn_.set_batch_cap(want_t);
    bool moved_bih = false;
    if (mixed_) {
        const size_t bih_bytes =
            static_cast<size_t>(strata::kernels::bih3_r1q2_grouped_scratch_bytes(entries, sh_.n_embd, max_ff_));
        if (!bih3_scratch_dyn_.ensure(bih_bytes, err, &moved_bih)) {
            err = "moe window R1Q2 scratch: " + err;
            return false;
        }
        bih3_scratch_ = bih3_scratch_dyn_.data();
        bih3_scratch_dyn_.set_batch_cap(want_t);
    }
    if (reallocated != nullptr) *reallocated = moved_hit || moved_bih;
    return true;
}

bool MoeWindow::mark_done(strata::gpu::Stream cs, std::string& err) {
    if (!strata::gpu::event_record(ev_wait_, cs)) {
        err = std::string("moe window: event record failed: ") + strata::gpu::last_error();
        return false;
    }
    wait_marked_ = true;
    return true;
}

bool MoeWindow::wait_ring(uint32_t want, strata::gpu::Stream cs, const char* who, int64_t layer,
                          std::string& err) const {
    volatile const uint32_t* const seq = h_seq_;
    if (segmented_ && !strata::gpu::stream_sync(cs)) {   // the segment that rings `want` has run
        err = std::string(who) + ": the segment of layer " + std::to_string(layer) + ": " + strata::gpu::last_error();
        return false;
    }
    const Clock::time_point a = Clock::now();
    auto last_flush = a;
    uint32_t spins = 0;
    const uint32_t check_mask = strata::platform::spin_check_mask();
    while (*seq < want) {
        if (released_.load(std::memory_order_acquire)) {
            err = std::string(who) + ": window GPU waits were released at layer " + std::to_string(layer);
            return false;
        }
        strata::platform::spin_wait_u32_lt(seq, want);
        if ((++spins & check_mask) != 0) continue;
        const auto now = Clock::now();
        if (now - last_flush > std::chrono::microseconds(2000)) {
            last_flush = now;
            // Issue #78: ext_oneapi_empty cannot report a banned queue, but the event recorded after the launch
            // carries the device's error.  A caller without a mark keeps the old stream query.
            const strata::gpu::Status st = wait_marked_ ? strata::gpu::event_status(ev_wait_)
                                                        : strata::gpu::stream_status(cs);
            if (st == strata::gpu::Status::Failed) {
                err = std::string(who) + ": layer " + std::to_string(layer) + ": " + strata::gpu::last_error();
                return false;
            }
            if (st == strata::gpu::Status::Done && *seq < want) {
                err = std::string(who) + ": layer " + std::to_string(layer) + " never rang (the graph finished)";
                return false;
            }
        }
        if (now - a > std::chrono::seconds(20)) {
            if (window_redo_on()) const_cast<MoeWindow*>(this)->release_async();
            err = std::string(who) + ": timed out at layer " + std::to_string(layer);
            return false;
        }
    }
    return true;
}

bool MoeWindow::answer(uint32_t want, int grp, int groups, int tb, int n, int64_t layer, MoePoolFn pool, void* user,
                       std::string& err) {
    if (want == 0 || want >= 0x80000000u || (sh_.has_helpers && want > (uint32_t) max_rings_)) {
        err = "moe window: ring " + std::to_string(want) + " out of valid range";
        release_async();
        return false;
    }
    cur_ring_ = want;
    set_plan_slot(grp, groups);
    bool pool_failed = false;
    const char* pool_fail = nullptr;
    sink_.pool_failed = &pool_failed;
    sink_.pool_fail = &pool_fail;
    float* h_bank = nullptr;
    if (sh_.has_helpers) {
        h_bank = helper_tok_host(want, tb);
        std::memset(h_bank, 0, (size_t) n * (size_t) sh_.n_embd * sizeof(float));
        sink_.helper_tok_out = h_bank;
    } else {
        sink_.helper_tok_out = nullptr;
    }
    if (pool != nullptr)
        pool(user, h_x_ + (size_t) tb * sh_.n_embd, h_ids_ + (size_t) tb * sh_.k, h_w_ + (size_t) tb * sh_.k,
             n, sh_.k, h_ymiss_ + (size_t) tb * sh_.k * sh_.n_embd, tb, layer);
    sink_.helper_tok_out = nullptr;
    sink_.pool_failed = nullptr;
    sink_.pool_fail = nullptr;
    if (pool_failed) {
        err = pool_fail != nullptr ? std::string(pool_fail)
                                   : ("moe window: expert pool failed at layer " + std::to_string(layer));
        release_async();
        return false;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    if (*(volatile uint32_t*) h_flagA_ != want) {   // the pool did not publish a plan: an empty one
        sink_.counts[0] = 0;
        sink_.counts[1] = 0;
        sink_.counts[2] = 0;
        sink_.counts[3] = 0;
        sink_.start[0] = 0;
        sink_.start2[0] = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile uint32_t*) h_flagA_ = want;
        raise_flag_b_ordered(want);   // behind any copy still queued from an earlier ring
    }
    if (sh_.has_helpers) {
        const size_t bytes = (size_t) n * (size_t) sh_.n_embd * sizeof(float);
        if (!strata::gpu::copy_async(helper_tok_dev(want, tb), h_bank, bytes, helper_copy_, "helper tok H2D",
                                     (int) layer)) {
            err = std::string("moe window: helper tok H2D: ") + strata::gpu::last_error();
            release_async();
            return false;
        }
        helper_copy_used_ = true;
        if (helper_async_copy_ok_) {
            bool signaled = strata::gpu::stream_write_u32(m_helper_flag_, want, helper_copy_);
            if (!signaled && !helper_copy_only_) {
                try {
                    strata::kernels::mapped_flag_store(m_helper_flag_, want, helper_copy_);
                    signaled = true;
                } catch (const std::exception& e) {
                    err = std::string("moe window: helper ready signal: ") + e.what();
                    release_async();
                    return false;
                }
            }
            if (!signaled) {
                err = "moe window: helper ready signal unsupported on copy queue";
                release_async();
                return false;
            }
        } else {
            if (!strata::gpu::stream_sync(helper_copy_)) {
                err = std::string("moe window: helper copy sync: ") + strata::gpu::last_error();
                release_async();
                return false;
            }
            helper_copy_used_ = false;
            std::atomic_ref<uint32_t>(*h_helper_flag_).store(want, std::memory_order_release);
        }
    }
    *(volatile uint32_t*) h_flag_ = want;
    return true;
}

bool MoeWindow::next_segment(uint32_t want, strata::gpu::Graph* next, strata::gpu::Stream cs, const char* who,
                             int64_t layer, std::string& err) {
    const bool synced = strata::gpu::stream_sync(copy_);
    if (synced) copy_used_ = false;   // drained: everything queued on copy_ has landed
    if (!synced || *(volatile uint32_t*) h_flagB_ < want) {
        err = std::string(who) + ": the PCIe share of layer " + std::to_string(layer) + " did not land";
        return false;
    }
    if (sh_.has_helpers) {
        if (helper_copy_ != nullptr && !strata::gpu::stream_sync(helper_copy_)) {
            err = std::string(who) + ": helper copy of layer " + std::to_string(layer) + ": " +
                  strata::gpu::last_error();
            return false;
        }
        helper_copy_used_ = false;
        const uint32_t ab = std::atomic_ref<uint32_t>(*h_abort_flag_).load(std::memory_order_acquire);
        const uint32_t hf = std::atomic_ref<uint32_t>(*h_helper_flag_).load(std::memory_order_acquire);
        if (ab != 0 || hf < want || hf >= 0x80000000u) {
            err = std::string(who) + ": helper results of layer " + std::to_string(layer) + " did not land";
            return false;
        }
    }
    if (next == nullptr || !strata::gpu::graph_launch(next, cs, ev_wait_)) {
        err = std::string(who) + ": launch segment: " + strata::gpu::last_error();
        return false;
    }
    wait_marked_ = true;   // the next ring watches this segment's own completion event (#78)
    return true;
}

void MoeWindow::release_async() noexcept {
    released_.store(true, std::memory_order_release);
    if (h_abort_flag_ != nullptr) {
        // Two-stage abort (v5 §2.3.2): latch abort BEFORE raising helper/window flags to UINT32_MAX so kernels
        // waking from single-address HW waits immediately skip reading incomplete buffers.
        std::atomic_ref<uint32_t>(*h_abort_flag_).store(1u, std::memory_order_seq_cst);
    }
    if (h_plan_ != nullptr) {
        // Zero both groups' plans so released GPU kernels skip all expert groups safely.
        for (int grp = 0; grp < 2; ++grp) {
            int32_t* base = h_plan_ + static_cast<size_t>(grp) * static_cast<size_t>(plan_i32_);
            base[0] = 0;
            base[1] = 0;
            base[2] = 0;
            base[3] = 0;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (h_helper_flag_ != nullptr) raise_flag(h_helper_flag_, UINT32_MAX);
    if (h_flagA_ != nullptr) *(volatile uint32_t*) h_flagA_ = UINT32_MAX;
    if (h_flagB_ != nullptr) raise_flag(h_flagB_, UINT32_MAX);
    if (h_flag_ != nullptr) *(volatile uint32_t*) h_flag_ = UINT32_MAX;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void MoeWindow::release(strata::gpu::Stream cs) {
    release_async();
    strata::gpu::stream_sync(cs);
    strata::gpu::stream_sync(copy_);
    copy_used_ = false;
    if (helper_copy_ != nullptr) {
        strata::gpu::stream_sync(helper_copy_);
        helper_copy_used_ = false;
    }
}

bool MoeWindow::recover_after_release(strata::gpu::Stream cs, std::string& err) {
    release_async();
    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("moe window: after release, compute stream failed: ") + strata::gpu::last_error();
        return false;
    }
    if (copy_ != nullptr && !strata::gpu::stream_sync(copy_)) {
        err = std::string("moe window: after release, copy stream failed: ") + strata::gpu::last_error();
        return false;
    }
    if (helper_copy_ != nullptr && !strata::gpu::stream_sync(helper_copy_)) {
        err = std::string("moe window: after release, helper copy stream failed: ") + strata::gpu::last_error();
        return false;
    }
    copy_used_ = false;
    helper_copy_used_ = false;
    reset();
    return true;
}

bool MoeWindow::sync_copies() {
    const bool ok = strata::gpu::stream_sync(copy_);
    if (ok) copy_used_ = false;
    bool hok = true;
    if (helper_copy_ != nullptr) {
        hok = strata::gpu::stream_sync(helper_copy_);
        if (hok) helper_copy_used_ = false;
    }
    return ok && hok;
}

strata::gpu::Status MoeWindow::copies_status() {
    const auto st = strata::gpu::stream_status(copy_);
    if (st != strata::gpu::Status::Done || helper_copy_ == nullptr) return st;
    return strata::gpu::stream_status(helper_copy_);
}

void MoeWindow::diag(uint32_t& at, uint32_t& rang, uint32_t& served, uint32_t& a, uint32_t& b) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    at = cur_ring_;
    rang = rd(h_seq_);
    served = rd(h_flag_);
    a = rd(h_flagA_);
    b = rd(h_flagB_);
}

bool MoeWindow::serve(int64_t rings, const int64_t* layers, const int* grps, int groups, const int* tbs, const int* ns,
                      MoePoolFn pool, void* user, strata::gpu::Stream cs, std::string& err) {
    // STRATA_WINDOW_TIMES=1 (measuring): the host's time per ring, waiting for it (the GPU's work up to the layer's
    // experts) and answering it (the plan, the CPU's experts and the flags), summed over the run and printed every
    // 64 windows
    static const bool times = strata::env_get("WINDOW_TIMES") != nullptr;
    static double t_wait = 0.0, t_answer = 0.0, t_tail = 0.0;
    static int64_t n_rings = 0, n_windows = 0;
    if (!wait_marked_ && !mark_done(cs, err)) return false;
    double win_wait = 0.0, win_answer = 0.0;
    Clock::time_point last_answer = Clock::now();
    for (int64_t r = 0; r < rings; ++r) {
        const uint32_t want = (uint32_t) (r + 1);
        const Clock::time_point a = Clock::now();
        if (!wait_ring(want, cs, "moe window", layers[r], err)) return false;
        const Clock::time_point rung_at = Clock::now();
        if (!answer(want, grps[r], groups, tbs[r], ns[r], layers[r], pool, user, err)) return false;
        last_answer = Clock::now();
        const double dw = std::chrono::duration<double, std::milli>(rung_at - a).count();
        const double da = std::chrono::duration<double, std::milli>(last_answer - rung_at).count();
        win_wait += dw;
        win_answer += da;
        if (times) {
            t_wait += dw;
            t_answer += da;
            ++n_rings;
        }
        if (segmented_ && !next_segment(want, segs_ != nullptr && (size_t) r + 1 < segs_->size() ? (*segs_)[(size_t) r + 1]
                                                                                                  : nullptr,
                                        cs, "moe window", layers[r], err))
            return false;
    }
    if (!sync_copies()) {   // no host function of this window may raise flag B in the next one
        err = std::string("moe window: the expert copies: ") + strata::gpu::last_error();
        return false;
    }
    last_wait_ms_ = win_wait;
    last_answer_ms_ = win_answer;
    if (times) {
        t_tail += std::chrono::duration<double, std::milli>(Clock::now() - last_answer).count();
        if (++n_windows % 64 == 0)
            std::fprintf(stderr, "moe window times: %lld windows, %lld rings: a ring waited %.3f ms and was answered in "
                                 "%.3f ms; after the last ring %.3f ms a window\n", (long long) n_windows,
                         (long long) n_rings, t_wait / (double) n_rings, t_answer / (double) n_rings,
                         t_tail / (double) n_windows);
    }
    return true;
}

}  // namespace strata::core
