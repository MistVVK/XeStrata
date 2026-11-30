// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/spec/wide_copy.cpp - Wide Copy Pass (32/48/64 width) and GPU startup bitwise auto-calibration.
#include "strata/spec/wide_copy.hpp"

#include "strata/platform/env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

namespace strata::spec {

bool wide_copy_enabled() noexcept {
    static const bool on = [] {
        const int v = strata::env_auto("WIDE_COPY");
        return v < 0 ? true : v != 0;
    }();
    return on;
}

bool wide_calib_enabled() noexcept {
    static const bool on = [] {
        const int v = strata::env_auto("WIDE_CALIB");
        return v < 0 ? true : v != 0;
    }();
    return on;
}

WideCalibResult calibrate_wide_copy(
    int max_t, int64_t max_cells, int32_t vocab_size,
    const std::function<bool(const int32_t* toks, int n, int64_t pos0, int32_t* out, std::string& err)>& run_chunk,
    const std::function<bool(std::string& err)>& reset_fn, std::string& err) {
    WideCalibResult res;
    if (!wide_copy_enabled() || max_t < 2 || max_cells < kWideCopyMaxTokens + 8 || vocab_size < 4) {
        return res;
    }
    if (!wide_calib_enabled()) {
        res.calibrated = true;
        res.max_exact_width = max_t;
        res.width_mask = kWideMask32 | kWideMask48 | kWideMask64;
        res.t_ms = {1.0, 1.85, 2.75, 3.65};
        return res;
    }

    using Clock = std::chrono::steady_clock;
    constexpr int kProbeLen = kWideCopyMaxTokens;
    std::vector<int32_t> probe(kProbeLen);
    // Deterministic valid token IDs within vocabulary (avoids 0/BOS/EOS quirks by starting at 1 and wrapping safely).
    const int32_t span = std::max<int32_t>(1, std::min<int32_t>(vocab_size - 2, 1024));
    uint32_t rng = 0x13579BDFu;
    for (int i = 0; i < kProbeLen; ++i) {
        rng = rng * 1664525u + 1013904223u;
        probe[(size_t) i] = 1 + (int32_t) ((rng >> 8) % (uint32_t) span);
    }

    // 1. Reference pass at width 1 (ground-truth greedy argmax on this device).
    // Feed the model's own greedy outputs back into the probe sequence so calibration tests realistic
    // decode distributions rather than flat high-entropy random-token ties.
    std::vector<int32_t> ref_out(kProbeLen, -1);
    if (!reset_fn(err)) return res;
    for (int i = 0; i < kProbeLen; ++i) {
        if (!run_chunk(&probe[(size_t) i], 1, i, &ref_out[(size_t) i], err)) {
            std::string ign;
            (void) reset_fn(ign);
            return res;
        }
        if (i + 1 < kProbeLen && ref_out[(size_t) i] >= 0 && ref_out[(size_t) i] < vocab_size) {
            probe[(size_t) i + 1] = ref_out[(size_t) i];
        }
    }

    // 2. Check candidate verify sub-window widths for 100% bitwise argmax identity against width 1.
    std::vector<int> cand_widths;
    if (max_t >= 4) cand_widths.push_back(4);
    if (max_t >= 8) cand_widths.push_back(8);
    if (max_t > 8) cand_widths.push_back(max_t);
    std::sort(cand_widths.begin(), cand_widths.end());
    cand_widths.erase(std::unique(cand_widths.begin(), cand_widths.end()), cand_widths.end());

    int best_exact = 1;
    double base_chunk_ms = 0.0;
    std::vector<int32_t> got(kProbeLen, -1);

    for (int w : cand_widths) {
        if (!reset_fn(err)) return res;
        const auto t0 = Clock::now();
        for (int p = 0; p < kProbeLen; p += w) {
            const int n = std::min(w, kProbeLen - p);
            if (!run_chunk(probe.data() + p, n, p, got.data() + p, err)) {
                std::string ign;
                (void) reset_fn(ign);
                return res;
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        int diff = 0;
        for (int i = 0; i < kProbeLen; ++i) diff += (got[(size_t) i] != ref_out[(size_t) i]) ? 1 : 0;
        if (diff == 0) {
            best_exact = w;
            const int chunks = (kProbeLen + w - 1) / w;
            base_chunk_ms = ms / (double) chunks;
        } else {
            res.mismatches += diff;
        }
    }

    res.calibrated = true;
    res.max_exact_width = best_exact;

    // 3. Time wide copy passes (32 / 48 / 64) using the verified exact sub-window width.
    if (best_exact >= 4) {
        const int base_w = best_exact;
        // Second timed run (warmed up) for stable per-width timing on the active GPU.
        auto time_wide = [&](int W, double& out_ms, int& out_diff) -> bool {
            if (!reset_fn(err)) return false;
            const auto t0 = Clock::now();
            for (int p = 0; p < W; p += base_w) {
                const int n = std::min(base_w, W - p);
                if (!run_chunk(probe.data() + p, n, p, got.data() + p, err)) return false;
            }
            out_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            out_diff = 0;
            for (int i = 0; i < W; ++i) out_diff += (got[(size_t) i] != ref_out[(size_t) i]) ? 1 : 0;
            return true;
        };

        double t_base = std::max(0.05, base_chunk_ms);
        double t32 = 0.0, t48 = 0.0, t64 = 0.0;
        int d32 = 0, d48 = 0, d64 = 0;
        if (time_wide(32, t32, d32) && time_wide(48, t48, d48) && time_wide(64, t64, d64)) {
            res.t_ms[0] = t_base;
            res.t_ms[1] = std::max(0.05, t32);
            res.t_ms[2] = std::max(0.05, t48);
            res.t_ms[3] = std::max(0.05, t64);
            res.mismatches += d32 + d48 + d64;
            // Open every wide width that passed 0-mismatch bitwise check on this GPU.
            if (d32 == 0) res.width_mask |= kWideMask32;
            if (d48 == 0) res.width_mask |= kWideMask48;
            if (d64 == 0) res.width_mask |= kWideMask64;
        }
    }

    // Always leave engine state cleanly reset before the first real request.
    if (!reset_fn(err)) return res;

    std::fprintf(stderr,
                 "xestrata wide-copy: calibrated max_exact=%d mask=0x%x mismatches=%d "
                 "(t_base=%.2f t32=%.2f t48=%.2f t64=%.2f ms)\n",
                 res.max_exact_width, res.width_mask, res.mismatches,
                 res.t_ms[0], res.t_ms[1], res.t_ms[2], res.t_ms[3]);
    return res;
}

// ---- WideCopyController ----

WideCopyController::WideCopyController(const WideCalibResult& calib, int base_width) {
    configure(calib, base_width);
}

void WideCopyController::configure(const WideCalibResult& calib, int base_width) {
    enabled_ = wide_copy_enabled() && calib.calibrated && calib.width_mask != 0 && base_width >= 4;
    width_mask_ = enabled_ ? calib.width_mask : 0u;
    base_width_ = std::max(2, base_width);
    if (calib.t_ms[0] > 0.0) t_ms_ = calib.t_ms;
    reset_request();
}

void WideCopyController::reset_request() {
    wide_need_ = 1;
    wide_run_ = 0;
    wst_tok_ = 0.0;
    wst_ms_ = 0.0;
    wide_k_ = 0;
    wpv_tok_ = 0.0;
    wpv_ms_ = 0.0;
    wpv_k_ = 0;
    stats_ = Stats{};
}

int WideCopyController::width_slot(int W) noexcept {
    if (W >= 64) return 3;
    if (W >= 48) return 2;
    if (W >= 32) return 1;
    return 0;
}

bool WideCopyController::edit_width_pays(int W, int first_edit, double edit_hit_rate,
                                         bool edit_last_hit) const noexcept {
    if (!edit_last_hit) return false;
    const double e1 = (double) (first_edit + 1);
    const double base = (double) base_width_;
    const double tw = t_ms_[(size_t) width_slot(W)];
    const double tb = t_ms_[0];
    if (tw <= 0.0 || tb <= 0.0) return false;
    const double exp_w = edit_hit_rate * (double) W + (1.0 - edit_hit_rate) * e1;
    const double exp_b = edit_hit_rate * base + (1.0 - edit_hit_rate) * std::min(base, e1);
    return exp_w * tb >= exp_b * tw;
}

int WideCopyController::choose_copy_width(int avail_drafts, int room) const noexcept {
    if (!active() || wide_run_ < wide_need_) return 0;
    const int lim = std::min(avail_drafts, room - 1);
    if ((width_mask_ & kWideMask64) && lim >= 63) return 64;
    if ((width_mask_ & kWideMask48) && lim >= 47) return 48;
    if ((width_mask_ & kWideMask32) && lim >= 31) return 32;
    return 0;
}

int WideCopyController::choose_edit_width(int avail_drafts, int first_edit, double edit_hit_rate,
                                          bool edit_last_hit, int room) const noexcept {
    if (!active() || first_edit < 0) return 0;
    const int lim = std::min(avail_drafts, room - 1);
    if ((width_mask_ & kWideMask64) && lim >= 63 && first_edit < 63 &&
        edit_width_pays(64, first_edit, edit_hit_rate, edit_last_hit)) {
        return 64;
    }
    if ((width_mask_ & kWideMask48) && lim >= 47 && first_edit < 47 &&
        edit_width_pays(48, first_edit, edit_hit_rate, edit_last_hit)) {
        return 48;
    }
    if ((width_mask_ & kWideMask32) && lim >= 31 && first_edit < 31 &&
        edit_width_pays(32, first_edit, edit_hit_rate, edit_last_hit)) {
        return 32;
    }
    return 0;
}

void WideCopyController::observe(int rows_used, int accepted, int drafted, bool is_edit, double pass_ms) {
    const bool full = drafted > 0 && accepted == drafted;
    if (rows_used > base_width_) {
        const int slot = width_slot(rows_used);
        double& tw = t_ms_[(size_t) slot];
        const double tp = std::min(pass_ms, 2.0 * std::max(0.1, tw));
        tw += (tp - tw) / 8.0;
        ++stats_.wide_passes;
        stats_.wide_tokens += accepted + 1;
        if (full) ++stats_.wide_full;
        if (!is_edit) {
            wst_tok_ += (double) (accepted + 1);
            wst_ms_ += tp;
            ++wide_k_;
            if (!full || wide_k_ >= 4) {
                const bool merge = !full && wide_k_ < 4 && wpv_k_ > 0;
                const double tok = wst_tok_ + (merge ? wpv_tok_ : 0.0);
                const double ms = wst_ms_ + (merge ? wpv_ms_ : 0.0);
                const bool won = tok * std::max(0.1, t_ms_[0]) >= (double) base_width_ * ms;
                if (won) {
                    wide_need_ = 1;
                } else {
                    wide_need_ = std::min(16, std::max(1, wide_need_ * 2));
                    ++stats_.backoffs;
                }
                if (full && won) {
                    wpv_tok_ = wst_tok_;
                    wpv_ms_ = wst_ms_;
                    wpv_k_ = wide_k_;
                } else {
                    wpv_tok_ = 0.0;
                    wpv_ms_ = 0.0;
                    wpv_k_ = 0;
                }
                wst_tok_ = 0.0;
                wst_ms_ = 0.0;
                wide_k_ = 0;
                if (!full || !won) wide_run_ = 0;
            }
        }
    } else {
        if (rows_used == base_width_ && pass_ms > 0.0) {
            t_ms_[0] += (std::min(pass_ms, 2.0 * std::max(0.1, t_ms_[0])) - t_ms_[0]) / 8.0;
        }
        if (!is_edit) {
            if (full && drafted >= std::min(7, base_width_ - 1)) ++wide_run_;
            else wide_run_ = 0;
        }
    }
}

}  // namespace strata::spec
