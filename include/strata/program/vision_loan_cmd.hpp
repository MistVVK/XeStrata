// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/program/vision_loan_cmd.hpp - shared ENC/ENCM/ENCB/ENCMB in-engine Dynamic Vision Loan command
// handler for both serve engines (generate.cpp and plain_generate.cpp).
#pragma once

#include "strata/core/vision.hpp"
#include "strata/core/vision_preprocess.hpp"
#include "strata/image/qi_image_io.hpp"
#include "strata/program/media_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {

/// Executes an `ENC` / `ENCM` / `ENCB` / `ENCMB` stdin command using the engine's host-staged `Vision` encoder.
/// Preprocesses every image on the CPU first so bad files never borrow GPU memory, then borrows ExpertCache spans
/// ONCE for the entire batch via `borrow_fn`, attaches, encodes, writes SVE1 outputs (and optionally retains rows in
/// `media_cache`), and unconditionally detaches + restores experts via `return_fn` before replying.
template <class BorrowFn, class ReturnFn>
inline void handle_enc_command(const std::string& line, strata::core::Vision& vision_dyn, bool vision_dyn_ready,
                               int64_t default_max_tokens, int64_t default_min_tokens, int64_t expected_embd,
                               MediaCache& media_cache, BorrowFn&& borrow_fn, ReturnFn&& return_fn) {
    using Clock = std::chrono::steady_clock;
    EncCommand cmd;
    std::string fail;
    if (!parse_enc_command(line, cmd, fail)) {
        std::printf("ENC ERR %s\n", fail.c_str());
        std::fflush(stdout);
        return;
    }
    if (!vision_dyn_ready || !vision_dyn.staged()) {
        std::printf("ENC ERR no_room: in-engine dynamic vision encoder is not loaded\n");
        std::fflush(stdout);
        return;
    }
    const int64_t eff_max = cmd.has_budget ? cmd.max_tokens : default_max_tokens;
    const int64_t eff_min = cmd.has_budget ? cmd.min_tokens : default_min_tokens;
    if (cmd.has_budget && default_max_tokens > 0 && eff_max > default_max_tokens) {
        std::printf("ENC ERR ENCB max_tokens (%lld) exceeds startup --vision-max-tokens (%lld)\n",
                    (long long) eff_max, (long long) default_max_tokens);
        std::fflush(stdout);
        return;
    }
    const int64_t patch = vision_dyn.patch();
    const int64_t align = patch * vision_dyn.merge();
    struct PrepImg {
        std::string out_path;
        strata::core::vision_prep::Size sz;
        std::vector<float> rgb;
        Clock::time_point t0;
    };
    std::vector<PrepImg> prepped;
    prepped.reserve(cmd.jobs.size());
    int64_t max_patches = 0;
    for (const auto& [img_path, out_path] : cmd.jobs) {
        const auto t0 = Clock::now();
        int64_t w = 0, h = 0;
        std::string ierr;
        const std::vector<uint8_t> rgba = strata::image::load_rgba8(img_path, w, h, ierr);
        if (rgba.empty() || w <= 0 || h <= 0) {
            fail = "cannot read the image " + img_path + (ierr.empty() ? "" : " (" + ierr + ")");
            break;
        }
        const strata::core::vision_prep::Size sz =
            strata::core::vision_prep::reader_size(w, h, align, eff_min, eff_max);
        const int64_t n_tok = (sz.w / align) * (sz.h / align);
        if (eff_max > 0 && n_tok > eff_max + eff_max / 8) {
            fail = "the picture became " + std::to_string((long long) n_tok) + " image tokens, over the limit of " +
                   std::to_string((long long) eff_max) + " (vision.max_tokens)";
            break;
        }
        const int64_t patches = (sz.w / patch) * (sz.h / patch);
        max_patches = std::max(max_patches, patches);
        prepped.push_back({out_path, sz, strata::core::vision_prep::picture_planes(rgba, w, h, sz), t0});
    }
    if (!fail.empty() || max_patches <= 0) {
        std::printf("ENC ERR %s\n", fail.empty() ? "no images to encode" : fail.c_str());
        std::fflush(stdout);
        return;
    }

    const std::vector<uint64_t> block_sizes = vision_dyn.staged_block_sizes(max_patches);
    std::vector<std::pair<uint8_t*, uint64_t>> spans;
    void* stream = nullptr;
    if (!borrow_fn(block_sizes, spans, stream, fail)) {
        std::printf("ENC ERR %s\n", fail.c_str());
        std::fflush(stdout);
        return;
    }
    std::vector<std::string> replies;
    replies.reserve(prepped.size());
    std::string ret_err;
    {
        struct LoanGuard {
            strata::core::Vision& vis;
            ReturnFn& ret;
            std::string& rerr;
            ~LoanGuard() {
                vis.detach();
                if (!ret(rerr) && rerr.empty()) rerr = "restoring borrowed expert-cache slots failed";
            }
        } guard{vision_dyn, return_fn, ret_err};

        if (!vision_dyn.attach(stream, spans, max_patches, fail)) {
            if (fail.empty()) fail = "the dynamic vision encoder could not attach";
        } else {
            for (const PrepImg& item : prepped) {
                strata::core::VisionOut out;
                try {
                    out = vision_dyn.encode(item.rgb.data(), item.sz.w, item.sz.h);
                } catch (const std::exception& ex) {
                    fail = ex.what();
                    break;
                }
                if (out.grid_w * out.grid_h != out.rows || (expected_embd > 0 && out.dim != expected_embd)) {
                    fail = "the image grid or embedding width does not match the model";
                    break;
                }
                if (!strata::core::vision_prep::write_sve1_file(item.out_path, out, fail)) break;
                std::string handle;
                if (cmd.retain) {
                    MediaBlock block;
                    block.n_rows = out.rows;
                    block.nx = out.grid_w;
                    block.ny = out.grid_h;
                    block.dim = out.dim;
                    block.rows = std::make_shared<const std::vector<float>>(std::move(out.main));
                    handle = media_cache.put(std::move(block));
                }
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - item.t0).count();
                replies.push_back("ENC OK " + std::to_string((long long) out.rows) + " " +
                                  std::to_string((long long) out.grid_w) + " " +
                                  std::to_string((long long) out.grid_h) + " " +
                                  std::to_string(std::llround(ms)) +
                                  (handle.empty() ? "" : " media=" + handle));
            }
        }
    }
    if (!ret_err.empty()) {
        std::fprintf(stderr, "xestrata serve: dynamic vision refill failed: %s\n", ret_err.c_str());
        if (fail.empty()) fail = ret_err;
    }
    if (!fail.empty()) {
        std::printf("ENC ERR %s\n", fail.c_str());
    } else {
        for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    }
    std::fflush(stdout);
}

}  // namespace strata::program
