// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/unlimited_svg_probe.cpp - Stage 1 & E2E parity / timing probe for baidu/Unlimited-SVG.
//
// Usage:
//   strata-image-svg-probe --model DIR --image PNG [--golden-npy NPY] [--stage1-only]
//                          [--max-tokens N] [--out-ids FILE] [--temp F] [--seed S]
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/qi_image_io.hpp"
#include "strata/image/unlimited_svg_encoder.hpp"
#include "strata/image/unlimited_svg_pipeline.hpp"
#include "probe_npy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace {

namespace si = strata::image;

void print_usage() {
    std::fprintf(stderr,
                 "usage: xestrata-image-svg-probe --model DIR --image PNG [--golden-npy NPY] [--stage1-only]\n"
                 "                                [--resident] [--repeat N] [--max-tokens N] [--out-ids FILE]\n"
                 "                                [--temp F] [--seed S]\n");
}

void compare_vis_embeds(const std::vector<float>& got, const std::string& npy_path) noexcept {
    try {
        std::vector<int64_t> shape;
        const std::vector<float> ref = npy<float>(npy_path, &shape);
        if (ref.size() != got.size()) {
            std::fprintf(stderr, "golden npy size mismatch: ref=%zu got=%zu\n", ref.size(), got.size());
            return;
        }
        double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0, mae = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double g = got[i], r = ref[i], d = std::abs(g - r);
            dot += g * r;
            ng += g * g;
            nr += r * r;
            diff2 += d * d;
            mae += d;
            if (d > max_abs) max_abs = d;
        }
        const double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
        const double rel_l2 = std::sqrt(diff2) / (std::sqrt(nr) + 1e-30);
        mae /= static_cast<double>(got.size());
        std::printf("GOLDEN_VIS cos=%.7f rel_l2=%.6e mae=%.6e max_abs=%.6e got_l2=%.4f ref_l2=%.4f\n",
                    cos_sim, rel_l2, mae, max_abs, std::sqrt(ng), std::sqrt(nr));
        compare("vis_embeds", got.data(), ref.data(), got.size());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "golden npy compare failed: %s\n", e.what());
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir, img_path, golden_npy, out_ids;
    bool stage1_only = false;
    bool resident = false;
    int repeat = 1;
    int max_tokens = 4096;
    float temp = 0.0f;
    uint64_t seed = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing argument for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_dir = next("--model");
        else if (a == "--image") img_path = next("--image");
        else if (a == "--golden-npy") golden_npy = next("--golden-npy");
        else if (a == "--out-ids") out_ids = next("--out-ids");
        else if (a == "--stage1-only") stage1_only = true;
        else if (a == "--resident") resident = true;
        else if (a == "--repeat") repeat = std::max(1, std::stoi(next("--repeat")));
        else if (a == "--max-tokens") max_tokens = std::stoi(next("--max-tokens"));
        else if (a == "--temp") temp = std::stof(next("--temp"));
        else if (a == "--seed") seed = std::stoull(next("--seed"));
        else {
            print_usage();
            return 2;
        }
    }
    if (model_dir.empty() || img_path.empty()) {
        print_usage();
        return 2;
    }

    si::QiRef img;
    std::string err;
    img.rgba = si::load_rgba8(img_path, img.width, img.height, err);
    if (img.rgba.empty()) {
        std::fprintf(stderr, "error loading image: %s\n", err.c_str());
        return 1;
    }

    if (stage1_only) {
        si::UnlimitedSvgEncoder enc;
        if (!enc.open(model_dir, err)) {
            std::fprintf(stderr, "encoder open failed: %s\n", err.c_str());
            return 1;
        }
        if (resident && !enc.load_resident(err)) {
            std::fprintf(stderr, "encoder load_resident failed: %s\n", err.c_str());
            return 1;
        }
        for (int r = 0; r < repeat; ++r) {
            std::vector<float> vis;
            double enc_s = 0.0;
            si::UnlimitedSvgEncoderStats st{};
            if (!enc.encode(img, vis, enc_s, err, nullptr, &st)) {
                std::fprintf(stderr, "encoder run failed: %s\n", err.c_str());
                return 1;
            }
            std::printf("STAGE1 encode_s=%.4f sam_s=%.4f clip_s=%.4f proj_s=%.4f "
                        "sam_l2=%.4f clip_l2=%.4f proj_l2=%.4f vis_l2=%.4f bulk=%d held_after_mib=%.2f\n",
                        enc_s, st.sam_s, st.clip_s, st.proj_s, st.sam_l2, st.clip_l2, st.proj_l2, st.vis_l2,
                        st.bulk_weights ? 1 : 0,
                        static_cast<double>(strata::gpu::device_held()) / (1024.0 * 1024.0));
            if (!golden_npy.empty() && r == repeat - 1) compare_vis_embeds(vis, golden_npy);
        }
        enc.release_resident();
        if (resident)
            std::printf("SESSION_RELEASED held_mib=%.2f\n",
                        static_cast<double>(strata::gpu::device_held()) / (1024.0 * 1024.0));
        return 0;
    }

    si::UnlimitedSvgRequest req;
    req.temperature = temp;
    req.max_tokens = max_tokens;
    req.seed = seed;

    auto print_e2e = [&](int iter, const std::vector<int32_t>& ids, const std::vector<float>& logits,
                         const std::vector<float>& vis, const si::UnlimitedSvgTimes& t) {
        if (repeat > 1) std::printf("ITER %d\n", iter);
        std::printf("STAGE1 encode_s=%.4f sam_s=%.4f clip_s=%.4f proj_s=%.4f "
                    "sam_l2=%.4f clip_l2=%.4f proj_l2=%.4f vis_l2=%.4f bulk=%d stage1_after_mib=%.2f\n",
                    t.encode_s, t.enc_stats.sam_s, t.enc_stats.clip_s, t.enc_stats.proj_s,
                    t.enc_stats.sam_l2, t.enc_stats.clip_l2, t.enc_stats.proj_l2, t.enc_stats.vis_l2,
                    t.enc_stats.bulk_weights ? 1 : 0,
                    static_cast<double>(t.stage1_after_bytes) / (1024.0 * 1024.0));
        if (!golden_npy.empty()) compare_vis_embeds(vis, golden_npy);

        std::vector<int32_t> idx(logits.size());
        std::iota(idx.begin(), idx.end(), 0);
        const auto topk = static_cast<std::ptrdiff_t>(std::min<size_t>(5, idx.size()));
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                          [&](int32_t a, int32_t b) { return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)]; });
        std::printf("PREFILL_TOP5");
        for (size_t i = 0; i < std::min<size_t>(5, idx.size()); ++i)
            std::printf(" %d:%.4f", idx[i], logits[static_cast<size_t>(idx[i])]);
        std::printf("\n");

        const double tok_s = t.decode_s > 0.0 ? static_cast<double>(ids.size()) / t.decode_s : 0.0;
        std::printf("E2E load_s=%.4f prefill_s=%.4f decode_s=%.4f decode_tok_s=%.2f tokens=%zu eos=%d stage2_after_mib=%.2f\n",
                    t.load_s, t.prefill_s, t.decode_s, tok_s, ids.size(), t.ended_with_eos ? 1 : 0,
                    static_cast<double>(t.stage2_after_bytes) / (1024.0 * 1024.0));

        std::printf("FIRST16_IDS");
        for (size_t i = 0; i < std::min<size_t>(16, ids.size()); ++i) std::printf(" %d", ids[i]);
        std::printf("\n");
        std::fflush(stdout);
    };

    std::vector<int32_t> last_ids;
    if (resident) {
        si::UnlimitedSvgSession session;
        double session_load_s = 0.0;
        if (!session.open(model_dir, max_tokens, 0, session_load_s, err)) {
            std::fprintf(stderr, "session open failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("SESSION_OPEN load_s=%.4f enc_resident=%d held_mib=%.2f\n",
                    session_load_s, session.encoder_resident() ? 1 : 0,
                    static_cast<double>(strata::gpu::device_held()) / (1024.0 * 1024.0));
        std::fflush(stdout);
        for (int r = 0; r < repeat; ++r) {
            std::vector<int32_t> ids;
            std::vector<float> logits;
            std::vector<float> vis;
            si::UnlimitedSvgTimes t{};
            if (!session.run(img, req, ids, t, err, {}, {}, nullptr, nullptr, &logits, &vis)) {
                std::fprintf(stderr, "session run failed: %s\n", err.c_str());
                return 1;
            }
            print_e2e(r, ids, logits, vis, t);
            last_ids = std::move(ids);
        }
        session.release();
        std::printf("SESSION_RELEASED held_mib=%.2f\n",
                    static_cast<double>(strata::gpu::device_held()) / (1024.0 * 1024.0));
    } else {
        for (int r = 0; r < repeat; ++r) {
            std::vector<int32_t> ids;
            std::vector<float> logits;
            std::vector<float> vis;
            si::UnlimitedSvgTimes t{};
            if (!si::UnlimitedSvgPipeline::run(model_dir, img, req, ids, t, err, {}, {}, nullptr, nullptr, &logits, &vis)) {
                std::fprintf(stderr, "pipeline failed: %s\n", err.c_str());
                return 1;
            }
            print_e2e(r, ids, logits, vis, t);
            last_ids = std::move(ids);
        }
    }

    if (!out_ids.empty()) {
        std::ofstream f(out_ids);
        for (size_t i = 0; i < last_ids.size(); ++i) f << (i ? "," : "") << last_ids[i];
        f << "\n";
    }
    return 0;
}
