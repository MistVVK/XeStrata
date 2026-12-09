// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/p_h3_image_pipeline.cpp - see include/strata/image/p_h3_image_pipeline.hpp.
#include "strata/image/p_h3_image_pipeline.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/image_preprocess.hpp"
#include "strata/image/moss_pipeline.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::image {

namespace gpu = strata::gpu;

namespace p_h3_image_pipeline_detail {

bool profile_vram_enabled() {
    const char* v = strata::env_get("IMAGE_PROFILE");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

void log_stage_vram(const char* label, uint64_t held_bytes) {
    if (!profile_vram_enabled()) return;
    size_t free_b = 0, total_b = 0;
    gpu::mem_info(&free_b, &total_b);
    const double used_mib = total_b >= free_b ? (double) (total_b - free_b) / (1024.0 * 1024.0) : 0.0;
    const double free_mib = (double) free_b / (1024.0 * 1024.0);
    const double held_mib = (double) held_bytes / (1024.0 * 1024.0);
    std::fprintf(stderr, "[p-h3-image] stage=%s held=%.1f MiB gpu_used=%.1f MiB gpu_free=%.1f MiB\n",
                 label, held_mib, used_mib, free_mib);
}

void log_vec_stats(const char* name, const std::vector<float>& v) {
    if (!profile_vram_enabled() || v.empty()) return;
    double sum = 0.0;
    float mn = 1e30f, mx = -1e30f;
    size_t nans = 0;
    for (float x : v) {
        if (!std::isfinite(x)) {
            ++nans;
            continue;
        }
        mn = std::min(mn, x);
        mx = std::max(mx, x);
        sum += x;
    }
    const double mean = (v.size() > nans) ? sum / (double) (v.size() - nans) : 0.0;
    std::fprintf(stderr, "[p-h3-image] stat %s: n=%zu min=%.4f max=%.4f mean=%.4f nonfinite=%zu\n",
                 name, v.size(), (double) mn, (double) mx, mean, nans);
}

std::vector<uint8_t> resize_rgba8_lanczos(const QiRef& ref, int64_t tw, int64_t th) {
    if (ref.width == tw && ref.height == th) return ref.rgba;
    std::vector<float> rgb = rgba8_to_rgb_chw(ref);
    rgb = pil_resize_chw(rgb, 3, ref.width, ref.height, tw, th, ResampleFilter::lanczos, true);
    std::vector<uint8_t> out((size_t) (tw * th * 4), 255u);
    for (int64_t y = 0; y < th; ++y) {
        for (int64_t x = 0; x < tw; ++x) {
            const int64_t p = y * tw + x;
            for (int c = 0; c < 3; ++c) {
                const float v = std::clamp(rgb[(size_t) (c * th * tw + p)], 0.f, 255.f);
                out[(size_t) (p * 4 + c)] = (uint8_t) std::lrint(v);
            }
        }
    }
    return out;
}

}  // namespace p_h3_image_pipeline_detail

using namespace p_h3_image_pipeline_detail;

std::vector<float> p_h3_image_default_sigmas() {
    return {1.0f, 0.984753f, 0.967905f, 0.951688f, 0.925372f, 0.881923f, 0.810083f, 0.528718f, 0.0f};
}

PH3ImagePipeline::~PH3ImagePipeline() { release_impl(true); }

bool PH3ImagePipeline::open(const std::string& dit, const std::string& vae, const std::string& text, std::string& err,
                            const std::string& upsampler, const std::string& upsampler_vision) {
    release_impl(true);
    s_ = core::Runtime::get().create_stream();
    dit_path_ = dit;
    vae_path_ = vae;
    text_path_ = text;
    upsampler_path_ = upsampler;
    upsampler_vision_path_ = upsampler_vision;

    dit_size_ = std::make_unique<PH3ImageDit>();
    if (!dit_size_->open(dit, s_, err, /*dry=*/true)) return false;

    vae_size_ = std::make_unique<PH3ImageVae>();
    if (!vae_size_->open(vae, s_, err, /*dry=*/true)) return false;

    text_size_ = std::make_unique<PH3ImageTextEncoder>();
    if (!text_size_->open(text, s_, err, /*dry=*/true)) return false;

    size_t free_b = 0, total_b = 0;
    gpu::mem_info(&free_b, &total_b);
    const uint64_t cap = vram_cap(total_b);
    const uint64_t room = vram_room();
    const uint64_t free_after = free_b > room ? (uint64_t) free_b - room : 0;
    auto_budget_ = std::min(cap, free_after);
    note_others();
    return true;
}

void PH3ImagePipeline::set_budget(uint64_t bytes) {
    budget_ = bytes;
    note_others();
    const uint64_t b = budget();
    if (vae_ && vae_->held_bytes() > 0 && b < (dit_ ? dit_->held_bytes() : 0) + vae_->held_bytes() + (512u << 20))
        vae_->drop_decoder();
    if (dit_) {
        const uint64_t fix = dit_->fixed_bytes();
        const uint64_t vae_h = vae_ ? vae_->held_bytes() : 0;
        const uint64_t blk =
            b > fix + vae_h + (512u << 20) ? b - fix - vae_h - (512u << 20) : dit_->blocks_min_bytes();
        dit_->set_block_budget(blk);
    }
}

void PH3ImagePipeline::release(bool all) { release_impl(all); }

void PH3ImagePipeline::release_impl(bool all) {
    if (dit_) {
        dit_->drop_activations();
        dit_->drop_blocks();
        if (all) {
            dit_->close();
            dit_.reset();
        }
    }
    if (vae_) {
        vae_->drop_all();
        if (all) {
            vae_->close();
            vae_.reset();
        }
    }
    if (all && text_) {
        text_->close();
        text_.reset();
    }
    if (s_ != nullptr) gpu::stream_sync(s_);
    if (all) {
        cached_ids_.clear();
        cached_refs_sig_.clear();
        cached_text_ = {};
        cached_ref_latents_.clear();
        cached_refined_.clear();
        cached_refined_lora_.clear();
    }
}

uint64_t PH3ImagePipeline::held() const {
    uint64_t h = 0;
    if (dit_) h += dit_->held_bytes();
    if (vae_) h += vae_->held_bytes();
    return h;
}

bool PH3ImagePipeline::ensure_dit(std::string& err) {
    if (dit_) return true;
    auto d = std::make_unique<PH3ImageDit>();
    if (!d->open(dit_path_, s_, err, /*dry=*/false)) return false;
    dit_ = std::move(d);
    return true;
}

bool PH3ImagePipeline::ensure_vae(std::string& err) {
    if (vae_) return true;
    auto v = std::make_unique<PH3ImageVae>();
    if (!v->open(vae_path_, s_, err, /*dry=*/false)) return false;
    vae_ = std::move(v);
    return true;
}

bool PH3ImagePipeline::ensure_text(std::string& err) {
    if (text_) return true;
    auto t = std::make_unique<PH3ImageTextEncoder>();
    if (!t->open(text_path_, s_, err, /*dry=*/false)) return false;
    text_ = std::move(t);
    return true;
}

std::string PH3ImagePipeline::refs_signature(const std::vector<QiRef>& refs, int64_t area) {
    if (refs.empty()) return {};
    std::string sig = "a" + std::to_string(area) + ":";
    for (const QiRef& r : refs) {
        uint64_t h = 14695981039346656037ULL;
        const size_t step = std::max<size_t>(1, r.rgba.size() / 4096);
        for (size_t i = 0; i < r.rgba.size(); i += step) {
            h ^= r.rgba[i];
            h *= 1099511628211ULL;
        }
        sig += std::to_string(r.width) + "x" + std::to_string(r.height) + ":" + std::to_string(h) + ";";
    }
    return sig;
}

QiNeed PH3ImagePipeline::need(int64_t n_text, int64_t width, int64_t height,
                              const std::vector<std::pair<int64_t, int64_t>>& refs, bool /*mask*/,
                              int64_t /*n_neg*/, const std::vector<LoraUse>& loras) {
    QiNeed n;
    const int64_t w = width > 0 ? width : kDefaultSize;
    const int64_t h = height > 0 ? height : kDefaultSize;
    const int64_t lat_h = h / 16;
    const int64_t lat_w = w / 16;
    int64_t ref_toks = 0;
    int64_t max_pic_patches = 0;
    const int64_t area = w * h;
    for (const auto& [rw, rh] : refs) {
        auto [vw, vh] = p_h3_image_size_within_area(rw, rh, PH3ImageTextEncoder::kVisionPixels, 32);
        max_pic_patches = std::max(max_pic_patches, (vw / 16) * (vh / 16));
        auto [ew, eh] = p_h3_image_size_within_area(rw, rh, area, 32);
        ref_toks += (ew / 32) * (eh / 32);
    }
    const int64_t total_toks =
        std::max<int64_t>(n_text, 1) + ref_toks + PH3ImageDit::kAudioRows + (lat_h / 2) * (lat_w / 2);

    uint64_t lora_bytes = 0;
    for (const LoraUse& u : loras) {
        if (u.file) lora_bytes += u.file->host_bytes();
    }

    const uint64_t dit_fix = (dit_size_ ? dit_size_->fixed_bytes() : 0) + lora_bytes;
    const uint64_t dit_act = dit_size_ ? dit_size_->scratch_bytes(total_toks) : 0;
    const uint64_t dit_min = dit_size_ ? dit_size_->blocks_min_bytes() : 0;
    const uint64_t dit_all = dit_size_ ? dit_size_->blocks_total_bytes() : 0;

    const uint64_t stage2 = text_size_ ? text_size_->peak_bytes(std::max<int64_t>(n_text, 1), max_pic_patches) : 0;
    const uint64_t stage3_least = dit_fix + dit_act + dit_min;
    const uint64_t stage3_full = dit_fix + dit_act + dit_all;
    const uint64_t stage4_least = (vae_size_ ? vae_size_->decoder_stream_bytes() : 0) + (256u << 20);
    const uint64_t stage4_full = (vae_size_ ? vae_size_->decoder_bytes() : 0) + (128u << 20);

    n.least = std::max({stage2, stage3_least, stage4_least});
    n.full = std::max({stage2, stage3_full, stage4_full});
    vram_into(n);
    return n;
}

bool PH3ImagePipeline::upsample(const std::vector<int32_t>& prompt_ids, const std::vector<QiRef>& refs,
                                int max_new_tokens, std::vector<int32_t>& out_ids, std::string& err,
                                double* elapsed_s) {
    if (upsampler_path_.empty()) {
        err = "p-h3-image pipeline: no --upsampler model configured";
        return false;
    }
    // Strict Stage 1 isolation: free all held DiT/VAE VRAM before running PlainModel
    release(/*all=*/false);
    log_stage_vram("stage1_before_upsampler", held());
    const bool ok = PH3ImageUpsampler::generate(upsampler_path_, upsampler_vision_path_, prompt_ids, refs,
                                                max_new_tokens, out_ids, err, "", 4096, elapsed_s);
    log_stage_vram("stage1_after_upsampler", held());
    return ok;
}

std::vector<uint8_t> PH3ImagePipeline::generate(const QiRequest& r, QiTimes* times, QiPlan* plan,
                                                const std::function<bool(int, int)>& step,
                                                const std::function<void(const char*)>& stage) {
    if (r.refs.size() > (size_t) kMaxRefs)
        throw std::invalid_argument("p-h3-image: at most " + std::to_string(kMaxRefs) + " reference images supported");

    int64_t width = r.width > 0 ? r.width : kDefaultSize;
    int64_t height = r.height > 0 ? r.height : kDefaultSize;
    if (width % 32 != 0 || height % 32 != 0)
        throw std::invalid_argument("p-h3-image: width and height must be multiples of 32");
    const int64_t lat_h = height / 16;
    const int64_t lat_w = width / 16;
    const int64_t area = width * height;

    QiTimes tm;
    QiPlan pl;
    pl.budget = budget();
    pl.vae_tiled = true;

    std::string err;

    // -------------------------------------------------------------------------
    // Stage 2: Text Encoder + Connector (+ Edit-only VAE CNN Encoder)
    // -------------------------------------------------------------------------
    const std::string ref_sig = refs_signature(r.refs, area);
    const bool text_hit = (r.ids == cached_ids_ && ref_sig == cached_refs_sig_ && cached_text_.rows > 0);
    pl.text_cached = text_hit;

    auto avail_vram = [&]() -> uint64_t {
        const uint64_t b = budget();
        const uint64_t h = held();
        uint64_t avail = b > h ? b - h : 0;
        size_t free_b = 0, total_b = 0;
        if (gpu::mem_info(&free_b, &total_b)) {
            const uint64_t room = vram_room();
            const uint64_t hw_avail = free_b > room ? (uint64_t) free_b - room : 0;
            avail = std::min(avail, hw_avail);
        }
        return avail;
    };

    // Trim only the DiT block VRAM needed for a transient stage (text encode or VAE decode), keeping the rest
    // resident across images instead of reloading all 50 blocks every request.
    auto trim_dit_for = [&](uint64_t need) {
        if (!dit_) return;
        dit_->drop_activations();
        if (s_ != nullptr) gpu::stream_sync(s_);
        const uint64_t avail = avail_vram();
        if (need <= avail) return;
        dit_->trim_blocks(need - avail);
        if (s_ != nullptr) gpu::stream_sync(s_);
    };

    if (!text_hit) {
        uint64_t max_pic_patches = 0;
        for (const QiRef& ref : r.refs) {
            auto [rw, rh] = p_h3_image_smart_resize(ref.width, ref.height);
            max_pic_patches = std::max<uint64_t>(max_pic_patches, (uint64_t) ((rw / 16) * (rh / 16)));
        }
        uint64_t need =
            text_size_->peak_bytes((int64_t) r.ids.size(), (int64_t) max_pic_patches) + (uint64_t{256} << 20);
        if (!r.refs.empty()) need = std::max<uint64_t>(need, vae_size_->encoder_bytes() + (uint64_t{256} << 20));
        if (vae_) {
            vae_->drop_encoder();
            if (avail_vram() < need) vae_->drop_decoder();
        }
        if (dit_) trim_dit_for(need);
        if (s_ != nullptr) gpu::stream_sync(s_);
        log_stage_vram("stage2_start", held());

        if (stage) stage("text");
        const auto t_text0 = std::chrono::steady_clock::now();
        if (!ensure_text(err)) throw std::runtime_error(err);

        PH3ImageTextOutput txt_out;
        if (!text_->encode(r.ids, r.refs, txt_out, err)) throw std::runtime_error(err);
        cached_text_ = std::move(txt_out);
        log_vec_stats("text_states", cached_text_.states);
        cached_ref_latents_.clear();
        const double text_only_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_text0).count();
        if (profile_vram_enabled())
            std::fprintf(stderr, "[p-h3-image] timing text_encode=%.3fs (rows=%lld refs=%zu)\n", text_only_s,
                         (long long) cached_text_.rows, r.refs.size());
        log_stage_vram("stage2_after_text", held());

        if (!r.refs.empty()) {
            const auto t_ref0 = std::chrono::steady_clock::now();
            if (stage) stage("refs");
            if (!ensure_vae(err)) throw std::runtime_error(err);
            cached_ref_latents_.reserve(r.refs.size());
            for (const QiRef& ref : r.refs) {
                auto [ew, eh] = p_h3_image_size_within_area(ref.width, ref.height, area, 32);
                std::vector<uint8_t> resized = resize_rgba8_lanczos(ref, ew, eh);
                PH3ImageRefLatent rl;
                rl.lat_h = eh / 16;
                rl.lat_w = ew / 16;
                vae_->encode(resized.data(), ew, eh, rl.data, /*sample_posterior=*/true, nullptr, /*tiled=*/true);
                cached_ref_latents_.push_back(std::move(rl));
            }
            // Drop Edit CNN encoder immediately before Stage 3!
            vae_->drop_encoder();
            if (s_ != nullptr) gpu::stream_sync(s_);
            if (profile_vram_enabled()) {
                const double ref_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ref0).count();
                std::fprintf(stderr, "[p-h3-image] timing vae_encode_refs=%.3fs (n=%zu)\n", ref_s, r.refs.size());
            }
            log_stage_vram("stage2_after_vae_enc_drop", held());
        }

        cached_ids_ = r.ids;
        cached_refs_sig_ = ref_sig;
        cached_refined_.clear();
        cached_refined_lora_.clear();
        tm.text = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_text0).count();
    }

    // -------------------------------------------------------------------------
    // Stage 3: DiT 8-step Euler (official ManualSigmas, CFG=1.0, audio 4 rows)
    // -------------------------------------------------------------------------
    if (vae_) vae_->drop_encoder();
    if (s_ != nullptr) gpu::stream_sync(s_);
    if (stage) stage("sampling");
    const auto t_samp0 = std::chrono::steady_clock::now();

    if (!ensure_dit(err)) throw std::runtime_error(err);
    dit_->set_lora_bake(lora_bake_);
    bool lora_changed = false;
    if (!dit_->set_loras(r.loras, err, lora_changed)) throw std::runtime_error(err);

    const std::string lkey = lora_key_of(r.loras);
    if (cached_refined_.empty() || lora_changed || cached_refined_lora_ != lkey) {
        // Pre-execute 2-layer token_refiner ONCE and immediately free its GPU weights/scratch
        dit_->refine_text(cached_text_.states.data(), cached_text_.rows, cached_refined_);
        log_vec_stats("refined_text", cached_refined_);
        cached_refined_lora_ = lkey;
        log_stage_vram("stage3_after_refiner_drop", held());
    }

    int64_t ref_toks = 0;
    for (const PH3ImageRefLatent& rl : cached_ref_latents_) ref_toks += (rl.lat_h / 2) * (rl.lat_w / 2);
    const int64_t total_toks =
        cached_text_.rows + ref_toks + PH3ImageDit::kAudioRows + (lat_h / 2) * (lat_w / 2);

    // Dynamic LayerStream budget sizing. Keep resident VAE decoder across images when DiT + VAE fit together
    // within the budget; otherwise drop VAE before DiT so DiT keeps its full resident block budget.
    const uint64_t fix = dit_->fixed_bytes();
    const uint64_t act = dit_->scratch_bytes(total_toks);
    const uint64_t dit_all = dit_->blocks_total_bytes();
    const uint64_t vae_full_need = vae_size_->decoder_bytes() + (uint64_t{384} << 20);
    const uint64_t b = budget();
    const bool vae_coexists = (b >= fix + act + dit_all + vae_full_need);
    if (vae_ && !vae_coexists) vae_->drop_decoder();
    uint64_t blk_budget = dit_->blocks_min_bytes();
    if (b > fix + act) blk_budget = std::min(dit_all, std::max(blk_budget, b - fix - act));
    dit_->set_block_budget(blk_budget);

    pl.fixed = fix;
    pl.activations = act;
    pl.blocks = dit_->blocks_vram();
    pl.resident_blocks = dit_->resident_blocks();
    pl.mlp_rows = PH3ImageDit::kBand;
    pl.lora_n = (int) r.loras.size();
    log_stage_vram("stage3_dit_configured", held());

    const std::vector<float> sigmas = r.sigmas.empty() ? p_h3_image_default_sigmas() : r.sigmas;
    if (sigmas.size() < 2) throw std::invalid_argument("p-h3-image: sigmas must have at least 2 values");
    const int steps = (int) sigmas.size() - 1;
    const float shift_video = r.shift > 0.f ? r.shift : 1.0f;
    const float shift_audio = 1.0f;

    // Initialize target video latent [24][lat_h][lat_w] and stereo audio latent [32][2][2] (4 rows)
    const int64_t vid_elems = PH3ImageDit::kVideoCh * lat_h * lat_w;
    const int64_t aud_elems = PH3ImageDit::kAudioCh * PH3ImageDit::kAudioRows;
    std::vector<float> noise = torch_cpu_randn(r.seed, (uint64_t) (vid_elems + aud_elems));
    std::vector<float> vid_lat(noise.begin(), noise.begin() + vid_elems);
    std::vector<float> aud_lat(noise.begin() + vid_elems, noise.end());
    noise.clear();

    std::vector<float> v_vid, v_aud;
    for (int i = 0; i < steps; ++i) {
        const auto t_st0 = std::chrono::steady_clock::now();
        const float sigma = sigmas[static_cast<size_t>(i)];
        const float sigma_next = sigmas[static_cast<size_t>(i) + 1u];
        dit_->step(vid_lat.data(), lat_h, lat_w, aud_lat.data(), cached_refined_.data(), cached_text_.rows,
                   cached_text_.tags, cached_ref_latents_, r.seed, sigma, shift_video, shift_audio, v_vid, v_aud);
        if (profile_vram_enabled()) {
            const double st_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_st0).count();
            std::fprintf(stderr, "[p-h3-image] step %d/%d=%.3fs\n", i + 1, steps, st_s);
        }
        if (i == 0 || i + 1 == steps) log_vec_stats(i == 0 ? "v_vid_step0" : "v_vid_last", v_vid);
        const float dt = sigma_next - sigma;
        for (int64_t j = 0; j < vid_elems; ++j) vid_lat[(size_t) j] += dt * v_vid[(size_t) j];
        for (int64_t j = 0; j < aud_elems; ++j) aud_lat[(size_t) j] += dt * v_aud[(size_t) j];
        if (step && !step(i + 1, steps)) throw QiStopped();
    }
    log_vec_stats("vid_lat_final", vid_lat);
    // Discard audio latent after denoising
    aud_lat.clear();

    tm.sampling = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_samp0).count();

    // Release DiT scratch activations before Stage 4, then either keep/load the resident VAE decoder when VRAM
    // allows without evicting DiT blocks, or stream VAE blocks through 2 slots overlapped with compute so resident
    // DiT blocks stay untouched across images.
    if (dit_) {
        dit_->drop_activations();
        if (s_ != nullptr) gpu::stream_sync(s_);
    }
    const bool can_stream_vae = vae_size_->decoder_stream_bytes() < vae_size_->decoder_bytes();
    const bool vae_resident = !can_stream_vae || vae_coexists || (vae_ && vae_->decoder_loaded()) ||
                              (avail_vram() >= vae_full_need);
    if (vae_resident) {
        if (!(vae_ && vae_->decoder_loaded())) trim_dit_for(vae_full_need);
    } else {
        const int64_t ny_est = height <= PH3ImageVae::kTileSize ? 1 : (height + 191) / 192;
        const int64_t nx_est = width <= PH3ImageVae::kTileSize ? 1 : (width + 191) / 192;
        const uint64_t want_tiles = std::min<uint64_t>(static_cast<uint64_t>(ny_est * nx_est), 25u);
        const uint64_t vae_stream_need =
            vae_size_->decoder_stream_bytes() + want_tiles * (uint64_t{17} << 20) + (uint64_t{128} << 20);
        trim_dit_for(vae_stream_need);
    }
    log_stage_vram("stage3_after_dit_drop", held());

    // -------------------------------------------------------------------------
    // Stage 4: Tiled 36-layer ViT VAE Decoder (256x256 px, overlap 64 px)
    // -------------------------------------------------------------------------
    if (stage) stage("decode");
    const auto t_dec0 = std::chrono::steady_clock::now();

    if (!ensure_vae(err)) throw std::runtime_error(err);
    std::vector<uint8_t> rgba;
    vae_->decode(vid_lat.data(), lat_h, lat_w, rgba, /*tiled=*/true, /*stream_weights=*/!vae_resident);
    pl.vae = vae_->held_bytes();
    log_stage_vram("stage4_after_vae_decode", held());

    // Retain the resident VAE decoder across requests when DiT + VAE fit together; otherwise release it so DiT
    // keeps its full VRAM budget on the next request.
    if (!vae_coexists) {
        vae_->drop_decoder();
        if (s_ != nullptr) gpu::stream_sync(s_);
    }
    log_stage_vram("stage4_after_vae_drop", held());

    tm.decode = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    if (times != nullptr) *times = tm;
    if (plan != nullptr) *plan = pl;
    return rgba;
}

}  // namespace strata::image
