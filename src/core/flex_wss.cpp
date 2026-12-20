// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/flex_wss.cpp - Norm-layer Weight-Space Sampling (WSS) and Failure Logit Extrapolation (FLEx).
#include "strata/core/flex_wss.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>

namespace strata::core {
namespace {

uint64_t fnv1a64(const std::string& s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double uniform01(uint64_t& state) noexcept {
    // 53-bit uniform in (0, 1] for Box-Muller and sampling draws.
    const uint64_t r = splitmix64(state) >> 11;
    return (static_cast<double>(r) + 0.5) * (1.0 / 9007199254740992.0);
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U) return static_cast<uint16_t>((u >> 16) | 0x0040U);   // quiet NaN
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

std::string to_lower(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return out;
}

bool contains(const std::string& hay, const char* needle) { return hay.find(needle) != std::string::npos; }

bool ends_with(const std::string& hay, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return hay.size() >= n && hay.compare(hay.size() - n, n, suffix) == 0;
}

}  // namespace

bool NormWssManager::should_perturb_norm_name(const std::string& name) {
    const std::string lo = to_lower(name);
    if (!contains(lo, "norm")) return false;
    // Never perturb biases, GatedNorm linear projections, or MTP/drafter weights.
    if (contains(lo, "bias") || ends_with(lo, "_b") || ends_with(lo, ".b") || contains(lo, "gate_up") ||
        contains(lo, "gate_down") || contains(lo, "mtp") || contains(lo, "nextn")) {
        return false;
    }
    if (strata::env_auto("WSS_ALL_NORMS") == 1) return true;
    // Exclude sensitive head, indexer, and SSM/GDN internal group norms by default.
    if (contains(lo, "q_norm") || contains(lo, "k_norm") || contains(lo, "q_a_norm") || contains(lo, "kv_a_norm") ||
        contains(lo, "attn_q_norm") || contains(lo, "attn_k_norm") || contains(lo, "idx_") || contains(lo, "indexer") ||
        contains(lo, "qsa") || contains(lo, "ssm_norm") || contains(lo, "o_norm") || contains(lo, "gdn")) {
        return false;
    }
    return contains(lo, "attn_norm") || contains(lo, "ffn_norm") || contains(lo, "layernorm") ||
           contains(lo, "hc_norm") || contains(lo, "out_norm") || contains(lo, "output_norm") ||
           contains(lo, "post_norm") || ends_with(lo, "norm.weight") || lo == "norm";
}

float NormWssManager::resolve_scale(float req_scale, int64_t n_layers) {
    if (!std::isfinite(req_scale) || req_scale == 0.0f) return 0.0f;
    if (req_scale < 0.0f) {
        const float layers = std::max<float>(1.0f, static_cast<float>(n_layers));
        return std::clamp(0.04f * std::sqrt(32.0f / layers), 0.015f, 0.06f);
    }
    return std::clamp(req_scale, 0.0f, 0.5f);
}

void NormWssManager::register_norm(int device, const std::string& name, void* dev_ptr, size_t n_elem, NormFormat fmt,
                                   bool zero_centered, bool bypass_name_filter) {
    if (dev_ptr == nullptr || n_elem == 0) return;
    if (!bypass_name_filter && !should_perturb_norm_name(name)) return;
    for (const Entry& e : entries_) {
        if (e.device == device && e.dev_ptr == dev_ptr) return;
    }
    Entry e;
    e.device = device;
    e.name = name;
    e.dev_ptr = dev_ptr;
    e.n_elem = n_elem;
    e.fmt = fmt;
    e.zero_centered = zero_centered;
    entries_.push_back(std::move(e));
}

bool NormWssManager::matches(float req_scale, uint64_t seed, int64_t n_layers) const {
    if (corrupted_ || dirty_) return false;
    if (entries_.empty()) return true;
    const float eff = resolve_scale(req_scale, n_layers);
    if (eff == 0.0f) return !active_;
    return active_ && eff == cur_scale_ && seed == cur_seed_;
}

bool NormWssManager::apply(float req_scale, uint64_t seed, int64_t n_layers, bool* changed, std::string& err) {
    if (changed != nullptr) *changed = false;
    if (corrupted_) {
        err = "wss: norm weights are in an unrecoverable partially-perturbed state";
        return false;
    }
    const float eff = resolve_scale(req_scale, n_layers);
    if (entries_.empty()) {
        active_ = false;
        dirty_ = false;
        cur_scale_ = 0.0f;
        cur_seed_ = 0;
        return true;
    }
    if (matches(req_scale, seed, n_layers)) return true;

    std::set<int> touched_devs;
    // Lazily snapshot exact original device bytes before first perturbation.
    for (Entry& e : entries_) {
        const size_t elem_bytes = e.fmt == NormFormat::BF16 ? sizeof(uint16_t) : sizeof(float);
        const size_t nbytes = e.n_elem * elem_bytes;
        if (e.orig_bytes.empty()) {
            const OnDevice on(e.device);
            e.orig_bytes.resize(nbytes);
            if (!strata::gpu::copy(e.orig_bytes.data(), e.dev_ptr, nbytes)) {
                e.orig_bytes.clear();
                err = std::string("wss: snapshot failed for ") + e.name + ": " + strata::gpu::last_error();
                return false;
            }
        }
    }

    auto rollback_to_orig = [&]() -> bool {
        bool ok = true;
        std::set<int> rb_devs;
        for (const Entry& e : entries_) {
            if (e.orig_bytes.empty()) continue;
            const OnDevice on(e.device);
            if (!strata::gpu::copy(e.dev_ptr, e.orig_bytes.data(), e.orig_bytes.size())) ok = false;
            rb_devs.insert(e.device);
        }
        for (int dev : rb_devs) {
            const OnDevice on(dev);
            if (!strata::gpu::device_sync()) ok = false;
        }
        return ok;
    };

    auto handle_write_failure = [&]() -> bool {
        if (changed != nullptr) *changed = true;
        if (rollback_to_orig()) {
            active_ = false;
            dirty_ = false;
            cur_scale_ = 0.0f;
            cur_seed_ = 0;
        } else {
            corrupted_ = true;
            err += " (rollback to original norm weights also failed)";
        }
        return false;
    };

    dirty_ = true;
    if (changed != nullptr) *changed = true;

    if (eff == 0.0f) {
        for (const Entry& e : entries_) {
            const OnDevice on(e.device);
            if (!strata::gpu::copy(e.dev_ptr, e.orig_bytes.data(), e.orig_bytes.size())) {
                err = std::string("wss: restore failed for ") + e.name + ": " + strata::gpu::last_error();
                return handle_write_failure();
            }
            touched_devs.insert(e.device);
        }
        for (int dev : touched_devs) {
            const OnDevice on(dev);
            if (!strata::gpu::device_sync()) {
                err = std::string("wss: restore sync failed: ") + strata::gpu::last_error();
                return handle_write_failure();
            }
        }
        active_ = false;
        dirty_ = false;
        cur_scale_ = 0.0f;
        cur_seed_ = 0;
        return true;
    }

    constexpr double kTwoPi = 6.28318530717958647692;
    std::vector<uint8_t> scratch;
    for (size_t idx = 0; idx < entries_.size(); ++idx) {
        const Entry& e = entries_[idx];
        const size_t elem_bytes = e.fmt == NormFormat::BF16 ? sizeof(uint16_t) : sizeof(float);
        const size_t nbytes = e.n_elem * elem_bytes;
        scratch.resize(nbytes);
        // Deterministic seed derived solely from (seed, tensor name) so single-GPU, layer-split, and TP ranks match.
        uint64_t rng = seed ^ fnv1a64(e.name);
        (void) splitmix64(rng);
        for (size_t i = 0; i < e.n_elem; i += 2) {
            const double u1 = std::max(1e-12, uniform01(rng));
            const double u2 = uniform01(rng);
            const double mag = std::sqrt(-2.0 * std::log(u1));
            const float z[2] = {static_cast<float>(mag * std::cos(kTwoPi * u2)),
                                static_cast<float>(mag * std::sin(kTwoPi * u2))};
            for (size_t j = 0; j < 2 && i + j < e.n_elem; ++j) {
                const size_t k = i + j;
                float w = 0.0f;
                if (e.fmt == NormFormat::BF16) {
                    uint16_t raw = 0;
                    std::memcpy(&raw, e.orig_bytes.data() + k * sizeof(uint16_t), sizeof(uint16_t));
                    w = bf16_to_f32(raw);
                } else {
                    std::memcpy(&w, e.orig_bytes.data() + k * sizeof(float), sizeof(float));
                }
                const float delta = eff * z[j];
                const float wp = e.zero_centered ? (w + delta * (1.0f + w)) : (w * (1.0f + delta));
                if (e.fmt == NormFormat::BF16) {
                    const uint16_t out_b = f32_to_bf16(wp);
                    std::memcpy(scratch.data() + k * sizeof(uint16_t), &out_b, sizeof(uint16_t));
                } else {
                    std::memcpy(scratch.data() + k * sizeof(float), &wp, sizeof(float));
                }
            }
        }
        const OnDevice on(e.device);
        if (!strata::gpu::copy(e.dev_ptr, scratch.data(), nbytes)) {
            err = std::string("wss: upload failed for ") + e.name + ": " + strata::gpu::last_error();
            return handle_write_failure();
        }
        touched_devs.insert(e.device);
    }
    for (int dev : touched_devs) {
        const OnDevice on(dev);
        if (!strata::gpu::device_sync()) {
            err = std::string("wss: upload sync failed: ") + strata::gpu::last_error();
            return handle_write_failure();
        }
    }
    active_ = true;
    dirty_ = false;
    cur_scale_ = eff;
    cur_seed_ = seed;
    return true;
}

int32_t flex_combine_and_sample(const float* z_pos, const float* z_neg, int n_vocab, float flex_lambda,
                                float flex_alpha, const float* logit_bias, const uint32_t* allowed_mask,
                                const int32_t* hist, int n_hist, const strata::kernels::SamplerParams& sp,
                                uint64_t rng_step, float* z_out) {
    if (z_pos == nullptr || n_vocab <= 0) return 0;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> buf;
    float* z = z_out;
    if (z == nullptr) {
        buf.resize(static_cast<size_t>(n_vocab));
        z = buf.data();
    }
    float max_pos = neg_inf;
    for (int v = 0; v < n_vocab; ++v) {
        if (std::isfinite(z_pos[v]) && z_pos[v] > max_pos) max_pos = z_pos[v];
    }
    const bool use_flex = z_neg != nullptr && std::isfinite(flex_lambda) && flex_lambda > 0.0f &&
                          std::isfinite(max_pos);
    const float cutoff = (use_flex && std::isfinite(flex_alpha) && flex_alpha > 0.0f)
                             ? (max_pos + std::log(std::clamp(flex_alpha, 1e-9f, 1.0f)))
                             : neg_inf;
    for (int v = 0; v < n_vocab; ++v) {
        float val = z_pos[v];
        if (use_flex && val >= cutoff && std::isfinite(z_neg[v])) {
            val = (1.0f + flex_lambda) * val - flex_lambda * z_neg[v];
        }
        if (logit_bias != nullptr) val += logit_bias[v];
        z[v] = val;
    }

    // Apply standard llama.cpp / XeStrata repetition, frequency, and presence penalties over trailing history.
    if (hist != nullptr && n_hist > 0 && sp.penalty_last_n > 0 &&
        (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f)) {
        const int take = std::min(n_hist, sp.penalty_last_n);
        const int start = n_hist - take;
        std::vector<std::pair<int32_t, int>> counts;
        counts.reserve(static_cast<size_t>(std::min(take, 256)));
        for (int i = start; i < n_hist; ++i) {
            const int32_t id = hist[i];
            if (id < 0 || id >= n_vocab) continue;
            bool found = false;
            for (auto& kv : counts) {
                if (kv.first == id) {
                    ++kv.second;
                    found = true;
                    break;
                }
            }
            if (!found) counts.emplace_back(id, 1);
        }
        for (const auto& [id, cnt] : counts) {
            float val = z[id];
            if (!std::isfinite(val)) continue;
            if (sp.penalty_repeat != 1.0f) {
                val = val > 0.0f ? (val / sp.penalty_repeat) : (val * sp.penalty_repeat);
            }
            val -= static_cast<float>(cnt) * sp.penalty_freq + sp.penalty_present;
            z[id] = val;
        }
    }

    if (allowed_mask != nullptr) {
        bool any_allowed = false;
        for (int v = 0; v < n_vocab; ++v) {
            if ((allowed_mask[v >> 5] & (1U << (v & 31))) != 0U) {
                any_allowed = true;
                break;
            }
        }
        if (any_allowed) {
            for (int v = 0; v < n_vocab; ++v) {
                if ((allowed_mask[v >> 5] & (1U << (v & 31))) == 0U) z[v] = neg_inf;
            }
        }
    }

    // Greedy or degenerate temperature / top_k == 1.
    if (sp.greedy || !(sp.temperature > 0.0f) || sp.top_k == 1) {
        int32_t best_id = 0;
        float best_val = neg_inf;
        for (int v = 0; v < n_vocab; ++v) {
            if (z[v] > best_val) {
                best_val = z[v];
                best_id = v;
            }
        }
        return best_id;
    }

    // Sampled path matching XeStrata's sampler chain: top_k -> top_p -> min_p -> temperature -> pick.
    const int k_cap = (sp.top_k > 0 && sp.top_k < 64) ? sp.top_k : 64;
    const int keep_k = std::min(n_vocab, k_cap);
    std::vector<int32_t> idx(static_cast<size_t>(n_vocab));
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + keep_k, idx.end(), [&](int32_t a, int32_t b) {
        const bool fa = std::isfinite(z[a]), fb = std::isfinite(z[b]);
        if (fa != fb) return fa;
        return z[a] > z[b];
    });
    idx.resize(static_cast<size_t>(keep_k));
    while (idx.size() > 1 && !std::isfinite(z[idx.back()])) idx.pop_back();
    if (idx.size() <= 1 || !std::isfinite(z[idx[0]])) return idx.empty() ? 0 : idx[0];

    const float zmax0 = z[idx[0]];
    std::vector<float> probs(idx.size(), 0.0f);
    double sum = 0.0;
    for (size_t i = 0; i < idx.size(); ++i) {
        const float p = std::exp(z[idx[i]] - zmax0);
        probs[i] = p;
        sum += static_cast<double>(p);
    }
    if (sum > 0.0) {
        for (float& p : probs) p = static_cast<float>(static_cast<double>(p) / sum);
    }

    size_t n_surv = idx.size();
    const size_t min_keep = static_cast<size_t>(std::max(1, sp.min_keep));
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        size_t cut = n_surv;
        for (size_t i = 0; i < n_surv; ++i) {
            cum += static_cast<double>(probs[i]);
            if (cum >= static_cast<double>(sp.top_p) && i + 1 >= min_keep) {
                cut = i + 1;
                break;
            }
        }
        n_surv = cut;
    }
    if (sp.min_p > 0.0f && n_surv > min_keep) {
        const float thresh = sp.min_p * probs[0];
        size_t cut = min_keep;
        while (cut < n_surv && probs[cut] >= thresh) ++cut;
        n_surv = cut;
    }

    // Apply temperature to surviving candidates and draw deterministically.
    const float inv_t = 1.0f / sp.temperature;
    double tsum = 0.0;
    for (size_t i = 0; i < n_surv; ++i) {
        const float p = std::exp((z[idx[i]] - zmax0) * inv_t);
        probs[i] = p;
        tsum += static_cast<double>(p);
    }
    if (!(tsum > 0.0)) return idx[0];
    uint64_t rng = sp.seed ^ (0x517cc1b727220a95ULL * (rng_step + 1ULL));
    const double u = uniform01(rng) * tsum;
    double acc = 0.0;
    for (size_t i = 0; i < n_surv; ++i) {
        acc += static_cast<double>(probs[i]);
        if (u <= acc) return idx[i];
    }
    return idx[n_surv - 1];
}

}  // namespace strata::core
