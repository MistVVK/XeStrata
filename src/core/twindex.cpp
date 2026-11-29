// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/twindex.cpp - shared Twindex configuration, .twx fit loader, and VRAM/host lifecycle manager.
#include "strata/core/twindex.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace strata::core {
namespace {

namespace k = strata::kernels;

constexpr size_t kTwxHeaderBytes = 64;
constexpr uint32_t kTwxVersion = 1;

std::string to_lower(const char* s) {
    std::string out;
    if (!s) return out;
    for (; *s != '\0'; ++s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*s))));
    return out;
}

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

std::string hex_of(const uint8_t* p, size_t n) {
    static const char kHex[] = "0123456789abcdef";
    std::string s(n * 2, '0');
    for (size_t i = 0; i < n; ++i) {
        s[2 * i] = kHex[p[i] >> 4];
        s[2 * i + 1] = kHex[p[i] & 0x0fu];
    }
    return s;
}

uint64_t align_up64(uint64_t x, uint64_t a = 64) {
    return (x + a - 1) & ~(a - 1);
}

int64_t round_hot_cap(int64_t v) {
    if (v <= 0) return 0;
    if (v < 512) return 512;
    if (v > 16384) return 16384;
    int64_t p = 512;
    while (p < v && p < 16384) p <<= 1;
    return p;
}

std::string resolve_twx_path(const TwindexConfig& cfg, const std::string& sha256, std::string& err) {
    namespace fs = std::filesystem;
    const std::string low = to_lower(cfg.spec.c_str());
    const bool is_auto = (low == "1" || low == "on" || low == "true" || low == "auto");
    const std::string fname = sha256 + ".twx";

    auto try_dir = [&](const fs::path& d) -> std::string {
        std::error_code ec;
        const fs::path p = d / fname;
        if (fs::is_regular_file(p, ec)) return p.string();
        return {};
    };

    if (!is_auto) {
        std::error_code ec;
        const fs::path sp(cfg.spec);
        if (fs::is_directory(sp, ec)) {
            std::string hit = try_dir(sp);
            if (!hit.empty()) return hit;
            err = "no fit file " + (sp / fname).string() + " for indexer SHA-256 " + sha256.substr(0, 12);
            return {};
        }
        if (fs::is_regular_file(sp, ec)) return sp.string();
        err = "fit path does not exist: " + cfg.spec;
        return {};
    }

    std::vector<fs::path> search;
    if (!cfg.dir.empty()) search.emplace_back(cfg.dir);
    search.emplace_back("twindex");
    search.emplace_back("data/twindex");
    for (const fs::path& d : search) {
        std::string hit = try_dir(d);
        if (!hit.empty()) return hit;
    }
    err = "no .twx fit found for indexer SHA-256 " + sha256.substr(0, 12) +
          " (set XESTRATA_TWINDEX=<path-or-dir> or XESTRATA_TWINDEX_DIR=<dir>)";
    return {};
}

}  // namespace

const char* twindex_fmt_name(k::TwindexFmt fmt) {
    switch (fmt) {
        case k::TwindexFmt::Fp16: return "fp16";
        case k::TwindexFmt::Bf16: return "bf16";
        default: return "nvfp4";
    }
}

const TwindexConfig& twindex_config() {
    static const TwindexConfig cfg = [] {
        TwindexConfig c;
        const char* raw = strata::env_get("TWINDEX");
        if (raw != nullptr && raw[0] != '\0') {
            const std::string low = to_lower(raw);
            if (low != "0" && low != "off" && low != "false" && low != "no") {
                c.spec = raw;
            }
        }
        if (const char* d = strata::env_get("TWINDEX_DIR"); d != nullptr && d[0] != '\0') c.dir = d;
        if (const char* f = strata::env_get("TWINDEX_FMT"); f != nullptr && f[0] != '\0') {
            const std::string fl = to_lower(f);
            if (fl == "fp16" || fl == "f16") c.fmt = k::TwindexFmt::Fp16;
            else if (fl == "bf16") c.fmt = k::TwindexFmt::Bf16;
            else if (fl == "nvfp4" || fl == "fp4") c.fmt = k::TwindexFmt::Nvfp4;
            else std::fprintf(stderr, "xestrata: twindex: unknown XESTRATA_TWINDEX_FMT '%s' (using nvfp4)\n", f);
        }
        if (const char* m = strata::env_get("TWINDEX_M"); m != nullptr && m[0] != '\0') {
            const long long v = std::strtoll(m, nullptr, 10);
            if (v > 0) c.cand_m = std::clamp<int64_t>(static_cast<int64_t>(v), 512, 8192);
        }
        if (const char* h = strata::env_get("TWINDEX_HOT"); h != nullptr && h[0] != '\0') {
            const long long v = std::strtoll(h, nullptr, 10);
            c.hot_cap = round_hot_cap(static_cast<int64_t>(v));
        }
        return c;
    }();
    return cfg;
}

bool twindex_load_fit(const std::string& indexer_sha256, int64_t expected_layers, TwindexFit& out, std::string& err) {
    out = TwindexFit{};
    if (indexer_sha256.size() != 64) {
        err = "model indexer SHA-256 could not be computed";
        return false;
    }
    const TwindexConfig& cfg = twindex_config();
    if (!cfg.enabled()) {
        err = "XESTRATA_TWINDEX is disabled";
        return false;
    }
    const std::string path = resolve_twx_path(cfg, indexer_sha256, err);
    if (path.empty()) return false;

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = "cannot open fit file: " + path;
        return false;
    }
    const std::streamoff fsz = ifs.tellg();
    if (fsz < static_cast<std::streamoff>(kTwxHeaderBytes)) {
        err = "truncated fit file: " + path;
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), fsz)) {
        err = "failed reading fit file: " + path;
        return false;
    }

    if (std::memcmp(buf.data(), "TWX1", 4) != 0) {
        err = "bad .twx magic in " + path;
        return false;
    }
    const uint32_t ver = read_u32_le(buf.data() + 4);
    if (ver != kTwxVersion) {
        err = "unsupported .twx version " + std::to_string(ver) + " in " + path;
        return false;
    }
    const std::string file_sha = hex_of(buf.data() + 8, 32);
    if (file_sha != indexer_sha256) {
        err = "indexer SHA-256 mismatch: fit has " + file_sha.substr(0, 12) + "..., model has " +
              indexer_sha256.substr(0, 12) + "...";
        return false;
    }

    const uint32_t n_layers = read_u32_le(buf.data() + 40);
    const uint32_t idx_dim = read_u32_le(buf.data() + 44);
    const uint32_t proj_dim = read_u32_le(buf.data() + 48);
    const uint32_t idx_rot = read_u32_le(buf.data() + 52);
    const uint32_t flags = read_u32_le(buf.data() + 56);

    if (static_cast<int64_t>(n_layers) != expected_layers || idx_dim != k::kTwindexIdxDim ||
        proj_dim != k::kTwindexProjDim || idx_rot != k::kTwindexRotDim) {
        err = "fit geometry mismatch in " + path + " (layers=" + std::to_string(n_layers) + "/" +
              std::to_string(expected_layers) + ", idx_dim=" + std::to_string(idx_dim) +
              ", proj_dim=" + std::to_string(proj_dim) + ", idx_rot=" + std::to_string(idx_rot) + ")";
        return false;
    }

    const size_t mu_bytes = static_cast<size_t>(idx_dim) * sizeof(float);
    const size_t mat_bytes = static_cast<size_t>(proj_dim) * static_cast<size_t>(idx_dim) * sizeof(float);
    const size_t need = kTwxHeaderBytes + static_cast<size_t>(n_layers) * (mu_bytes + 2 * mat_bytes);
    if (buf.size() < need) {
        err = "fit payload truncated in " + path;
        return false;
    }

    out.path = path;
    out.indexer_sha256 = file_sha;
    out.n_layers = static_cast<int64_t>(n_layers);
    out.idx_dim = static_cast<int64_t>(idx_dim);
    out.proj_dim = static_cast<int64_t>(proj_dim);
    out.idx_rot = static_cast<int64_t>(idx_rot);
    out.flags = flags;
    out.mu.resize(n_layers);
    out.proj_a.resize(n_layers);
    out.proj_bt.resize(n_layers);

    size_t off = kTwxHeaderBytes;
    std::vector<float> b_tmp(static_cast<size_t>(idx_dim) * static_cast<size_t>(proj_dim));
    for (uint32_t li = 0; li < n_layers; ++li) {
        out.mu[li].resize(idx_dim);
        std::memcpy(out.mu[li].data(), buf.data() + off, mu_bytes);
        off += mu_bytes;

        out.proj_a[li].resize(static_cast<size_t>(proj_dim) * idx_dim);
        std::memcpy(out.proj_a[li].data(), buf.data() + off, mat_bytes);
        off += mat_bytes;

        std::memcpy(b_tmp.data(), buf.data() + off, mat_bytes);
        off += mat_bytes;
        out.proj_bt[li].resize(static_cast<size_t>(proj_dim) * idx_dim);
        for (uint32_t d = 0; d < idx_dim; ++d)
            for (uint32_t j = 0; j < proj_dim; ++j)
                out.proj_bt[li][static_cast<size_t>(j) * idx_dim + d] = b_tmp[static_cast<size_t>(d) * proj_dim + j];
    }
    return true;
}

TwindexEngine::~TwindexEngine() {
    destroy();
}

void TwindexEngine::destroy() {
    if (arena_ != nullptr) {
        const OnDevice on(device_);
        strata::gpu::free(arena_);
        arena_ = nullptr;
    }
    layers_.clear();
    scratch_ = k::TwindexScratch{};
    ready_ = false;
    vram_bytes_ = 0;
}

bool TwindexEngine::init(const TwindexFit& fit, const std::vector<const float*>& host_pooled_by_layer,
                         int64_t max_blocks, int64_t max_nq, const k::RopeScaling& rope, bool rope_bf16_table,
                         std::string& err, int32_t pos_base, bool log_summary) {
    destroy();
    if (fit.n_layers <= 0 || static_cast<int64_t>(host_pooled_by_layer.size()) != fit.n_layers || max_blocks <= 0 ||
        max_nq <= 0) {
        err = "twindex: invalid init dimensions";
        return false;
    }
    const TwindexConfig& cfg = twindex_config();
    device_ = current_device();
    sha256_ = fit.indexer_sha256;
    max_blocks_ = max_blocks;
    max_nq_ = max_nq;
    cand_m_ = cfg.cand_m;
    hot_cap_ = cfg.hot_cap;
    fmt_ = cfg.fmt;
    rope_ = k::twindex_make_rope_args(rope, k::kTwindexRotDim, rope_bf16_table, pos_base);

    int64_t active_layers = 0;
    for (const float* p : host_pooled_by_layer)
        if (p != nullptr) ++active_layers;
    if (active_layers == 0) {
        err = "twindex: no active layers on this stage";
        return false;
    }

    const uint64_t mu_b = align_up64(static_cast<uint64_t>(k::kTwindexIdxDim) * sizeof(float));
    const uint64_t mat_b =
        align_up64(static_cast<uint64_t>(k::kTwindexProjDim) * k::kTwindexIdxDim * sizeof(float));
    const uint64_t codes_b = k::twindex_codes_bytes(max_blocks, fmt_);
    const uint64_t scales_b = k::twindex_scales_bytes(max_blocks, fmt_);
    const uint64_t hot_k_b =
        hot_cap_ > 0 ? align_up64(static_cast<uint64_t>(hot_cap_) * k::kTwindexIdxDim * sizeof(float)) : 0u;
    const uint64_t hot_t_b = hot_cap_ > 0 ? align_up64(static_cast<uint64_t>(hot_cap_) * sizeof(int32_t)) : 0u;
    const uint64_t hot_rr_b =
        hot_cap_ > 0 ? align_up64(static_cast<uint64_t>(hot_cap_ / k::kTwindexHotWays) * sizeof(int32_t)) : 0u;
    const uint64_t per_layer_b = mu_b + 2 * mat_b + codes_b + scales_b + hot_k_b + 2 * hot_t_b + hot_rr_b;
    const uint64_t scratch_b = align_up64(k::twindex_scratch_bytes(max_nq, max_blocks, cand_m_));
    const uint64_t total_b = static_cast<uint64_t>(active_layers) * per_layer_b + scratch_b + 256u;

    if (!strata::gpu::alloc_device(&arena_, static_cast<size_t>(total_b))) {
        err = std::string("twindex: VRAM allocation failed (") + std::to_string(total_b >> 20) +
              " MiB): " + strata::gpu::last_error();
        return false;
    }
    if (!strata::gpu::memset(arena_, 0, static_cast<size_t>(total_b))) {
        err = std::string("twindex: VRAM zero failed: ") + strata::gpu::last_error();
        destroy();
        return false;
    }

    auto* cur = static_cast<uint8_t*>(arena_);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> void* {
        if (bytes == 0) return nullptr;
        void* r = cur + off;
        off += align_up64(bytes);
        return r;
    };

    layers_.assign(static_cast<size_t>(fit.n_layers), k::TwindexLayerBufs{});
    for (int64_t li = 0; li < fit.n_layers; ++li) {
        const size_t idx = static_cast<size_t>(li);
        if (host_pooled_by_layer[idx] == nullptr) continue;

        auto* d_mu = static_cast<float*>(take(mu_b));
        auto* d_a = static_cast<float*>(take(mat_b));
        auto* d_bt = static_cast<float*>(take(mat_b));
        if (!strata::gpu::copy(d_mu, fit.mu[idx].data(), fit.mu[idx].size() * sizeof(float)) ||
            !strata::gpu::copy(d_a, fit.proj_a[idx].data(), fit.proj_a[idx].size() * sizeof(float)) ||
            !strata::gpu::copy(d_bt, fit.proj_bt[idx].data(), fit.proj_bt[idx].size() * sizeof(float))) {
            err = std::string("twindex: uploading fit weights failed: ") + strata::gpu::last_error();
            destroy();
            return false;
        }

        k::TwindexLayerBufs lb;
        lb.mu = d_mu;
        lb.proj_a = d_a;
        lb.proj_bt = d_bt;
        lb.host_pooled = host_pooled_by_layer[idx];
        lb.codes = take(codes_b);
        lb.scales = static_cast<uint32_t*>(take(scales_b));
        lb.hot_keys = static_cast<float*>(take(hot_k_b));
        lb.hot_tags = static_cast<int32_t*>(take(hot_t_b));
        lb.hot_claim = static_cast<int32_t*>(take(hot_t_b));
        lb.hot_rr = static_cast<int32_t*>(take(hot_rr_b));
        lb.max_blocks = max_blocks;
        lb.hot_cap = hot_cap_;
        lb.fmt = fmt_;
        layers_[idx] = lb;
        k::twindex_reset_hot(lb, nullptr);
    }

    void* sc_base = take(scratch_b);
    k::twindex_scratch_init(max_nq, max_blocks, cand_m_, sc_base, scratch_);
    k::twindex_scratch_reset(scratch_, nullptr);
    vram_bytes_ = total_b;
    ready_ = true;

    if (log_summary) {
        const double vram_mib = static_cast<double>(total_b) / 1048576.0;
        const double native_mib =
            static_cast<double>(active_layers) * static_cast<double>(max_blocks) * 512.0 / 1048576.0;
        const double saved_mib = native_mib - vram_mib;
        std::fprintf(stderr,
                     "xestrata: twindex active (sha=%s, fmt=%s, M=%lld, hot=%lld, layers=%lld/%lld, "
                     "VRAM=%.1f MiB vs %.1f MiB native, saved %.1f MiB, host=%.1f MiB)\n",
                     sha256_.substr(0, 12).c_str(), twindex_fmt_name(fmt_), (long long) cand_m_, (long long) hot_cap_,
                     (long long) active_layers, (long long) fit.n_layers, vram_mib, native_mib, saved_mib, native_mib);
    }
    return true;
}

void TwindexEngine::reset_layer(int64_t qi, void* stream) const {
    if (!has_layer(qi)) return;
    k::twindex_reset_hot(layers_[static_cast<size_t>(qi)], stream);
}

void TwindexEngine::reset_all(void* stream) const {
    if (!ready_) return;
    for (size_t i = 0; i < layers_.size(); ++i)
        if (layers_[i].codes != nullptr) k::twindex_reset_hot(layers_[i], stream);
    k::twindex_scratch_reset(scratch_, stream);
}

void TwindexEngine::compress_range(int64_t qi, int64_t b0, int64_t count, void* stream,
                                   const k::TwindexRopeArgs* rope_override) const {
    if (!has_layer(qi) || count <= 0) return;
    k::twindex_compress_range(layers_[static_cast<size_t>(qi)], b0, count, rope_override ? *rope_override : rope_,
                              stream);
}

void TwindexEngine::compress_prompt_chunk(int64_t qi, int64_t p0, int64_t n_tok, void* stream,
                                          const k::TwindexRopeArgs* rope_override) const {
    if (!has_layer(qi) || n_tok <= 0) return;
    constexpr int64_t kR = 4;
    const int64_t first = (p0 <= kR - 1) ? 0 : (p0 / kR);
    const int64_t last_cell = p0 + n_tok - 1;
    const int64_t hi = (last_cell >= kR - 1) ? ((last_cell - (kR - 1)) / kR) : -1;
    if (hi >= first) compress_range(qi, first, hi - first + 1, stream, rope_override);
}

void TwindexEngine::compress_steps(int64_t qi, const int32_t* pos_dev, int pos_stride, int n_steps, int64_t max_cells,
                                   void* stream, const k::TwindexRopeArgs* rope_override) const {
    if (!has_layer(qi) || n_steps <= 0) return;
    k::twindex_compress_steps(layers_[static_cast<size_t>(qi)], pos_dev, pos_stride, n_steps, max_cells,
                              rope_override ? *rope_override : rope_, stream);
}

void TwindexEngine::compress_steps_layers(const int64_t* qsa_layers, int n_layers, const int32_t* pos_dev,
                                          int pos_stride, int n_steps, int64_t max_cells, void* stream) const {
    if (!ready_ || n_layers <= 0 || n_steps <= 0) return;
    k::TwindexCompressLayers batch;
    for (int i = 0; i < n_layers; ++i) {
        const int64_t qi = qsa_layers[i];
        if (!has_layer(qi)) continue;
        batch.layers[batch.n++] = layers_[static_cast<size_t>(qi)];
        if (batch.n == k::TwindexCompressLayers::kMax) {
            k::twindex_compress_steps_layers(batch, pos_dev, pos_stride, n_steps, max_cells, rope_, stream);
            batch.n = 0;
        }
    }
    if (batch.n > 0)
        k::twindex_compress_steps_layers(batch, pos_dev, pos_stride, n_steps, max_cells, rope_, stream);
}

void TwindexEngine::recompress_all(int64_t n_blocks, void* stream) const {
    if (!ready_) return;
    reset_all(stream);
    if (n_blocks <= 0) return;
    const int64_t nb = std::min(n_blocks, max_blocks_);
    for (size_t i = 0; i < layers_.size(); ++i)
        if (layers_[i].codes != nullptr) k::twindex_compress_range(layers_[i], 0, nb, rope_, stream);
}

void TwindexEngine::select(int64_t qi, const float* dead, const float* q_idx, int32_t* steps_dev, int64_t nq,
                           int64_t cap, bool with_current, const k::QsaShapes& s, int32_t* out_ids, void* stream,
                           int64_t active_blocks, const k::TwindexRopeArgs* rope_override) const {
    if (!has_layer(qi) || nq <= 0) return;
    const k::TwindexLayerBufs& lb = layers_[static_cast<size_t>(qi)];
    const k::TwindexRopeArgs& rp = rope_override ? *rope_override : rope_;
    const int64_t q_stride = s.idx_n_head * s.idx_dim;
    for (int64_t off = 0; off < nq; off += max_nq_) {
        const int64_t sub = std::min(max_nq_, nq - off);
        k::twindex_select(lb, dead, q_idx + off * q_stride, steps_dev + off * k::kStepCount, sub, cap, cand_m_,
                          with_current, s, rp, scratch_, out_ids + off * cap, stream, active_blocks);
    }
}

void TwindexEngine::select_const_steps(int64_t qi, const float* dead, const float* q_idx, const int32_t* steps_dev,
                                       int64_t nq, int64_t cap, const k::QsaShapes& s, int32_t* out_ids, void* stream,
                                       int64_t active_blocks, const k::TwindexRopeArgs* rope_override) const {
    select(qi, dead, q_idx, const_cast<int32_t*>(steps_dev), nq, cap, false, s, out_ids, stream, active_blocks,
           rope_override);
}

}  // namespace strata::core
