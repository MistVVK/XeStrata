// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/twindex.cpp - shared Twindex configuration, .twx fit loader, and VRAM/host lifecycle manager.
#include "strata/core/twindex.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/timed_choice.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace strata::core {
namespace {

namespace k = strata::kernels;

constexpr size_t kTwxHeaderBytes = 64;
constexpr uint32_t kTwxVersion = 1;
constexpr uint64_t kMiB = 1048576ull;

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

struct TwindexLayoutBytes {
    uint64_t mu_b = 0;
    uint64_t mat_b = 0;
    uint64_t codes_b = 0;
    uint64_t scales_b = 0;
    uint64_t hot_k_b = 0;
    uint64_t hot_t_b = 0;
    uint64_t hot_rr_b = 0;
    uint64_t per_layer_b = 0;
    uint64_t scratch_b = 0;
    uint64_t total_b = 0;
};

TwindexLayoutBytes compute_layout_bytes(int64_t active_layers, int64_t max_blocks, int64_t max_nq,
                                        k::TwindexFmt fmt, int64_t cand_m, int64_t hot_cap) {
    TwindexLayoutBytes b;
    if (active_layers <= 0 || max_blocks <= 0 || max_nq <= 0) return b;
    b.mu_b = align_up64(static_cast<uint64_t>(k::kTwindexIdxDim) * sizeof(float));
    b.mat_b = align_up64(static_cast<uint64_t>(k::kTwindexProjDim) * k::kTwindexIdxDim * sizeof(float));
    b.codes_b = k::twindex_codes_bytes(max_blocks, fmt);
    b.scales_b = k::twindex_scales_bytes(max_blocks, fmt);
    b.hot_k_b = hot_cap > 0 ? align_up64(static_cast<uint64_t>(hot_cap) * k::kTwindexIdxDim * sizeof(float)) : 0u;
    b.hot_t_b = hot_cap > 0 ? align_up64(static_cast<uint64_t>(hot_cap) * sizeof(int32_t)) : 0u;
    b.hot_rr_b =
        hot_cap > 0 ? align_up64(static_cast<uint64_t>(hot_cap / k::kTwindexHotWays) * sizeof(int32_t)) : 0u;
    b.per_layer_b = b.mu_b + 2 * b.mat_b + b.codes_b + b.scales_b + b.hot_k_b + 2 * b.hot_t_b + b.hot_rr_b;
    b.scratch_b = align_up64(k::twindex_scratch_bytes(max_nq, max_blocks, cand_m));
    b.total_b = static_cast<uint64_t>(active_layers) * b.per_layer_b + b.scratch_b + 256u;
    return b;
}

std::string resolve_twx_path(const TwindexConfig& cfg, const std::string& sha256,
                             const std::vector<std::string>& model_hints, std::string& err, bool& not_found) {
    namespace fs = std::filesystem;
    not_found = false;
    const std::string low = to_lower(cfg.spec.c_str());
    const bool search_dirs = cfg.auto_mode() || (low == "1" || low == "on" || low == "true" || low == "auto");
    const std::string fname = sha256 + ".twx";

    auto try_dir = [&](const fs::path& d) -> std::string {
        if (d.empty()) return {};
        std::error_code ec;
        const fs::path p = d / fname;
        if (fs::is_regular_file(p, ec)) return p.string();
        return {};
    };

    if (!search_dirs) {
        std::error_code ec;
        const fs::path sp(cfg.spec);
        if (fs::is_directory(sp, ec)) {
            std::string hit = try_dir(sp);
            if (!hit.empty()) return hit;
            not_found = true;
            err = "no fit file " + (sp / fname).string() + " for indexer SHA-256 " + sha256.substr(0, 12);
            return {};
        }
        if (fs::is_regular_file(sp, ec)) return sp.string();
        not_found = true;
        err = "fit path does not exist: " + cfg.spec;
        return {};
    }

    std::vector<fs::path> search;
    auto push_unique = [&](const fs::path& d) {
        if (d.empty()) return;
        const fs::path norm = d.lexically_normal();
        for (const fs::path& existing : search)
            if (existing == norm) return;
        search.push_back(norm);
    };

    if (!cfg.dir.empty()) push_unique(fs::path(cfg.dir));
    for (const std::string& hint : model_hints) {
        if (hint.empty()) continue;
        std::error_code ec;
        const fs::path hp(hint);
        const fs::path d = fs::is_directory(hp, ec) ? hp : hp.parent_path();
        if (d.empty()) continue;
        // Standard XeStrata <data> layout: <data>/models/<subdir>/model.gguf, <data>/models/model.gguf,
        // and <data>/packs/<pack>/ -> all reach <data>/models/twindex/.
        push_unique(d / "twindex");
        const fs::path p1 = d.parent_path();
        if (!p1.empty() && p1 != d) {
            push_unique(p1 / "twindex");
            push_unique(p1 / "models" / "twindex");
            const fs::path p2 = p1.parent_path();
            if (!p2.empty() && p2 != p1) {
                push_unique(p2 / "models" / "twindex");
                push_unique(p2 / "twindex");
            }
        }
        push_unique(d / "models" / "twindex");
    }
    push_unique(fs::path("models") / "twindex");
    push_unique(fs::path("twindex"));
    push_unique(fs::path("data") / "twindex");
    push_unique(fs::path("data") / "models" / "twindex");

    for (const fs::path& d : search) {
        std::string hit = try_dir(d);
        if (!hit.empty()) return hit;
    }
    not_found = true;
    err = "no .twx fit found for indexer SHA-256 " + sha256.substr(0, 12) +
          " (place it in <data>/models/twindex/ or set XESTRATA_TWINDEX_DIR=<dir>)";
    return {};
}

uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float rand_sym(uint32_t& state) {
    const uint32_t u = xorshift32(state);
    return (static_cast<float>(u & 0xFFFFu) / 32767.5f) - 1.0f;
}

int64_t solve_breakeven(int64_t x1, double nat1, double tw1, int64_t x2, double nat2, double tw2, int64_t floor_b) {
    if (x2 <= x1 || nat1 <= 0.0 || nat2 <= 0.0 || tw1 <= 0.0 || tw2 <= 0.0) return kTwindexNeverBlocks;
    constexpr double kMargin = 1.02;
    const double dx = static_cast<double>(x2 - x1);
    const double bn = (nat2 - nat1) / dx;
    const double bt = (tw2 - tw1) * kMargin / dx;
    const double db = bn - bt;
    if (db <= 1e-9) {
        if (tw1 * 1.05 < nat1 && tw2 * 1.05 < nat2) return floor_b;
        return kTwindexNeverBlocks;
    }
    const double beq = static_cast<double>(x1) + (tw1 * kMargin - nat1) / db;
    if (!std::isfinite(beq) || beq > 1048576.0) return kTwindexNeverBlocks;
    if (beq <= static_cast<double>(floor_b)) return floor_b;
    return static_cast<int64_t>(std::ceil(beq));
}

std::string fmt_thr(int64_t b) {
    if (b >= kTwindexNeverBlocks) return "inf";
    return std::to_string(static_cast<long long>(b));
}

struct CalibKey {
    int fmt = 0;
    int64_t cand_m = 0;
    int64_t hot_cap = 0;
    int64_t idx_rot = 0;
    int sink_blocks = 0;
    int local_blocks = 0;
    bool with_current = false;
    bool native_use_rows = false;
    bool operator<(const CalibKey& o) const {
        return std::tie(fmt, cand_m, hot_cap, idx_rot, sink_blocks, local_blocks, with_current, native_use_rows) <
               std::tie(o.fmt, o.cand_m, o.hot_cap, o.idx_rot, o.sink_blocks, o.local_blocks, o.with_current,
                        o.native_use_rows);
    }
};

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
        c.mode = TwindexMode::Auto;
        const char* raw = strata::env_get("TWINDEX");
        if (raw != nullptr && raw[0] != '\0') {
            const std::string low = to_lower(raw);
            if (low == "0" || low == "off" || low == "false" || low == "no") {
                c.mode = TwindexMode::Off;
            } else if (low == "auto") {
                c.mode = TwindexMode::Auto;
            } else {
                c.mode = TwindexMode::ForceOn;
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
            if (v > 0) {
                c.cand_m = std::clamp<int64_t>(static_cast<int64_t>(v), 512, 8192);
                c.cand_m_explicit = true;
            }
        }
        if (const char* h = strata::env_get("TWINDEX_HOT"); h != nullptr && h[0] != '\0') {
            const long long v = std::strtoll(h, nullptr, 10);
            c.hot_cap = round_hot_cap(static_cast<int64_t>(v));
        }
        if (const char* nf = strata::env_get("TWINDEX_NATIVE_FIRST"); nf != nullptr && nf[0] != '\0') {
            const long long v = std::strtoll(nf, nullptr, 10);
            if (v > 0) c.native_first = static_cast<int64_t>(v);
        }
        return c;
    }();
    return cfg;
}

bool twindex_load_fit(const std::string& indexer_sha256, int64_t expected_layers, TwindexFit& out, std::string& err,
                      const std::vector<std::string>& model_hints, bool* not_found) {
    out = TwindexFit{};
    if (not_found != nullptr) *not_found = false;
    if (indexer_sha256.size() != 64) {
        err = "model indexer SHA-256 could not be computed";
        return false;
    }
    const TwindexConfig& cfg = twindex_config();
    if (!cfg.enabled()) {
        err = "XESTRATA_TWINDEX is disabled";
        return false;
    }
    bool missing = false;
    const std::string path = resolve_twx_path(cfg, indexer_sha256, model_hints, err, missing);
    if (path.empty()) {
        if (not_found != nullptr) *not_found = missing;
        return false;
    }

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
        proj_dim != k::kTwindexProjDim || (idx_rot != k::kTwindexRotDim && idx_rot != 0)) {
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

int64_t TwindexCalibration::vram_threshold(int64_t nq) const {
    if (!valid) return kTwindexNeverBlocks;
    const int64_t clamped = std::clamp<int64_t>(nq, 1, k::kTwindexMaxBatch);
    return vram_breakeven[clamped];
}

int64_t TwindexCalibration::host_threshold(int64_t nq) const {
    if (!valid) return 0;
    const int64_t clamped = std::clamp<int64_t>(nq, 1, k::kTwindexMaxBatch);
    return host_breakeven[clamped];
}

uint64_t twindex_native_pooled_bytes(int64_t active_layers, int64_t max_blocks) {
    if (active_layers <= 0 || max_blocks <= 0) return 0;
    return static_cast<uint64_t>(active_layers) * static_cast<uint64_t>(max_blocks) *
           static_cast<uint64_t>(k::kTwindexIdxDim) * sizeof(float);
}

uint64_t twindex_estimate_vram_bytes(int64_t active_layers, int64_t max_blocks, int64_t max_nq,
                                     const TwindexConfig& cfg, int64_t idx_rot) {
    return compute_layout_bytes(active_layers, max_blocks, max_nq, cfg.fmt, cfg.effective_cand_m(idx_rot),
                                cfg.hot_cap)
        .total_b;
}

TwindexCalibration twindex_calibrate(bool with_current, bool native_use_rows, const k::RopeScaling& rope,
                                     bool rope_bf16_table, const TwindexFit& fit, void* stream, int sink_blocks,
                                     int local_blocks) {
    TwindexCalibration out;
    if (fit.n_layers <= 0 || fit.mu.empty() || fit.proj_a.empty() || fit.proj_bt.empty()) return out;
    if (timing_depth != 0 || (stream != nullptr && strata::gpu::is_capturing(stream))) return out;

    const TwindexConfig& cfg = twindex_config();
    const int64_t cand_m = cfg.effective_cand_m(fit.idx_rot);
    const int dev = current_device();
    static TimedCache<int, CalibKey, TwindexCalibration> cache;
    const CalibKey key{static_cast<int>(cfg.fmt), cand_m, cfg.hot_cap, fit.idx_rot, sink_blocks, local_blocks,
                       with_current, native_use_rows};
    if (const auto hit = cache.get(dev, key)) return *hit;

    struct DepthGuard {
        DepthGuard() { ++timing_depth; }
        ~DepthGuard() { --timing_depth; }
    } depth_guard;

    // Derive calibration block counts from device free memory (hardware-independent).
    size_t free_b = 0, total_b = 0;
    const bool mem_ok = strata::gpu::mem_info(&free_b, &total_b) && free_b > 0;
    if (mem_ok && free_b < 64ull * kMiB) return out;

    int64_t b1 = std::max<int64_t>(8192, cand_m + 2048);
    int64_t b2 = std::max<int64_t>(32768, b1 * 2);
    if (mem_ok && free_b < 192ull * kMiB) {
        b1 = std::max<int64_t>(4096, cand_m + 1024);
        b2 = std::max<int64_t>(16384, b1 * 2);
    }
    int64_t hb1 = std::max<int64_t>(2048, cand_m + 512);
    int64_t hb2 = std::max<int64_t>(b1, hb1 * 2);
    if (hb2 > b2) hb2 = b2;
    if (hb1 >= hb2) hb1 = std::max<int64_t>(cand_m + 256, hb2 / 2);

    // Cycle across enough native VRAM pooled-key copies (~64 MiB at b2=32768) to exceed GPU L2/L3 caches
    // (24-36 MiB on discrete GPUs), matching real multi-layer VRAM streaming instead of L2-cached single-layer replays.
    const int n_vram_slots = (!mem_ok || free_b >= 384ull * kMiB) ? 4 : (free_b >= 192ull * kMiB ? 2 : 1);
    constexpr int64_t kMaxNq = k::kTwindexMaxBatch;  // 4
    constexpr int64_t kCap = 2052;
    constexpr size_t kQStride = static_cast<size_t>(k::kTwindexHeads) * static_cast<size_t>(k::kTwindexIdxDim);
    const k::QsaShapes qs = k::qsa_real_shapes();
    const TwindexLayoutBytes lay = compute_layout_bytes(1, b2, kMaxNq, cfg.fmt, cand_m, cfg.hot_cap);
    const uint64_t pooled_b = align_up64(static_cast<uint64_t>(b2) * static_cast<uint64_t>(k::kTwindexIdxDim) * 4u);
    const uint64_t vram_pooled_total_b = static_cast<uint64_t>(n_vram_slots) * pooled_b;
    const uint64_t dead_b = align_up64(static_cast<uint64_t>(k::kTwindexIdxDim) * 4u);
    const uint64_t q_b = align_up64(static_cast<uint64_t>(kMaxNq) * kQStride * 4u);
    const uint64_t steps_b =
        align_up64(static_cast<uint64_t>(4) * static_cast<uint64_t>(kMaxNq) * static_cast<uint64_t>(k::kStepCount) * 4u);
    const uint64_t scores_b = align_up64(static_cast<uint64_t>(kMaxNq) * static_cast<uint64_t>(b2) * 4u);
    const uint64_t ids_b = align_up64(static_cast<uint64_t>(kMaxNq) * static_cast<uint64_t>(kCap) * 4u);
    const uint64_t total_dev_b = lay.total_b + vram_pooled_total_b + dead_b + q_b + steps_b + scores_b + ids_b + 512u;

    struct CalibScope {
        strata::gpu::Stream cs = nullptr;
        void* dev_arena = nullptr;
        void* host_pooled = nullptr;
        ~CalibScope() {
            if (cs != nullptr) {
                strata::gpu::stream_sync(cs);
                strata::gpu::stream_destroy(cs);
            }
            if (dev_arena != nullptr) strata::gpu::free(dev_arena);
            if (host_pooled != nullptr) strata::gpu::free(host_pooled);
        }
    } scope;

    scope.cs = strata::gpu::stream_create();
    if (scope.cs == nullptr) return out;
    if (!strata::gpu::alloc_device(&scope.dev_arena, static_cast<size_t>(total_dev_b))) return out;
    if (!strata::gpu::memset(scope.dev_arena, 0, static_cast<size_t>(total_dev_b))) return out;
    void* host_dev_ptr = nullptr;
    if (!strata::gpu::alloc_host(&scope.host_pooled, static_cast<size_t>(pooled_b)) ||
        !strata::gpu::device_pointer(&host_dev_ptr, scope.host_pooled))
        return out;

    auto* cur = static_cast<uint8_t*>(scope.dev_arena);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> void* {
        if (bytes == 0) return nullptr;
        void* r = cur + off;
        off += align_up64(bytes);
        return r;
    };

    auto* d_mu = static_cast<float*>(take(lay.mu_b));
    auto* d_a = static_cast<float*>(take(lay.mat_b));
    auto* d_bt = static_cast<float*>(take(lay.mat_b));
    if (!strata::gpu::copy(d_mu, fit.mu[0].data(), fit.mu[0].size() * sizeof(float)) ||
        !strata::gpu::copy(d_a, fit.proj_a[0].data(), fit.proj_a[0].size() * sizeof(float)) ||
        !strata::gpu::copy(d_bt, fit.proj_bt[0].data(), fit.proj_bt[0].size() * sizeof(float)))
        return out;

    k::TwindexLayerBufs lb;
    lb.mu = d_mu;
    lb.proj_a = d_a;
    lb.proj_bt = d_bt;
    lb.host_pooled = static_cast<const float*>(host_dev_ptr);
    lb.codes = take(lay.codes_b);
    lb.scales = static_cast<uint32_t*>(take(lay.scales_b));
    lb.hot_keys = static_cast<float*>(take(lay.hot_k_b));
    lb.hot_tags = static_cast<int32_t*>(take(lay.hot_t_b));
    lb.hot_claim = static_cast<int32_t*>(take(lay.hot_t_b));
    lb.hot_rr = static_cast<int32_t*>(take(lay.hot_rr_b));
    lb.max_blocks = b2;
    lb.hot_cap = cfg.hot_cap;
    lb.fmt = cfg.fmt;

    k::TwindexScratch sc;
    k::twindex_scratch_init(kMaxNq, b2, cand_m, take(lay.scratch_b), sc);
    auto* d_vram_pooled = static_cast<float*>(take(vram_pooled_total_b));
    auto* d_dead = static_cast<float*>(take(dead_b));
    auto* d_q = static_cast<float*>(take(q_b));
    auto* d_steps = static_cast<int32_t*>(take(steps_b));
    auto* d_scores = static_cast<float*>(take(scores_b));
    auto* d_ids = static_cast<int32_t*>(take(ids_b));

    // Populate realistic pooled keys with heavy-tailed salient + band + background blocks so the 10-bit
    // histogram and band-only rescore match live attention distributions (avoiding a flat tie plateau).
    uint32_t rng = 0x5A17C39Du;
    constexpr int kProtos = 256;
    std::vector<float> protos(static_cast<size_t>(kProtos) * static_cast<size_t>(k::kTwindexIdxDim), 0.0f);
    for (int p = 0; p < kProtos; ++p) {
        const float amp = (p < 2) ? 2.8f : (p < 10) ? 1.5f : 0.60f;
        float* row = protos.data() + static_cast<size_t>(p) * static_cast<size_t>(k::kTwindexIdxDim);
        for (int d = 0; d < k::kTwindexIdxDim; ++d) row[d] = rand_sym(rng) * amp;
    }
    auto* hp = static_cast<float*>(scope.host_pooled);
    for (int64_t b = 0; b < b2; ++b) {
        const int p = static_cast<int>(xorshift32(rng) & (kProtos - 1));
        const float gain = 0.85f + 0.30f * (static_cast<float>(xorshift32(rng) & 1023u) / 1023.0f);
        const float* src = protos.data() + static_cast<size_t>(p) * static_cast<size_t>(k::kTwindexIdxDim);
        float* dst = hp + static_cast<size_t>(b) * static_cast<size_t>(k::kTwindexIdxDim);
        for (int d = 0; d < k::kTwindexIdxDim; ++d) dst[d] = src[d] * gain;
    }
    const size_t pooled_copy_b = static_cast<size_t>(b2) * static_cast<size_t>(k::kTwindexIdxDim) * 4u;
    const size_t vram_slot_floats = static_cast<size_t>(pooled_b / sizeof(float));
    for (int sl = 0; sl < n_vram_slots; ++sl) {
        if (!strata::gpu::copy(d_vram_pooled + static_cast<size_t>(sl) * vram_slot_floats, hp, pooled_copy_b))
            return out;
    }
    if (!strata::gpu::copy(d_dead, protos.data(), static_cast<size_t>(k::kTwindexIdxDim) * 4u)) return out;

    // Correlated speculative query window: adjacent draft tokens share ~80-85% of candidate blocks (matching live MTP).
    std::vector<float> h_q(static_cast<size_t>(kMaxNq) * kQStride, 0.0f);
    std::vector<float> q_base(kQStride, 0.0f);
    for (int h = 0; h < k::kTwindexHeads; ++h) {
        const float* pat = protos.data() + static_cast<size_t>(h & 1) * static_cast<size_t>(k::kTwindexIdxDim);
        for (int d = 0; d < k::kTwindexIdxDim; ++d)
            q_base[static_cast<size_t>(h) * static_cast<size_t>(k::kTwindexIdxDim) + static_cast<size_t>(d)] =
                0.75f * pat[d] + 0.25f * rand_sym(rng);
    }
    for (int64_t qi = 0; qi < kMaxNq; ++qi) {
        float* dst = h_q.data() + static_cast<size_t>(qi) * kQStride;
        for (size_t i = 0; i < kQStride; ++i) dst[i] = q_base[i] + 0.14f * rand_sym(rng);
    }
    if (!strata::gpu::copy(d_q, h_q.data(), h_q.size() * sizeof(float))) return out;

    const int64_t blk_pts[4] = {b1, b2, hb1, hb2};
    std::vector<int32_t> h_steps(static_cast<size_t>(4) * static_cast<size_t>(kMaxNq) * k::kStepCount, 0);
    for (int p = 0; p < 4; ++p) {
        for (int64_t qi = 0; qi < kMaxNq; ++qi) {
            const int64_t pos = (blk_pts[p] - 2) * 4 + qi;
            k::qsa_step_fill(h_steps.data() + (static_cast<size_t>(p) * static_cast<size_t>(kMaxNq) +
                                               static_cast<size_t>(qi)) *
                                                  k::kStepCount,
                             pos, qs);
        }
    }
    if (!strata::gpu::copy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t))) return out;

    const k::TwindexRopeArgs rope_args =
        k::twindex_make_rope_args(rope, static_cast<int>(fit.idx_rot), rope_bf16_table, 0);
    try {
        k::twindex_reset_hot(lb, scope.cs);
        k::twindex_scratch_reset(sc, scope.cs);
        k::twindex_compress_range(lb, 0, b2, rope_args, scope.cs);
    } catch (const std::exception&) {
        return out;
    }
    if (!strata::gpu::stream_sync(scope.cs)) return out;

    auto step_ptr = [&](int pt_idx) -> int32_t* {
        return d_steps + static_cast<size_t>(pt_idx) * static_cast<size_t>(kMaxNq) * k::kStepCount;
    };
    auto vram_pooled_ptr = [&](int rep) -> const float* {
        return d_vram_pooled + static_cast<size_t>(rep % n_vram_slots) * vram_slot_floats;
    };

    auto run_native = [&](const float* pooled_ptr, int pt_idx, int64_t nq) {
        int32_t* st = step_ptr(pt_idx);
        if (native_use_rows && nq > 1)
            k::qsa_block_scores_rows(pooled_ptr, d_dead, d_q, st, nq, b2, qs, d_scores, scope.cs);
        else
            k::qsa_block_scores(pooled_ptr, d_dead, d_q, st, nq, b2, qs, d_scores, scope.cs);
        if (with_current)
            k::qsa_block_topk_with_current(d_scores, st, nq, b2, kCap, qs, d_ids, scope.cs);
        else
            k::qsa_block_topk(d_scores, st, nq, b2, kCap, qs, d_ids, scope.cs);
    };
    auto run_tw = [&](int pt_idx, int64_t nq) {
        k::twindex_select(lb, d_dead, d_q, step_ptr(pt_idx), nq, kCap, cand_m, with_current, qs, rope_args, sc,
                          d_ids, scope.cs, 0, sink_blocks, local_blocks);
    };

    // Short clock warm-up so an idle discrete GPU clocks up before measurements start.
    try {
        const auto warm0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - warm0).count() < 0.08) {
            run_native(d_vram_pooled, 0, 1);
            run_tw(0, 1);
            if (!strata::gpu::stream_sync(scope.cs)) return out;
        }
    } catch (const std::exception&) {
        return out;
    }

    constexpr int kReps = 8;
    constexpr int kRounds = 6;  // round 0 warm-up, rounds 1..5 timed (min kept)

    // Interleaved pair timing inside captured graphs (falling back to direct submission if capture is unavailable).
    auto time_pair = [&](const std::function<void(int)>& fn_a, const std::function<void(int)>& fn_b, double& us_a,
                         double& us_b) -> bool {
        us_a = 0.0;
        us_b = 0.0;
        strata::gpu::Graph* ga = nullptr;
        strata::gpu::Graph* gb = nullptr;
        auto capture_one = [&](const std::function<void(int)>& fn, strata::gpu::Graph*& gr) -> bool {
            if (!strata::gpu::begin_capture(scope.cs)) return false;
            bool ok = true;
            try {
                for (int r = 0; r < kReps; ++r) fn(r);
            } catch (const std::exception&) {
                ok = false;
            }
            if (!ok) {
                strata::gpu::abandon_capture(scope.cs);
                return false;
            }
            return strata::gpu::end_capture(scope.cs, &gr);
        };
        const bool graphed = capture_one(fn_a, ga) && capture_one(fn_b, gb);
        if (!graphed) {
            strata::gpu::graph_destroy(ga);
            strata::gpu::graph_destroy(gb);
            ga = nullptr;
            gb = nullptr;
        }
        struct GraphGuard {
            strata::gpu::Graph* a = nullptr;
            strata::gpu::Graph* b = nullptr;
            ~GraphGuard() {
                strata::gpu::graph_destroy(a);
                strata::gpu::graph_destroy(b);
            }
        } gg{ga, gb};

        double min_a = std::numeric_limits<double>::infinity();
        double min_b = std::numeric_limits<double>::infinity();
        for (int round = 0; round < kRounds; ++round) {
            for (int arm = 0; arm < 2; ++arm) {
                const auto t0 = std::chrono::steady_clock::now();
                if (graphed) {
                    if (!strata::gpu::graph_launch(arm == 0 ? ga : gb, scope.cs)) return false;
                } else {
                    try {
                        for (int r = 0; r < kReps; ++r) (arm == 0 ? fn_a : fn_b)(r);
                    } catch (const std::exception&) {
                        return false;
                    }
                }
                if (!strata::gpu::stream_sync(scope.cs)) return false;
                const double us =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
                if (round > 0) {
                    if (arm == 0) min_a = std::min(min_a, us);
                    else min_b = std::min(min_b, us);
                }
            }
        }
        if (!std::isfinite(min_a) || !std::isfinite(min_b)) return false;
        us_a = min_a;
        us_b = min_b;
        return true;
    };

    const int64_t vram_floor = std::max<int64_t>(cand_m + 512, 2048);
    constexpr int64_t kHostFloor = 513;  // immediately past top_k (2048 cells / 4 = 512 blocks)
    out.b1 = b1;
    out.b2 = b2;
    out.vram_breakeven[0] = vram_floor;
    out.host_breakeven[0] = kHostFloor;

    for (int64_t nq = 1; nq <= kMaxNq; ++nq) {
        double nv1 = 0.0, tw1 = 0.0, nv2 = 0.0, tw2 = 0.0;
        if (!time_pair([&](int r) { run_native(vram_pooled_ptr(r), 0, nq); }, [&](int) { run_tw(0, nq); }, nv1, tw1) ||
            !time_pair([&](int r) { run_native(vram_pooled_ptr(r), 1, nq); }, [&](int) { run_tw(1, nq); }, nv2, tw2))
            return out;

        double nh1 = 0.0, twh1 = 0.0, nh2 = 0.0, twh2 = 0.0;
        if (!time_pair([&](int) { run_native(lb.host_pooled, 2, nq); }, [&](int) { run_tw(2, nq); }, nh1, twh1))
            return out;
        if (hb2 == b1) {
            if (!time_pair([&](int) { run_native(lb.host_pooled, 0, nq); }, [&](int) { run_tw(0, nq); }, nh2, twh2))
                return out;
        } else {
            if (!time_pair([&](int) { run_native(lb.host_pooled, 3, nq); }, [&](int) { run_tw(3, nq); }, nh2, twh2))
                return out;
        }

        out.vram_breakeven[nq] = solve_breakeven(b1, nv1, tw1, b2, nv2, tw2, vram_floor);
        out.host_breakeven[nq] = solve_breakeven(hb1, nh1, twh1, hb2, nh2, twh2, kHostFloor);
        if (nq == 1) {
            out.native_vram_us[0] = nv1;
            out.native_vram_us[1] = nv2;
            out.twindex_us[0] = tw1;
            out.twindex_us[1] = tw2;
        }
    }

    out.valid = true;
    std::fprintf(stderr,
                 "xestrata: twindex calibration (%s, M=%lld, hot=%lld): B_vram*(1..4)=%s/%s/%s/%s, "
                 "B_host*(1..4)=%s/%s/%s/%s blocks (nq=1: %lldK %.1f/%.1f us, %lldK %.1f/%.1f us)\n",
                 twindex_fmt_name(cfg.fmt), static_cast<long long>(cand_m), static_cast<long long>(cfg.hot_cap),
                 fmt_thr(out.vram_breakeven[1]).c_str(), fmt_thr(out.vram_breakeven[2]).c_str(),
                 fmt_thr(out.vram_breakeven[3]).c_str(), fmt_thr(out.vram_breakeven[4]).c_str(),
                 fmt_thr(out.host_breakeven[1]).c_str(), fmt_thr(out.host_breakeven[2]).c_str(),
                 fmt_thr(out.host_breakeven[3]).c_str(), fmt_thr(out.host_breakeven[4]).c_str(),
                 static_cast<long long>(b1 * 4 / 1024), out.native_vram_us[0], out.twindex_us[0],
                 static_cast<long long>(b2 * 4 / 1024), out.native_vram_us[1], out.twindex_us[1]);
    return cache.put(dev, key, out);
}

TwindexStartupDecision twindex_decide_startup(int64_t active_layers, int64_t max_blocks, int64_t max_nq,
                                              uint64_t avail_vram_bytes, bool vram_known, bool with_current,
                                              bool native_use_rows, const k::RopeScaling& rope, bool rope_bf16_table,
                                              const TwindexFit& fit, const char* log_prefix, void* stream,
                                              int sink_blocks, int local_blocks) {
    TwindexStartupDecision dec;
    dec.max_blocks = max_blocks;
    const TwindexConfig& cfg = twindex_config();
    if (!cfg.enabled() || active_layers <= 0 || max_blocks <= 0) return dec;

    dec.native_bytes = twindex_native_pooled_bytes(active_layers, max_blocks);
    dec.twindex_bytes = twindex_estimate_vram_bytes(active_layers, max_blocks, max_nq, cfg, fit.idx_rot);
    dec.saved_bytes = dec.native_bytes > dec.twindex_bytes ? dec.native_bytes - dec.twindex_bytes : 0;

    if (cfg.force_on()) {
        dec.enable = true;
        dec.force_on = true;
        return dec;
    }

    dec.calib = twindex_calibrate(with_current, native_use_rows, rope, rope_bf16_table, fit, stream, sink_blocks,
                                  local_blocks);
    const int64_t b_star1 = dec.calib.valid ? dec.calib.vram_threshold(1) : 12288;
    const bool speed_wins = max_blocks >= b_star1;

    // VRAM pressure relief: enable Twindex even below B_vram*(1) when native pooled keys would either overflow
    // available VRAM or consume a meaningful fraction of tight remaining VRAM (expert cache / KV headroom).
    bool relief = false;
    if (vram_known && dec.saved_bytes > 0) {
        if (dec.native_bytes > avail_vram_bytes && dec.twindex_bytes <= avail_vram_bytes) {
            relief = true;
        } else if (dec.saved_bytes >= 32ull * kMiB) {
            const uint64_t after_native =
                avail_vram_bytes > dec.native_bytes ? avail_vram_bytes - dec.native_bytes : 0;
            if (after_native < 1536ull * kMiB || dec.saved_bytes * 8ull >= after_native) relief = true;
        }
    }
    dec.vram_relief = relief;
    dec.enable = speed_wins || relief;

    const char* who = (log_prefix != nullptr && log_prefix[0] != '\0') ? log_prefix : "xestrata";
    if (!dec.enable) {
        std::fprintf(stderr,
                     "%s: twindex auto: inactive (max_blocks=%lld < B_vram*(1)=%s, VRAM ok; native QSA)\n", who,
                     static_cast<long long>(max_blocks), fmt_thr(b_star1).c_str());
    } else if (!speed_wins && relief) {
        const uint64_t after_native = avail_vram_bytes > dec.native_bytes ? avail_vram_bytes - dec.native_bytes : 0;
        std::fprintf(stderr,
                     "%s: twindex auto: enabled for VRAM relief (saves %.1f MiB, headroom after native %.1f MiB)\n",
                     who, static_cast<double>(dec.saved_bytes) / static_cast<double>(kMiB),
                     static_cast<double>(after_native) / static_cast<double>(kMiB));
    }
    return dec;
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
    calib_ = TwindexCalibration{};
    force_on_ = false;
    vram_relief_ = false;
    ready_ = false;
    vram_bytes_ = 0;
}

int64_t TwindexEngine::runtime_threshold(int64_t nq) const {
    if (force_on_) return 0;
    return calib_.valid ? calib_.host_threshold(nq) : 0;
}

bool TwindexEngine::should_select(int64_t n_kv, int64_t nq, int64_t top_k) const {
    if (!ready_) return false;
    if (force_on_) return true;
    if (n_kv <= top_k) return false;
    const int64_t active_blocks = n_kv / 4;
    return active_blocks >= runtime_threshold(nq);
}

bool TwindexEngine::init(const TwindexFit& fit, const std::vector<const float*>& host_pooled_by_layer,
                         int64_t max_blocks, int64_t max_nq, const k::RopeScaling& rope, bool rope_bf16_table,
                         std::string& err, int32_t pos_base, bool log_summary,
                         const TwindexStartupDecision* decision, int sink_blocks, int local_blocks) {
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
    cand_m_ = cfg.effective_cand_m(fit.idx_rot);
    hot_cap_ = cfg.hot_cap;
    sink_blocks_ = std::max(0, sink_blocks);
    local_blocks_ = std::max(0, local_blocks);
    fmt_ = cfg.fmt;
    force_on_ = decision != nullptr ? decision->force_on : cfg.force_on();
    vram_relief_ = decision != nullptr ? decision->vram_relief : false;
    calib_ = decision != nullptr ? decision->calib : TwindexCalibration{};
    rope_ = k::twindex_make_rope_args(rope, static_cast<int>(fit.idx_rot), rope_bf16_table, pos_base);

    int64_t active_layers = 0;
    for (const float* p : host_pooled_by_layer)
        if (p != nullptr) ++active_layers;
    if (active_layers == 0) {
        err = "twindex: no active layers on this stage";
        return false;
    }

    const TwindexLayoutBytes lay = compute_layout_bytes(active_layers, max_blocks, max_nq, fmt_, cand_m_, hot_cap_);
    const uint64_t total_b = lay.total_b;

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

        auto* d_mu = static_cast<float*>(take(lay.mu_b));
        auto* d_a = static_cast<float*>(take(lay.mat_b));
        auto* d_bt = static_cast<float*>(take(lay.mat_b));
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
        lb.codes = take(lay.codes_b);
        lb.scales = static_cast<uint32_t*>(take(lay.scales_b));
        lb.hot_keys = static_cast<float*>(take(lay.hot_k_b));
        lb.hot_tags = static_cast<int32_t*>(take(lay.hot_t_b));
        lb.hot_claim = static_cast<int32_t*>(take(lay.hot_t_b));
        lb.hot_rr = static_cast<int32_t*>(take(lay.hot_rr_b));
        lb.max_blocks = max_blocks;
        lb.hot_cap = hot_cap_;
        lb.fmt = fmt_;
        layers_[idx] = lb;
        k::twindex_reset_hot(lb, nullptr);
    }

    void* sc_base = take(lay.scratch_b);
    k::twindex_scratch_init(max_nq, max_blocks, cand_m_, sc_base, scratch_);
    k::twindex_scratch_reset(scratch_, nullptr);
    vram_bytes_ = total_b;
    ready_ = true;

    if (log_summary) {
        const double vram_mib = static_cast<double>(total_b) / static_cast<double>(kMiB);
        const double native_mib =
            static_cast<double>(twindex_native_pooled_bytes(active_layers, max_blocks)) / static_cast<double>(kMiB);
        const double saved_mib = native_mib - vram_mib;
        const char* mode_tag = force_on_ ? "on" : (vram_relief_ ? "auto-vram" : "auto");
        std::fprintf(stderr,
                     "xestrata: twindex active (mode=%s, sha=%s, fmt=%s, M=%lld, hot=%lld, switch=%s blk, "
                     "layers=%lld/%lld, VRAM=%.1f MiB vs %.1f MiB native, saved %.1f MiB, host=%.1f MiB)\n",
                     mode_tag, sha256_.substr(0, 12).c_str(), twindex_fmt_name(fmt_), static_cast<long long>(cand_m_),
                     static_cast<long long>(hot_cap_), fmt_thr(runtime_threshold(1)).c_str(),
                     static_cast<long long>(active_layers), static_cast<long long>(fit.n_layers), vram_mib, native_mib,
                     saved_mib, native_mib);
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
                          with_current, s, rp, scratch_, out_ids + off * cap, stream, active_blocks, sink_blocks_,
                          local_blocks_);
    }
}

void TwindexEngine::select_const_steps(int64_t qi, const float* dead, const float* q_idx, const int32_t* steps_dev,
                                       int64_t nq, int64_t cap, const k::QsaShapes& s, int32_t* out_ids, void* stream,
                                       int64_t active_blocks, const k::TwindexRopeArgs* rope_override) const {
    select(qi, dead, q_idx, const_cast<int32_t*>(steps_dev), nq, cap, false, s, out_ids, stream, active_blocks,
           rope_override);
}

}  // namespace strata::core
