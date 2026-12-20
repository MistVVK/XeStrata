// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/twindex_capture.cpp - opt-in Twindex calibration/evaluation capture hook and indexer SHA-256 helper.
#include "strata/core/twindex_capture.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/rad_reader.hpp"
#include "strata/artifact/strata_manifest.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace strata::core {
namespace {

std::string hex_digest(const std::array<uint8_t, 32>& d) {
    static const char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[2 * i] = kHex[d[i] >> 4];
        s[2 * i + 1] = kHex[d[i] & 0x0f];
    }
    return s;
}

bool parse_blk_indexer(const std::string& name, int64_t& layer, std::string& suffix) {
    if (name.rfind("blk.", 0) != 0) return false;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return false;
    const std::string rest = name.substr(dot + 1);
    if (rest.find("indexer.") == std::string::npos) return false;
    char* end = nullptr;
    const long long idx = std::strtoll(name.c_str() + 4, &end, 10);
    if (end != name.c_str() + dot || idx < 0) return false;
    layer = (int64_t) idx;
    suffix = rest;
    return true;
}

const char* rope_type_name(strata::kernels::RopeScalingType t) {
    switch (t) {
        case strata::kernels::RopeScalingType::Linear: return "linear";
        case strata::kernels::RopeScalingType::YaRN: return "yarn";
        default: return "none";
    }
}

void ensure_dir(const std::string& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
}

// Reads one K vector [HD] for (cell, kv_h) from either host pools (when streamed outside resident window)
// or copied device pool buffers. Supports FP16 (k_pool) and INT8 (k_q + k_scale).
bool load_k_vec(int cell, int n_kv, int kv_h, int n_kv_heads, int ps, int hd,
                const strata::kernels::QsaAttnPools& pools, const std::vector<int32_t>& page_table,
                const std::vector<uint16_t>& dev_k_f16, const std::vector<int8_t>& dev_k_q8,
                const std::vector<uint16_t>& dev_k_sc, std::vector<float>& out) {
    const bool from_host = pools.sparse_host && pools.host.present() && cell < n_kv - pools.resident;
    const int lpage = cell / ps;
    const int off = cell % ps;
    int64_t row = -1;
    if (from_host) {
        row = ((int64_t) lpage * n_kv_heads + kv_h) * ps + off;
    } else {
        if (lpage < 0 || (size_t) lpage >= page_table.size()) return false;
        const int phys = page_table[(size_t) lpage];
        if (phys < 0) return false;
        row = ((int64_t) phys * n_kv_heads + kv_h) * ps + off;
    }
    if (from_host) {
        if (pools.host.k_pool != nullptr) {
            const uint16_t* src = pools.host.k_pool + (size_t) row * (size_t) hd;
            for (int d = 0; d < hd; ++d) out[(size_t) d] = strata::kernels::f32_from_f16(src[d]);
            return true;
        }
        if (pools.host.k_q != nullptr && pools.host.k_scale != nullptr) {
            const int8_t* src = pools.host.k_q + (size_t) row * (size_t) hd;
            const uint16_t* sc = pools.host.k_scale + (size_t) row * (size_t) (hd / strata::kernels::KV_Q8_GROUP);
            for (int d = 0; d < hd; ++d) {
                const float s = strata::kernels::f32_from_f16(sc[d / strata::kernels::KV_Q8_GROUP]);
                out[(size_t) d] = (float) src[d] * s;
            }
            return true;
        }
        return false;
    }
    if (!dev_k_f16.empty()) {
        const size_t base = (size_t) row * (size_t) hd;
        if (base + (size_t) hd > dev_k_f16.size()) return false;
        for (int d = 0; d < hd; ++d) out[(size_t) d] = strata::kernels::f32_from_f16(dev_k_f16[base + (size_t) d]);
        return true;
    }
    if (!dev_k_q8.empty() && !dev_k_sc.empty()) {
        const size_t base = (size_t) row * (size_t) hd;
        const size_t sbase = (size_t) row * (size_t) (hd / strata::kernels::KV_Q8_GROUP);
        if (base + (size_t) hd > dev_k_q8.size() || sbase + (size_t) (hd / strata::kernels::KV_Q8_GROUP) > dev_k_sc.size())
            return false;
        for (int d = 0; d < hd; ++d) {
            const float s = strata::kernels::f32_from_f16(dev_k_sc[sbase + (size_t) (d / strata::kernels::KV_Q8_GROUP)]);
            out[(size_t) d] = (float) dev_k_q8[base + (size_t) d] * s;
        }
        return true;
    }
    return false;
}

}  // namespace

const TwindexCaptureConfig& twindex_capture_config() {
    static const TwindexCaptureConfig cfg = [] {
        TwindexCaptureConfig c;
        if (const char* d = strata::env_get("TWINDEX_CAPTURE"); d != nullptr && d[0] != '\0') {
            c.dir = d;
            if (const char* st = strata::env_get("TWINDEX_CAPTURE_STRIDE"); st != nullptr && st[0] != '\0') {
                const long long v = std::strtoll(st, nullptr, 10);
                if (v >= 1) c.stride = (int64_t) v;
            }
            if (const char* mp = strata::env_get("TWINDEX_CAPTURE_MIN_POS"); mp != nullptr && mp[0] != '\0') {
                const long long v = std::strtoll(mp, nullptr, 10);
                if (v >= 0) c.min_pos = (int64_t) v;
            }
            if (const char* cm = strata::env_get("TWINDEX_CAPTURE_MASS"); cm != nullptr && cm[0] != '\0') {
                c.capture_mass = std::strtol(cm, nullptr, 10) != 0;
            }
            ensure_dir(c.dir);
        }
        return c;
    }();
    return cfg;
}

std::string twindex_indexer_sha256_weights(const WeightTable& wt, const ModelGeometry& g) {
    static const char* const kSufs[] = {"indexer.k_norm.weight", "indexer.k_proj.weight", "indexer.q_norm.weight",
                                        "indexer.q_proj.weight"};
    strata::artifact::manifest_detail::Sha256 h;
    std::vector<uint8_t> buf;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!is_qsa_layer(g, l)) continue;
        const LayerView v(wt, l);
        for (const char* suf : kSufs) {
            const WeightRef* w = v.get(suf);
            if (!w || !w->data || w->bytes == 0) return {};
            buf.resize((size_t) w->bytes);
            if (!strata::gpu::copy(buf.data(), w->data, (size_t) w->bytes)) return {};
            h.update(buf.data(), buf.size());
        }
    }
    return hex_digest(h.finish());
}

std::string twindex_indexer_sha256_gguf(const strata::GgufModel& m) {
    struct Entry {
        int64_t layer = 0;
        std::string suffix;
        size_t shard = 0;
        const strata::TensorInfo* info = nullptr;
    };
    std::vector<Entry> items;
    for (size_t si = 0; si < m.size(); ++si) {
        const auto& sh = m.shard(si);
        for (const auto& t : sh.tensors()) {
            int64_t l = 0;
            std::string suf;
            if (parse_blk_indexer(t.name, l, suf)) items.push_back({l, std::move(suf), si, &t});
        }
    }
    if (items.empty()) return {};
    std::sort(items.begin(), items.end(), [](const Entry& a, const Entry& b) {
        return std::tie(a.layer, a.suffix) < std::tie(b.layer, b.suffix);
    });
    strata::artifact::manifest_detail::Sha256 h;
    for (const auto& e : items) {
        const auto& sh = m.shard(e.shard);
        const uint64_t bytes = strata::tensor_payload_bytes(*e.info);
        if (bytes == 0 || !m.in_bounds(*e.info, e.shard)) return {};
        h.update(sh.tensor_data(*e.info), (size_t) bytes);
    }
    return hex_digest(h.finish());
}

std::string twindex_indexer_sha256_mix(const std::string& mix_path, const ModelGeometry& g) {
    strata::rad::RadReader rd;
    std::string err;
    if (!rd.open(mix_path, err)) return {};

    auto entry_elems = [](const strata::rad::RadFileEntry& e) -> int64_t {
        if (e.rank == 0) return 0;
        int64_t n = 1;
        for (uint32_t i = 0; i < e.rank; ++i) n *= e.shape[i];
        return n;
    };
    auto read_norm_f32_plus1 = [&](const std::string& name, std::vector<float>& out) -> bool {
        const auto* e = rd.find(name);
        if (!e) return false;
        const auto& enc = rd.encoding(*e);
        if (std::strcmp(enc.scheme, "plain") != 0 || enc.n_planes < 1) return false;
        const strata::rad::RadFilePlane* pl = nullptr;
        const strata::rad::RadEncPlane* ep = nullptr;
        const uint8_t* ptr = rd.find_plane(*e, "codes", &pl, &ep);
        const int64_t n = entry_elems(*e);
        if (!ptr || !pl || !ep || n <= 0) return false;
        out.resize((size_t) n);
        if (ep->dtype == strata::rad::kRadBf16 && pl->bytes >= (uint64_t) n * 2u) {
            const auto* src = reinterpret_cast<const uint16_t*>(ptr);
            for (int64_t i = 0; i < n; ++i) out[(size_t) i] = strata::kernels::f32_from_bf16(src[i]) + 1.0f;
            return true;
        }
        if (ep->dtype == strata::rad::kRadF32 && pl->bytes >= (uint64_t) n * 4u) {
            const auto* src = reinterpret_cast<const float*>(ptr);
            for (int64_t i = 0; i < n; ++i) out[(size_t) i] = src[i] + 1.0f;
            return true;
        }
        if (ep->dtype == strata::rad::kRadF16 && pl->bytes >= (uint64_t) n * 2u) {
            const auto* src = reinterpret_cast<const uint16_t*>(ptr);
            for (int64_t i = 0; i < n; ++i) out[(size_t) i] = strata::kernels::f32_from_f16(src[i]) + 1.0f;
            return true;
        }
        return false;
    };
    auto read_bf16 = [&](const std::string& name, std::vector<uint16_t>& out) -> bool {
        const auto* e = rd.find(name);
        if (!e) return false;
        const auto& enc = rd.encoding(*e);
        if (std::strcmp(enc.scheme, "plain") != 0 || enc.n_planes < 1) return false;
        const strata::rad::RadFilePlane* pl = nullptr;
        const strata::rad::RadEncPlane* ep = nullptr;
        const uint8_t* ptr = rd.find_plane(*e, "codes", &pl, &ep);
        const int64_t n = entry_elems(*e);
        if (!ptr || !pl || !ep || n <= 0) return false;
        out.resize((size_t) n);
        if (ep->dtype == strata::rad::kRadBf16 && pl->bytes >= (uint64_t) n * 2u) {
            std::memcpy(out.data(), ptr, (size_t) n * 2u);
            return true;
        }
        if (ep->dtype == strata::rad::kRadF32 && pl->bytes >= (uint64_t) n * 4u) {
            const auto* src = reinterpret_cast<const float*>(ptr);
            for (int64_t i = 0; i < n; ++i) out[(size_t) i] = strata::kernels::bf16_from_f32(src[i]);
            return true;
        }
        return false;
    };

    // Exact match to `twindex_indexer_sha256_weights` kSufs order:
    //   k_norm (+1.0f F32), k_proj (BF16 tail), q_norm (+1.0f F32), q_proj (BF16 head).
    strata::artifact::manifest_detail::Sha256 h;
    std::vector<float> kn, qn;
    std::vector<uint16_t> qk;
    const size_t q_elems = (size_t) (g.idx_q_heads * g.idx_key_dim * g.n_embd);
    const size_t k_elems = (size_t) (g.idx_key_dim * g.n_embd);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!is_qsa_layer(g, l)) continue;
        const std::string hp = "model.layers." + std::to_string(l) + ".";
        if (!read_norm_f32_plus1(hp + "self_attn.indexer.k_layernorm.weight", kn) ||
            !read_norm_f32_plus1(hp + "self_attn.indexer.q_layernorm.weight", qn) ||
            !read_bf16(hp + "self_attn.indexer.index_qk_proj.weight", qk) ||
            qk.size() != q_elems + k_elems) {
            return {};
        }
        h.update(reinterpret_cast<const uint8_t*>(kn.data()), kn.size() * sizeof(float));
        h.update(reinterpret_cast<const uint8_t*>(qk.data() + q_elems), k_elems * sizeof(uint16_t));
        h.update(reinterpret_cast<const uint8_t*>(qn.data()), qn.size() * sizeof(float));
        h.update(reinterpret_cast<const uint8_t*>(qk.data()), q_elems * sizeof(uint16_t));
    }
    return hex_digest(h.finish());
}

void twindex_capture_queries(int64_t qsa_layer, int64_t p0, int64_t nq, const float* q_idx, const float* q_attn,
                             const int32_t* sel_ids, const int32_t* steps_dev, int64_t cap,
                             const strata::kernels::QsaAttnPools& pools, const strata::kernels::QsaShapes& s,
                             strata::gpu::Stream cs) {
    const TwindexCaptureConfig& cfg = twindex_capture_config();
    if (!cfg.enabled() || nq <= 0 || q_idx == nullptr || steps_dev == nullptr) return;

    std::vector<int64_t> picks;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = p0 + i;
        if (pos >= cfg.min_pos && (pos % cfg.stride == 0)) picks.push_back(i);
    }
    if (picks.empty()) return;

    const int64_t q_idx_elems = s.idx_n_head * s.idx_dim;
    const int64_t q_attn_elems = s.n_head * s.head_dim;
    const bool want_mass = cfg.capture_mass && q_attn != nullptr && sel_ids != nullptr && cap > 0 &&
                           (pools.k_pool != nullptr || (pools.k_q != nullptr && pools.k_scale != nullptr) ||
                            (pools.host.present() &&
                             (pools.host.k_pool != nullptr || (pools.host.k_q != nullptr && pools.host.k_scale != nullptr))));

    std::vector<float> h_qidx(picks.size() * (size_t) q_idx_elems);
    std::vector<int32_t> h_steps(picks.size() * (size_t) strata::kernels::kStepCount);
    std::vector<float> h_qattn;
    std::vector<int32_t> h_sel;
    if (want_mass) {
        h_qattn.resize(picks.size() * (size_t) q_attn_elems);
        h_sel.resize(picks.size() * (size_t) cap);
    }
    for (size_t k = 0; k < picks.size(); ++k) {
        const int64_t i = picks[k];
        strata::gpu::copy_async(h_qidx.data() + k * (size_t) q_idx_elems, q_idx + i * q_idx_elems,
                                (size_t) q_idx_elems * sizeof(float), cs);
        strata::gpu::copy_async(h_steps.data() + k * (size_t) strata::kernels::kStepCount,
                                steps_dev + i * strata::kernels::kStepCount,
                                (size_t) strata::kernels::kStepCount * sizeof(int32_t), cs);
        if (want_mass) {
            strata::gpu::copy_async(h_qattn.data() + k * (size_t) q_attn_elems, q_attn + i * q_attn_elems,
                                    (size_t) q_attn_elems * sizeof(float), cs);
            strata::gpu::copy_async(h_sel.data() + k * (size_t) cap, sel_ids + i * cap,
                                    (size_t) cap * sizeof(int32_t), cs);
        }
    }
    if (!strata::gpu::stream_sync(cs)) return;

    // Copy device K pool once for this (layer, batch) if mass calculation needs device pages.
    std::vector<int32_t> page_table;
    std::vector<uint16_t> dev_k_f16;
    std::vector<int8_t> dev_k_q8;
    std::vector<uint16_t> dev_k_sc;
    const int ps = (int) s.page_size;
    const int hd = (int) s.head_dim;
    const int n_head = (int) s.n_head;
    const int n_kv_heads = (int) s.n_head_kv;
    if (want_mass && pools.page_table != nullptr) {
        int max_cell = 0;
        for (size_t k = 0; k < picks.size(); ++k) {
            const int32_t* st = h_steps.data() + k * (size_t) strata::kernels::kStepCount;
            const int n_kv = st[strata::kernels::kStepNKv];
            if (n_kv > max_cell) max_cell = n_kv;
        }
        const int n_lpages = (max_cell + ps - 1) / ps;
        if (n_lpages > 0) {
            page_table.resize((size_t) n_lpages, -1);
            strata::gpu::copy(page_table.data(), pools.page_table, (size_t) n_lpages * sizeof(int32_t));
            int max_phys = -1;
            for (size_t k = 0; k < picks.size(); ++k) {
                const int32_t* st = h_steps.data() + k * (size_t) strata::kernels::kStepCount;
                const int n_kv = st[strata::kernels::kStepNKv];
                const int w = std::min<int>(st[strata::kernels::kStepWidth], (int) cap);
                const int32_t* ids = h_sel.data() + k * (size_t) cap;
                for (int j = 0; j < w; ++j) {
                    const int cell = ids[j];
                    if (cell < 0 || cell >= n_kv) continue;
                    if (pools.sparse_host && pools.host.present() && cell < n_kv - pools.resident) continue;
                    const int lp = cell / ps;
                    if (lp >= 0 && (size_t) lp < page_table.size() && page_table[(size_t) lp] > max_phys)
                        max_phys = page_table[(size_t) lp];
                }
            }
            if (max_phys >= 0) {
                const size_t n_rows = (size_t) (max_phys + 1) * (size_t) n_kv_heads * (size_t) ps;
                if (pools.k_pool != nullptr) {
                    dev_k_f16.resize(n_rows * (size_t) hd);
                    strata::gpu::copy(dev_k_f16.data(), pools.k_pool, dev_k_f16.size() * sizeof(uint16_t));
                } else if (pools.k_q != nullptr && pools.k_scale != nullptr) {
                    dev_k_q8.resize(n_rows * (size_t) hd);
                    dev_k_sc.resize(n_rows * (size_t) (hd / strata::kernels::KV_Q8_GROUP));
                    strata::gpu::copy(dev_k_q8.data(), pools.k_q, dev_k_q8.size() * sizeof(int8_t));
                    strata::gpu::copy(dev_k_sc.data(), pools.k_scale, dev_k_sc.size() * sizeof(uint16_t));
                }
            }
        }
    }

    const std::string qpath = cfg.dir + "/queries_L" + std::to_string(qsa_layer) + ".bin";
    std::FILE* f = std::fopen(qpath.c_str(), "ab");
    if (!f) return;

    std::vector<float> kvec((size_t) hd);
    std::vector<double> logits;
    const float scale = 1.0f / std::sqrt((float) hd);
    const int g_heads = n_head / std::max(1, n_kv_heads);

    for (size_t k = 0; k < picks.size(); ++k) {
        const int32_t* st = h_steps.data() + k * (size_t) strata::kernels::kStepCount;
        const int32_t pos = st[strata::kernels::kStepPos];
        const int32_t n_kv = st[strata::kernels::kStepNKv];
        const int32_t n_bid = st[strata::kernels::kStepNBid];
        std::vector<int32_t> sel_blocks;
        std::vector<float> block_mass;

        if (want_mass) {
            const int w = std::min<int>(st[strata::kernels::kStepWidth], (int) cap);
            const int32_t* ids = h_sel.data() + k * (size_t) cap;
            std::unordered_map<int32_t, size_t> blk_to_idx;
            blk_to_idx.reserve(static_cast<size_t>(std::max(0, w)) / 4 + 4);
            std::vector<int32_t> cell_bidx((size_t) w, -1);
            for (int j = 0; j < w; ++j) {
                const int cell = ids[j];
                if (cell < 0 || cell >= n_kv) continue;
                const int32_t b = cell / (int) s.idx_block;
                auto [it, ins] = blk_to_idx.emplace(b, sel_blocks.size());
                if (ins) sel_blocks.push_back(b);
                cell_bidx[(size_t) j] = (int32_t) it->second;
            }
            std::vector<double> bmass(sel_blocks.size(), 0.0);
            logits.assign((size_t) w, -std::numeric_limits<double>::infinity());
            const float* qa = h_qattn.data() + k * (size_t) q_attn_elems;
            // Cache dequantized K per (kv_h, j) once across the g_heads sharing kv_h.
            std::vector<float> kmat((size_t) w * (size_t) hd);
            std::vector<uint8_t> kvalid((size_t) w, 0);
            for (int kv_h = 0; kv_h < n_kv_heads; ++kv_h) {
                for (int j = 0; j < w; ++j) {
                    const int cell = ids[j];
                    if (cell < 0 || cell >= n_kv) { kvalid[(size_t) j] = 0; continue; }
                    if (load_k_vec(cell, n_kv, kv_h, n_kv_heads, ps, hd, pools, page_table, dev_k_f16, dev_k_q8,
                                   dev_k_sc, kvec)) {
                        std::memcpy(kmat.data() + (size_t) j * (size_t) hd, kvec.data(), (size_t) hd * sizeof(float));
                        kvalid[(size_t) j] = 1;
                    } else {
                        kvalid[(size_t) j] = 0;
                    }
                }
                for (int gh = 0; gh < g_heads; ++gh) {
                    const int h = kv_h * g_heads + gh;
                    const float* qh = qa + (size_t) h * (size_t) hd;
                    double mx = -std::numeric_limits<double>::infinity();
                    for (int j = 0; j < w; ++j) {
                        if (!kvalid[(size_t) j]) { logits[(size_t) j] = -std::numeric_limits<double>::infinity(); continue; }
                        const float* kj = kmat.data() + (size_t) j * (size_t) hd;
                        double dot = 0.0;
                        for (int d = 0; d < hd; ++d) dot += (double) qh[d] * (double) kj[d];
                        const double sc = dot * (double) scale;
                        logits[(size_t) j] = sc;
                        if (sc > mx) mx = sc;
                    }
                    if (!std::isfinite(mx)) continue;
                    double sum_e = 0.0;
                    for (int j = 0; j < w; ++j) {
                        if (!kvalid[(size_t) j]) continue;
                        const double e = std::exp(logits[(size_t) j] - mx);
                        logits[(size_t) j] = e;
                        sum_e += e;
                    }
                    if (sum_e > 0.0) {
                        const double inv = 1.0 / (sum_e * (double) n_head);
                        for (int j = 0; j < w; ++j) {
                            if (!kvalid[(size_t) j] || cell_bidx[(size_t) j] < 0) continue;
                            bmass[(size_t) cell_bidx[(size_t) j]] += logits[(size_t) j] * inv;
                        }
                    }
                }
            }
            block_mass.resize(sel_blocks.size());
            for (size_t bi = 0; bi < sel_blocks.size(); ++bi) block_mass[bi] = (float) bmass[bi];
        }

        const int32_t hdr[4] = {pos, n_kv, n_bid, (int32_t) sel_blocks.size()};
        std::fwrite(hdr, sizeof(int32_t), 4, f);
        std::fwrite(h_qidx.data() + k * (size_t) q_idx_elems, sizeof(float), (size_t) q_idx_elems, f);
        if (!sel_blocks.empty()) {
            std::fwrite(sel_blocks.data(), sizeof(int32_t), sel_blocks.size(), f);
            std::fwrite(block_mass.data(), sizeof(float), block_mass.size(), f);
        }
    }
    std::fclose(f);
}

void twindex_capture_finish(const TwindexCaptureMeta& meta, const std::vector<const float*>& pooled_ptrs) {
    const TwindexCaptureConfig& cfg = twindex_capture_config();
    if (!cfg.enabled()) return;
    ensure_dir(cfg.dir);

    const size_t key_floats = (size_t) std::max<int64_t>(0, meta.n_blocks) * (size_t) meta.shapes.idx_dim;
    std::vector<float> buf(key_floats);
    for (size_t l = 0; l < pooled_ptrs.size(); ++l) {
        if (pooled_ptrs[l] == nullptr || key_floats == 0) continue;
        if (!strata::gpu::copy(buf.data(), pooled_ptrs[l], key_floats * sizeof(float))) continue;
        const std::string kpath = cfg.dir + "/keys_L" + std::to_string(l) + ".bin";
        if (std::FILE* f = std::fopen(kpath.c_str(), "wb")) {
            std::fwrite(buf.data(), sizeof(float), key_floats, f);
            std::fclose(f);
        }
    }

    const std::string mpath = cfg.dir + "/meta.json";
    if (std::FILE* f = std::fopen(mpath.c_str(), "wb")) {
        std::fprintf(f,
                     "{\n"
                     "  \"format_version\": 1,\n"
                     "  \"indexer_sha256\": \"%s\",\n"
                     "  \"extra_hash\": \"%s\",\n"
                     "  \"model_arch\": \"%s\",\n"
                     "  \"n_qsa_layers\": %lld,\n"
                     "  \"n_head\": %lld,\n"
                     "  \"n_head_kv\": %lld,\n"
                     "  \"head_dim\": %lld,\n"
                     "  \"idx_n_head\": %lld,\n"
                     "  \"idx_dim\": %lld,\n"
                     "  \"idx_rot\": %lld,\n"
                     "  \"idx_block\": %lld,\n"
                     "  \"idx_top_k\": %lld,\n"
                     "  \"rope_type\": \"%s\",\n"
                     "  \"rope_freq_base\": %.17g,\n"
                     "  \"rope_factor\": %.17g,\n"
                     "  \"rope_freq_scale_in\": %.17g,\n"
                     "  \"rope_orig_ctx\": %.17g,\n"
                     "  \"rope_ext_factor\": %.17g,\n"
                     "  \"rope_attn_factor\": %.17g,\n"
                     "  \"rope_beta_fast\": %.17g,\n"
                     "  \"rope_beta_slow\": %.17g,\n"
                     "  \"rope_bf16_table\": %s,\n"
                     "  \"n_blocks\": %lld,\n"
                     "  \"capture_stride\": %lld,\n"
                     "  \"capture_min_pos\": %lld,\n"
                     "  \"capture_mass\": %s\n"
                     "}\n",
                     meta.indexer_sha256.c_str(), meta.extra_hash.c_str(), meta.model_arch.c_str(),
                     (long long) meta.n_qsa_layers, (long long) meta.shapes.n_head, (long long) meta.shapes.n_head_kv,
                     (long long) meta.shapes.head_dim, (long long) meta.shapes.idx_n_head, (long long) meta.shapes.idx_dim,
                     (long long) meta.shapes.n_rot, (long long) meta.shapes.idx_block, (long long) meta.shapes.idx_top_k,
                     rope_type_name(meta.rope.type), meta.rope.freq_base, meta.rope.factor, meta.rope.freq_scale_in,
                     meta.rope.orig_ctx, meta.rope.ext_factor, meta.rope.attn_factor, meta.rope.beta_fast,
                     meta.rope.beta_slow, meta.rope_bf16_table ? "true" : "false", (long long) meta.n_blocks,
                     (long long) cfg.stride, (long long) cfg.min_pos, cfg.capture_mass ? "true" : "false");
        std::fclose(f);
    }
    std::fprintf(stderr, "xestrata twindex capture: wrote %lld blocks x %lld layers (sha256 %s) to %s\n",
                 (long long) meta.n_blocks, (long long) meta.n_qsa_layers, meta.indexer_sha256.c_str(),
                 cfg.dir.c_str());
}

}  // namespace strata::core
