// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/shard_manifest.hpp - Pre-allocation Tensor Parallelism ShardManifest & alignment / head /
// GDN / MIX / EP-TP ownership validator (v2 §4.2–§4.4, B10–B15). Pure header-only C++20.
#pragma once

#include "strata/core/split_role.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace strata::core {

enum class QuantFormat : uint8_t {
    Fp32 = 0,
    Fp16 = 1,
    Bf16 = 2,
    Q2_0 = 3,
    Q8_0 = 4,
    Iq3Xxs = 5,
    Iq3S = 6,
    Q4_K = 7,
    Q8_K = 8,
    PlainW8A8 = 9,
    PlainW8A8Rot = 10,
    MixIqrRowF32 = 11,
    MixIqrBf16E4M3 = 12,
    MixIqrU8Group256 = 13,
    Unknown = 255,
};

struct QuantUnitContract {
    uint64_t weight_block = 1;
    uint64_t act_group = 1;
    uint64_t rot_group = 1;
    uint64_t kernel_tile = 1;
    uint64_t o_run_rows = 1;
    bool supports_i_slice = true;
    bool disable_rows_i8_per_row = false;
    bool disable_fused_add = true;
};

inline bool checked_lcm_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0 || b == 0) return false;
    const uint64_t g = std::gcd(a, b);
    return checked_mul_u64(a / g, b, out);
}

inline QuantUnitContract quant_unit_contract(QuantFormat fmt, uint64_t fwht_block = 0,
                                             bool act_per_row_only = false, bool trellis_mid_dep = false) noexcept {
    QuantUnitContract c{};
    c.disable_fused_add = true;  // Row-parallel outputs must sum across ranks before residual add (B14).
    switch (fmt) {
        case QuantFormat::Fp32:
        case QuantFormat::Fp16:
        case QuantFormat::Bf16:
            c.weight_block = 1;
            c.act_group = 1;
            c.kernel_tile = 2;  // Preserve vector alignment on FP16/BF16/FP32 GEMMs.
            break;
        case QuantFormat::Q2_0:
            c.weight_block = 64;
            c.act_group = 32;  // dot Q8_0
            break;
        case QuantFormat::Q8_0:
            c.weight_block = 32;
            c.act_group = 32;
            break;
        case QuantFormat::Iq3Xxs:
        case QuantFormat::Iq3S:
        case QuantFormat::Q4_K:
        case QuantFormat::Q8_K:
            c.weight_block = 256;
            c.act_group = 256;  // dot Q8_K
            break;
        case QuantFormat::PlainW8A8:
            c.weight_block = 1;
            c.act_group = 1;
            c.kernel_tile = 16;
            c.disable_rows_i8_per_row = true;  // RowsI8Of computes global per-row amax over full I (B10).
            break;
        case QuantFormat::PlainW8A8Rot:
            c.weight_block = 1;
            c.act_group = 1;
            c.rot_group = 256;  // kI8Rotate = 256
            c.kernel_tile = 16;
            c.disable_rows_i8_per_row = true;
            break;
        case QuantFormat::MixIqrRowF32:
        case QuantFormat::MixIqrBf16E4M3:
            c.weight_block = 128;
            c.act_group = 128;
            c.rot_group = fwht_block > 0 ? fwht_block : 128;
            c.o_run_rows = 256;  // MIX1/MIX2 Trellis O-axis chains in f.run_rows (B11).
            c.supports_i_slice = !act_per_row_only && !trellis_mid_dep;
            break;
        case QuantFormat::MixIqrU8Group256:
            c.weight_block = 256;
            c.act_group = 256;
            c.rot_group = fwht_block > 0 ? fwht_block : 256;
            c.o_run_rows = 256;
            c.supports_i_slice = !act_per_row_only && !trellis_mid_dep;
            break;
        case QuantFormat::Unknown:
            c.supports_i_slice = false;
            break;
    }
    return c;
}

inline bool required_i_align(const QuantUnitContract& c, uint64_t& lcm_out) noexcept {
    if (!c.supports_i_slice) return false;
    uint64_t a = 1;
    if (!checked_lcm_u64(c.weight_block, c.act_group, a)) return false;
    if (!checked_lcm_u64(a, c.rot_group, a)) return false;
    if (!checked_lcm_u64(a, c.kernel_tile, a)) return false;
    lcm_out = a;
    return true;
}

struct ShardRange {
    int64_t begin = 0;
    int64_t len = 0;
};

inline bool validate_complete_partition(int64_t total, const std::vector<ShardRange>& ranges, uint64_t align_unit,
                                        std::string& err) {
    if (total <= 0 || ranges.empty() || align_unit == 0) {
        err = "ShardManifest: empty partition or invalid alignment";
        return false;
    }
    int64_t cursor = 0;
    for (size_t r = 0; r < ranges.size(); ++r) {
        const ShardRange& rg = ranges[r];
        if (rg.begin != cursor || rg.len <= 0 || rg.begin > total - rg.len) {
            err = "ShardManifest: non-contiguous or out-of-bounds shard range at rank " + std::to_string(r);
            return false;
        }
        if ((static_cast<uint64_t>(rg.begin) % align_unit) != 0 ||
            (static_cast<uint64_t>(rg.len) % align_unit) != 0) {
            err = "ShardManifest: shard range not aligned to unit " + std::to_string(align_unit) + " at rank " +
                  std::to_string(r);
            return false;
        }
        cursor += rg.len;
    }
    if (cursor != total) {
        err = "ShardManifest: incomplete coverage (" + std::to_string(cursor) + " != " + std::to_string(total) + ")";
        return false;
    }
    return true;
}

struct AttnTpMap {
    int tp_degree = 1;
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    bool kv_replicated = false;
    std::vector<ShardRange> q_heads;
    std::vector<ShardRange> kv_heads;
    std::vector<ShardRange> wo_i_slices;
};

inline bool build_attn_tp_map(int tp_degree, int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                              uint64_t wo_i_align, AttnTpMap& out, std::string& err) {
    out = AttnTpMap{};
    if (tp_degree != 2 && tp_degree != 4) {
        err = "AttnTpMap: unsupported tp_degree " + std::to_string(tp_degree);
        return false;
    }
    if (n_head <= 0 || n_head_kv <= 0 || head_dim <= 0 || (n_head % tp_degree) != 0 ||
        (n_head % n_head_kv) != 0) {
        err = "AttnTpMap: incompatible head geometry (n_head=" + std::to_string(n_head) +
              ", n_head_kv=" + std::to_string(n_head_kv) + ", N=" + std::to_string(tp_degree) + ")";
        return false;
    }
    const int64_t q_per = n_head / tp_degree;
    const bool split_kv = (n_head_kv >= tp_degree) && ((n_head_kv % tp_degree) == 0);
    const int64_t kv_per = split_kv ? (n_head_kv / tp_degree) : n_head_kv;
    uint64_t wo_slice = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(q_per), static_cast<uint64_t>(head_dim), wo_slice) ||
        wo_i_align == 0 || (wo_slice % wo_i_align) != 0) {
        err = "AttnTpMap: wo input slice (" + std::to_string(wo_slice) + ") not aligned to " +
              std::to_string(wo_i_align);
        return false;
    }
    out.tp_degree = tp_degree;
    out.n_head = n_head;
    out.n_head_kv = n_head_kv;
    out.head_dim = head_dim;
    out.kv_replicated = !split_kv;
    out.q_heads.reserve((size_t) tp_degree);
    out.kv_heads.reserve((size_t) tp_degree);
    out.wo_i_slices.reserve((size_t) tp_degree);
    for (int r = 0; r < tp_degree; ++r) {
        out.q_heads.push_back({r * q_per, q_per});
        out.kv_heads.push_back({split_kv ? (r * kv_per) : 0, kv_per});
        out.wo_i_slices.push_back({r * static_cast<int64_t>(wo_slice), static_cast<int64_t>(wo_slice)});
    }
    if (!validate_complete_partition(n_head, out.q_heads, 1, err)) return false;
    if (!validate_complete_partition(n_head * head_dim, out.wo_i_slices, wo_i_align, err)) return false;
    if (split_kv && !validate_complete_partition(n_head_kv, out.kv_heads, 1, err)) return false;
    return true;
}

struct GdnTpMap {
    int tp_degree = 1;
    int64_t h_k = 0;
    int64_t h_v = 0;
    int64_t S = 0;
    bool grouped = true;
    int64_t h_k_r = 0;
    int64_t h_v_r = 0;
    int64_t local_qkv_channels = 0;
    std::vector<std::vector<int64_t>> global_k_heads;
    std::vector<std::vector<int64_t>> global_v_heads;
    std::vector<ShardRange> ssm_out_i_slices;
};

inline bool build_gdn_tp_map(int tp_degree, int64_t h_k, int64_t h_v, int64_t S, bool grouped,
                             uint64_t ssm_out_i_align, GdnTpMap& out, std::string& err) {
    out = GdnTpMap{};
    if (tp_degree != 2 && tp_degree != 4) {
        err = "GdnTpMap: unsupported tp_degree";
        return false;
    }
    if (h_k <= 0 || h_v <= 0 || S <= 0 || (h_k % tp_degree) != 0 || (h_v % tp_degree) != 0 || (h_v % h_k) != 0) {
        err = "GdnTpMap: incompatible GDN head geometry (h_k=" + std::to_string(h_k) +
              ", h_v=" + std::to_string(h_v) + ", N=" + std::to_string(tp_degree) + ")";
        return false;
    }
    const int64_t h_k_r = h_k / tp_degree;
    const int64_t h_v_r = h_v / tp_degree;
    uint64_t v_slice = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(h_v_r), static_cast<uint64_t>(S), v_slice) ||
        ssm_out_i_align == 0 || (v_slice % ssm_out_i_align) != 0) {
        err = "GdnTpMap: ssm_out input slice (" + std::to_string(v_slice) + ") not aligned to " +
              std::to_string(ssm_out_i_align);
        return false;
    }
    // Non-grouped GGUF GDN maps q_head = v % h_k: ensure contiguous per-rank k-group produces contiguous v blocks
    // or evenly aligned slices for ssm_out (v2 §4.3, B12).
    if (!grouped && ((h_k_r * S) % ssm_out_i_align) != 0) {
        err = "GdnTpMap: non-grouped GDN h_k_r*S (" + std::to_string(h_k_r * S) + ") not aligned to " +
              std::to_string(ssm_out_i_align);
        return false;
    }
    out.tp_degree = tp_degree;
    out.h_k = h_k;
    out.h_v = h_v;
    out.S = S;
    out.grouped = grouped;
    out.h_k_r = h_k_r;
    out.h_v_r = h_v_r;
    out.local_qkv_channels = (2 * h_k_r + h_v_r) * S;
    out.global_k_heads.resize((size_t) tp_degree);
    out.global_v_heads.resize((size_t) tp_degree);
    out.ssm_out_i_slices.reserve((size_t) tp_degree);
    const int64_t group_ratio = h_v / h_k;
    for (int r = 0; r < tp_degree; ++r) {
        for (int64_t lk = 0; lk < h_k_r; ++lk) {
            out.global_k_heads[(size_t) r].push_back(r * h_k_r + lk);
        }
        if (grouped) {
            for (int64_t lv = 0; lv < h_v_r; ++lv) {
                out.global_v_heads[(size_t) r].push_back(r * h_v_r + lv);
            }
        } else {
            // Interleaved GGUF layout: v belongs to rank owning q_head = v % h_k.
            for (int64_t g = 0; g < group_ratio; ++g) {
                for (int64_t lk = 0; lk < h_k_r; ++lk) {
                    out.global_v_heads[(size_t) r].push_back(g * h_k + r * h_k_r + lk);
                }
            }
        }
        out.ssm_out_i_slices.push_back({r * static_cast<int64_t>(v_slice), static_cast<int64_t>(v_slice)});
    }
    return validate_complete_partition(h_v * S, out.ssm_out_i_slices, ssm_out_i_align, err);
}

struct ExpertTpOwnership {
    int tp_degree = 1;
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    std::vector<int8_t> owner;  // [l * n_expert + e] in [0, tp_degree)

    int owner_of(int64_t l, int64_t e) const noexcept {
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) return -1;
        return static_cast<int>(owner[static_cast<size_t>(l * n_expert + e)]);
    }
    bool is_owned(int64_t l, int64_t e, int rank) const noexcept { return owner_of(l, e) == rank; }
};

inline bool build_expert_tp_ownership(int tp_degree, int64_t n_layers, int64_t n_expert,
                                      const std::vector<double>* profile_mass, ExpertTpOwnership& out,
                                      std::string& err) {
    out = ExpertTpOwnership{};
    if (tp_degree != 2 && tp_degree != 4) {
        err = "ExpertTpOwnership: unsupported tp_degree";
        return false;
    }
    if (n_layers <= 0 || n_expert < 0) {
        err = "ExpertTpOwnership: invalid dimensions";
        return false;
    }
    out.tp_degree = tp_degree;
    out.n_layers = n_layers;
    out.n_expert = n_expert;
    if (n_expert == 0) return true;

    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_expert);
    out.owner.assign(total, -1);
    const bool use_mass = (profile_mass != nullptr && profile_mass->size() == total);
    for (int64_t l = 0; l < n_layers; ++l) {
        if (!use_mass) {
            for (int64_t e = 0; e < n_expert; ++e) {
                out.owner[static_cast<size_t>(l * n_expert + e)] = static_cast<int8_t>(e % tp_degree);
            }
            continue;
        }
        std::vector<int64_t> order((size_t) n_expert);
        for (int64_t e = 0; e < n_expert; ++e) order[(size_t) e] = e;
        std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            const double ma = (*profile_mass)[static_cast<size_t>(l * n_expert + a)];
            const double mb = (*profile_mass)[static_cast<size_t>(l * n_expert + b)];
            if (ma != mb) return ma > mb;
            return a < b;
        });
        std::vector<double> load((size_t) tp_degree, 0.0);
        for (int64_t e : order) {
            int best_r = 0;
            for (int r = 1; r < tp_degree; ++r) {
                if (load[(size_t) r] < load[(size_t) best_r]) best_r = r;
            }
            out.owner[static_cast<size_t>(l * n_expert + e)] = static_cast<int8_t>(best_r);
            load[(size_t) best_r] += (*profile_mass)[static_cast<size_t>(l * n_expert + e)];
        }
    }
    // Verify exact single ownership for every (l, e).
    for (size_t i = 0; i < total; ++i) {
        if (out.owner[i] < 0 || out.owner[i] >= tp_degree) {
            err = "ExpertTpOwnership: unassigned expert owner at index " + std::to_string(i);
            return false;
        }
    }
    return true;
}

struct ShardManifest {
    int tp_degree = 1;
    std::vector<int> ordered_devices;
    uint64_t generation = 1;
    bool has_attn = false;
    AttnTpMap attn;
    bool has_gdn = false;
    GdnTpMap gdn;
    bool has_dense_ffn = false;
    std::vector<ShardRange> ffn_slices;
    bool has_moe = false;
    ExpertTpOwnership moe;
    bool disable_rows_i8_on_i_slice = true;
    bool disable_fused_add = true;
    bool disable_deferred_combine = true;
};

struct ShardManifestSpec {
    int tp_degree = 2;
    std::vector<int> ordered_devices;
    uint64_t generation = 1;
    int64_t n_layers = 0;
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    QuantFormat wo_fmt = QuantFormat::Fp16;
    uint64_t wo_fwht_block = 0;
    bool has_gdn = false;
    int64_t gdn_h_k = 0;
    int64_t gdn_h_v = 0;
    int64_t gdn_s = 0;
    bool gdn_grouped = true;
    QuantFormat ssm_out_fmt = QuantFormat::Fp16;
    int64_t n_ff = 0;  // dense or shared FFN intermediate size (0 if none)
    QuantFormat down_fmt = QuantFormat::Fp16;
    uint64_t down_fwht_block = 0;
    int64_t n_expert = 0;
    const std::vector<double>* profile_mass = nullptr;
};

inline bool build_shard_manifest(const ShardManifestSpec& spec, ShardManifest& out, std::string& err) {
    out = ShardManifest{};
    if (spec.tp_degree != 2 && spec.tp_degree != 4) {
        err = "ShardManifest: tp_degree must be 2 or 4 (got " + std::to_string(spec.tp_degree) + ")";
        return false;
    }
    if ((int) spec.ordered_devices.size() != spec.tp_degree) {
        err = "ShardManifest: ordered_devices count does not match tp_degree";
        return false;
    }
    out.tp_degree = spec.tp_degree;
    out.ordered_devices = spec.ordered_devices;
    out.generation = spec.generation;
    out.disable_rows_i8_on_i_slice = true;
    out.disable_fused_add = true;
    out.disable_deferred_combine = true;

    if (spec.n_head > 0) {
        const QuantUnitContract wo_c = quant_unit_contract(spec.wo_fmt, spec.wo_fwht_block);
        uint64_t wo_align = 1;
        if (!required_i_align(wo_c, wo_align)) {
            err = "ShardManifest: wo quantization format does not support I-axis slicing";
            return false;
        }
        if (!build_attn_tp_map(spec.tp_degree, spec.n_head, spec.n_head_kv, spec.head_dim, wo_align, out.attn, err)) {
            return false;
        }
        out.has_attn = true;
    }
    if (spec.has_gdn) {
        const QuantUnitContract ssm_c = quant_unit_contract(spec.ssm_out_fmt);
        uint64_t ssm_align = 1;
        if (!required_i_align(ssm_c, ssm_align)) {
            err = "ShardManifest: ssm_out quantization format does not support I-axis slicing";
            return false;
        }
        if (!build_gdn_tp_map(spec.tp_degree, spec.gdn_h_k, spec.gdn_h_v, spec.gdn_s, spec.gdn_grouped, ssm_align,
                              out.gdn, err)) {
            return false;
        }
        out.has_gdn = true;
    }
    if (spec.n_ff > 0) {
        const QuantUnitContract down_c = quant_unit_contract(spec.down_fmt, spec.down_fwht_block);
        uint64_t down_align = 1;
        if (!required_i_align(down_c, down_align)) {
            err = "ShardManifest: down projection quantization format does not support I-axis slicing";
            return false;
        }
        if ((spec.n_ff % spec.tp_degree) != 0) {
            err = "ShardManifest: n_ff (" + std::to_string(spec.n_ff) + ") not divisible by tp_degree " +
                  std::to_string(spec.tp_degree);
            return false;
        }
        const int64_t ff_r = spec.n_ff / spec.tp_degree;
        if ((static_cast<uint64_t>(ff_r) % down_align) != 0) {
            err = "ShardManifest: n_ff/N (" + std::to_string(ff_r) + ") not aligned to " +
                  std::to_string(down_align);
            return false;
        }
        out.ffn_slices.reserve((size_t) spec.tp_degree);
        for (int r = 0; r < spec.tp_degree; ++r) {
            out.ffn_slices.push_back({r * ff_r, ff_r});
        }
        if (!validate_complete_partition(spec.n_ff, out.ffn_slices, down_align, err)) return false;
        out.has_dense_ffn = true;
    }
    if (spec.n_expert > 0) {
        if (!build_expert_tp_ownership(spec.tp_degree, spec.n_layers, spec.n_expert, spec.profile_mass, out.moe,
                                       err)) {
            return false;
        }
        out.has_moe = true;
    }
    return true;
}

}  // namespace strata::core
