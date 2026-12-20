// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/expert_placement.hpp - Versioned single capacity ledger and deterministic 2-stage
// floor-reserved LPT expert placement planner (v5 §3.1).  Header-only and SYCL-free so CPU-only tests
// (e.g. split_role_test) and both engines share the exact same placement logic.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr uint64_t kPlacementAlign = 256ull;
inline constexpr uint64_t kHelperMarginBytes = 512ull << 20;
inline constexpr uint64_t kMassScale = 1ull << 30;
inline constexpr uint64_t kAlphaDenom = 10000ull;

inline uint64_t placement_align256(uint64_t n) noexcept {
    return (n + (kPlacementAlign - 1ull)) & ~(kPlacementAlign - 1ull);
}

enum class ExpertOwner : uint8_t {
    Cpu = 0,
    Primary = 1,
    Helper = 2,
};

/// Unallocated fixed VRAM costs to deduct from a device's live free memory (already-allocated items are tracked
/// separately so they are never double-deducted).
struct DeviceFixedBreakdown {
    uint64_t dense_bytes = 0;
    uint64_t head_bytes = 0;
    uint64_t kv_state_bytes = 0;
    uint64_t drafter_bytes = 0;       ///< includes .mix Split --mtp last-stage token_embd.weight (~615 MiB)
    uint64_t vision_bytes = 0;
    uint64_t reserve_bytes = 0;
    uint64_t wire_bytes = 0;          ///< decode/prefill handoff wires (including Prefill Peer d_hand_in[2])
    uint64_t graph_bytes = 0;
    uint64_t ring_bank_bytes = 0;     ///< all max_rings helper banks on primary
    uint64_t table_scratch_bytes = 0;
    uint64_t xform_bytes = 0;
    uint64_t quant_scratch_bytes = 0;
    uint64_t cpu_return_scratch_bytes = 0;
    uint64_t helper_scratch_bytes = 0; ///< helper d_parts_ + d_out_ + conversion buffers
    uint64_t helper_share_bytes = 0;   ///< Prefill::HelperShare (helper-side or primary-side)
    uint64_t helper_margin_bytes = 0;  ///< 512 MiB per helper

    uint64_t total_unallocated() const noexcept {
        return dense_bytes + head_bytes + kv_state_bytes + drafter_bytes + vision_bytes + reserve_bytes +
               wire_bytes + graph_bytes + ring_bank_bytes + table_scratch_bytes + xform_bytes +
               quant_scratch_bytes + cpu_return_scratch_bytes + helper_scratch_bytes + helper_share_bytes +
               helper_margin_bytes;
    }
};

struct DeviceLedgerEntry {
    int ordinal = -1;
    std::string pci;
    uint64_t live_free_bytes = 0;          ///< live free after context init
    uint64_t explicit_cap_bytes = 0;       ///< 0 = no explicit cap
    uint64_t already_allocated_bytes = 0;  ///< already held by this process (informational; not deducted from live_free)
    uint64_t max_single_alloc_bytes = 0;   ///< 0 = unlimited
    uint64_t max_slots = 0;                ///< 0 = unlimited
    DeviceFixedBreakdown fixed;
    double bw_bytes_per_ms = 0.0;
    double submit_ms = 0.0;
    double rt_ms = 0.0;

    /// Effective free bytes remaining before subtracting `fixed.total_unallocated()`.
    uint64_t raw_available_bytes() const noexcept {
        uint64_t avail = live_free_bytes;
        if (explicit_cap_bytes > 0) {
            const uint64_t cap_rem =
                explicit_cap_bytes > already_allocated_bytes ? (explicit_cap_bytes - already_allocated_bytes) : 0ull;
            avail = std::min(avail, cap_rem);
        }
        return avail;
    }

    /// Remaining expert placement capacity after deducting only unallocated fixed costs.
    uint64_t expert_budget_bytes() const noexcept {
        const uint64_t avail = raw_available_bytes();
        const uint64_t need = fixed.total_unallocated();
        return avail > need ? (avail - need) : 0ull;
    }

    /// True if a helper device has enough room for 512 MiB margin + Prefill::HelperShare + at least `min_blob_bytes`.
    bool prompt_helper_fits(uint64_t helper_share_bytes, uint64_t min_blob_bytes) const noexcept {
        const uint64_t base_no_share = fixed.total_unallocated() - fixed.helper_share_bytes;
        const uint64_t margin = fixed.helper_margin_bytes > 0 ? 0ull : kHelperMarginBytes;
        const uint64_t need = base_no_share + margin + helper_share_bytes + min_blob_bytes;
        return raw_available_bytes() >= need;
    }
};

struct CapacityLedger {
    uint64_t generation = 1;
    std::vector<DeviceLedgerEntry> devices;
    uint64_t host_ram_available_bytes = std::numeric_limits<uint64_t>::max();
    uint64_t host_ram_fixed_bytes = 0;
    bool uma_shared_ram = false;

    uint64_t host_ram_budget_bytes() const noexcept {
        return host_ram_available_bytes > host_ram_fixed_bytes ? (host_ram_available_bytes - host_ram_fixed_bytes)
                                                               : 0ull;
    }
};

struct PlacementCandidate {
    int32_t layer = 0;
    int32_t expert = 0;
    uint64_t aligned_bytes = 0;
    double mass = 0.0;
    int32_t rank = 0;
};

struct PlacementInputs {
    uint64_t generation = 1;
    uint64_t input_fingerprint = 0;
    bool is_mix = false;
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    std::vector<PlacementCandidate> candidates;

    // Budgets for primary (alone vs helper plan) and optional helper (caph == 0 -> alone-only plan).
    uint64_t cap0_alone = 0;
    uint64_t cap0_helper = 0;
    uint64_t caph = 0;
    uint64_t max_slots0 = 0;        ///< 0 = unlimited
    uint64_t max_slotsh = 0;        ///< 0 = unlimited
    uint64_t max_alloc0 = 0;        ///< 0 = unlimited
    uint64_t max_alloch = 0;        ///< 0 = unlimited
    uint64_t host_ram_cap = std::numeric_limits<uint64_t>::max();
    bool allow_mix_slab = true;

    // Performance model inputs for Step B 3-way LPT (Phase 2 defaults: submit_ms=0, rt_ms=0, tail_keep=1, link_scale0=1).
    double bw0 = 1.0;               ///< primary read bandwidth (bytes/ms)
    double bwh = 1.0;               ///< helper read bandwidth (bytes/ms)
    double cpu_bw = 1.0;            ///< CPU read bandwidth (bytes/ms)
    double link_scale0 = 1.0;
    double tail_keep = 1.0;
    double submit_ms = 0.0;
    double rt_ms = 0.0;
    double rows = 1.0;
    double experts_per_row = 1.0;
    std::vector<double> layer_blob_bytes; ///< optional [n_layers] bytes/expert; falls back to mean aligned_bytes
    std::vector<double> layer_rt_ms;      ///< optional [n_layers] per-layer rt excluding submit_ms

    bool balance_mass = false;
    bool elastic_borrower = false;
    double borrow_alpha = 0.85;
    bool force_helper = false;
};

struct PlacedExpert {
    int32_t layer = 0;
    int32_t expert = 0;
    uint64_t aligned_bytes = 0;
    uint64_t mass_int = 0;
    ExpertOwner owner = ExpertOwner::Cpu;
    int32_t slot = -1;
    uint64_t offset = 0;
};

struct ExpertPlacementTable {
    bool valid = false;
    bool eligible = false;
    uint64_t generation = 0;
    uint64_t input_fingerprint = 0;
    bool alone_holds_all = false;       ///< true when all candidates fit on primary alone with slab=0
    bool mix_slab_enabled = false;
    bool floor_opt_disabled = false;    ///< true when elastic_borrower was requested with explicit balance_mass=false
    uint64_t mix_slab_est = 0;
    uint64_t mix_slab_exact = 0;

    std::vector<PlacedExpert> items;
    std::vector<uint64_t> layer_total_mass_int;
    std::vector<uint64_t> layer_w0_mass_int;
    std::vector<uint64_t> layer_primary_mass_int;
    std::vector<uint64_t> layer_helper_mass_int;
    std::vector<int64_t> layer_primary_count;
    std::vector<int64_t> layer_helper_count;
    std::vector<int64_t> layer_cpu_count;

    int64_t primary_held = 0;
    int64_t helper_held = 0;
    int64_t cpu_held = 0;
    uint64_t primary_bytes = 0;
    uint64_t helper_bytes = 0;
    uint64_t cpu_bytes = 0;
    uint64_t nonprimary_bytes = 0;

    std::string reject_reason;
};

inline ExpertPlacementTable plan_expert_placement(const PlacementInputs& in) {
    ExpertPlacementTable out;
    out.generation = in.generation;
    out.input_fingerprint = in.input_fingerprint;

    auto reject = [&](std::string reason) -> ExpertPlacementTable {
        out.valid = false;
        out.eligible = false;
        out.reject_reason = std::move(reason);
        return out;
    };

    // 1. Validate inputs strictly (v5 §3.1.2).
    if (in.n_layers <= 0 || in.n_expert <= 0) {
        return reject("invalid layer or expert count");
    }
    if (!std::isfinite(in.borrow_alpha) || in.borrow_alpha < 0.0 || in.borrow_alpha > 1.0) {
        return reject("borrow_alpha outside [0, 1]");
    }
    if (!std::isfinite(in.bw0) || in.bw0 <= 0.0 || !std::isfinite(in.bwh) || in.bwh <= 0.0 ||
        !std::isfinite(in.cpu_bw) || in.cpu_bw <= 0.0 || !std::isfinite(in.link_scale0) || in.link_scale0 <= 0.0 ||
        !std::isfinite(in.tail_keep) || in.tail_keep < 0.0 || in.tail_keep > 1.0 ||
        !std::isfinite(in.submit_ms) || in.submit_ms < 0.0 || !std::isfinite(in.rt_ms) || in.rt_ms < 0.0 ||
        !std::isfinite(in.rows) || in.rows <= 0.0 || !std::isfinite(in.experts_per_row) || in.experts_per_row < 0.0) {
        return reject("non-finite or out-of-range bandwidth/latency/cost parameter");
    }
    if (!in.layer_blob_bytes.empty() && (int64_t) in.layer_blob_bytes.size() != in.n_layers) {
        return reject("layer_blob_bytes size mismatch");
    }
    if (!in.layer_rt_ms.empty() && (int64_t) in.layer_rt_ms.size() != in.n_layers) {
        return reject("layer_rt_ms size mismatch");
    }

    const size_t N = in.candidates.size();
    std::unordered_set<uint64_t> seen;
    seen.reserve(N * 2 + 1);
    double max_mass = 0.0;
    uint64_t total_all_bytes = 0;
    uint64_t max_single_cand = 0;
    std::vector<uint64_t> layer_all_bytes((size_t) in.n_layers, 0ull);
    std::vector<int64_t> layer_all_cnt((size_t) in.n_layers, 0);

    for (const auto& c : in.candidates) {
        if (c.layer < 0 || c.layer >= in.n_layers || c.expert < 0 || c.expert >= in.n_expert) {
            return reject("candidate (layer, expert) out of range");
        }
        const uint64_t key = ((uint64_t) (uint32_t) c.layer << 32) | (uint64_t) (uint32_t) c.expert;
        if (!seen.insert(key).second) {
            return reject("duplicate candidate (layer, expert)");
        }
        if (c.aligned_bytes == 0) {
            return reject("non-positive candidate aligned_bytes");
        }
        if (!std::isfinite(c.mass) || c.mass < 0.0) {
            return reject("negative or non-finite candidate mass");
        }
        if (c.mass > max_mass) max_mass = c.mass;
        total_all_bytes += c.aligned_bytes;
        if (c.aligned_bytes > max_single_cand) max_single_cand = c.aligned_bytes;
        layer_all_bytes[(size_t) c.layer] += c.aligned_bytes;
        ++layer_all_cnt[(size_t) c.layer];
    }

    // Deterministic fixed-point integer mass m_int (v5 §3.1.2): positive mass never rounds down to 0.
    std::vector<uint64_t> mass_int(N, 0ull);
    std::vector<uint64_t> D_l((size_t) in.n_layers, 0ull);
    for (size_t i = 0; i < N; ++i) {
        const double m = in.candidates[i].mass;
        if (m > 0.0 && max_mass > 0.0) {
            const double norm = m / max_mass;
            const long long rounded = std::llround(norm * (double) kMassScale);
            mass_int[i] = rounded > 1 ? (uint64_t) rounded : 1ull;
            D_l[(size_t) in.candidates[i].layer] += mass_int[i];
        }
    }

    const uint64_t alpha_p = (uint64_t) std::llround(in.borrow_alpha * (double) kAlphaDenom);
    const uint64_t alpha_q = kAlphaDenom;
    const uint64_t max_slots0 = in.max_slots0 > 0 ? in.max_slots0 : std::numeric_limits<uint64_t>::max();
    const uint64_t max_slotsh = in.max_slotsh > 0 ? in.max_slotsh : std::numeric_limits<uint64_t>::max();
    const uint64_t max_alloc0 = in.max_alloc0 > 0 ? in.max_alloc0 : std::numeric_limits<uint64_t>::max();
    const uint64_t max_alloch = in.max_alloch > 0 ? in.max_alloch : std::numeric_limits<uint64_t>::max();

    // 2. Full-fit check on primary alone with slab = 0 (v5 §3.1.1).
    const bool full_fit_alone =
        (total_all_bytes <= in.cap0_alone) && ((uint64_t) N <= max_slots0) && (max_single_cand <= max_alloc0);
    out.alone_holds_all = full_fit_alone;
    out.floor_opt_disabled = in.elastic_borrower && !in.balance_mass;

    const bool want_helper = (in.caph > 0);
    if (full_fit_alone && !want_helper && !in.force_helper) {
        out.valid = true;
        out.eligible = true;
        out.items.resize(N);
        out.layer_total_mass_int = D_l;
        out.layer_w0_mass_int = D_l;
        out.layer_primary_mass_int = D_l;
        out.layer_helper_mass_int.assign((size_t) in.n_layers, 0ull);
        out.layer_primary_count.assign((size_t) in.n_layers, 0);
        out.layer_helper_count.assign((size_t) in.n_layers, 0);
        out.layer_cpu_count.assign((size_t) in.n_layers, 0);
        uint64_t off0 = 0;
        for (size_t i = 0; i < N; ++i) {
            PlacedExpert pe;
            pe.layer = in.candidates[i].layer;
            pe.expert = in.candidates[i].expert;
            pe.aligned_bytes = in.candidates[i].aligned_bytes;
            pe.mass_int = mass_int[i];
            pe.owner = ExpertOwner::Primary;
            pe.slot = (int32_t) i;
            pe.offset = off0;
            off0 += pe.aligned_bytes;
            out.items[i] = pe;
            ++out.layer_primary_count[(size_t) pe.layer];
        }
        out.primary_held = (int64_t) N;
        out.primary_bytes = total_all_bytes;
        return out;
    }

    // 3. Sort candidate indices deterministically.
    std::vector<size_t> order(N);
    std::iota(order.begin(), order.end(), size_t{0});
    if (in.balance_mass) {
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (mass_int[a] != mass_int[b]) return mass_int[a] > mass_int[b];
            const auto& ca = in.candidates[a];
            const auto& cb = in.candidates[b];
            if (ca.aligned_bytes != cb.aligned_bytes) return ca.aligned_bytes < cb.aligned_bytes;
            if (ca.layer != cb.layer) return ca.layer < cb.layer;
            return ca.expert < cb.expert;
        });
    } else {
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return in.candidates[a].rank < in.candidates[b].rank;
        });
    }

    // Precompute per-layer average blob bytes for Step B cost model.
    std::vector<double> l_blob((size_t) in.n_layers, 0.0);
    for (int64_t l = 0; l < in.n_layers; ++l) {
        if (!in.layer_blob_bytes.empty()) {
            l_blob[(size_t) l] = in.layer_blob_bytes[(size_t) l];
        } else if (layer_all_cnt[(size_t) l] > 0) {
            l_blob[(size_t) l] = (double) layer_all_bytes[(size_t) l] / (double) layer_all_cnt[(size_t) l];
        }
    }

    // Helper lambda to run Steps A, B, and 3 for a fixed MIX slab reservation (`slab_est`).
    auto run_with_slab = [&](bool use_slab, uint64_t slab_est) -> ExpertPlacementTable {
        ExpertPlacementTable res;
        res.generation = in.generation;
        res.input_fingerprint = in.input_fingerprint;
        res.alone_holds_all = full_fit_alone;
        res.mix_slab_enabled = use_slab;
        res.mix_slab_est = slab_est;
        res.floor_opt_disabled = out.floor_opt_disabled;
        res.layer_total_mass_int = D_l;
        res.layer_w0_mass_int.assign((size_t) in.n_layers, 0ull);
        res.layer_primary_mass_int.assign((size_t) in.n_layers, 0ull);
        res.layer_helper_mass_int.assign((size_t) in.n_layers, 0ull);
        res.layer_primary_count.assign((size_t) in.n_layers, 0);
        res.layer_helper_count.assign((size_t) in.n_layers, 0);
        res.layer_cpu_count.assign((size_t) in.n_layers, 0);

        if (use_slab && (slab_est > in.cap0_alone || (want_helper && slab_est > in.cap0_helper))) {
            res.valid = true;
            res.eligible = false;
            res.reject_reason = "MIX slab_est exceeds primary budget";
            return res;
        }
        const uint64_t cap0_alone_eff = use_slab ? (in.cap0_alone - slab_est) : in.cap0_alone;
        const uint64_t cap0_helper_eff =
            want_helper ? (use_slab ? (in.cap0_helper - slab_est) : in.cap0_helper) : cap0_alone_eff;

        // Step A: build alone witness W0 under cap0_alone_eff.
        std::vector<uint8_t> in_w0(N, 0);
        std::vector<std::vector<size_t>> w0_by_layer((size_t) in.n_layers);
        uint64_t w0_bytes = 0;
        uint64_t w0_slots = 0;
        for (size_t idx : order) {
            const auto& c = in.candidates[idx];
            const bool fits = (c.aligned_bytes <= max_alloc0) && (w0_slots < max_slots0) &&
                              (w0_bytes + c.aligned_bytes <= cap0_alone_eff);
            if (!fits) {
                if (!in.balance_mass) break;
                continue;
            }
            w0_bytes += c.aligned_bytes;
            ++w0_slots;
            in_w0[idx] = 1;
            w0_by_layer[(size_t) c.layer].push_back(idx);
            res.layer_w0_mass_int[(size_t) c.layer] += mass_int[idx];
        }

        std::vector<ExpertOwner> owner(N, ExpertOwner::Cpu);
        std::vector<uint8_t> locked(N, 0);
        uint64_t u0 = 0, uh = 0;
        uint64_t slots0 = 0, slotsh = 0;

        if (!want_helper) {
            // Alone-only placement directly uses W0.
            for (size_t idx : order) {
                if (in_w0[idx]) {
                    const auto& c = in.candidates[idx];
                    owner[idx] = ExpertOwner::Primary;
                    u0 += c.aligned_bytes;
                    ++slots0;
                    res.layer_primary_mass_int[(size_t) c.layer] += mass_int[idx];
                    ++res.layer_primary_count[(size_t) c.layer];
                }
            }
        } else if (!in.balance_mass) {
            // Legacy compatibility order: primary fills to first unfit break, then helper to first unfit break.
            bool full0 = false;
            for (size_t idx : order) {
                const auto& c = in.candidates[idx];
                if (!full0) {
                    if (c.aligned_bytes <= max_alloc0 && slots0 < max_slots0 &&
                        u0 + c.aligned_bytes <= cap0_helper_eff) {
                        owner[idx] = ExpertOwner::Primary;
                        u0 += c.aligned_bytes;
                        ++slots0;
                        res.layer_primary_mass_int[(size_t) c.layer] += mass_int[idx];
                        ++res.layer_primary_count[(size_t) c.layer];
                        continue;
                    }
                    full0 = true;
                }
                if (c.aligned_bytes > max_alloch || slotsh >= max_slotsh || uh + c.aligned_bytes > in.caph) break;
                owner[idx] = ExpertOwner::Helper;
                uh += c.aligned_bytes;
                ++slotsh;
                res.layer_helper_mass_int[(size_t) c.layer] += mass_int[idx];
                ++res.layer_helper_count[(size_t) c.layer];
            }
        } else {
            // Step A floor reservation L0 when elastic_borrower && balance_mass && alpha_p > 0.
            if (in.elastic_borrower && alpha_p > 0) {
                uint64_t l0_bytes = 0;
                uint64_t l0_slots = 0;
                for (int64_t l = 0; l < in.n_layers; ++l) {
                    if (D_l[(size_t) l] == 0 || res.layer_w0_mass_int[(size_t) l] == 0) continue;
                    const uint64_t target_lhs_div_q = alpha_p * res.layer_w0_mass_int[(size_t) l];
                    uint64_t cur_mass = 0;
                    for (size_t idx : w0_by_layer[(size_t) l]) {
                        if (alpha_q * cur_mass >= target_lhs_div_q) break;
                        const auto& c = in.candidates[idx];
                        if (c.aligned_bytes > max_alloc0) {
                            res.valid = true;
                            res.eligible = false;
                            res.reject_reason = "elastic floor L0 item exceeds max_alloc0";
                            return res;
                        }
                        locked[idx] = 1;
                        owner[idx] = ExpertOwner::Primary;
                        l0_bytes += c.aligned_bytes;
                        ++l0_slots;
                        cur_mass += mass_int[idx];
                        res.layer_primary_mass_int[(size_t) l] += mass_int[idx];
                        ++res.layer_primary_count[(size_t) l];
                    }
                }
                // Explicit real-amount check against cap0_helper_eff (v5 §3.1.2 Step A): reject if exceeded.
                if (l0_bytes > cap0_helper_eff || l0_slots > max_slots0) {
                    res.valid = true;
                    res.eligible = false;
                    res.reject_reason = "elastic floor L0 exceeds cap0_helper";
                    return res;
                }
                u0 = l0_bytes;
                slots0 = l0_slots;
            }

            // Step B: 3-way Main / Helper / CPU LPT using §4.2-isomorphic layer_ms.
            auto layer_cost = [&](int64_t l, uint64_t s0, uint64_t sh, int64_t hcnt) -> double {
                const uint64_t dl = D_l[(size_t) l];
                const double hit0 = dl > 0 ? (double) s0 / (double) dl : 1.0;
                const double hith = dl > 0 ? (double) sh / (double) dl : 0.0;
                const double e_l = in.rows * in.experts_per_row * l_blob[(size_t) l];
                const double rt_l = !in.layer_rt_ms.empty() ? in.layer_rt_ms[(size_t) l] : in.rt_ms;
                const double t_prim = e_l * hit0 / in.bw0;
                const double t_cpu = e_l * std::max(0.0, 1.0 - hit0 - hith) * in.tail_keep / in.cpu_bw * in.link_scale0;
                const double t_help = hcnt > 0 ? (e_l * hith / in.bwh + rt_l) : 0.0;
                return (hcnt > 0 ? in.submit_ms : 0.0) + std::max({t_prim, t_cpu, t_help});
            };

            for (size_t idx : order) {
                if (locked[idx]) continue;
                const auto& c = in.candidates[idx];
                const int64_t l = c.layer;
                const uint64_t m = mass_int[idx];
                const uint64_t s0 = res.layer_primary_mass_int[(size_t) l];
                const uint64_t sh = res.layer_helper_mass_int[(size_t) l];
                const int64_t hc = res.layer_helper_count[(size_t) l];

                const bool can0 = (c.aligned_bytes <= max_alloc0) && (slots0 < max_slots0) &&
                                  (u0 + c.aligned_bytes <= cap0_helper_eff);
                const bool canh = (c.aligned_bytes <= max_alloch) && (slotsh < max_slotsh) &&
                                  (uh + c.aligned_bytes <= in.caph);

                ExpertOwner pick = ExpertOwner::Cpu;
                double best_cost = layer_cost(l, s0, sh, hc);
                // Ties prefer Primary > Helper > CPU (v5 §3.1.2 Step B).
                if (can0) {
                    const double c0 = layer_cost(l, s0 + m, sh, hc);
                    if (c0 <= best_cost) {
                        best_cost = c0;
                        pick = ExpertOwner::Primary;
                    }
                }
                if (canh) {
                    const double ch = layer_cost(l, s0, sh + m, hc + 1);
                    if (ch < best_cost || (pick == ExpertOwner::Cpu && ch <= best_cost)) {
                        best_cost = ch;
                        pick = ExpertOwner::Helper;
                    }
                }
                owner[idx] = pick;
                if (pick == ExpertOwner::Primary) {
                    u0 += c.aligned_bytes;
                    ++slots0;
                    res.layer_primary_mass_int[(size_t) l] += m;
                    ++res.layer_primary_count[(size_t) l];
                } else if (pick == ExpertOwner::Helper) {
                    uh += c.aligned_bytes;
                    ++slotsh;
                    res.layer_helper_mass_int[(size_t) l] += m;
                    ++res.layer_helper_count[(size_t) l];
                }
            }
        }

        // Step 3: Post-verification (exact slab, RAM budget, floor invariants, owner uniqueness, helper_held > 0).
        std::vector<uint64_t> nonprim_by_layer((size_t) in.n_layers, 0ull);
        res.items.resize(N);
        uint64_t off0 = 0, offh = 0, offc = 0;
        int32_t sl0 = 0, slh = 0, slc = 0;
        for (size_t i = 0; i < N; ++i) {
            const auto& c = in.candidates[i];
            PlacedExpert pe;
            pe.layer = c.layer;
            pe.expert = c.expert;
            pe.aligned_bytes = c.aligned_bytes;
            pe.mass_int = mass_int[i];
            pe.owner = owner[i];
            if (pe.owner == ExpertOwner::Primary) {
                pe.slot = sl0++;
                pe.offset = off0;
                off0 += pe.aligned_bytes;
                ++res.primary_held;
                res.primary_bytes += pe.aligned_bytes;
            } else if (pe.owner == ExpertOwner::Helper) {
                pe.slot = slh++;
                pe.offset = offh;
                offh += pe.aligned_bytes;
                ++res.helper_held;
                res.helper_bytes += pe.aligned_bytes;
                res.nonprimary_bytes += pe.aligned_bytes;
                nonprim_by_layer[(size_t) pe.layer] += pe.aligned_bytes;
            } else {
                pe.slot = slc++;
                pe.offset = offc;
                offc += pe.aligned_bytes;
                ++res.cpu_held;
                res.cpu_bytes += pe.aligned_bytes;
                res.nonprimary_bytes += pe.aligned_bytes;
                ++res.layer_cpu_count[(size_t) pe.layer];
                nonprim_by_layer[(size_t) pe.layer] += pe.aligned_bytes;
            }
            res.items[i] = pe;
        }

        uint64_t slab_exact = 0;
        if (in.is_mix && use_slab) {
            for (int64_t l = 0; l < in.n_layers; ++l) {
                slab_exact = std::max(slab_exact, placement_align256(nonprim_by_layer[(size_t) l]));
            }
        }
        res.mix_slab_exact = slab_exact;
        res.valid = true;

        const uint64_t primary_budget = want_helper ? in.cap0_helper : in.cap0_alone;
        if (res.primary_bytes + slab_exact > primary_budget) {
            res.eligible = false;
            res.reject_reason = "primary_bytes + slab_exact exceeds primary budget";
            return res;
        }
        if (res.helper_bytes > in.caph) {
            res.eligible = false;
            res.reject_reason = "helper_bytes exceeds caph";
            return res;
        }
        if (res.nonprimary_bytes > in.host_ram_cap) {
            res.eligible = false;
            res.reject_reason = "non-primary shadow exceeds host RAM budget";
            return res;
        }
        if (want_helper && in.elastic_borrower && in.balance_mass && alpha_p > 0) {
            for (int64_t l = 0; l < in.n_layers; ++l) {
                if (D_l[(size_t) l] == 0) continue;
                if (alpha_q * res.layer_primary_mass_int[(size_t) l] < alpha_p * res.layer_w0_mass_int[(size_t) l]) {
                    res.eligible = false;
                    res.reject_reason = "elastic floor post-check failed on layer " + std::to_string(l);
                    return res;
                }
            }
        }
        if (want_helper && res.helper_held <= 0) {
            res.eligible = false;
            res.reject_reason = "helper_held == 0";
            return res;
        }
        res.eligible = true;
        return res;
    };

    if (in.is_mix && in.allow_mix_slab) {
        uint64_t slab_est = 0;
        for (int64_t l = 0; l < in.n_layers; ++l) {
            slab_est = std::max(slab_est, placement_align256(layer_all_bytes[(size_t) l]));
        }
        ExpertPlacementTable with_slab = run_with_slab(true, slab_est);
        if (with_slab.eligible) return with_slab;
        // Fallback when slab_est alone does not fit: re-verify with slab disabled (full CPU overflow prefill).
        if (with_slab.reject_reason == "MIX slab_est exceeds primary budget") {
            return run_with_slab(false, 0ull);
        }
        return with_slab;
    }

    return run_with_slab(false, 0ull);
}

}  // namespace strata::core
