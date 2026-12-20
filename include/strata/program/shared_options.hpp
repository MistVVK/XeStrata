// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/program/shared_options.hpp - the engine options that Qwen3.8-Flash-Next's engine (generate.cpp) and
// the other models' (plain_generate.cpp) take with one meaning, parsed in one place: each engine points the fields at
// its own options (a null field: that engine does not take the option, and it falls to the engine's own parsing).
// One parser, so an option the two take cannot come to mean two things (PlainModel had --adapt-min-gain's 1.5 fixed
// in its code while the other engine took the option, 943abb056).
#pragma once

#include "strata/core/split_role.hpp"
#include "strata/core/window_rows.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/env.hpp"
#include "strata/program/phase_sampling.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {

/// --expert-cache means the same thing in both engines: `auto` asks for a capacity-led tier (-1), an explicit
/// 0 is off (a profile must not turn it back on), and a positive number caps the slots.  The engines' defaults
/// are auto; the tier is filled from this run's routing unless a profile is given as a head start.
inline int64_t expert_cache_request(const std::string& value) {
    return value == "auto" || value.empty() ? -1 : (int64_t) std::strtoll(value.c_str(), nullptr, 10);
}

inline long long parse_vram_reserve_mib(const char* s, bool default_gib = false) {
    if (s == nullptr || *s == '\0') return 0;
    std::string raw(s);
    while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) raw.pop_back();
    std::string low;
    low.reserve(raw.size());
    for (char ch : raw) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    bool use_gib = default_gib;
    size_t num_len = low.size();
    auto trim_suffix = [&](const char* suf, bool is_gib) {
        const size_t slen = std::strlen(suf);
        if (low.size() > slen && low.compare(low.size() - slen, slen, suf) == 0) {
            num_len = low.size() - slen;
            use_gib = is_gib;
            return true;
        }
        return false;
    };
    if (!trim_suffix("gib", true) && !trim_suffix("mib", false) && !trim_suffix("gb", true) &&
        !trim_suffix("mb", false) && !trim_suffix("g", true)) {
        (void) trim_suffix("m", false);
    }
    const std::string num = raw.substr(0, num_len);
    long long out = 0;
    if (!use_gib && num.find_first_of(".eE") == std::string::npos) {
        out = std::strtoll(num.c_str(), nullptr, 10);
    } else {
        const double val = std::strtod(num.c_str(), nullptr);
        if (!std::isfinite(val)) return 0;
        out = use_gib ? std::llround(val * 1024.0) : std::llround(val);
    }
    return (out < 0 && out > std::numeric_limits<long long>::min()) ? std::llabs(out) : std::max(0LL, out);
}

struct SharedOptionFields {
    const char* who = "xestrata";   ///< the engine's name in its messages
    // the adaptive tier
    int* adapt_every = nullptr;
    bool* adapt_every_given = nullptr;
    int* adapt_swaps = nullptr;
    float* adapt_min_gain = nullptr;
    float* adapt_decay = nullptr;
    std::string* expert_profile = nullptr;
    std::string* expert_profile_save = nullptr;
    double* expert_profile_save_min = nullptr;
    // the context, the output and the sampling
    int64_t* max_context = nullptr;
    int64_t* max_new = nullptr;
    float* temperature = nullptr;
    int* top_k = nullptr;
    float* top_p = nullptr;
    uint64_t* seed = nullptr;
    bool* greedy = nullptr;   ///< --seed turns it off
    // phase-linked sampling & fixed-reference EDT (both engines, check_option_scope parity)
    float* think_temperature = nullptr;
    float* tool_temperature = nullptr;
    std::vector<int32_t>* phase_think_ids = nullptr;
    std::vector<int32_t>* phase_ans_ids = nullptr;
    std::vector<int32_t>* phase_tool_ids = nullptr;
    std::vector<int32_t>* phase_end_ids = nullptr;
    bool* edt = nullptr;
    float* edt_min = nullptr;
    float* edt_max = nullptr;
    float* edt_kref = nullptr;
    // Norm-layer Weight-Space Sampling (WSS) and Failure Logit Extrapolation (FLEx)
    float* wss_scale = nullptr;
    uint64_t* wss_seed = nullptr;
    float* flex_lambda = nullptr;
    float* flex_alpha = nullptr;
    int* flex_max_tokens = nullptr;
    bool* flex_cli_given = nullptr;
    // speculative decoding
    int* spec = nullptr;
    /// --spec auto: the window is one of the candidates the serve engine measures at its start (strata/spec/
    /// draft_probe.hpp), from `spec_auto_default` (its largest) down; a number is kept as given
    bool* spec_auto = nullptr;
    int spec_auto_default = 4;
    std::string* spec_window = nullptr;
    bool* spec_window_given = nullptr;
    bool spec_window_all = false;   ///< --spec-window all is taken (PlainModel's every-draft window)
    double* spec_min_p = nullptr;
    std::string* window_hashes = nullptr;   ///< --window-hashes PATH: a fingerprint line per verify window
    /// --serve, --draft-costs FILE / --draft-costs-key TEXT: the window costs' table (strata/spec/draft_policy.hpp,
    /// DraftCosts) and the server's part of what it is valid for
    std::string* draft_costs = nullptr;
    std::string* draft_costs_key = nullptr;
    // memory
    bool* mmap_experts = nullptr;
    bool* stream_experts = nullptr;
    int64_t* vram_free_mib = nullptr;
    bool* vram_elastic = nullptr;
    int64_t* vram_segment_mib = nullptr;
    int* pool_workers = nullptr;
    bool prefill_cpu_share = false;   ///< --prefill-cpu-share (prefill::set_cpu_share) is taken
    // the rotation
    std::string* rope_scaling = nullptr;
    double* rope_scale = nullptr;
    double* rope_freq_base = nullptr;
    double* rope_freq_scale = nullptr;
    double* yarn_orig_ctx = nullptr;
    // the rest of what the two engines take with one meaning
    bool* serve = nullptr;
    bool* vision = nullptr;
    std::string* vision_mmproj = nullptr;
    int64_t* vision_max_tokens = nullptr;
    int64_t* vision_min_tokens = nullptr;
    bool* stop_eos = nullptr;
    bool* session_save_reclaim = nullptr;
    bool* prompt_cache_tail = nullptr;
    bool* prompt_cache_spread = nullptr;
    bool* conversation_save_compress = nullptr;
    bool* no_host_worker = nullptr;      ///< generate: true
    bool* pool_host_works = nullptr;     ///< plain: false
    int* batch_mtp_int = nullptr;        ///< generate's int
    bool* batch_mtp_bool = nullptr;      ///< plain's bool
    int* adapt_async_int = nullptr;      ///< generate's int
    bool* adapt_async_bool = nullptr;    ///< plain's bool
    bool* coupled_draft = nullptr;
    int* kv_grow = nullptr;
    /// --kv-resident N|auto|off (both engines): -1 auto, 0 off, >0 the resident cells a layer.
    int64_t* kv_resident = nullptr;
    /// --kv-vram N|off: simultaneous GPU+CPU split KV decode (keep N trailing cells per layer in VRAM, attend older
    /// cells from pinned host RAM on parallel CPU threads and merge via log-sum-exp partial/finalize). 0: off.
    int64_t* kv_vram = nullptr;
    /// --prefix-cache DIR: persistent exact prefix cache folder (0700, page-cache-bypass direct I/O across restarts).
    std::string* prefix_cache = nullptr;
    std::string* conversation_save = nullptr;
    std::string* dump_logits = nullptr;
    std::string* dump_routing = nullptr;
    std::string* pool_cores = nullptr;
    std::string* shared_expert_arena = nullptr;
    std::string* expert_cache_remote_placement = nullptr;
    std::string* remote_device = nullptr; ///< --remote-device D[,D2..]|auto: helper GPU(s) for remote expert tier
    int* expert_cache = nullptr;         ///< auto -> -1
    bool gpu_consume = false;            ///< --gpu: applied at startup, before the runtime
    std::vector<std::pair<std::string, float>>* cvec_files = nullptr;
    int* cvec_first = nullptr;
    int* cvec_last = nullptr;
    int* cvec_mode = nullptr;
    int* cvec_single = nullptr;
    /// --moe-top-k K / --moe-top-k-prefill K / --moe-top-k-core K: the routed experts a token takes in decode (and
    /// the verify windows), in the prompt's windows, and in a looped model's core layers during the prompt; 0 keeps
    /// the model's own count, an unset prefill value follows --moe-top-k and an unset core value the prefill one.
    /// Defaults from XESTRATA_MOE_TOPK / _PREFILL / _CORE (moe_top_k_from_env); the engine checks K against its model.
    int* moe_top_k = nullptr;
    int* moe_top_k_prefill = nullptr;
    int* moe_top_k_core = nullptr;
    /// --moe-ced-theta T / --moe-ced-native-k N: Multi-Gear Non-Renormalized CED-MoE (arXiv:2611.34983).
    /// Native top-N weights normalized over N experts and truncated without renormalization; T in (0, 0.99)
    /// enables prefix-relative deferral (skipping deferred experts with 0 FLOPs / 0 PCIe / 0 CPU compute).
    /// Defaults from XESTRATA_MOE_CED_THETA / XESTRATA_MOE_CED_NATIVE_K.
    float* moe_ced_theta = nullptr;
    int* moe_ced_native_k = nullptr;
    /// --llkv-path PATH / --llkv-min-tokens N: Coda-preserving 24/48L or 36/48L LLKV+QSA projector (`LLK1` binary)
    /// for looped models on intermediate prefill chunks of at least N tokens (default 256; final chunk and decode stay
    /// exact 48L).  Defaults from XESTRATA_LLKV_PATH / XESTRATA_LLKV_MIN_TOKENS.
    std::string* llkv_path = nullptr;
    int* llkv_min_tokens = nullptr;
    int* prompt_cache = nullptr;         ///< max 0
    int* suffix_draft = nullptr;         ///< max 0
    int* lookup_chain = nullptr;
    int lookup_chain_lo = 0, lookup_chain_hi = -1;   ///< generate 0..7; plain 0.. (hi < lo: no upper bound)
    int* lookup_chain_min = nullptr;
    int lookup_chain_min_lo = 1;         ///< generate 3; plain 1
    int* ngram_chain = nullptr;          ///< --ngram-chain N: append up to N prompt/output n-gram tokens onto drafts
    int ngram_chain_lo = 0, ngram_chain_hi = -1;
    int* pipeline_windows = nullptr;
    bool* pipeline_windows_auto = nullptr;
    strata::core::Origin* pipeline_windows_origin = nullptr;
    int pipeline_windows_hi = -1;        ///< generate 2; plain no upper bound
    std::string* tp = nullptr;           ///< --tp auto|off|2|4
    strata::core::Origin* tp_origin = nullptr;
    bool wide_window = false;            ///< --wide-window auto|off|on (core::set_wide_window, window_rows.hpp)
    int* adapt_mib_per_token = nullptr;
    bool adapt_mib_clamp0 = false;       ///< generate: max 0; plain as it is
    int* batch = nullptr;                ///< --batch / --slots
    bool batch_clamp0 = false;           ///< plain: max 0; generate as it is
    int* expert_cache_remote = nullptr;  ///< --expert-cache-device1/2/3, an array of 3
    bool expert_cache_remote_clamp0 = false;   ///< plain: max 0
    bool* split_roles_helper = nullptr;  ///< --split-roles any|helper|auto-elastic (helper: true)
    strata::core::SplitRolesMode* split_roles_mode = nullptr;
    bool* split_roles_explicit = nullptr;  ///< true when explicitly supplied (not server-implicit)
    bool* split_skip_if_fits = nullptr;  ///< --split-skip-if-fits: the first GPU alone when it holds every profiled pair
    strata::core::SkipIfFitsMode* split_skip_mode = nullptr;
    strata::core::Origin* split_skip_origin = nullptr;
    int* pool_tasks = nullptr;
    const char* pool_tasks_msg = nullptr;      ///< the engine's own error line
    bool pool_tasks_strict = false;            ///< generate: the whole value an integer
    int64_t* prompt_cache_every = nullptr;
    int64_t* prompt_cache_root = nullptr;
    int64_t* reply_checkpoint_every = nullptr;
    int64_t* short_read = nullptr;
    bool* short_read_given = nullptr;
    int64_t* turn_token = nullptr;             ///< generate: as it is
    int64_t* tail_role_token = nullptr;
    int32_t* turn_token_i32 = nullptr;         ///< plain: max(-1, v)
    int32_t* tail_role_token_i32 = nullptr;
    int* vram_reserve_mib = nullptr;           ///< generate: int, no clamp
    bool* vram_reserve_given = nullptr;
    int64_t* vram_reserve_mib_i64 = nullptr;   ///< plain: max 0
    int* vram_reserve_later_mib = nullptr;
    int64_t* vram_reserve_later_mib_i64 = nullptr;
    double* pcie_frac = nullptr;
    bool pcie_frac_validate = false;           ///< plain: 0..1, else the error
    double* yarn_ext_factor = nullptr;
    double* yarn_attn_factor = nullptr;
    double* yarn_beta_fast = nullptr;
    double* yarn_beta_slow = nullptr;
    bool yarn_validate = false;                ///< plain: finite, ext >= -1, the rest > 0
    std::string* aux_cpus = nullptr;           ///< parse_spec checked, who in the error
    int* batch_groups = nullptr;
    bool* batch_groups_set = nullptr;          ///< generate
    bool* batch_groups_auto = nullptr;         ///< generate
    bool batch_groups_plain = false;           ///< plain: auto -> -1, else max 1
    // the conversation cache / save / memory group (parse_conversation_option): generate checks the value strictly
    // (from_chars, a per-option limit, its error); plain takes strtoll's value clamped to 0 and converts it itself
    bool conv_strict = false;
    int64_t* conversation_cache_mib = nullptr;
    int* conversation_cache_slots = nullptr;
    int64_t* conversation_cache_min_free_mib = nullptr;
    int64_t* conversation_cache_min_tokens = nullptr;
    int64_t* conversation_cache_park_gain = nullptr;
    int* conversation_save_checkpoints = nullptr;
    int64_t* conversation_save_mib = nullptr;
    int64_t* conversation_save_hours = nullptr;
    int64_t* conversation_save_queue_mib = nullptr;
    int64_t* conversation_save_min_tokens = nullptr;
    int64_t* session_min_free_mib = nullptr;
    int64_t* memory_limit_mib = nullptr;
    int64_t* ram_reserve_mib = nullptr;
};

/// A --moe-top-k value: a whole number of experts, 0 for the model's own count.
inline bool parse_moe_top_k(const char* v, int& out) {
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 0 || n > 65536) return false;
    out = (int) n;
    return true;
}

/// A --moe-ced-theta value: finite float in [0, 0.99), 0 disables dynamic CED deferral.
inline bool parse_moe_ced_theta(const char* v, float& out) {
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    if (end == v || *end != '\0' || !std::isfinite(d) || d < 0.0 || d >= 0.99) return false;
    out = (float) d;
    return true;
}

/// A --llkv-min-tokens value: whole number >= 64.
inline bool parse_llkv_min_tokens(const char* v, int& out) {
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 64 || n > INT32_MAX) return false;
    out = (int) n;
    return true;
}

/// XESTRATA_MOE_TOPK / _PREFILL / _CORE, XESTRATA_MOE_CED_THETA / _NATIVE_K, and XESTRATA_LLKV_PATH / _MIN_TOKENS:
/// defaults set before the command line is parsed (CLI overrides them).  False (said on stderr) on an invalid value.
inline bool moe_top_k_from_env(const SharedOptionFields& f) {
    bool ok = true;
    auto apply = [&](const char* name, const char* v, int* field) {
        if (field == nullptr || v == nullptr || *v == '\0') return;
        if (!parse_moe_top_k(v, *field)) {
            std::fprintf(stderr, "%s: XESTRATA_%s takes a whole number of experts (0: the model's own), not \"%s\"\n",
                         f.who, name, v);
            ok = false;
        }
    };
    // Keep literal keys in strata::env_get(...) so tools/settings_register.py tracks each setting.
    apply("MOE_TOPK", strata::env_get("MOE_TOPK"), f.moe_top_k);
    apply("MOE_TOPK_PREFILL", strata::env_get("MOE_TOPK_PREFILL"), f.moe_top_k_prefill);
    apply("MOE_TOPK_CORE", strata::env_get("MOE_TOPK_CORE"), f.moe_top_k_core);
    apply("MOE_CED_NATIVE_K", strata::env_get("MOE_CED_NATIVE_K"), f.moe_ced_native_k);
    if (f.moe_ced_theta != nullptr) {
        if (const char* v = strata::env_get("MOE_CED_THETA"); v != nullptr && *v != '\0') {
            if (!parse_moe_ced_theta(v, *f.moe_ced_theta)) {
                std::fprintf(stderr, "%s: XESTRATA_MOE_CED_THETA takes a number in [0, 0.99), not \"%s\"\n",
                             f.who, v);
                ok = false;
            }
        }
    }
    if (f.llkv_path != nullptr) {
        if (const char* v = strata::env_get("LLKV_PATH"); v != nullptr && *v != '\0') {
            *f.llkv_path = v;
        }
    }
    if (f.llkv_min_tokens != nullptr) {
        if (const char* v = strata::env_get("LLKV_MIN_TOKENS"); v != nullptr && *v != '\0') {
            if (!parse_llkv_min_tokens(v, *f.llkv_min_tokens)) {
                std::fprintf(stderr, "%s: XESTRATA_LLKV_MIN_TOKENS takes an integer >= 64, not \"%s\"\n",
                             f.who, v);
                ok = false;
            }
        }
    }
    return ok;
}

/// 1: `a` was one of them (its value taken through `next(name)`), 0: it is not (or this engine does not take it),
/// -1: a value it refuses (said on stderr; the engine stops with 2).
template <class Next>
int parse_shared_option(const std::string& a, Next&& next, const SharedOptionFields& f) {
    auto i64 = [&](int64_t* p) { *p = std::strtoll(next(a.c_str()), nullptr, 10); return 1; };
    auto f64 = [&](double* p) { *p = std::strtod(next(a.c_str()), nullptr); return 1; };
    if (a == "--wide-window" && f.wide_window) {
        const char* v = next(a.c_str());
        strata::core::WideWindow w;
        if (!strata::core::parse_wide_window(v, w)) {
            std::fprintf(stderr, "%s: --wide-window takes auto, off or on, not %s\n", f.who, v);
            return -1;
        }
        strata::core::set_wide_window(w);
        return 1;
    }
    if (a == "--adapt-every" && f.adapt_every) {
        *f.adapt_every = (int) std::strtol(next(a.c_str()), nullptr, 10);
        if (f.adapt_every_given) *f.adapt_every_given = true;
        return 1;
    }
    if (a == "--adapt-swaps" && f.adapt_swaps) { *f.adapt_swaps = (int) std::strtol(next(a.c_str()), nullptr, 10); return 1; }
    if (a == "--adapt-min-gain" && f.adapt_min_gain) { *f.adapt_min_gain = std::strtof(next(a.c_str()), nullptr); return 1; }
    if (a == "--adapt-decay" && f.adapt_decay) {
        // inside 0..1 it forgets old routing; above 1 the counts grow without end and the swap gains turn NaN, which
        // breaks the sort that orders the swaps: an unusable value runs with the default, said (upstream 4a7e373da)
        const double v = std::strtod(next(a.c_str()), nullptr);
        *f.adapt_decay = std::isfinite(v) && v >= 0.0 && v <= 1.0 ? (float) v : 0.7f;
        if (*f.adapt_decay != (float) v)
            std::fprintf(stderr, "xestrata: --adapt-decay %g is not between 0 and 1; using 0.7 (counts above 1 grow without "
                                 "end and the swap gains turn NaN)\n", v);
        return 1;
    }
    if (a == "--expert-profile" && f.expert_profile) { *f.expert_profile = next(a.c_str()); return 1; }
    if (a == "--expert-profile-save" && f.expert_profile_save) { *f.expert_profile_save = next(a.c_str()); return 1; }
    if (a == "--expert-profile-save-every" && f.expert_profile_save_min) return f64(f.expert_profile_save_min);
    if (a == "--max-context" && f.max_context) {
        const char* v = next(a.c_str());
        if (std::string(v) == "auto") {
            *f.max_context = 0;
            return 1;
        }
        char* end = nullptr;
        const long long n = std::strtoll(v, &end, 10);
        if (end == v || *end != '\0') {
            std::fprintf(stderr, "%s: --max-context takes a positive integer or auto, not \"%s\"\n", f.who, v);
            return -1;
        }
        *f.max_context = n <= 0 ? -1 : n;
        return 1;
    }
    if (a == "--max-new" && f.max_new) return i64(f.max_new);
    if (a == "--temperature" && f.temperature) { *f.temperature = std::strtof(next(a.c_str()), nullptr); return 1; }
    if (a == "--top-k" && f.top_k) { *f.top_k = (int) std::strtol(next(a.c_str()), nullptr, 10); return 1; }
    if (a == "--top-p" && f.top_p) { *f.top_p = std::strtof(next(a.c_str()), nullptr); return 1; }
    if (a == "--seed" && f.seed) {
        *f.seed = std::strtoull(next(a.c_str()), nullptr, 10);
        if (f.greedy) *f.greedy = false;
        return 1;
    }
    if (a == "--wss-scale" && f.wss_scale) {
        const char* v = next(a.c_str());
        if (std::string(v) == "auto") {
            *f.wss_scale = -1.0f;
            return 1;
        }
        char* end = nullptr;
        const float val = std::strtof(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(val) || val < 0.0f || val > 0.5f) {
            std::fprintf(stderr, "%s: --wss-scale takes auto or a number in [0, 0.5], not \"%s\"\n", f.who, v);
            return -1;
        }
        *f.wss_scale = val;
        return 1;
    }
    if (a == "--wss-seed" && f.wss_seed) {
        *f.wss_seed = std::strtoull(next(a.c_str()), nullptr, 10);
        return 1;
    }
    if (a == "--flex-lambda" && f.flex_lambda) {
        const char* v = next(a.c_str());
        char* end = nullptr;
        const float val = std::strtof(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(val) || val < 0.0f || val > 5.0f) {
            std::fprintf(stderr, "%s: --flex-lambda takes a number in [0, 5], not \"%s\"\n", f.who, v);
            return -1;
        }
        *f.flex_lambda = val;
        if (f.flex_cli_given) *f.flex_cli_given = true;
        return 1;
    }
    if (a == "--flex-alpha" && f.flex_alpha) {
        const char* v = next(a.c_str());
        char* end = nullptr;
        const float val = std::strtof(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(val) || val <= 0.0f || val > 1.0f) {
            std::fprintf(stderr, "%s: --flex-alpha takes a number in (0, 1], not \"%s\"\n", f.who, v);
            return -1;
        }
        *f.flex_alpha = val;
        if (f.flex_cli_given) *f.flex_cli_given = true;
        return 1;
    }
    if (a == "--flex-max-tokens" && f.flex_max_tokens) {
        const char* v = next(a.c_str());
        char* end = nullptr;
        const long val = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || val < 0) {
            std::fprintf(stderr, "%s: --flex-max-tokens takes an integer >= 0, not \"%s\"\n", f.who, v);
            return -1;
        }
        *f.flex_max_tokens = (int) val;
        if (f.flex_cli_given) *f.flex_cli_given = true;
        return 1;
    }
    if (a == "--think-temperature" && f.think_temperature) {
        const char* v = next(a.c_str());
        char* end = nullptr;
        const float val = std::strtof(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(val) || val < 0.0f) {
            std::fprintf(stderr, "%s: --think-temperature takes a number >= 0, not \"%s\"\n", f.who, v);
            return -1;
        }
        *f.think_temperature = val;
        return 1;
    }
    if (a == "--tool-temperature" && f.tool_temperature) {
        const char* v = next(a.c_str());
        char* end = nullptr;
        const float val = std::strtof(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(val) || val < 0.0f) {
            std::fprintf(stderr, "%s: --tool-temperature takes a number >= 0, not \"%s\"\n", f.who, v);
            return -1;
        }
        *f.tool_temperature = val;
        return 1;
    }
    for (const auto& [name, field] :
         {std::pair<const char*, std::vector<int32_t>*>{"--phase-think-ids", f.phase_think_ids},
          std::pair<const char*, std::vector<int32_t>*>{"--phase-ans-ids", f.phase_ans_ids},
          std::pair<const char*, std::vector<int32_t>*>{"--phase-tool-ids", f.phase_tool_ids},
          std::pair<const char*, std::vector<int32_t>*>{"--phase-end-ids", f.phase_end_ids}}) {
        if (a != name || field == nullptr) continue;
        const char* v = next(a.c_str());
        if (!parse_phase_ids_csv(v, *field)) {
            std::fprintf(stderr, "%s: %s takes comma-separated nonnegative token IDs, not \"%s\"\n", f.who, name, v);
            return -1;
        }
        return 1;
    }
    if (a == "--edt" && f.edt) {
        const std::string v = next(a.c_str());
        if (v == "on" || v == "1" || v == "true") *f.edt = true;
        else if (v == "off" || v == "0" || v == "false") *f.edt = false;
        else {
            std::fprintf(stderr, "%s: --edt takes on or off, not \"%s\"\n", f.who, v.c_str());
            return -1;
        }
        return 1;
    }
    if (a == "--edt-min" && f.edt_min) { *f.edt_min = std::strtof(next(a.c_str()), nullptr); return 1; }
    if (a == "--edt-max" && f.edt_max) { *f.edt_max = std::strtof(next(a.c_str()), nullptr); return 1; }
    if (a == "--edt-kref" && f.edt_kref) { *f.edt_kref = std::strtof(next(a.c_str()), nullptr); return 1; }
    if (a == "--spec" && f.spec) {
        const std::string v = next(a.c_str());
        if (v == "auto" && f.spec_auto) {
            *f.spec_auto = true;
            *f.spec = f.spec_auto_default;
        } else {
            if (f.spec_auto) *f.spec_auto = false;
            *f.spec = (int) std::strtol(v.c_str(), nullptr, 10);
        }
        return 1;
    }
    if (a == "--spec-window" && f.spec_window) {
        *f.spec_window = next(a.c_str());
        if (f.spec_window_given) *f.spec_window_given = true;
        const std::string& v = *f.spec_window;
        if (v != "auto" && v != "min-p" && !(f.spec_window_all && v == "all")) {
            std::fprintf(stderr, "%s: --spec-window takes auto%s or min-p, not %s\n", f.who,
                         f.spec_window_all ? ", all" : "", v.c_str());
            return -1;
        }
        return 1;
    }
    if (a == "--spec-min-p" && f.spec_min_p) {
        *f.spec_min_p = std::clamp(std::strtod(next(a.c_str()), nullptr), 0.0, 1.0);
        return 1;
    }
    if (a == "--window-hashes" && f.window_hashes) { *f.window_hashes = next(a.c_str()); return 1; }
    if (a == "--draft-costs" && f.draft_costs) { *f.draft_costs = next(a.c_str()); return 1; }
    if (a == "--draft-costs-key" && f.draft_costs_key) { *f.draft_costs_key = next(a.c_str()); return 1; }
    if (a == "--mmap-experts" && f.mmap_experts) { *f.mmap_experts = true; return 1; }
    if (a == "--stream-experts" && f.stream_experts) { *f.stream_experts = true; return 1; }
    if (a == "--vram-free-mib" && f.vram_free_mib) {
        *f.vram_free_mib = std::max<int64_t>(0, std::strtoll(next(a.c_str()), nullptr, 10));
        return 1;
    }
    if (a == "--vram-elastic" && f.vram_elastic) { *f.vram_elastic = true; return 1; }
    if (a == "--vram-segment-mib" && f.vram_segment_mib) return i64(f.vram_segment_mib);
    if (a == "--pool-workers" && f.pool_workers) { *f.pool_workers = (int) std::strtol(next(a.c_str()), nullptr, 10); return 1; }
    if (a == "--prefill-cpu-share" && f.prefill_cpu_share) {
        const std::string v = next(a.c_str());
        strata::prefill::set_cpu_share(v == "auto" ? -1.0 : std::max(0.0, std::strtod(v.c_str(), nullptr)));
        return 1;
    }
    if (a == "--rope-scaling" && f.rope_scaling) { *f.rope_scaling = next(a.c_str()); return 1; }
    if (a == "--rope-scale" && f.rope_scale) return f64(f.rope_scale);
    if (a == "--rope-freq-base" && f.rope_freq_base) return f64(f.rope_freq_base);
    if (a == "--rope-freq-scale" && f.rope_freq_scale) return f64(f.rope_freq_scale);
    if (a == "--yarn-orig-ctx" && f.yarn_orig_ctx) return f64(f.yarn_orig_ctx);
    // the rest of the two engines' common options
    if (a == "--serve" && f.serve) { *f.serve = true; return 1; }
    if (a == "--vision" && f.vision) { *f.vision = true; return 1; }
    if (a == "--vision-mmproj" && f.vision_mmproj) {
        *f.vision_mmproj = next(a.c_str());
        if (f.vision) *f.vision = true;
        return 1;
    }
    if (a == "--vision-max-tokens" && f.vision_max_tokens) return i64(f.vision_max_tokens);
    if (a == "--vision-min-tokens" && f.vision_min_tokens) return i64(f.vision_min_tokens);
    if (a == "--greedy" && f.greedy) { *f.greedy = true; return 1; }
    if (a == "--stop-eos" && f.stop_eos) { *f.stop_eos = true; return 1; }
    if (a == "--session-save-reclaim" && f.session_save_reclaim) { *f.session_save_reclaim = true; return 1; }
    if (a == "--prompt-cache-tail" && f.prompt_cache_tail) { *f.prompt_cache_tail = true; return 1; }
    if (a == "--prompt-cache-spread" && f.prompt_cache_spread) { *f.prompt_cache_spread = true; return 1; }
    if (a == "--conversation-save-compress" && f.conversation_save_compress) { *f.conversation_save_compress = true; return 1; }
    if (a == "--no-host-worker") {
        if (f.no_host_worker) { *f.no_host_worker = true; return 1; }
        if (f.pool_host_works) { *f.pool_host_works = false; return 1; }
    }
    if (a == "--batch-mtp" || a == "--no-batch-mtp") {
        const bool on = a == "--batch-mtp";
        if (f.batch_mtp_int) { *f.batch_mtp_int = on ? 1 : 0; return 1; }
        if (f.batch_mtp_bool) { *f.batch_mtp_bool = on; return 1; }
    }
    if (a == "--adapt-async") {
        const bool on = std::strtol(next(a.c_str()), nullptr, 10) != 0;
        if (f.adapt_async_int) { *f.adapt_async_int = on ? 1 : 0; return 1; }
        if (f.adapt_async_bool) { *f.adapt_async_bool = on; return 1; }
    }
    if (a == "--coupled-draft" && f.coupled_draft) { *f.coupled_draft = true; return 1; }
    if (a == "--no-coupled-draft" && f.coupled_draft) { *f.coupled_draft = false; return 1; }
    if (a == "--kv-grow" && f.kv_grow) { *f.kv_grow = 1; return 1; }
    if (a == "--no-kv-grow" && f.kv_grow) { *f.kv_grow = 0; return 1; }
    if (a == "--kv-resident" && f.kv_resident) {
        const std::string v = next(a.c_str());
        if (v == "auto") *f.kv_resident = -1;
        else if (v == "off") *f.kv_resident = 0;
        else {
            char* end = nullptr;
            const long long n = std::strtoll(v.c_str(), &end, 10);
            if (end == v.c_str() || *end != '\0' || n < 0) {
                std::fprintf(stderr, "%s: --kv-resident takes N, auto or off, not \"%s\"\n", f.who, v.c_str());
                return -1;
            }
            *f.kv_resident = n;
        }
        return 1;
    }
    if (a == "--kv-vram" && f.kv_vram) {
        const std::string v = next(a.c_str());
        if (v == "off") {
            *f.kv_vram = 0;
        } else {
            char* end = nullptr;
            const long long n = std::strtoll(v.c_str(), &end, 10);
            if (end == v.c_str() || *end != '\0' || n < 0) {
                std::fprintf(stderr, "%s: --kv-vram takes N (>= 0) or off, not \"%s\"\n", f.who, v.c_str());
                return -1;
            }
            *f.kv_vram = n;
        }
        return 1;
    }
    if (a == "--prefix-cache" && f.prefix_cache) { *f.prefix_cache = next(a.c_str()); return 1; }
    if (a == "--conversation-save" && f.conversation_save) { *f.conversation_save = next(a.c_str()); return 1; }
    if (a == "--dump-logits" && f.dump_logits) { *f.dump_logits = next(a.c_str()); return 1; }
    if (a == "--dump-routing" && f.dump_routing) { *f.dump_routing = next(a.c_str()); return 1; }
    if (a == "--pool-cores" && f.pool_cores) { *f.pool_cores = next(a.c_str()); return 1; }
    if (a == "--shared-expert-arena" && f.shared_expert_arena) { *f.shared_expert_arena = next(a.c_str()); return 1; }
    if (a == "--expert-cache-remote-placement" && f.expert_cache_remote_placement) {
        *f.expert_cache_remote_placement = next(a.c_str()); return 1;
    }
    if (a == "--remote-device" && f.remote_device) {
        *f.remote_device = next(a.c_str()); return 1;
    }
    if (a == "--expert-cache" && f.expert_cache) {
        const std::string v = next(a.c_str());
        *f.expert_cache = (int) expert_cache_request(v);
        return 1;
    }
    if (a == "--gpu" && f.gpu_consume) { (void) next(a.c_str()); return 1; }   // applied at startup, before the runtime
    if (a == "--control-vector" && f.cvec_files) { f.cvec_files->push_back({next(a.c_str()), 1.0f}); return 1; }
    if (a == "--control-vector-scaled" && f.cvec_files) {   // FILE:SCALE, comma-separated; the last colon before the scale
        std::stringstream list(next(a.c_str()));
        std::string item;
        while (std::getline(list, item, ',')) {
            const size_t colon = item.rfind(':');
            char* end = nullptr;
            const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
            if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                std::fprintf(stderr, "--control-vector-scaled: expected FILE:SCALE, got '%s'\n", item.c_str());
                return -1;
            }
            f.cvec_files->push_back({item.substr(0, colon), sc});
        }
        return 1;
    }
    if (a == "--control-vector-layer-range" && f.cvec_first && f.cvec_last) {
        *f.cvec_first = (int) std::strtol(next(a.c_str()), nullptr, 10);
        *f.cvec_last = (int) std::strtol(next(a.c_str()), nullptr, 10);
        return 1;
    }
    if (a == "--cvec-mode" && f.cvec_mode) {
        const std::string m = next(a.c_str());
        if (m == "project") *f.cvec_mode = 0;
        else if (m == "add") *f.cvec_mode = 1;
        else if (m == "block-project") *f.cvec_mode = 2;
        else {
            std::fprintf(stderr, "--cvec-mode: add, project or block-project, got '%s'\n", m.c_str());
            return -1;
        }
        return 1;
    }
    if (a == "--cvec-dir" && f.cvec_single) {
        const std::string d = next(a.c_str());
        if (d == "per-layer") *f.cvec_single = -1;
        else if (d.rfind("single:", 0) == 0) {
            char* end = nullptr;
            const long v = std::strtol(d.c_str() + 7, &end, 10);
            if (end == d.c_str() + 7 || *end != '\0' || v < 0 || v > INT32_MAX) {
                std::fprintf(stderr, "--cvec-dir: per-layer or single:L, got '%s'\n", d.c_str());
                return -1;
            }
            *f.cvec_single = (int) v;
        }
        else { std::fprintf(stderr, "--cvec-dir: per-layer or single:L, got '%s'\n", d.c_str()); return -1; }
        return 1;
    }
    for (const auto& [name, field] : {std::pair<const char*, int*>{"--moe-top-k", f.moe_top_k},
                                      std::pair<const char*, int*>{"--moe-top-k-prefill", f.moe_top_k_prefill},
                                      std::pair<const char*, int*>{"--moe-top-k-core", f.moe_top_k_core},
                                      std::pair<const char*, int*>{"--moe-ced-native-k", f.moe_ced_native_k}}) {
        if (a != name || field == nullptr) continue;
        const char* v = next(a.c_str());
        if (!parse_moe_top_k(v, *field)) {
            std::fprintf(stderr, "%s: %s takes a whole number of experts (0: the model's own), not \"%s\"\n", f.who,
                         name, v);
            return -1;
        }
        return 1;
    }
    if (a == "--moe-ced-theta" && f.moe_ced_theta != nullptr) {
        const char* v = next(a.c_str());
        if (!parse_moe_ced_theta(v, *f.moe_ced_theta)) {
            std::fprintf(stderr, "%s: --moe-ced-theta takes a number in [0, 0.99), not \"%s\"\n", f.who, v);
            return -1;
        }
        return 1;
    }
    if (a == "--llkv-path" && f.llkv_path != nullptr) {
        *f.llkv_path = next(a.c_str());
        return 1;
    }
    if (a == "--llkv-min-tokens" && f.llkv_min_tokens != nullptr) {
        const char* v = next(a.c_str());
        if (!parse_llkv_min_tokens(v, *f.llkv_min_tokens)) {
            std::fprintf(stderr, "%s: --llkv-min-tokens takes an integer >= 64, not \"%s\"\n", f.who, v);
            return -1;
        }
        return 1;
    }
    if (a == "--prompt-cache" && f.prompt_cache) { *f.prompt_cache = std::max(0, (int) std::strtol(next(a.c_str()), nullptr, 10)); return 1; }
    if (a == "--suffix-draft" && f.suffix_draft) { *f.suffix_draft = std::max(0, (int) std::strtol(next(a.c_str()), nullptr, 10)); return 1; }
    if (a == "--lookup-chain" && f.lookup_chain) {
        const int v = (int) std::strtol(next(a.c_str()), nullptr, 10);
        *f.lookup_chain = f.lookup_chain_hi < f.lookup_chain_lo ? std::max(f.lookup_chain_lo, v)
                                                               : std::clamp(v, f.lookup_chain_lo, f.lookup_chain_hi);
        return 1;
    }
    if (a == "--lookup-chain-min" && f.lookup_chain_min) {
        *f.lookup_chain_min = std::max(f.lookup_chain_min_lo, (int) std::strtol(next(a.c_str()), nullptr, 10));
        return 1;
    }
    if (a == "--ngram-chain" && f.ngram_chain) {
        const int v = (int) std::strtol(next(a.c_str()), nullptr, 10);
        *f.ngram_chain = f.ngram_chain_hi < f.ngram_chain_lo ? std::max(f.ngram_chain_lo, v)
                                                             : std::clamp(v, f.ngram_chain_lo, f.ngram_chain_hi);
        return 1;
    }
    if (a == "--pipeline-windows" && f.pipeline_windows) {
        const std::string v = next(a.c_str());
        if (v == "auto") {
            if (f.pipeline_windows_auto) *f.pipeline_windows_auto = true;
            if (f.pipeline_windows_origin) *f.pipeline_windows_origin = strata::core::Origin::Explicit;
            *f.pipeline_windows = 0;
            return 1;
        }
        char* end = nullptr;
        const long parsed = std::strtol(v.c_str(), &end, 10);
        if (end == v.c_str() || *end != '\0' || parsed < 0 || parsed > 1000000L) {
            std::fprintf(stderr, "%s: --pipeline-windows takes auto, 0, 1, or 2 (got \"%s\")\n", f.who, v.c_str());
            return -1;
        }
        if (f.pipeline_windows_auto) *f.pipeline_windows_auto = false;
        if (f.pipeline_windows_origin) *f.pipeline_windows_origin = strata::core::Origin::Explicit;
        const int clamped = f.pipeline_windows_hi < 0 ? (int) parsed : std::min(f.pipeline_windows_hi, (int) parsed);
        if (f.pipeline_windows_hi >= 0 && parsed > f.pipeline_windows_hi) {
            std::fprintf(stderr, "%s: --pipeline-windows %ld normalized to %d\n", f.who, parsed, clamped);
        }
        *f.pipeline_windows = clamped;
        return 1;
    }
    if (a == "--tp" && f.tp) {
        const std::string v = next(a.c_str());
        if (v != "auto" && v != "off" && v != "2" && v != "4") {
            std::fprintf(stderr, "%s: --tp takes auto, off, 2, or 4 (got \"%s\")\n", f.who, v.c_str());
            return -1;
        }
        *f.tp = v;
        if (f.tp_origin) *f.tp_origin = strata::core::Origin::Explicit;
        return 1;
    }
    if (a == "--adapt-mib-per-token" && f.adapt_mib_per_token) {
        const int v = (int) std::strtol(next(a.c_str()), nullptr, 10);
        *f.adapt_mib_per_token = f.adapt_mib_clamp0 ? std::max(0, v) : v;
        return 1;
    }
    if ((a == "--batch" || a == "--slots") && f.batch) {
        const int v = (int) std::strtol(next(a.c_str()), nullptr, 10);
        *f.batch = f.batch_clamp0 ? std::max(0, v) : v;
        return 1;
    }
    if ((a == "--expert-cache-device1" || a == "--expert-cache-device2" || a == "--expert-cache-device3") &&
        f.expert_cache_remote) {
        const int v = (int) std::strtol(next(a.c_str()), nullptr, 10);
        f.expert_cache_remote[(size_t) (a.back() - '1')] = f.expert_cache_remote_clamp0 ? std::max(0, v) : v;
        return 1;
    }
    if (a == "--split-skip-if-fits" && f.split_skip_if_fits) {
        *f.split_skip_if_fits = true;
        if (f.split_skip_mode) *f.split_skip_mode = strata::core::SkipIfFitsMode::Force;
        if (f.split_skip_origin) *f.split_skip_origin = strata::core::Origin::Explicit;
        return 1;
    }
    if (a == "--split-skip-mode" && f.split_skip_mode) {
        const std::string v = next(a.c_str());
        if (v == "auto") {
            *f.split_skip_mode = strata::core::SkipIfFitsMode::Auto;
            if (f.split_skip_if_fits) *f.split_skip_if_fits = false;
            if (f.split_skip_origin) *f.split_skip_origin = strata::core::Origin::Explicit;
        } else if (v == "off") {
            *f.split_skip_mode = strata::core::SkipIfFitsMode::Off;
            if (f.split_skip_if_fits) *f.split_skip_if_fits = false;
            if (f.split_skip_origin) *f.split_skip_origin = strata::core::Origin::Explicit;
        } else if (v == "force") {
            *f.split_skip_mode = strata::core::SkipIfFitsMode::Force;
            if (f.split_skip_if_fits) *f.split_skip_if_fits = true;
            if (f.split_skip_origin) *f.split_skip_origin = strata::core::Origin::Explicit;
        } else {
            std::fprintf(stderr, "%s: --split-skip-mode takes auto, off, or force (got \"%s\")\n", f.who, v.c_str());
            return -1;
        }
        return 1;
    }
    if (a == "--split-roles" && (f.split_roles_helper || f.split_roles_mode)) {
        const std::string v = next(a.c_str());
        strata::core::SplitRolesMode m = strata::core::SplitRolesMode::Any;
        if (!strata::core::parse_split_roles_mode(v, m)) {
            std::fprintf(stderr, "xestrata: --split-roles takes any, helper, or auto-elastic (got \"%s\")\n",
                         v.c_str());
            return -1;
        }
        if (f.split_roles_mode) *f.split_roles_mode = m;
        if (f.split_roles_helper) *f.split_roles_helper = (m == strata::core::SplitRolesMode::Helper);
        if (f.split_roles_explicit) {
            const char* imp = strata::env_get("SPLIT_ROLES_IMPLICIT");
            *f.split_roles_explicit = !(imp != nullptr && std::strcmp(imp, "1") == 0);
        }
        return 1;
    }
    if (a == "--pool-tasks" && f.pool_tasks) {
        const char* v = next(a.c_str());
        char* end = nullptr;
        const long tasks = std::strtol(v, &end, 10);
        if ((f.pool_tasks_strict && (end == v || *end != '\0')) || tasks < 0 || tasks > 4096) {
            std::fprintf(stderr, "%s\n", f.pool_tasks_msg != nullptr ? f.pool_tasks_msg : "--pool-tasks takes 0..4096");
            return -1;
        }
        *f.pool_tasks = (int) tasks;
        return 1;
    }
    if (a == "--prompt-cache-every" && f.prompt_cache_every) { *f.prompt_cache_every = std::max<int64_t>(0, std::strtoll(next(a.c_str()), nullptr, 10)); return 1; }
    if (a == "--prompt-cache-root" && f.prompt_cache_root) { *f.prompt_cache_root = std::max<int64_t>(0, std::strtoll(next(a.c_str()), nullptr, 10)); return 1; }
    if (a == "--reply-checkpoint-every" && f.reply_checkpoint_every) { *f.reply_checkpoint_every = std::max<int64_t>(0, std::strtoll(next(a.c_str()), nullptr, 10)); return 1; }
    if (a == "--short-read" && f.short_read) {
        *f.short_read = std::max<int64_t>(0, std::strtoll(next(a.c_str()), nullptr, 10));
        if (f.short_read_given) *f.short_read_given = true;
        return 1;
    }
    if (a == "--turn-token") {
        const long long v = std::strtoll(next(a.c_str()), nullptr, 10);
        if (f.turn_token) { *f.turn_token = v; return 1; }
        if (f.turn_token_i32) { *f.turn_token_i32 = (int32_t) std::max(-1LL, v); return 1; }
    }
    if (a == "--tail-role-token") {
        const long long v = std::strtoll(next(a.c_str()), nullptr, 10);
        if (f.tail_role_token) { *f.tail_role_token = v; return 1; }
        if (f.tail_role_token_i32) { *f.tail_role_token_i32 = (int32_t) std::max(-1LL, v); return 1; }
    }
    if (a == "--vram-reserve-mib" || a == "--vram-reserve-gib") {
        const long long v = parse_vram_reserve_mib(next(a.c_str()), a == "--vram-reserve-gib");
        if (f.vram_reserve_mib) {
            *f.vram_reserve_mib = (int) v;
            if (f.vram_reserve_given) *f.vram_reserve_given = true;
            return 1;
        }
        if (f.vram_reserve_mib_i64) { *f.vram_reserve_mib_i64 = std::max<int64_t>(0, v); return 1; }
    }
    if (a == "--vram-reserve-later-mib" || a == "--vram-reserve-later-gib") {
        const long long v = parse_vram_reserve_mib(next(a.c_str()), a == "--vram-reserve-later-gib");
        if (f.vram_reserve_later_mib) { *f.vram_reserve_later_mib = (int) v; return 1; }
        if (f.vram_reserve_later_mib_i64) { *f.vram_reserve_later_mib_i64 = std::max<int64_t>(0, v); return 1; }
    }
    if (a == "--pcie-frac" && f.pcie_frac) {
        const double v = std::strtod(next(a.c_str()), nullptr);
        if (f.pcie_frac_validate && (!std::isfinite(v) || v < 0.0 || v > 1.0)) {
            std::fprintf(stderr, "%s: --pcie-frac takes 0 .. 1\n", f.who);
            return -1;
        }
        *f.pcie_frac = v;
        return 1;
    }
    if ((a == "--yarn-ext-factor" || a == "--yarn-attn-factor" || a == "--yarn-beta-fast" || a == "--yarn-beta-slow") &&
        (f.yarn_ext_factor || f.yarn_attn_factor || f.yarn_beta_fast || f.yarn_beta_slow)) {
        const double v = std::strtod(next(a.c_str()), nullptr);
        // plain checks them: finite, the ext factor >= -1 (< 0: auto), the rest positive
        if (f.yarn_validate && (!std::isfinite(v) || (a == "--yarn-ext-factor" ? v < -1.0 : v <= 0.0))) {
            std::fprintf(stderr, "%s: %s %g: invalid rope scaling knob\n", f.who, a.c_str(), v);
            return -1;
        }
        double* dst = a == "--yarn-ext-factor"    ? f.yarn_ext_factor
                    : a == "--yarn-attn-factor" ? f.yarn_attn_factor
                    : a == "--yarn-beta-fast"   ? f.yarn_beta_fast
                                                : f.yarn_beta_slow;
        if (dst != nullptr) *dst = v;
        return 1;
    }
    if (a == "--aux-cpus" && f.aux_cpus) {
        *f.aux_cpus = next(a.c_str());
        std::string aerr;
        strata::aux_cpus::Config acfg;
        if (!strata::aux_cpus::parse_spec(*f.aux_cpus, acfg, aerr)) {
            std::fprintf(stderr, "%s: %s\n", f.who, aerr.c_str());
            return -1;
        }
        return 1;
    }
    if (a == "--batch-groups" && f.batch_groups) {
        const std::string v = next(a.c_str());
        if (f.batch_groups_set) *f.batch_groups_set = true;
        if (v == "auto") {
            if (f.batch_groups_auto) *f.batch_groups_auto = true;
            if (f.batch_groups_plain) *f.batch_groups = -1;
        } else {
            const int n = (int) std::strtol(v.c_str(), nullptr, 10);
            *f.batch_groups = f.batch_groups_plain ? std::max(1, n) : n;
        }
        return 1;
    }
    return 0;
}


/// The conversation cache / save / memory group (--conversation-cache-*, --conversation-save-*, --session-min-free-mib,
/// --memory-limit-mib, --ram-reserve-mib).  generate checks the value strictly (from_chars, a per-option limit, its
/// error line); plain takes strtoll's value clamped to 0 and converts it to its own units itself.  1: taken,
/// -1: refused (strict only), 0: not one of them.
template <class Next>
int parse_conversation_option(const std::string& a, Next&& next, const SharedOptionFields& f) {
    if (a != "--conversation-cache-mib" && a != "--conversation-cache-slots" &&
        a != "--conversation-cache-min-free-mib" && a != "--conversation-cache-min-tokens" &&
        a != "--conversation-save-checkpoints" && a != "--conversation-save-mib" &&
        a != "--conversation-save-hours" && a != "--conversation-save-queue-mib" &&
        a != "--conversation-save-min-tokens" && a != "--session-min-free-mib" &&
        a != "--conversation-cache-park-gain" && a != "--memory-limit-mib" && a != "--ram-reserve-mib")
        return 0;
    int64_t parsed = 0;
    if (f.conv_strict) {
        const std::string value = next(a.c_str());
        const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
        const int64_t limit = a == "--conversation-cache-slots" || a == "--conversation-save-checkpoints" ||
                                      a == "--conversation-cache-min-tokens" ||
                                      a == "--conversation-save-min-tokens" || a == "--conversation-cache-park-gain"
                                  ? INT32_MAX
                              : a == "--conversation-save-hours" ? INT64_MAX / 3600
                                                                 : INT64_MAX / (int64_t{1024} * 1024);
        if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed < 0 || parsed > limit) {
            std::fprintf(stderr, "%s needs a nonnegative integer within range\n", a.c_str());
            return -1;
        }
    } else {
        parsed = std::max<int64_t>(0, std::strtoll(next(a.c_str()), nullptr, 10));
    }
    if (a == "--conversation-cache-mib" && f.conversation_cache_mib) *f.conversation_cache_mib = parsed;
    else if (a == "--conversation-cache-min-free-mib" && f.conversation_cache_min_free_mib) *f.conversation_cache_min_free_mib = parsed;
    else if (a == "--conversation-cache-min-tokens" && f.conversation_cache_min_tokens) *f.conversation_cache_min_tokens = parsed;
    else if (a == "--conversation-cache-park-gain" && f.conversation_cache_park_gain) *f.conversation_cache_park_gain = parsed;
    else if (a == "--conversation-save-checkpoints" && f.conversation_save_checkpoints) *f.conversation_save_checkpoints = (int) parsed;
    else if (a == "--conversation-save-mib" && f.conversation_save_mib) *f.conversation_save_mib = parsed;
    else if (a == "--conversation-save-hours" && f.conversation_save_hours) *f.conversation_save_hours = parsed;
    else if (a == "--conversation-save-queue-mib" && f.conversation_save_queue_mib) *f.conversation_save_queue_mib = parsed;
    else if (a == "--conversation-save-min-tokens" && f.conversation_save_min_tokens) *f.conversation_save_min_tokens = parsed;
    else if (a == "--session-min-free-mib" && f.session_min_free_mib) *f.session_min_free_mib = parsed;
    else if (a == "--memory-limit-mib" && f.memory_limit_mib) *f.memory_limit_mib = parsed;
    else if (a == "--ram-reserve-mib" && f.ram_reserve_mib) *f.ram_reserve_mib = parsed;
    else if (a == "--conversation-cache-slots" && f.conversation_cache_slots) *f.conversation_cache_slots = (int) parsed;
    return 1;
}

/// Parse XESTRATA_KV_RESIDENT=auto|off|N into `out` before CLI options override it.
inline void kv_resident_from_env(const char* who, int64_t& out) {
    if (const char* v = strata::env_get("KV_RESIDENT")) {
        if (std::strcmp(v, "auto") == 0) out = -1;
        else if (std::strcmp(v, "off") == 0) out = 0;
        else {
            char* end = nullptr;
            const long long n = std::strtoll(v, &end, 10);
            if (end != v && *end == '\0' && n >= 0) out = n;
            else std::fprintf(stderr, "%s: XESTRATA_KV_RESIDENT takes N, auto or off, not \"%s\"\n", who, v);
        }
    }
}

// Early startup scan shared by both generate.cpp and plain_generate.cpp (via main()) before SYCL/UR enumeration (B01).
struct StartupGpuScan {
    std::string first_gpu_raw;
    std::string first_gpu_lower;
    bool has_gpus = false;
    bool has_multi_flag = false;
    bool has_hw_bench = false;
};

// Returns 0 on valid args, or 2 after printing a diagnostic on invalid --gpu / --gpus combinations.
inline int scan_startup_gpu_flags(int argc, char** argv, StartupGpuScan& out) {
    out = {};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpu" || a.rfind("--gpu=", 0) == 0) {
            std::string val;
            if (a == "--gpu") {
                if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                    std::fprintf(stderr, "xestrata generate: --gpu needs a value\n");
                    return 2;
                }
                val = argv[++i];
            } else {
                val = a.substr(6);
                if (val.empty()) {
                    std::fprintf(stderr, "xestrata generate: --gpu needs a value\n");
                    return 2;
                }
            }
            std::string low = val;
            for (auto& c : low) c = (char) std::tolower((unsigned char) c);
            if (!out.first_gpu_lower.empty() && out.first_gpu_lower != low) {
                std::fprintf(stderr, "xestrata generate: conflicting --gpu values ('%s' vs '%s')\n",
                             out.first_gpu_lower.c_str(), val.c_str());
                return 2;
            }
            if (out.first_gpu_lower.empty()) {
                out.first_gpu_lower = low;
                out.first_gpu_raw = val;
            }
        } else if (a == "--gpus" || a.rfind("--gpus=", 0) == 0) {
            out.has_gpus = true;
            out.has_multi_flag = true;
        } else if (a == "--layer-split" || a.rfind("--layer-split=", 0) == 0 ||
                   a == "--split-device" || a.rfind("--split-device=", 0) == 0 ||
                   a == "--split-roles" || a.rfind("--split-roles=", 0) == 0 ||
                   a == "--remote-device" || a.rfind("--remote-device=", 0) == 0 ||
                   a == "--expert-cache-device1" || a == "--expert-cache-device2" || a == "--expert-cache-device3" ||
                   a == "--tp" || a.rfind("--tp=", 0) == 0) {
            out.has_multi_flag = true;
        } else if (a == "--hw-bench") {
            out.has_hw_bench = true;
        }
    }
    if (!out.first_gpu_lower.empty() && out.has_gpus) {
        std::fprintf(stderr, "xestrata generate: --gpu and --gpus cannot be combined\n");
        return 2;
    }
    return 0;
}

}  // namespace strata::program
