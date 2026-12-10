// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 alesha-pro
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/flash_loop_adapter.hpp - Looped Qwen3.8-Flash-Next (qwen4_exp) recurrent core adapter.
//
// Opt-in (--loop-ckpt <ckpt.safetensors> [--loop-passes N]): when unloaded, zero overhead and byte-identical
// to the stock engine.  When loaded, executes T passes over core layers [core_start, core_end) with:
//   * Anchor-grounded 4-stream HCWorkspaceEntry (FP32 grouped RMSNorm + RMS-matched interpolation + low-rank gate)
//   * Per-step 4-stream HCCrossPassMixer (FP32 grouped RMSNorm + low-rank delta + delta_kappa scaling)
//   * Pre-folded per-pass core LoRAs (GDN qkv/z/a/b/out, QSA q/k/v/o, MoE router gate, shared expert gate/up/down)
//   * Coda LoRAs on layers [core_end, core_end + coda_lora_layers)
//   * Distinct GDN and QSA recurrent/KV state slots per pass p = 1..T-1 while sharing 100% of base weights.
//
// The SYCL port of the alesha-pro/Strata fork's CUDA loop_adapter (MIT); the schedule and folding follow it
// step for step.  The low-rank products run through the shared loop_ops kernels, so every device takes the
// same path as the plain engine's looped models.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::kernels::flash_loop {

enum class Target : int {
    GdnQkv = 0,
    GdnZ = 1,
    GdnA = 2,
    GdnB = 3,
    GdnOut = 4,
    QsaQ = 5,
    QsaK = 6,
    QsaV = 7,
    QsaO = 8,
    MoeGate = 9,
    ShGate = 10,
    ShUp = 11,
    ShDown = 12,
    Attn = 13,   ///< strata_dual_coda_loop_v1: hidden -> r -> hidden delta on token-mixer block output (input: HC-mixed)
    Mlp = 14,    ///< strata_dual_coda_loop_v1: hidden -> r -> hidden delta on MoE block output (input: HC-mixed)
    Count = 15,
};

/// think_start_id value that selects the "sticky close" gate of the dual-coda format: the per-token flag is 1 from the
/// first `</think>` token (inclusive) to the end of the sequence (the trainer's `cumsum(ids == 248069) > 0`).
constexpr int32_t kStickyClose = -2;

struct LoraPair {
    const uint16_t* a_bf16 = nullptr;     ///< device [rank, in_dim] BF16 row-major (rank padded to 32 for xmx_gemm)
    const uint16_t* b_bf16 = nullptr;     ///< device [out_dim, rank] BF16 row-major (rank padded to 32 for xmx_gemm)
    const float* rank_scale = nullptr;    ///< optional device [rank] FP32 scale (gated_workspace per-pass gate*scale)
    float scalar_scale = 1.0f;            ///< uniform scale when rank_scale == nullptr (0.25 for dual_coda)
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    bool valid() const { return a_bf16 != nullptr && b_bf16 != nullptr && rank > 0; }
};

struct Step {
    int64_t layer = 0;                 ///< physical layer 0..n_layers-1 (base weights & routed experts)
    int pass = 0;                      ///< 0 = prelude / core pass 0 / coda; 1..T-1 = extra core passes
    int core_step = -1;                ///< 0..(core_end-core_start-1) on pass >= 1, else -1
    int64_t gdn_slot = -1;             ///< GDN state ordinal (allocated in SessionState::gdn_state)
    int64_t qsa_slot = -1;             ///< QSA state ordinal (allocated in SessionState::qsa_states)
    bool save_anchor_before = false;   ///< true before core_start on pass 0 when the stage starts at core_start
    bool save_anchor_after = false;    ///< true after prelude end (layer == core_start - 1)
    bool save_mprev_after = false;     ///< true after core_end - 1 on every pass
    bool run_workspace_entry = false;  ///< true before core_step == 0 on pass >= 1
    bool run_cross_pass_mixer = false; ///< true before every core_step on pass >= 1
    bool materialize_after = false;    ///< true if R must be materialized at end of this step
    bool pending_before = false;       ///< true if previous step left a deferred FFN write
};

struct Adapter {
    bool is_loaded = false;
    int num_passes = 1;            ///< T (1 = off, 2+ = looped)
    int core_start = 16;           ///< inclusive
    int core_end = 32;             ///< exclusive
    int coda_lora_layers = 8;      ///< layers [core_end, core_end + coda_lora_layers)
    int t_max = -1;                ///< checkpoint trained T_max (-1: the pass tables' own slot count bounds)
    float lora_alpha = 32.0f;
    float cd_omega = 0.0f;
    bool cd_thinking = false;        ///< --loop-cd-thinking: gate LoopCD-Hidden to active <think>...</think> spans
    int32_t think_start_id = 248068; ///< <think> special token ID (or kStickyClose for dual-coda sticky </think> gate)
    int32_t think_end_id = 248069;   ///< </think> special token ID
    int64_t n_layers = 48;
    int64_t n_embd = 2560;
    int64_t hc = 4;
    int64_t hc_dim = 10240;
    int entry_rank = 128;
    int mixer_rank = 128;
    int total_lora_hooks = 0;
    std::string mode;   // set to gated_workspace or dual_coda by load()
    std::string ckpt_path;
    // strata_dual_coda_loop_v1 (Qwen4-35B-A3B-Loop.safetensors):
    bool dual_coda = false;          ///< true: anchor entry, SiLU cross-pass mixer, attn/mlp block LoRAs, </think>-gated coda
    bool bypass_effort_off = false;  ///< metadata bypass_effort_off=true: effort/thinking off bypasses Loop (passes=1)
    std::string coda_sel;            ///< "universal" | "compact" (coda_lora.<sel>.*, set by load())
    std::vector<float> coda_cd;      ///< meta.cd_omega, one per coda layer (clamped to [0, 1])

    bool loaded() const { return is_loaded && num_passes >= 2; }
    int core_len() const { return core_end - core_start; }
    int extra_passes() const { return loaded() ? (num_passes - 1) : 0; }

    /// Lookup pre-folded LoRA for `(pass, physical_layer, target)`. Returns null if absent.
    const LoraPair* lora(int pass, int64_t layer, Target target) const;

    bool has_lora(int pass, int64_t layer, Target target) const { return lora(pass, layer, target) != nullptr; }

    /// True if any GDN LoRA (qkv/z/a/b/out) is active on `(pass, layer)`.
    bool has_gdn_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, Target::GdnQkv) || has_lora(pass, layer, Target::GdnZ) ||
               has_lora(pass, layer, Target::GdnA) || has_lora(pass, layer, Target::GdnB) ||
               has_lora(pass, layer, Target::GdnOut);
    }

    /// True if any shared-expert LoRA (gate/up/down) is active on `(pass, layer)`.
    bool has_sh_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, Target::ShGate) || has_lora(pass, layer, Target::ShUp) ||
               has_lora(pass, layer, Target::ShDown);
    }
};

/// Global loaded loop adapter (unloaded by default).
const Adapter& adapter();

/// Cache-compatibility tag for a request's loop settings (0 = no loop / pass-1 bypass).
/// Two requests with different tags must not reuse each other's cached KV or GDN state.
inline uint64_t state_tag(int passes, float cd_omega, bool cd_thinking) {
    const Adapter& la = adapter();
    if (!la.loaded() || passes <= 1) return 0;
    uint32_t omega_bits = 0;
    if (!la.dual_coda) {
        const float w = cd_omega == 0.0f ? 0.0f : cd_omega;
        std::memcpy(&omega_bits, &w, sizeof(omega_bits));
    }
    const uint64_t flags = la.dual_coda ? 1ull : (cd_thinking ? 2ull : 0ull);
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        h = (h ^ v) * 1099511628211ull;
        h ^= h >> 30;
    };
    mix((uint64_t) (uint32_t) passes);
    mix((uint64_t) omega_bits);
    mix(flags);
    mix((uint64_t) (uint32_t) la.core_start);
    mix((uint64_t) (uint32_t) la.core_end);
    return h == 0 ? 1ull : h;
}

/// strata_dual_coda_loop_v1 files only: select which coda LoRA set to load ("universal" for Ultra / Balanced / GGUF
/// quants, "compact" for the Compact tier).  Call before load().  Default "universal".
void set_coda(const std::string& sel);

/// Load adapter checkpoint (`.safetensors` + optional sibling `.json`), pre-fold all pass gates for
/// `num_passes`, and upload FP32 weights + fixed scratch buffers to the current device.
bool load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers, int64_t n_embd,
          int64_t hc, std::string& summary, std::string& err, bool cd_thinking = false,
          int32_t think_start_id = 248068, int32_t think_end_id = 248069);

/// Replicate the loaded adapter onto the current device (for `--layer-split` multi-GPU stages).
/// No-op if unloaded or already present on the current device.
bool replicate(std::string& err);

/// Free device memory held by the global loop adapter (safe to call on shutdown).
void free();

/// Advance thinking-span (or dual-coda sticky-close) state by one token.
inline bool think_step(bool in_thinking, int64_t token, int32_t think_start_id, int32_t think_end_id) {
    if (think_start_id == kStickyClose) return in_thinking || token == (int64_t) think_end_id;
    if (token == (int64_t) think_start_id) return true;
    if (token == (int64_t) think_end_id) return false;
    return in_thinking;
}

/// Thinking-span / sticky-close state after consuming `tokens[0 .. n-1]` from initial state `in_thinking`.
template <class Token>
inline bool think_state_after(const Token* tokens, int64_t n, int32_t think_start_id, int32_t think_end_id,
                              bool in_thinking = false) {
    if (tokens == nullptr || n <= 0 || (think_start_id < 0 && think_start_id != kStickyClose) || think_end_id < 0 ||
        think_start_id == think_end_id)
        return in_thinking;
    bool s = in_thinking;
    for (int64_t i = 0; i < n; ++i) s = think_step(s, (int64_t) tokens[i], think_start_id, think_end_id);
    return s;
}

/// Fill `omega_out[0 .. n-1]` with per-token effective LoopCD weights (or dual-coda sticky `</think>` flags in {0, 1}),
/// returning the updated state after `tokens[n-1]`.
template <class Token>
inline bool cd_fill_omega(const Token* tokens, int64_t n, float omega, bool cd_thinking, int32_t think_start_id,
                          int32_t think_end_id, bool in_thinking, float* omega_out) {
    if (n <= 0 || omega_out == nullptr) return in_thinking;
    bool s = in_thinking;
    if (think_start_id == kStickyClose && think_end_id >= 0) {
        for (int64_t i = 0; i < n; ++i) {
            s = think_step(s, (int64_t) tokens[i], think_start_id, think_end_id);
            omega_out[i] = s ? 1.0f : 0.0f;
        }
        return s;
    }
    if (!cd_thinking || think_start_id < 0 || think_end_id < 0 || think_start_id == think_end_id) {
        for (int64_t i = 0; i < n; ++i) omega_out[i] = omega;
        return s;
    }
    for (int64_t i = 0; i < n; ++i) {
        s = think_step(s, (int64_t) tokens[i], think_start_id, think_end_id);
        omega_out[i] = s ? omega : 0.0f;
    }
    return s;
}

/// Number of extra GDN / QSA state slots needed for `[layer_lo, layer_hi)` when the adapter is loaded.
int64_t extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval);
int64_t extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval);

/// Build the ordered execution schedule for `[layer_lo, layer_hi)`.
/// When unloaded or `bypass == true`, returns `[layer_lo, ..., layer_hi - 1]` with `pass = 0` and standard slots.
std::vector<Step> schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                           bool bypass = false);

/// One visit of a cyclic layer split: a run of consecutive steps of the whole model's looped order that one
/// physical stage executes before the residual moves to another stage.  The global order is [0, core_end) on
/// pass 0, then [core_start, core_end) on every pass 1..T-1, then the coda [core_end, n_layers) on pass 0.
struct Visit {
    int owner = 0;                  ///< physical stage index (the owner of every step's layer)
    std::vector<Step> steps;        ///< state ordinals are the owner's (its session carve: base range, then extras)
    bool embed = false;             ///< the first visit: embeds the tokens (no hand-in)
    bool head = false;              ///< the final visit: runs the head (no hand-out)
    int mprev_in = 0;               ///< 0: none; 1: m_prev is the handed-in residual (the wrap); 2: relayed beside it
    bool mprev_out = false;         ///< the next visit takes m_prev relayed (mprev_in == 2)
    bool owner_first = false;       ///< the owner's first visit of a window / chunk
    bool owner_last = false;        ///< the owner's last visit of a window / chunk
    bool ple = false;               ///< holds layer 1 on pass 0 (the PLE block)
};

/// True when the adapter is loaded and a stage boundary in `stage_begin` (the first layer of each stage, [0] == 0)
/// lies strictly inside the recurrent core: the stages then run a cyclic itinerary (build_itinerary).
bool split_cyclic(const std::vector<int64_t>& stage_begin);

/// The cyclic itinerary of a layer split (empty when unloaded).  Visits are in execution order; each physical stage
/// owns several.  Pass-0 steps use the whole-model state ordinals; a pass p >= 1 step on a stage [u, v) uses
/// F(v) + (p - 1) * h + r, where F counts the layers of its type before v, h is the stage's core layers of that type
/// and r the layer's rank among them - the order session_init carves the stage's extra slots in.
std::vector<Visit> itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin);

/// Does a step's output feed a DFlash2 tap?  Outside the core only pass 0 runs; inside it the last pass is final.
inline bool tap_pass(const Step& s, const Adapter& la, bool bypass = false) {
    if (!la.loaded() || bypass) return true;
    const bool core = s.layer >= la.core_start && s.layer < la.core_end;
    return core ? s.pass == la.num_passes - 1 : s.pass == 0;
}

/// Anchor-grounded 4-stream HCWorkspaceEntry for `pass_idx = pass - 1` (`0 .. T-2`).
/// `anchor`, `m_prev`, `R_out` are `[n_tok, hc_dim]` contiguous FP32 on device (`R_out` may alias `m_prev`).
void workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok, void* stream);

/// 4-stream HCCrossPassMixer for `pass_idx = pass - 1`, `core_step = 0 .. core_len - 1`.
/// `x`, `m_prev`, `R_out` are `[n_tok, hc_dim]` contiguous FP32 on device (`R_out` may alias `x`).
void cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                      void* stream);

/// Add LoRA delta `y += (x @ A^T) @ B_eff^T` for `n_tok` rows with arbitrary input/output row strides.
/// No-op if no LoRA is registered for `(pass, layer, target)`.
void lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, Target target, int n_tok,
              void* stream);

/// Same as `lora_add` for dual-coda hooks (`Target::Attn` / `Target::Mlp`): on coda layers, scales row `t`'s LoRA
/// delta by `flag[t] > 0.5f ? coda_cd[layer - core_end] : 1.0f` (`flag` is device `[n_tok]`).
void lora_add_gated(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, Target target, int n_tok,
                    void* stream, const float* flag);

/// Same as `lora_add`, reading IEEE FP16 (`uint16_t`) activations (used by the prefill GEMM path).
void lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer, Target target,
                  int n_tok, void* stream);

/// Ratio-preserving LoopCD-Hidden on `[n_tok, hc_dim]` with per-stream RMS match (`omega == 0` or `dual_coda`: no-op).
void cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream);

/// Per-token LoopCD-Hidden on `[n_tok, hc_dim]` (`omega_per_tok` is device `[n_tok]`; no-op when `dual_coda`).
void cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok, int n_tok,
                       void* stream);

}  // namespace strata::kernels::flash_loop
