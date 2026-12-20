// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/verify_kernels.hpp - plan v0.3 P6: kernels for the speculative VERIFY window, where T
// tokens (the last accepted token and T-1 drafts) go through a layer at once.
//
// The GDN recurrence is the one piece of state that cannot simply be overwritten by the next window, so its
// kernels come in two halves:
//
//   * the verify half reads the conv history and the recurrent state, runs all T tokens in order (bitwise the
//     single-token kernels' arithmetic per token) and writes ONLY the per-token outputs - the state is left
//     untouched;
//   * the commit half, launched once acceptance is known, replays the first `n_keep` tokens from the inputs the
//     verify half stored and writes the state.  Rejected tokens therefore never touch the state and there is no
//     snapshot of the 113 MB recurrent state to keep.
//
// Everything that varies per window (token ids, `n_keep`) is read from DEVICE memory so the kernels can be captured.
#pragma once

#include "strata/kernels/window_limits.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

/// The most rows one verify / batch window holds (window_limits.hpp; whether a run goes past kVerifyNarrowT is
/// core::window_rows_cap).  A window of up to kVerifyNarrowT rows runs the kernels it always ran.
inline constexpr int kVerifyMaxT = kWindowMaxT;

/// Per-row copies a window keeps to go back to (the plain engine's drafts): row t's copy goes to p[t] when t < n
/// and p[t] is set.  The verify window's own protocol (verify, then commit) needs none.  (N: the kernels take the
/// narrow form for n <= kVerifyNarrowT, so a window of up to 8 rows passes them the argument it always did.)
template <int N>
struct GdnRowCopiesN {
    float* p[N] = {};
    int n = 0;
};
using GdnRowCopies = GdnRowCopiesN<kVerifyMaxT>;
/// For token t of T: conv over [history(3) | qkv_0 .. qkv_t] -> SiLU -> L2 norm of the q/k heads -> h[t].
/// `history` is NOT written, except with `commit` (one token, t_begin 0: a one-token window keeps its token), which
/// leaves it as gdn_conv_commit with n_keep 1 would.  Bitwise `fused_gdn_conv_l2` per token.  `copies`: the history
/// after token t (as gdn_conv_commit with n_keep t + 1 leaves it) also to copies->p[t] (t counted from qkv_0).
void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin = 0, bool commit = false,
                       const GdnRowCopies* copies = nullptr);
/// history <- the last 3 entries of [history | qkv_0 .. qkv_{n-1}], n = *n_keep (0 leaves it as it was).
void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream);
/// alpha/beta for T columns of x (T, n_embd): gate (T, h_v), beta (T, h_v).  Bitwise `fused_gdn_ab` per column.
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream);
/// The same with F32 weights (a model whose alpha/beta are not BF16: the plain engine widens them to F32 as it loads).
void gdn_ab_multi(const float* x, const float* w_alpha, const float* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream);
/// Same as gdn_ab_multi for Q8_0 row-split (`kNativeQ8Rows`) weights (n_embd multiple of 32).
void gdn_ab_multi(const float* x, const uint8_t* w_alpha, const uint8_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream);
/// Fused single-token gdn_conv_l2_multi (t_begin=0, commit=true) + gdn_ab_multi (BF16 weights) in one launch.
void gdn_conv_l2_and_ab_t1(float* history, const float* qkv, const float* conv_w, float* h, int channels,
                           int qk_heads, float eps, const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                           const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd, int h_v,
                           void* stream);
/// Fused multi-token (1..kVerifyNarrowT) gdn_conv_l2_multi (commit=false) + gdn_ab_multi (BF16 weights) in one launch.
void gdn_conv_l2_and_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                              int qk_heads, float eps, int n_tok, int t_begin, const float* x,
                              const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                              float* gate, float* beta, int n_embd, int h_v, void* stream);
/// Same as gdn_conv_l2_and_ab_multi for Q8_0 row-split (`kNativeQ8Rows`) alpha/beta weights (n_embd multiple of 32).
void gdn_conv_l2_and_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                              int qk_heads, float eps, int n_tok, int t_begin, const float* x,
                              const uint8_t* w_alpha, const uint8_t* w_beta, const float* dt, const float* ssm_a,
                              float* gate, float* beta, int n_embd, int h_v, void* stream);
/// Optional MIX2 v2 epilogue quantization (fwht_block == 0 or 128, Group128 INT8) for gdn_step_norm_multi outputs
/// [t_out_begin, n_tok) into (xq, xs), bitwise identical to iqr::had_quant_act_v2_i8 on y + t_out_begin * value_dim.
struct GdnStepHadQuantV2 {
    const float* smooth_inv = nullptr;
    const uint8_t* sign_u8 = nullptr;
    int8_t* xq = nullptr;
    float* xs = nullptr;
    int fwht_block = 128;   ///< 0 (unrotated Group128) or 128 (S == 128)
    bool write_y = true;    ///< false skips storing FP32 y when only (xq, xs) is consumed downstream
};

/// Whether GDN recurrent states are stored in BF16 (2 bytes/element, half VRAM & bandwidth; FP32 math in registers).
/// Controlled by XESTRATA_GDN_STATE_BF16 (default on; 0 keeps FP32 storage).
bool gdn_state_bf16_enabled();
/// BF16 recurrent state storage is supported for S == 128 models (all fused GDN kernels require S == 128).
inline bool gdn_state_bf16_for(int64_t ssm_state_size) {
    return ssm_state_size == 128 && gdn_state_bf16_enabled();
}
/// Number of 32-bit float slots reserved for `elems` recurrent state elements (half when stored in BF16).
inline uint64_t gdn_recurrent_slots(uint64_t elems, bool bf16) {
    return bf16 ? (elems + 1u) / 2u : elems;
}
/// Converts a single GDN layer's recurrent state between BF16 storage and an FP32 scratch buffer.
void gdn_state_bf16_to_f32(const void* src_bf16, float* dst_f32, uint64_t elems, void* stream);
void gdn_state_f32_to_bf16(const float* src_f32, void* dst_bf16, uint64_t elems, void* stream);

/// The recurrence + output norm for T tokens (h = (T, conv_channels) as q|k|v, gate/beta (T, h_v), z/y
/// (T, value_dim)).  With `n_keep == nullptr` the state is read and NOT written (verify); otherwise the first
/// *n_keep tokens are run and the state is written (commit; `y` may be scratch).  Bitwise `fused_gdn_step_norm`.
/// `snaps` (with n_keep and outputs): the state after token t also to snaps->p[t].
void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin = 0, void* y_q8_1 = nullptr,
                         const GdnRowCopies* snaps = nullptr, const GdnStepHadQuantV2* hq = nullptr,
                         bool state_bf16 = false);
/// The groups of a batch window's GDN layer, a slot each: group gi's recurrence reads state[gi] over its ntok[gi]
/// rows from row first[gi] of the window's buffers, and (commit) runs *keep[gi] tokens.  Each group is a
/// gdn_step_norm_multi call of its own.
struct GdnGroups {
    float* state[kVerifyMaxT] = {};
    const int32_t* keep[kVerifyMaxT] = {};
    uint8_t* y_q8_1[kVerifyMaxT] = {};   ///< the group's q8_1 image of its rows (nullptr: none)
    int first[kVerifyMaxT] = {};         ///< the group's first row in the window's buffers
    int ntok[kVerifyMaxT] = {};
    int n = 0;
};

/// The commit of `n_layers` GDN layers in two launches (upstream 6f3e3810): layer i's conv history is
/// `state + i * state_stride + conv_off` and its qkv rows `qkv + i * qkv_stride`, as gdn_conv_commit; its recurrence
/// state `state + i * state_stride` over the first *n_keep rows of `h + i * h_stride` / `gate|beta + i * gb_stride`, as
/// gdn_step_norm_multi's commit (n_keep set, no outputs).  Every layer's arithmetic is the per-layer call's, so the
/// result is bitwise the loop of per-layer calls.  Returns false (nothing launched) where the per-layer commit would not
/// take the state-only kernel (STRATA_GDN_COMMIT_SPLIT=0, STRATA_DBG_GDN=1): the caller then keeps the loop.
bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep,
                       void* stream, bool state_bf16 = false);
/// XeStrata-890M: the GDN commit folded into the next window.  A deferred commit stashes the kept rows' k|v columns,
/// gate and beta of every GDN layer (`h`, `gate`, `beta` in the window's layout: layer z at z * max_t rows of C /
/// h_v) and their count; the next window's step (gdn_step_norm_pending) runs them on the state it reads anyway, as
/// gdn_state_commit would, writes the state once and goes on with its own rows - one read of the state a window
/// instead of three.  The arithmetic and its order are the commit's and the step's: bitwise.  `n` == 0: nothing
/// pending (the step neither runs nor writes anything extra).
struct GdnPending {
    const float* h = nullptr;
    const float* gate = nullptr;
    const float* beta = nullptr;
    const int32_t* n = nullptr;
    int write_at = 1;
};
/// gdn_step_norm_multi's verify form (n_keep == nullptr) or one-token commit, with the pending rows run first (the
/// split form always), with optional MIX2 v2 hadquant epilogue (`hq`).
void gdn_step_norm_pending(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                           const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                           const int32_t* n_keep, void* stream, int t_out_begin, void* y_q8_1, const GdnPending& pend,
                           const GdnStepHadQuantV2* hq = nullptr, bool state_bf16 = false);
/// The first *n_keep rows of `n_layers` layers into the pending buffers (same layout), then *pn = *n_keep.
void gdn_pending_stash(const float* h, const float* gate, const float* beta, int conv_channels, int h_k, int h_v,
                       int max_t, int n_layers, const int32_t* n_keep, float* ph, float* pg, float* pb, int32_t* pn,
                       void* stream);
/// gdn_commit_layers with the recurrence state left to the next window: the conv histories as there, the rows stashed
/// (gdn_pending_stash; `h`, `gate`, `beta` at layer stride max_t rows).
void gdn_commit_layers_deferred(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                                const float* h, const float* gate, const float* beta, int conv_channels, int h_k, int h_v,
                                int max_t, int n_layers, const int32_t* n_keep, float* ph, float* pg, float* pb, int32_t* pn,
                                void* stream);
/// The pending rows into the states (layer z at state + z * state_stride; gdn_state_commit), then *pend.n = 0.
void gdn_pending_flush(float* state, int64_t state_stride, int conv_channels, int h_k, int h_v, int max_t, int n_layers,
                       const GdnPending& pend, void* stream, bool state_bf16 = false);
/// *pn = 0 (a window has run the pending rows).
void gdn_pending_clear(int32_t* pn, void* stream);
/// (`y_q8_1`: the outputs from t_out_begin on also as quantize_q8_1 (Decode) writes them, value_dim per token - the
/// same bytes, a launch fewer; upstream 22abb92d's QFUSE.)
/// Times gdn_step_norm_multi's forms (the same bits) on the stream's device for every window size and keeps the
/// fastest; call it before any graph is recorded (once a device; later calls return at once).  Untuned, the
/// one-work-group-a-head form runs.  STRATA_GDN_STEP=0|1|2 fixes the form.
void gdn_step_tune(int conv_channels, int h_k, int h_v, void* stream, bool state_bf16 = false);
/// For the parity test: every later launch takes this form (0..2), over the tuned choice and XESTRATA_GDN_STEP; -1
/// gives the choice back.
void gdn_step_force_form(int form);
/// Whether side branches of a graph pay on this device: 16 rounds of eight small kernels in a row and three more,
/// recorded in a row on `stream`, against the three as one on `stream` beside one on each of `side0` / `side1`
/// (forked from `stream` and joined back, as the window's GDN layer branches), each graph replayed in turns; true when
/// the branched graph takes at most 95% of the other's time.  Call it before any graph is recorded on these queues.
bool graph_branch_pays(void* stream, void* side0, void* side1);
/// Spin until *flag >= value (a mapped host flag).  The value is fixed at capture, so several rings can be
/// outstanding at once (the split verify window keeps two).
void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream);
/// Whether a running kernel sees the host's write to host memory, as wait_flag_ge needs: a kernel rings, then spins
/// (bounded) on a flag the host sets once it has seen the ring.  The UHD 770 sees neither direction while the
/// kernel runs (the verify window then runs in host-launched segments); the B70 sees both.  Synchronizes `stream`.
bool doorbell_visible(void* stream);
/// The device clock into buf[i] (a one-thread kernel: the verify window's stage profiler).  CUDA wrote %globaltimer
/// in ns; SYCL's device-scope clock counts ticks of an unspecified rate, so stamps are only compared with each other.
void gpu_stamp(unsigned long long* buf, int i, void* stream);
/// Whether the device has the device-scope clock gpu_stamp reads (the B70 does not).
bool gpu_stamp_available();

// ---- perf-review E-6: a layer whose routed experts are all in VRAM needs nothing from the host
/// Publish the host table before the next window, in one dispatch for sparse changes, or one copy for a full table.
/// `shadow` belongs to this device table and is updated only after the upload completes.
bool refresh_verify_residency(int32_t* dst, const std::vector<int32_t>& res, std::vector<int32_t>& shadow,
                              std::string& err);
/// One group's plan, built on the device when every routed expert of its n*k entries is resident: the host pool's
/// layout (counts | start | dst | tok | pad | ptr | ptr2 | start2, `capx` entries) and order (distinct experts in
/// routing order, their entries ascending), no PCIe groups.  *skip = ring when it did, else 0.
void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream);
/// XeStrata-890M: native_router_top10_multi(logits, ids, w, n_tok) and resident_plan(ids, n_tok * 10, 10, ...) in one
/// launch: identical ids, weights, plan and *skip (one launch per layer fewer in the resident window graph).
/// With q_x != nullptr (q_cols a multiple of 256): also writes quantize_q8_1(q_x, q_y, q_cols, q_rows, Q81Rule::Canon)
/// via additional work-groups of the same launch (XESTRATA_Q8_PLAN).
bool resident_plan_top10_takes(int n_tok, int n_expert, int k);
void resident_plan_top10(const float* logits, int32_t* ids, float* w, int n_tok, const int32_t* res_layer,
                         int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                         int32_t* plan, long long capx, uint32_t* skip, uint32_t ring, void* stream,
                         const float* q_x = nullptr, int64_t q_rows = 0, int64_t q_cols = 0, void* q_y = nullptr);
/// wait_flag_ge that also returns when *skip == value (device memory).
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream);
/// copy_i32_from_mapped unless *skip == value.
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream);
/// copy_from_mapped, or zeros when *skip == value (n a multiple of 4, 16-byte aligned).
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream);

/// R[t][c][:] = x[t][:] for the hc streams.
void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
/// dst[:n] = src[(*index) * stride + :n]  (index read from device memory; a negative index copies nothing).
void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream);

/// Plan v0.3 P6: copy *n (device memory) blobs of `blob_bytes` from mapped host memory (src[k], device aliases)
/// into `dst_slots[k]` when `dst_slots != nullptr && dst_slots[k] != 0`, else dst + k * blob_bytes with coalesced
/// 16-byte loads - the PCIe share of a layer's missed experts, staged or admitted straight into VRAM.
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream,
                 const unsigned long long* dst_slots = nullptr);
/// R1Q2: copy each expert's exact size, derived from its K pair, into slots stride bytes apart.
void fetch_r1q2_blobs(const unsigned long long* src, const int32_t* count, uint8_t* dst, int64_t stride, int cap,
                      const int32_t* starts, const int32_t* entries, const int32_t* route_ids, const uint8_t* k_pairs,
                      int n_embd, int n_ff, void* stream);
/// Measures once per device how many work-groups fetch_blobs needs to fill the link (the fewest within 2% of the
/// fastest), so the VRAM hits beside it keep the rest of the GPU.  Before it fetch_blobs runs two a compute unit.
void fetch_blobs_tune(void* stream);
/// ptr[k] = dst_slots[k] (when non-zero), else base + k * blob_bytes for k < *n (the staged/admitted copies).
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst_slots = nullptr);

// ---- the MTP draft layer (src/core/mtp.cpp)
/// R[t][c][:] = h[t][c][:] + e[t][:]  (the embedding branch added to every stream).
void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
/// Every routed expert is resident (slot = expert id): slot[i] = ids[i], dst[i] = i, *count = n.
void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream);
/// The draft chain's next input: R_dst[:] = R_src[row], tok_dst[0] = ids[row], out[j] = ids[row], with
/// row = *row_dev (device memory).  `out` may be mapped host memory.
void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs = nullptr,
                float* out_p = nullptr);
/// --pipeline-windows, the drafter's chain teacher forced: `*tok = force[j]` when force[j] >= 0 (`force` is mapped
/// host memory, read when the kernel runs), else `*tok` is left as it is.
void force_token(int32_t* tok, const int32_t* force, int j, void* stream);
/// Row *row_dev of a, b and c (a_n, b_n, c_n floats a row) copied to their row 0 (the draft layer's rest runs on
/// row 0).  Graph-capturable: the row is read on the device.
void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream);
/// dst row i = src row (id_map ? id_map[ids[i]] : ids[i]) (row_bytes each), for n rows; an id below 0 (topk's mark
/// for an empty slot) gives a row of zeros.
void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream,
                 const int32_t* id_map = nullptr);
/// ids[t] = table[ids[t]] for n entries (a subset index back to a token id).
void map_ids(int32_t* ids, const int32_t* table, int n, void* stream);
/// A one-bit sketch of a head - each row's signs and its mean |w| - to pick the rows worth computing exactly.
/// bits: (n_pad / 32) groups of n_in / 32 words of 32 rows (row 32g + l's word w at [(g * n_in / 32 + w) * 32 + l],
/// bit j = input column 32w + j positive); n_pad a multiple of 256.
struct HeadSketch {
    const uint32_t* bits = nullptr;
    const float* scale = nullptr;
    int64_t n_rows = 0, n_pad = 0;
    int n_in = 0;
};
/// Pack `n_chunk` BF16 rows starting at `row0` into a HeadSketch's coalesced 1-bit sign words and mean-|w| scales.
void head_sketch_pack_bf16(const uint16_t* bf16_rows, uint32_t* bits, float* scale, int64_t row0, int64_t n_chunk,
                           int n_in, void* stream);
/// Scratch uint32 count needed by `head_sketch_candidates_multi` for a vocabulary of `n_rows`.
inline size_t head_sketch_multi_scratch_u32(int64_t n_rows) {
    const size_t n_wg = (size_t) ((n_rows + 255) / 256);
    return 8 * n_wg + 8 + 256 + 16;
}
/// Multi-token 1-bit head sketch (1..8 tokens) with global histogram top-K selection across the entire vocabulary:
/// reads the 1-bit sketch once across all `n_tok` rows, writes approximate logits to `approx_logits[t * sk.n_rows + row]`,
/// and selects up to `max_cand` globally top-scoring union candidate rows into `cand` (unused tail slots set to -1).
void head_sketch_candidates_multi(const HeadSketch& sk, const void* x_q8_1, int n_tok, float* approx_logits,
                                  int32_t* cand, int max_cand, uint32_t* scratch, void* stream);
/// Scatter `n_tok` rows of `n_cand` candidate logits into `dst[t * n_vocab + cand[i]] = src[t * n_cand + i]`.
void scatter_indexed_rows(const float* src, const int32_t* cand, int n_cand, int n_tok, float* dst, int n_vocab,
                          void* stream);
/// probs[t] = softmax(logits[t])[ids[t]] for n_rows rows of n_vocab (the probability of each row's argmax).
void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream);
/// #879 guard (upstream f332a855): flags[t * kNonfiniteBlocks + b] = 1 when slice b of row t (n floats a row) holds a
/// NaN or an infinity, else 0, for n_rows rows.  Every word is written on every launch (nothing to clear between
/// windows), so `flags` can be mapped host memory read after the window's own sync.  Graph-capturable.
inline constexpr int kNonfiniteBlocks = 16;
// With sticky=true, flags is one word, only set on a failure and cleared by the caller after draining the stream.
void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream, bool sticky = false);
/// Dense-attention step records for `n` cells: [cell, cell+1, (cell+1)/4, cell+1] from cells[i] (device memory).
void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream);
/// A sliding attention window: for `n` step records (kStepCount ints each, n_kv at [1]) the selection becomes the
/// last `window` cells: ids[q * ids_stride + j] = max(0, n_kv - window) + j and the record's width = the count.
void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream);

/// Decode stage handoff wire stride in bytes:
///   FP32: align16(((HC * N) + N + HC) * 4)
///   BF16: align16(((HC + 1) * N) * 2) + align16(HC * 4)  (Rt and bo in RNE BF16, inj2 in FP32)
inline size_t decode_handoff_row_stride(int64_t n_embd, int hc, bool bf16) {
    auto align16 = [](size_t b) -> size_t { return (b + 15u) & ~size_t(15u); };
    if (bf16) {
        return align16(((size_t) hc + 1u) * (size_t) n_embd * 2u) + align16((size_t) hc * 4u);
    }
    return align16(((size_t) hc * (size_t) n_embd + (size_t) n_embd + (size_t) hc) * 4u);
}

/// Packs T rows of device (R[T, HC*N], bo[T, N], inj2[T, HC]) into device wire surface at absolute rows [row0, row0+T).
/// Runs solely on device memory (graph-capturable, no host pointers). Zeroes alignment padding.
void decode_handoff_pack(void* dst_wire, int row0, int T, size_t row_stride, bool bf16, const float* R,
                         const float* bo, const float* inj2, int64_t n_embd, int hc, void* stream);

/// Unpacks T rows from device wire surface at absolute rows [row0, row0+T) into device (R, bo, inj2).
void decode_handoff_unpack(const void* src_wire, int row0, int T, size_t row_stride, bool bf16, float* R,
                           float* bo, float* inj2, int64_t n_embd, int hc, void* stream);

/// Prefill R conversion kernels (must run on compute queue, never copy-only queue).
void fp32_to_bf16_rows(const float* src, uint16_t* dst, size_t count, void* stream);
void bf16_to_fp32_rows(const uint16_t* src, float* dst, size_t count, void* stream);

/// Adds `src[0..n_elems)` into `dst[0..n_elems)` only when neither abort_flag != 0 nor ready_flag >= 0x80000000u.
/// Used after HW/kernel Helper-ready waits so two-stage abort never reads an unpopulated helper buffer.
void helper_tok_add_guarded(float* dst, const float* src, int64_t n_elems, const uint32_t* abort_flag,
                            const uint32_t* ready_flag, void* stream);

/// MixHelperGpu zero-primary-hit base initializer:
///   out[t, h] = (add_to_out ? out[t, h] : 0) + (shared ? shared[t, h] * (shared_gate ? sigmoid(shared_gate[t]) : 1) : 0)
/// Bit-exact with MoeCombineVec4Kernel's sigmoid formula.
void init_moe_base(float* out, const float* shared, const float* shared_gate, int64_t T, int64_t n_embd,
                   bool add_to_out, void* stream);

/// On-helper weighted token reduction (v5 §2.3.1):
///   out[t, h] = sum_{j=0..n_entries-1, tok[j]==t} weights[j] * parts[j, h]  (ascending j in FP32; +0.0f if empty).
void remote_weighted_token_reduce(const float* parts, const int32_t* tok, const float* weights, int n_entries,
                                  int n_tok, int64_t n_embd, float* out, void* stream);

}  // namespace strata::kernels
