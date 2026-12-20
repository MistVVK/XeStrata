// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
// include/strata/kernels/kv_i4r.hpp - rotated low-bit K/V cache (--kv i4r, i6r, k5v4).
// XeStrata adapted radiance's abi/rad_kv_i4r.h for separate paged K and V pools.
// The k5v4 format comes from kusuriya-labs/shelf (MIT): asymmetric 4.75-bit rotated K/V,
// 6-bit hierarchical scales for groups of 32 and an Adaptive 2-Mode MidRise/Gauss codebook.
//
// Each K or V head row (head_dim 64, 128 or 256) is rotated by the orthogonal signed Sylvester Hadamard matrix
// R = H D / sqrt(HD), where D flips the sign of dimension i whenever bit i of kI4rSigns is set, and then quantized
// with a midrise quantizer whose two's complement code c (-8..7 for i4r, -32..31 for i6r) stands for (c + 0.5) * scale.
// The per-head f16 scale is chosen from 16 clipping candidates absmax * cand(bits, j) (j = 0..15) minimizing the head's
// squared error in f32 with explicit FMAs.  Because R is orthogonal, attention rotates each query once (R q) and
// un-rotates each output once (R^T o), needing no per-token inverse transform.
//
// Per-head row layout (4-byte aligned for every head_dim in {64, 128, 256}, separate K and V pools):
//   [0, HD/2)                     low 4 bits of codes: element 2j in bits 0..3 of byte j, 2j+1 in bits 4..7
//   [HD/2, 3*HD/4) (i6r only)     high 2 bits of codes, 1 dword per 16-element chunk: byte 4*(d>>4)+((d&7)>>1),
//                                 bit shift 4*((d>>3)&1)+2*(d&1)
//   [HD*bits/8, HD*bits/8 + 2)    f16 scale (uint16_t)
//   [HD*bits/8 + 2, +4)           2-byte zero padding (maintains 4-byte row alignment)
// Row bytes: HD * bits / 8 + 4 (132 B for i4r / 196 B for i6r at HD=256; 68 / 100 at HD=128; 36 / 52 at HD=64).
#pragma once

#include "strata/kernels/kv_sink.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>

namespace strata::kernels {

struct KvAppend;

inline constexpr int kI4rMaxHeadDim = 256;
inline constexpr int kI4rCands = 16;

/// Fixed 256-bit sign mask D (splitmix64 from "I4RKV124", abi/rad_kv_i4r.h): bit i set flips element i.
inline constexpr uint32_t kI4rSigns[8] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
};

/// Head widths supported by the i4r / i6r format: power of two in [64, 256].
inline constexpr bool kv_i4r_hd_ok(int64_t head_dim) {
    return head_dim == 64 || head_dim == 128 || head_dim == 256;
}

/// Code widths supported by the rotated low-bit format: 4 (i4r), 5 (k5v4: K 5-bit, V 4-bit) or 6 (i6r).
inline constexpr bool kv_i4r_bits_ok(int bits) { return bits == 4 || bits == 5 || bits == 6; }

/// Bytes per cell and KV head for one plane (K or V): at 4/6 bits packed codes + f16 scale + 2 B padding; at 5 bits
/// (k5v4) the K plane is HD/2 + HD/8 + 8 B (low nibbles, 1-bit MSB plane, 8 B header) and the V plane HD/2 + 8 B
/// (4-bit codes and 8 B header).
inline constexpr uint64_t kv_i4r_plane_bytes_per_head(int head_dim, int bits, bool is_v) {
    if (bits == 5)
        return (uint64_t) head_dim / 2 + (is_v ? 8u : (uint64_t) head_dim / 8 + 8u);
    return (uint64_t) head_dim * (uint64_t) bits / 8 + 4;
}

/// Bytes per cell and KV head of one plane (K's); 4/6-bit only (use kv_i4r_plane_bytes_per_head for k5v4).
inline constexpr uint64_t kv_i4r_bytes_per_head(int head_dim, int bits) {
    return kv_i4r_plane_bytes_per_head(head_dim, bits, false);
}

/// Bytes per cell (one token, one layer): K and V of every KV head.
inline uint64_t kv_i4r_bytes_per_cell(const QsaShapes& s, int bits) {
    return (uint64_t) s.n_head_kv *
           (kv_i4r_plane_bytes_per_head((int) s.head_dim, bits, false) +
            kv_i4r_plane_bytes_per_head((int) s.head_dim, bits, true));
}

/// k5v4 Adaptive 2-Mode codebooks over [-1, +1], origin symmetric: Mode 0 MidRise, Mode 1 strict Lloyd-Max N(0,1)
/// centroids (Gauss4: 16 levels, Gauss5: 32 levels; positive half ascending).
inline constexpr float kK5v4Gauss4[8] = {
    0.047238f, 0.142695f, 0.241299f, 0.345928f, 0.460781f, 0.593020f, 0.757745f, 1.000000f,
};
inline constexpr float kK5v4Gauss5[16] = {
    0.020620f, 0.061919f, 0.103461f, 0.145485f, 0.188293f, 0.232246f, 0.277705f, 0.325144f,
    0.375162f, 0.428574f, 0.486604f, 0.551019f, 0.624686f, 0.712790f, 0.826532f, 1.000000f,
};

/// k5v4 codebook level for code `u` in [0, 2^bits): bits 4 (V) or 5 (K), mode 0 MidRise or 1 Gauss.
inline float k5v4_level(int bits, int mode, int u) {
    if (mode == 0) {
        if (bits == 5) return ((float) u - 15.5f) * (1.0f / 15.5f);
        return ((float) u - 7.5f) * (1.0f / 7.5f);
    }
    if (bits == 5) return u < 16 ? -kK5v4Gauss5[15 - u] : kK5v4Gauss5[u - 16];
    return u < 8 ? -kK5v4Gauss4[7 - u] : kK5v4Gauss4[u - 8];
}

/// Byte offset of the k5v4 8-byte hierarchical header inside a K (is_v false) or V (is_v true) row.
inline constexpr int kv_i4r_k5v4_hdr_offset(int head_dim, bool is_v) {
    return is_v ? head_dim / 2 : head_dim / 2 + head_dim / 8;
}

/// Signed orthogonal Sylvester Hadamard transform of rows of `head_dim` floats (64, 128 or 256), in place:
/// forward: y = H D x / sqrt(HD), inverse: x = D H y / sqrt(HD).
void fwht_i4r(float* data, int64_t n_rows, int head_dim, bool inverse, void* stream);

/// Same signed Sylvester Hadamard transform over two equal-row buffers (`data0`, `data1`) in one launch.
void fwht_i4r_pair(float* data0, float* data1, int64_t n_rows, int head_dim, bool inverse, void* stream);

/// kv_append_cells' i4r / i6r backend (quantizes already-rotated K and V rows into VRAM, host and staging pools).
void kv_append_i4r(const KvAppend& a, const QsaShapes& s, void* stream);

/// Append one (already rotated) cell at step[kStepPos] into i4r / i6r pools (graph-capturable).
void kv_append_i4r_step(uint8_t* k_i4r, uint8_t* v_i4r, int bits, const int32_t* page_table, const int32_t* step,
                        const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                        const KvHostPools* host = nullptr, uint16_t* k_sink = nullptr, uint16_t* v_sink = nullptr);

/// Append n_steps (already rotated) cells in one launch (step + j * step_stride, kcur / vcur + j cells).
void kv_append_i4r_steps(uint8_t* k_i4r, uint8_t* v_i4r, int bits, const int32_t* page_table, const int32_t* step,
                         int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                         void* stream, const KvHostPools* host = nullptr, uint16_t* k_sink = nullptr,
                         uint16_t* v_sink = nullptr);

/// Prompt path: append T consecutive (already rotated) cells from pos0, optionally mirroring into host and stage.
void kv_append_i4r_prompt(uint8_t* k_i4r, uint8_t* v_i4r, int bits, const int32_t* page_table, int64_t pos0, int64_t T,
                          const float* K, const float* V, const QsaShapes& s, void* stream,
                          const KvHostPools* host = nullptr, const KvHostPools* stage = nullptr,
                          uint16_t* k_sink = nullptr, uint16_t* v_sink = nullptr);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch [id][kv_head][head_dim] (still rotated).
/// When `k_sink` / `v_sink` are provided, positions 0..3 read exact BF16 sinks instead of quantized rows.
void kv_gather_i4r_step(const uint8_t* k_i4r, const uint8_t* v_i4r, int bits, const int32_t* page_table,
                        const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                        uint16_t* k_scratch, uint16_t* v_scratch, void* stream,
                        const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr);

/// Re-populate BF16 attention-sink rows for pos in [0, min(upto, kKvSinkTokens)) from an i4r/i6r pool
/// (used after snapshot restore so sink buffers never hold stale rows from a previous conversation).
void kv_i4r_refresh_sink(const uint8_t* k_i4r, const uint8_t* v_i4r, int bits, const int32_t* page_table,
                         int64_t upto, const QsaShapes& s, uint16_t* k_sink, uint16_t* v_sink, void* stream);

/// Unpack `n_rows` rotated i4r/i6r K and V rows (HD=256) once into temporary INT8 KV pools (exact odd codes 2*c+1
/// with 0.5 * f16_scale replicated across the 4 groups of 64) so prompt sparse attention avoids repeated bit-unpacking.
void kv_i4r_unpack_int8(const uint8_t* k_i4r, const uint8_t* v_i4r, int bits, int64_t n_rows, int head_dim,
                        int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, void* stream);

/// Repack `n_rows` (multiple of 4) rotated 4-bit i4r K and V rows (HD=256) into compact Xe2 s4 DPAS pools:
/// `k_s4` [n_rows, 128 B] (raw two's-complement s4 nibbles), `v_s4_blk4` [n_rows/4, 256] uint16 (4 cells/word VNNI),
/// and 1-per-row FP16 scales `k_scale` / `v_scale` [n_rows] (exact value = scale * (s4 + 0.5)).
void kv_i4r_repack_s4(const uint8_t* k_i4r, const uint8_t* v_i4r, int64_t n_rows, int head_dim, uint8_t* k_s4,
                      uint16_t* v_s4_blk4, uint16_t* k_scale, uint16_t* v_scale, void* stream);

/// Single-pass fused Q/K RMSNorm + NeoX RoPE + signed Sylvester FWHT + i4r/i6r KV quantization store (F3, W0-2).
/// Promotes Q/K/V inputs to FP32 immediately on load and executes RMSNorm, RoPE, FWHT, and 16-candidate MSE KV
/// quantization in FP32 registers without intermediate narrowing; only `q_out` converts on final store if narrow.
struct QkNormRopeFwhtKvI4r {
    const void* q_in = nullptr;         // [n_tok, n_head, q_in_head_stride]; nullptr skips Q (e.g. KVA state-only)
    const void* k_in = nullptr;         // [n_tok, n_head_kv, head_dim]
    const void* v_in = nullptr;         // [n_tok, n_head_kv, head_dim]
    void*       q_out = nullptr;        // [n_tok, n_head, head_dim]
    int64_t     q_in_head_stride = 0;   // elements per Q head in q_in (head_dim, or 2 * head_dim for gated Q)
    uint8_t     q_in_dtype = 1;         // prefill::ActDtype (1=FP32, 2=FP16, 3=BF16)
    uint8_t     kv_in_dtype = 1;        // prefill::ActDtype (1=FP32, 2=FP16, 3=BF16)
    uint8_t     q_out_dtype = 1;        // prefill::ActDtype (1=FP32, 2=FP16, 3=BF16)
    const float* q_norm = nullptr;      // [head_dim] (nullptr: no Q RMSNorm)
    const float* k_norm = nullptr;      // [head_dim] (nullptr: no K RMSNorm)
    float       eps = 1e-6f;
    int         n_rot = 0;              // 0: no RoPE; else 64 or head_dim
    RopeScaling rope{};
    const int32_t* step = nullptr;      // optional [n_tok, step_stride] (kStepPos); if nullptr uses pos0 + j
    int         step_stride = 0;
    int64_t     pos0 = 0;
    int64_t     n_tok = 0;
    uint8_t*    k_i4r = nullptr;
    uint8_t*    v_i4r = nullptr;
    int         i4r_bits = 6;           // 4 (i4r) or 6 (i6r)
    uint16_t*   k_sink = nullptr;       // optional exact BF16 attention sinks [4, n_head_kv, head_dim]
    uint16_t*   v_sink = nullptr;
    const int32_t* page_table = nullptr;
    const KvHostPools* host = nullptr;
    const KvHostPools* stage = nullptr;
};

/// Run fused Q/K RMSNorm + RoPE + signed FWHT + i4r/i6r KV store in one GPU kernel launch.
void qk_norm_rope_fwht_kv_i4r(const QkNormRopeFwhtKvI4r& a, const QsaShapes& s, void* stream);

/// Decode / verify-window fused K exact 256-thread RMSNorm+RoPE + K/V signed Sylvester FWHT + i4r/i6r KV cache append
/// (+ optional indexer tail snapshot copy `tail_dst[0..tail_n) = tail_src[0..tail_n)`) in one kernel launch (HD == 256).
/// Preserves native_qsa_rms_norm_rope's exact 256-item reduction order and quantize_store_i4r_row's exact 16-candidate
/// MSE search bit-for-bit. Returns false (launching nothing) if geometry does not match.
bool qsa_kv_prep_append_i4r(const float* kcur, const float* vcur, const float* k_gamma, float eps,
                            const RopeScaling& rope, const int32_t* pos_k, uint8_t* k_i4r, uint8_t* v_i4r, int bits,
                            const int32_t* page_table, const int32_t* step, int step_stride, int n_tok,
                            const QsaShapes& s, const KvHostPools* host, float* tail_dst, const float* tail_src,
                            int64_t tail_n, void* stream);

/// Decode / verify-window fused Q split + exact 256-thread RMSNorm+RoPE + signed Sylvester FWHT (`qfull -> qcur`,
/// HD == 256) and optional indexer Q exact 256-thread RMSNorm+RoPE (`qidx` in-place, ID == 128) in one kernel launch,
/// preserving native_qsa_rms_norm_rope's exact 256-item reduction order bit-for-bit. Returns false if unsupported.
bool qsa_q_prep_i4r(const float* qfull, const float* q_gamma, float* qcur, const int32_t* pos_q, int n_q_rows,
                    float* qidx, const float* qi_gamma, const int32_t* pos_qi, int n_qi_rows, int head_dim,
                    int idx_dim, int n_rot, float eps, const RopeScaling& rope, void* stream);

/// Decode / verify-window fused inverse signed Sylvester FWHT (`attn`, HD == 256) + QSA sigmoid output gate from
/// `qfull` (+ optional gated FP32 store into `out_gated_opt`) + MIX2 v2 Group128 Hadamard activation quantization into
/// `(xq_out, xs_out)` in one zero-SLM, zero-barrier sub-group kernel launch. Returns false if unsupported.
bool fwht_i4r_inv_gate_hadquant_v2(const float* attn, const float* qfull, float* out_gated_opt, int n_tok, int n_head,
                                   int head_dim, int fwht_block, const float* smooth_inv, const uint8_t* sign_u8,
                                   int8_t* xq_out, float* xs_out, void* stream);

}  // namespace strata::kernels
