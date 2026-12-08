// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/cvec.hpp - a control vector on the residual stream: the engine's side of llama.cpp's
// `llama_adapter_cvec` with the `--cvec-mode` / `--cvec-dir` extension of the `experimental-speed-projection`
// package (its `02-cvec-projection-mode.patch`, and `01-qwen4exp-cvec-hooks.patch` for WHERE it applies).
//
// After layer l's FFN write - llama.cpp's `build_cvec(res_hc, il)` right after the layer's second
// `build_hc_combine` - every one of the hc residual streams h of every token becomes
//
//   project:        h <- h - s_l (h . v_l) v_l    v_l = d / |d|, s_l = |d|, d = the scaled direction
//   add:            h <- h + d                    llama.cpp's stock additive control vector
//   block-project:  bo <- bo - s_l (bo . v_l) v_l on each attention and FFN block output before gr_write (layers 0..L-1)
//
// for l in [first, last].  `d` is the GGUF's `direction.<src>` times the file's scale (summed over files), with
// src = l (per-layer) or one fixed layer (single:L, project / block-project modes), as llama.cpp's loader places it;
// residual-stream modes skip layer 0, while block-project allows layer 0 (`direction.0`, `single:0`).  Off unless a
// vector is loaded (--control-vector-scaled); a loaded one is switched per request through a device flag, so the
// captured graphs are the same either way.  With the flag off the result is bit-identical to the engine without a
// vector: `cvec_apply` then only applies the pending residual write with the fused read's own arithmetic, and
// `cvec_apply_block_out` returns without modifying `bo`.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

constexpr int kCvecMaxRank = 8;

struct Cvec {
    const float* dir = nullptr;      ///< device, n_layers * subblocks * rank * n_embd: unit v (project/block-project) or d (add)
    const float* s = nullptr;        ///< device, n_layers * subblocks * rank: scale s (0 = inactive component)
    const int* on = nullptr;         ///< device int: 0 = this request runs the stock model
    const float* host_dir = nullptr; ///< host copy of `dir`, for CPU-offloaded layers (`PlainCpu`)
    const float* host_s = nullptr;   ///< host copy of `s`, for CPU-offloaded layers (`PlainCpu`)
    int mode = 0;                    ///< 0 = project, 1 = add, 2 = block-project
    int first = 0, last = -1;        ///< the steered layers, inclusive
    int rank = 1;                    ///< basis vectors per (layer, subblock) slot (1..kCvecMaxRank)
    int subblocks = 1;               ///< 1 = shared across block outputs, 2 = separate attn/GDN (0) and FFN (1)
    int64_t n_embd = 0, hc = 0;
    bool loaded() const { return dir != nullptr || host_dir != nullptr; }
    int64_t slot(int64_t l, int subblock) const {
        return l * (int64_t) subblocks + (subblocks > 1 ? (int64_t) subblock : 0);
    }
    /// Layer l's FFN write is followed by the vector on the residual stream (`project` / `add` only, with a real
    /// direction there).  Decided at load time, never per request: it changes where the residual write happens, so
    /// the graphs depend on it.
    bool covers(int64_t l) const {
        return loaded() && mode != 2 && l >= first && l <= last && l < (int64_t) steered.size() &&
               steered[(size_t) l];
    }
    /// Layer l's attention and FFN block outputs are projected before `gr_write` (`block-project` mode only, with a
    /// real direction there).  Decided at load time, never per request.
    bool covers_block_out(int64_t l) const {
        return loaded() && mode == 2 && l >= first && l <= last && l < (int64_t) steered.size() &&
               steered[(size_t) l];
    }
    /// Subblock-specific variant (`subblock`: 0 = attention/GDN, 1 = FFN/MoE).
    bool covers_block_out(int64_t l, int subblock) const {
        if (!loaded() || mode != 2 || l < first || l > last || subblock < 0 || subblock > 1) return false;
        const int64_t sl = slot(l, subblock);
        return sl >= 0 && sl < (int64_t) steered_sub.size() && steered_sub[(size_t) sl];
    }
    std::vector<bool> steered;      ///< host copy: any (subblock, component) of layer l has s != 0
    std::vector<bool> steered_sub;  ///< host copy: any component of (layer, subblock) slot has s != 0
};

/// The loaded vector (empty until `cvec_upload`).
const Cvec& cvec();
/// The current engine device's copy of the tables (`cvec_replicate`), for a kernel that applies the vector itself.
struct CvecTables { const float* dir = nullptr; const float* s = nullptr; const int* on = nullptr; };
CvecTables cvec_tables();

/// Upload a vector built by the loader: `dir` is `n_layers * subblocks * rank * n_embd`, `s` is
/// `n_layers * subblocks * rank` (see `Cvec`).  Starts ON.
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err, int rank = 1, int subblocks = 1);

/// A layer split: put the loaded vector's tables on the CURRENT device too (cvec_apply uses the tables of the device
/// it runs on).  No-op without a vector or when this device has them already.
bool cvec_replicate(std::string& err);

/// The per-request switch, on every device that holds the vector.  Synchronizes them when it changes, so call it
/// between requests.
void cvec_set_enabled(bool on);
bool cvec_enabled();

/// Layer `layer`'s vector on T tokens' residual stacks (`R + t * r_ld`, hc streams of n_embd).  With `write`, the
/// pending FFN write `R += bo * 2 sigmoid(inj / hc)` (the fused read's arithmetic) is applied first, for callers
/// whose writes are folded into the next layer's read; without it, R must already hold the layer's output.
void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream);

/// Layer `layer`'s `block-project` vector on T tokens' block outputs (`bo + t * bo_ld`, n_embd floats each), in place:
/// `bo[t] -= sum_k s_{slot,k} * (bo[t] . v_{slot,k}) * v_{slot,k}` when the per-request device flag is on, no-op
/// (bitwise untouched) when off.  `subblock`: 0 = attention/GDN, 1 = FFN/MoE.
void cvec_apply_block_out(float* bo, int64_t layer, int64_t T, int64_t bo_ld, void* stream, int subblock = 0);

}  // namespace strata::kernels
