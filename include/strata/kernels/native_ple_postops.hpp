// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once
#include "strata/kernels/ple.hpp"

namespace strata::kernels {

// Fixed qwen4exp single-token geometry: embd=2560, streams=4, history=9,
// convolution kernel=4/dilation=3. All buffers are caller-owned and capture-safe.
struct NativePlePostopsBuffers {
    float* key;        // 10240, normalized projected key
    float* query;      // 10240, temporary normalized hidden; may equal normalized
    float* gate;       // 4
    float* gated;      // 10240
    float* normalized; // 10240, append this to history AFTER this function
    float* conv;       // 10240
    float* result;     // 10240, may equal hidden exactly
};

// Matches pinned llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d CUDA
// build_ple AFTER the two projections. Only norm_key/query/conv and conv1d_f16
// fields of weights are used. Gamma is full [2560,4]; history is row-fastest
// [9,10240], and F16 taps are [4,10240]. Inputs must be finite.
// Require an explicit stream, nonnull aligned pointers and disjoint writable
// spans, with only the two exact aliases documented above allowed. No allocation
// or synchronization; retain every buffer through any captured graph execution.
void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& weights, const NativePlePostopsBuffers& buffers,
                        void* stream, int n_embd = 0);

/// The prompt path: T tokens at once, element for element the arithmetic of T calls of native_ple_postops with
/// the history advanced after each.
void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream, int n_embd = 0);
/// native_ple_postops_batch that also writes the history after each of the T tokens to `snap` (T x 9 x hc_dim: the
/// values T ple_history_advance calls leave), for a verify window's commit (upstream 2e4ddf6e).
void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream,
                                   int n_embd = 0);

/// Tree-topology Layer 1 PLE postops (v5 §2.2.2): each node t in [0, T) attends along its tree ancestor chain
/// `parent_host[t]` (root parent < 0) for dilated conv taps (-9, -6, -3, 0), falling back to window-start `history`
/// when depth is shorter than the lag, and writes each node's 9-slot post-node history to `snap[t]`.
/// Does NOT mutate `history` in place; commit() installs the accepted leaf's snapshot from compacted `snap`.
void native_ple_postops_tree_snap(float* key, float* hidden, const float* value, const float* history,
                                  const PleWeights& w, float* query_norm, float* gated, float* gate, int T,
                                  const int16_t* parent_host, float* snap, void* stream, int n_embd = 0);

} // namespace strata::kernels
