// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/twindex_capture.hpp - opt-in B-1 Twindex calibration/evaluation capture hook
// (XESTRATA_TWINDEX_CAPTURE) and model-independent indexer SHA-256 helper shared by generate and plain engines.
#pragma once

#include "strata/core/gpu.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata {
class GgufModel;
}  // namespace strata

namespace strata::core {

class WeightTable;
struct ModelGeometry;

struct TwindexCaptureConfig {
    std::string dir;
    int64_t stride = 64;
    int64_t min_pos = 2048;
    bool capture_mass = false;
    bool enabled() const { return !dir.empty(); }
};

/// Reads XESTRATA_TWINDEX_CAPTURE / _STRIDE / _MIN_POS / _MASS via strata::env_get.
const TwindexCaptureConfig& twindex_capture_config();

/// True when XESTRATA_TWINDEX_CAPTURE is set to a non-empty directory path.
inline bool twindex_capture_enabled() { return twindex_capture_config().enabled(); }

/// Model-independent indexer SHA-256: hashes all QSA layers' indexer tensors in ascending (layer, suffix) order.
/// F1 (WeightTable): blk.<l>.indexer.{k_norm,k_proj,q_norm,q_proj}.weight -> 3ea7ca8401224dce...
std::string twindex_indexer_sha256_weights(const WeightTable& wt, const ModelGeometry& g);

/// Model-independent indexer SHA-256 over a GgufModel: all `blk.<l>.indexer.*` tensors in ascending (layer, suffix)
/// order (matches MistVVK/llm-weight-tools' twindex_fit.py and F1/F2 hash definitions).
std::string twindex_indexer_sha256_gguf(const strata::GgufModel& m);

/// Model-independent indexer SHA-256 computed directly from a `.mix` (RadReader) file across all QSA layers
/// (bit-exact match with `twindex_indexer_sha256_weights` even under `.mix` layer split where each stage's
/// WeightTable holds only `[lb, le)`).
std::string twindex_indexer_sha256_mix(const std::string& mix_path, const ModelGeometry& g);

/// Captures strided indexer queries (and optional exact per-block attention softmax mass over native top-k cells)
/// from one QSA layer's prefill batch. No-op when XESTRATA_TWINDEX_CAPTURE is unset or no row matches stride/min_pos.
///   qsa_layer  0 .. n_qsa_layers-1
///   p0, nq     first token position and count of rows in this batch
///   q_idx      [nq, 4, 128] post-RoPE indexer queries on device
///   q_attn     [nq, n_head, head_dim] post-RoPE (and FWHT if kv_rot) attention queries on device (used if mass)
///   sel_ids    [nq, cap] selected cell IDs on device (used if mass)
///   steps_dev  [nq, kStepCount] device step records (after top-k)
///   pools      attention K pools (FP16 or INT8, resident or host-streamed; used if mass)
void twindex_capture_queries(int64_t qsa_layer, int64_t p0, int64_t nq, const float* q_idx, const float* q_attn,
                             const int32_t* sel_ids, const int32_t* steps_dev, int64_t cap,
                             const strata::kernels::QsaAttnPools& pools, const strata::kernels::QsaShapes& s,
                             strata::gpu::Stream cs);

/// Writes pooled keys `keys_L{qi}.bin` (`float32[n_blocks, idx_dim]`) for every QSA layer and `meta.json`.
struct TwindexCaptureMeta {
    std::string indexer_sha256;
    std::string model_arch;
    std::string extra_hash;   ///< optional source metadata hash (e.g. sensenova_loop.qsa.indexer_sha256)
    int64_t n_qsa_layers = 0;
    int64_t n_blocks = 0;
    strata::kernels::QsaShapes shapes;
    strata::kernels::RopeScaling rope;
    bool rope_bf16_table = false;
};

void twindex_capture_finish(const TwindexCaptureMeta& meta, const std::vector<const float*>& pooled_ptrs);

}  // namespace strata::core
