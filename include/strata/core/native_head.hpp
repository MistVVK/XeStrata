// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <mutex>

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/verify_kernels.hpp"

namespace strata::core {

/// Opt-in native output projection. Uploads unchanged GGUF blocks once at startup and owns its
/// activation scratch. The normal canonical head remains available for numerical A/B comparisons.
/// Plan v0.3 P6: any type the native MMVQ takes (Q5_K in the Q2_0 / IQ3_XXS files, IQ4_XS in IQ2_XS).
class NativeHead {
public:
    NativeHead() = default;
    ~NativeHead();
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    bool load(const std::string& gguf, int64_t n_in, int64_t n_out, std::string& err);
    /// Borrow an unrotated SignedI8 IQR head owned by a container loader (e.g. MixLoader).
    /// For MIX2 v2, `iq_xq` and `iq_xs` must point to caller-owned device A8 activation scratch (`[max_t, K]` and `[max_t, K/128]`).
    bool load_iqr(const strata::kernels::iqr::WeightDev& w, uint64_t bytes, std::string& err,
                  int8_t* iq_xq = nullptr, float* iq_xs = nullptr);
    bool run(const float* mixed, float* logits, void* stream, std::string& err) const;
    uint64_t weight_bytes() const { return bytes_; }
    bool loaded() const { return weights_ != nullptr || iqr_loaded_; }
    /// Plan v0.3 P6: the GGUF blocks, for the verify window's multi-column head.
    const void* weights() const { return weights_; }
    const strata::kernels::iqr::WeightDev* iqr_weight() const { return iqr_loaded_ ? &iqr_ : nullptr; }
    int8_t* iqr_xq() const { return iqr_xq_; }
    float* iqr_xs() const { return iqr_xs_; }
    int type() const { return type_; }
    /// Bytes of one vocabulary row.
    size_t row_bytes() const { return n_out_ > 0 ? (size_t) (bytes_ / (uint64_t) n_out_) : 0; }
    /// Optional 1-bit sign sketch for 2-stage multi-token decode head (null when disabled or unsupported).
    const strata::kernels::HeadSketch* sketch() const { return sk_.bits != nullptr ? &sk_ : nullptr; }
    /// Global candidate row count for the 2-stage decode head (`XESTRATA_HEAD_SKETCH_CAND`, default 12288).
    int sketch_max_cand() const { return sk_max_cand_; }

private:
    void* weights_ = nullptr;
    void* scratch_ = nullptr;
    uint32_t* sk_bits_ = nullptr;
    float* sk_scale_ = nullptr;
    strata::kernels::HeadSketch sk_{};
    int sk_max_cand_ = 12288;
    strata::kernels::iqr::WeightDev iqr_{};
    int8_t* iqr_xq_ = nullptr;
    float* iqr_xs_ = nullptr;
    bool iqr_loaded_ = false;
    uint64_t bytes_ = 0;
    int n_in_ = 0, n_out_ = 0;
    int type_ = -1;
};

/// Plan v0.3 P6: `token_embd.weight` in its GGUF form (the IQ model files), in mapped pinned host memory: a row
/// is read over PCIe per token, so the table costs no VRAM.  `embed_table` (the decode, the prompt, the verify
/// window and the MTP drafter) takes it instead of the canonical table when it is set (`set_native_embed`).  Host
/// USM belongs to one GPU's context, so a layer split's stage on another GPU (the drafter on the last one) reads a
/// copy made in its own, once.
/// The gathers read `dev_`, the device alias of the pinned table.
class NativeEmbed {
public:
    NativeEmbed() = default;
    ~NativeEmbed();
    NativeEmbed(const NativeEmbed&) = delete;
    NativeEmbed& operator=(const NativeEmbed&) = delete;
    bool load(const std::string& gguf, int64_t n_embd, int64_t n_vocab, std::string& err);
    /// The table as the GPU that runs `stream` reads it (kernels::embed_rows).
    strata::kernels::EmbedTable table(void* stream) const;
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }
    /// The table has its own VRAM block rather than the pinned alias.
    bool in_vram() const { return dev_ != nullptr && host_ == nullptr; }

private:
    /// The table as the GPU that runs `stream` reads it.
    const void* table_for(void* stream) const;
    void* host_ = nullptr;
    const void* dev_ = nullptr;
    mutable std::mutex copies_mutex_;
    mutable std::vector<void*> copies_;   ///< by device ordinal: another GPU's copy (null: none yet, or host_'s own)
    uint64_t bytes_ = 0;
    size_t row_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int type_ = -1;
};
void set_native_embed(const NativeEmbed* e);
const NativeEmbed* native_embed();

}  // namespace strata::core
