// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/p_h3_image_dit.hpp - P-H3-Image (PrunaAI/P-Image-OSS pruned 20.15B 50-layer DiT):
// single-stream packed transformer ([text | refs | audio(4) | target_image]) with rank-16 F32 curve-basis AdaLN
// (`adaln_t_table [4097, 16]` + per-layer `[96768, 16]` across 3 modalities: visual/text/audio), 56x128 attention
// (inner=7168 != hidden=5376), 3-axis continuous partial NeoX RoPE (n_rot=96/128), SwiGLU MLP (inter=14336),
// pre-executed and freed 2-layer `token_refiner`, QKV/O/MLP row banding (band=1024), BF16 residual stream,
// `LayerStream` weight streaming, shared `ComfyQuantFile` (`w4a8` / `int8_convrot` / `bf16`), and runtime LoRA/DoRA/
// GLoRA/OFT/LoKr support.
#pragma once

#include "strata/image/comfy_quant_file.hpp"
#include "strata/image/dit_loras.hpp"
#include "strata/image/dit_product.hpp"
#include "strata/image/image_lora.hpp"
#include "strata/image/qi_stream.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::image {

/// Header-only detection of a P-H3-Image pruned safetensors DiT (`adaln_t_table [4097, 16]` +
/// `final_layer.video_out.weight [96, 5376]` + `blocks.0.attn.qkv_proj.weight`).
bool is_p_h3_image_dit(const std::string& path);

/// Packed reference image latent supplied to PH3ImageDit::step (already VAE-encoded and normalized).
struct PH3ImageRefLatent {
    int64_t lat_h = 0;   // latent height (multiple of 2)
    int64_t lat_w = 0;   // latent width (multiple of 2)
    std::vector<float> data;   // [24][lat_h][lat_w] FP32
};

/// P-H3-Image 50-layer pruned DiT + on-demand 2-layer token_refiner.
class PH3ImageDit {
public:
    static constexpr int64_t kHidden = 5376;
    static constexpr int64_t kHeads = 56;
    static constexpr int64_t kHeadDim = 128;
    static constexpr int64_t kInner = kHeads * kHeadDim;   // 7168
    static constexpr int64_t kInter = 14336;
    static constexpr int64_t kNRot = 96;
    static constexpr int64_t kTextDim = 5120;
    static constexpr int64_t kVideoCh = 24;
    static constexpr int64_t kVideoPatchDim = 96;          // 24 * 2 * 2
    static constexpr int64_t kAudioCh = 32;
    static constexpr int64_t kAudioT = 2;
    static constexpr int64_t kAudioRows = kAudioT * 2;     // 4 stereo rows
    static constexpr int64_t kBand = 1024;
    static constexpr float kEps = 1e-5f;

    PH3ImageDit();
    ~PH3ImageDit();
    PH3ImageDit(const PH3ImageDit&) = delete;
    PH3ImageDit& operator=(const PH3ImageDit&) = delete;

    /// Open `path` (`p-image-oss_w4a8.safetensors`, `p-image-oss_int8_convrot.safetensors`, or `bf16`).
    /// `dry`: inspect header and sizes only, allocating no GPU memory.
    bool open(const std::string& path, void* stream, std::string& err, bool dry = false);
    void close();

    int num_layers() const { return static_cast<int>(blocks_.size()); }
    int num_refiner_layers() const { return static_cast<int>(refiner_.size()); }
    bool is_w4a8() const { return has_w4a8_; }
    bool uses_w8a8() const { return w8_usable_; }

    /// Run `condition_proj` + 2-layer `token_refiner` + `token_refiner.final_norm` ONCE on `text_5120 [L_text][5120]`
    /// -> `out_5376 [L_text][5376]`, applying any bound refiner/condition_proj LoRAs, then immediately release all
    /// refiner GPU weights and scratch so 0 bytes remain in VRAM during denoising.
    void refine_text(const float* text_5120, int64_t L_text, std::vector<float>& out_5376);

    /// Bind LoRA adapters (supports ai-toolkit/ComfyUI, kohya, and diffusers separated-QKV naming, including
    /// `token_refiner.blocks.{0,1}`).  `w4a8` defaults to runtime application (`bake = false`).
    bool set_loras(const std::vector<LoraUse>& loras, std::string& err, bool& changed);
    void drop_loras();
    void set_lora_bake(bool on) { loras_.bake = on && !has_w4a8_; }
    std::vector<DitLoraTarget> lora_targets() const { return loras_.targets(); }

    /// Configure `LayerStream` block budget (bytes) and release activations/cache as needed.
    void set_block_budget(uint64_t bytes);
    void trim_blocks(uint64_t bytes) { blocks_stream_.trim(bytes); }
    void drop_activations();
    void drop_blocks();
    int resident_blocks() const { return blocks_stream_.resident(); }
    uint64_t fixed_bytes() const { return fixed_bytes_ + loras_.bytes(); }
    uint64_t blocks_total_bytes() const { return blocks_stream_.total(); }
    uint64_t blocks_min_bytes() const { return blocks_stream_.min_budget(); }
    uint64_t blocks_vram() const { return blocks_stream_.vram(); }
    uint64_t scratch_bytes(int64_t total_tokens) const;
    uint64_t held_bytes() const;

    /// One denoising step: given noisy target video latent `[24][lat_h][lat_w]`, noisy stereo audio latent
    /// `[32][2][2]` (4 rows packed channel-major `[ch0 t0, ch0 t1, ch1 t0, ch1 t1]`), refined text embeddings
    /// `[L_text][5376]`, per-token modality tags `[L_text]` (`0` = visual, `1` = text; empty -> all 1), optional
    /// reference image latents (each augmented with `0.999 * r + 0.001 * N(0,1)` seeded per ref with `seed`), and
    /// `sigma` in `(0, 1]`, writes negated data-ward velocity (`-video_out`, `-audio_out`, matching Euler
    /// `x += (sigma_next - sigma) * v`).
    void step(const float* video_latent, int64_t lat_h, int64_t lat_w, const float* audio_latent,
              const float* refined_text, int64_t L_text, const std::vector<int32_t>& text_tags,
              const std::vector<PH3ImageRefLatent>& refs, uint64_t seed, float sigma, float shift_video,
              float shift_audio, std::vector<float>& out_video_v, std::vector<float>& out_audio_v);

private:
    enum class MatKind : uint8_t { f16, int8_convrot, w4a8 };

    struct MatMeta {
        MatKind kind = MatKind::f16;
        int64_t n = 0, k = 0;
        int64_t group = 16;
        int64_t rotate = 0;
        std::string tensor_name;
        // Byte offsets inside the block's host/device region:
        uint64_t off_w = 0;       // f16: [N][K] u16; int8: [N][K] i8; w4a8: [N][K/2] i8
        uint64_t off_s1 = 0;      // int8: weight_scale [N] f32; w4a8: s_rel [N][K/group] u8
        uint64_t off_s2 = 0;      // w4a8: s_channel [N] f32
        uint64_t off_cb = 0;      // w4a8: codebook [16] f32
        DitW dit_w;               // shared DitW descriptor (used for DitLoras / DitProducts)
    };

    struct Block {
        MatMeta qkv, out, fc1, fc2;
        uint64_t off_n1 = 0, off_n2 = 0, off_nq = 0, off_nk = 0;   // FP32 norms in block region
        std::string adaln_w_name, adaln_b_name;                     // F32/BF16 [96768, 16] & [96768] kept on host
        const uint8_t* adaln_w_raw = nullptr;
        const uint8_t* adaln_b_raw = nullptr;
        bool adaln_w_f32 = false;
        bool adaln_b_f32 = false;
    };

    struct RefinerBlock {
        MatMeta qkv, out, fc1, fc2;
        std::string n1_name, n2_name, nq_name, nk_name;
    };

    std::string pref(const std::string& name) const { return prefix_ + name; }
    bool inspect_mat(const std::string& base_name, MatMeta& m, std::string& err) const;
    uint64_t pack_mat_bytes(const MatMeta& m) const;
    void pack_mat_host(const MatMeta& m, uint8_t* dst) const;
    void ensure_activations(int64_t T);
    void ensure_rope_and_tags(int64_t T, int64_t L_text, int64_t lat_h, int64_t lat_w,
                              const std::vector<PH3ImageRefLatent>& refs,
                              const std::vector<int32_t>& text_tags, float t_v, float t_a, float t_ref,
                              std::vector<float>& unique_t, std::vector<int32_t>& mod_idx_host,
                              int64_t& video_row0, int64_t& audio_row0);
    void eval_adaln(const std::string& w_name, const std::string& b_name, const std::vector<float>& unique_t,
                    int64_t modalities, int64_t expand, std::vector<float>& out_host) const;
    void eval_adaln_all_blocks(const std::vector<float>& unique_t, float* out_all, int64_t layer_stride) const;
    DitOut run_mat(const MatMeta& m, const uint8_t* blk_dev, const uint16_t* x16, const float* rs, float* y,
                   int64_t rows, bool same_input, bool unpack_w4, bool defer = false, int8_t* w8_dst = nullptr,
                   uint16_t* w16_dst = nullptr, const float* pre_sx = nullptr);
    void build_lora_targets();
    bool dora_norms(const DitLoraSlot& slot, const LoraEntry& e, std::vector<float>& out, std::string& err);
    void install_prepare();

    std::unique_ptr<ComfyQuantFile> file_;
    std::string prefix_;
    void* s_ = nullptr;
    bool dry_ = false;
    bool has_w4a8_ = false;
    bool has_int8_ = false;
    bool w8_usable_ = false;
    prefill::Gemm gemm_;
    DitProducts prod_;
    DitLoras loras_;

    // Host curve table & RoPE frequencies
    std::vector<float> adaln_t_table_;   // [4097 * 16] F32
    std::vector<float> rope_inv_freq_;   // [16] F32

    // Fixed device weights (small: ~58 MiB)
    std::vector<void*> fixed_allocs_;
    uint64_t fixed_bytes_ = 0;
    float *vpatch_w_ = nullptr, *vpatch_b_ = nullptr;      // [5376, 96], [5376]
    float *apatch_w_ = nullptr, *apatch_b_ = nullptr;      // [5376, 32], [5376]
    float *fnorm_w_ = nullptr;                              // [5376]
    float *vout_w_ = nullptr, *vout_b_ = nullptr;          // [96, 5376], [96]
    float *aout_w_ = nullptr, *aout_b_ = nullptr;          // [32, 5376], [32]
    DitW vpatch_ditw_, apatch_ditw_, cond_ditw_, vout_ditw_, aout_ditw_;

    // 50 transformer blocks streamed via LayerStream
    std::vector<Block> blocks_;
    std::vector<std::vector<uint8_t>> host_blocks_;
    LayerStream blocks_stream_;

    // 2 token_refiner blocks (loaded/run on demand and immediately freed)
    std::vector<RefinerBlock> refiner_;

    // Activation & unpack scratch buffers
    std::vector<void*> act_allocs_;
    uint64_t act_bytes_ = 0;
    int64_t cap_T_ = 0;
    uint16_t* x_bf16_ = nullptr;         // [T][5376] BF16 residual stream
    uint16_t *q16_ = nullptr, *k16_ = nullptr, *v16_ = nullptr, *o16_ = nullptr;   // [TP][7168] FP16
    uint16_t* h16_ = nullptr;            // [kBand][max(5376, 7168, 14336)] FP16
    uint16_t* h16_rot_ = nullptr;        // [kBand][14336] FP16 (only when !w8_usable_ and convrot weights exist)
    float* rs_ = nullptr;                // [kBand] FP32
    float* y_buf_ = nullptr;             // [kBand][28672] FP32
    float* cos_dev_ = nullptr;           // [T][64] FP32
    float* sin_dev_ = nullptr;           // [T][64] FP32
    int32_t* mod_idx_dev_ = nullptr;     // [T] I32
    float* mod_dev_ = nullptr;           // [blocks * unique_t * 3 * 6 * 5376] F32 (all blocks uploaded once per step)
    size_t mod_dev_floats_ = 0;
    int8_t* w8_unpack_ = nullptr;        // INT8 unpack / striped scratch (112 MiB fused-capable, else 154 MiB)
    size_t w8_unpack_bytes_ = 0;
    int8_t* w8_unpack_2_ = nullptr;      // [5376 * 14336] INT8 (77 MiB, multi-band non-fused only)
    uint16_t* w16_unpack_ = nullptr;     // [28672 * 5376] FP16 (308 MiB when !w8_usable_ && (has_w4a8_ || has_int8_))
    uint16_t* w16_unpack_2_ = nullptr;   // [5376 * 14336] FP16 (154 MiB for FC2 when !w8_usable_)
    int8_t* x8_buf_ = nullptr;           // [band * 14336 + 2 * band * 4] for DitI8Input
    float* sx_wide_ = nullptr;           // [2 * (2 * band)] scales for wide fused QKV/O/MLP bands
    float* mod_host_pinned_ = nullptr;   // page-locked host staging for 50 blocks' AdaLN tables
    size_t mod_host_pinned_bytes_ = 0;
    std::vector<float> mod_host_fallback_;
    int64_t band_cap_ = kBand;           // active band rows (2560 when budget allows, else 1024)
    bool act_has_h16_ = false;           // whether current activation buffers include h16_/rs_

    // Cached RoPE signature
    int64_t rope_T_ = 0, rope_L_ = 0, rope_H_ = 0, rope_W_ = 0;
    std::vector<std::pair<int64_t, int64_t>> rope_refs_;
};

}  // namespace strata::image
