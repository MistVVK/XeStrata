// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/dfly2.cpp - see include/strata/core/dfly2.hpp.
#include "strata/core/dfly2.hpp"

#include "strata/core/layout.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dfly2.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/kv_i4r.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/spin_wait.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace strata::core {
namespace {

constexpr uint32_t kDfy2Magic = 0x32594644u;   // "DFY2" little-endian
constexpr uint32_t kDfy2Version = 1u;

struct FileCloser {
    void operator()(std::FILE* f) const {
        if (f != nullptr) std::fclose(f);
    }
};
using UniqueFile = std::unique_ptr<std::FILE, FileCloser>;

strata::kernels::QsaShapes make_qsa_shapes(const ModelGeometry& g) {
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    return s;
}

bool parse_csv_ints(const std::string& s, std::vector<int>& out) {
    out.clear();
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) return false;
        char* end = nullptr;
        const long v = std::strtol(tok.c_str(), &end, 10);
        if (end == tok.c_str() || *end != '\0' || v < 0) return false;
        out.push_back((int) v);
    }
    return !out.empty();
}

bool parse_header(std::FILE* f, const std::string& path, Dfly2Drafter::PackShape& shape,
                  std::vector<std::tuple<std::string, std::string, int64_t, int64_t, uint64_t, uint64_t>>* tensors,
                  int64_t* data_off_out, std::string& err) {
    uint32_t hdr[3] = {};
    if (std::fread(hdr, 4, 3, f) != 3 || hdr[0] != kDfy2Magic || hdr[1] != kDfy2Version ||
        hdr[2] == 0 || hdr[2] > (16u << 20)) {
        err = "dfly2: " + path + " is not a DFY2 v1 pack";
        return false;
    }
    std::string index(hdr[2], '\0');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) {
        err = "dfly2: " + path + " index is truncated";
        return false;
    }
    if (data_off_out != nullptr) *data_off_out = (int64_t) 12 + (int64_t) hdr[2];

    shape = Dfly2Drafter::PackShape{};
    if (tensors != nullptr) tensors->clear();
    bool saw_end = false;
    bool norm_folded = false;
    uint64_t total_bytes = 0;

    std::istringstream is(index);
    std::string line;
    while (std::getline(is, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        if (line == "end") {
            saw_end = true;
            break;
        }
        std::istringstream ls(line);
        std::string kind;
        ls >> kind;
        if (kind == "cfg") {
            std::string key, val;
            ls >> key;
            std::getline(ls, val);
            while (!val.empty() && val.front() == ' ') val.erase(val.begin());
            auto parse_i32 = [](const std::string& s) -> int {
                char* end = nullptr;
                const long v = std::strtol(s.c_str(), &end, 10);
                return (end != s.c_str()) ? (int) v : 0;
            };
            if (key == "hidden_size") shape.hidden = parse_i32(val);
            else if (key == "intermediate_size") shape.intermediate = parse_i32(val);
            else if (key == "num_hidden_layers") shape.layers = parse_i32(val);
            else if (key == "num_attention_heads") shape.n_head = parse_i32(val);
            else if (key == "num_key_value_heads") shape.n_kv = parse_i32(val);
            else if (key == "head_dim") shape.head_dim = parse_i32(val);
            else if (key == "rotary_dim") shape.rotary_dim = parse_i32(val);
            else if (key == "rope_theta") shape.rope_theta = std::strtod(val.c_str(), nullptr);
            else if (key == "rms_norm_eps") shape.rms_norm_eps = std::strtof(val.c_str(), nullptr);
            else if (key == "vocab_size") shape.vocab = std::strtoll(val.c_str(), nullptr, 10);
            else if (key == "mask_token_id") shape.mask_token_id = (int32_t) std::strtol(val.c_str(), nullptr, 10);
            else if (key == "block_size") shape.block_size = parse_i32(val);
            else if (key == "hidden_correction_intermediate_size") shape.hc_intermediate = parse_i32(val);
            else if (key == "target_kv_layers") {
                if (!parse_csv_ints(val, shape.target_kv_layers)) {
                    err = "dfly2: bad target_kv_layers in " + path;
                    return false;
                }
            } else if (key == "norm_unit_offset") {
                norm_folded = (parse_i32(val) == 1);
            } else if (key == "weight_dtype") {
                shape.weight_dtype = val;
            }
        } else if (kind == "t") {
            std::string name, dtype;
            int64_t rows = 0, cols = 0;
            uint64_t off = 0, bytes = 0;
            if (!(ls >> name >> dtype >> rows >> cols >> off >> bytes)) {
                err.assign("dfly2: malformed tensor line in ");
                err += path;
                err += ": ";
                err += line;
                return false;
            }
            total_bytes = std::max(total_bytes, off + bytes);
            if (tensors != nullptr) tensors->emplace_back(name, dtype, rows, cols, off, bytes);
        } else {
            err.assign("dfly2: unknown index line in ");
            err += path;
            err += ": ";
            err += line;
            return false;
        }
    }
    if (!saw_end) {
        err = "dfly2: missing end marker in " + path;
        return false;
    }
    if (!norm_folded) {
        err = "dfly2: pack does not have norm_unit_offset=1";
        return false;
    }
    if (shape.hc_intermediate <= 0) shape.hc_intermediate = shape.hidden;
    if (shape.hidden <= 0 || (shape.hidden % 512) != 0 || shape.intermediate <= 0 || (shape.intermediate % 512) != 0 ||
        shape.layers < 1 || shape.layers > 8 || (int) shape.target_kv_layers.size() != shape.layers ||
        shape.n_head <= 0 || shape.n_kv <= 0 || (shape.n_head % shape.n_kv) != 0 ||
        shape.head_dim != 256 || shape.rotary_dim <= 0 || shape.rotary_dim > shape.head_dim ||
        (shape.rotary_dim & 1) != 0 || shape.block_size < 2 || shape.block_size > Dfly2Drafter::kMaxBlockSlots ||
        (shape.weight_dtype != "q8_0" && shape.weight_dtype != "bf16")) {
        err = "dfly2: unsupported pack shape in " + path;
        return false;
    }
    shape.bytes = (total_bytes + 255ull) & ~255ull;
    return true;
}

}  // namespace

Dfly2Drafter::~Dfly2Drafter() { release(); }

bool Dfly2Drafter::is_dfly2_pack(const std::string& path) {
    if (path.empty()) return false;
    UniqueFile f(std::fopen(path.c_str(), "rb"));
    if (!f) return false;
    uint32_t hdr[2] = {};
    return std::fread(hdr, 4, 2, f.get()) == 2 && hdr[0] == kDfy2Magic && hdr[1] == kDfy2Version;
}

bool Dfly2Drafter::read_shape(const std::string& path, PackShape& shape, std::string& err) {
    UniqueFile f(std::fopen(path.c_str(), "rb"));
    if (!f) {
        err = "dfly2: cannot open " + path;
        return false;
    }
    return parse_header(f.get(), path, shape, nullptr, nullptr, err);
}

bool Dfly2Drafter::GraphKey::operator==(const GraphKey& o) const {
    if (layers != o.layers) return false;
    for (int i = 0; i < layers; ++i) {
        if (k_ptr[i] != o.k_ptr[i] || v_ptr[i] != o.v_ptr[i] || pt_ptr[i] != o.pt_ptr[i] ||
            kv_i4r[i] != o.kv_i4r[i] || kv_rot[i] != o.kv_rot[i] || kv_hybrid[i] != o.kv_hybrid[i])
            return false;
    }
    return true;
}

void Dfly2Drafter::destroy_graphs() {
    if (graph_bb_slot1_ != nullptr) {
        strata::gpu::graph_destroy(graph_bb_slot1_);
        graph_bb_slot1_ = nullptr;
    }
    for (int i = 0; i < kMaxBlockSlots; ++i) {
        if (graph_slot_[i] != nullptr) {
            strata::gpu::graph_destroy(graph_slot_[i]);
            graph_slot_[i] = nullptr;
        }
    }
    graph_key_ = GraphKey{};
}

void Dfly2Drafter::release() {
    if (prof_rounds_ > 0 && strata::env_auto("DFLY2_PROFILE") == 1) {
        std::fprintf(stderr, "xestrata dfly2 profile: %lld rounds, %.2f slots/round, bb+s1 %.2f ms, extra_slot %.2f ms (total %.2f ms/round)\n",
                     (long long) prof_rounds_, (double) prof_slots_ / (double) prof_rounds_,
                     prof_bb_ms_ / (double) prof_rounds_,
                     prof_slots_ > prof_rounds_ ? prof_slot_ms_ / (double) (prof_slots_ - prof_rounds_) : 0.0,
                     (prof_bb_ms_ + prof_slot_ms_) / (double) prof_rounds_);
    }
    if (device_ >= 0) {
        const OnDevice on_device(device_);
        if (cs_ != nullptr) strata::gpu::stream_sync(cs_);
        destroy_graphs();
        if (ev_draft_ != nullptr) {
            strata::gpu::event_destroy(ev_draft_);
            ev_draft_ = nullptr;
        }
        if (cs_ != nullptr) {
            strata::gpu::stream_destroy(cs_);
            cs_ = nullptr;
        }
        if (blob_ != nullptr) { strata::gpu::free(blob_); blob_ = nullptr; }
        if (slab_ != nullptr) { strata::gpu::free(slab_); slab_ = nullptr; }
        if (logits_ != nullptr) { strata::gpu::free(logits_); logits_ = nullptr; }
        if (h_rope_ != nullptr) { strata::gpu::free(h_rope_); h_rope_ = nullptr; }
        if (h_toks_ != nullptr) { strata::gpu::free(h_toks_); h_toks_ = nullptr; }
        if (h_probs_ != nullptr) { strata::gpu::free(h_probs_); h_probs_ = nullptr; }
        if (h_cand_ != nullptr) { strata::gpu::free(h_cand_); h_cand_ = nullptr; }
        m_toks_ = nullptr;
        m_probs_ = nullptr;
        d_cand_ = nullptr;
        n_draft_dists_ = 0;
        rope_inv_freq_dev_ = nullptr;
        subset_.reset();
        sketch_.reset();
    }
    tensors_.clear();
    index_.clear();
    layers_.clear();
    shape_ = PackShape{};
    vram_ = 0;
    bound_ = false;
    dhead_shared_ = false;
    shared_ = SharedHead{};
    graphs_disabled_ = false;
    graph_warmed_ = false;
    head_is_full_vocab_ = false;
    mapped_out_ = false;
    hc_split_q8_ = false;
    rope_inv_freq_.clear();
    prof_bb_ms_ = 0.0;
    prof_slot_ms_ = 0.0;
    prof_rounds_ = 0;
    prof_slots_ = 0;
    native_head_ = nullptr;
    head_w_ = nullptr;
    dvocab_ = nullptr;
    n_dvocab_ = 0;
    head_type_ = -1;
    embed_ = nullptr;
    raw_head_logits_ = nullptr;
    device_ = -1;
}

bool Dfly2Drafter::load(const std::string& path, int device, std::string& err) {
    release();
    device_ = device;
    const OnDevice on_device(device_);

    UniqueFile f(std::fopen(path.c_str(), "rb"));
    if (!f) {
        err = "dfly2: cannot open " + path;
        release();
        return false;
    }
    std::vector<std::tuple<std::string, std::string, int64_t, int64_t, uint64_t, uint64_t>> raw_tensors;
    int64_t data_off = 0;
    if (!parse_header(f.get(), path, shape_, &raw_tensors, &data_off, err)) {
        release();
        return false;
    }
    tensors_.reserve(raw_tensors.size());
    for (const auto& rt : raw_tensors) {
        Tensor t;
        t.name = std::get<0>(rt);
        t.dtype = std::get<1>(rt);
        t.rows = std::get<2>(rt);
        t.cols = std::get<3>(rt);
        t.off = std::get<4>(rt);
        t.bytes = std::get<5>(rt);
        index_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }

    cs_ = strata::gpu::stream_create();
    if (cs_ == nullptr) {
        err = "dfly2: failed to create stream";
        release();
        return false;
    }
    if (!strata::gpu::alloc_device(&blob_, shape_.bytes)) {
        err = "dfly2: weights do not fit in VRAM (" + std::to_string(shape_.bytes >> 20) + " MiB)";
        release();
        return false;
    }
    vram_ += shape_.bytes;

    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (!strata::gpu::alloc_device(&tmp, max_bytes)) {
        err = "dfly2: failed to allocate upload staging buffer";
        release();
        return false;
    }
    struct TmpGuard {
        uint8_t* p;
        ~TmpGuard() { if (p != nullptr) strata::gpu::free(p); }
    } tmp_guard{tmp};

    auto is_hc_split_tensor = [](const std::string& name) -> bool {
        return name == "hidden_correction.gate_proj.weight" ||
               name == "hidden_correction.up_proj.weight" ||
               name == "hidden_correction.attention.q_in.weight" ||
               name == "hidden_correction.attention.k_blk_proj.weight" ||
               name == "hidden_correction.attention.v_blk_proj.weight";
    };
    const bool can_split_hc = (shape_.hidden > 0) && ((shape_.hidden % 512) == 0);
    int split_hc_count = 0;
    std::vector<uint8_t> split_stage;

    for (const Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f.get(), data_off + (long long) t.off, SEEK_SET);
#else
        fseeko(f.get(), data_off + (off_t) t.off, SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f.get()) != t.bytes) {
            err = "dfly2: pack truncated at tensor " + t.name;
            release();
            return false;
        }
        if (t.dtype == "q8_0" && can_split_hc && is_hc_split_tensor(t.name) && t.cols == 2 * (int64_t) shape_.hidden) {
            // Split each [rows, 2*N] Q8_0 matrix at column N (exact multiple of 32-elem Q8_0 blocks) into
            // tiled W_h [rows, N] + tiled W_e [rows, N] in-place inside `blob_ + t.off` (0 extra VRAM).
            const int64_t half_cols = shape_.hidden;
            const size_t row_bytes = (size_t) (t.cols / 32) * 34;
            const size_t half_row_bytes = row_bytes / 2;
            const uint64_t half_bytes = t.bytes / 2;
            if (split_stage.size() < t.bytes) split_stage.resize(t.bytes);
            uint8_t* dst_h = split_stage.data();
            uint8_t* dst_e = split_stage.data() + half_bytes;
            for (int64_t r = 0; r < t.rows; ++r) {
                const uint8_t* src_r = stage.data() + (size_t) r * row_bytes;
                std::memcpy(dst_h + (size_t) r * half_row_bytes, src_r, half_row_bytes);
                std::memcpy(dst_e + (size_t) r * half_row_bytes, src_r + half_row_bytes, half_row_bytes);
            }
            if (!strata::gpu::copy(tmp, split_stage.data(), t.bytes)) {
                err = "dfly2: upload failed for " + t.name;
                release();
                return false;
            }
            const uint64_t qs_half = (uint64_t) t.rows * (uint64_t) half_cols;
            const int64_t half_blks = (t.rows * half_cols) / 32;
            strata::kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + qs_half, (int) half_cols, half_blks, cs_);
            strata::kernels::df2_q8_tile(tmp + half_bytes, blob_ + t.off + half_bytes,
                                         blob_ + t.off + half_bytes + qs_half, (int) half_cols, half_blks, cs_);
            if (!strata::gpu::stream_sync(cs_)) {
                err = "dfly2: split q8_0 tiling failed for " + t.name;
                release();
                return false;
            }
            ++split_hc_count;
        } else if (t.dtype == "q8_0") {
            if (!strata::gpu::copy(tmp, stage.data(), t.bytes)) {
                err = "dfly2: upload failed for " + t.name;
                release();
                return false;
            }
            strata::kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols,
                                         (int) t.cols, (t.rows * t.cols) / 32, cs_);
            if (!strata::gpu::stream_sync(cs_)) {
                err = "dfly2: q8_0 tiling failed for " + t.name;
                release();
                return false;
            }
        } else {
            if (!strata::gpu::copy(blob_ + t.off, stage.data(), t.bytes)) {
                err = "dfly2: upload failed for " + t.name;
                release();
                return false;
            }
        }
    }
    hc_split_q8_ = (split_hc_count == 5);

    if (!resolve_weights(err) || !alloc_work(err)) {
        release();
        return false;
    }

    std::fprintf(stderr, "xestrata dfly2: %s pack, %d layers, target QSA layers", shape_.weight_dtype.c_str(),
                 shape_.layers);
    for (int l : shape_.target_kv_layers) std::fprintf(stderr, " %d", l);
    std::fprintf(stderr, ", block %d (%.1f MiB VRAM)\n", shape_.block_size, (double) vram_ / 1048576.0);
    return true;
}

bool Dfly2Drafter::resolve_weights(std::string& err) {
    auto find_t = [&](const std::string& name, const Tensor*& out) -> bool {
        auto it = index_.find(name);
        if (it == index_.end()) {
            err = "dfly2: missing tensor " + name;
            return false;
        }
        out = &tensors_[it->second];
        return true;
    };
    auto get_f32 = [&](const std::string& name, int64_t rows, int64_t cols, const float*& out) -> bool {
        const Tensor* t = nullptr;
        if (!find_t(name, t)) return false;
        if (t->dtype != "f32" || t->rows != rows || t->cols != cols) {
            err = "dfly2: bad f32 tensor " + name;
            return false;
        }
        out = reinterpret_cast<const float*>(blob_ + t->off);
        return true;
    };
    auto get_bf16 = [&](const std::string& name, int64_t rows, int64_t cols, const uint16_t*& out) -> bool {
        const Tensor* t = nullptr;
        if (!find_t(name, t)) return false;
        if (t->dtype != "bf16" || t->rows != rows || t->cols != cols) {
            err = "dfly2: bad bf16 tensor " + name;
            return false;
        }
        out = reinterpret_cast<const uint16_t*>(blob_ + t->off);
        return true;
    };
    auto get_mat = [&](const std::string& name, int rows, int cols, Mat& out) -> bool {
        const Tensor* t = nullptr;
        if (!find_t(name, t)) return false;
        if ((t->dtype != "q8_0" && t->dtype != "bf16") || t->rows != rows || t->cols != cols) {
            err = "dfly2: bad matrix tensor " + name;
            return false;
        }
        out = Mat{blob_ + t->off, rows, cols, t->dtype == "q8_0"};
        return true;
    };

    const int N = shape_.hidden;
    const int I = shape_.intermediate;
    const int NH = shape_.n_head;
    const int NKV = shape_.n_kv;
    const int HD = shape_.head_dim;
    const int HCI = shape_.hc_intermediate;

    if (!get_f32("mask_embedding", N, 1, mask_emb_) ||
        !get_f32("mtp_fusion.gate", N, 1, mtp_gate_) ||
        !get_f32("mtp_fusion.enorm.weight", N, 1, mtp_enorm_) ||
        !get_f32("mtp_fusion.hnorm.weight", N, 1, mtp_hnorm_) ||
        !get_mat("mtp_fusion.eh_proj.weight", N, 2 * N, mtp_eh_proj_))
        return false;

    layers_.resize((size_t) shape_.layers);
    for (int i = 0; i < shape_.layers; ++i) {
        const std::string p = "layers." + std::to_string(i);
        LayerWeights& lw = layers_[(size_t) i];
        if (!get_f32(p + ".input_layernorm.weight", N, 1, lw.in_norm) ||
            !get_mat(p + ".self_attn.q_proj.weight", NH * HD * 2, N, lw.q_proj) ||
            !get_mat(p + ".self_attn.k_proj.weight", NKV * HD, N, lw.k_proj) ||
            !get_mat(p + ".self_attn.v_proj.weight", NKV * HD, N, lw.v_proj) ||
            !get_mat(p + ".self_attn.o_proj.weight", N, NH * HD, lw.o_proj) ||
            !get_f32(p + ".self_attn.q_norm.weight", HD, 1, lw.q_norm) ||
            !get_f32(p + ".self_attn.k_norm.weight", HD, 1, lw.k_norm) ||
            !get_f32(p + ".post_attention_layernorm.weight", N, 1, lw.post_norm) ||
            !get_mat(p + ".mlp.gate_proj.weight", I, N, lw.gate_proj) ||
            !get_mat(p + ".mlp.up_proj.weight", I, N, lw.up_proj) ||
            !get_mat(p + ".mlp.down_proj.weight", N, I, lw.down_proj))
            return false;
    }

    if (!get_f32("norm.weight", N, 1, final_norm_) ||
        !get_f32("hidden_correction.hidden_norm.weight", N, 1, hc_hnorm_) ||
        !get_f32("hidden_correction.embed_norm.weight", N, 1, hc_enorm_) ||
        !get_mat("hidden_correction.gate_proj.weight", HCI, 2 * N, hc_gate_proj_) ||
        !get_mat("hidden_correction.up_proj.weight", HCI, 2 * N, hc_up_proj_) ||
        !get_mat("hidden_correction.down_proj.weight", N, HCI, hc_down_proj_) ||
        !get_f32("hidden_correction.attention.block_sink", NH, 1, hc_blk_sink_) ||
        !get_f32("hidden_correction.attention.block_rel_bias", NH, kMaxBlockSlots, hc_blk_rel_bias_) ||
        !get_f32("hidden_correction.attention.block_gate_bias", NH, kMaxBlockSlots, hc_blk_gate_bias_) ||
        !get_mat("hidden_correction.attention.q_in.weight", NH * HD, 2 * N, hc_q_in_) ||
        !get_f32("hidden_correction.attention.q_norm.weight", HD, 1, hc_q_norm_) ||
        !get_mat("hidden_correction.attention.o_proj.weight", N, NH * HD, hc_o_proj_) ||
        !get_mat("hidden_correction.attention.k_blk_proj.weight", NKV * HD, 2 * N, hc_k_blk_proj_) ||
        !get_mat("hidden_correction.attention.v_blk_proj.weight", NKV * HD, 2 * N, hc_v_blk_proj_) ||
        !get_f32("hidden_correction.attention.k_blk_norm.weight", HD, 1, hc_k_blk_norm_) ||
        !get_bf16("hidden_correction.attention.block_gate.weight", NH, 2 * (int64_t) N, hc_blk_gate_w_))
        return false;

    if (hc_split_q8_) {
        auto bind_split = [&](const std::string& name, int rows, Mat& mh, Mat& me) -> bool {
            const Tensor* t = nullptr;
            if (!find_t(name, t)) return false;
            const uint64_t half_bytes = t->bytes / 2;
            mh = Mat{blob_ + t->off, rows, N, true};
            me = Mat{blob_ + t->off + half_bytes, rows, N, true};
            return true;
        };
        if (!bind_split("hidden_correction.gate_proj.weight", HCI, hc_gate_h_, hc_gate_e_) ||
            !bind_split("hidden_correction.up_proj.weight", HCI, hc_up_h_, hc_up_e_) ||
            !bind_split("hidden_correction.attention.q_in.weight", NH * HD, hc_q_h_, hc_q_e_) ||
            !bind_split("hidden_correction.attention.k_blk_proj.weight", NKV * HD, hc_k_blk_h_, hc_k_blk_e_) ||
            !bind_split("hidden_correction.attention.v_blk_proj.weight", NKV * HD, hc_v_blk_h_, hc_v_blk_e_))
            return false;
    }

    return true;
}

bool Dfly2Drafter::alloc_work(std::string& err) {
    const size_t B = (size_t) shape_.block_size;
    const size_t N = (size_t) shape_.hidden;
    const size_t I = (size_t) shape_.intermediate;
    const size_t NH = (size_t) shape_.n_head;
    const size_t NKV = (size_t) shape_.n_kv;
    const size_t HD = (size_t) shape_.head_dim;
    const size_t in_max = std::max({2 * N, I, NH * HD});

    strata::kernels::QsaShapes qs = strata::kernels::qsa_real_shapes();
    qs.n_head = shape_.n_head;
    qs.n_head_kv = shape_.n_kv;
    qs.head_dim = shape_.head_dim;
    qsa_cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, qs);
    const uint64_t qsa_scratch_per = strata::kernels::qsa_decode_attn_scratch_floats(qsa_cap_, qs);

    size_t total = 0;
    uint8_t* base = nullptr;
    auto take = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        const size_t off = total;
        total += (n * sizeof(T) + 255) & ~(size_t) 255;
        if (base != nullptr) *p = reinterpret_cast<T*>(base + off);
    };
    auto carve = [&]() {
        take(&h_, B * N);
        take(&xn_, B * N);
        take(&fused_, N);
        take(&anchor_emb_, N);
        take(&prev_emb_, N);
        take(&cat_, 2 * N);
        take(&qfull_, B * NH * 2 * HD);
        take(&qcur_, B * NH * HD);
        take(&qctx_, B * NH * HD);
        take(&kd_, B * NKV * HD);
        take(&vd_, B * NKV * HD);
        take(&o_ctx_, B * NH * HD);
        take(&m_ctx_, B * NH);
        take(&l_ctx_, B * NH);
        take(&attn_, B * NH * HD);
        take(&attn_gated_, B * NH * HD);
        take(&o_proj_out_, B * N);
        take(&gate_buf_, B * I);
        take(&up_buf_, B * I);
        take(&glu_buf_, B * I);
        take(&hc_delta_, N);
        take(&hc_attn_delta_, N);
        take(&hc_hn_buf_, B * N);
        take(&hc_en_buf_, N);
        take(&hc_gate_h_out_, B * (size_t) shape_.hc_intermediate);
        take(&hc_up_h_out_, B * (size_t) shape_.hc_intermediate);
        take(&hc_q_h_out_, B * NH * HD);
        take(&hc_k_h_out_, B * NKV * HD);
        take(&hc_v_h_out_, B * NKV * HD);
        take(&hc_blk_k_, (size_t) kMaxBlockSlots * NKV * HD);
        take(&hc_blk_v_, (size_t) kMaxBlockSlots * NKV * HD);
        take(&rope_dev_, B * (size_t) shape_.rotary_dim);
        take(&rope_inv_freq_dev_, (size_t) (shape_.rotary_dim / 2));
        take(&qsa_scratch_, B * (size_t) qsa_scratch_per);
        take(&bcast_ids_, B * (size_t) qsa_cap_);
        take(&bcast_steps_, B * (size_t) strata::kernels::kStepCount);
        take(&prev_hidden_buf_, N);
        take(&sel_buf_, (size_t) shape_.layers * (size_t) qsa_cap_);
        take(&step_buf_, (size_t) strata::kernels::kStepCount);
        take(&d_toks_, (size_t) kMaxBlockSlots);
        take(&d_probs_, (size_t) kMaxBlockSlots);
        take(&d_cand_, 1);
        take(&xqp_, B * in_max + 4096);
        take(&xdp_, B * (in_max / 32) + 64);
        take(&xq_head_, strata::kernels::native_q8_1_rows_bytes((int) N, 1) + 256);
    };

    carve();
    if (!strata::gpu::alloc_device(&slab_, total)) {
        err = "dfly2: work slab does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)";
        return false;
    }
    base = slab_;
    total = 0;
    carve();
    vram_ += total;

    if (!strata::gpu::alloc_host(&h_rope_, B * (size_t) shape_.rotary_dim * sizeof(float)) ||
        !strata::gpu::alloc_host(&h_toks_, (size_t) kMaxBlockSlots * sizeof(int32_t) + 64) ||
        !strata::gpu::alloc_host(&h_probs_, (size_t) kMaxBlockSlots * sizeof(float) + 64) ||
        !strata::gpu::alloc_host(&h_cand_, sizeof(strata::kernels::SampleCandidates))) {
        err = "dfly2: host staging allocation failed";
        return false;
    }
    std::memset(h_toks_, 0, (size_t) kMaxBlockSlots * sizeof(int32_t) + 64);
    std::memset(h_probs_, 0, (size_t) kMaxBlockSlots * sizeof(float) + 64);
    std::memset(h_cand_, 0, sizeof(strata::kernels::SampleCandidates));
    mapped_out_ = strata::gpu::device_pointer((void**) &m_toks_, h_toks_) &&
                  strata::gpu::device_pointer((void**) &m_probs_, h_probs_);
    if (!mapped_out_) {
        m_toks_ = nullptr;
        m_probs_ = nullptr;
    }
    const int half = shape_.rotary_dim / 2;
    rope_inv_freq_.resize((size_t) half);
    std::vector<float> inv_f32((size_t) half);
    for (int i = 0; i < half; ++i) {
        rope_inv_freq_[(size_t) i] = std::pow(shape_.rope_theta, -2.0 * (double) i / (double) shape_.rotary_dim);
        inv_f32[(size_t) i] = (float) rope_inv_freq_[(size_t) i];
    }
    if (!strata::gpu::copy(rope_inv_freq_dev_, inv_f32.data(), (size_t) half * sizeof(float))) {
        err = "dfly2: rope inverse frequency upload failed";
        return false;
    }
    return true;
}

uint64_t Dfly2Drafter::bind_bytes(size_t head_row_bytes, int64_t n_vocab, const std::string& vocab_file,
                                  int64_t hidden) const {
    const int64_t sub = DraftSubset::file_tokens(vocab_file);
    const int64_t rows = sub > 0 && sub < n_vocab ? sub : n_vocab;
    const int64_t h = hidden > 0 ? hidden : shape_.hidden;
    const int sk_mode = DraftHeadSketch::env_mode();
    const bool try_sketch = sk_mode != 0 && (sk_mode == 1 || rows >= DraftHeadSketch::kMinVocab);
    uint64_t bytes = (uint64_t) rows * sizeof(float);
    if (sub > 0 && sub < n_vocab && shared_.rows == nullptr) {
        bytes += (uint64_t) sub * sizeof(int32_t);
        // When DraftHeadSketch is active, candidate rows are gathered directly from the target LM head via `dvocab_`,
        // avoiding the full-precision DraftSubset weight copy (~170 MiB at 106K Q5_K) in VRAM.
        if (!try_sketch) bytes += (uint64_t) sub * head_row_bytes;
    }
    if (try_sketch) bytes += DraftHeadSketch::estimate_bytes(rows, (int) h, head_row_bytes);
    return bytes;
}

void Dfly2Drafter::setup_sketch(const NativeHead* head, bool from_full_vocab) {
    using namespace strata::kernels;
    const int sk_mode = DraftHeadSketch::env_mode();
    if (sk_mode == 0 || head == nullptr || !head->loaded()) return;
    if (sk_mode < 0 && n_dvocab_ < DraftHeadSketch::kMinVocab) return;

    const int N = shape_.hidden;
    const size_t rb = head->row_bytes();
    const int32_t* sub_ids = from_full_vocab ? dvocab_ : nullptr;
    std::string e;
    auto sk = std::make_shared<DraftHeadSketch>();
    if (!sk->build_from_device(head_type_, head_w_, rb, n_dvocab_, N, sub_ids, cs_, e)) {
        std::fprintf(stderr, "xestrata dfly2: draft sketch head skipped (%s)\n", e.empty() ? "build" : e.c_str());
        return;
    }

    const DraftHeadSketch::Exact exact_fn = [this, N](const uint8_t* r, int n, float* y, void* s) {
        native_mmvq(head_type_, r, xq_head_, y, N, n, 1, s);
    };
    const DraftHeadSketch::ExactIndexed exact_idx = [this, N](const uint8_t* w, const int32_t* cand,
                                                              const int32_t* vmap, int n, float* y, void* s) {
        return native_mmvq_indexed(head_type_, w, xq_head_, y, N, n, cand, vmap, s);
    };
    // When `from_full_vocab` is true, time native_mmvq over the first `n_dvocab_` contiguous rows of `head_w_`
    // to match the subset's exact shape without allocating a full-precision DraftSubset copy in VRAM.
    const auto full_greedy = [this, N](int32_t* out_id, float* out_p, void* s) {
        native_mmvq(head_type_, head_w_, xq_head_, logits_, N, (int) n_dvocab_, 1, s);
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sample_tokens(logits_, 1, (int) n_dvocab_, nullptr, 0, sp, out_id, s);
        row_top_prob(logits_, 1, (int) n_dvocab_, out_id, out_p, s);
        if (dvocab_ != nullptr) map_ids(out_id, dvocab_, 1, s);
    };
    if (strata::gpu::memset(hc_delta_, 0, (size_t) N * sizeof(float))) {
        quantize_q8_1(hc_delta_, xq_head_, N, 1, Q81Rule::Decode, cs_);
        if (sk->choose(hc_delta_, head_w_, exact_fn, full_greedy, dvocab_, d_toks_, d_probs_, cs_, "xestrata dfly2",
                       from_full_vocab, exact_idx)) {
            sketch_ = sk;
            head_is_full_vocab_ = from_full_vocab;
            vram_ += sk->bytes();
        }
    }
}

bool Dfly2Drafter::bind(const WeightTable& wt, const ModelGeometry& g, const NativeHead* head,
                        const std::string& vocab_file, std::string& err) {
    const OnDevice on_device(device_);
    if (!loaded()) {
        err = "dfly2: load before bind";
        return false;
    }
    if (head == nullptr || !head->loaded()) {
        err = "dfly2: requires loaded native LM head";
        return false;
    }
    if (g.n_embd != shape_.hidden || g.n_head != shape_.n_head || g.n_head_kv != shape_.n_kv ||
        g.head_dim != shape_.head_dim) {
        err = "dfly2: model geometry mismatch with target";
        return false;
    }
    for (int l : shape_.target_kv_layers) {
        if (l < 0 || l >= g.n_layers || !is_qsa_layer(g, l)) {
            err = "dfly2: target_kv_layer " + std::to_string(l) + " is not a QSA layer of target model";
            return false;
        }
    }

    const WeightTable* wtp = &wt;
    const ModelGeometry* gp = &g;
    embed_ = [wtp, gp](const int32_t* tok, int n, float* out, void* s, std::string& e) {
        return ::strata::core::embed_rows(*wtp, *gp, tok, 0, n, out, s, e);
    };
    if (head->iqr_weight() != nullptr) {
        const auto* iq_w = head->iqr_weight();
        native_head_ = head;
        head_w_ = nullptr;
        dvocab_ = nullptr;
        head_type_ = -1;
        head_is_full_vocab_ = false;
        n_dvocab_ = iq_w->rows;
        raw_head_logits_ = [head](const float* x, float* logits, void* s) {
            std::string head_err;
            if (!head->run(x, logits, s, head_err)) {
                throw std::runtime_error(head_err.empty() ? "dfly2: IQR head projection failed" : head_err);
            }
        };
        if (logits_ == nullptr) {
            if (!strata::gpu::alloc_device(&logits_, (size_t) iq_w->rows * sizeof(float))) {
                err = "dfly2: failed to allocate single-slot logits";
                return false;
            }
            vram_ += (uint64_t) iq_w->rows * sizeof(float);
        }
        const int sk_mode = DraftHeadSketch::env_mode();
        if (sk_mode != 0 && iq_w->form.kind == strata::kernels::iqr::Kind::SignedI8) {
            bool has_sub = false;
            if (!vocab_file.empty() && DraftSubset::file_tokens(vocab_file) > 0) {
                auto sub = std::make_unique<DraftSubset>();
                if (sub->load_ids(vocab_file, iq_w->rows, "xestrata dfly2", err) && sub->size() > 0 &&
                    sub->size() <= iq_w->rows) {
                    dvocab_ = sub->ids_device();
                    n_dvocab_ = sub->size();
                    vram_ += sub->bytes();
                    subset_ = std::move(sub);
                    has_sub = true;
                } else {
                    err.clear();
                }
            }
            if (sk_mode == 1 || n_dvocab_ >= DraftHeadSketch::kMinVocab) {
                std::string sk_err;
                auto sk = std::make_shared<DraftHeadSketch>();
                const int32_t* sub_host = has_sub ? subset_->ids().data() : nullptr;
                if (sk->build_from_iqr(*iq_w, sub_host, n_dvocab_, cs_, sk_err)) {
                    using namespace strata::kernels;
                    const DraftHeadSketch::Exact exact_fn{};
                    const DraftHeadSketch::ExactIndexed exact_idx = [this, iq_w](const uint8_t*, const int32_t* cand,
                                                                                 const int32_t* vmap, int n, float* y,
                                                                                 void* s) {
                        iqr::logits_i8_indexed(*iq_w, hc_delta_, cand, vmap, n, y, s);
                        return true;
                    };
                    const auto full_greedy = [this, iq_w](int32_t* out_id, float* out_p, void* s) {
                        raw_head_logits_(hc_delta_, logits_, s);
                        SamplerParams sp;
                        sp.greedy = true;
                        sp.temperature = 0.0f;
                        sample_tokens(logits_, 1, iq_w->rows, nullptr, 0, sp, out_id, s);
                        row_top_prob(logits_, 1, iq_w->rows, out_id, out_p, s);
                    };
                    if (strata::gpu::memset(hc_delta_, 0, (size_t) shape_.hidden * sizeof(float)) &&
                        sk->choose(hc_delta_, nullptr, exact_fn, full_greedy, dvocab_, d_toks_, d_probs_, cs_,
                                   "xestrata dfly2", has_sub, exact_idx)) {
                        sketch_ = sk;
                        head_is_full_vocab_ = has_sub;
                        vram_ += sk->bytes();
                    }
                } else {
                    std::fprintf(stderr, "xestrata dfly2: IQR draft sketch head skipped (%s)\n",
                                 sk_err.empty() ? "build" : sk_err.c_str());
                }
            }
            if (!sketch_ && has_sub) {
                vram_ -= subset_->bytes();
                subset_.reset();
                dvocab_ = nullptr;
                n_dvocab_ = iq_w->rows;
            }
        }
        bound_ = true;
        std::fprintf(stderr, "xestrata dfly2: bound %lld-token IQR head%s, total %.1f MiB VRAM\n",
                     (long long) n_dvocab_, sketch_ ? (head_is_full_vocab_ ? " (sketch, direct gather)" : " (sketch)") : "",
                     (double) vram_ / 1048576.0);
        return true;
    }
    raw_head_logits_ = nullptr;
    native_head_ = head;
    head_type_ = head->type();
    head_is_full_vocab_ = false;
    const int64_t row_bytes = (int64_t) head->row_bytes();
    const int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;

    const int sk_mode = DraftHeadSketch::env_mode();
    if (shared_.rows != nullptr && shared_.n > 0) {
        head_w_ = shared_.rows;
        dvocab_ = shared_.vocab_dev;
        n_dvocab_ = shared_.n;
        head_type_ = shared_.type;
        dhead_shared_ = true;
    } else if (!vocab_file.empty() && DraftSubset::file_tokens(vocab_file) > 0) {
        const int64_t file_sub = DraftSubset::file_tokens(vocab_file);
        const bool try_direct_sketch =
            sk_mode != 0 && (sk_mode == 1 || file_sub >= DraftHeadSketch::kMinVocab);
        if (try_direct_sketch) {
            auto sub = std::make_unique<DraftSubset>();
            if (!sub->load_ids(vocab_file, head_rows, "xestrata dfly2", err)) return false;
            if (sub->size() > 0 && sub->size() <= head_rows) {
                head_w_ = static_cast<const uint8_t*>(head->weights());
                dvocab_ = sub->ids_device();
                n_dvocab_ = sub->size();
                vram_ += sub->bytes();
                subset_ = std::move(sub);
                if (logits_ == nullptr && !strata::gpu::alloc_device(&logits_, (size_t) n_dvocab_ * sizeof(float))) {
                    err = "dfly2: failed to allocate single-slot logits";
                    return false;
                }
                vram_ += (uint64_t) n_dvocab_ * sizeof(float);
                setup_sketch(head, /*from_full_vocab=*/true);
                if (sketch_) {
                    bound_ = true;
                    std::fprintf(stderr, "xestrata dfly2: bound %lld-token head (sketch, direct gather), total %.1f MiB VRAM\n",
                                 (long long) n_dvocab_, (double) vram_ / 1048576.0);
                    return true;
                }
                // Sketch not chosen on this device: fall back to materializing contiguous subset rows (or full head).
                vram_ -= subset_->bytes();
                subset_.reset();
                dvocab_ = nullptr;
            }
        }
        auto sub = std::make_unique<DraftSubset>();
        if (sub->load(vocab_file, head_rows, head->weights(), head->row_bytes(), cs_, "xestrata dfly2", err) &&
            sub->size() > 0) {
            head_w_ = sub->rows();
            dvocab_ = sub->ids_device();
            n_dvocab_ = sub->size();
            vram_ += sub->bytes();
            subset_ = std::move(sub);
        } else {
            err.clear();
            head_w_ = static_cast<const uint8_t*>(head->weights());
            dvocab_ = nullptr;
            n_dvocab_ = head_rows;
        }
    } else {
        head_w_ = static_cast<const uint8_t*>(head->weights());
        dvocab_ = nullptr;
        n_dvocab_ = head_rows;
    }

    if (logits_ == nullptr) {
        if (!strata::gpu::alloc_device(&logits_, (size_t) n_dvocab_ * sizeof(float))) {
            err = "dfly2: failed to allocate single-slot logits";
            return false;
        }
        vram_ += (uint64_t) n_dvocab_ * sizeof(float);
    }

    if (!sketch_) setup_sketch(head, /*from_full_vocab=*/false);
    bound_ = true;
    std::fprintf(stderr, "xestrata dfly2: bound %lld-token head%s, total %.1f MiB VRAM\n", (long long) n_dvocab_,
                 sketch_ ? " (sketch)" : (dhead_shared_ ? " (shared)" : ""), (double) vram_ / 1048576.0);
    return true;
}

bool Dfly2Drafter::bind_raw(EmbedFn embed, HeadLogitsFn head_logits, int64_t vocab_rows, std::string& err) {
    const OnDevice on_device(device_);
    if (!loaded()) {
        err = "dfly2: load before bind_raw";
        return false;
    }
    if (!embed || !head_logits || vocab_rows <= 0) {
        err = "dfly2: invalid bind_raw callbacks";
        return false;
    }
    embed_ = std::move(embed);
    raw_head_logits_ = std::move(head_logits);
    native_head_ = nullptr;
    head_w_ = nullptr;
    dvocab_ = nullptr;
    n_dvocab_ = vocab_rows;
    if (logits_ == nullptr && !strata::gpu::alloc_device(&logits_, (size_t) n_dvocab_ * sizeof(float))) {
        err = "dfly2: failed to allocate single-slot logits";
        return false;
    }
    vram_ += (uint64_t) n_dvocab_ * sizeof(float);
    bound_ = true;
    return true;
}

void Dfly2Drafter::project_single(const Mat& m, const float* x, float* y, int rows) const {
    if (m.is_q8) {
        strata::kernels::df2_quant_rows(x, m.cols, rows, xqp_, xdp_, cs_);
        const strata::kernels::Df2Mat dm{m.ptr, y, m.rows, false};
        strata::kernels::df2_gemm(&dm, 1, xqp_, xdp_, m.cols, rows, cs_);
    } else {
        const auto* w = static_cast<const uint16_t*>(m.ptr);
        if (rows == 1) {
            strata::kernels::bf16_gemv_fp32_mmvf(x, w, y, m.cols, m.rows, cs_);
        } else {
            strata::kernels::bf16_gemv_fp32_mmvf_multi(x, m.cols, w, y, m.rows, m.cols, m.rows, rows, cs_);
        }
    }
}

void Dfly2Drafter::project_multi(const Mat* mats, float* const* ys, int n_mats, const float* x, int rows,
                                 bool x_quantized) const {
    if (n_mats <= 0) return;
    if (mats[0].is_q8) {
        if (!x_quantized) strata::kernels::df2_quant_rows(x, mats[0].cols, rows, xqp_, xdp_, cs_);
        strata::kernels::Df2Mat dm[5];
        for (int i = 0; i < n_mats; ++i) dm[i] = {mats[i].ptr, ys[i], mats[i].rows, false};
        strata::kernels::df2_gemm(dm, n_mats, xqp_, xdp_, mats[0].cols, rows, cs_);
    } else {
        for (int i = 0; i < n_mats; ++i) {
            const auto* w = static_cast<const uint16_t*>(mats[i].ptr);
            if (rows == 1) {
                strata::kernels::bf16_gemv_fp32_mmvf(x, w, ys[i], mats[i].cols, mats[i].rows, cs_);
            } else {
                strata::kernels::bf16_gemv_fp32_mmvf_multi(x, mats[i].cols, w, ys[i], mats[i].rows,
                                                           mats[i].cols, mats[i].rows, rows, cs_);
            }
        }
    }
}

void Dfly2Drafter::pick_slot_token(const float* h_corr, int32_t* d_tok_out, float* d_prob_out, bool xq_ready,
                                   int32_t* m_tok_out, float* m_prob_out) const {
    using namespace strata::kernels;
    const int N = shape_.hidden;
    if (sketch_ && native_head_ != nullptr && native_head_->iqr_weight() != nullptr) {
        const auto* iq_w = native_head_->iqr_weight();
        const DraftHeadSketch::Exact exact_fn{};
        const DraftHeadSketch::ExactIndexed exact_idx = [iq_w, h_corr](const uint8_t*, const int32_t* cand,
                                                                       const int32_t* vmap, int n, float* y, void* s) {
            iqr::logits_i8_indexed(*iq_w, h_corr, cand, vmap, n, y, s);
            return true;
        };
        sketch_->greedy_pick(h_corr, nullptr, exact_fn, dvocab_, d_tok_out, d_prob_out, cs_, false,
                             head_is_full_vocab_, exact_idx, m_tok_out, m_prob_out);
        return;
    }
    if (raw_head_logits_) {
        raw_head_logits_(h_corr, logits_, cs_);
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sample_tokens(logits_, 1, (int) n_dvocab_, nullptr, 0, sp, d_tok_out, cs_);
        row_top_prob(logits_, 1, (int) n_dvocab_, d_tok_out, d_prob_out, cs_);
        return;
    }
    if (!xq_ready) quantize_q8_1(h_corr, xq_head_, N, 1, Q81Rule::Decode, cs_);
    if (sketch_) {
        const DraftHeadSketch::Exact exact_fn = [this, N](const uint8_t* r, int n, float* y, void* s) {
            native_mmvq(head_type_, r, xq_head_, y, N, n, 1, s);
        };
        const DraftHeadSketch::ExactIndexed exact_idx = [this, N](const uint8_t* w, const int32_t* cand,
                                                                  const int32_t* vmap, int n, float* y, void* s) {
            return native_mmvq_indexed(head_type_, w, xq_head_, y, N, n, cand, vmap, s);
        };
        sketch_->greedy_pick(h_corr, head_w_, exact_fn, dvocab_, d_tok_out, d_prob_out, cs_, false,
                             head_is_full_vocab_, exact_idx, m_tok_out, m_prob_out);
    } else {
        native_mmvq(head_type_, head_w_, xq_head_, logits_, N, (int) n_dvocab_, 1, cs_);
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sample_tokens(logits_, 1, (int) n_dvocab_, nullptr, 0, sp, d_tok_out, cs_);
        row_top_prob(logits_, 1, (int) n_dvocab_, d_tok_out, d_prob_out, cs_);
        if (dvocab_ != nullptr) map_ids(d_tok_out, dvocab_, 1, cs_);
    }
}

bool Dfly2Drafter::sample_slot_token(const float* h_corr, int slot, uint64_t base_pos, bool xq_ready, int32_t& out_tok,
                                     float& out_prob, strata::spec::DraftDist& out_dist, std::string& err) {
    using namespace strata::kernels;
    const int N = shape_.hidden;
    SamplerParams sp = draft_sp_;
    sp.counter = base_pos + (uint64_t) (slot - 1);
    sp.logit_bias = nullptr;
    sp.allowed = nullptr;
    sp.penalty_last_n = 0;
    if (!strata::gpu::memset_async(d_cand_->ids, 0, SampleCandidates::kMaxCand * sizeof(int32_t), cs_)) {
        err = "dfly2: candidate id clear failed";
        return false;
    }
    if (sketch_ && native_head_ != nullptr && native_head_->iqr_weight() != nullptr) {
        const auto* iq_w = native_head_->iqr_weight();
        const DraftHeadSketch::Exact exact_fn{};
        const DraftHeadSketch::ExactIndexed exact_idx = [iq_w, h_corr](const uint8_t*, const int32_t* cand,
                                                                       const int32_t* vmap, int n, float* y, void* s) {
            iqr::logits_i8_indexed(*iq_w, h_corr, cand, vmap, n, y, s);
            return true;
        };
        sketch_->score_candidates(h_corr, nullptr, exact_fn, dvocab_, cs_, head_is_full_vocab_, exact_idx);
        sample_candidates(sketch_->cand_logits(), 1, sketch_->num_candidates(), nullptr, 0, sp, d_cand_, nullptr, cs_);
        map_ids(d_cand_->ids, sketch_->cand_indices(), SampleCandidates::kMaxCand, cs_);
        if (dvocab_ != nullptr) map_ids(d_cand_->ids, dvocab_, SampleCandidates::kMaxCand, cs_);
    } else if (raw_head_logits_) {
        raw_head_logits_(h_corr, logits_, cs_);
        sample_candidates(logits_, 1, (int) n_dvocab_, nullptr, 0, sp, d_cand_, nullptr, cs_);
    } else {
        if (!xq_ready) quantize_q8_1(h_corr, xq_head_, N, 1, Q81Rule::Decode, cs_);
        if (sketch_) {
            const DraftHeadSketch::Exact exact_fn = [this, N](const uint8_t* r, int n, float* y, void* s) {
                native_mmvq(head_type_, r, xq_head_, y, N, n, 1, s);
            };
            const DraftHeadSketch::ExactIndexed exact_idx = [this, N](const uint8_t* w, const int32_t* cand,
                                                                      const int32_t* vmap, int n, float* y, void* s) {
                return native_mmvq_indexed(head_type_, w, xq_head_, y, N, n, cand, vmap, s);
            };
            sketch_->score_candidates(h_corr, head_w_, exact_fn, dvocab_, cs_, head_is_full_vocab_, exact_idx);
            sample_candidates(sketch_->cand_logits(), 1, sketch_->num_candidates(), nullptr, 0, sp, d_cand_, nullptr,
                              cs_);
            map_ids(d_cand_->ids, sketch_->cand_indices(), SampleCandidates::kMaxCand, cs_);
            if (dvocab_ != nullptr) map_ids(d_cand_->ids, dvocab_, SampleCandidates::kMaxCand, cs_);
        } else {
            native_mmvq(head_type_, head_w_, xq_head_, logits_, N, (int) n_dvocab_, 1, cs_);
            sample_candidates(logits_, 1, (int) n_dvocab_, nullptr, 0, sp, d_cand_, nullptr, cs_);
            if (dvocab_ != nullptr) map_ids(d_cand_->ids, dvocab_, SampleCandidates::kMaxCand, cs_);
        }
    }
    if (!strata::gpu::copy_async(h_cand_, d_cand_, sizeof(SampleCandidates), cs_) || !strata::gpu::stream_sync(cs_)) {
        err = "dfly2: sampled candidate readback failed";
        return false;
    }
    const int cnt = std::clamp((int) h_cand_->count, 0, SampleCandidates::kMaxCand);
    const uint64_t verify_pos = base_pos + (uint64_t) (slot - 1);
    float picked_p = 1.0f;
    if (strata::spec::draft_dist_sample_chain(h_cand_->ids, h_cand_->val, cnt, shape_.vocab, sp.seed, base_pos,
                                              verify_pos, slot, &out_dist, &picked_p)) {
        out_tok = out_dist.x;
        out_prob = (float) *std::max_element(out_dist.q, out_dist.q + out_dist.count);
    } else {
        out_dist = strata::spec::DraftDist{};
        out_dist.status = -1;
        out_tok = cnt > 0 && h_cand_->ids[0] >= 0 ? h_cand_->ids[0] : 0;
        out_prob = 0.0f;
    }
    return true;
}

bool Dfly2Drafter::record_backbone(const QsaState* const* states, const ModelGeometry& g, const float* prev_hidden,
                                   const int32_t* const* sel_ids, const int32_t* step, bool do_resolve,
                                   std::string& err) {
    using namespace strata::kernels;
    const int B = shape_.block_size;
    const int N = shape_.hidden;
    const int I = shape_.intermediate;
    const int NH = shape_.n_head;
    const int NKV = shape_.n_kv;
    const int HD = shape_.head_dim;
    const int RD = shape_.rotary_dim;
    const float eps = shape_.rms_norm_eps;
    const float scale = 1.0f / std::sqrt((float) HD);
    const QsaShapes qs = make_qsa_shapes(g);

    // 1. Embed anchor + Q4MTPFusion -> initialize block hidden h_[0..B-1]
    if (!embed_(d_toks_, 1, anchor_emb_, cs_, err)) return false;
    const bool q8_eh = mtp_eh_proj_.is_q8;
    dfly2_dual_rms_quant(anchor_emb_, mtp_enorm_, prev_hidden, mtp_hnorm_, cat_,
                         q8_eh ? xqp_ : nullptr, q8_eh ? xdp_ : nullptr, N, eps, cs_);
    if (q8_eh) {
        const Df2Mat dm{mtp_eh_proj_.ptr, fused_, mtp_eh_proj_.rows, false};
        df2_gemm(&dm, 1, xqp_, xdp_, mtp_eh_proj_.cols, 1, cs_);
    } else {
        project_single(mtp_eh_proj_, cat_, fused_, 1);
    }
    // Fused block initialization + layer-0 RMSNorm + optional planar Q8_0 quantization
    {
        const LayerWeights& lw0 = layers_[0];
        const bool q8_0 = lw0.q_proj.is_q8;
        dfly2_init_block_rms_quant(anchor_emb_, fused_, mtp_gate_, mask_emb_, lw0.in_norm, h_,
                                   q8_0 ? nullptr : xn_, q8_0 ? xqp_ : nullptr, q8_0 ? xdp_ : nullptr,
                                   B, N, eps, cs_);
    }
    for (int li = 0; li < shape_.layers; ++li) {
        const LayerWeights& lw = layers_[(size_t) li];
        const QsaState& st = *states[li];
        const int32_t* sel = sel_ids[li];
        if (sel == nullptr) {
            err = "dfly2: null sel_ids for layer " + std::to_string(li);
            return false;
        }

        const bool q8_in = lw.q_proj.is_q8;
        const Mat qkv_m[3] = {lw.q_proj, lw.k_proj, lw.v_proj};
        float* qkv_y[3] = {qfull_, kd_, vd_};
        project_multi(qkv_m, qkv_y, 3, xn_, B, q8_in);

        // Fused Q extraction from interleaved [q | gate] + Q/K per-head RMSNorm + partial RoPE
        dfly2_qk_norm_rope_split(qfull_, 2 * HD, lw.q_norm, qcur_, kd_, lw.k_norm, kd_, rope_dev_, B, NH, NKV, HD, RD,
                                 eps, cs_);

        dfly2_broadcast_qsa_sel(sel, step, bcast_ids_, bcast_steps_, qsa_cap_, B, cs_);
        if (do_resolve) qsa_kv_resolve(st, g, sel, step, 1, qsa_cap_, cs_);

        const float* q_for_ctx = qcur_;
        if (st.kv_i4r != 0 || st.kv_rot) {
            if (!strata::gpu::copy_async(qctx_, qcur_, (size_t) B * (size_t) NH * (size_t) HD * sizeof(float), cs_)) {
                err = "dfly2: qctx copy failed";
                return false;
            }
            if (st.kv_i4r != 0) fwht_i4r(qctx_, (int64_t) B * NH, HD, false, cs_);
            else fwht256_inplace_cuda(qctx_, (int64_t) B * NH, cs_);
            q_for_ctx = qctx_;
        }
        const QsaAttnPools pools = qsa_attn_pools(st);
        qsa_decode_attn_partial_batch(q_for_ctx, pools, bcast_ids_, bcast_steps_, qsa_cap_, qs,
                                      qsa_scratch_, o_ctx_, m_ctx_, l_ctx_, B, cs_);
        if (st.kv_i4r != 0) fwht_i4r(o_ctx_, (int64_t) B * NH, HD, true, cs_);
        else if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(o_ctx_, (int64_t) B * NH, cs_);

        // Fused intra-block attention + online-softmax merge with context + sigmoid output gate + planar Q8_0 quant
        const bool q8_o = lw.o_proj.is_q8;
        dfly2_block_attn_merge_gate_quant(qcur_, kd_, vd_, o_ctx_, m_ctx_, l_ctx_, qfull_,
                                          q8_o ? nullptr : attn_gated_, q8_o ? xqp_ : nullptr, q8_o ? xdp_ : nullptr,
                                          B, NH, NKV, HD, scale, cs_);
        if (q8_o) {
            const Df2Mat dm{lw.o_proj.ptr, o_proj_out_, lw.o_proj.rows, false};
            df2_gemm(&dm, 1, xqp_, xdp_, lw.o_proj.cols, B, cs_);
        } else {
            project_single(lw.o_proj, attn_gated_, o_proj_out_, B);
        }

        // Fused residual add + post-attention RMSNorm + planar Q8_0 quant
        const bool q8_mlp = lw.gate_proj.is_q8;
        dfly2_add_rms_quant(h_, o_proj_out_, lw.post_norm, q8_mlp ? nullptr : xn_,
                            q8_mlp ? xqp_ : nullptr, q8_mlp ? xdp_ : nullptr, B, N, eps, cs_);
        const Mat gu_m[2] = {lw.gate_proj, lw.up_proj};
        float* gu_y[2] = {gate_buf_, up_buf_};
        project_multi(gu_m, gu_y, 2, xn_, B, q8_mlp);

        if (lw.down_proj.is_q8) {
            df2_swiglu_quant(gate_buf_, up_buf_, B, I, xqp_, xdp_, cs_);
            const Df2Mat dm{lw.down_proj.ptr, o_proj_out_, lw.down_proj.rows, false};
            df2_gemm(&dm, 1, xqp_, xdp_, lw.down_proj.cols, B, cs_);
        } else {
            dfly2_swiglu(gate_buf_, up_buf_, glu_buf_, (int64_t) B * I, cs_);
            project_single(lw.down_proj, glu_buf_, o_proj_out_, B);
        }

        // Fused residual add + next layer's in_norm (or final_norm_ after the last layer)
        if (li + 1 < shape_.layers) {
            const LayerWeights& lwn = layers_[(size_t) li + 1];
            const bool q8_next = lwn.q_proj.is_q8;
            dfly2_add_rms_quant(h_, o_proj_out_, lwn.in_norm, q8_next ? nullptr : xn_,
                                q8_next ? xqp_ : nullptr, q8_next ? xdp_ : nullptr, B, N, eps, cs_);
        } else {
            dfly2_add_rms_quant(h_, o_proj_out_, final_norm_, h_, nullptr, nullptr, B, N, eps, cs_);
        }
    }

    // 3. Precompute hidden-half HC projections for all B slots once per round (when Q8_0 weights are split),
    //    eliminating half the per-slot HC weight reads and skipping slot 0's separate kv0 GEMM (slot 0 and slot 1
    //    share `anchor_emb_` as their embed-half input).
    if (hc_split_q8_) {
        df2_rms_quant(h_, hc_hnorm_, hc_hn_buf_, B, N, eps, xqp_, xdp_, cs_);
        const Mat hc_h_m[5] = {hc_gate_h_, hc_up_h_, hc_q_h_, hc_k_blk_h_, hc_v_blk_h_};
        float* hc_h_y[5] = {hc_gate_h_out_, hc_up_h_out_, hc_q_h_out_, hc_k_h_out_, hc_v_h_out_};
        project_multi(hc_h_m, hc_h_y, 5, hc_hn_buf_, B, true);
    } else {
        const bool q8_kv0 = hc_k_blk_proj_.is_q8;
        dfly2_dual_rms_quant(h_, hc_hnorm_, anchor_emb_, hc_enorm_, cat_,
                             q8_kv0 ? xqp_ : nullptr, q8_kv0 ? xdp_ : nullptr, N, eps, cs_);
        const Mat kv0_m[2] = {hc_k_blk_proj_, hc_v_blk_proj_};
        float* kv0_y[2] = {hc_blk_k_, hc_blk_v_};
        project_multi(kv0_m, kv0_y, 2, cat_, 1, q8_kv0);
        dfly2_head_norm_rope(hc_blk_k_, hc_k_blk_norm_, rope_dev_, hc_blk_k_, 1, NKV, HD, RD, eps, cs_);
    }
    return true;
}

bool Dfly2Drafter::record_slot(int slot, const QsaState& st_last, const ModelGeometry& g, const int32_t* sel_last,
                               const int32_t* step, float* out_corr_hidden_host, bool write_mapped, std::string& err,
                               bool do_pick) {
    using namespace strata::kernels;
    const int N = shape_.hidden;
    const int NH = shape_.n_head;
    const int NKV = shape_.n_kv;
    const int HD = shape_.head_dim;
    const int RD = shape_.rotary_dim;
    const float eps = shape_.rms_norm_eps;
    const float scale = 1.0f / std::sqrt((float) HD);
    const QsaShapes qs = make_qsa_shapes(g);
    const QsaAttnPools pools_last = qsa_attn_pools(st_last);

    const float* h_k = h_ + (size_t) slot * (size_t) N;
    const float* e_prev = anchor_emb_;
    if (slot >= 2) {
        if (!embed_(d_toks_ + (slot - 1), 1, prev_emb_, cs_, err)) return false;
        e_prev = prev_emb_;
    }

    float* kb_slot = hc_blk_k_ + (size_t) slot * (size_t) (NKV * HD);
    float* vb_slot = hc_blk_v_ + (size_t) slot * (size_t) (NKV * HD);
    const float* gate_cat_lo = cat_;
    const float* gate_cat_hi = nullptr;

    if (hc_split_q8_) {
        const int HCI = shape_.hc_intermediate;
        const int q_dim = NH * HD;
        const int kv_dim = NKV * HD;
        df2_rms_quant(e_prev, hc_enorm_, hc_en_buf_, 1, N, eps, xqp_, xdp_, cs_);
        const Mat hc_e_m[5] = {hc_gate_e_, hc_up_e_, hc_q_e_, hc_k_blk_e_, hc_v_blk_e_};
        float* hc_e_y[5] = {gate_buf_, up_buf_, qcur_, kb_slot, vb_slot};
        project_multi(hc_e_m, hc_e_y, 5, hc_en_buf_, 1, true);

        const bool q8_down = hc_down_proj_.is_q8;
        dfly2_hc_combine_slot(hc_gate_h_out_ + (size_t) slot * (size_t) HCI,
                              hc_up_h_out_ + (size_t) slot * (size_t) HCI,
                              hc_q_h_out_ + (size_t) slot * (size_t) q_dim,
                              hc_k_h_out_ + (size_t) slot * (size_t) kv_dim,
                              hc_v_h_out_ + (size_t) slot * (size_t) kv_dim,
                              gate_buf_, up_buf_, qcur_, kb_slot, vb_slot,
                              slot == 1 ? hc_k_h_out_ : nullptr,
                              slot == 1 ? hc_v_h_out_ : nullptr,
                              slot == 1 ? hc_blk_k_ : nullptr,
                              slot == 1 ? hc_blk_v_ : nullptr,
                              q8_down ? nullptr : glu_buf_,
                              q8_down ? xqp_ : nullptr,
                              q8_down ? xdp_ : nullptr,
                              HCI, q_dim, kv_dim, cs_);
        if (slot == 1) {
            dfly2_head_norm_rope(hc_blk_k_, hc_k_blk_norm_, rope_dev_, hc_blk_k_, 1, NKV, HD, RD, eps, cs_);
        }
        if (q8_down) {
            const Df2Mat dm{hc_down_proj_.ptr, hc_delta_, hc_down_proj_.rows, false};
            df2_gemm(&dm, 1, xqp_, xdp_, hc_down_proj_.cols, 1, cs_);
        } else {
            project_single(hc_down_proj_, glu_buf_, hc_delta_, 1);
        }
        gate_cat_lo = hc_hn_buf_ + (size_t) slot * (size_t) N;
        gate_cat_hi = hc_en_buf_;
    } else {
        const bool q8_hc = hc_gate_proj_.is_q8;
        dfly2_dual_rms_quant(h_k, hc_hnorm_, e_prev, hc_enorm_, cat_,
                             q8_hc ? xqp_ : nullptr, q8_hc ? xdp_ : nullptr, N, eps, cs_);
        const Mat hc_all_m[5] = {hc_gate_proj_, hc_up_proj_, hc_q_in_, hc_k_blk_proj_, hc_v_blk_proj_};
        float* hc_all_y[5] = {gate_buf_, up_buf_, qcur_, kb_slot, vb_slot};
        project_multi(hc_all_m, hc_all_y, 5, cat_, 1, q8_hc);

        if (hc_down_proj_.is_q8) {
            df2_swiglu_quant(gate_buf_, up_buf_, 1, shape_.hc_intermediate, xqp_, xdp_, cs_);
            const Df2Mat dm{hc_down_proj_.ptr, hc_delta_, hc_down_proj_.rows, false};
            df2_gemm(&dm, 1, xqp_, xdp_, hc_down_proj_.cols, 1, cs_);
        } else {
            dfly2_swiglu(gate_buf_, up_buf_, glu_buf_, shape_.hc_intermediate, cs_);
            project_single(hc_down_proj_, glu_buf_, hc_delta_, 1);
        }
    }

    const float* rope_slot = rope_dev_ + (size_t) slot * (size_t) RD;
    dfly2_qk_norm_rope_split(qcur_, HD, hc_q_norm_, qcur_, kb_slot, hc_k_blk_norm_, kb_slot, rope_slot, 1, NH, NKV, HD,
                             RD, eps, cs_);

    const float* q_for_ctx = qcur_;
    if (st_last.kv_i4r != 0 || st_last.kv_rot) {
        if (!strata::gpu::copy_async(qctx_, qcur_, (size_t) NH * (size_t) HD * sizeof(float), cs_)) {
            err = "dfly2: hc qctx copy failed";
            return false;
        }
        if (st_last.kv_i4r != 0) fwht_i4r(qctx_, NH, HD, false, cs_);
        else fwht256_inplace_cuda(qctx_, NH, cs_);
        q_for_ctx = qctx_;
    }
    qsa_decode_attn_step(q_for_ctx, pools_last, sel_last, step, qsa_cap_, qs, qsa_scratch_, attn_, cs_);
    if (st_last.kv_i4r != 0) fwht_i4r(attn_, NH, HD, true, cs_);
    else if (st_last.kv_rot || st_last.kv_hybrid) fwht256_inplace_cuda(attn_, NH, cs_);

    const bool q8_hc_o = hc_o_proj_.is_q8;
    dfly2_attentive_block_gated_quant(qcur_, hc_blk_k_, hc_blk_v_, hc_blk_rel_bias_, hc_blk_sink_,
                                      gate_cat_lo, hc_blk_gate_w_, 2 * N, hc_blk_gate_bias_, attn_,
                                      q8_hc_o ? nullptr : attn_, q8_hc_o ? xqp_ : nullptr, q8_hc_o ? xdp_ : nullptr,
                                      slot, NH, NKV, HD, kMaxBlockSlots, scale, cs_, gate_cat_hi);
    if (q8_hc_o) {
        const Df2Mat dm{hc_o_proj_.ptr, hc_attn_delta_, hc_o_proj_.rows, false};
        df2_gemm(&dm, 1, xqp_, xdp_, hc_o_proj_.cols, 1, cs_);
    } else {
        project_single(hc_o_proj_, attn_, hc_attn_delta_, 1);
    }

    const bool fuse_q8_1 = !raw_head_logits_;
    dfly2_add3_q8_1(hc_delta_, hc_attn_delta_, h_k, fuse_q8_1 ? xq_head_ : nullptr, N, cs_);

    if (out_corr_hidden_host != nullptr) {
        if (!strata::gpu::copy_async(out_corr_hidden_host + (size_t) (slot - 1) * (size_t) N, hc_delta_,
                                     (size_t) N * sizeof(float), cs_)) {
            err = "dfly2: corrected hidden readback failed";
            return false;
        }
    }

    if (do_pick) {
        pick_slot_token(hc_delta_, d_toks_ + slot, d_probs_ + slot, fuse_q8_1,
                        write_mapped ? (m_toks_ + slot) : nullptr,
                        write_mapped ? (m_probs_ + slot) : nullptr);
    }
    return true;
}

bool Dfly2Drafter::ensure_graphs(const QsaState* const* states, const ModelGeometry& g, std::string& err) {
    if (shape_.layers <= 0 || shape_.layers > 8) {
        err = "dfly2: invalid layer count for graph capture";
        return false;
    }
    GraphKey key;
    key.layers = shape_.layers;
    for (int li = 0; li < shape_.layers; ++li) {
        const QsaState& st = *states[li];
        const auto pools = qsa_attn_pools(st);
        key.k_ptr[li] = pools.k_pool ? static_cast<const void*>(pools.k_pool)
                      : pools.k_q    ? static_cast<const void*>(pools.k_q)
                      : pools.k_q4   ? static_cast<const void*>(pools.k_q4)
                                     : static_cast<const void*>(pools.k_i4r);
        key.v_ptr[li] = pools.v_pool ? static_cast<const void*>(pools.v_pool)
                      : pools.v_q    ? static_cast<const void*>(pools.v_q)
                      : pools.v_q4   ? static_cast<const void*>(pools.v_q4)
                                     : static_cast<const void*>(pools.v_i4r);
        key.pt_ptr[li] = pools.page_table;
        key.kv_i4r[li] = st.kv_i4r;
        key.kv_rot[li] = st.kv_rot;
        key.kv_hybrid[li] = st.kv_hybrid;
    }
    if (graph_bb_slot1_ != nullptr && key == graph_key_) return true;

    if (!strata::gpu::stream_sync(cs_)) {
        err = "dfly2: stream sync before graph capture failed";
        return false;
    }
    destroy_graphs();

    const int32_t* fixed_sels[8] = {};
    for (int li = 0; li < shape_.layers; ++li) fixed_sels[li] = sel_buf_ + (size_t) li * (size_t) qsa_cap_;
    const QsaState& st_last = *states[shape_.layers - 1];
    const int32_t* sel_last = fixed_sels[shape_.layers - 1];

    const bool use_mapped = mapped_out_ && sketch_ != nullptr;
    // Capture fused backbone + slot 0 + slot 1 graph (slot 1 always runs when want_drafts >= 1)
    if (!strata::gpu::begin_capture(cs_)) {
        graphs_disabled_ = true;
        return false;
    }
    if (!record_backbone(states, g, prev_hidden_buf_, fixed_sels, step_buf_, false, err) ||
        !record_slot(1, st_last, g, sel_last, step_buf_, nullptr, use_mapped, err) ||
        !strata::gpu::end_capture(cs_, &graph_bb_slot1_)) {
        strata::gpu::abandon_capture(cs_);
        destroy_graphs();
        graphs_disabled_ = true;
        return false;
    }

    // Capture per-slot correction + LM head graphs for early-stoppable slots 2 .. B - 1
    for (int slot = 2; slot < shape_.block_size; ++slot) {
        if (!strata::gpu::begin_capture(cs_)) {
            destroy_graphs();
            graphs_disabled_ = true;
            return false;
        }
        if (!record_slot(slot, st_last, g, sel_last, step_buf_, nullptr, use_mapped, err) ||
            !strata::gpu::end_capture(cs_, &graph_slot_[slot])) {
            strata::gpu::abandon_capture(cs_);
            destroy_graphs();
            graphs_disabled_ = true;
            return false;
        }
    }
    graph_key_ = key;
    return true;
}

bool Dfly2Drafter::draft(const SessionState& ss, const ModelGeometry& g, const float* prev_hidden_dev,
                         const int32_t* const* sel_ids_devs, const int32_t* step_dev, int32_t anchor_tok,
                         int32_t rope_pos0, int32_t* out_toks, float* out_probs, std::string& err, int n_drafts,
                         float* out_corr_hidden_host, const More& more, int64_t verify_pos0) {
    if (ss.qsa_states == nullptr) {
        err = "dfly2: session has no QSA states";
        return false;
    }
    std::vector<const QsaState*> states((size_t) shape_.layers, nullptr);
    for (int i = 0; i < shape_.layers; ++i) {
        const int target_l = shape_.target_kv_layers[(size_t) i];
        int qi = 0;
        for (int l = 0; l < target_l; ++l)
            if (is_qsa_layer(g, l)) ++qi;
        if (qi < ss.qsa_ord0 || qi >= ss.qsa_ord0 + ss.qsa_alloc) {
            err = "dfly2: target QSA layer " + std::to_string(target_l) + " is not resident on this stage";
            return false;
        }
        states[(size_t) i] = &ss.qsa_states[qi];
    }
    return draft_with_states(states.data(), g, prev_hidden_dev, sel_ids_devs, step_dev, anchor_tok, rope_pos0,
                             out_toks, out_probs, err, n_drafts, out_corr_hidden_host, more, &ss, verify_pos0);
}

bool Dfly2Drafter::draft_with_states(const QsaState* const* states, const ModelGeometry& g,
                                     const float* prev_hidden_dev, const int32_t* const* sel_ids_devs,
                                     const int32_t* step_dev, int32_t anchor_tok, int32_t rope_pos0,
                                     int32_t* out_toks, float* out_probs, std::string& err, int n_drafts,
                                     float* out_corr_hidden_host, const More& more,
                                     const SessionState* ple_ss, int64_t verify_pos0) {
    using namespace strata::kernels;
    using Clock = std::chrono::steady_clock;
    if (!loaded() || !bound_) {
        err = "dfly2: drafter not loaded/bound";
        return false;
    }
    if (!states || !prev_hidden_dev || !sel_ids_devs || !step_dev || !out_toks) {
        err = "dfly2: null draft arguments";
        return false;
    }
    const OnDevice on_device(device_);

    const int B = shape_.block_size;
    const int N = shape_.hidden;
    const int RD = shape_.rotary_dim;
    const int want_drafts = n_drafts <= 0 ? (B - 1) : std::clamp(n_drafts, 1, B - 1);
    const bool trav_draw = coupled_draft_ && !draft_sp_.greedy && draft_sp_.temperature > 0.0f &&
                           draft_verify_traversal_active();
    n_draft_dists_ = 0;

    bool any_streamed = false;
    for (int li = 0; li < shape_.layers; ++li)
        if (states[li]->kv_mode != 0) any_streamed = true;

    static const bool graph_env_off = (strata::env_auto("DFLY2_GRAPH") == 0);
    static const bool prof_on = (strata::env_auto("DFLY2_PROFILE") == 1);
    const bool uses_raw_head_cb = raw_head_logits_ &&
                                  !(sketch_ != nullptr && native_head_ != nullptr &&
                                    native_head_->iqr_weight() != nullptr);
    const bool can_graph = !trav_draw && !graph_env_off && !graphs_disabled_ && !any_streamed &&
                           !uses_raw_head_cb && out_corr_hidden_host == nullptr;

    // Warm up one eager pass before capturing graphs so df2_gemm autotunes all shapes outside graph capture.
    bool use_graph = false;
    if (can_graph && graph_warmed_) {
        std::string gerr;
        if (ensure_graphs(states, g, gerr)) {
            use_graph = true;
        }
    }

    // Prefetch next verify window's PLE rows on the host while the GPU computes DFly2-KV (matching MtpDrafter::draft).
    const bool do_ple = ple_ss != nullptr && ple_ss->ple.ready() && ple_ss->ple.table != nullptr;
    int32_t ple_prev[2] = {do_ple ? ple_ss->ple_prev[0] : 0, do_ple ? ple_ss->ple_prev[1] : 0};
    auto prefetch_ple = [&](int32_t tok) {
        if (!do_ple || tok < 0) return;
        uint32_t rows16[strata::kernels::PLE_N_HEADS];
        strata::kernels::ngram_rows(&tok, ple_prev, 1, ple_ss->ple.consts, rows16);
        ple_prev[0] = ple_prev[1];
        ple_prev[1] = tok;
        ple_ss->ple.table->prefetch_rows(rows16);
    };

    int made = 0;
    const QsaState& st_last = *states[shape_.layers - 1];
    const int32_t* sel_last = sel_ids_devs[shape_.layers - 1];

    if (use_graph) {
        const bool use_mapped = mapped_out_ && sketch_ != nullptr;
        if (use_mapped) {
            for (int s = 1; s <= want_drafts; ++s) ((volatile int32_t*) h_toks_)[s] = -1;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        // Stage varying input slices + anchor token + GPU-computed partial RoPE table in one kernel launch (0 H2D DMA).
        dfly2_stage_inputs(prev_hidden_dev, prev_hidden_buf_, N, step_dev, step_buf_, sel_ids_devs, sel_buf_,
                           shape_.layers, qsa_cap_, anchor_tok, d_toks_, cs_,
                           rope_inv_freq_dev_, rope_dev_, rope_pos0, B, RD);

        auto mark_ev = [&]() -> bool {
            if ((ev_draft_ == nullptr && !strata::gpu::event_create(&ev_draft_)) ||
                !strata::gpu::event_record(ev_draft_, cs_)) {
                err = std::string("dfly2: event record: ") + strata::gpu::last_error();
                return false;
            }
            return true;
        };
        auto wait_slot = [&](int slot) -> bool {
            const Clock::time_point w0 = Clock::now();
            uint32_t spins = 0;
            const uint32_t check_mask = strata::platform::spin_check_mask();
            const volatile int32_t* const out_slot = static_cast<const volatile int32_t*>(h_toks_) + slot;
            while (*out_slot < 0) {
                strata::platform::spin_wait_i32_neg(out_slot);
                if ((++spins & check_mask) != 0) continue;
                const strata::gpu::Status st = strata::gpu::event_status(ev_draft_);
                if (st == strata::gpu::Status::Failed) {
                    err = std::string("dfly2: ") + strata::gpu::last_error();
                    return false;
                }
                if (st == strata::gpu::Status::Done) break;
                if (Clock::now() - w0 > std::chrono::seconds(20)) {
                    err = "dfly2: timed out waiting for draft slot " + std::to_string(slot);
                    return false;
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            return true;
        };

        const Clock::time_point t0 = prof_on ? Clock::now() : Clock::time_point{};
        if (!strata::gpu::graph_launch(graph_bb_slot1_, cs_)) {
            err = "dfly2: backbone+slot1 graph launch failed";
            return false;
        }
        if (more) {
            if (use_mapped) {
                if (!mark_ev()) return false;
                (void) strata::gpu::stream_idle(cs_);
                prefetch_ple(anchor_tok);
                if (!wait_slot(1)) return false;
            } else {
                prefetch_ple(anchor_tok);
                if (!strata::gpu::copy_async(h_toks_ + 1, d_toks_ + 1, sizeof(int32_t), cs_) ||
                    !strata::gpu::copy_async(h_probs_ + 1, d_probs_ + 1, sizeof(float), cs_) ||
                    !strata::gpu::stream_sync(cs_)) {
                    err = "dfly2: slot 1 readback failed";
                    return false;
                }
            }
            if (prof_on) {
                prof_bb_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                ++prof_slots_;
            }
            made = 1;
            for (int slot = 2; slot <= want_drafts; ++slot) {
                if (!more(slot - 1, h_probs_ + 1)) break;
                const Clock::time_point ts = prof_on ? Clock::now() : Clock::time_point{};
                if (!strata::gpu::graph_launch(graph_slot_[slot], cs_)) {
                    err = "dfly2: slot graph launch failed";
                    return false;
                }
                if (use_mapped) {
                    if (!mark_ev()) return false;
                    (void) strata::gpu::stream_idle(cs_);
                    prefetch_ple(((volatile int32_t*) h_toks_)[slot - 1]);
                    if (!wait_slot(slot)) return false;
                } else {
                    prefetch_ple(h_toks_[slot - 1]);
                    if (!strata::gpu::copy_async(h_toks_ + slot, d_toks_ + slot, sizeof(int32_t), cs_) ||
                        !strata::gpu::copy_async(h_probs_ + slot, d_probs_ + slot, sizeof(float), cs_) ||
                        !strata::gpu::stream_sync(cs_)) {
                        err = "dfly2: slot graph readback failed";
                        return false;
                    }
                }
                if (prof_on) {
                    prof_slot_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
                    ++prof_slots_;
                }
                made = slot;
            }
            prefetch_ple(((volatile int32_t*) h_toks_)[made]);
        } else {
            if (prof_on) {
                strata::gpu::stream_sync(cs_);
                prof_bb_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            }
            const Clock::time_point ts = prof_on ? Clock::now() : Clock::time_point{};
            for (int slot = 2; slot <= want_drafts; ++slot) {
                if (!strata::gpu::graph_launch(graph_slot_[slot], cs_)) {
                    err = "dfly2: slot graph launch failed";
                    return false;
                }
            }
            if (use_mapped) {
                if (!mark_ev()) return false;
                (void) strata::gpu::stream_idle(cs_);
                prefetch_ple(anchor_tok);
                for (int slot = 1; slot <= want_drafts; ++slot) {
                    if (!wait_slot(slot)) return false;
                    prefetch_ple(((volatile int32_t*) h_toks_)[slot]);
                }
            } else {
                prefetch_ple(anchor_tok);
                if (!strata::gpu::copy_async(h_toks_ + 1, d_toks_ + 1, (size_t) want_drafts * sizeof(int32_t), cs_) ||
                    !strata::gpu::copy_async(h_probs_ + 1, d_probs_ + 1, (size_t) want_drafts * sizeof(float), cs_) ||
                    !strata::gpu::stream_sync(cs_)) {
                    err = "dfly2: draft readback failed";
                    return false;
                }
                for (int slot = 1; slot <= want_drafts; ++slot) prefetch_ple(h_toks_[slot]);
            }
            if (prof_on) {
                prof_slot_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
                prof_slots_ += want_drafts;
            }
            made = want_drafts;
        }
    } else {
        // Eager/parity path: host FP64 RoPE table preserves bit-exact parity for tests and streamed-KV fallback.
        const int half = RD / 2;
        for (int r = 0; r < B; ++r) {
            const double p = (double) (rope_pos0 + r);
            float* c = h_rope_ + (size_t) r * (size_t) RD;
            float* s = c + half;
            for (int i = 0; i < half; ++i) {
                const double ang = p * rope_inv_freq_[(size_t) i];
                c[i] = (float) std::cos(ang);
                s[i] = (float) std::sin(ang);
            }
        }
        if (!strata::gpu::copy_async(rope_dev_, h_rope_, (size_t) B * (size_t) RD * sizeof(float), cs_)) {
            err = "dfly2: stage copy failed";
            return false;
        }
        h_toks_[0] = anchor_tok;
        if (!strata::gpu::copy_async(d_toks_, h_toks_, sizeof(int32_t), cs_)) {
            err = "dfly2: anchor stage copy failed";
            return false;
        }
        const Clock::time_point t0 = prof_on ? Clock::now() : Clock::time_point{};
        if (!record_backbone(states, g, prev_hidden_dev, sel_ids_devs, step_dev, any_streamed, err)) return false;
        if (any_streamed) qsa_kv_resolve(st_last, g, sel_last, step_dev, 1, qsa_cap_, cs_);
        if (prof_on) {
            strata::gpu::stream_sync(cs_);
            prof_bb_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }

        if (trav_draw) {
            const uint64_t base_pos = verify_pos0 >= 0 ? (uint64_t) verify_pos0
                                                       : (uint64_t) std::max<int32_t>(0, rope_pos0);
            prefetch_ple(anchor_tok);
            for (int slot = 1; slot <= want_drafts; ++slot) {
                if (more && slot >= 2 && !more(slot - 1, h_probs_ + 1)) break;
                const Clock::time_point ts = prof_on ? Clock::now() : Clock::time_point{};
                if (!record_slot(slot, st_last, g, sel_last, step_dev, out_corr_hidden_host, false, err,
                                 /*do_pick=*/false)) {
                    return false;
                }
                int32_t tok = 0;
                float prob = 0.0f;
                strata::spec::DraftDist dist;
                if (!sample_slot_token(hc_delta_, slot, base_pos, !raw_head_logits_, tok, prob, dist, err)) {
                    return false;
                }
                h_toks_[slot] = tok;
                h_probs_[slot] = prob;
                draft_dists_[slot - 1] = dist;
                if (dist.status == 1 && (slot - 1) == n_draft_dists_) ++n_draft_dists_;
                if (slot < want_drafts &&
                    !strata::gpu::copy_async(d_toks_ + slot, h_toks_ + slot, sizeof(int32_t), cs_)) {
                    err = "dfly2: sampled token stage copy failed";
                    return false;
                }
                prefetch_ple(tok);
                if (prof_on) {
                    prof_slot_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
                    ++prof_slots_;
                }
                made = slot;
            }
        } else if (more && graph_warmed_) {
            for (int slot = 1; slot <= want_drafts; ++slot) {
                if (slot >= 2 && !more(slot - 1, h_probs_ + 1)) break;
                const Clock::time_point ts = prof_on ? Clock::now() : Clock::time_point{};
                if (!record_slot(slot, st_last, g, sel_last, step_dev, out_corr_hidden_host, false, err) ||
                    !strata::gpu::copy_async(h_toks_ + slot, d_toks_ + slot, sizeof(int32_t), cs_) ||
                    !strata::gpu::copy_async(h_probs_ + slot, d_probs_ + slot, sizeof(float), cs_) ||
                    !strata::gpu::stream_sync(cs_)) {
                    err = err.empty() ? "dfly2: eager slot failed" : err;
                    return false;
                }
                if (prof_on) {
                    prof_slot_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
                    ++prof_slots_;
                }
                made = slot;
            }
        } else {
            // Note: on the very first call (`!graph_warmed_`), run all slots so every shape autotunes before capture.
            const Clock::time_point ts = prof_on ? Clock::now() : Clock::time_point{};
            for (int slot = 1; slot <= want_drafts; ++slot) {
                if (!record_slot(slot, st_last, g, sel_last, step_dev, out_corr_hidden_host, false, err)) return false;
            }
            if (!strata::gpu::copy_async(h_toks_ + 1, d_toks_ + 1, (size_t) want_drafts * sizeof(int32_t), cs_) ||
                !strata::gpu::copy_async(h_probs_ + 1, d_probs_ + 1, (size_t) want_drafts * sizeof(float), cs_) ||
                !strata::gpu::stream_sync(cs_)) {
                err = "dfly2: draft readback failed";
                return false;
            }
            if (prof_on) {
                prof_slot_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
                prof_slots_ += want_drafts;
            }
            made = want_drafts;
            graph_warmed_ = true;
        }
    }

    for (int i = 0; i < want_drafts; ++i) {
        if (i < made) {
            out_toks[i] = ((volatile int32_t*) h_toks_)[i + 1];
            if (out_probs != nullptr) out_probs[i] = ((volatile float*) h_probs_)[i + 1];
        } else {
            out_toks[i] = -1;
            if (out_probs != nullptr) out_probs[i] = 0.0f;
        }
    }
    ++rounds;
    slots_computed += made;
    if (prof_on) ++prof_rounds_;
    return true;
}

}  // namespace strata::core
