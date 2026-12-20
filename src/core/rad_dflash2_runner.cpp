// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the embedded DFlash2 runner for graph capture and target scoring (conservative Apache-2.0 notice).
// src/core/rad_dflash2_runner.cpp - generic runner for .rad-embedded DFlash2 drafters.
#include "strata/core/rad_dflash2_runner.hpp"

#include "strata/artifact/rad_reader.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/rad_ops.hpp"
#include "strata/platform/env.hpp"
#include "strata/prefill/gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace strata::kernels {
void df2_select_path_cutoff(float min_p);
}  // namespace strata::kernels

namespace strata::core {
namespace {

float rad_df2_path_cutoff_env() {
    const char* e = strata::env_get("DF2_PATH_MIN_P");
    if (e == nullptr || e[0] == '\0') return 0.30f;
    char* end = nullptr;
    const float v = std::strtof(e, &end);
    if (end == e || *end != '\0' || v <= 0.0f) return 0.0f;
    return std::min(v, 0.99f);
}

float bf16_to_f32(uint16_t u) noexcept {
    uint32_t v = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &v, sizeof(f));
    return f;
}

float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x03ffu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            uint32_t mm = m;
            int shift = -14;
            while ((mm & 0x0400u) == 0) {
                mm <<= 1;
                --shift;
            }
            mm &= 0x03ffu;
            out = s | (static_cast<uint32_t>(shift + 127) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        out = s | 0x7f800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

bool parse_int_list(const char* s, std::vector<int>& out) {
    out.clear();
    if (!s || !*s) return false;
    std::istringstream iss(s);
    int v = 0;
    while (iss >> v) out.push_back(v);
    return !out.empty();
}

bool read_rad_draft_taps(const strata::rad::RadReader& r, std::vector<int>& out, std::string& err) {
    // The runner gathers physical layer taps, which do not identify a visit of a looped backbone.
    const std::string_view mt = r.get_s("model_type", "");
    if (std::string_view(r.arch_id()) == "inkling2" || mt == "inkling2_loop" || mt == "inkling2_loop_text") {
        err = "rad dflash2: embedded drafting is not supported for the loop backbone";
        return false;
    }
    const char* s = r.get_s("draft.dflash_config.target_layer_ids");
    if (!parse_int_list(s, out)) {
        err = "rad dflash2: missing or invalid draft.dflash_config.target_layer_ids";
        return false;
    }
    return true;
}

}  // namespace

RadDflash2Runner::~RadDflash2Runner() { release(); }

bool RadDflash2Runner::has_drafter(const std::string& path) {
    if (!strata::rad::RadReader::probe(path)) return false;
    strata::rad::RadReader r;
    std::string err;
    if (!r.open(path, err)) return false;
    return r.find("dflash.fc.weight") != nullptr && r.find("dflash.norm.weight") != nullptr &&
           r.find("dflash.sel_proj.weight") != nullptr;
}

bool RadDflash2Runner::taps(const std::string& path, std::vector<int>& result, std::string& err) {
    strata::rad::RadReader r;
    if (!r.open(path, err)) return false;
    if (r.find("dflash.fc.weight") == nullptr) {
        err = "rad dflash2: file has no embedded dflash drafter";
        return false;
    }
    return read_rad_draft_taps(r, result, err);
}

uint64_t RadDflash2Runner::estimate_bytes(const std::string& path) {
    strata::rad::RadReader r;
    std::string err;
    if (!r.open(path, err)) return 0;
    if (r.find("dflash.fc.weight") == nullptr) return 0;
    uint64_t weight_bytes = 0;
    for (size_t i = 0; i < r.entry_count(); ++i) {
        const auto& e = r.entry(i);
        const std::string_view nm = r.entry_name(e);
        if (nm.size() >= 7 && nm.compare(0, 7, "dflash.") == 0) {
            weight_bytes += e.bytes;
        }
    }
    int64_t n_layers = 5, kv_heads = 8, hd = 128, win = 2048;
    (void) r.get_i("draft.num_hidden_layers", n_layers);
    (void) r.get_i("draft.num_key_value_heads", kv_heads);
    (void) r.get_i("draft.head_dim", hd);
    (void) r.get_i("draft.sliding_window", win);
    const uint64_t slots = static_cast<uint64_t>(win + 16);
    const uint64_t kv_bytes = static_cast<uint64_t>(n_layers) * 2ull * slots * static_cast<uint64_t>(kv_heads * hd) * 4ull;
    const uint64_t work_bytes = 160ull << 20;
    return weight_bytes + kv_bytes + work_bytes;
}

void RadDflash2Runner::destroy_graphs() {
    if (block_graph_) {
        gpu::graph_destroy(block_graph_);
        block_graph_ = nullptr;
    }
    block_warm_ = false;
    block_graph_failed_ = false;
    for (auto*& g : context_graph_) {
        if (g) {
            gpu::graph_destroy(g);
            g = nullptr;
        }
    }
    std::fill(ctx_warm_.begin(), ctx_warm_.end(), false);
    std::fill(ctx_graph_failed_.begin(), ctx_graph_failed_.end(), false);
    ctx_graph_taps_ = nullptr;
}

void RadDflash2Runner::release() {
    if (device_ >= 0) {
        const OnDevice on(device_);
        if (stream_) gpu::stream_sync(stream_);
        destroy_graphs();
        for (void* p : allocations_) gpu::free(p);
        for (void* p : host_allocs_) gpu::free(p);
    }
    loaded_ = false;
    cfg_ = {};
    model_ = nullptr;
    stream_ = nullptr;
    device_ = -1;
    bytes_ = 0;
    history_.reset();
    fc_ = {};
    hidden_norm_ = nullptr;
    final_norm_ = nullptr;
    sel_proj_ = nullptr;
    sel_pred_ = nullptr;
    sel_succ_ = nullptr;
    draft_head_ = {};
    layers_.clear();
    allocations_.clear();
    host_allocs_.clear();
    keys_.clear();
    values_.clear();
    tags_ = nullptr;
    positions_ = nullptr;
    ctx_positions_ = nullptr;
    anchor_ = nullptr;
    epoch_ = nullptr;
    out_ = nullptr;
    rope_ = nullptr;
    ctx_rope_ = nullptr;
    anchor_embedding_ = nullptr;
    mask_embedding_ = nullptr;
    probabilities_ = nullptr;
    ctx_fc_ = nullptr;
    ctx_norm_ = nullptr;
    ctx_key_ = nullptr;
    ctx_val_ = nullptr;
    ctx_scales_ = nullptr;
    ctx_q_ = nullptr;
    blk_h_ = nullptr;
    blk_norm_ = nullptr;
    blk_conv_ = nullptr;
    blk_dyn_ = nullptr;
    blk_out_ = nullptr;
    blk_q_ = nullptr;
    blk_qnorm_ = nullptr;
    blk_k_ = nullptr;
    blk_knorm_ = nullptr;
    blk_v_ = nullptr;
    blk_attn_ = nullptr;
    blk_glu_ = nullptr;
    blk_final_ = nullptr;
    blk_hp_ = nullptr;
    blk_part_ = nullptr;
    blk_logits_ = nullptr;
    blk_val32_ = nullptr;
    blk_scores_ = nullptr;
    blk_xq_ = nullptr;
    blk_xs_ = nullptr;
    blk_xsum_ = nullptr;
    blk_top_scratch_ = nullptr;
    blk_tok32_ = nullptr;
    blk_ids_ = nullptr;
    blk_rescore_scratch_ = nullptr;
    h_pos_ = nullptr;
    h_ctx_pos_ = nullptr;
    h_anchor_ = nullptr;
    h_epoch_ = nullptr;
    h_out_ = nullptr;
    h_rope_ = nullptr;
    h_ctx_rope_ = nullptr;
    h_emb_ = nullptr;
    h_prob_ = nullptr;
    h_log_scales_ = nullptr;
    h_log_q_ = nullptr;
    d_draw_ = nullptr;
    h_draw_ = nullptr;
    d_dists_ = nullptr;
    h_dists_ = nullptr;
    n_draft_dists_ = 0;
    last_epoch_ = -1;
    context_graph_.clear();
    ctx_warm_.clear();
    ctx_graph_failed_.clear();
}

bool RadDflash2Runner::load(const std::string& path, PlainModel& model, int device, std::string& err,
                            uint64_t keep_free) {
    release();
    device_ = device;
    model_ = &model;
    stream_ = model.stream();
    const OnDevice on(device_);
    try {
        strata::rad::RadReader r;
        if (!r.open(path, err)) throw std::runtime_error(err);
        if (r.find("dflash.fc.weight") == nullptr) {
            throw std::runtime_error("rad dflash2: file has no embedded dflash drafter");
        }

        auto need_i = [&](const char* k, int& dst) {
            int64_t v = 0;
            if (!r.get_i(k, v) || v <= 0) throw std::runtime_error(std::string("rad dflash2: missing ") + k);
            dst = static_cast<int>(v);
        };
        need_i("draft.num_hidden_layers", cfg_.layers);
        need_i("draft.hidden_size", cfg_.hidden);
        need_i("draft.intermediate_size", cfg_.ffn);
        need_i("draft.num_attention_heads", cfg_.heads);
        need_i("draft.num_key_value_heads", cfg_.kv_heads);
        need_i("draft.head_dim", cfg_.head_dim);
        need_i("draft.dflash_config.block_size", cfg_.block);
        int64_t v_i = 0;
        if (r.get_i("draft.sliding_window", v_i) && v_i > 0) cfg_.window = static_cast<int>(v_i);
        else cfg_.window = 2048;
        if (r.get_i("draft.dflash_config.conv_group_size", v_i) && v_i > 0) cfg_.conv_group = static_cast<int>(v_i);
        if (r.get_i("draft.dflash_config.conv_kernel_size", v_i) && v_i > 0) cfg_.conv_kernel = static_cast<int>(v_i);
        if (r.get_i("draft.dflash_config.mask_token_id", v_i) && v_i >= 0) cfg_.mask_token = static_cast<int>(v_i);
        else throw std::runtime_error("rad dflash2: missing draft.dflash_config.mask_token_id");
        if (r.get_i("draft.dflash_config.selector_rank", v_i) && v_i > 0) cfg_.rank = static_cast<int>(v_i);
        if (r.get_i("draft.dflash_config.selector_top_k", v_i) && v_i > 0) cfg_.top_k = static_cast<int>(v_i);
        double v_f = 0.0;
        if (r.get_f("draft.rope_parameters.rope_theta", v_f) && v_f > 0.0) cfg_.rope_theta = static_cast<float>(v_f);
        else if (r.get_i("draft.rope_parameters.rope_theta", v_i) && v_i > 0) cfg_.rope_theta = static_cast<float>(v_i);
        if (r.get_f("draft.rms_norm_eps", v_f) && v_f > 0.0) cfg_.eps = static_cast<float>(v_f);
        if (!read_rad_draft_taps(r, cfg_.target_layers, err)) throw std::runtime_error(err);

        cfg_.vocab = static_cast<int>(model.vocab());
        cfg_.slots = cfg_.window + 16;

        if (cfg_.hidden != static_cast<int>(model.spec().n_embd) || (cfg_.hidden % 512) != 0 ||
            (cfg_.hidden % cfg_.conv_group) != 0) {
            throw std::runtime_error("rad dflash2: hidden size incompatible with target model");
        }
        if (cfg_.block != kernels::kDf2Rows || cfg_.head_dim != kernels::kDf2Hd ||
            cfg_.kv_heads != kernels::kDf2Kv || cfg_.heads != kernels::kDf2Kv * kernels::kDf2Gqa ||
            cfg_.conv_kernel != 2 || cfg_.top_k != kernels::kDf2TopK) {
            throw std::runtime_error("rad dflash2: unsupported drafter kernel geometry");
        }

        const uint64_t est = estimate_bytes(path);
        {
            size_t fb = 0, tb = 0;
            if (gpu::mem_info(&fb, &tb) && fb < est + keep_free) {
                throw std::runtime_error("rad dflash2: needs ~" + std::to_string(est >> 20) + " MiB with " +
                                         std::to_string(fb >> 20) + " MiB free");
            }
        }

        auto alloc = [&](auto*& p, size_t n) {
            using T = std::remove_pointer_t<std::decay_t<decltype(p)>>;
            p = static_cast<T*>(gpu::alloc_device(n * sizeof(T)));
            if (!p) throw std::runtime_error("rad dflash2: device allocation failed");
            allocations_.push_back(p);
            bytes_ += n * sizeof(T);
        };
        auto alloc_raw = [&](void*& p, size_t nbytes) {
            p = gpu::alloc_device(nbytes);
            if (!p) throw std::runtime_error("rad dflash2: device allocation failed");
            allocations_.push_back(p);
            bytes_ += nbytes;
        };
        auto alloc_h = [&](auto*& p, size_t n) {
            using T = std::remove_pointer_t<std::decay_t<decltype(p)>>;
            if (!gpu::alloc_host(&p, n * sizeof(T))) {
                throw std::runtime_error("rad dflash2: host staging allocation failed");
            }
            host_allocs_.push_back(p);
        };

        auto load_mxfp4 = [&](const std::string& name, int exp_rows, int exp_cols, Mxfp4Dev& dst) {
            const auto* e = r.find(name);
            if (!e) throw std::runtime_error("rad dflash2: missing tensor " + name);
            if (e->rank != 2 || static_cast<int>(e->shape[0]) != exp_rows ||
                static_cast<int>(e->shape[1]) != exp_cols) {
                throw std::runtime_error("rad dflash2: shape mismatch for " + name);
            }
            const strata::rad::RadFilePlane* pc = nullptr;
            const strata::rad::RadEncPlane* ec = nullptr;
            const strata::rad::RadFilePlane* ps = nullptr;
            const strata::rad::RadEncPlane* es = nullptr;
            const uint8_t* c_ptr = r.find_plane(*e, "codes", &pc, &ec);
            const uint8_t* s_ptr = r.find_plane(*e, "scale", &ps, &es);
            if (!c_ptr || !s_ptr || ec->dtype != strata::rad::kRadFp4E2m1 || es->dtype != strata::rad::kRadE8m0 ||
                es->block[1] != 32) {
                throw std::runtime_error("rad dflash2: expected OCP-MXFP4 encoding for " + name);
            }
            alloc(dst.codes, static_cast<size_t>(pc->bytes));
            alloc(dst.scales, static_cast<size_t>(ps->bytes));
            if (!gpu::copy_async(dst.codes, c_ptr, static_cast<size_t>(pc->bytes), stream_, name.c_str()) ||
                !gpu::copy_async(dst.scales, s_ptr, static_cast<size_t>(ps->bytes), stream_, name.c_str())) {
                throw std::runtime_error("rad dflash2: upload failed for " + name);
            }
            dst.rows = exp_rows;
            dst.cols = exp_cols;
        };

        auto load_f32_vec = [&](const std::string& name, size_t exp_elems, float*& dst) {
            const auto* e = r.find(name);
            if (!e) throw std::runtime_error("rad dflash2: missing tensor " + name);
            uint64_t total = 1;
            for (uint32_t d = 0; d < e->rank; ++d) total *= e->shape[d];
            if (total != exp_elems) throw std::runtime_error("rad dflash2: element count mismatch for " + name);
            const strata::rad::RadFilePlane* pc = nullptr;
            const strata::rad::RadEncPlane* ec = nullptr;
            const uint8_t* ptr = r.find_plane(*e, "codes", &pc, &ec);
            if (!ptr) throw std::runtime_error("rad dflash2: missing codes plane for " + name);
            std::vector<float> tmp(exp_elems);
            if (ec->dtype == strata::rad::kRadF32) {
                std::memcpy(tmp.data(), ptr, exp_elems * sizeof(float));
            } else if (ec->dtype == strata::rad::kRadBf16) {
                const auto* src = reinterpret_cast<const uint16_t*>(ptr);
                for (size_t i = 0; i < exp_elems; ++i) tmp[i] = bf16_to_f32(src[i]);
            } else if (ec->dtype == strata::rad::kRadF16) {
                const auto* src = reinterpret_cast<const uint16_t*>(ptr);
                for (size_t i = 0; i < exp_elems; ++i) tmp[i] = fp16_to_f32(src[i]);
            } else {
                throw std::runtime_error("rad dflash2: unsupported vector dtype for " + name);
            }
            alloc(dst, exp_elems);
            if (!gpu::copy(dst, tmp.data(), exp_elems * sizeof(float))) {
                throw std::runtime_error("rad dflash2: upload failed for " + name);
            }
        };

        auto load_bf16_mat = [&](const std::string& name, int exp_rows, int exp_cols, uint16_t*& dst) {
            const auto* e = r.find(name);
            if (!e) throw std::runtime_error("rad dflash2: missing tensor " + name);
            if (e->rank != 2 || static_cast<int>(e->shape[0]) != exp_rows ||
                static_cast<int>(e->shape[1]) != exp_cols) {
                throw std::runtime_error("rad dflash2: shape mismatch for " + name);
            }
            const strata::rad::RadFilePlane* pc = nullptr;
            const strata::rad::RadEncPlane* ec = nullptr;
            const uint8_t* ptr = r.find_plane(*e, "codes", &pc, &ec);
            if (!ptr || ec->dtype != strata::rad::kRadBf16) {
                throw std::runtime_error("rad dflash2: expected BF16 for " + name);
            }
            const size_t elems = static_cast<size_t>(exp_rows) * static_cast<size_t>(exp_cols);
            alloc(dst, elems);
            if (!gpu::copy_async(dst, ptr, elems * sizeof(uint16_t), stream_, name.c_str())) {
                throw std::runtime_error("rad dflash2: upload failed for " + name);
            }
        };

        const int H = cfg_.hidden;
        const int FF = cfg_.ffn;
        const int Q = cfg_.heads * cfg_.head_dim;
        const int KV = cfg_.kv_heads * cfg_.head_dim;
        const int B = cfg_.block;
        const int DYN = 4 * H / cfg_.conv_group;
        const int n_taps = static_cast<int>(cfg_.target_layers.size());

        load_mxfp4("dflash.fc.weight", H, n_taps * H, fc_);
        load_f32_vec("dflash.hidden_norm.weight", static_cast<size_t>(H), hidden_norm_);
        load_f32_vec("dflash.norm.weight", static_cast<size_t>(H), final_norm_);
        load_bf16_mat("dflash.sel_proj.weight", cfg_.rank, H, sel_proj_);

        // Selector codebooks: rows may equal target vocab (e.g. 248320).
        const auto* e_pred = r.find("dflash.sel_pred");
        if (!e_pred || e_pred->rank != 2 || static_cast<int>(e_pred->shape[1]) != cfg_.rank) {
            throw std::runtime_error("rad dflash2: missing or malformed dflash.sel_pred");
        }
        const int sel_vocab = static_cast<int>(e_pred->shape[0]);
        load_bf16_mat("dflash.sel_pred", sel_vocab, cfg_.rank, sel_pred_);
        load_bf16_mat("dflash.sel_succ", sel_vocab, cfg_.rank, sel_succ_);

        // Optional 2-bit asymmetric draft head for fast top-32 screening + exact target-head top-16 rescore.
        const bool have_rescore_target =
            (model.rad_vhead() != nullptr && model.rad_vhead_vrow() != nullptr) || (model.rad_i8_head() != nullptr);
        if (have_rescore_target) {
            if (const auto* e_dh = r.find("dflash.draft_head.weight")) {
                const strata::rad::RadFilePlane *pc = nullptr, *ps = nullptr, *pz = nullptr;
                const strata::rad::RadEncPlane *ec = nullptr, *es = nullptr, *ez = nullptr;
                const uint8_t* c_ptr = r.find_plane(*e_dh, "codes", &pc, &ec);
                const uint8_t* s_ptr = r.find_plane(*e_dh, "scale", &ps, &es);
                const uint8_t* z_ptr = r.find_plane(*e_dh, "zero", &pz, &ez);
                if (e_dh->rank == 2 && static_cast<int>(e_dh->shape[1]) == H && c_ptr && s_ptr && z_ptr &&
                    ec->dtype == strata::rad::kRadU2 && es->dtype == strata::rad::kRadF16 && es->block[1] == 128 &&
                    ez->dtype == strata::rad::kRadU8 && ez->block[1] == 128) {
                    draft_head_.rows = static_cast<int>(e_dh->shape[0]);
                    draft_head_.cols = H;
                    alloc(draft_head_.codes, static_cast<size_t>(pc->bytes));
                    alloc(draft_head_.scale_f16, static_cast<size_t>(ps->bytes) / sizeof(uint16_t));
                    alloc(draft_head_.zero_u8, static_cast<size_t>(pz->bytes));
                    if (!gpu::copy_async(draft_head_.codes, c_ptr, static_cast<size_t>(pc->bytes), stream_, "df2 u2") ||
                        !gpu::copy_async(draft_head_.scale_f16, s_ptr, static_cast<size_t>(ps->bytes), stream_,
                                         "df2 u2 s") ||
                        !gpu::copy_async(draft_head_.zero_u8, z_ptr, static_cast<size_t>(pz->bytes), stream_,
                                         "df2 u2 z")) {
                        throw std::runtime_error("rad dflash2: draft_head upload failed");
                    }
                }
            }
        }
        if (draft_head_.codes == nullptr && model.rad_vhead() == nullptr && model.rad_i8_head() == nullptr) {
            throw std::runtime_error("rad dflash2: target model has no compatible .rad output head");
        }

        layers_.resize(static_cast<size_t>(cfg_.layers));
        for (int i = 0; i < cfg_.layers; ++i) {
            const std::string p = "dflash.blk." + std::to_string(i) + ".";
            LayerDev& L = layers_[static_cast<size_t>(i)];
            load_f32_vec(p + "attn_norm.weight", static_cast<size_t>(H), L.attn_norm);
            load_f32_vec(p + "ffn_norm.weight", static_cast<size_t>(H), L.ffn_norm);
            load_f32_vec(p + "attn_q_norm.weight", static_cast<size_t>(cfg_.head_dim), L.q_norm);
            load_f32_vec(p + "attn_k_norm.weight", static_cast<size_t>(cfg_.head_dim), L.k_norm);
            load_f32_vec(p + "attn_conv_base", size_t{4} * static_cast<size_t>(H), L.attn_conv_base);
            load_f32_vec(p + "ffn_conv_base", size_t{4} * static_cast<size_t>(H), L.ffn_conv_base);
            load_bf16_mat(p + "attn_conv_proj.weight", DYN, H, L.attn_conv_proj);
            load_bf16_mat(p + "ffn_conv_proj.weight", DYN, H, L.ffn_conv_proj);
            load_mxfp4(p + "attn_q.weight", Q, H, L.q);
            load_mxfp4(p + "attn_k.weight", KV, H, L.k);
            load_mxfp4(p + "attn_v.weight", KV, H, L.v);
            load_mxfp4(p + "attn_output.weight", H, Q, L.o);
            load_mxfp4(p + "ffn_gate_up.weight", 2 * FF, H, L.gate_up);
            load_mxfp4(p + "ffn_down.weight", H, FF, L.down);
        }

        // KV rings and shared control buffers.
        keys_.resize(static_cast<size_t>(cfg_.layers), nullptr);
        values_.resize(static_cast<size_t>(cfg_.layers), nullptr);
        for (int i = 0; i < cfg_.layers; ++i) {
            alloc(keys_[static_cast<size_t>(i)], static_cast<size_t>(cfg_.slots) * static_cast<size_t>(KV));
            alloc(values_[static_cast<size_t>(i)], static_cast<size_t>(cfg_.slots) * static_cast<size_t>(KV));
        }
        alloc(tags_, static_cast<size_t>(cfg_.slots));
        alloc(positions_, static_cast<size_t>(B));
        alloc(ctx_positions_, static_cast<size_t>(B));
        alloc(anchor_, 1u);
        alloc(epoch_, 1u);
        alloc(out_, static_cast<size_t>(B - 1));
        alloc(rope_, static_cast<size_t>(B) * 128u);
        alloc(ctx_rope_, static_cast<size_t>(B) * 128u);
        alloc(anchor_embedding_, static_cast<size_t>(H));
        alloc(mask_embedding_, static_cast<size_t>(H));
        alloc(probabilities_, static_cast<size_t>(B - 1));

        // Context workspace.
        alloc(ctx_fc_, static_cast<size_t>(B) * static_cast<size_t>(H));
        alloc(ctx_norm_, static_cast<size_t>(B) * static_cast<size_t>(H));
        alloc(ctx_key_, static_cast<size_t>(B) * static_cast<size_t>(KV));
        alloc(ctx_val_, static_cast<size_t>(B) * static_cast<size_t>(KV));
        alloc(ctx_q_, static_cast<size_t>(B) * static_cast<size_t>(H));
        alloc(ctx_scales_, static_cast<size_t>(B) * static_cast<size_t>(H / 512));

        // Block workspace.
        alloc(blk_h_, static_cast<size_t>(B) * static_cast<size_t>(H));
        alloc(blk_norm_, static_cast<size_t>(B) * static_cast<size_t>(H));
        alloc(blk_conv_, static_cast<size_t>(B) * static_cast<size_t>(H));
        alloc(blk_dyn_, static_cast<size_t>(B) * static_cast<size_t>(DYN));
        alloc(blk_out_, static_cast<size_t>(B) * static_cast<size_t>(H));
        alloc(blk_q_, static_cast<size_t>(B) * static_cast<size_t>(Q));
        alloc(blk_qnorm_, static_cast<size_t>(B) * static_cast<size_t>(Q));
        alloc(blk_k_, static_cast<size_t>(B) * static_cast<size_t>(KV));
        alloc(blk_knorm_, static_cast<size_t>(B) * static_cast<size_t>(KV));
        alloc(blk_v_, static_cast<size_t>(B) * static_cast<size_t>(KV));
        alloc(blk_attn_, static_cast<size_t>(B) * static_cast<size_t>(Q));
        alloc(blk_glu_, static_cast<size_t>(B) * static_cast<size_t>(FF));
        alloc(blk_final_, static_cast<size_t>(B - 1) * static_cast<size_t>(H));
        alloc(blk_hp_, static_cast<size_t>(B - 1) * static_cast<size_t>(cfg_.rank));
        alloc(blk_part_, static_cast<size_t>(kernels::kDf2PartChunks) * 8u * 32u * 130u);
        const int logit_cols = std::max(cfg_.vocab, draft_head_.rows);
        alloc(blk_logits_, static_cast<size_t>(B - 1) * static_cast<size_t>(logit_cols));
        const size_t top_words = static_cast<size_t>(B - 1) *
                                 static_cast<size_t>(kernels::rad_ops::kRadDraftTopBlocks) *
                                 static_cast<size_t>(kernels::rad_ops::kRadDraftTopCands) * 2u;
        alloc(blk_top_scratch_, top_words);
        alloc(blk_val32_, static_cast<size_t>(B - 1) * static_cast<size_t>(kernels::rad_ops::kRadDraftTopCands));
        alloc(blk_tok32_, static_cast<size_t>(B - 1) * static_cast<size_t>(kernels::rad_ops::kRadDraftTopCands));
        alloc(blk_scores_, static_cast<size_t>(B - 1) * static_cast<size_t>(kernels::kDf2TopK));
        alloc(blk_ids_, static_cast<size_t>(B - 1) * static_cast<size_t>(kernels::kDf2TopK));
        alloc(d_draw_, 1u);
        alloc(d_dists_, static_cast<size_t>(B - 1));
        const int max_q8_k = std::max({H, FF, Q, n_taps * H});
        alloc(blk_xq_, static_cast<size_t>(B) * static_cast<size_t>(max_q8_k));
        alloc(blk_xs_, static_cast<size_t>(B) * static_cast<size_t>(max_q8_k / 32));
        alloc(blk_xsum_, static_cast<size_t>(B) * static_cast<size_t>(max_q8_k / 32));
        if (model.rad_vhead() != nullptr) {
            const size_t sb = kernels::iqr::logits_vocab_scratch_bytes(B - 1, H);
            alloc_raw(blk_rescore_scratch_, sb);
        }

        // Host staging.
        alloc_h(h_pos_, static_cast<size_t>(B));
        alloc_h(h_ctx_pos_, static_cast<size_t>(B));
        alloc_h(h_rope_, static_cast<size_t>(B) * 128u);
        alloc_h(h_ctx_rope_, static_cast<size_t>(B) * 128u);
        alloc_h(h_emb_, static_cast<size_t>(H));
        alloc_h(h_anchor_, 1u);
        alloc_h(h_epoch_, 1u);
        alloc_h(h_out_, static_cast<size_t>(B - 1));
        alloc_h(h_prob_, static_cast<size_t>(B - 1));
        alloc_h(h_log_q_, static_cast<size_t>(B) * static_cast<size_t>(H));
        alloc_h(h_log_scales_, static_cast<size_t>(B) * static_cast<size_t>(H / 512));
        alloc_h(h_draw_, 1u);
        alloc_h(h_dists_, static_cast<size_t>(B - 1));
        std::memset(h_draw_, 0, sizeof(*h_draw_));
        std::memset(h_dists_, 0, static_cast<size_t>(B - 1) * sizeof(*h_dists_));

        context_graph_.assign(static_cast<size_t>(B), nullptr);
        ctx_warm_.assign(static_cast<size_t>(B), false);
        ctx_graph_failed_.assign(static_cast<size_t>(B), false);

        history_.init(H, 512, cfg_.slots, cfg_.window);
        bool log_on = true;
        if (const char* e = strata::env_get("DF2_RING_LOG"); e && e[0] == '0') log_on = false;
        uint64_t budget = 256ull << 20;
        if (const char* e = strata::env_get("DF2_LOG_MIB"); e && *e) {
            budget = static_cast<uint64_t>(std::max<long>(0, std::strtol(e, nullptr, 10))) << 20;
        }
        history_.configure(log_on, budget);

        if (!model.embed_token(cfg_.mask_token, h_emb_) ||
            !gpu::copy_async(mask_embedding_, h_emb_, static_cast<size_t>(H) * sizeof(float), stream_,
                             "rad df2 mask") ||
            !gpu::memset_async(d_draw_, 0, sizeof(*d_draw_), stream_) ||
            !gpu::memset_async(d_dists_, 0, static_cast<size_t>(B - 1) * sizeof(*d_dists_), stream_) ||
            !gpu::memset_async(tags_, 0xff, static_cast<size_t>(cfg_.slots) * sizeof(int64_t), stream_) ||
            !epoch(history_.epoch(), err) || !gpu::stream_sync(stream_)) {
            throw std::runtime_error("rad dflash2: initial buffer setup failed");
        }
        kernels::df2_select_path_cutoff(rad_df2_path_cutoff_env());
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        release();
        return false;
    }
}

bool RadDflash2Runner::epoch(int32_t value, std::string& err) {
    if (value == last_epoch_) return true;
    const OnDevice on(device_);
    if (!epoch_ || !h_epoch_ || value < 0) {
        err = "rad dflash2: epoch update";
        return false;
    }
    *h_epoch_ = value;
    if (!gpu::copy_async(epoch_, h_epoch_, sizeof(value), stream_, "rad df2 epoch") || !gpu::stream_sync(stream_)) {
        err = "rad dflash2: epoch update";
        return false;
    }
    last_epoch_ = value;
    return true;
}

bool RadDflash2Runner::stage_positions(const int32_t* positions, int rows, int32_t* h_pos, float* h_rope,
                                       int32_t* d_pos, float* d_rope, std::string& err) {
    std::memcpy(h_pos, positions, static_cast<size_t>(rows) * sizeof(int32_t));
    kernels::df2_rope_table_cpu(h_pos, rows, cfg_.rope_theta, h_rope);
    if (!gpu::copy_async(d_pos, h_pos, static_cast<size_t>(rows) * sizeof(int32_t), stream_, "rad df2 pos") ||
        !gpu::copy_async(d_rope, h_rope, static_cast<size_t>(rows) * 128u * sizeof(float), stream_, "rad df2 rope")) {
        gpu::stream_sync(stream_);
        err = "rad dflash2: position staging";
        return false;
    }
    return true;
}

void RadDflash2Runner::run_context_from_norm(int rows) {
    const int H = cfg_.hidden;
    const int KV = cfg_.kv_heads * cfg_.head_dim;
    kernels::rad_ops::quant_rows_q8_32(ctx_norm_, H, rows, H, blk_xq_, blk_xs_, nullptr, stream_);
    for (int i = 0; i < cfg_.layers; ++i) {
        const LayerDev& L = layers_[static_cast<size_t>(i)];
        kernels::rad_ops::mxfp4_gemv_q8(L.k.codes, L.k.scales, blk_xq_, blk_xs_, ctx_key_, KV, rows, KV, H, stream_);
        kernels::rad_ops::mxfp4_gemv_q8(L.v.codes, L.v.scales, blk_xq_, blk_xs_, ctx_val_, KV, rows, KV, H, stream_);
        kernels::df2_kv_ring(ctx_key_, ctx_val_, L.k_norm, ctx_positions_, ctx_rope_, keys_[static_cast<size_t>(i)],
                             values_[static_cast<size_t>(i)], cfg_.slots, rows, cfg_.kv_heads, cfg_.eps, stream_,
                             tags_, epoch_);
    }
}

void RadDflash2Runner::run_context(const float* taps, int rows) {
    const int H = cfg_.hidden;
    const int K_fc = fc_.cols;
    kernels::rad_ops::quant_rows_q8_32(taps, K_fc, rows, K_fc, blk_xq_, blk_xs_, nullptr, stream_);
    kernels::rad_ops::mxfp4_gemv_q8(fc_.codes, fc_.scales, blk_xq_, blk_xs_, ctx_fc_, H, rows, H, K_fc, stream_);
    kernels::rms_norm_rows(ctx_fc_, hidden_norm_, 1, ctx_norm_, nullptr, H, rows, cfg_.eps, stream_);
    kernels::rad_ops::quant_rows_i8_512(ctx_norm_, rows, H, ctx_q_, ctx_scales_, stream_);
    run_context_from_norm(rows);
}

void RadDflash2Runner::run_block() {
    const int B = cfg_.block;
    const int H = cfg_.hidden;
    const int FF = cfg_.ffn;
    const int Q = cfg_.heads * cfg_.head_dim;
    const int KV = cfg_.kv_heads * cfg_.head_dim;
    const int group = cfg_.conv_group;
    const int dyn_stride = 4 * H / group;
    const int half_dyn = 2 * H / group;

    kernels::df2_embed_rows(anchor_embedding_, mask_embedding_, blk_h_, H, B, stream_);
    for (int i = 0; i < cfg_.layers; ++i) {
        const LayerDev& L = layers_[static_cast<size_t>(i)];
        kernels::rms_norm_rows(blk_h_, L.attn_norm, 1, blk_norm_, nullptr, H, B, cfg_.eps, stream_);
        kernels::bf16_gemv_fp32_mmvf_multi(blk_norm_, H, L.attn_conv_proj, blk_dyn_, dyn_stride, H, dyn_stride, B,
                                           stream_);
        kernels::df2_conv(blk_norm_, blk_dyn_, dyn_stride, L.attn_conv_base, nullptr, blk_conv_, B, H, group, stream_);
        kernels::rad_ops::quant_rows_q8_32(blk_conv_, H, B, H, blk_xq_, blk_xs_, nullptr, stream_);
        kernels::rad_ops::mxfp4_gemv_q8(L.q.codes, L.q.scales, blk_xq_, blk_xs_, blk_q_, Q, B, Q, H, stream_);
        kernels::rad_ops::mxfp4_gemv_q8(L.k.codes, L.k.scales, blk_xq_, blk_xs_, blk_k_, KV, B, KV, H, stream_);
        kernels::rad_ops::mxfp4_gemv_q8(L.v.codes, L.v.scales, blk_xq_, blk_xs_, blk_v_, KV, B, KV, H, stream_);
        kernels::df2_norm_rope_qk(blk_q_, blk_k_, L.q_norm, L.k_norm, rope_, blk_qnorm_, blk_knorm_, B, cfg_.heads,
                                  cfg_.kv_heads, cfg_.eps, stream_);
        kernels::df2_attention_f32(blk_qnorm_, keys_[static_cast<size_t>(i)], values_[static_cast<size_t>(i)],
                                   blk_knorm_, blk_v_, positions_, cfg_.slots, cfg_.window, blk_part_, blk_attn_,
                                   stream_, tags_, epoch_);
        kernels::rad_ops::quant_rows_q8_32(blk_attn_, Q, B, Q, blk_xq_, blk_xs_, nullptr, stream_);
        kernels::rad_ops::mxfp4_gemv_q8(L.o.codes, L.o.scales, blk_xq_, blk_xs_, blk_out_, H, B, H, Q, stream_);
        kernels::df2_conv(blk_out_, blk_dyn_ + half_dyn, dyn_stride, L.attn_conv_base + static_cast<ptrdiff_t>(2 * H),
                          blk_h_, blk_h_, B, H, group, stream_);

        kernels::rms_norm_rows(blk_h_, L.ffn_norm, 1, blk_norm_, nullptr, H, B, cfg_.eps, stream_);
        kernels::bf16_gemv_fp32_mmvf_multi(blk_norm_, H, L.ffn_conv_proj, blk_dyn_, dyn_stride, H, dyn_stride, B,
                                           stream_);
        kernels::df2_conv(blk_norm_, blk_dyn_, dyn_stride, L.ffn_conv_base, nullptr, blk_conv_, B, H, group, stream_);
        kernels::rad_ops::quant_rows_q8_32(blk_conv_, H, B, H, blk_xq_, blk_xs_, nullptr, stream_);
        kernels::rad_ops::mxfp4_swiglu_gemv_q8(L.gate_up.codes, L.gate_up.scales, blk_xq_, blk_xs_, blk_glu_, FF, B, FF,
                                               H, stream_);
        kernels::rad_ops::quant_rows_q8_32(blk_glu_, FF, B, FF, blk_xq_, blk_xs_, nullptr, stream_);
        kernels::rad_ops::mxfp4_gemv_q8(L.down.codes, L.down.scales, blk_xq_, blk_xs_, blk_out_, H, B, H, FF, stream_);
        kernels::df2_conv(blk_out_, blk_dyn_ + half_dyn, dyn_stride, L.ffn_conv_base + static_cast<ptrdiff_t>(2 * H),
                          blk_h_, blk_h_, B, H, group, stream_);
    }

    const int n_pred = B - 1;
    kernels::rms_norm_rows(blk_h_ + H, final_norm_, 1, blk_final_, nullptr, H, n_pred, cfg_.eps, stream_);
    kernels::bf16_gemv_fp32_mmvf_multi(blk_final_, H, sel_proj_, blk_hp_, cfg_.rank, H, cfg_.rank, n_pred, stream_);

    if (draft_head_.codes != nullptr) {
        kernels::rad_ops::quant_rows_q8_32(blk_final_, H, n_pred, H, blk_xq_, blk_xs_, blk_xsum_, stream_);
        kernels::rad_ops::u2_affine_gemv_q8(draft_head_.codes, draft_head_.scale_f16, draft_head_.zero_u8, blk_xq_,
                                            blk_xs_, blk_xsum_, blk_logits_, draft_head_.rows, n_pred, draft_head_.rows,
                                            H, stream_);
        kernels::rad_ops::topk32(blk_logits_, draft_head_.rows, n_pred, blk_top_scratch_, blk_val32_, blk_tok32_,
                                 stream_);
        if (model_->rad_vhead() != nullptr && model_->rad_vhead_vrow() != nullptr) {
            kernels::rad_ops::vhead_rescore_top16(*model_->rad_vhead(), model_->rad_vhead_vrow(), blk_final_, H,
                                                  blk_tok32_, n_pred, blk_scores_, blk_ids_, blk_val32_,
                                                  blk_rescore_scratch_, stream_);
        } else {
            kernels::rad_ops::i8_head_rescore_top16(*model_->rad_i8_head(), blk_final_, H, blk_tok32_, n_pred,
                                                    blk_scores_, blk_ids_, blk_val32_, stream_);
        }
    } else if (model_->rad_vhead() != nullptr) {
        kernels::iqr::logits_vocab(*model_->rad_vhead(), blk_final_, H, n_pred, blk_logits_, cfg_.vocab,
                                   blk_rescore_scratch_, stream_);
        kernels::df2_topk(blk_logits_, cfg_.vocab, nullptr, n_pred, blk_top_scratch_, blk_scores_, blk_ids_, stream_);
    } else {
        kernels::iqr::logits_i8(*model_->rad_i8_head(), blk_final_, H, n_pred, blk_logits_, cfg_.vocab, stream_);
        kernels::df2_topk(blk_logits_, cfg_.vocab, nullptr, n_pred, blk_top_scratch_, blk_scores_, blk_ids_, stream_);
    }

    kernels::df2_select(blk_hp_, blk_scores_, blk_ids_, sel_pred_, sel_succ_, cfg_.rank, n_pred, anchor_, out_,
                        probabilities_, stream_, false, d_draw_, d_dists_);
}

void RadDflash2Runner::ensure_block_graph() {
    if (block_graph_ != nullptr || !block_warm_ || block_graph_failed_) return;
    if (!gpu::stream_sync(stream_) || !gpu::begin_capture(stream_)) {
        block_graph_failed_ = true;
        return;
    }
    bool ok = true;
    try {
        run_block();
    } catch (const std::exception&) {
        ok = false;
    }
    if (!ok || !gpu::end_capture(stream_, &block_graph_)) {
        if (!ok) gpu::abandon_capture(stream_);
        block_graph_ = nullptr;
        block_graph_failed_ = true;
    }
}

void RadDflash2Runner::ensure_context_graph(const float* taps, int rows) {
    if (rows < 1 || rows > cfg_.block) return;
    if (ctx_graph_taps_ != nullptr && ctx_graph_taps_ != taps) {
        for (auto*& g : context_graph_) {
            if (g) {
                gpu::graph_destroy(g);
                g = nullptr;
            }
        }
        std::fill(ctx_warm_.begin(), ctx_warm_.end(), false);
        std::fill(ctx_graph_failed_.begin(), ctx_graph_failed_.end(), false);
        ctx_graph_taps_ = nullptr;
    }
    const size_t ci = static_cast<size_t>(rows - 1);
    if (context_graph_[ci] != nullptr || !ctx_warm_[ci] || ctx_graph_failed_[ci]) return;
    if (!gpu::stream_sync(stream_) || !gpu::begin_capture(stream_)) {
        ctx_graph_failed_[ci] = true;
        return;
    }
    bool ok = true;
    try {
        run_context(taps, rows);
    } catch (const std::exception&) {
        ok = false;
    }
    if (ok && gpu::end_capture(stream_, &context_graph_[ci])) {
        ctx_graph_taps_ = taps;
    } else {
        if (!ok) gpu::abandon_capture(stream_);
        context_graph_[ci] = nullptr;
        ctx_graph_failed_[ci] = true;
    }
}

bool RadDflash2Runner::replay(const int8_t* q, const float* scales, const int32_t* positions, int rows,
                              std::string& err) {
    if (!loaded_ || !q || !scales || !positions || rows < 1 || rows > cfg_.block) {
        err = "rad dflash2: invalid replay";
        return false;
    }
    try {
        const OnDevice on(device_);
        const int H = cfg_.hidden;
        if (!stage_positions(positions, rows, h_ctx_pos_, h_ctx_rope_, ctx_positions_, ctx_rope_, err) ||
            !gpu::copy_async(ctx_q_, q, static_cast<size_t>(rows) * static_cast<size_t>(H), stream_, "rad df2 rep") ||
            !gpu::copy_async(ctx_scales_, scales, static_cast<size_t>(rows) * static_cast<size_t>(H / 512) * 4u,
                             stream_, "rad df2 rep s")) {
            gpu::stream_sync(stream_);
            err = "rad dflash2: replay staging";
            return false;
        }
        kernels::rad_ops::dequant_rows_i8_512(ctx_q_, ctx_scales_, rows, H, ctx_norm_, stream_);
        run_context_from_norm(rows);
        if (!gpu::stream_sync(stream_)) throw std::runtime_error("rad dflash2: replay sync");
        return true;
    } catch (const std::exception& e) {
        gpu::stream_sync(stream_);
        err = e.what();
        return false;
    }
}

bool RadDflash2Runner::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold, std::string& err) {
    std::string replay_error;
    auto restore = [&](const int32_t* pos, const int8_t* q, const float* scales, int rows, int32_t ep,
                       std::string& why) {
        return epoch(ep, why) && replay(q, scales, pos, rows, why);
    };
    if (!history_.begin_request(ids, n, resume, restore, cold, replay_error)) {
        err = replay_error;
        return false;
    }
    if (!replay_error.empty()) {
        std::fprintf(stderr, "xestrata rad-dflash2: %s: the ring starts over for this request\n", replay_error.c_str());
    }
    return epoch(history_.epoch(), err);
}

bool RadDflash2Runner::context(const float* taps, int64_t rows, int64_t pos0, std::string& err) {
    if (!loaded_ || !taps || rows < 0 || pos0 < 0 || pos0 > std::numeric_limits<int32_t>::max() - rows) {
        err = "rad dflash2: invalid context";
        return false;
    }
    if (rows == 0) return true;
    const int H = cfg_.hidden;
    const int KV = cfg_.kv_heads * cfg_.head_dim;
    const int B = cfg_.block;
    const int n_taps = static_cast<int>(cfg_.target_layers.size());
    try {
        // Batched prompt context path (rows >= 32): dequantize MXFP4 weights to FP16 and run shared prefill::Gemm::f16
        // so long prompts finish context projection in a few milliseconds on Arc, AMD, and NVIDIA GPUs alike.
        if (rows >= 32) {
            const OnDevice on(device_);
            size_t fb = 0, tb = 0;
            const bool have_mem = gpu::mem_info(&fb, &tb);
            const size_t w16_bytes = static_cast<size_t>(H) * static_cast<size_t>(H) * sizeof(uint16_t);
            const size_t per_row_bytes = static_cast<size_t>(H) * sizeof(uint16_t) +
                                         static_cast<size_t>(H) * sizeof(float) +
                                         static_cast<size_t>(2 * KV) * sizeof(float) + static_cast<size_t>(H) +
                                         static_cast<size_t>(H / 512) * sizeof(float) + sizeof(int32_t) +
                                         128u * sizeof(float);
            int64_t chunk = 0;
            for (int64_t cand :
                 {std::min<int64_t>(rows, 2048), std::min<int64_t>(rows, 512), std::min<int64_t>(rows, 128)}) {
                const size_t need = w16_bytes + static_cast<size_t>(cand) * per_row_bytes;
                if (!have_mem || fb >= need + (96ull << 20)) {
                    chunk = cand;
                    break;
                }
            }
            if (chunk >= 32) {
                if (!epoch(history_.epoch(), err)) return false;
                std::vector<void*> tmp_dev;
                auto free_tmp = [&] {
                    for (void* p : tmp_dev) gpu::free(p);
                    tmp_dev.clear();
                };
                auto alloc_tmp = [&](auto*& p, size_t n) -> bool {
                    using T = std::remove_pointer_t<std::decay_t<decltype(p)>>;
                    p = static_cast<T*>(gpu::alloc_device(n * sizeof(T)));
                    if (!p) return false;
                    tmp_dev.push_back(p);
                    return true;
                };
                uint16_t *w16 = nullptr, *x16 = nullptr;
                float *fc_buf = nullptr, *key_buf = nullptr, *val_buf = nullptr, *d_rope = nullptr, *s_buf = nullptr;
                int8_t* q_buf = nullptr;
                int32_t* d_pos = nullptr;
                const bool ok_alloc = alloc_tmp(w16, static_cast<size_t>(H) * static_cast<size_t>(H)) &&
                                      alloc_tmp(x16, static_cast<size_t>(chunk) * static_cast<size_t>(H)) &&
                                      alloc_tmp(fc_buf, static_cast<size_t>(chunk) * static_cast<size_t>(H)) &&
                                      alloc_tmp(key_buf, static_cast<size_t>(chunk) * static_cast<size_t>(KV)) &&
                                      alloc_tmp(val_buf, static_cast<size_t>(chunk) * static_cast<size_t>(KV)) &&
                                      alloc_tmp(q_buf, static_cast<size_t>(chunk) * static_cast<size_t>(H)) &&
                                      alloc_tmp(s_buf, static_cast<size_t>(chunk) * static_cast<size_t>(H / 512)) &&
                                      alloc_tmp(d_pos, static_cast<size_t>(chunk)) &&
                                      alloc_tmp(d_rope, static_cast<size_t>(chunk) * 128u);
                if (ok_alloc) {
                    try {
                        prefill::Gemm gm;
                        gm.init_external(stream_, w16, static_cast<int64_t>(H) * static_cast<int64_t>(H));
                        std::vector<int32_t> h_pos(static_cast<size_t>(chunk));
                        std::vector<float> h_rope(static_cast<size_t>(chunk) * 128u);
                        std::vector<int8_t> h_q(static_cast<size_t>(chunk) * static_cast<size_t>(H));
                        std::vector<float> h_s(static_cast<size_t>(chunk) * static_cast<size_t>(H / 512));
                        const int64_t taps_ld = static_cast<int64_t>(n_taps) * static_cast<int64_t>(H);
                        for (int64_t r0 = 0; r0 < rows; r0 += chunk) {
                            const int count = static_cast<int>(std::min<int64_t>(chunk, rows - r0));
                            for (int i = 0; i < count; ++i) h_pos[static_cast<size_t>(i)] = static_cast<int32_t>(pos0 + r0 + i);
                            kernels::df2_rope_table_cpu(h_pos.data(), count, cfg_.rope_theta, h_rope.data());
                            if (!gpu::copy_async(d_pos, h_pos.data(), static_cast<size_t>(count) * sizeof(int32_t),
                                                 stream_, "rad df2 bpos") ||
                                !gpu::copy_async(d_rope, h_rope.data(),
                                                 static_cast<size_t>(count) * 128u * sizeof(float), stream_,
                                                 "rad df2 brope")) {
                                throw std::runtime_error("rad dflash2: batch context staging");
                            }
                            const float* tap_rows = taps + static_cast<size_t>(r0) * static_cast<size_t>(taps_ld);
                            for (int tp = 0; tp < n_taps; ++tp) {
                                const int64_t col0 = static_cast<int64_t>(tp) * static_cast<int64_t>(H);
                                kernels::rad_ops::mxfp4_dequant_f16(fc_.codes, fc_.scales, H, H, w16, stream_, col0,
                                                                    taps_ld);
                                kernels::rad_ops::f32_to_f16_slice(tap_rows, taps_ld, col0, count, H, x16, stream_);
                                gm.f16(x16, w16, fc_buf, count, H, H, H, false, tp > 0);
                            }
                            kernels::rms_norm_rows(fc_buf, hidden_norm_, 1, fc_buf, nullptr, H, count, cfg_.eps,
                                                   stream_);
                            kernels::rad_ops::quant_rows_i8_512(fc_buf, count, H, q_buf, s_buf, stream_);
                            kernels::rad_ops::f32_to_f16_slice(fc_buf, H, 0, count, H, x16, stream_);
                            for (int i = 0; i < cfg_.layers; ++i) {
                                const LayerDev& L = layers_[static_cast<size_t>(i)];
                                kernels::rad_ops::mxfp4_dequant_f16(L.k.codes, L.k.scales, KV, H, w16, stream_);
                                gm.f16(x16, w16, key_buf, count, KV, H, KV, false, false);
                                kernels::rad_ops::mxfp4_dequant_f16(L.v.codes, L.v.scales, KV, H, w16, stream_);
                                gm.f16(x16, w16, val_buf, count, KV, H, KV, false, false);
                                kernels::df2_kv_ring(key_buf, val_buf, L.k_norm, d_pos, d_rope,
                                                     keys_[static_cast<size_t>(i)], values_[static_cast<size_t>(i)],
                                                     cfg_.slots, count, cfg_.kv_heads, cfg_.eps, stream_, tags_,
                                                     epoch_);
                            }
                            if (!gpu::copy_async(h_q.data(), q_buf, static_cast<size_t>(count) * static_cast<size_t>(H),
                                                 stream_, "rad df2 blog") ||
                                !gpu::copy_async(h_s.data(), s_buf,
                                                 static_cast<size_t>(count) * static_cast<size_t>(H / 512) * 4u,
                                                 stream_, "rad df2 blog s") ||
                                !gpu::stream_sync(stream_)) {
                                throw std::runtime_error("rad dflash2: batch context sync");
                            }
                            history_.commit(pos0 + r0, count, h_q.data(), h_s.data());
                        }
                        free_tmp();
                        return true;
                    } catch (...) {
                        gpu::stream_sync(stream_);
                        free_tmp();
                        throw;
                    }
                }
                free_tmp();
            }
        }

        // Fast graph-captured path for 1..B rows.
        if (rows >= 1 && rows <= B) {
            const OnDevice on(device_);
            if (!epoch(history_.epoch(), err)) return false;
            const int count = static_cast<int>(rows);
            const size_t ci = static_cast<size_t>(count - 1);
            ensure_context_graph(taps, count);
            int32_t cpos[kernels::kDf2Rows];
            for (int i = 0; i < count; ++i) cpos[i] = static_cast<int32_t>(pos0 + i);
            if (!stage_positions(cpos, count, h_ctx_pos_, h_ctx_rope_, ctx_positions_, ctx_rope_, err)) return false;
            if (context_graph_[ci] != nullptr) {
                if (!gpu::graph_launch(context_graph_[ci], stream_)) {
                    throw std::runtime_error("rad dflash2: context graph launch");
                }
            } else {
                run_context(taps, count);
                ctx_warm_[ci] = true;
                ctx_graph_taps_ = taps;
            }
            const size_t q_bytes = static_cast<size_t>(count) * static_cast<size_t>(H);
            const size_t s_bytes = static_cast<size_t>(count) * static_cast<size_t>(H / 512) * sizeof(float);
            if (!gpu::copy_async(h_log_q_, ctx_q_, q_bytes, stream_, "rad df2 log") ||
                !gpu::copy_async(h_log_scales_, ctx_scales_, s_bytes, stream_, "rad df2 log s") ||
                !gpu::stream_sync(stream_)) {
                throw std::runtime_error("rad dflash2: context sync");
            }
            history_.commit(pos0, count, h_log_q_, h_log_scales_);
            return true;
        }

        // Small multi-chunk fallback (B < rows < 32).
        const int64_t taps_ld = static_cast<int64_t>(n_taps) * static_cast<int64_t>(H);
        for (int64_t r0 = 0; r0 < rows; r0 += B) {
            const int count = static_cast<int>(std::min<int64_t>(B, rows - r0));
            if (!context(taps + static_cast<size_t>(r0) * static_cast<size_t>(taps_ld), count, pos0 + r0, err)) {
                return false;
            }
        }
        return true;
    } catch (const std::exception& e) {
        gpu::stream_sync(stream_);
        err = e.what();
        return false;
    }
}

bool RadDflash2Runner::draft(const float* taps, int rows, int64_t pos0, int32_t anchor, int32_t* drafts,
                             float* probabilities, std::string& err) {
    const int B = cfg_.block;
    if (rows < 1 || rows > B) {
        return context(taps, rows, pos0, err) && draft(anchor, pos0 + rows, drafts, probabilities, err);
    }
    if (!loaded_ || !taps || !drafts || !probabilities || pos0 < 0 ||
        pos0 > std::numeric_limits<int32_t>::max() - rows - B) {
        err = "rad dflash2: invalid draft";
        return false;
    }
    try {
        const OnDevice on(device_);
        const int H = cfg_.hidden;
        if (!epoch(history_.epoch(), err)) return false;
        const size_t ci = static_cast<size_t>(rows - 1);
        ensure_context_graph(taps, rows);
        ensure_block_graph();
        int32_t cpos[kernels::kDf2Rows], bpos[kernels::kDf2Rows];
        for (int i = 0; i < rows; ++i) cpos[i] = static_cast<int32_t>(pos0 + i);
        const int64_t bpos0 = pos0 + rows;
        for (int i = 0; i < B; ++i) bpos[i] = static_cast<int32_t>(bpos0 + i);
        *h_anchor_ = anchor;
        if (!model_->embed_token(anchor, h_emb_) ||
            !stage_positions(cpos, rows, h_ctx_pos_, h_ctx_rope_, ctx_positions_, ctx_rope_, err)) {
            throw std::runtime_error(err.empty() ? "rad dflash2: context staging" : err);
        }
        if (context_graph_[ci] != nullptr) {
            if (!gpu::graph_launch(context_graph_[ci], stream_)) {
                throw std::runtime_error("rad dflash2: context graph launch");
            }
        } else {
            run_context(taps, rows);
            ctx_warm_[ci] = true;
            ctx_graph_taps_ = taps;
        }
        const bool draw_on = coupled_draft_ && !draft_sp_.greedy && draft_sp_.temperature > 0.0f &&
                             draft_verify_traversal_active();
        *h_draw_ = kernels::make_df2_select_draw(draft_sp_, static_cast<uint64_t>(bpos0), cfg_.vocab, draw_on);
        const size_t q_bytes = static_cast<size_t>(rows) * static_cast<size_t>(H);
        const size_t s_bytes = static_cast<size_t>(rows) * static_cast<size_t>(H / 512) * sizeof(float);
        if (!gpu::copy_async(h_log_q_, ctx_q_, q_bytes, stream_, "rad df2 log") ||
            !gpu::copy_async(h_log_scales_, ctx_scales_, s_bytes, stream_, "rad df2 log s") ||
            !stage_positions(bpos, B, h_pos_, h_rope_, positions_, rope_, err) ||
            !gpu::copy_async(anchor_embedding_, h_emb_, static_cast<size_t>(H) * sizeof(float), stream_,
                             "rad df2 anchor") ||
            !gpu::copy_async(anchor_, h_anchor_, sizeof(anchor), stream_, "rad df2 anchor id") ||
            !gpu::copy_async(d_draw_, h_draw_, sizeof(*h_draw_), stream_, "rad df2 draw")) {
            throw std::runtime_error("rad dflash2: draft staging");
        }
        if (block_graph_ != nullptr) {
            if (!gpu::graph_launch(block_graph_, stream_)) throw std::runtime_error("rad dflash2: block graph launch");
        } else {
            run_block();
            block_warm_ = true;
        }
        if (!gpu::copy_async(h_out_, out_, static_cast<size_t>(B - 1) * sizeof(int32_t), stream_, "rad df2 out") ||
            !gpu::copy_async(h_prob_, probabilities_, static_cast<size_t>(B - 1) * sizeof(float), stream_,
                             "rad df2 prob") ||
            (draw_on && !gpu::copy_async(h_dists_, d_dists_, static_cast<size_t>(B - 1) * sizeof(*h_dists_), stream_,
                                         "rad df2 dists")) ||
            !gpu::stream_sync(stream_)) {
            throw std::runtime_error("rad dflash2: draft sync");
        }
        history_.commit(pos0, rows, h_log_q_, h_log_scales_);
        std::memcpy(drafts, h_out_, static_cast<size_t>(B - 1) * sizeof(int32_t));
        std::memcpy(probabilities, h_prob_, static_cast<size_t>(B - 1) * sizeof(float));
        n_draft_dists_ = 0;
        if (draw_on) {
            for (int i = 0; i < B - 1; ++i) {
                strata::spec::draft_dist_from_device(h_dists_[i], draft_dists_[i]);
                if (draft_dists_[i].status == 1 && i == n_draft_dists_) ++n_draft_dists_;
            }
        }
        return true;
    } catch (const std::exception& e) {
        gpu::stream_sync(stream_);
        err = e.what();
        return false;
    }
}

bool RadDflash2Runner::draft(int32_t anchor, int64_t position, int32_t* drafts, float* probabilities,
                             std::string& err) {
    const int B = cfg_.block;
    if (!loaded_ || !drafts || !probabilities || position < 0 || position > std::numeric_limits<int32_t>::max() - B) {
        err = "rad dflash2: invalid draft";
        return false;
    }
    try {
        const OnDevice on(device_);
        const int H = cfg_.hidden;
        if (!epoch(history_.epoch(), err)) return false;
        ensure_block_graph();
        int32_t positions[kernels::kDf2Rows];
        for (int i = 0; i < B; ++i) positions[i] = static_cast<int32_t>(position + i);
        *h_anchor_ = anchor;
        const bool draw_on = coupled_draft_ && !draft_sp_.greedy && draft_sp_.temperature > 0.0f &&
                             draft_verify_traversal_active();
        *h_draw_ = kernels::make_df2_select_draw(draft_sp_, static_cast<uint64_t>(position), cfg_.vocab, draw_on);
        if (!model_->embed_token(anchor, h_emb_) ||
            !stage_positions(positions, B, h_pos_, h_rope_, positions_, rope_, err) ||
            !gpu::copy_async(anchor_embedding_, h_emb_, static_cast<size_t>(H) * sizeof(float), stream_,
                             "rad df2 anchor") ||
            !gpu::copy_async(anchor_, h_anchor_, sizeof(anchor), stream_, "rad df2 anchor id") ||
            !gpu::copy_async(d_draw_, h_draw_, sizeof(*h_draw_), stream_, "rad df2 draw")) {
            throw std::runtime_error("rad dflash2: anchor staging");
        }
        if (block_graph_ != nullptr) {
            if (!gpu::graph_launch(block_graph_, stream_)) throw std::runtime_error("rad dflash2: block graph launch");
        } else {
            run_block();
            block_warm_ = true;
        }
        if (!gpu::copy_async(h_out_, out_, static_cast<size_t>(B - 1) * sizeof(int32_t), stream_, "rad df2 out") ||
            !gpu::copy_async(h_prob_, probabilities_, static_cast<size_t>(B - 1) * sizeof(float), stream_,
                             "rad df2 prob") ||
            (draw_on && !gpu::copy_async(h_dists_, d_dists_, static_cast<size_t>(B - 1) * sizeof(*h_dists_), stream_,
                                         "rad df2 dists")) ||
            !gpu::stream_sync(stream_)) {
            throw std::runtime_error("rad dflash2: draft sync");
        }
        std::memcpy(drafts, h_out_, static_cast<size_t>(B - 1) * sizeof(int32_t));
        std::memcpy(probabilities, h_prob_, static_cast<size_t>(B - 1) * sizeof(float));
        n_draft_dists_ = 0;
        if (draw_on) {
            for (int i = 0; i < B - 1; ++i) {
                strata::spec::draft_dist_from_device(h_dists_[i], draft_dists_[i]);
                if (draft_dists_[i].status == 1 && i == n_draft_dists_) ++n_draft_dists_;
            }
        }
        return true;
    } catch (const std::exception& e) {
        gpu::stream_sync(stream_);
        err = e.what();
        return false;
    }
}

}  // namespace strata::core
