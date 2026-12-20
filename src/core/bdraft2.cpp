// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted load_bdraft to use the target model's output head, including GGUF weights.
// The YASAKANI block drafter's weights (engine35.cpp's load_bdraft, written anew).
#include "strata/core/bdraft2.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/xmx_gemm.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace strata::core {
namespace {
using strata::kernels::YsknDev;
using strata::yskn::Container;
using strata::yskn::TensorDesc;
using strata::yskn::VectorDesc;

const TensorDesc& find_tensor(const Container& c, const std::string& name, int rows, int cols) {
    const TensorDesc* t = c.find_tensor(name);
    if (!t || t->role != "draft" || t->rows != rows || t->cols != cols || t->has_rot_out)
        throw std::runtime_error("bdraft2: missing or incompatible matrix " + name);
    return *t;
}
const VectorDesc& find_vec(const Container& c, const std::string& name, int64_t n) {
    const VectorDesc* v = c.find_vector(name);
    if (!v || v->n != n || v->dtype != "bf16")
        throw std::runtime_error("bdraft2: missing or incompatible vector " + name);
    return *v;
}
int draft_workers(int rows, int cols, int64_t lanes) {
    const int G = cols / strata::yskn::kGroup;
    return std::clamp((int) std::max<int64_t>(1, (lanes + rows - 1) / rows), 1, G);
}
}  // namespace

Bdraft2Weights::~Bdraft2Weights() { release(); }

void Bdraft2Weights::release() {
    head_.release();
    if (device_ >= 0) {
        const OnDevice on(device_);
        for (void* p : allocations_) gpu::free(p);
    }
    allocations_.clear(); matrices_.clear(); vectors_.clear(); container_.reset();
    device_ = -1; bytes_ = 0; scratch_bytes_ = 0;
    full_head_ = {}; head_mode_ = HeadMode::Auto; probe_shead_ = false;
}

bool Bdraft2Weights::load(const std::string& path, const std::string& head, int device, int target_hidden,
                          int target_layers, int target_vocab, std::string& err, bool head_optional,
                          uint64_t head_keep_free) {
    release();
    try {
        auto c = std::make_unique<Container>(path);
        const auto& m = c->model();
        if (device < 0 || m.arch != "bdraft2" || m.layers != 5 || m.hidden != target_hidden || m.hidden != 5120 ||
            m.ffn != 17408 || m.heads != 32 || m.kv_heads != 8 || m.head_dim != 128 || m.vocab != target_vocab ||
            m.block != 8 || m.window != 2048 || m.top_k != 16 || m.rank != 256 || m.mask_token >= m.vocab ||
            m.target_layers.size() != 5 || !std::is_sorted(m.target_layers.begin(), m.target_layers.end()) ||
            std::adjacent_find(m.target_layers.begin(), m.target_layers.end()) != m.target_layers.end() ||
            m.target_layers.back() >= target_layers)
            throw std::runtime_error("bdraft2: incompatible target or drafter geometry");
        std::vector<const TensorDesc*> ts;
        std::vector<const VectorDesc*> vs;
        auto add_t = [&](const std::string& name, int r, int k) { ts.push_back(&find_tensor(*c, name, r, k)); };
        auto add_v = [&](const std::string& name, int64_t n) { vs.push_back(&find_vec(*c, name, n)); };
        add_t("bdraft2.fc", m.hidden, 5 * m.hidden);
        add_v("bdraft2.hidden_norm", m.hidden); add_v("bdraft2.norm", m.hidden);
        for (int i = 0; i < m.layers; ++i) {
            const std::string p = "bdraft2.layers." + std::to_string(i) + ".";
            add_t(p + "q", m.heads * m.head_dim, m.hidden);
            add_t(p + "k", m.kv_heads * m.head_dim, m.hidden);
            add_t(p + "v", m.kv_heads * m.head_dim, m.hidden);
            add_t(p + "o", m.hidden, m.heads * m.head_dim);
            add_t(p + "gate", m.ffn, m.hidden); add_t(p + "up", m.ffn, m.hidden); add_t(p + "down", m.hidden, m.ffn);
            add_t(p + "akp", m.hidden / 4, m.hidden); add_t(p + "mkp", m.hidden / 4, m.hidden);
            add_v(p + "ln1", m.hidden); add_v(p + "ln2", m.hidden);
            add_v(p + "q_norm", m.head_dim); add_v(p + "k_norm", m.head_dim);
            add_v(p + "abase", (int64_t) 4 * m.hidden); add_v(p + "mbase", (int64_t) 4 * m.hidden);
        }
        const auto& rotation = find_tensor(*c, "bdraft2.layers.0.k", m.kv_heads * m.head_dim, m.hidden).rot_in;
        for (int i = 0; i < m.layers; ++i) {
            const std::string p = "bdraft2.layers." + std::to_string(i) + ".";
            for (const char* name : {"k", "v"}) {
                const auto& r = find_tensor(*c, p + name, m.kv_heads * m.head_dim, m.hidden).rot_in;
                if (r.rule != rotation.rule || r.sign_seed != rotation.sign_seed || r.sign_offset != rotation.sign_offset)
                    throw std::runtime_error("bdraft2: context projections have different input rotations");
            }
        }
        add_v("bdraft2.sel.hp", (int64_t) m.rank * m.hidden);
        add_v("bdraft2.sel.pred", (int64_t) m.vocab * m.rank);
        add_v("bdraft2.sel.succ", (int64_t) m.vocab * m.rank);
        device_ = device;
        const OnDevice on(device_);
        const int64_t lanes =
            (int64_t) Runtime::get().device().get_info<sycl::info::device::max_compute_units>() * 256;
        auto put = [&](const void* data, size_t n) -> void* {
            void* p = gpu::alloc_device(n);
            if (!p) throw std::runtime_error("bdraft2: device allocation failed");
            allocations_.push_back(p); bytes_ += n;
            if (!gpu::copy(p, data, n)) throw std::runtime_error("bdraft2: device copy failed");
            return p;
        };
        using SignKey = std::tuple<std::string, uint64_t, uint64_t, int>;
        std::map<SignKey, const int8_t*> sign_cache;
        for (const TensorDesc* t : ts) {
            YsknDev d;
            d.rows = t->physical_rows; d.rows_used = t->rows; d.cols = t->cols; d.bits = t->bits;
            d.n_workers = draft_workers(d.rows, d.cols, lanes);
            std::vector<uint16_t> lut8;
            std::vector<float> tau;
            strata::yskn::lut8_tau(*c, *t, lut8, tau);
            auto words = strata::yskn::device_order(*c, *t);
            d.lno_packed =
                strata::kernels::yskn_pack_lno_if_preferred(words.data(), words.size(), d.rows, d.cols, d.bits, nullptr);
            d.words = static_cast<const uint32_t*>(put(words.data(), words.size() * sizeof(uint32_t)));
            d.lut8 = static_cast<const uint16_t*>(put(lut8.data(), lut8.size() * sizeof(uint16_t)));
            d.tau = static_cast<const float*>(put(tau.data(), tau.size() * sizeof(float)));
            const bool is_ctx = t->name == "bdraft2.fc" ||
                                (t->name.size() >= 2 && (t->name.compare(t->name.size() - 2, 2, ".k") == 0 ||
                                                         t->name.compare(t->name.size() - 2, 2, ".v") == 0));
            if (is_ctx) {
                d.lut16 = static_cast<const uint16_t*>(put(c->lut16(*t), (size_t) strata::yskn::kStates * 4));
                d.scale16 = static_cast<const uint16_t*>(put(c->scale16(*t), (size_t) d.rows * 2));
            }
            const SignKey sk{t->rot_in.rule, t->rot_in.sign_seed, t->rot_in.sign_offset, d.cols};
            if (const auto it = sign_cache.find(sk); it != sign_cache.end()) {
                d.sign_in = it->second;
            } else {
                const auto signs = strata::yskn::sign_stream(t->rot_in.rule, t->rot_in.sign_seed, t->rot_in.sign_offset,
                                                             (size_t) d.cols);
                d.sign_in = static_cast<const int8_t*>(put(signs.data(), signs.size()));
                sign_cache.emplace(sk, d.sign_in);
            }
            scratch_bytes_ = std::max(scratch_bytes_, strata::kernels::yskn_scratch_bytes(d, m.block));
            matrices_.emplace(t->name, d);
        }
        for (const VectorDesc* v : vs) {
            const auto* data = reinterpret_cast<const uint16_t*>(c->at(v->off, (uint64_t) v->n * 2));
            if (v->name.find("bdraft2.sel.") == 0) {
                vectors_.emplace(v->name, put(data, (size_t) v->n * 2));
            } else {
                std::vector<float> f((size_t) v->n);
                for (size_t i = 0; i < f.size(); ++i) f[i] = strata::kernels::f32_from_bf16(data[i]);
                vectors_.emplace(v->name, put(f.data(), f.size() * sizeof(float)));
            }
        }
        if (!head.empty()) {
            bool try_head = true;
            if (head_optional) {
                size_t fb = 0, tb = 0;
                gpu::mem_info(&fb, &tb);
                std::error_code ec;
                const uint64_t fsz = std::filesystem::file_size(head, ec);
                const uint64_t need = (ec ? 0 : fsz) + (128ull << 20) + head_keep_free;
                if (fb < need) {
                    std::fprintf(stderr, "xestrata bdraft2: SHEAD needs ~%llu MiB (+%llu MiB reserve) with %llu MiB "
                                         "free; using the target's output head\n",
                                 (unsigned long long) ((fsz + (128ull << 20)) >> 20),
                                 (unsigned long long) (head_keep_free >> 20), (unsigned long long) (fb >> 20));
                    try_head = false;
                }
            }
            if (try_head) {
                std::string head_err;
                if (!head_.load(head, device, m.vocab, m.hidden, m.block - 1, head_err)) {
                    if (head_optional) {
                        std::fprintf(stderr, "xestrata bdraft2: SHEAD skipped (%s); using the target's output head\n",
                                     head_err.c_str());
                    } else {
                        throw std::runtime_error(head_err);
                    }
                }
            }
        }
        container_ = std::move(c);
        return true;
    } catch (const std::exception& e) {
        err = e.what(); release(); return false;
    }
}

void Bdraft2Weights::project(const std::string& name, const float* x, int rows, float* y, void* scratch, void* stream) const {
    if (!loaded() || rows < 1 || rows > model().block) throw std::invalid_argument("bdraft2: invalid projection rows");
    const OnDevice on(device_);
    const auto& w = matrix(name);
    strata::kernels::yskn_proj(w, x, w.cols, rows, y, w.rows_used, scratch, stream);
}

void Bdraft2Weights::context(const float* taps, int rows, const int32_t* positions, const float* rope, float* const* keys,
                             float* const* values, int slots, int64_t* tag, const int32_t* epoch,
                             const ContextWorkspace& work, void* stream) const {
    if (!loaded() || rows < 1 || rows > model().block || !taps || !work.fc || !work.normalized || !work.quantized ||
        !work.scales || !work.projection)
        throw std::invalid_argument("bdraft2: invalid context arguments");
    const OnDevice on(device_);
    project("bdraft2.fc", taps, rows, work.fc, work.projection, stream);
    strata::kernels::rms_norm_rows(work.fc, static_cast<const float*>(vector("bdraft2.hidden_norm")), 1, work.normalized,
                                  nullptr, model().hidden, rows, model().eps, stream);
    const auto& first = matrix("bdraft2.layers.0.k");
    strata::kernels::yskn_act(first, work.normalized, model().hidden, rows, work.quantized, work.scales, stream);
    context_replay(work.quantized, work.scales, rows, positions, rope, keys, values, slots, tag, epoch, work, stream);
}

void Bdraft2Weights::context_batch(const float* taps, int rows, const int32_t* positions, const float* rope,
                                   float* const* keys, float* const* values, int slots, int64_t* tag,
                                   const int32_t* epoch, const BatchContextWorkspace& work, void* stream) const {
    if (!loaded() || rows < 1 || !taps || !positions || !rope || !keys || !values || slots < model().window ||
        !work.w16 || !work.x16 || !work.fc || !work.key || !work.value || !work.quantized || !work.scales ||
        ((tag == nullptr) != (epoch == nullptr)))
        throw std::invalid_argument("bdraft2: invalid batch context arguments");
    for (int i = 0; i < model().layers; ++i)
        if (!keys[i] || !values[i]) throw std::invalid_argument("bdraft2: missing context ring");
    const OnDevice on(device_);
    const int H = model().hidden, KV = model().kv_heads * model().head_dim;
    const auto& w_fc = matrix("bdraft2.fc");
    for (int tap = 0; tap < 5; ++tap) {
        const int col0 = tap * H;
        strata::kernels::yskn_dequant_f16_slice(w_fc, col0, H, work.w16, stream);
        strata::kernels::yskn_rotate_in_f32_to_f16(w_fc, taps, (int64_t) 5 * H, col0, H, rows, work.x16, stream);
        strata::kernels::xmx_gemm(strata::kernels::XmxType::f16, work.x16, work.w16, work.fc, rows, H, H, H, stream,
                                  tap > 0);
    }
    strata::kernels::rms_norm_rows(work.fc, static_cast<const float*>(vector("bdraft2.hidden_norm")), 1, work.fc,
                                   nullptr, H, rows, model().eps, stream);
    const auto& first = matrix("bdraft2.layers.0.k");
    strata::kernels::yskn_act(first, work.fc, H, rows, work.quantized, work.scales, stream);
    strata::kernels::yskn_rotate_in_f32_to_f16(first, work.fc, H, 0, H, rows, work.x16, stream);
    for (int i = 0; i < model().layers; ++i) {
        const std::string p = "bdraft2.layers." + std::to_string(i) + ".";
        const auto& wk = matrix(p + "k");
        const auto& wv = matrix(p + "v");
        strata::kernels::yskn_dequant_f16(wk, work.w16, stream);
        strata::kernels::xmx_gemm(strata::kernels::XmxType::f16, work.x16, work.w16, work.key, rows, KV, H, KV, stream,
                                  false);
        strata::kernels::yskn_dequant_f16(wv, work.w16, stream);
        strata::kernels::xmx_gemm(strata::kernels::XmxType::f16, work.x16, work.w16, work.value, rows, KV, H, KV, stream,
                                  false);
        strata::kernels::df2_kv_ring(work.key, work.value, static_cast<const float*>(vector(p + "k_norm")), positions,
                                     rope, keys[i], values[i], slots, rows, model().kv_heads, model().eps, stream, tag,
                                     epoch);
    }
}

void Bdraft2Weights::context_replay(const int8_t* quantized, const float* scales, int rows, const int32_t* positions,
                                    const float* rope, float* const* keys, float* const* values, int slots, int64_t* tag,
                                    const int32_t* epoch, const ContextWorkspace& work, void* stream) const {
    if (!loaded() || rows < 1 || rows > model().block || !quantized || !scales || !positions || !rope || !keys || !values ||
        slots < model().window || !work.key || !work.value || !work.projection || ((tag == nullptr) != (epoch == nullptr)))
        throw std::invalid_argument("bdraft2: invalid context replay arguments");
    for (int i = 0; i < model().layers; ++i)
        if (!keys[i] || !values[i]) throw std::invalid_argument("bdraft2: missing context ring");
    const OnDevice on(device_);
    for (int i = 0; i < model().layers; ++i) {
        const std::string p = "bdraft2.layers." + std::to_string(i) + ".";
        auto proj = [&](const char* name, float* out) {
            const auto& w = matrix(p + name);
            auto* partial = static_cast<int64_t*>(work.projection);
            strata::kernels::yskn_gemv_auto(w, quantized, scales, rows, partial, stream);
            strata::kernels::yskn_finish(w, partial, scales, rows, out, w.rows_used, stream);
        };
        proj("k", work.key); proj("v", work.value);
        strata::kernels::df2_kv_ring(work.key, work.value, static_cast<const float*>(vector(p + "k_norm")), positions,
                                     rope, keys[i], values[i], slots, rows, model().kv_heads, model().eps, stream, tag, epoch);
    }
}

void Bdraft2Weights::block(const float* anchor_embedding, const float* mask_embedding, const int32_t* anchor,
                           const int32_t* anchor_pos, const float* rope, float* const* keys, float* const* values,
                           int slots, const int64_t* tag, const int32_t* epoch, const BlockWorkspace& w, int32_t* out,
                           float* probabilities, void* stream) {
    if (!loaded() || !anchor_embedding || !mask_embedding || !anchor || !anchor_pos || !rope || !keys || !values ||
        slots < model().window || ((tag == nullptr) != (epoch == nullptr)) || !w.h || !w.normalized || !w.conv ||
        !w.dynamic || !w.output || !w.q || !w.qnorm || !w.k || !w.knorm || !w.v || !w.attention || !w.gate || !w.up ||
        !w.glu || !w.final || !w.hp || !w.part || !w.scores || !w.ids || !w.projection || !out || !probabilities)
        throw std::invalid_argument("bdraft2: invalid block arguments");
    for (int i = 0; i < model().layers; ++i)
        if (!keys[i] || !values[i]) throw std::invalid_argument("bdraft2: missing block ring");
    const OnDevice on(device_);
    const int B = model().block, H = model().hidden, group = 16, dyn_stride = 4 * H / group;
    strata::kernels::df2_embed_rows(anchor_embedding, mask_embedding, w.h, H, B, stream);
    for (int i = 0; i < model().layers; ++i) {
        const std::string p = "bdraft2.layers." + std::to_string(i) + ".";
        const auto* abase = static_cast<const float*>(vector(p + "abase"));
        const auto* mbase = static_cast<const float*>(vector(p + "mbase"));
        auto norm = [&](const char* name) {
            strata::kernels::rms_norm_rows(w.h, static_cast<const float*>(vector(p + name)), 1, w.normalized, nullptr,
                                          H, B, model().eps, stream);
        };
        auto proj = [&](const char* name, const float* x, float* y) { project(p + name, x, B, y, w.projection, stream); };
        auto proj_shared = [&](const float* x, std::initializer_list<std::pair<const char*, float*>> outs) {
            const int8_t* last_si = nullptr;
            const int32_t* last_pi = nullptr;
            int last_cols = 0;
            for (const auto& [name, y] : outs) {
                const auto& wm = matrix(p + name);
                const auto s = strata::kernels::yskn_scratch_parts(wm, w.projection);
                if (wm.sign_in != last_si || wm.perm_in != last_pi || wm.cols != last_cols) {
                    strata::kernels::yskn_act(wm, x, wm.cols, B, s.xq, s.alpha, stream);
                    last_si = wm.sign_in; last_pi = wm.perm_in; last_cols = wm.cols;
                }
                strata::kernels::yskn_gemv_auto(wm, s.xq, s.alpha, B, s.part, stream);
                strata::kernels::yskn_finish(wm, s.part, s.alpha, B, y, wm.rows_used, stream);
            }
        };
        norm("ln1");
        proj("akp", w.normalized, w.dynamic);
        strata::kernels::df2_conv(w.normalized, w.dynamic, dyn_stride, abase, nullptr, w.conv, B, H, group, stream);
        proj_shared(w.conv, {{"q", w.q}, {"k", w.k}, {"v", w.v}});
        strata::kernels::df2_norm_rope_qk(w.q, w.k, static_cast<const float*>(vector(p + "q_norm")),
                                         static_cast<const float*>(vector(p + "k_norm")), rope, w.qnorm, w.knorm,
                                         B, model().heads, model().kv_heads, model().eps, stream);
        strata::kernels::df2_attention_f32(w.qnorm, keys[i], values[i], w.knorm, w.v, anchor_pos, slots, model().window,
                                           w.part, w.attention, stream, tag, epoch);
        proj("o", w.attention, w.output);
        strata::kernels::df2_conv(w.output, w.dynamic + 2 * H / group, dyn_stride, abase + (ptrdiff_t) 2 * H, w.h, w.h,
                                  B, H, group, stream);
        norm("ln2");
        proj("mkp", w.normalized, w.dynamic);
        strata::kernels::df2_conv(w.normalized, w.dynamic, dyn_stride, mbase, nullptr, w.conv, B, H, group, stream);
        {
            const auto& wg = matrix(p + "gate");
            const auto& wu = matrix(p + "up");
            const auto& wd = matrix(p + "down");
            if (wu.perm_out == nullptr && wd.perm_in == nullptr && wu.rows == wu.rows_used && wu.rows == wd.cols) {
                const auto sg = strata::kernels::yskn_scratch_parts(wg, w.projection);
                strata::kernels::yskn_act(wg, w.conv, wg.cols, B, sg.xq, sg.alpha, stream);
                strata::kernels::yskn_gemv_auto(wg, sg.xq, sg.alpha, B, sg.part, stream);
                strata::kernels::yskn_finish(wg, sg.part, sg.alpha, B, w.gate, wg.rows_used, stream);
                const auto su = strata::kernels::yskn_scratch_parts(wu, w.projection);
                if (wu.sign_in != wg.sign_in || wu.perm_in != wg.perm_in || wu.cols != wg.cols)
                    strata::kernels::yskn_act(wu, w.conv, wu.cols, B, su.xq, su.alpha, stream);
                strata::kernels::yskn_gemv_auto(wu, su.xq, su.alpha, B, su.part, stream);
                // w.up ([B, FF] FP32) is unused in the fused path and holds xq_down + alpha_down without aliasing w.projection
                auto* tmp = reinterpret_cast<uint8_t*>(w.up);
                const size_t xq_bytes = (((size_t) B * (size_t) wd.cols) + 255) / 256 * 256;
                auto* xq_d = reinterpret_cast<int8_t*>(tmp);
                auto* alpha_d = reinterpret_cast<float*>(tmp + xq_bytes);
                strata::kernels::yskn_finish_swiglu_act(wu, su.part, su.alpha, w.gate, model().ffn, wd, B, xq_d,
                                                        alpha_d, stream);
                const auto sd = strata::kernels::yskn_scratch_parts(wd, w.projection);
                strata::kernels::yskn_gemv_auto(wd, xq_d, alpha_d, B, sd.part, stream);
                strata::kernels::yskn_finish(wd, sd.part, alpha_d, B, w.output, wd.rows_used, stream);
            } else {
                proj_shared(w.conv, {{"gate", w.gate}, {"up", w.up}});
                strata::kernels::native_swiglu_f32(w.gate, w.up, w.glu, model().ffn, B, stream);
                proj("down", w.glu, w.output);
            }
        }
        strata::kernels::df2_conv(w.output, w.dynamic + 2 * H / group, dyn_stride, mbase + (ptrdiff_t) 2 * H, w.h, w.h,
                                  B, H, group, stream);
    }
    strata::kernels::rms_norm_rows(w.h + H, static_cast<const float*>(vector("bdraft2.norm")), 1, w.final, nullptr,
                                  H, B - 1, model().eps, stream);
    select(w.final, B - 1, anchor, w.hp, w.ids, w.scores, out, probabilities, stream, w.draw, w.out_dists);
}

bool Bdraft2Weights::release_shead(std::string& err) {
    if (uses_shead()) { err = "bdraft2: cannot release the selected SHEAD"; return false; }
    head_.release();
    return true;
}

void Bdraft2Weights::top512(const float* h, int rows, int32_t* ids, float* values, void* stream) {
    head_.top512(h, rows, ids, values, stream);
}

void Bdraft2Weights::select(const float* h, int rows, const int32_t* anchor, float* hp, int32_t* ids, float* values,
                            int32_t* out, float* probabilities, void* stream,
                            const strata::kernels::Df2SelectDraw* draw, strata::spec::DraftDeviceOut* out_dists) {
    if (!loaded() || rows < 1 || rows >= model().block || !h || !anchor || !hp || !ids || !values || !out || !probabilities)
        throw std::invalid_argument("bdraft2: invalid selector arguments");
    const OnDevice on(device_);
    const auto* w = static_cast<const uint16_t*>(vector("bdraft2.sel.hp"));
    const auto* pred = static_cast<const uint16_t*>(vector("bdraft2.sel.pred"));
    const auto* succ = static_cast<const uint16_t*>(vector("bdraft2.sel.succ"));
    strata::kernels::bf16_gemv_fp32_mmvf_multi(h, model().hidden, w, hp, model().rank, model().hidden, model().rank,
                                              rows, stream);
    if (uses_shead()) {
        if (!head_.loaded()) throw std::runtime_error("bdraft2: SHEAD was selected but not loaded");
        head_.top512(h, rows, ids, values, stream);
    } else {
        const auto& full = full_head_;
        if (full.weights != nullptr) {
            if (!full.projection || !full.logits || !full.top_scratch ||
                full.weights->cols != model().hidden || full.weights->rows_used != model().vocab)
                throw std::runtime_error("bdraft2: the full target head and its scratch are required");
            strata::kernels::yskn_proj(*full.weights, h, model().hidden, rows, full.logits, model().vocab,
                                       full.projection, stream);
            strata::kernels::df2_topk(full.logits, model().vocab, nullptr, rows, full.top_scratch, values, ids, stream);
        } else if (full.raw_rows != nullptr) {
            if (!full.logits || !full.top_scratch || full.raw_n_in != model().hidden || full.raw_n_rows <= 0)
                throw std::runtime_error("bdraft2: the full target head and its scratch are required");
            if (full.raw_type == 30) {
                strata::kernels::bf16_gemv_fp32_mmvf_multi(h, full.raw_n_in,
                                                           static_cast<const uint16_t*>(full.raw_rows), full.logits,
                                                           full.raw_n_rows, full.raw_n_in, full.raw_n_rows, rows,
                                                           stream);
            } else if (full.raw_type == 0) {
                strata::kernels::f32_gemv_fp32_mmvf_multi(h, full.raw_n_in, static_cast<const float*>(full.raw_rows),
                                                          full.logits, full.raw_n_rows, full.raw_n_in, full.raw_n_rows,
                                                          rows, stream);
            } else {
                if (!full.projection)
                    throw std::runtime_error("bdraft2: the full target head q8_1 scratch is required");
                strata::kernels::quantize_q8_1(h, static_cast<uint8_t*>(full.projection), full.raw_n_in, rows,
                                               strata::kernels::Q81Rule::Decode, stream);
                strata::kernels::native_mmvq(full.raw_type, full.raw_rows, full.projection, full.logits, full.raw_n_in,
                                             full.raw_n_rows, rows, stream);
            }
            strata::kernels::df2_topk(full.logits, full.raw_n_rows, full.vocab_dev, rows, full.top_scratch, values,
                                      ids, stream);
        } else {
            throw std::runtime_error("bdraft2: the full target head and its scratch are required");
        }
    }
    strata::kernels::df2_select(hp, values, ids, pred, succ, model().rank, rows, anchor, out, probabilities, stream,
                                false, draw, out_dists);
}

}  // namespace strata::core
