// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/p_h3_image_trainer.cpp - see include/strata/image/p_h3_image_trainer.hpp.
#include "strata/image/p_h3_image_trainer.hpp"

#include "dit_rows.hpp"

#include "strata/core/gpu.hpp"
#include "strata/image/comfy_quant_file.hpp"
#include "strata/image/image_lora.hpp"
#include "strata/image/lora_names.hpp"
#include "strata/image/p_h3_image_dit.hpp"
#include "strata/image/p_h3_image_train.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/image/qi_stream.hpp"
#include "strata/image/safetensors.hpp"
#include "strata/image/train_trainer.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::image {

namespace gpu = strata::gpu;

namespace p_h3_image_trainer_detail {

constexpr int64_t kC = PH3ImageDit::kHidden;          // 5376
constexpr int64_t kD = PH3ImageDit::kInner;           // 7168
constexpr int64_t kH = PH3ImageDit::kHeads;           // 56
constexpr int64_t kHd = PH3ImageDit::kHeadDim;        // 128
constexpr int64_t kNRot = PH3ImageDit::kNRot;         // 96
constexpr int64_t kF = PH3ImageDit::kInter;           // 14336
constexpr int64_t kTextDim = PH3ImageDit::kTextDim;   // 5120
constexpr int64_t kVidPatch = PH3ImageDit::kVideoPatchDim;   // 96
constexpr int64_t kAudCh = PH3ImageDit::kAudioCh;            // 32
constexpr int64_t kAudRows = PH3ImageDit::kAudioRows;        // 4
constexpr int64_t kRefHeads = kC / kHd;                      // 42
constexpr float kEps = PH3ImageDit::kEps;                    // 1e-5f

static_assert(std::size(lora::kPH3ImageBlock) == kPH3Products);

constexpr uint64_t align256(uint64_t x) { return (x + 255u) & ~uint64_t{255u}; }

struct Dense {
    uint16_t* w = nullptr;
    float* b = nullptr;
    int64_t N = 0, K = 0;
};

void read_f32_or_bf16(const ComfyQuantFile& f, const std::string& name, std::vector<float>& out) {
    const SafeTensor* t = f.tensors().find(name);
    if (t == nullptr) throw std::runtime_error("p-h3-image training: missing tensor " + name);
    out.resize((size_t) t->elements());
    if (t->dtype == "F32") {
        if (!f.f32(name, out.data())) throw std::runtime_error("p-h3-image training: read f32 " + name);
    } else if (t->dtype == "BF16") {
        if (!f.bf16(name, out.data())) throw std::runtime_error("p-h3-image training: read bf16 " + name);
    } else {
        throw std::runtime_error("p-h3-image training: unsupported dtype " + t->dtype + " for " + name);
    }
}

std::vector<uint16_t> read_f16_mat(const ComfyQuantFile& f, const std::string& name, int64_t& N, int64_t& K) {
    const SafeTensor* t = f.tensors().find(name);
    if (t == nullptr || t->shape.size() != 2)
        throw std::runtime_error("p-h3-image training: expected 2D tensor " + name);
    N = t->shape[0];
    K = t->shape[1];
    std::vector<float> tmp;
    read_f32_or_bf16(f, name, tmp);
    std::vector<uint16_t> h((size_t) (N * K));
    for (int64_t i = 0; i < N * K; ++i) h[(size_t) i] = kernels::f16_from_f32(tmp[(size_t) i]);
    return h;
}

std::vector<double> axis_from_sqrt_area(int64_t dim, int64_t patch, double sqrt_area) {
    const double ratio = (double) dim / sqrt_area;
    const int64_t n = dim / patch;
    std::vector<double> out((size_t) n);
    for (int64_t i = 0; i < n; ++i)
        out[(size_t) i] = ((double) i * (ratio / (double) n) + (1.0 - ratio) * 0.5) * 32.0;
    return out;
}

void negate_f32(const float* in, int64_t n, float* out, void* s) {
    dit_rows::q_of(s).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { out[id[0]] = -in[id[0]]; });
}

void scale_f32(float* x, int64_t n, float a, void* s) {
    dit_rows::q_of(s).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { x[id[0]] *= a; });
}

void mix_noise(const float* x0, const float* eps, float sigma, int64_t n, float* xt, void* s) {
    const float a = 1.f - sigma;
    dit_rows::q_of(s).parallel_for(sycl::range<1>((size_t) n),
                                   [=](sycl::id<1> id) { xt[id[0]] = a * x0[id[0]] + sigma * eps[id[0]]; });
}

// Parse assistant LoRA key into (is_refiner, block_idx, prod_idx, qkv_sub: -1 whole, 0 Q, 1 K, 2 V)
bool match_block_key(const std::string& raw, bool& is_refiner, int& blk_out, int& prod_out, int& qkv_sub) {
    std::string k = raw;
    for (const char* pre : {"diffusion_model.", "model.diffusion_model.", "transformer.", "base_model.model."}) {
        if (k.rfind(pre, 0) == 0) k.erase(0, std::strlen(pre));
    }
    is_refiner = false;
    size_t num_start = 0;
    if (k.rfind("blocks.", 0) == 0) {
        num_start = 7;
    } else if (k.rfind("token_refiner.blocks.", 0) == 0) {
        is_refiner = true;
        num_start = 21;
    } else {
        return false;
    }
    const size_t dot = k.find('.', num_start);
    if (dot == std::string::npos) return false;
    try {
        blk_out = std::stoi(k.substr(num_start, dot - num_start));
    } catch (...) {
        return false;
    }
    const std::string rest = k.substr(dot + 1);
    qkv_sub = -1;
    if (rest == "attn.qkv_proj" || rest == "attn.to_qkv") {
        prod_out = kPH3Qkv;
        return true;
    }
    if (rest == "attn.q_proj" || rest == "attn.to_q") {
        prod_out = kPH3Qkv;
        qkv_sub = 0;
        return true;
    }
    if (rest == "attn.k_proj" || rest == "attn.to_k") {
        prod_out = kPH3Qkv;
        qkv_sub = 1;
        return true;
    }
    if (rest == "attn.v_proj" || rest == "attn.to_v") {
        prod_out = kPH3Qkv;
        qkv_sub = 2;
        return true;
    }
    if (rest == "attn.out_proj" || rest == "attn.to_out.0" || rest == "attn.proj") {
        prod_out = kPH3O;
        return true;
    }
    if (rest == "mlp.fc1" || rest == "mlp.gate_up_proj") {
        prod_out = kPH3Fc1;
        return true;
    }
    if (rest == "mlp.fc2" || rest == "mlp.down_proj") {
        prod_out = kPH3Fc2;
        return true;
    }
    return false;
}

}  // namespace p_h3_image_trainer_detail

using namespace p_h3_image_trainer_detail;

struct PH3ImageTrainer::Impl : train::Trainer {
    Impl() : Trainer("P-H3-Image training") {}

    ComfyQuantFile file;
    std::string prefix;
    int64_t rank = 0;
    bool has_w4a8 = false;
    bool has_quant = false;
    bool train_refiner = false;
    uint64_t audio_seed = 0;

    std::vector<float> adaln_t_table;   // [4097 * 16]
    std::vector<float> rope_inv_freq;   // [16]

    Dense vid_in, aud_in, cond_proj, vid_out;
    float* ref_fnorm = nullptr;
    float* fnorm = nullptr;
    std::string head_adaln_w, head_adaln_b;

    enum class MatKind : uint8_t { f16, int8, w4a8 };
    struct MatLoc {
        MatKind kind = MatKind::f16;
        int64_t N = 0, K = 0, group = 16;
        uint64_t off_w = 0, off_s1 = 0, off_s2 = 0, off_cb = 0;
    };

    struct AssistStore {
        train::FrozenLora fl;
        uint16_t *a = nullptr, *b = nullptr, *bt = nullptr;
    };

    struct Block {
        train::Product p[kPH3Products];
        MatLoc loc[kPH3Products];
        float *n1 = nullptr, *n2 = nullptr, *nq = nullptr, *nk = nullptr;
        std::string adaln_w, adaln_b;
        train::Lora* l[kPH3Products] = {};
        std::unique_ptr<AssistStore> assist[kPH3Products];
    };

    std::vector<Block> blk;
    std::vector<Block> ref_blk;   // 2 token_refiner blocks (resident on GPU; tiny vs 50 DiT blocks)
    std::vector<std::vector<uint8_t>> host_f16_blobs;   // only used for BF16 checkpoints

    std::string pref(const std::string& s) const { return prefix + s; }

    void bind_block(Block& B, const uint8_t* base) {
        for (int i = 0; i < kPH3Products; ++i) {
            train::Product& pr = B.p[i];
            const MatLoc& L = B.loc[i];
            pr.N = L.N;
            pr.K = L.K;
            pr.w = nullptr;
            pr.w8 = nullptr;
            pr.sw = nullptr;
            pr.w4_codes = nullptr;
            pr.w4_s_rel = nullptr;
            pr.w4_codebook = nullptr;
            pr.w8_scratch = nullptr;
            if (L.kind == MatKind::w4a8) {
                pr.w4_codes = reinterpret_cast<const int8_t*>(base + L.off_w);
                pr.w4_s_rel = base + L.off_s1;
                pr.sw = reinterpret_cast<const float*>(base + L.off_s2);
                pr.w4_codebook = reinterpret_cast<const float*>(base + L.off_cb);
                pr.w4_group = L.group;
                pr.w8_scratch = w8_scratch();
            } else if (L.kind == MatKind::int8) {
                pr.w8 = reinterpret_cast<const int8_t*>(base + L.off_w);
                pr.sw = reinterpret_cast<const float*>(base + L.off_s1);
            } else {
                pr.w = reinterpret_cast<const uint16_t*>(base + L.off_w);
            }
            pr.assist = B.assist[i] ? &B.assist[i]->fl : nullptr;
        }
    }

    // Evaluate rank-16 AdaLN on host: unique_t = [(mod_id, t)] -> out [M][expand][C]
    void eval_adaln(const std::string& w_name, const std::string& b_name,
                    const std::vector<std::pair<int, float>>& mod_t, int64_t modalities, int64_t expand,
                    std::vector<float>& out) const {
        const uint8_t *w_raw = nullptr, *b_raw = nullptr;
        uint64_t wb = 0, bb = 0;
        std::string err;
        if (!file.raw(w_name, w_raw, wb, err) || !file.raw(b_name, b_raw, bb, err)) throw std::runtime_error(err);
        const SafeTensor* wt = file.tensors().find(w_name);
        const SafeTensor* bt = file.tensors().find(b_name);
        const bool w_bf16 = (wt->dtype == "BF16"), b_bf16 = (bt->dtype == "BF16");
        const auto* wf32 = reinterpret_cast<const float*>(w_raw);
        const auto* w16 = reinterpret_cast<const uint16_t*>(w_raw);
        const auto* bf32 = reinterpret_cast<const float*>(b_raw);
        const auto* b16 = reinterpret_cast<const uint16_t*>(b_raw);

        const int64_t per_mod = expand * kC;
        const int64_t M = (int64_t) mod_t.size();
        out.resize((size_t) (M * per_mod));
        for (int64_t mi = 0; mi < M; ++mi) {
            const int mod_id = std::clamp(mod_t[(size_t) mi].first, 0, (int) modalities - 1);
            const float t = std::clamp(mod_t[(size_t) mi].second, 0.f, 1.f);
            const float pos = t * 4096.f;
            const int i0 = std::min(4096, (int) std::floor(pos));
            const int i1 = std::min(4096, i0 + 1);
            const float frac = pos - (float) i0;
            float basis[16];
            for (int k = 0; k < 16; ++k)
                basis[k] = adaln_t_table[static_cast<size_t>(i0) * 16u + static_cast<size_t>(k)] * (1.f - frac) +
                           adaln_t_table[static_cast<size_t>(i1) * 16u + static_cast<size_t>(k)] * frac;

            const int64_t row_off = (int64_t) mod_id * per_mod;
            float* dst = out.data() + mi * per_mod;
            for (int64_t r = 0; r < per_mod; ++r) {
                const int64_t gr = row_off + r;
                float acc = b_bf16 ? kernels::f32_from_bf16(b16[gr]) : bf32[gr];
                if (w_bf16) {
                    const uint16_t* wr = w16 + gr * 16;
                    for (int k = 0; k < 16; ++k) acc += kernels::f32_from_bf16(wr[k]) * basis[k];
                } else {
                    const float* wr = wf32 + gr * 16;
                    for (int k = 0; k < 16; ++k) acc += wr[k] * basis[k];
                }
                dst[r] = acc;
            }
        }
    }

    // Resident refiner device weight blocks
    std::vector<uint8_t*> ref_dev;

    void remap() override {
        auto mv = [&](auto*& p) {
            using T = std::remove_reference_t<decltype(p)>;
            p = static_cast<T>(moved(p));
        };
        for (Dense* d : {&vid_in, &aud_in, &cond_proj, &vid_out}) {
            mv(d->w);
            mv(d->b);
        }
        mv(ref_fnorm);
        mv(fnorm);
        auto remap_blk = [&](Block& B) {
            mv(B.n1);
            mv(B.n2);
            mv(B.nq);
            mv(B.nk);
            for (int i = 0; i < kPH3Products; ++i) {
                if (B.assist[i]) {
                    mv(B.assist[i]->a);
                    mv(B.assist[i]->b);
                    mv(B.assist[i]->bt);
                    B.assist[i]->fl.a = B.assist[i]->a;
                    B.assist[i]->fl.b = B.assist[i]->b;
                    B.assist[i]->fl.bt = B.assist[i]->bt;
                }
            }
        };
        for (Block& B : blk) remap_blk(B);
        for (Block& B : ref_blk) remap_blk(B);
        for (uint8_t*& p : ref_dev) mv(p);
        for (size_t i = 0; i < ref_blk.size(); ++i) bind_block(ref_blk[i], ref_dev[i]);
    }
};

PH3ImageTrainer::PH3ImageTrainer() : m_(std::make_unique<Impl>()) {}
PH3ImageTrainer::~PH3ImageTrainer() = default;
train::Trainer& PH3ImageTrainer::base() { return *m_; }
int64_t PH3ImageTrainer::text_cols() const { return kTextDim; }

bool PH3ImageTrainer::open(const std::string& dit, int64_t rank, const train::Targets& targets, uint64_t seed,
                           void* stream, std::string& err, const std::string& assistant_lora, bool train_refiner) {
    Impl& m = *m_;
    try {
        m.rank = rank;
        m.train_refiner = train_refiner;
        m.audio_seed = seed ^ 0x517cc1b727220a95ull;
        if (!m.init(stream, 1 << 20, err)) return false;
        if (!m.file.open(dit, err)) return false;

        if (m.file.tensors().find("adaln_t_table") != nullptr) m.prefix.clear();
        else if (m.file.tensors().find("model.diffusion_model.adaln_t_table") != nullptr)
            m.prefix = "model.diffusion_model.";
        else {
            err = "p-h3-image training: missing adaln_t_table in " + dit;
            return false;
        }

        read_f32_or_bf16(m.file, m.pref("adaln_t_table"), m.adaln_t_table);
        read_f32_or_bf16(m.file, m.pref("rope.inv_freq"), m.rope_inv_freq);

        auto load_dense = [&](const std::string& name, bool bias) {
            Dense d;
            std::vector<uint16_t> h = read_f16_mat(m.file, m.pref(name + ".weight"), d.N, d.K);
            d.w = m.dev16(h.data(), d.N * d.K);
            if (bias && m.file.tensors().find(m.pref(name + ".bias")) != nullptr) {
                std::vector<float> bv;
                read_f32_or_bf16(m.file, m.pref(name + ".bias"), bv);
                d.b = m.dev_vec(bv);
            }
            return d;
        };

        m.vid_in = load_dense("video_patch_proj", true);
        m.aud_in = load_dense("audio_patch_proj", true);
        m.cond_proj = load_dense("condition_proj", true);
        m.vid_out = load_dense("final_layer.video_out", true);
        {
            std::vector<float> v;
            read_f32_or_bf16(m.file, m.pref("token_refiner.final_norm.weight"), v);
            m.ref_fnorm = m.dev_vec(v);
            read_f32_or_bf16(m.file, m.pref("final_layer.norm.weight"), v);
            m.fnorm = m.dev_vec(v);
        }
        m.head_adaln_w = m.pref("final_layer.adaln_proj.linear.weight");
        m.head_adaln_b = m.pref("final_layer.adaln_proj.linear.bias");

        auto add_mat_spans = [&](const std::string& wname, Impl::MatLoc& L, std::vector<LayerStream::Span>& spans,
                                 uint64_t& cur_off) {
            if (m.file.has_matrix_quant(wname)) {
                ComfyQuantMatrix qm;
                if (!m.file.matrix(wname, qm, err)) throw std::runtime_error(err);
                L.N = qm.n;
                L.K = qm.k;
                L.group = qm.group;
                m.has_quant = true;
                if (qm.quant == ComfyQuantFormat::w4a8) {
                    L.kind = Impl::MatKind::w4a8;
                    m.has_w4a8 = true;
                    cur_off = align256(cur_off);
                    L.off_w = cur_off;
                    const uint64_t bw = (uint64_t) (qm.n * qm.k / 2);
                    spans.push_back({qm.weight, bw, 0});
                    cur_off = align256(cur_off + bw);

                    L.off_s1 = cur_off;
                    const uint64_t bs1 = (uint64_t) (qm.n * (qm.k / qm.group));
                    spans.push_back({qm.s_rel, bs1, 0});
                    cur_off = align256(cur_off + bs1);

                    L.off_s2 = cur_off;
                    const uint64_t bs2 = (uint64_t) qm.n * 4u;
                    spans.push_back({qm.s_channel, bs2, 0});
                    cur_off = align256(cur_off + bs2);

                    L.off_cb = cur_off;
                    spans.push_back({qm.codebook, uint64_t{16} * 4u, 0});
                    cur_off = align256(cur_off + 64u);
                } else {
                    L.kind = Impl::MatKind::int8;
                    cur_off = align256(cur_off);
                    L.off_w = cur_off;
                    const uint64_t bw = (uint64_t) (qm.n * qm.k);
                    spans.push_back({qm.weight, bw, 0});
                    cur_off = align256(cur_off + bw);

                    L.off_s1 = cur_off;
                    const uint64_t bs1 = (uint64_t) qm.n * 4u;
                    spans.push_back({qm.row_scale, bs1, 0});
                    cur_off = align256(cur_off + bs1);
                }
            } else {
                L.kind = Impl::MatKind::f16;
                std::vector<uint16_t> h = read_f16_mat(m.file, wname, L.N, L.K);
                std::vector<uint8_t> blob(h.size() * 2);
                std::memcpy(blob.data(), h.data(), blob.size());
                m.host_f16_blobs.push_back(std::move(blob));
                cur_off = align256(cur_off);
                L.off_w = cur_off;
                spans.push_back({m.host_f16_blobs.back().data(), m.host_f16_blobs.back().size(), 0});
                cur_off = align256(cur_off + m.host_f16_blobs.back().size());
            }
        };

        std::mt19937_64 rng(seed);
        auto load_norm_opt = [&](const std::string& name) -> float* {
            if (m.file.tensors().find(name) == nullptr) return nullptr;
            std::vector<float> v;
            read_f32_or_bf16(m.file, name, v);
            return m.dev_vec(v);
        };

        // Load 2 token_refiner blocks (resident on GPU)
        for (int b = 0;; ++b) {
            const std::string p = m.pref("token_refiner.blocks." + std::to_string(b) + ".");
            if (m.file.tensors().find(p + "attn.qkv_proj.weight") == nullptr) break;
            Impl::Block B;
            B.n1 = load_norm_opt(p + "norm1.weight");
            B.n2 = load_norm_opt(p + "norm2.weight");
            B.nq = load_norm_opt(p + "attn.q_norm.weight");
            B.nk = load_norm_opt(p + "attn.k_norm.weight");
            std::vector<LayerStream::Span> spans;
            uint64_t off = 0;
            for (int i = 0; i < kPH3Products; ++i)
                add_mat_spans(p + lora::kPH3ImageBlock[i] + ".weight", B.loc[i], spans, off);
            std::vector<uint8_t> packed((size_t) off, 0u);
            uint64_t pos = 0;
            for (const LayerStream::Span& sp : spans) {
                pos = align256(pos);
                std::memcpy(packed.data() + pos, sp.host, (size_t) sp.bytes);
                pos = align256(pos + sp.bytes);
            }
            uint8_t* dev = m.get<uint8_t>((int64_t) packed.size());
            if (!gpu::copy(dev, packed.data(), packed.size()))
                throw std::runtime_error("p-h3-image training: refiner copy");
            m.ref_dev.push_back(dev);
            if (train_refiner && rank > 0) {
                for (int i = 0; i < kPH3Products; ++i) {
                    const std::string tname = "token_refiner.blocks." + std::to_string(b) + "." + lora::kPH3ImageBlock[i];
                    if (targets.take(b, tname)) B.l[i] = &m.add_lora(B.loc[i].N, B.loc[i].K, rank, rng);
                }
            }
            m.ref_blk.push_back(std::move(B));
        }

        // Load 50 DiT blocks into LayerStream (zero-copy for w4a8 / int8_convrot)
        for (int b = 0;; ++b) {
            const std::string p = m.pref("blocks." + std::to_string(b) + ".");
            if (m.file.tensors().find(p + "attn.qkv_proj.weight") == nullptr) break;
            Impl::Block B;
            B.n1 = load_norm_opt(p + "norm1.weight");
            B.n2 = load_norm_opt(p + "norm2.weight");
            B.nq = load_norm_opt(p + "attn.q_norm.weight");
            B.nk = load_norm_opt(p + "attn.k_norm.weight");
            B.adaln_w = p + "adaln_proj.linear.weight";
            B.adaln_b = p + "adaln_proj.linear.bias";

            std::vector<LayerStream::Span> spans;
            uint64_t dummy_off = 0;
            for (int i = 0; i < kPH3Products; ++i)
                add_mat_spans(p + lora::kPH3ImageBlock[i] + ".weight", B.loc[i], spans, dummy_off);

            const int slot = m.ws.add(spans);
            int span_idx = 0;
            for (int i = 0; i < kPH3Products; ++i) {
                Impl::MatLoc& L = B.loc[i];
                if (L.kind == Impl::MatKind::w4a8) {
                    L.off_w = m.ws.offset(slot, span_idx++);
                    L.off_s1 = m.ws.offset(slot, span_idx++);
                    L.off_s2 = m.ws.offset(slot, span_idx++);
                    L.off_cb = m.ws.offset(slot, span_idx++);
                } else if (L.kind == Impl::MatKind::int8) {
                    L.off_w = m.ws.offset(slot, span_idx++);
                    L.off_s1 = m.ws.offset(slot, span_idx++);
                } else {
                    L.off_w = m.ws.offset(slot, span_idx++);
                }
                B.p[i].N = L.N;
                B.p[i].K = L.K;
                if (rank > 0) {
                    const std::string tname = "blocks." + std::to_string(b) + "." + lora::kPH3ImageBlock[i];
                    if (targets.take(b, tname)) B.l[i] = &m.add_lora(L.N, L.K, rank, rng);
                }
            }
            m.blk.push_back(std::move(B));
        }
        if (m.blk.empty()) {
            err = "p-h3-image training: no DiT blocks found in " + dit;
            return false;
        }

        // Single-matrix on-demand dgrad scratch (shared across all blocks + refiner)
        m.dgrad_scratch(m.blk[0].p, kPH3Products, m.has_quant, m.has_w4a8);

        // Bind resident refiner blocks now that w8_scratch() is allocated
        for (size_t i = 0; i < m.ref_blk.size(); ++i) m.bind_block(m.ref_blk[i], m.ref_dev[i]);

        // Load optional frozen assistant LoRA (e.g. p_h3_image_training_adapter_v1.safetensors)
        if (!assistant_lora.empty()) {
            auto lf = LoraFile::open(assistant_lora);
            const bool need_t = !m.gemm.f16_batch_ex_ok();
            // Group separated q/k/v entries if the adapter uses diffusers naming
            struct QkvGroup {
                const LoraEntry* sub[3] = {};
            };
            std::map<std::pair<bool, int>, QkvGroup> sep_qkv;
            int loaded_pairs = 0;

            auto install_frozen = [&](bool is_ref, int b, int prod_i, const uint16_t* a_h, const uint16_t* b_h,
                                      int64_t r, int64_t N, int64_t K, float scale) {
                auto& vec = is_ref ? m.ref_blk : m.blk;
                if (b < 0 || b >= (int) vec.size()) return;
                auto st = std::make_unique<Impl::AssistStore>();
                st->a = m.dev16(a_h, r * K);
                st->b = m.dev16(b_h, N * r);
                if (need_t) {
                    st->bt = m.get<uint16_t>(r * N);
                    train::transpose_f16(st->b, N, r, st->bt, m.s);
                }
                st->fl = train::FrozenLora{r, scale, st->a, st->b, st->bt};
                vec[(size_t) b].assist[prod_i] = std::move(st);
                ++loaded_pairs;
            };

            for (const LoraEntry& e : lf->entries()) {
                if (e.kind != LoraKind::lora) continue;
                bool is_ref = false;
                int b = -1, pi = -1, sub = -1;
                if (!match_block_key(e.key, is_ref, b, pi, sub)) continue;
                const auto& vec = is_ref ? m.ref_blk : m.blk;
                if (b < 0 || b >= (int) vec.size()) continue;
                if (sub >= 0) {
                    sep_qkv[{is_ref, b}].sub[sub] = &e;
                    continue;
                }
                const Impl::MatLoc& L = vec[(size_t) b].loc[pi];
                if (e.rows != L.N || e.cols != L.K) continue;
                install_frozen(is_ref, b, pi, e.a.data(), e.b.data(), e.rank, L.N, L.K, e.scale());
            }
            for (const auto& [key, grp] : sep_qkv) {
                const bool is_ref = key.first;
                const int b = key.second;
                // Combine separated q, k, v LoRAs into block-diagonal fused QKV LoRA of rank r_q + r_k + r_v
                int64_t r_tot = 0;
                for (int s = 0; s < 3; ++s)
                    if (grp.sub[s] != nullptr) r_tot += grp.sub[s]->rank;
                if (r_tot == 0) continue;
                std::vector<uint16_t> comb_a((size_t) (r_tot * kC), 0u);
                std::vector<uint16_t> comb_b((size_t) (3 * kD * r_tot), 0u);
                int64_t roff = 0;
                for (int s = 0; s < 3; ++s) {
                    const LoraEntry* e = grp.sub[s];
                    if (e == nullptr || e->rows != kD || e->cols != kC) continue;
                    const float sc = e->scale();
                    // Fold per-sub-projection scale into B so combined scale = 1.0
                    std::memcpy(comb_a.data() + roff * kC, e->a.data(), (size_t) (e->rank * kC) * 2);
                    for (int64_t n = 0; n < kD; ++n) {
                        for (int64_t r = 0; r < e->rank; ++r) {
                            const float v = kernels::f32_from_f16(e->b[(size_t) (n * e->rank + r)]) * sc;
                            comb_b[(size_t) ((s * kD + n) * r_tot + roff + r)] = kernels::f16_from_f32(v);
                        }
                    }
                    roff += e->rank;
                }
                install_frozen(is_ref, b, kPH3Qkv, comb_a.data(), comb_b.data(), r_tot, 3 * kD, kC, 1.0f);
            }
            gpu::stream_sync(m.s);
            if (loaded_pairs == 0) {
                err = "p-h3-image training: assistant LoRA " + assistant_lora + " matched 0 DiT block weights";
                return false;
            }
        }

        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

float PH3ImageTrainer::step(const MfTrainSample& smp, const std::vector<float>& x0, const std::vector<float>& eps,
                            float sigma, float weight, bool backward) {
    Impl& m = *m_;
    void* s = m.s;
    const int64_t HW = smp.tokens;   // video latent patches = (lat_h / 2) * (lat_w / 2)
    const int64_t L_text = smp.rows;
    if ((int64_t) x0.size() != HW * kVidPatch || (int64_t) eps.size() != HW * kVidPatch)
        throw std::invalid_argument("p-h3-image training: x0/eps size mismatch (expected tokens * 96)");
    if ((int64_t) smp.te.size() != L_text * kTextDim)
        throw std::invalid_argument("p-h3-image training: text feature width must be 5120");

    const int64_t R = L_text + kAudRows + HW;
    const int64_t vid_row0 = L_text + kAudRows;
    const int64_t nb = (int64_t) m.blk.size();
    const int64_t lat_h = smp.h * 2;
    const int64_t lat_w = smp.w * 2;

    // 1. Plan VRAM budget for streaming 50 DiT blocks + activations + tapes
    const uint64_t guess_row = (uint64_t) (kC * 12 + kD * 14);
    m.set_budget(R, (uint64_t) nb * (uint64_t) R * kC * 2u, guess_row);

    train::Pool pool(s, nullptr);
    const bool hostm = backward && m.host_inputs(nb, R * kC * 4);
    const bool half = backward && !hostm && m.inputs_half(R, (uint64_t) nb * (uint64_t) R * kC * 4u, guess_row);
    m.set_inputs_mode(hostm ? "host" : (half ? "bf16" : "fp32"));

    float* bounds = nullptr;
    uint16_t* bounds16 = nullptr;
    if (backward) {
        if (hostm) bounds = pool.rf(2 * R * kC);
        else if (half) {
            bounds = pool.rf(2 * R * kC);
            bounds16 = pool.ru(nb * R * kC);
        } else {
            bounds = pool.rf((nb + 1) * R * kC);
        }
    } else {
        bounds = pool.rf(2 * R * kC);
    }

    // 2. Build 3-axis continuous partial NeoX RoPE [R][64] (n_rot = 96) and mod_idx [R]
    std::vector<float> cos_h((size_t) (R * (kHd / 2)), 1.f);
    std::vector<float> sin_h((size_t) (R * (kHd / 2)), 0.f);
    std::vector<int32_t> mod_idx_h((size_t) R, 0);

    auto write_rope_row = [&](int64_t row, double pt, double ph, double pw) {
        float* cr = cos_h.data() + row * (kHd / 2);
        float* sr = sin_h.data() + row * (kHd / 2);
        const double ax[3] = {pt, ph, pw};
        for (int a = 0; a < 3; ++a) {
            for (int f = 0; f < 16; ++f) {
                const double ang = ax[a] * (double) m.rope_inv_freq[(size_t) f];
                cr[a * 16 + f] = (float) std::cos(ang);
                sr[a * 16 + f] = (float) std::sin(ang);
            }
        }
    };
    for (int64_t i = 0; i < L_text; ++i) {
        write_rope_row(i, (double) i, 0.0, 0.0);
        mod_idx_h[(size_t) i] = 0;   // text modality
    }
    for (int64_t i = 0; i < kAudRows; ++i) {
        write_rope_row(L_text + i, (double) (i % 2), 0.0, 0.0);
        mod_idx_h[(size_t) (L_text + i)] = 1;   // audio modality
    }
    const double sqrt_area = std::sqrt((double) (lat_h * lat_w));
    const auto h_ax = axis_from_sqrt_area(lat_h, 2, sqrt_area);
    const auto w_ax = axis_from_sqrt_area(lat_w, 2, sqrt_area);
    for (int64_t ih = 0; ih < smp.h; ++ih) {
        for (int64_t iw = 0; iw < smp.w; ++iw) {
            const int64_t row = vid_row0 + ih * smp.w + iw;
            write_rope_row(row, 0.0, h_ax[(size_t) ih], w_ax[(size_t) iw]);
            mod_idx_h[(size_t) row] = 2;   // video modality
        }
    }

    float* d_cos = pool.rf(R * (kHd / 2));
    float* d_sin = pool.rf(R * (kHd / 2));
    int32_t* d_mod_idx = reinterpret_cast<int32_t*>(pool.rf(R));
    if (!gpu::copy_async(d_cos, cos_h.data(), cos_h.size() * 4, s) ||
        !gpu::copy_async(d_sin, sin_h.data(), sin_h.size() * 4, s) ||
        !gpu::copy_async(d_mod_idx, mod_idx_h.data(), mod_idx_h.size() * 4, s))
        throw std::runtime_error("p-h3-image training: rope/tag copy");

    // 3. Input embeddings: text (through condition_proj + 2-layer token_refiner), audio noise, noised video latent
    float* x_init = bounds;
    // 3a. Text -> condition_proj -> token_refiner -> final_norm -> x_init[0 .. L_text)
    float* d_txt5120 = pool.rf(L_text * kTextDim);
    uint16_t* d_txt16 = pool.ru(L_text * kTextDim);
    float* d_ref_in = pool.rf(L_text * kC);
    float* d_ref_mid = pool.rf(L_text * kC);
    float* d_ref_out = pool.rf(L_text * kC);
    float* d_ref_inv = pool.rf(L_text);
    if (!gpu::copy_async(d_txt5120, smp.te.data(), smp.te.size() * 4, s))
        throw std::runtime_error("p-h3-image training: text copy");
    qi_f32_to_f16(d_txt5120, L_text * kTextDim, d_txt16, s);
    m.gemm.f16(d_txt16, m.cond_proj.w, d_ref_in, L_text, kC, kTextDim);
    if (m.cond_proj.b != nullptr) qi_bias_add(d_ref_in, m.cond_proj.b, L_text, kC, s);

    auto run_refiner_blk = [&](size_t bi, const float* x_in, float* y_out, const float* dout, float* dx) {
        Impl::Block& B = m.ref_blk[bi];
        PH3ImageBlockRun r;
        r.C = kC;
        r.D = kC;
        r.heads = kRefHeads;
        r.hd = kHd;
        r.n_rot = 0;
        r.F = kF;
        r.rows = L_text;
        r.eps = kEps;
        r.x = x_in;
        r.n1 = B.n1;
        r.n2 = B.n2;
        r.nq = B.nq;
        r.nk = B.nk;
        for (int i = 0; i < kPH3Products; ++i) {
            r.p[i] = B.p[i];
            if (B.l[i] != nullptr) r.ad[i] = &B.l[i]->ad;
        }
        if (dout != nullptr) m.dgrad_weights(r.p, kPH3Products);
        r.out = y_out;
        r.dout = dout;
        r.dx = dx;
        r.recompute_mlp = true;
        p_h3_image_block(r, m.gemm, s, &m.arena);
    };

    float* ref_last = d_ref_in;
    if (m.ref_blk.size() >= 1) {
        run_refiner_blk(0, d_ref_in, d_ref_mid, nullptr, nullptr);
        ref_last = d_ref_mid;
    }
    if (m.ref_blk.size() >= 2) {
        run_refiner_blk(1, d_ref_mid, d_ref_out, nullptr, nullptr);
        ref_last = d_ref_out;
    }
    // token_refiner.final_norm -> x_init[0 .. L_text)
    {
        float* nw = m.ref_fnorm;
        dit_rows::q_of(s).parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) L_text * 256), sycl::range<1>(256)), [=](sycl::nd_item<1> it) {
                const int64_t t = (int64_t) it.get_group_linear_id();
                const int64_t lid = (int64_t) it.get_local_linear_id();
                float ss = 0.f;
                for (int64_t c = lid; c < kC; c += 256) {
                    const float v = ref_last[t * kC + c];
                    ss += v * v;
                }
                const float inv =
                    1.f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / (float) kC + kEps);
                if (lid == 0) d_ref_inv[t] = inv;
                for (int64_t c = lid; c < kC; c += 256) x_init[t * kC + c] = ref_last[t * kC + c] * inv * nw[c];
            });
    }

    // 3b. Audio 4 rows (Gaussian noise -> audio_patch_embed -> x_init[L_text .. L_text + 4))
    std::mt19937_64 arng(m.audio_seed++);
    std::normal_distribution<float> agauss(0.f, 1.f);
    std::vector<uint16_t> aud16_h(kAudRows * kAudCh);
    for (uint16_t& v : aud16_h) v = kernels::f16_from_f32(agauss(arng));
    uint16_t* d_aud16 = pool.ru(kAudRows * kAudCh);
    if (!gpu::copy_async(d_aud16, aud16_h.data(), aud16_h.size() * 2, s))
        throw std::runtime_error("p-h3-image training: audio copy");
    m.gemm.f16(d_aud16, m.aud_in.w, x_init + L_text * kC, kAudRows, kC, kAudCh);
    if (m.aud_in.b != nullptr) qi_bias_add(x_init + L_text * kC, m.aud_in.b, kAudRows, kC, s);

    // 3c. Noised video latent -> video_patch_embed -> x_init[vid_row0 .. R)
    float* d_x0 = pool.rf(HW * kVidPatch);
    float* d_eps = pool.rf(HW * kVidPatch);
    float* d_xt = pool.rf(HW * kVidPatch);
    uint16_t* d_xt16 = pool.ru(HW * kVidPatch);
    if (!gpu::copy_async(d_x0, x0.data(), x0.size() * 4, s) ||
        !gpu::copy_async(d_eps, eps.data(), eps.size() * 4, s))
        throw std::runtime_error("p-h3-image training: x0/eps copy");
    mix_noise(d_x0, d_eps, sigma, HW * kVidPatch, d_xt, s);
    qi_f32_to_f16(d_xt, HW * kVidPatch, d_xt16, s);
    m.gemm.f16(d_xt16, m.vid_in.w, x_init + vid_row0 * kC, HW, kC, kVidPatch);
    if (m.vid_in.b != nullptr) qi_bias_add(x_init + vid_row0 * kC, m.vid_in.b, HW, kC, s);

    // 4. Precompute AdaLN tables for all 50 blocks (t = 1 - sigma!)
    const float t_val = 1.f - sigma;
    const std::vector<std::pair<int, float>> mod_t = {{1, t_val}, {2, t_val}, {0, t_val}};
    float* d_mod = pool.rf(int64_t{3} * 6 * kC);
    std::vector<std::vector<float>> blk_mods((size_t) nb);
    for (int64_t b = 0; b < nb; ++b)
        m.eval_adaln(m.blk[(size_t) b].adaln_w, m.blk[(size_t) b].adaln_b, mod_t, 3, 6, blk_mods[(size_t) b]);

    auto run_of = [&](int64_t b) {
        Impl::Block& B = m.blk[(size_t) b];
        PH3ImageBlockRun r;
        r.C = kC;
        r.D = kD;
        r.heads = kH;
        r.hd = kHd;
        r.n_rot = kNRot;
        r.F = kF;
        r.rows = R;
        r.eps = kEps;
        r.cos = d_cos;
        r.sin = d_sin;
        r.mod = d_mod;
        r.mod_idx = d_mod_idx;
        r.n1 = B.n1;
        r.n2 = B.n2;
        r.nq = B.nq;
        r.nk = B.nk;
        for (int i = 0; i < kPH3Products; ++i) {
            r.p[i] = B.p[i];
            if (B.l[i] != nullptr) r.ad[i] = &B.l[i]->ad;
        }
        r.recompute_mlp = true;
        return r;
    };

    const int64_t kept =
        backward ? m.keep_tapes(nb, R, p_h3_image_block_tape_bytes(run_of(0), m.gemm), (size_t) (R * kC * 4 * 2)) : 0;
    const int64_t first_kept = nb - kept;

    // 5. Forward through 50 DiT blocks
    if (!hostm) m.host.close();
    if (hostm) m.host.keep(0, bounds, R * kC * 4);
    float* last = nullptr;
    for (int64_t b = 0; b < nb; ++b) {
        m.bind_block(m.blk[(size_t) b], m.ws.begin((int) b, (int) b + 1));
        if (!gpu::copy_async(d_mod, blk_mods[(size_t) b].data(), blk_mods[(size_t) b].size() * 4, s))
            throw std::runtime_error("p-h3-image training: adaln copy");
        PH3ImageBlockRun r = run_of(b);
        if (!backward || hostm || half) {
            r.x = bounds + (b % 2) * R * kC;
            r.out = bounds + ((b + 1) % 2) * R * kC;
        } else {
            r.x = bounds + b * R * kC;
            r.out = bounds + (b + 1) * R * kC;
        }
        if (hostm && b > 0) m.host.kept_wait(b - 1);
        else if (half) train::bf16_keep(const_cast<float*>(r.x), R * kC, bounds16 + b * R * kC, s);
        if (backward && b >= first_kept) r.tape = m.tape(b);
        p_h3_image_block(r, m.gemm, s, &m.arena);
        if (hostm && b + 1 < nb) m.host.keep(b + 1, r.out, R * kC * 4);
        m.ws.end((int) b);
        last = r.out;
    }

    // 6. Final head on target video slice [vid_row0 .. vid_row0 + HW) (audio 4 rows masked out!)
    std::vector<float> head_mod_h;
    m.eval_adaln(m.head_adaln_w, m.head_adaln_b, {{0, t_val}}, 1, 2, head_mod_h);
    float* d_head_mod = pool.rf(2 * kC);
    if (!gpu::copy_async(d_head_mod, head_mod_h.data(), head_mod_h.size() * 4, s))
        throw std::runtime_error("p-h3-image training: head adaln copy");

    float* vid_last = last + vid_row0 * kC;
    uint16_t* h16 = pool.ru(HW * kC);
    float* h_rs = pool.rf(HW);
    float* h_mean = pool.rf(HW);
    float* h_inv = pool.rf(HW);
    dit_rows::rows16(dit_rows::RmsAffine{vid_last, m.fnorm, d_head_mod + kC, d_head_mod, kC, kEps, true}, HW, kC, h16,
                     h_rs, s, h_mean, h_inv);

    float* v_raw = pool.rf(HW * kVidPatch);
    m.gemm.f16(h16, m.vid_out.w, v_raw, HW, kVidPatch, kC);
    dit_rows::q_of(s).parallel_for(sycl::range<1>((size_t) (HW * kVidPatch)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        v_raw[i] *= h_rs[i / kVidPatch];
    });
    if (m.vid_out.b != nullptr) qi_bias_add(v_raw, m.vid_out.b, HW, kVidPatch, s);

    // -v_pred sign flip: data-ward v_raw -> rectified-flow velocity v_pred = -v_raw
    float* v_pred = pool.rf(HW * kVidPatch);
    float* dv = pool.rf(HW * kVidPatch);
    negate_f32(v_raw, HW * kVidPatch, v_pred, s);
    const float loss = train::flow_loss(v_pred, d_x0, d_eps, HW * kVidPatch, dv, nullptr, nullptr, s) * weight;

    if (!backward) {
        gpu::stream_sync(s);
        m.stepped_rows(R, (uint64_t) R * kC * 4);
        return loss;
    }

    // 7. Backward: dv_raw = -weight * dv_pred -> head -> 50 DiT blocks (-> optional token_refiner)
    scale_f32(dv, HW * kVidPatch, -weight, s);
    uint16_t* dv16 = pool.ru(HW * kVidPatch);
    float* dvrs = pool.rf(HW);
    dit_rows::rows16(dit_rows::Grad{{dv, kVidPatch}}, HW, kVidPatch, dv16, dvrs, s);
    uint16_t* vout_t = pool.ru(kC * kVidPatch);
    train::transpose_f16(m.vid_out.w, kVidPatch, kC, vout_t, s);
    float* dln = pool.rf(HW * kC);
    float* sums = pool.rf(HW * kC);
    train::dgrad(dv16, dvrs, vout_t, HW, kVidPatch, kC, dln, sums, false, m.gemm, s);

    // dcur is zero everywhere EXCEPT [vid_row0 .. vid_row0 + HW) (audio 4 rows and text rows masked to 0!)
    float* out_bwd = (half || hostm) ? bounds + ((nb + 1) % 2) * R * kC : pool.rf(R * kC);
    float* dcur = pool.f(R * kC);
    float* dnxt = pool.rf(R * kC);
    dit_rows::rms_affine_bwd(vid_last, h_inv, m.fnorm, d_head_mod + kC, dln, HW, kC, dcur + vid_row0 * kC, s);

    if (hostm) {
        m.host.used(0);
        m.host.used(1);
        for (int64_t b = nb - 1; b >= 0 && b >= nb - 2; --b)
            m.host.fetch(b, bounds + (b % 2) * R * kC, R * kC * 4, (int) (b % 2));
    }

    for (int64_t b = nb - 1; b >= 0; --b) {
        m.bind_block(m.blk[(size_t) b], m.ws.begin((int) b, (int) b - 1));
        if (!gpu::copy_async(d_mod, blk_mods[(size_t) b].data(), blk_mods[(size_t) b].size() * 4, s))
            throw std::runtime_error("p-h3-image training: bwd adaln copy");
        PH3ImageBlockRun r = run_of(b);
        m.dgrad_weights(r.p, kPH3Products);
        if (hostm) {
            m.host.wait(b);
            r.x = bounds + (b % 2) * R * kC;
        } else if (half) {
            train::bf16_load(bounds16 + b * R * kC, R * kC, last, s);
            r.x = last;
        } else {
            r.x = bounds + b * R * kC;
        }
        r.out = out_bwd;
        r.dout = dcur;
        const bool need_dx = (b > 0) || m.train_refiner;
        r.dx = need_dx ? dnxt : nullptr;
        if (b >= first_kept) {
            r.tape = m.tape(b);
            r.tape_replay = true;
        }
        if (need_dx && !gpu::memset_async(dnxt, 0, (size_t) (R * kC) * 4, s))
            throw std::runtime_error("p-h3-image training: zero dnxt");
        p_h3_image_block(r, m.gemm, s, &m.arena);
        m.ws.end((int) b);
        if (hostm) {
            m.host.used((int) (b % 2));
            if (b > 0) m.host.fetch(b - 1, bounds + ((b - 1) % 2) * R * kC, R * kC * 4, (int) ((b - 1) % 2));
        }
        std::swap(dcur, dnxt);
    }

    // Optional backward through token_refiner when --train-refiner is enabled
    if (m.train_refiner && !m.ref_blk.empty()) {
        float* dref_cur = pool.rf(L_text * kC);
        float* dref_nxt = pool.f(L_text * kC);
        float* ref_dummy = pool.rf(L_text * kC);
        dit_rows::rms_affine_bwd(ref_last, d_ref_inv, m.ref_fnorm, nullptr, dcur, L_text, kC, dref_cur, s);
        if (m.ref_blk.size() >= 2) {
            run_refiner_blk(1, d_ref_mid, ref_dummy, dref_cur, dref_nxt);
            std::swap(dref_cur, dref_nxt);
            gpu::memset_async(dref_nxt, 0, (size_t) (L_text * kC) * 4, s);
        }
        if (m.ref_blk.size() >= 1) {
            run_refiner_blk(0, d_ref_in, ref_dummy, dref_cur, nullptr);
        }
    }

    gpu::stream_sync(s);
    m.stepped_rows(R, (uint64_t) R * kC * 4);
    return loss;
}

double PH3ImageTrainer::adamw(const train::AdamW& o) { return m_->update(o); }

void PH3ImageTrainer::save(const std::string& path,
                           const std::vector<std::pair<std::string, std::string>>& meta) const {
    const Impl& m = *m_;
    std::vector<train::Tensor> ts;
    auto emit_blk = [&](const std::string& p, const Impl::Block& B) {
        for (int i = 0; i < kPH3Products; ++i) {
            if (B.l[i] == nullptr) continue;
            const train::Lora& l = *B.l[i];
            const std::vector<float> A = m.read(l.A, m.rank * l.K);
            const std::vector<float> Bv = m.read(l.B, l.N * m.rank);
            ts.push_back({p + lora::kPH3ImageBlock[i] + ".lora_A.weight", {m.rank, l.K}, A});
            ts.push_back({p + lora::kPH3ImageBlock[i] + ".lora_B.weight", {l.N, m.rank}, Bv});
        }
    };
    for (size_t b = 0; b < m.blk.size(); ++b) emit_blk("diffusion_model.blocks." + std::to_string(b) + ".", m.blk[b]);
    if (m.train_refiner) {
        for (size_t b = 0; b < m.ref_blk.size(); ++b)
            emit_blk("diffusion_model.token_refiner.blocks." + std::to_string(b) + ".", m.ref_blk[b]);
    }
    train::save_safetensors_bf16(path, std::move(ts), meta);
}

}  // namespace strata::image
