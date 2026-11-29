// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/ernie5_5/model.cpp - see model.hpp.
#include "model.hpp"

#include "strata/core/ernie5_5_layout.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/ernie5_5.hpp"
#include "strata/kernels/fp8_block.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <thread>

namespace strata::ernie5_5 {
namespace {

namespace k = strata::kernels;
namespace lay = strata::core::ernie5_5;
using artifact::TensorView;

constexpr int HC = 4, MIX = (2 + HC) * HC, TOPK = 2048, WINDOW = 128, RATIO = 128, ROT = 64;
constexpr float EPS = 1e-6f;   // rms_norm_eps, hc_eps and the indexer's LayerNorm (config.json, checked at load)

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

/// The value of a top-level key of config.json as text up to the next ',' or '}' (enough for its numbers and strings).
bool json_value(const std::string& j, const std::string& key, std::string& out) {
    const size_t at = j.find("\"" + key + "\"");
    if (at == std::string::npos) return false;
    size_t b = j.find(':', at);
    if (b == std::string::npos) return false;
    ++b;
    while (b < j.size() && std::isspace((unsigned char) j[b])) ++b;
    if (b >= j.size()) return false;
    size_t e = b;
    if (j[b] == '[') {
        e = j.find(']', b);
        if (e == std::string::npos) return false;
        ++e;
    } else {
        while (e < j.size() && j[e] != ',' && j[e] != '}' && j[e] != '\n') ++e;
    }
    out = j.substr(b, e - b);
    while (!out.empty() && std::isspace((unsigned char) out.back())) out.pop_back();
    return true;
}

/// Each of `n` items through `fn`, on up to 16 threads (the load's decoding).
template <class F> void parallel(int64_t n, F fn) {
    const int64_t th = std::min<int64_t>({n, 16, std::max<int64_t>(1, std::thread::hardware_concurrency())});
    std::vector<std::thread> pool;
    pool.reserve((size_t) th);
    for (int64_t i = 0; i < th; ++i)
        pool.emplace_back([&, i] {
            for (int64_t r = i; r < n; r += th) fn(r);
        });
    for (auto& t : pool) t.join();
}

uint16_t* bits16(const TensorView& v) { return (uint16_t*) v.data; }
float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

bool is_ernie5_5_dir(const std::string& dir) {
    std::string mt;
    return json_value(read_file(dir + "/config.json"), "model_type", mt) && mt == "\"ernie5_5_moe\"";
}

/// A BF16 weight [n_out][n_in] on the device.
struct Lin {
    uint16_t* w = nullptr;
    int64_t n_out = 0, n_in = 0;
    Lin rows(int64_t r0, int64_t n) const { return {w + r0 * n_in, n, n_in}; }
};

struct Layer {
    bool dsa = false;
    float *attn_norm = nullptr, *ffn_norm = nullptr;
    float *hc_fn[2] = {}, *hc_base[2] = {}, *hc_scale[2] = {};   // [MIX][4N] F32, [MIX], [3]: attention, FFN
    float* vha = nullptr;                                          // I + V U^T [64][64]
    Lin gate, wo_b;                                                // both kinds: the output gate and projection
    float* sink = nullptr;
    // HCA
    Lin q_down, kv, q_up, wo_a, c_wkv, c_wgate;
    float *q_norm = nullptr, *kv_norm = nullptr, *ape = nullptr, *c_norm = nullptr;
    float *c_kv = nullptr, *c_score = nullptr, *c_rows = nullptr, *comp = nullptr;   // caches by position / block
    // DSA
    Lin q_a, kv_a, q_b, uk_t, uv, idx_q, idx_k, idx_w;
    float *q_a_norm = nullptr, *kv_a_norm = nullptr, *idx_ln_w = nullptr, *idx_ln_b = nullptr;
    float *latent = nullptr, *k_pe = nullptr, *idx_keys = nullptr;
    // FFN: layer 0's dense or the shared expert; the router, the latent projections
    Lin f_gate, f_up, f_down, router, fc1, fc2;
    float *r_bias = nullptr, *r_scale = nullptr, *latent_norm = nullptr;
    struct Expert {
        const uint8_t *codes[3], *scales[3];   // w1 (gate), w3 (up), w2 (down)
    };
    std::vector<Expert> experts;
};

struct Model::Impl {
    std::unique_ptr<artifact::SafeTensorsDir> st;
    lay::Dims d;
    std::vector<Layer> layers;
    std::vector<void*> allocs;
    gpu::Stream cs = nullptr;
    TensorView embed;
    Lin lm_head;
    float *out_norm = nullptr, *head_fn = nullptr, *head_base = nullptr, *mm_ranges = nullptr, *mm_ts = nullptr;
    float head_scale = 0;
    float *inv_hca = nullptr, *inv_dsa = nullptr, *ones = nullptr;
    // pinned staging: the uploads', the embeddings', the small per-window arrays', the experts' ring
    uint8_t* stage = nullptr;
    size_t stage_bytes = 0;
    float* h_emb = nullptr;
    int32_t* h_small = nullptr;   // pos | steps | block positions | pair rows | slots
    float* h_logits = nullptr;
    static constexpr int RING = 4;
    uint8_t* pin[RING] = {};
    gpu::Event* pin_done[RING] = {};
    bool pin_used[RING] = {};
    uint8_t* d_stage = nullptr;
    uint16_t* d_expert = nullptr;
    // the window's buffers
    int32_t *d_pos = nullptr, *d_steps_in = nullptr, *d_steps = nullptr, *d_bpos = nullptr, *d_rows = nullptr,
            *d_slot = nullptr, *d_rid = nullptr, *d_topk = nullptr, *d_ids = nullptr;
    float *hs = nullptr, *mixes = nullptr, *post = nullptr, *comb = nullptr, *y = nullptr, *x = nullptr, *f = nullptr;
    float *qr = nullptr, *q = nullptr, *qpe = nullptr, *qlat = nullptr, *o = nullptr, *o2 = nullptr, *z = nullptr,
          *gt = nullptr, *kvl = nullptr, *iq = nullptr, *ik = nullptr, *iw = nullptr, *scores = nullptr;
    float *gu = nullptr, *act = nullptr, *shared = nullptr, *rlog = nullptr, *rw = nullptr, *lat = nullptr,
          *xs = nullptr, *gus = nullptr, *as = nullptr, *ys = nullptr, *r = nullptr, *logits = nullptr, *hmix = nullptr;
    std::vector<int32_t> h_rid;
    std::vector<float> h_rw;

    ~Impl() {
        if (cs) gpu::stream_sync(cs);
        for (void* p : allocs) gpu::free(p);
        for (auto* e : pin_done)
            if (e) gpu::event_destroy(e);
        if (cs) gpu::stream_destroy(cs);
    }

    template <class T> T* dev(size_t count) {
        T* p = nullptr;
        if (!gpu::alloc_device(&p, std::max<size_t>(count * sizeof(T), 256)))
            throw std::runtime_error("no VRAM for " + std::to_string(count * sizeof(T)) + " bytes (" +
                                     gpu::last_error() + ")");
        allocs.push_back(p);
        return p;
    }
    template <class T> T* host(size_t count) {
        T* p = nullptr;
        if (!gpu::alloc_host(&p, std::max<size_t>(count * sizeof(T), 256)))
            throw std::runtime_error("no pinned memory for " + std::to_string(count * sizeof(T)) + " bytes");
        allocs.push_back(p);
        return p;
    }

    /// `bytes` from the host to the device through the pinned stage, synchronously.
    void upload(void* dst, const void* src, size_t bytes) {
        for (size_t at = 0; at < bytes; at += stage_bytes) {
            const size_t n = std::min(stage_bytes, bytes - at);
            std::memcpy(stage, (const uint8_t*) src + at, n);
            if (!gpu::copy_async((uint8_t*) dst + at, stage, n, cs, "ernie5_5 upload") || !gpu::stream_sync(cs))
                throw std::runtime_error(std::string("upload: ") + gpu::last_error());
        }
    }
    void download(void* dst, const void* src, size_t bytes) {
        for (size_t at = 0; at < bytes; at += stage_bytes) {
            const size_t n = std::min(stage_bytes, bytes - at);
            if (!gpu::copy_async(stage, (const uint8_t*) src + at, n, cs, "ernie5_5 download") || !gpu::stream_sync(cs))
                throw std::runtime_error(std::string("download: ") + gpu::last_error());
            std::memcpy((uint8_t*) dst + at, stage, n);
        }
    }

    TensorView view(const lay::Tensor& t) {
        static const char* names[] = {"BF16", "F32", "F8_E4M3", "I8"};
        std::vector<int64_t> shape = t.shape;
        if (t.type == lay::DType::mxfp4) shape.back() /= 2;
        return st->view(t.name, names[(int) t.type], shape);
    }
    TensorView view(const std::string& name) { return st->view(name); }

    /// A BF16 or FP8 weight [n][k] as BF16 on the device (FP8 times its block scale: exact).
    Lin lin(const lay::Tensor& t) {
        const TensorView v = view(t);
        Lin l{nullptr, t.shape[0], t.shape[1]};
        l.w = dev<uint16_t>((size_t) (l.n_out * l.n_in));
        if (t.type == lay::DType::bf16) {
            upload(l.w, v.data, v.bytes);
            return l;
        }
        const TensorView s = st->view(artifact::SafeTensorsDir::scale_name(t.name), "F32");
        const k::fp8_block::Shape g{l.n_out, l.n_in};
        if (s.elements() != g.scale_rows() * g.scale_cols()) throw std::runtime_error(t.name + ": its scale's shape");
        std::vector<uint16_t> out((size_t) (l.n_out * l.n_in));
        parallel(l.n_out, [&](int64_t r) {
            k::fp8_block::dequant_row_bf16(v.data, (const float*) s.data, g, r, out.data() + r * l.n_in);
        });
        upload(l.w, out.data(), out.size() * 2);
        return l;
    }
    /// A BF16 or F32 vector as F32 on the device.
    float* vec(const std::string& name, int64_t n) {
        const TensorView v = view(name);
        if (v.elements() != n) throw std::runtime_error(name + ": " + std::to_string(v.elements()) + " values");
        std::vector<float> h((size_t) n);
        if (v.dtype == "F32") std::memcpy(h.data(), v.data, (size_t) n * 4);
        else if (v.dtype == "BF16")
            for (int64_t i = 0; i < n; ++i) h[(size_t) i] = bf16f(bits16(v)[i]);
        else throw std::runtime_error(name + ": dtype " + v.dtype);
        float* p = dev<float>((size_t) n);
        upload(p, h.data(), h.size() * 4);
        return p;
    }
    /// An F32 matrix the file keeps [in][out], transposed to [out][in] on the device.
    float* f32_t(const std::string& name, int64_t in, int64_t out) {
        const TensorView v = st->view(name, "F32", {in, out});
        std::vector<float> h((size_t) (in * out));
        const float* s = (const float*) v.data;
        for (int64_t i = 0; i < in; ++i)
            for (int64_t o = 0; o < out; ++o) h[(size_t) (o * in + i)] = s[i * out + o];
        float* p = dev<float>(h.size());
        upload(p, h.data(), h.size() * 4);
        return p;
    }
    float scalar(const std::string& name) {
        const TensorView v = st->view(name, "F32", {1});
        float s;
        std::memcpy(&s, v.data, 4);
        return s;
    }

    void load_layer(int64_t l, Layer& L, int64_t cells) {
        const std::vector<lay::Tensor> ts = layer_tensors(l, L.dsa ? lay::Attn::dsa : lay::Attn::hca, d);
        auto T = [&](const std::string& suffix) -> const lay::Tensor& {
            const std::string name = "model.layers." + std::to_string(l) + "." + suffix;
            for (const auto& t : ts)
                if (t.name == name) return t;
            throw std::runtime_error("layout: no " + name);
        };
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const int64_t N = d.hidden;
        L.attn_norm = vec(p + "input_layernorm.weight", N);
        L.ffn_norm = vec(p + "post_attention_layernorm.weight", N);
        const char* hcn[2] = {"self_attention_hyper_connection.", "mlp_hyper_connection."};
        for (int i = 0; i < 2; ++i) {
            const std::string h = p + hcn[i];
            L.hc_fn[i] = f32_t(h + "mapping_proj.weight", HC * N, MIX);
            L.hc_base[i] = vec(h + "bias", MIX);
            const float sc[3] = {scalar(h + "alpha_pre"), scalar(h + "alpha_post"), scalar(h + "alpha_res")};
            L.hc_scale[i] = dev<float>(3);
            upload(L.hc_scale[i], sc, sizeof sc);
        }
        {   // VHA: I + V U^T from U, V [64][16]
            const TensorView u = view(T("self_attn.vha_postmix_U")), v = view(T("self_attn.vha_postmix_V"));
            const int64_t H = u.dim(0), R = u.dim(1);
            std::vector<float> uf((size_t) (H * R)), vf(uf.size()), m((size_t) (H * H));
            for (size_t i = 0; i < uf.size(); ++i) uf[i] = bf16f(bits16(u)[i]), vf[i] = bf16f(bits16(v)[i]);
            k::ernie5_5_vha_matrix(uf.data(), vf.data(), (int) H, (int) R, m.data());
            L.vha = dev<float>(m.size());
            upload(L.vha, m.data(), m.size() * 4);
        }
        const std::string a = p + "self_attn.", c = a + "core_attention.";
        L.gate = lin(T("self_attn.gate_proj.weight"));
        L.wo_b = lin(T("self_attn.o_proj.weight"));
        if (!L.dsa) {
            L.q_down = lin(T("self_attn.linear_q_down_proj.weight"));
            L.kv = lin(T("self_attn.linear_kv_proj.weight"));
            L.q_up = lin(T("self_attn.linear_q_up_proj.weight"));
            L.wo_a = lin(T("self_attn.linear_o_group_proj"));
            L.c_wkv = lin(T("self_attn.core_attention.compressor.linear_wkv.weight"));
            L.c_wgate = lin(T("self_attn.core_attention.compressor.linear_wgate.weight"));
            L.q_norm = vec(a + "q_layernorm.weight", d.q_lora);
            L.kv_norm = vec(a + "kv_layernorm.weight", d.head_dim);
            L.sink = vec(c + "attn_sink", d.heads);
            L.ape = vec(c + "compressor.ape", d.ratio * d.head_dim);
            L.c_norm = vec(c + "compressor.norm.weight", d.head_dim);
            L.c_kv = dev<float>((size_t) (cells * d.head_dim));
            L.c_score = dev<float>((size_t) (cells * d.head_dim));
            L.c_rows = dev<float>((size_t) (cells * d.head_dim));
            L.comp = dev<float>((size_t) ((cells / RATIO + 1) * d.head_dim));
        } else {
            L.q_a = lin(T("self_attn.q_a_proj.weight"));
            L.kv_a = lin(T("self_attn.kv_a_proj_with_mqa.weight"));
            L.q_b = lin(T("self_attn.q_b_proj.weight"));
            L.idx_q = lin(T("self_attn.core_attention.indexer.wq_b.weight"));
            L.idx_k = lin(T("self_attn.core_attention.indexer.wk.weight"));
            L.idx_w = lin(T("self_attn.core_attention.indexer.weights_proj.weight"));
            L.q_a_norm = vec(a + "q_a_layernorm.weight", d.mla_q_lora);
            L.kv_a_norm = vec(a + "kv_a_layernorm.weight", d.kv_lora);
            L.idx_ln_w = vec(c + "indexer.k_norm.weight", d.idx_dim);
            L.idx_ln_b = vec(c + "indexer.k_norm.bias", d.idx_dim);
            L.sink = vec(c + "softmax_offset", d.mla_heads);
            {   // kv_b [H][nope + v][latent]: W_UK^T [H][latent][nope] for the absorbed query, W_UV [H][v][latent]
                const lay::Tensor& t = T("self_attn.kv_b_proj.weight");
                const TensorView v = view(t);
                const TensorView s = st->view(artifact::SafeTensorsDir::scale_name(t.name), "F32");
                const int64_t H = d.mla_heads, NO = d.nope, VD = d.v_head, LR = d.kv_lora;
                const k::fp8_block::Shape g{t.shape[0], t.shape[1]};
                std::vector<uint16_t> full((size_t) (g.n * g.k)), ukt((size_t) (H * LR * NO)), uv((size_t) (H * VD * LR));
                parallel(g.n, [&](int64_t r) {
                    k::fp8_block::dequant_row_bf16(v.data, (const float*) s.data, g, r, full.data() + r * g.k);
                });
                for (int64_t h = 0; h < H; ++h) {
                    const uint16_t* hb = full.data() + h * (NO + VD) * LR;
                    for (int64_t i = 0; i < NO; ++i)
                        for (int64_t j = 0; j < LR; ++j) ukt[(size_t) ((h * LR + j) * NO + i)] = hb[i * LR + j];
                    std::memcpy(uv.data() + h * VD * LR, hb + NO * LR, (size_t) (VD * LR) * 2);
                }
                L.uk_t = {dev<uint16_t>(ukt.size()), H * LR, NO};
                upload(L.uk_t.w, ukt.data(), ukt.size() * 2);
                L.uv = {dev<uint16_t>(uv.size()), H * VD, LR};
                upload(L.uv.w, uv.data(), uv.size() * 2);
            }
            L.latent = dev<float>((size_t) (cells * d.kv_lora));
            L.k_pe = dev<float>((size_t) (cells * d.rope));
            L.idx_keys = dev<float>((size_t) (cells * d.idx_dim));
        }
        if (l == 0) {
            L.f_gate = lin(T("mlp.gate_proj.weight"));
            L.f_up = lin(T("mlp.up_proj.weight"));
            L.f_down = lin(T("mlp.down_proj.weight"));
            return;
        }
        const std::string m = p + "block_sparse_moe.";
        L.f_gate = lin(T("block_sparse_moe.shared_experts.w1.weight"));
        L.f_up = lin(T("block_sparse_moe.shared_experts.w3.weight"));
        L.f_down = lin(T("block_sparse_moe.shared_experts.w2.weight"));
        L.fc1 = lin(T("block_sparse_moe.fc1_latent_proj.weight"));
        L.fc2 = lin(T("block_sparse_moe.fc2_latent_proj.weight"));
        L.latent_norm = vec(m + "latent_norm.weight", d.latent);
        {   // the two routers' rows in one product: gate.weight then gate.weight_1
            const TensorView g0 = view(T("block_sparse_moe.gate.weight")), g1 = view(T("block_sparse_moe.gate.weight_1"));
            L.router = {dev<uint16_t>((size_t) (2 * d.experts * N)), 2 * d.experts, N};
            upload(L.router.w, g0.data, g0.bytes);
            upload(L.router.w + d.experts * N, g1.data, g1.bytes);
        }
        L.r_bias = vec(m + "e_score_correction_bias", d.experts);
        L.r_scale = vec(m + "gate.routed_scaling_factor_param", d.experts);
        L.experts.resize((size_t) d.experts);
        for (int64_t e = 0; e < d.experts; ++e) {
            const auto et = lay::expert_tensors(l, e, d);
            for (int i = 0; i < 3; ++i) {
                const TensorView w = view(et[(size_t) i]);
                const TensorView s = st->view(et[(size_t) i].name + "_scale_inv", "F8_E8M0",
                                              {et[(size_t) i].shape[0], et[(size_t) i].shape[1] / 32});
                L.experts[(size_t) e].codes[i] = w.data;
                L.experts[(size_t) e].scales[i] = s.data;
            }
        }
    }

    /// y[t][..] (row stride ldy) = w x[t][..] (stride ldx) for T rows, eight at a time.
    void mv(const Lin& w, const float* xin, int64_t ldx, float* yout, int64_t ldy, int64_t T) {
        for (int64_t t0 = 0; t0 < T; t0 += 8)
            k::bf16_gemv_fp32_mmvf_multi(xin + t0 * ldx, ldx, w.w, yout + t0 * ldy, ldy, w.n_in, w.n_out,
                                         (int) std::min<int64_t>(8, T - t0), cs);
    }
    void rms(const float* in, const float* w, float* out, int64_t n, int64_t T) {
        k::rms_norm_rows(in, w, 1, out, nullptr, (int) n, (int) T, EPS, cs);
    }
};

Model::Model() = default;
Model::~Model() = default;

int64_t Model::vocab() const { return m_ ? m_->d.vocab : 0; }

bool Model::load(const Options& opt, std::string& err) {
    try {
        opt_ = opt;
        const std::string cfg = read_file(opt.dir + "/config.json");
        auto num = [&](const char* key, double want) {
            std::string v;
            if (!json_value(cfg, key, v) || std::fabs(std::strtod(v.c_str(), nullptr) - want) > 1e-9 * std::fabs(want))
                throw std::runtime_error(std::string("config.json: ") + key + " is " + v + ", this engine reads " +
                                         std::to_string(want));
        };
        if (!is_ernie5_5_dir(opt.dir)) throw std::runtime_error(opt.dir + " is not an ERNIE 5.5 folder");
        m_ = std::make_unique<Impl>();
        Impl& M = *m_;
        const lay::Dims& d = M.d;
        num("hidden_size", (double) d.hidden);
        num("num_hidden_layers", (double) d.layers);
        num("vocab_size", (double) d.vocab);
        num("hc_mult", HC);
        num("hc_sinkhorn_iters", 20);
        num("hc_eps", 1e-6);
        num("rms_norm_eps", 1e-6);
        num("num_experts_per_tok", 10);
        num("n_routed_experts", (double) d.experts);
        num("first_k_dense_replace", 1);
        num("sliding_window", WINDOW);
        num("index_topk", TOPK);
        num("compress_rope_theta", 160000);
        num("rope_theta", 8000000);
        num("activation_situ_beta", 4);
        num("activation_situ_linear_beta", 25);
        std::string ratios;
        if (!json_value(cfg, "compress_ratios", ratios)) throw std::runtime_error("config.json: no compress_ratios");
        std::vector<int> kinds;
        for (char& ch : ratios)
            if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
        std::istringstream rs(ratios);
        for (int r; rs >> r;) {
            if (r != RATIO && r > 0) throw std::runtime_error("config.json: a compress ratio of " + std::to_string(r));
            kinds.push_back(r);
        }
        if ((int64_t) kinds.size() != d.layers) throw std::runtime_error("config.json: compress_ratios' length");
        if (opt.max_t < 1 || opt.max_cells < opt.max_t || opt.max_cells % RATIO != 0)
            throw std::runtime_error("--max-context must be a multiple of 128, at least the window");

        M.cs = gpu::stream_create();
        if (!M.cs) throw std::runtime_error(std::string("stream: ") + gpu::last_error());
        M.stage_bytes = 64u << 20;
        M.stage = M.host<uint8_t>(M.stage_bytes);
        M.st = std::make_unique<artifact::SafeTensorsDir>(opt.dir);
        const int64_t N = d.hidden, cells = opt.max_cells, T = opt.max_t;
        const int nl = opt.layers > 0 ? (int) std::min<int64_t>(opt.layers, d.layers) : (int) d.layers;
        M.layers.resize((size_t) nl);
        for (int l = 0; l < nl; ++l) {
            M.layers[(size_t) l].dsa = lay::attn_kind(kinds[(size_t) l]) == lay::Attn::dsa;
            M.load_layer(l, M.layers[(size_t) l], cells);
            std::fprintf(stderr, "\rxestrata (ernie5.5): layer %d of %d loaded", l + 1, nl);
        }
        std::fprintf(stderr, "\n");
        M.embed = M.st->view("model.embed_tokens.weight", "BF16", {d.vocab, N});
        M.lm_head = M.lin({"lm_head.weight", lay::DType::bf16, {d.vocab, N}});
        M.out_norm = M.vec("model.norm.weight", N);
        M.head_fn = M.f32_t("model.mhc_contract.hc_head_fn", HC * N, HC);
        M.head_base = M.vec("model.mhc_contract.hc_head_base", HC);
        M.head_scale = M.scalar("model.mhc_contract.hc_head_scale");
        M.mm_ranges = M.vec("model.lm_head.multimax_ranges", 4);
        M.mm_ts = M.vec("model.lm_head.multimax_ts", 4);
        {
            float hca[ROT / 2], dsa[ROT / 2];
            k::ernie5_5_rope_freqs(160000.0, ROT, 16.0, 65536, 32, 1, hca);
            k::ernie5_5_rope_freqs(8e6, ROT, 1.0, 65536, 32, 1, dsa);
            M.inv_hca = M.dev<float>(ROT / 2);
            M.inv_dsa = M.dev<float>(ROT / 2);
            M.upload(M.inv_hca, hca, sizeof hca);
            M.upload(M.inv_dsa, dsa, sizeof dsa);
            std::vector<float> ones((size_t) d.head_dim, 1.0f);
            M.ones = M.dev<float>(ones.size());
            M.upload(M.ones, ones.data(), ones.size() * 4);
        }
        // the routed experts' ring: their MXFP4 bytes pinned, then on the device, then decoded
        const size_t ex_bytes = (size_t) (3 * d.expert_ffn * d.latent / 2 + 3 * d.expert_ffn * d.latent / 32);
        for (int i = 0; i < Impl::RING; ++i) {
            M.pin[i] = M.host<uint8_t>(ex_bytes);
            if (!gpu::event_create(&M.pin_done[i])) throw std::runtime_error("event_create");
        }
        M.d_stage = M.dev<uint8_t>(ex_bytes);
        M.d_expert = M.dev<uint16_t>((size_t) (3 * d.expert_ffn * d.latent));
        // the window's buffers
        const int64_t K = 10, P = T * K, W = std::max(d.dense_ffn, d.shared_ffn);
        M.h_emb = M.host<float>((size_t) (T * N));
        M.h_small = M.host<int32_t>((size_t) (T * (2 + k::kStepCount) + T / RATIO + 2 + 2 * P));
        M.h_logits = M.host<float>((size_t) d.vocab);
        M.d_pos = M.dev<int32_t>((size_t) T);
        M.d_steps_in = M.dev<int32_t>((size_t) (T * k::kStepCount));
        M.d_steps = M.dev<int32_t>((size_t) (T * k::kStepCount));
        M.d_bpos = M.dev<int32_t>((size_t) (T / RATIO + 2));
        M.d_rows = M.dev<int32_t>((size_t) P);
        M.d_slot = M.dev<int32_t>((size_t) P);
        M.d_rid = M.dev<int32_t>((size_t) P);
        M.d_topk = M.dev<int32_t>((size_t) (T * TOPK));
        M.d_ids = M.dev<int32_t>((size_t) (T * (TOPK + WINDOW)));
        M.hs = M.dev<float>((size_t) (T * HC * N));
        M.mixes = M.dev<float>((size_t) (T * MIX));
        M.post = M.dev<float>((size_t) (T * HC));
        M.comb = M.dev<float>((size_t) (T * HC * HC));
        M.y = M.dev<float>((size_t) (T * N));
        M.x = M.dev<float>((size_t) (T * N));
        M.f = M.dev<float>((size_t) (T * N));
        M.qr = M.dev<float>((size_t) (T * d.q_lora));
        M.q = M.dev<float>((size_t) (T * d.heads * d.head_dim));
        M.qpe = M.dev<float>((size_t) (T * d.mla_heads * d.rope));
        M.qlat = M.dev<float>((size_t) (T * d.mla_heads * d.kv_lora));
        M.o = M.dev<float>((size_t) (T * d.heads * d.head_dim));
        M.o2 = M.dev<float>((size_t) (T * d.heads * d.head_dim));
        M.z = M.dev<float>((size_t) (T * d.o_groups * d.o_lora));
        M.gt = M.dev<float>((size_t) (T * d.mla_heads * d.v_head));
        M.kvl = M.dev<float>((size_t) (T * (d.kv_lora + d.rope)));
        M.iq = M.dev<float>((size_t) (T * d.idx_heads * d.idx_dim));
        M.ik = M.dev<float>((size_t) (T * d.idx_dim));
        M.iw = M.dev<float>((size_t) (T * d.idx_heads));
        M.scores = M.dev<float>((size_t) (T * cells));
        M.gu = M.dev<float>((size_t) (T * 2 * W));
        M.act = M.dev<float>((size_t) (T * W));
        M.shared = M.dev<float>((size_t) (T * N));
        M.rlog = M.dev<float>((size_t) (T * 2 * d.experts));
        M.rw = M.dev<float>((size_t) P);
        M.lat = M.dev<float>((size_t) (T * d.latent));
        M.xs = M.dev<float>((size_t) (P * d.latent));
        M.gus = M.dev<float>((size_t) (P * 2 * d.expert_ffn));
        M.as = M.dev<float>((size_t) (P * d.expert_ffn));
        M.ys = M.dev<float>((size_t) (P * d.latent));
        M.r = M.dev<float>((size_t) (T * d.latent));
        M.logits = M.dev<float>((size_t) d.vocab);
        M.hmix = M.dev<float>(HC);
        if (!opt.dump.empty()) {
            std::ofstream meta(opt.dump + "/meta.txt");
            meta << "max_cells " << cells << "\nlayers " << nl << "\n";
        }
        size_t free_b = 0, total_b = 0;
        gpu::mem_info(&free_b, &total_b);
        std::fprintf(stderr, "xestrata (ernie5.5): %d layers, %lld cells, windows of %d; %.1f GiB of %.1f GiB VRAM free\n",
                     nl, (long long) cells, (int) T, (double) free_b / (1 << 30), (double) total_b / (1 << 30));
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        m_.reset();
        return false;
    }
}

namespace {

void append(const std::string& path, const void* p, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::app);
    f.write((const char*) p, (std::streamsize) bytes);
}

}  // namespace

bool Model::forward(const int32_t* tokens, int T, int64_t pos, float* logits_out, std::string& err) {
    if (!m_) { err = "not loaded"; return false; }
    if (T < 1 || T > opt_.max_t || pos != pos_ || pos + T > opt_.max_cells) {
        err = "window of " + std::to_string(T) + " at " + std::to_string(pos) + " (the model is at " +
              std::to_string(pos_) + ", " + std::to_string(opt_.max_cells) + " cells)";
        return false;
    }
    try {
        Impl& M = *m_;
        const lay::Dims& d = M.d;
        const int64_t N = d.hidden, cells = opt_.max_cells, K = 10;
        gpu::Stream cs = M.cs;
        const bool dump = !opt_.dump.empty();
        // positions, the indexer's step records, the blocks this window completes
        int32_t* hp = M.h_small;
        int32_t* hst = hp + T;
        int32_t* hb = hst + (size_t) T * k::kStepCount;
        std::vector<int32_t> bpos;
        for (int t = 0; t < T; ++t) {
            hp[t] = (int32_t) (pos + t);
            for (int j = 0; j < k::kStepCount; ++j) hst[t * k::kStepCount + j] = 0;
            hst[t * k::kStepCount + k::kStepPos] = (int32_t) (pos + t);
            if ((pos + t + 1) % RATIO == 0) bpos.push_back((int32_t) ((pos + t) / RATIO * RATIO));
        }
        for (size_t i = 0; i < bpos.size(); ++i) hb[i] = bpos[i];
        const int64_t c_first = bpos.empty() ? 0 : bpos[0] / RATIO;
        gpu::copy_async(M.d_pos, hp, (size_t) T * 4, cs);
        gpu::copy_async(M.d_steps_in, hst, (size_t) T * k::kStepCount * 4, cs);
        if (!bpos.empty()) gpu::copy_async(M.d_bpos, hb, bpos.size() * 4, cs);
        k::ernie5_5_idx_steps(M.d_steps_in, T, WINDOW, TOPK, M.d_steps, cs);
        // the embeddings (BF16 rows of the file widened), four streams of each
        for (int t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= d.vocab) throw std::runtime_error("token " + std::to_string(tokens[t]));
            const uint16_t* row = bits16(M.embed) + (int64_t) tokens[t] * N;
            for (int64_t i = 0; i < N; ++i) M.h_emb[t * N + i] = bf16f(row[i]);
        }
        gpu::copy_async(M.x, M.h_emb, (size_t) (T * N) * 4, cs);
        k::glm5_hc_init(M.x, M.hs, N, T, cs);

        for (size_t l = 0; l < M.layers.size(); ++l) {
            Layer& L = M.layers[l];
            auto hc_read = [&](int i, const float* norm) {
                k::f32_gemm_rows(M.hs, HC * N, L.hc_fn[i], M.mixes, MIX, HC * N, MIX, T, cs);
                k::glm5_hc_pre(M.hs, M.mixes, L.hc_scale[i], L.hc_base[i], EPS, EPS, 20, M.y, M.post, M.comb, N, T, cs,
                               HC, 1.0f, k::HcRms::eps_outside_sqrt);
                M.rms(M.y, norm, M.x, N, T);
            };
            // ---- the attention
            hc_read(0, L.attn_norm);
            if (!L.dsa) {
                const int64_t H = d.heads, D = d.head_dim;
                M.mv(L.q_down, M.x, N, M.qr, d.q_lora, T);
                M.rms(M.qr, L.q_norm, M.qr, d.q_lora, T);
                float* kv_rows = L.c_rows + pos * D;   // the raw rows by position: normed, the tail rotated
                M.mv(L.kv, M.x, N, kv_rows, D, T);
                M.rms(kv_rows, L.kv_norm, kv_rows, D, T);
                k::ernie5_5_rope(kv_rows, M.d_pos, M.inv_hca, T, 1, (int) D, ROT, k::Ernie5_5Rope::gptj_tail, false,
                                 nullptr, EPS, cs);
                M.mv(L.q_up, M.qr, d.q_lora, M.q, H * D, T);
                k::ernie5_5_rope(M.q, M.d_pos, M.inv_hca, T, (int) H, (int) D, ROT, k::Ernie5_5Rope::gptj_tail, false,
                                 M.ones, EPS, cs);
                // the compressor's rows by position, the blocks this window completes, their rotation at 128 c
                M.mv(L.c_wkv, M.x, N, L.c_kv + pos * D, D, T);
                M.mv(L.c_wgate, M.x, N, L.c_score + pos * D, D, T);
                k::ernie5_5_compress(L.c_kv, L.c_score, L.ape, L.c_norm, EPS, RATIO, M.d_pos, T, D, L.comp, cs);
                if (!bpos.empty())
                    k::ernie5_5_rope(L.comp + c_first * D, M.d_bpos, M.inv_hca, (int64_t) bpos.size(), 1, (int) D, ROT,
                                     k::Ernie5_5Rope::gptj_tail, false, nullptr, EPS, cs);
                k::ernie5_5_hca_attn(M.q, L.c_rows, L.comp, L.sink, M.d_pos, T, (int) H, WINDOW, RATIO,
                                     1.0f / std::sqrt((float) D), M.o, cs);
                k::ernie5_5_vha(L.vha, M.o, M.o2, T, (int) H, D, cs);
                k::ernie5_5_rope(M.o2, M.d_pos, M.inv_hca, T, (int) H, (int) D, ROT, k::Ernie5_5Rope::gptj_tail, true,
                                 nullptr, EPS, cs);
                const int64_t G = d.o_groups, OL = d.o_lora, GW = H / G * D;
                for (int64_t g = 0; g < G; ++g)
                    M.mv(L.wo_a.rows(g * OL, OL), M.o2 + g * GW, H * D, M.z + g * OL, G * OL, T);
                M.mv(L.gate, M.qr, d.q_lora, M.gt, G * OL, T);
                k::ernie5_5_sigmoid_mul(M.z, M.gt, T * G * OL, cs);
                M.mv(L.wo_b, M.z, G * OL, M.f, N, T);
            } else {
                const int64_t H = d.mla_heads, QK = d.nope + d.rope, LR = d.kv_lora, R = d.rope, VD = d.v_head;
                const int64_t IH = d.idx_heads, ID = d.idx_dim;
                M.mv(L.q_a, M.x, N, M.qr, d.mla_q_lora, T);
                M.rms(M.qr, L.q_a_norm, M.qr, d.mla_q_lora, T);
                M.mv(L.kv_a, M.x, N, M.kvl, LR + R, T);
                float* lat_rows = L.latent + pos * LR;
                float* pe_rows = L.k_pe + pos * R;
                gpu::copy2d_async(lat_rows, LR * 4, M.kvl, (LR + R) * 4, LR * 4, T, cs);
                gpu::copy2d_async(pe_rows, R * 4, M.kvl + LR, (LR + R) * 4, R * 4, T, cs);
                M.rms(lat_rows, L.kv_a_norm, lat_rows, LR, T);
                k::ernie5_5_rope(pe_rows, M.d_pos, M.inv_dsa, T, 1, (int) R, ROT, k::Ernie5_5Rope::gptj_tail, false,
                                 nullptr, EPS, cs);
                M.mv(L.q_b, M.qr, d.mla_q_lora, M.q, H * QK, T);
                k::ernie5_5_rope(M.q, M.d_pos, M.inv_dsa, T, (int) H, (int) QK, ROT, k::Ernie5_5Rope::gptj_tail, false,
                                 nullptr, EPS, cs);
                gpu::copy2d_async(M.qpe, R * 4, M.q + d.nope, QK * 4, R * 4, T * H, cs);
                for (int64_t h = 0; h < H; ++h)   // the absorbed query: W_UK,h^T q_nope,h
                    M.mv(L.uk_t.rows(h * LR, LR), M.q + h * QK, H * QK, M.qlat + h * LR, H * LR, T);
                // the indexer: its query (neox, the first 64), the keys by position, the head weights, the scores
                M.mv(L.idx_q, M.qr, d.mla_q_lora, M.iq, IH * ID, T);
                k::ernie5_5_rope(M.iq, M.d_pos, M.inv_dsa, T, (int) IH, (int) ID, ROT, k::Ernie5_5Rope::neox_head,
                                 false, nullptr, EPS, cs);
                M.mv(L.idx_k, M.x, N, M.ik, ID, T);
                k::ernie5_5_idx_keys(M.ik, L.idx_ln_w, L.idx_ln_b, EPS, M.inv_dsa, ROT, M.d_pos, T, L.idx_keys, cs);
                M.mv(L.idx_w, M.x, N, M.iw, IH, T);
                k::scale_inplace(M.iw, T * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
                k::glm5_idx_scores(L.idx_keys, M.iq, M.iw, (int) IH, M.d_steps, T, cells, M.scores, cs);
                k::ernie5_5_topk(M.scores, M.d_steps, T, cells, TOPK, M.d_topk, cs);
                k::ernie5_5_dsa_ids(M.d_topk, TOPK, M.d_pos, TOPK, WINDOW, T, TOPK + WINDOW, M.d_ids, cs);
                k::ernie5_5_mla_attn(M.qlat, M.qpe, L.latent, L.k_pe, M.d_ids, TOPK + WINDOW, L.sink, (int) H,
                                     1.0f / std::sqrt((float) QK), T, M.o, cs);
                for (int64_t h = 0; h < H; ++h)   // W_UV,h o_lat,h
                    M.mv(L.uv.rows(h * VD, VD), M.o + h * LR, H * LR, M.o2 + h * VD, H * VD, T);
                k::ernie5_5_vha(L.vha, M.o2, M.o, T, (int) H, VD, cs);
                M.mv(L.gate, M.qr, d.mla_q_lora, M.gt, H * VD, T);
                k::ernie5_5_sigmoid_mul(M.o, M.gt, T * H * VD, cs);
                M.mv(L.wo_b, M.o, H * VD, M.f, N, T);
                if (dump) {   // the indexer's candidates' scores (NaN after them) and its picks
                    std::vector<float> sc((size_t) (T * cells));
                    std::vector<int32_t> sel((size_t) (T * TOPK));
                    M.download(sc.data(), M.scores, sc.size() * 4);
                    M.download(sel.data(), M.d_topk, sel.size() * 4);
                    for (int t = 0; t < T; ++t)
                        for (int64_t j = std::max<int64_t>(pos + t + 1 - WINDOW, 0); j < cells; ++j)
                            sc[(size_t) (t * cells + j)] = std::numeric_limits<float>::quiet_NaN();
                    append(opt_.dump + "/idx" + std::to_string(l) + ".f32", sc.data(), sc.size() * 4);
                    append(opt_.dump + "/sel" + std::to_string(l) + ".i32", sel.data(), sel.size() * 4);
                }
            }
            k::glm5_hc_post(M.f, M.hs, M.post, M.comb, M.hs, N, T, cs);

            // ---- the FFN
            hc_read(1, L.ffn_norm);
            auto glu = [&](const Lin& g, const Lin& u, const Lin& dn, const float* in, float* out) {
                const int64_t W = g.n_out;
                M.mv(g, in, N, M.gu, 2 * W, T);
                M.mv(u, in, N, M.gu + W, 2 * W, T);
                k::ernie5_5_situ_glu(M.gu, M.act, W, T, 4.0f, 25.0f, cs);
                M.mv(dn, M.act, W, out, N, T);
            };
            if (l == 0) {
                glu(L.f_gate, L.f_up, L.f_down, M.x, M.f);
            } else {
                const int64_t E = d.experts, LT = d.latent, IF = d.expert_ffn;
                M.mv(L.router, M.x, N, M.rlog, 2 * E, T);
                k::ernie5_5_router(M.rlog, L.r_bias, L.r_scale, T, (int) E, (int) K, M.d_rid, M.rw, cs);
                glu(L.f_gate, L.f_up, L.f_down, M.x, M.shared);
                M.mv(L.fc1, M.x, N, M.lat, LT, T);
                // the routed rows grouped by expert (ascending), each token's k-th pick's row in `slot`
                M.h_rid.resize((size_t) (T * K));
                M.download(M.h_rid.data(), M.d_rid, M.h_rid.size() * 4);
                int32_t* rows = hb + T / RATIO + 2;
                int32_t* slot = rows + T * K;
                std::vector<int32_t> count((size_t) E + 1, 0);
                for (int32_t e : M.h_rid) {
                    if (e < 0 || e >= E) throw std::runtime_error("router: expert " + std::to_string(e));
                    ++count[(size_t) e + 1];
                }
                for (int64_t e = 0; e < E; ++e) count[(size_t) e + 1] += count[(size_t) e];
                std::vector<int32_t> fill(count.begin(), count.end() - 1);
                for (int64_t i = 0; i < T * K; ++i) {
                    const int32_t p = fill[(size_t) M.h_rid[(size_t) i]]++;
                    rows[p] = (int32_t) (i / K);
                    slot[i] = p;
                }
                gpu::copy_async(M.d_rows, rows, (size_t) (T * K) * 4, cs);
                gpu::copy_async(M.d_slot, slot, (size_t) (T * K) * 4, cs);
                k::ernie5_5_gather_rows(M.lat, M.d_rows, T * K, LT, M.xs, cs);
                const size_t cb = (size_t) (IF * LT / 2), sb = (size_t) (IF * LT / 32);
                int ring = 0;
                for (int64_t e = 0; e < E; ++e) {
                    const int64_t p0 = count[(size_t) e], m = count[(size_t) e + 1] - p0;
                    if (m == 0) continue;
                    const int s = ring++ % Impl::RING;
                    if (M.pin_used[s] && !gpu::event_sync(M.pin_done[s])) throw std::runtime_error("event_sync");
                    const Layer::Expert& X = L.experts[(size_t) e];
                    for (int i = 0; i < 3; ++i) {
                        std::memcpy(M.pin[s] + i * cb, X.codes[i], cb);
                        std::memcpy(M.pin[s] + 3 * cb + i * sb, X.scales[i], sb);
                    }
                    if (!gpu::copy_async(M.d_stage, M.pin[s], 3 * (cb + sb), cs, "ernie5_5 expert") ||
                        !gpu::event_record(M.pin_done[s], cs))
                        throw std::runtime_error(std::string("expert copy: ") + gpu::last_error());
                    M.pin_used[s] = true;
                    for (int i = 0; i < 3; ++i)
                        k::ernie5_5_mxfp4_bf16(M.d_stage + i * cb, M.d_stage + 3 * cb + i * sb, IF, LT,
                                               M.d_expert + i * IF * LT, cs);
                    const Lin w1{M.d_expert, IF, LT}, w3{M.d_expert + IF * LT, IF, LT}, w2{M.d_expert + 2 * IF * LT, LT, IF};
                    M.mv(w1, M.xs + p0 * LT, LT, M.gus + p0 * 2 * IF, 2 * IF, m);
                    M.mv(w3, M.xs + p0 * LT, LT, M.gus + p0 * 2 * IF + IF, 2 * IF, m);
                    k::ernie5_5_situ_glu(M.gus + p0 * 2 * IF, M.as + p0 * IF, IF, m, 4.0f, 25.0f, cs);
                    M.mv(w2, M.as + p0 * IF, IF, M.ys + p0 * LT, LT, m);
                }
                k::ernie5_5_moe_combine(M.ys, M.d_slot, M.rw, T, (int) K, LT, M.r, cs);
                M.rms(M.r, L.latent_norm, M.r, LT, T);
                M.mv(L.fc2, M.r, LT, M.f, N, T);
                k::add_inplace(M.f, M.shared, T * N, cs);
                if (dump) {
                    M.h_rw.resize((size_t) (T * K));
                    M.download(M.h_rw.data(), M.rw, M.h_rw.size() * 4);
                    append(opt_.dump + "/route" + std::to_string(l) + ".i32", M.h_rid.data(), M.h_rid.size() * 4);
                    append(opt_.dump + "/route" + std::to_string(l) + ".f32", M.h_rw.data(), M.h_rw.size() * 4);
                }
            }
            k::glm5_hc_post(M.f, M.hs, M.post, M.comb, M.hs, N, T, cs);
            if (dump) {
                std::vector<float> h((size_t) T * HC * (size_t) N);
                M.download(h.data(), M.hs, h.size() * 4);
                append(opt_.dump + "/l" + std::to_string(l) + ".f32", h.data(), h.size() * 4);
            }
        }
        // ---- the head, the last row: the streams' learned contraction, the norm, lm_head, multimax
        if (logits_out) {
            const float* last = M.hs + (int64_t) (T - 1) * HC * N;
            k::f32_gemm_rows(last, HC * N, M.head_fn, M.hmix, HC, HC * N, HC, 1, cs);
            k::ernie5_5_hc_head(last, M.hmix, M.head_scale, M.head_base, EPS, EPS, M.y, N, 1, cs);
            M.rms(M.y, M.out_norm, M.x, N, 1);
            k::bf16_gemv_fp32_mmvf(M.x, M.lm_head.w, M.logits, N, d.vocab, cs);
            k::ernie5_5_multimax(M.logits, d.vocab, M.mm_ranges, M.mm_ts, cs);
            M.download(logits_out, M.logits, (size_t) d.vocab * 4);
            if (dump) append(opt_.dump + "/logits.f32", logits_out, (size_t) d.vocab * 4);
        }
        if (!gpu::stream_sync(cs)) throw std::runtime_error(std::string("the window: ") + gpu::last_error());
        pos_ = pos + T;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace strata::ernie5_5
