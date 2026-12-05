// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 alesha-pro
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/flash_loop_adapter.cpp - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & SYCL kernels.
// The SYCL port of the alesha-pro/Strata fork's src/kernels/cuda/loop_adapter.cu (MIT): the loader, the pass-gate
// folding and the execution schedule follow it step for step; the device kernels are written in the loop_ops idiom
// (explicit sycl::fma, 16-lane butterfly/SLM reductions, -fno-fast-math -ffp-contract=off) and the low-rank products
// run through the shared loop_lora_add, so every device takes the plain engine's looped-model path.
#include "strata/kernels/flash_loop_adapter.hpp"
#include "strata/kernels/loop_ops.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_flash_loop_adapter
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define FLASH_LOOP_REQD_SG [[sycl::reqd_sub_group_size(32)]]
#else
#define FLASH_LOOP_REQD_SG [[sycl::reqd_sub_group_size(16)]]
#endif

namespace strata::kernels::flash_loop {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr float kRmsEps = 1e-6f;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

inline float lane16_sum(const sycl::sub_group& sg, float v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

template <int kWg, int kDim, class Sh>
inline float wg_sum16(const sycl::nd_item<kDim>& it, float v, Sh& sh) {
    static_assert(kWg == 128 || kWg == 256);
    constexpr int n_sg = kWg / 16;
    const auto sg = it.get_sub_group();
    const int tid = (int) it.get_local_linear_id();
    const int w = tid >> 4;
    const int l = tid & 15;
    v = lane16_sum(sg, v);
    sycl::group_barrier(it.get_group());
    if (l == 0) sh[w] = v;
    sycl::group_barrier(it.get_group());
    float r = (l < n_sg) ? (float) sh[l] : 0.0f;
    return lane16_sum(sg, r);
}

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

// Minimal, zero-dependency JSON parser for the safetensors header & the sidecar ckpt_*.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err,
                          std::map<std::string, std::string>* meta_out = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "flash_loop: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "flash_loop: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "flash_loop: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "flash_loop: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") {
            if (meta_out != nullptr && val.type == JsonVal::kObj) {
                for (const auto& [mk, mv] : val.obj) {
                    if (mv.type == JsonVal::kStr) (*meta_out)[mk] = mv.str;
                }
            }
            continue;
        }
        if (val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            err = "flash_loop: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) { err = "flash_loop: invalid offsets for " + name; return false; }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "flash_loop: truncated tensor data for " + name; return false; }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) { err = "flash_loop: F32 byte size mismatch for " + name; return false; }
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) { err = "flash_loop: BF16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) { err = "flash_loop: F16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_f16(src[i]);
        } else {
            err = "flash_loop: unsupported dtype '";
            err += dtype;
            err += "' for ";
            err += name;
            return false;
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0)
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

int pad_rank32(int r) { return (r + 31) & ~31; }

struct EntryDev {
    float* norm_s_w = nullptr;            // [hc_dim]
    float* norm_a_w = nullptr;            // [hc_dim]
    uint16_t* entry_a_bf16 = nullptr;     // [entry_rank_pad, 2 * hc_dim] BF16
    uint16_t* entry_b_bf16 = nullptr;     // [hc_dim, entry_rank_pad] BF16
    int rank_pad = 0;
    std::vector<float*> gm_eff;           // per extra pass [hc_dim]
    std::vector<float*> gs_eff;           // per extra pass [hc_dim] (tanh-folded)
};

struct MixerDev {
    float* norm_w = nullptr;              // [hc_dim]
    uint16_t* mix_a_bf16 = nullptr;       // [mixer_rank_pad, hc_dim] BF16
    uint16_t* mix_b_bf16 = nullptr;       // [hc_dim, mixer_rank_pad] BF16
    int rank_pad = 0;
    std::vector<float*> g_eff;            // per extra pass [hc_dim] (sigmoid(gate) for dual_coda)
    std::vector<float*> dk_eff;           // per extra pass [hc_dim]
};

struct Store {
    bool ready = false;
    int device = -1;
    std::vector<void*> allocs;
    EntryDev we;
    std::vector<MixerDev> mixers;      // [core_len]
    std::vector<LoraPair> core_loras;  // [extra_passes][core_len][Target::Count]
    std::vector<LoraPair> coda_loras;  // [coda_lora_layers][Target::Count]
    // Fixed scratch (zero token-path allocs, graph-capture safe).  One stream orders every reader and writer.
    float* rank_tmp = nullptr;         // [kChunkTok, kMaxRank]
    uint16_t* rank_bf16_tmp = nullptr; // [kChunkTok, kMaxRank] (prefill xmx_gemm input for B)
    uint16_t* x_bf16_tmp = nullptr;    // [kChunkTok, max_x_bf16] (prefill xmx_gemm input for A)
    float* cat_tmp = nullptr;          // [kChunkTok, 2 * hc_dim]
    float* u_tmp = nullptr;            // [kChunkTok, hc_dim] (also reused as prefill delta_scratch when col_scale != null)
    float* rms_tmp = nullptr;          // [kChunkTok, hc]
    float* f16_tmp = nullptr;          // [kChunkTok, max_f16_in]
    int max_f16_in = 0;

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = strata::gpu::alloc_device(bytes);
        if (!p) {
            err = "flash_loop: device allocation failed (" + std::to_string(bytes >> 20) + " MiB)";
            return nullptr;
        }
        allocs.push_back(p);
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        if (!strata::gpu::copy(p, v.data(), v.size() * sizeof(float))) {
            err = "flash_loop: weight upload failed";
            return nullptr;
        }
        return p;
    }

    // Upload [rows, cols] row-major FP32 weights as [rows_pad, cols] BF16 (trailing rows zero-padded).
    uint16_t* upload_bf16_pad_rows(const std::vector<float>& v, int rows, int rows_pad, int cols, std::string& err) {
        std::vector<uint16_t> b((size_t) rows_pad * (size_t) cols, 0u);
        const size_t n = (size_t) rows * (size_t) cols;
        for (size_t i = 0; i < n; ++i) b[i] = f32_to_bf16_rn(v[i]);
        uint16_t* p = static_cast<uint16_t*>(alloc_dev(b.size() * sizeof(uint16_t), err));
        if (!p) return nullptr;
        if (!strata::gpu::copy(p, b.data(), b.size() * sizeof(uint16_t))) {
            err = "flash_loop: BF16 weight upload failed";
            return nullptr;
        }
        return p;
    }

    // Upload [rows, cols] row-major FP32 weights as [rows, cols_pad] BF16 (trailing cols per row zero-padded).
    uint16_t* upload_bf16_pad_cols(const std::vector<float>& v, int rows, int cols, int cols_pad, std::string& err) {
        std::vector<uint16_t> b((size_t) rows * (size_t) cols_pad, 0u);
        for (int o = 0; o < rows; ++o) {
            const float* src = v.data() + (size_t) o * (size_t) cols;
            uint16_t* dst = b.data() + (size_t) o * (size_t) cols_pad;
            for (int r = 0; r < cols; ++r) dst[r] = f32_to_bf16_rn(src[r]);
        }
        uint16_t* p = static_cast<uint16_t*>(alloc_dev(b.size() * sizeof(uint16_t), err));
        if (!p) return nullptr;
        if (!strata::gpu::copy(p, b.data(), b.size() * sizeof(uint16_t))) {
            err = "flash_loop: BF16 weight upload failed";
            return nullptr;
        }
        return p;
    }

    void reset() {
        for (void* p : allocs) strata::gpu::free(p);
        allocs.clear();
        we = EntryDev{};
        mixers.clear();
        core_loras.clear();
        coda_loras.clear();
        rank_tmp = cat_tmp = u_tmp = rms_tmp = f16_tmp = nullptr;
        rank_bf16_tmp = x_bf16_tmp = nullptr;
        max_f16_in = 0;
        ready = false;
        device = -1;
    }
};

Adapter g_pub;
bool g_per_pass_cond = true;
std::string g_coda_sel;   // empty defaults to "universal"
Store g_stores[kMaxDevices];
std::mutex g_store_mutex;

Store& current_store() {
    int dev = core::current_device();
    if (dev < 0 || dev >= kMaxDevices) dev = 0;
    return g_stores[dev];
}

const char* target_suffix(Target t) {
    switch (t) {
        case Target::GdnQkv: return "linear_attn.in_proj_qkv";
        case Target::GdnZ: return "linear_attn.in_proj_z";
        case Target::GdnA: return "linear_attn.in_proj_a";
        case Target::GdnB: return "linear_attn.in_proj_b";
        case Target::GdnOut: return "linear_attn.out_proj";
        case Target::QsaQ: return "self_attn.q_proj";
        case Target::QsaK: return "self_attn.k_proj";
        case Target::QsaV: return "self_attn.v_proj";
        case Target::QsaO: return "self_attn.o_proj";
        case Target::MoeGate: return "mlp.gate";
        case Target::ShGate: return "mlp.shared_expert.gate_proj";
        case Target::ShUp: return "mlp.shared_expert.up_proj";
        case Target::ShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

bool upload_folded_lora(Store& st, const std::map<std::string, HostTensor>& tensors, const std::string& pfx,
                        float lora_alpha, int p_idx, int rem_idx, bool per_pass, int max_slot, LoraPair& dst,
                        std::string& err) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA)
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "flash_loop: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "flash_loop: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    const int rpad = pad_rank32(rank);
    std::vector<float> gate((size_t) rpad, 0.0f);
    for (int r = 0; r < rank; ++r) gate[(size_t) r] = 1.0f;
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    for (int r = 0; r < rank; ++r) gate[(size_t) r] *= scale;
    dst.a_bf16 = st.upload_bf16_pad_rows(ta.data, rank, rpad, in_dim, err);
    if (!dst.a_bf16) return false;
    dst.b_bf16 = st.upload_bf16_pad_cols(tb.data, out_dim, rank, rpad, err);
    if (!dst.b_bf16) return false;
    dst.rank_scale = st.upload_f32(gate, err);
    if (!dst.rank_scale) return false;
    dst.scalar_scale = 1.0f;
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rpad;
    return true;
}

bool upload_dual_parts(Store& st, const std::map<std::string, HostTensor>& tensors, Adapter& cfg, int& total_hooks,
                       int& max_in_dim, std::string& err) {
    constexpr float kLoraScale = 0.25f;
    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "flash_loop: missing dual-coda tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };
    const int extra_p = cfg.num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;

    // 1. Cross-pass mixers [core_len]: precompute w1 = 1 + norm.weight and keep mix_a/mix_b in BF16 (mix_b transposed)
    // with per-column sigmoid(gate) applied at add-back.
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "mixers." + std::to_string(cfg.core_start + i) + ".";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a.weight");
        const HostTensor* mb = req(pfx + "mix_b.weight");
        const HostTensor* gt = req(pfx + "gate.weight");
        if (!nw || !ma || !mb || !gt) return false;
        if ((int64_t) nw->data.size() != cfg.hc_dim || (int64_t) gt->data.size() != cfg.hc_dim ||
            ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim || mb->shape.size() != 2 ||
            mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "flash_loop: dual-coda mixer shape mismatch at layer " + std::to_string(cfg.core_start + i);
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        if (cfg.mixer_rank <= 0 || cfg.mixer_rank > kMaxRank) {
            err = "flash_loop: dual-coda mixer rank out of range (" + std::to_string(cfg.mixer_rank) + ")";
            return false;
        }
        const int rpad = pad_rank32(cfg.mixer_rank);
        std::vector<float> w1(nw->data.size());
        for (size_t j = 0; j < w1.size(); ++j) w1[j] = 1.0f + nw->data[j];
        std::vector<float> g_sig((size_t) cfg.hc_dim);
        for (int64_t j = 0; j < cfg.hc_dim; ++j) g_sig[(size_t) j] = 1.0f / (1.0f + std::exp(-gt->data[(size_t) j]));
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(w1, err);
        mx.mix_a_bf16 = st.upload_bf16_pad_rows(ma->data, cfg.mixer_rank, rpad, (int) cfg.hc_dim, err);
        mx.mix_b_bf16 = st.upload_bf16_pad_cols(mb->data, (int) cfg.hc_dim, cfg.mixer_rank, rpad, err);
        mx.rank_pad = rpad;
        float* g_dev = st.upload_f32(g_sig, err);
        if (!mx.norm_w || !mx.mix_a_bf16 || !mx.mix_b_bf16 || !g_dev) return false;
        mx.g_eff.assign((size_t) extra_p, g_dev);
    }

    auto upload_pair = [&](const std::string& an, const std::string& bn, LoraPair& dst) -> bool {
        const HostTensor* ta = req(an);
        const HostTensor* tb = req(bn);
        if (!ta || !tb) return false;
        if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[0] != tb->shape[1] ||
            ta->shape[0] <= 0 || ta->shape[0] > kMaxRank) {
            err = "flash_loop: invalid dual-coda LoRA shapes for " + an;
            return false;
        }
        const int rank = (int) ta->shape[0];
        const int rpad = pad_rank32(rank);
        const int in_dim = (int) ta->shape[1];
        const int out_dim = (int) tb->shape[0];
        dst.a_bf16 = st.upload_bf16_pad_rows(ta->data, rank, rpad, in_dim, err);
        dst.b_bf16 = st.upload_bf16_pad_cols(tb->data, out_dim, rank, rpad, err);
        if (!dst.a_bf16 || !dst.b_bf16) return false;
        dst.rank_scale = nullptr;
        dst.scalar_scale = kLoraScale;
        dst.rank = rpad;
        dst.in_dim = in_dim;
        dst.out_dim = out_dim;
        ++total_hooks;
        max_in_dim = std::max(max_in_dim, dst.in_dim);
        return true;
    };

    const size_t n_tgt = (size_t) Target::Count;
    const char* kinds[2] = {"attn", "mlp"};
    const Target tg[2] = {Target::Attn, Target::Mlp};
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    for (int p = 0; p < extra_p; ++p) {
        for (int i = 0; i < core_len; ++i) {
            for (int k = 0; k < 2; ++k) {
                const std::string base = "core_lora.pass_" + std::to_string(p + 1) + "." +
                                         std::to_string(cfg.core_start + i) + "." + kinds[k];
                LoraPair& dst = st.core_loras[((size_t) p * (size_t) core_len + (size_t) i) * n_tgt + (size_t) tg[k]];
                if (!upload_pair(base + "_a.weight", base + "_b.weight", dst)) return false;
            }
        }
    }

    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        for (int k = 0; k < 2; ++k) {
            const std::string base = "coda_lora." + cfg.coda_sel + "." + std::to_string(cfg.core_end + j) + "." +
                                     kinds[k];
            LoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) tg[k]];
            if (!upload_pair(base + "_a.weight", base + "_b.weight", dst)) return false;
        }
    }

    const HostTensor* cd = req("meta.cd_omega");
    if (!cd) return false;
    cfg.coda_cd = cd->data;
    for (float& v : cfg.coda_cd) v = std::min(1.0f, std::max(0.0f, v));
    if ((int) cfg.coda_cd.size() < cfg.coda_lora_layers) {
        err = "flash_loop: meta.cd_omega is shorter than coda_lora_layers";
        return false;
    }
    return true;
}

bool upload_to_store(Store& st, int dev, const std::map<std::string, HostTensor>& tensors, Adapter& cfg,
                     bool per_pass_cond, std::string& err) {
    st.reset();
    st.device = dev;

    if (cfg.dual_coda) {
        int total_hooks = 0;
        int max_in_dim = (int) cfg.n_embd;
        if (!upload_dual_parts(st, tensors, cfg, total_hooks, max_in_dim, err)) {
            st.reset();
            return false;
        }
        st.max_f16_in = max_in_dim;
        const size_t max_x_bf16 = (size_t) std::max<int64_t>(cfg.hc_dim, (int64_t) max_in_dim);
        st.rank_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
        st.rank_bf16_tmp = static_cast<uint16_t*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(uint16_t), err));
        st.x_bf16_tmp = static_cast<uint16_t*>(st.alloc_dev((size_t) kChunkTok * max_x_bf16 * sizeof(uint16_t), err));
        st.u_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
        if (!st.rank_tmp || !st.rank_bf16_tmp || !st.x_bf16_tmp || !st.u_tmp) {
            st.reset();
            return false;
        }
        cfg.total_lora_hooks = total_hooks;
        st.ready = true;
        return true;
    }

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "flash_loop: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a; per-pass entry_b with gm_eff folded in, gs_eff)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "flash_loop: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        if (cfg.entry_rank > kMaxRank) {
            err = "flash_loop: workspace_entry rank exceeds " + std::to_string(kMaxRank);
            st.reset();
            return false;
        }
        const int erpad = pad_rank32(cfg.entry_rank);
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        st.we.entry_a_bf16 = st.upload_bf16_pad_rows(ea->data, cfg.entry_rank, erpad, (int) (2 * cfg.hc_dim), err);
        st.we.entry_b_bf16 = st.upload_bf16_pad_cols(eb->data, (int) cfg.hc_dim, cfg.entry_rank, erpad, err);
        st.we.rank_pad = erpad;
        if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a_bf16 || !st.we.entry_b_bf16) {
            st.reset();
            return false;
        }
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    // 2. CrossPassMixers [core_len]
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "flash_loop: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        if (cfg.mixer_rank > kMaxRank) {
            err = "flash_loop: mixer rank exceeds " + std::to_string(kMaxRank);
            st.reset();
            return false;
        }
        const int mrpad = pad_rank32(cfg.mixer_rank);
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(nw->data, err);
        mx.mix_a_bf16 = st.upload_bf16_pad_rows(ma->data, cfg.mixer_rank, mrpad, (int) cfg.hc_dim, err);
        mx.mix_b_bf16 = st.upload_bf16_pad_cols(mb->data, (int) cfg.hc_dim, cfg.mixer_rank, mrpad, err);
        mx.rank_pad = mrpad;
        if (!mx.norm_w || !mx.mix_a_bf16 || !mx.mix_b_bf16) { st.reset(); return false; }
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    // 3. Core per-pass LoRAs
    const size_t n_tgt = (size_t) Target::Count;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) Target::Count; ++t) {
                LoraPair& dst =
                    st.core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                if (!upload_folded_lora(st, tensors, lpfx + target_suffix((Target) t), cfg.lora_alpha, p_idx,
                                        rem_idx, per_pass_cond, max_slot, dst, err)) {
                    st.reset();
                    return false;
                }
                if (dst.valid()) {
                    ++total_hooks;
                    if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) Target::Count; ++t) {
            LoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            if (!upload_folded_lora(st, tensors, cpfx + target_suffix((Target) t), cfg.lora_alpha, -1, -1, false,
                                    max_slot, dst, err)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers
    st.max_f16_in = max_in_dim;
    const size_t max_x_bf16 = (size_t) std::max<int64_t>(2 * cfg.hc_dim, (int64_t) max_in_dim);
    st.rank_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.rank_bf16_tmp = static_cast<uint16_t*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(uint16_t), err));
    st.x_bf16_tmp = static_cast<uint16_t*>(st.alloc_dev((size_t) kChunkTok * max_x_bf16 * sizeof(uint16_t), err));
    st.cat_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * 2 * (size_t) cfg.hc_dim * sizeof(float), err));
    st.u_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.rms_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    st.f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    if (!st.rank_tmp || !st.rank_bf16_tmp || !st.x_bf16_tmp || !st.cat_tmp || !st.u_tmp || !st.rms_tmp ||
        !st.f16_tmp) {
        st.reset();
        return false;
    }

    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

// ================================ SYCL KERNELS ================================

// HCWorkspaceEntry's grouped norms and anchor interpolation, one work-group per (token, stream):
//   ns = rms_norm(m_prev, norm_s), na = rms_norm(anchor, norm_a)   (per stream, over n_embd)
//   cat[t, d] = ns[d], cat[t, hc_dim + d] = na[d];  rms[t, c] = sqrt(mean(anchor^2) + eps)
//   out[t, j] = anchor[t, j] + gs_eff[j] * (ns[t, j] * rms[t, c] - anchor[t, j])
// Every read of m_prev precedes the first write of out, so out may alias m_prev.
void entry_norm_kernel(sycl::queue& q, const float* anchor, const float* m_prev, const float* norm_s,
                       const float* norm_a, const float* gs_eff, float* cat, float* rms, float* out, int n_embd,
                       int hc, int nt, float eps) {
    constexpr int kWg = 256;
    const int hc_dim = n_embd * hc;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nt, (size_t) hc * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) FLASH_LOOP_REQD_SG {
                           const int t = (int) it.get_group(0);
                           const int c = (int) it.get_group(1);
                           const int tid = (int) it.get_local_id(1);
                           const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
                           const float* ap = anchor + base;
                           const float* sp = m_prev + base;
                           const float* ws = norm_s + (size_t) c * (size_t) n_embd;
                           const float* wa = norm_a + (size_t) c * (size_t) n_embd;
                           float* ns_out = cat + (size_t) t * (size_t) hc_dim + (size_t) c * (size_t) n_embd;
                           float* na_out = ns_out + (size_t) hc_dim;
                           float* op = out + base;
                           float ss_a = 0.0f, ss_s = 0.0f;
                           for (int i = tid; i < n_embd; i += kWg) {
                               const float av = ap[i], sv = sp[i];
                               ss_a = sycl::fma(av, av, ss_a);
                               ss_s = sycl::fma(sv, sv, ss_s);
                           }
                           const float tot_a = wg_sum16<kWg>(it, ss_a, sh);
                           sycl::group_barrier(it.get_group());
                           const float tot_s = wg_sum16<kWg>(it, ss_s, sh);
                           const float inv_a = sycl::rsqrt(tot_a / (float) n_embd + eps);
                           const float inv_s = sycl::rsqrt(tot_s / (float) n_embd + eps);
                           const float rms_a = sycl::sqrt(tot_a / (float) n_embd + eps);
                           if (tid == 0) rms[(size_t) t * (size_t) hc + (size_t) c] = rms_a;
                           for (int i = tid; i < n_embd; i += kWg) {
                               ns_out[i] = sp[i] * inv_s * ws[i];
                               na_out[i] = ap[i] * inv_a * wa[i];
                           }
                           sycl::group_barrier(it.get_group());
                           for (int i = tid; i < n_embd; i += kWg) {
                               const size_t j = (size_t) c * (size_t) n_embd + (size_t) i;
                               const float av = ap[i];
                               const float s_hat = ns_out[i] * rms_a;
                               op[i] = av + gs_eff[j] * (s_hat - av);
                           }
                       });
    });
}

// HCCrossPassMixer's grouped norm and delta_kappa scale, one work-group per (token, stream):
//   u[t, j] = rms_norm(m_prev, norm_w)[t, j];  out[t, j] = x[t, j] + dk_eff[j] * x[t, j]
// out may alias x (each work-item reads and writes only its own elements).
void mixer_norm_kernel(sycl::queue& q, const float* x, const float* m_prev, const float* norm_w, const float* dk_eff,
                       float* u, float* out, int n_embd, int hc, int nt, float eps) {
    constexpr int kWg = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nt, (size_t) hc * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) FLASH_LOOP_REQD_SG {
                           const int t = (int) it.get_group(0);
                           const int c = (int) it.get_group(1);
                           const int tid = (int) it.get_local_id(1);
                           const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
                           const float* mp = m_prev + base;
                           const float* xp = x + base;
                           const float* w = norm_w + (size_t) c * (size_t) n_embd;
                           float* up = u + base;
                           float* op = out + base;
                           float ss = 0.0f;
                           for (int i = tid; i < n_embd; i += kWg) ss = sycl::fma(mp[i], mp[i], ss);
                           const float inv = sycl::rsqrt(wg_sum16<kWg>(it, ss, sh) / (float) n_embd + eps);
                           for (int i = tid; i < n_embd; i += kWg) {
                               const size_t j = (size_t) c * (size_t) n_embd + (size_t) i;
                               up[i] = mp[i] * inv * w[i];
                               const float xv = xp[i];
                               op[i] = xv + dk_eff[j] * xv;
                           }
                       });
    });
}

// Strided IEEE FP16 -> FP32 row pack for the prefill LoRA path.
void f16_to_f32_rows_kernel(sycl::queue& q, const uint16_t* src, int src_ld, float* dst, int cols, int rows) {
    const auto* hs = reinterpret_cast<const sycl::half*>(src);
    const size_t total = (size_t) rows * (size_t) cols;
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const size_t r = i / (size_t) cols;
        const size_t c = i % (size_t) cols;
        dst[i] = (float) hs[r * (size_t) src_ld + c];
    });
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match, one work-group per (token, stream):
//   bv = m_cur + omega * (m_cur - m_ref);  out = bv * rms(m_cur) / rms(bv)
// R_out may alias m_cur (the sum pass reads every element before the write pass touches any).
sycl::event cd_hidden_kernel(sycl::queue& q, const float* m_cur, const float* m_ref, float* out, float omega,
                             int n_embd, int hc, int nt, float eps) {
    constexpr int kWg = 256;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nt, (size_t) hc * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) FLASH_LOOP_REQD_SG {
                           const int t = (int) it.get_group(0);
                           const int c = (int) it.get_group(1);
                           const int tid = (int) it.get_local_id(1);
                           const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
                           const float* cr = m_cur + base;
                           const float* rr = m_ref + base;
                           float* yr = out + base;
                           float sc = 0.0f, sb = 0.0f;
                           for (int i = tid; i < n_embd; i += kWg) {
                               const float cv = cr[i];
                               const float bv = cv + omega * (cv - rr[i]);
                               sc = sycl::fma(cv, cv, sc);
                               sb = sycl::fma(bv, bv, sb);
                           }
                           const float tot_c = wg_sum16<kWg>(it, sc, sh);
                           sycl::group_barrier(it.get_group());
                           const float tot_b = wg_sum16<kWg>(it, sb, sh);
                           const float scale = sycl::sqrt(tot_c / (float) n_embd + eps) *
                                               sycl::rsqrt(tot_b / (float) n_embd + eps);
                           for (int i = tid; i < n_embd; i += kWg) {
                               const float cv = cr[i];
                               const float bv = cv + omega * (cv - rr[i]);
                               yr[i] = bv * scale;
                           }
                       });
    });
}

// strata_dual_coda_loop_v1 mixer step 1:
//   dn[t, j] = (m_prev[t, j] - x[t, j]) * rsqrt(mean_j((m_prev - x)^2) + eps) * w1[j]
// Single RMS over the entire hc_dim vector, w1 = 1 + norm.weight.  Vectorized float4 when 16-byte aligned.
void dual_mix_norm_kernel(sycl::queue& q, const float* x, const float* m_prev, const float* w1, float* dn, int hc_dim,
                          int nt, float eps) {
    constexpr int kWg = 256;
    const bool vec4 = (hc_dim & 3) == 0 &&
                      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(m_prev) |
                        reinterpret_cast<uintptr_t>(w1) | reinterpret_cast<uintptr_t>(dn)) & 15u) == 0;
    if (vec4) {
        const int d4 = hc_dim >> 2;
        const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
        const auto* m4 = reinterpret_cast<const sycl::float4*>(m_prev);
        const auto* w4 = reinterpret_cast<const sycl::float4*>(w1);
        auto* o4 = reinterpret_cast<sycl::float4*>(dn);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh(16, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nt * kWg), sycl::range<1>(kWg)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] FLASH_LOOP_REQD_SG {
                               const int t = (int) it.get_group(0);
                               const int tid = (int) it.get_local_id(0);
                               const size_t base = (size_t) t * (size_t) d4;
                               const auto* xp = x4 + base;
                               const auto* mp = m4 + base;
                               auto* op = o4 + base;
                               float ss = 0.0f;
                               for (int k = tid; k < d4; k += kWg) {
                                   const sycl::float4 d = mp[k] - xp[k];
                                   ss = sycl::fma(d.x(), d.x(), sycl::fma(d.y(), d.y(), sycl::fma(d.z(), d.z(), sycl::fma(d.w(), d.w(), ss))));
                               }
                               const float inv = sycl::rsqrt(wg_sum16<kWg>(it, ss, sh) / (float) hc_dim + eps);
                               for (int k = tid; k < d4; k += kWg) {
                                   const sycl::float4 d = mp[k] - xp[k];
                                   const sycl::float4 w = w4[k];
                                   op[k] = sycl::float4(d.x() * inv * w.x(), d.y() * inv * w.y(),
                                                        d.z() * inv * w.z(), d.w() * inv * w.w());
                               }
                           });
        });
        return;
    }
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nt * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) FLASH_LOOP_REQD_SG {
                           const int t = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const size_t base = (size_t) t * (size_t) hc_dim;
                           const float* xp = x + base;
                           const float* mp = m_prev + base;
                           float* op = dn + base;
                           float ss = 0.0f;
                           for (int k = tid; k < hc_dim; k += kWg) {
                               const float d = mp[k] - xp[k];
                               ss = sycl::fma(d, d, ss);
                           }
                           const float inv = sycl::rsqrt(wg_sum16<kWg>(it, ss, sh) / (float) hc_dim + eps);
                           for (int k = tid; k < hc_dim; k += kWg) op[k] = (mp[k] - xp[k]) * inv * w1[k];
                       });
    });
}

// Per-token LoopCD-Hidden with per-stream RMS match; rows with omega == 0.0f stay bit-exact.
sycl::event cd_hidden_per_tok_kernel(sycl::queue& q, const float* m_cur, const float* m_ref, float* out,
                                     const float* omega_per_tok, int n_embd, int hc, int nt, float eps) {
    constexpr int kWg = 256;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nt, (size_t) hc * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) FLASH_LOOP_REQD_SG {
                           const int t = (int) it.get_group(0);
                           const int c = (int) it.get_group(1);
                           const int tid = (int) it.get_local_id(1);
                           const float omega = omega_per_tok[t];
                           const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
                           const float* cr = m_cur + base;
                           const float* rr = m_ref + base;
                           float* yr = out + base;
                           if (omega == 0.0f) {
                               if (yr != cr) {
                                   for (int i = tid; i < n_embd; i += kWg) yr[i] = cr[i];
                               }
                               return;
                           }
                           float sc = 0.0f, sb = 0.0f;
                           for (int i = tid; i < n_embd; i += kWg) {
                               const float cv = cr[i];
                               const float bv = cv + omega * (cv - rr[i]);
                               sc = sycl::fma(cv, cv, sc);
                               sb = sycl::fma(bv, bv, sb);
                           }
                           const float tot_c = wg_sum16<kWg>(it, sc, sh);
                           sycl::group_barrier(it.get_group());
                           const float tot_b = wg_sum16<kWg>(it, sb, sh);
                           const float scale = sycl::sqrt(tot_c / (float) n_embd + eps) *
                                               sycl::rsqrt(tot_b / (float) n_embd + eps);
                           for (int i = tid; i < n_embd; i += kWg) {
                               const float cv = cr[i];
                               const float bv = cv + omega * (cv - rr[i]);
                               yr[i] = bv * scale;
                           }
                       });
    });
}

void free_all() {
    for (int d = 0; d < kMaxDevices; ++d) {
        if (g_stores[d].device >= 0) {
            core::OnDevice on(g_stores[d].device);
            g_stores[d].reset();
        } else {
            g_stores[d].reset();
        }
    }
    g_pub = Adapter{};
}

}  // namespace

const Adapter& adapter() { return g_pub; }

const LoraPair* Adapter::lora(int pass, int64_t layer, Target target) const {
    if (!loaded()) return nullptr;
    const Store& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) Target::Count) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx = ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) *
                               (size_t) Target::Count + (size_t) ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) Target::Count + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void free() {
    std::lock_guard<std::mutex> lock(g_store_mutex);
    free_all();
}

void set_coda(const std::string& sel) {
    std::lock_guard<std::mutex> lock(g_store_mutex);
    g_coda_sel = sel;
}

bool load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers, int64_t n_embd,
          int64_t hc, std::string& summary, std::string& err, bool cd_thinking, int32_t think_start_id,
          int32_t think_end_id) {
    std::lock_guard<std::mutex> lock(g_store_mutex);
    free_all();
    if (num_passes < 2) {
        err = "flash_loop: --loop-passes must be >= 2 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if (num_passes > 8) {
        err = "flash_loop: --loop-passes > 8 is not supported";
        return false;
    }
    if (!std::isfinite(cd_omega)) {
        err = "flash_loop: --loop-cd-omega must be finite";
        return false;
    }
    if (cd_thinking && (think_start_id < 0 || think_end_id < 0 || think_start_id == think_end_id)) {
        err = "flash_loop: --loop-cd-think-ids requires two distinct non-negative token IDs";
        return false;
    }

    Adapter cfg;
    cfg.mode = "gated_workspace";
    cfg.num_passes = num_passes;
    cfg.cd_omega = cd_omega;
    cfg.cd_thinking = cd_thinking;
    cfg.think_start_id = think_start_id;
    cfg.think_end_id = think_end_id;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.ckpt_path = safetensors_path;
    bool per_pass_cond = true;

    // Sidecar JSON (<stem>.json): the loop_config object (version 3 checkpoints) or top-level keys.
    {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (parse_json(jtxt, jroot) && jroot.type == JsonVal::kObj) {
                const JsonVal* c = &jroot;
                auto it_lc = jroot.obj.find("loop_config");
                if (it_lc != jroot.obj.end() && it_lc->second.type == JsonVal::kObj) c = &it_lc->second;
                auto get_int = [&](const char* k, int& dst) {
                    auto it = c->obj.find(k);
                    if (it != c->obj.end() && it->second.type == JsonVal::kNum) dst = (int) it->second.num;
                };
                auto get_flt = [&](const char* k, float& dst) {
                    auto it = c->obj.find(k);
                    if (it != c->obj.end() && it->second.type == JsonVal::kNum) dst = (float) it->second.num;
                };
                auto get_bool = [&](const char* k, bool& dst) {
                    auto it = c->obj.find(k);
                    if (it != c->obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
                };
                auto get_str = [&](const char* k, std::string& dst) {
                    auto it = c->obj.find(k);
                    if (it != c->obj.end() && it->second.type == JsonVal::kStr) dst = it->second.str;
                };
                get_int("core_start", cfg.core_start);
                get_int("core_end", cfg.core_end);
                get_int("coda_lora_layers", cfg.coda_lora_layers);
                get_int("t_max", cfg.t_max);
                get_flt("lora_alpha", cfg.lora_alpha);
                get_bool("per_pass_conditioning", per_pass_cond);
                get_str("mode", cfg.mode);
            }
        }
    }

    std::map<std::string, HostTensor> tensors;
    std::map<std::string, std::string> meta;
    if (!load_safetensors_cpu(safetensors_path, tensors, err, &meta)) return false;

    if (auto it_fmt = meta.find("format"); it_fmt != meta.end() && it_fmt->second == "strata_dual_coda_loop_v1") {
        auto parse_range = [&](const char* key, int& lo, int& hi_excl) {
            const auto it = meta.find(key);
            if (it == meta.end()) return false;
            const std::string& s = it->second;
            const size_t sep = s.find("..");
            if (sep == std::string::npos || sep == 0 || sep + 2 >= s.size()) return false;
            char* ea = nullptr;
            char* eb = nullptr;
            const long a = std::strtol(s.c_str(), &ea, 10);
            const long b = std::strtol(s.c_str() + sep + 2, &eb, 10);
            if (ea != s.c_str() + sep || eb != s.c_str() + s.size()) return false;
            lo = (int) a;
            hi_excl = (int) b + 1;
            return true;
        };
        int cs = 0, ce = 0, ds = 0, de = 0;
        if (!parse_range("core_layers", cs, ce) || !parse_range("coda_layers", ds, de) || ds != ce) {
            err = "flash_loop: dual-coda metadata core_layers / coda_layers missing or not adjacent";
            return false;
        }
        const std::string coda_sel = g_coda_sel.empty() ? "universal" : g_coda_sel;
        if (coda_sel != "universal" && coda_sel != "compact") {
            err = "flash_loop: --loop-coda must be 'universal' or 'compact' (got '" + coda_sel + "')";
            return false;
        }
        if (num_passes > 3) {
            err = "flash_loop: dual-coda adapter supports --loop-passes 2 or 3 (got " + std::to_string(num_passes) + ")";
            return false;
        }
        cfg.dual_coda = true;
        cfg.bypass_effort_off = (meta.count("bypass_effort_off") != 0 && meta["bypass_effort_off"] == "true");
        cfg.core_start = cs;
        cfg.core_end = ce;
        cfg.coda_lora_layers = de - ds;
        cfg.coda_sel = coda_sel;
        cfg.mode = "dual_coda";
        cfg.t_max = 3;
        // LoopCD-Hidden is unused; cd_omega stays 1.0f so callers upload the sticky </think> per-token flag vector.
        cfg.cd_omega = 1.0f;
        cfg.cd_thinking = true;
        cfg.think_start_id = kStickyClose;
        cfg.think_end_id = 248069;
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "flash_loop: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (cfg.mode != "gated_workspace" && !cfg.dual_coda) {
        err = "flash_loop: only mode='gated_workspace' or 'dual_coda' is supported (got '";
        err += cfg.mode;
        err += "')";
        return false;
    }

    const int dev = core::current_device();
    if (dev < 0 || dev >= kMaxDevices) {
        err = "flash_loop: device index out of range";
        return false;
    }
    if (!upload_to_store(g_stores[dev], dev, tensors, cfg, per_pass_cond, err)) return false;

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;

    char buf[320];
    if (cfg.dual_coda) {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d(%s) hooks=%d mode=%s bypass_effort_off=%d",
                      cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.coda_sel.c_str(),
                      cfg.total_lora_hooks, cfg.mode.c_str(), (int) cfg.bypass_effort_off);
    } else if (cfg.cd_thinking) {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f cd_thinking=1(%d,%d)",
                      cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks,
                      cfg.mode.c_str(), cfg.cd_omega, (int) cfg.think_start_id, (int) cfg.think_end_id);
    } else {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f", cfg.num_passes,
                      cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks, cfg.mode.c_str(),
                      cfg.cd_omega);
    }
    summary = buf;
    return true;
}

bool replicate(std::string& err) {
    std::lock_guard<std::mutex> lock(g_store_mutex);
    if (!g_pub.loaded()) return true;
    const int dev = core::current_device();
    if (dev < 0 || dev >= kMaxDevices) {
        err = "flash_loop: device index out of range";
        return false;
    }
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    Adapter cfg_copy = g_pub;
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, g_per_pass_cond, err);
}

int64_t extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const Adapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t) la.extra_passes();
}

int64_t extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const Adapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t) la.extra_passes();
}

std::vector<Step> schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi, bool bypass) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const Adapter& la = g_pub;
    std::vector<Step> out;
    if (!la.loaded() || bypass) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            Step s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        Step s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                Step s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        Step s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        Step& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

bool split_cyclic(const std::vector<int64_t>& stage_begin) {
    const Adapter& la = g_pub;
    if (!la.loaded()) return false;
    for (size_t i = 1; i < stage_begin.size(); ++i)
        if (stage_begin[i] > la.core_start && stage_begin[i] < la.core_end) return true;
    return false;
}

std::vector<Visit> itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin) {
    std::vector<Visit> visits;
    const Adapter& la = g_pub;
    if (!la.loaded() || stage_begin.empty() || stage_begin[0] != 0) return visits;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t A = la.core_start, B = la.core_end;
    const int P = la.num_passes;
    const int S = (int) stage_begin.size();
    auto is_q = [&](int64_t l) { return (l % I) == (I - 1); };
    auto owner_of = [&](int64_t l) {
        int o = 0;
        while (o + 1 < S && l >= stage_begin[(size_t) o + 1]) ++o;
        return o;
    };
    auto stage_end = [&](int o) { return o + 1 < S ? stage_begin[(size_t) o + 1] : n_layers; };
    auto F = [&](bool q, int64_t x) { return q ? x / I : x - x / I; };   // layers of the type in [0, x)
    // per owner and type: the core layers it holds (h) and each one's rank (r)
    std::vector<int64_t> rank((size_t) n_layers, 0), h_g((size_t) S, 0), h_q((size_t) S, 0);
    for (int64_t l = A; l < B; ++l) {
        const int o = owner_of(l);
        rank[(size_t) l] = is_q(l) ? h_q[(size_t) o]++ : h_g[(size_t) o]++;
    }
    auto base_step = [&](int64_t l) {
        Step s;
        s.layer = l;
        s.pass = 0;
        if (is_q(l)) s.qsa_slot = F(true, l);
        else s.gdn_slot = F(false, l);
        return s;
    };
    std::vector<Step> order;
    order.reserve((size_t) (n_layers + (int64_t) (P - 1) * (B - A)));
    for (int64_t l = 0; l < B; ++l) order.push_back(base_step(l));
    for (int p = 1; p < P; ++p)
        for (int64_t l = A; l < B; ++l) {
            const int o = owner_of(l);
            const bool q = is_q(l);
            Step s;
            s.layer = l;
            s.pass = p;
            s.core_step = (int) (l - A);
            const int64_t slot = F(q, stage_end(o)) + (int64_t) (p - 1) * (q ? h_q[(size_t) o] : h_g[(size_t) o]) +
                                 rank[(size_t) l];
            if (q) s.qsa_slot = slot;
            else s.gdn_slot = slot;
            s.run_workspace_entry = l == A;
            s.run_cross_pass_mixer = true;
            order.push_back(s);
        }
    for (int64_t l = B; l < n_layers; ++l) order.push_back(base_step(l));
    // the anchor is the core's materialized input on pass 0, kept by the core's first owner
    if (A > 0 && owner_of(A - 1) == owner_of(A)) order[(size_t) A - 1].save_anchor_after = true;
    else order[(size_t) A].save_anchor_before = true;
    for (Step& s : order)
        if (s.layer == B - 1) s.save_mprev_after = true;   // every pass: the next pass's m_prev, and LoopCD on the last
    // coalesce consecutive steps of one owner
    for (const Step& s : order) {
        const int o = owner_of(s.layer);
        if (visits.empty() || visits.back().owner != o) {
            visits.emplace_back();
            visits.back().owner = o;
        }
        visits.back().steps.push_back(s);
    }
    const int last_core_owner = owner_of(B - 1);
    std::vector<bool> seen((size_t) S, false);
    for (size_t j = 0; j < visits.size(); ++j) {
        Visit& v = visits[j];
        v.embed = j == 0;
        v.head = j + 1 == visits.size();
        v.owner_first = !seen[(size_t) v.owner];
        seen[(size_t) v.owner] = true;
        const Step& first = v.steps.front();
        if (first.pass >= 1) {
            if (first.run_workspace_entry) v.mprev_in = 1;
            else if (v.owner != last_core_owner) {
                v.mprev_in = 2;
                visits[j - 1].mprev_out = true;
            }
        }
        for (const Step& s : v.steps) v.ple = v.ple || (s.layer == 1 && s.pass == 0);
        for (size_t i = 0; i < v.steps.size(); ++i) {
            Step& cur = v.steps[i];
            const bool next_needs_r = i + 1 < v.steps.size() &&
                                      (v.steps[i + 1].run_workspace_entry || v.steps[i + 1].run_cross_pass_mixer ||
                                       v.steps[i + 1].save_anchor_before);
            const bool exit = i + 1 == v.steps.size() && !v.head;
            cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                    cur.save_mprev_after || next_needs_r;
            cur.pending_before = i > 0 && !v.steps[i - 1].materialize_after;
        }
    }
    std::fill(seen.begin(), seen.end(), false);
    for (size_t j = visits.size(); j-- > 0;) {
        visits[j].owner_last = !seen[(size_t) visits[j].owner];
        seen[(size_t) visits[j].owner] = true;
    }
    return visits;
}

void workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok, void* stream) {
    const Adapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    Store& st = current_store();
    if (!st.ready) return;
    if (la.dual_coda) {
        if (R_out != anchor) {
            auto& q = queue_for(stream);
            q.memcpy(R_out, anchor, (size_t) n_tok * (size_t) la.hc_dim * sizeof(float));
            if (!stream) core::Runtime::get().finish(q);
        }
        return;
    }
    if (pass_idx < 0 || pass_idx >= (int) st.we.gs_eff.size()) return;
    auto& q = queue_for(stream);
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = st.we.rank_pad;
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
        entry_norm_kernel(q, a_ptr, s_ptr, st.we.norm_s_w, st.we.norm_a_w, st.we.gs_eff[(size_t) pass_idx],
                          st.cat_tmp, st.rms_tmp, o_ptr, n_embd, hc, nt, kRmsEps);
        // delta = gm_eff * ((cat([ns, na]) @ entry_a^T) @ entry_b^T), added into R_out
        loop_lora_proj_a_bf16(st.cat_tmp, 2 * (int64_t) hc_dim, st.we.entry_a_bf16, st.rank_tmp, nt, 2 * hc_dim, rank,
                              &q, st.x_bf16_tmp, false, nullptr, 1.0f, nullptr, 1.0f, st.rank_bf16_tmp);
        loop_lora_proj_b_add_bf16(st.rank_tmp, st.we.entry_b_bf16, o_ptr, hc_dim, nt, hc_dim, rank, &q,
                                  st.we.gm_eff[(size_t) pass_idx], st.rank_bf16_tmp, st.u_tmp);
    }
    if (!stream) core::Runtime::get().finish(q);   // in-order queue: the last submission covers the chain
}

void cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                      void* stream) {
    const Adapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    Store& st = current_store();
    if (!st.ready || pass_idx < 0 || core_step < 0 || core_step >= (int) st.mixers.size()) return;
    const MixerDev& mx = st.mixers[(size_t) core_step];
    if (pass_idx >= (int) mx.g_eff.size()) return;
    auto& q = queue_for(stream);
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = mx.rank_pad;
    if (la.dual_coda) {
        // R_out = x + sigmoid(gate) * mix_b(silu(mix_a(rms(m_prev - x) * (1 + norm))))
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
            const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
            float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
            if (o_ptr != x_ptr) q.memcpy(o_ptr, x_ptr, (size_t) nt * (size_t) hc_dim * sizeof(float));
            dual_mix_norm_kernel(q, x_ptr, mp_ptr, mx.norm_w, st.u_tmp, hc_dim, nt, kRmsEps);
            loop_lora_proj_a_bf16(st.u_tmp, hc_dim, mx.mix_a_bf16, st.rank_tmp, nt, hc_dim, rank, &q, st.x_bf16_tmp,
                                  /*apply_silu=*/true, nullptr, 1.0f, nullptr, 1.0f, st.rank_bf16_tmp);
            loop_lora_proj_b_add_bf16(st.rank_tmp, mx.mix_b_bf16, o_ptr, hc_dim, nt, hc_dim, rank, &q,
                                      mx.g_eff[(size_t) pass_idx], st.rank_bf16_tmp, st.u_tmp);
        }
        if (!stream) core::Runtime::get().finish(q);
        return;
    }
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
        mixer_norm_kernel(q, x_ptr, mp_ptr, mx.norm_w, mx.dk_eff[(size_t) pass_idx], st.u_tmp, o_ptr, n_embd, hc, nt,
                          kRmsEps);
        // delta = g_eff * ((u @ mix_a^T) @ mix_b^T), added into R_out
        loop_lora_proj_a_bf16(st.u_tmp, hc_dim, mx.mix_a_bf16, st.rank_tmp, nt, hc_dim, rank, &q, st.x_bf16_tmp,
                              false, nullptr, 1.0f, nullptr, 1.0f, st.rank_bf16_tmp);
        loop_lora_proj_b_add_bf16(st.rank_tmp, mx.mix_b_bf16, o_ptr, hc_dim, nt, hc_dim, rank, &q,
                                  mx.g_eff[(size_t) pass_idx], st.rank_bf16_tmp, st.u_tmp);
    }
    if (!stream) core::Runtime::get().finish(q);
}

void lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, Target target, int n_tok,
              void* stream) {
    const LoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    Store& st = current_store();
    auto& q = queue_for(stream);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        loop_lora_proj_a_bf16(x + (size_t) t0 * (size_t) x_ld, x_ld, lp->a_bf16, st.rank_tmp, nt, lp->in_dim, lp->rank,
                              &q, st.x_bf16_tmp, false, nullptr, 1.0f, lp->rank_scale, lp->scalar_scale,
                              st.rank_bf16_tmp);
        loop_lora_proj_b_add_bf16(st.rank_tmp, lp->b_bf16, y + (size_t) t0 * (size_t) y_ld, y_ld, nt, lp->out_dim,
                                  lp->rank, &q, nullptr, st.rank_bf16_tmp, nullptr);
    }
    if (!stream) core::Runtime::get().finish(q);
}

void lora_add_gated(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, Target target, int n_tok,
                    void* stream, const float* flag) {
    const LoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    const bool coda = layer >= g_pub.core_end;
    float cd = 1.0f;
    if (coda && flag != nullptr) {
        const size_t j = (size_t) (layer - g_pub.core_end);
        if (j < g_pub.coda_cd.size()) cd = g_pub.coda_cd[j];
    }
    const bool gate = coda && flag != nullptr && cd != 1.0f;
    Store& st = current_store();
    auto& q = queue_for(stream);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        loop_lora_proj_a_bf16(x + (size_t) t0 * (size_t) x_ld, x_ld, lp->a_bf16, st.rank_tmp, nt, lp->in_dim, lp->rank,
                              &q, st.x_bf16_tmp, false, gate ? (flag + t0) : nullptr, cd, lp->rank_scale,
                              lp->scalar_scale, st.rank_bf16_tmp);
        loop_lora_proj_b_add_bf16(st.rank_tmp, lp->b_bf16, y + (size_t) t0 * (size_t) y_ld, y_ld, nt, lp->out_dim,
                                  lp->rank, &q, nullptr, st.rank_bf16_tmp, nullptr);
    }
    if (!stream) core::Runtime::get().finish(q);
}

void lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer, Target target,
                  int n_tok, void* stream) {
    const LoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    Store& st = current_store();
    if (lp->in_dim > st.max_f16_in || !st.f16_tmp) return;
    auto& q = queue_for(stream);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        f16_to_f32_rows_kernel(q, x_f16 + (size_t) t0 * (size_t) x_ld, x_ld, st.f16_tmp, lp->in_dim, nt);
        loop_lora_proj_a_bf16(st.f16_tmp, lp->in_dim, lp->a_bf16, st.rank_tmp, nt, lp->in_dim, lp->rank, &q,
                              st.x_bf16_tmp, false, nullptr, 1.0f, lp->rank_scale, lp->scalar_scale, st.rank_bf16_tmp);
        loop_lora_proj_b_add_bf16(st.rank_tmp, lp->b_bf16, y + (size_t) t0 * (size_t) y_ld, y_ld, nt, lp->out_dim,
                                  lp->rank, &q, nullptr, st.rank_bf16_tmp, nullptr);
    }
    if (!stream) core::Runtime::get().finish(q);
}

void cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const Adapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega == 0.0f || n_tok <= 0) return;
    auto& q = queue_for(stream);
    const sycl::event ev = cd_hidden_kernel(q, m_cur, m_ref, R_out, omega, (int) la.n_embd, (int) la.hc, n_tok, kRmsEps);
    finish(stream, ev, "flash_loop::cd_hidden");
}

void cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok, int n_tok,
                       void* stream) {
    const Adapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega_per_tok == nullptr || n_tok <= 0) return;
    auto& q = queue_for(stream);
    const sycl::event ev = cd_hidden_per_tok_kernel(q, m_cur, m_ref, R_out, omega_per_tok, (int) la.n_embd,
                                                    (int) la.hc, n_tok, kRmsEps);
    finish(stream, ev, "flash_loop::cd_hidden_per_tok");
}

}  // namespace strata::kernels::flash_loop
