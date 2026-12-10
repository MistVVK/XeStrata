// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/vision.cpp - see include/strata/core/vision.hpp.
//
// Qwen3-VL's ViT as stable-diffusion.cpp runs it for Qwen-Image-2.1's edits (the same ViT the chat models' mmproj
// files carry, without DeepStack there): 16 x 16 patches (the two temporal
// kernels of the conv3d summed: an image is its own second frame) in the order of the 2 x 2 merge (merged row, merged
// column, row in the block, column in it), the learned 48 x 48 position embeddings resized bilinearly (corners
// aligned), 2D rotary embeddings (half the pairs by row, half by column), blocks of LayerNorm, attention over every
// patch and a GELU (tanh) MLP; after the DeepStack layers a merger of 4 patches (LayerNorm over the 4, GELU (erf) MLP),
// and at the end the final LayerNorm per patch and the same merger.
//
// On the CPU (open_cpu) the same steps run in FP32 rows, every product's weight packed as int8 when the file is read
// and the products W8A8 (the weights int8, a scale per kCpuI8Block inputs of an output; the activations quantized a row
// at a time: i8_linear); with XESTRATA_VISION_CPU_I8=0 the weights are packed in BF16 instead and the products are
// bf16_linear (kernels/cpu/cpu_ops.hpp), the attention's two products the same way (kernels/cpu/vision_cpu.hpp), the
// closer form.

#include "strata/core/vision.hpp"
#include "strata/core/vision_loan.hpp"
#include "strata/image/qi_gguf.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/rad_reader.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/artifact/yskn.hpp"
#include "strata/core/gpu.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/image_attn.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace strata::core {

namespace gpu = strata::gpu;
namespace image = strata::image;   // the rows and the attention it shares with the image engine

namespace {

constexpr int kTypeF16 = 1, kTypeF32 = 0, kTypeBF16 = 30, kTypeQ8_0 = 8;

// The inputs one int8 scale covers in the opt-in int8 products, the weights' and the activations' alike.
constexpr int kCpuI8Block = 32;

// A weight's element i as FP32.  The chat models' mmproj files hold BF16 and an F32 patch embedding; Qwen-Image's hold
// F16 (2026-11-12, the files XeStrata downloads); a user's own may be Q8_0 (llama-quantize's, which the documents
// describe: blocks of 32 int8 values after an FP16 scale).  The GPU's products take FP16 weights and the CPU's BF16,
// so every type is converted once, here.
float weight_at(const void* data, int type, size_t i) {
    switch (type) {
        case kTypeF16: return kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(data)[i]);
        case kTypeF32: return reinterpret_cast<const float*>(data)[i];
        case kTypeBF16: return kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(data)[i]);
        case kTypeQ8_0: {
            const auto* block = reinterpret_cast<const uint8_t*>(data) + (i / 32) * 34;
            uint16_t d;
            std::memcpy(&d, block, 2);
            return kernels::f32_from_f16(d) * (float) reinterpret_cast<const int8_t*>(block + 2)[i % 32];
        }
        default: throw std::runtime_error("vision: a weight of type " + std::to_string(type));
    }
}

bool weight_type_ok(int type) {
    return type == kTypeF16 || type == kTypeF32 || type == kTypeBF16 || type == kTypeQ8_0;
}

void put(void* d, const void* h, size_t bytes) {
    if (!gpu::copy(d, h, bytes))
        throw std::runtime_error(std::string("vision: copy: ") + gpu::last_error());
}

bool is_strata_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint8_t magic[6]{};
    const size_t n = std::fread(magic, 1, 6, f);
    std::fclose(f);
    static constexpr uint8_t kMagic[6] = {'S', 'T', 'R', 'A', 'T', 'A'};
    return n == 6 && std::memcmp(magic, kMagic, 6) == 0;
}

bool is_yskn_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint8_t magic[4]{};
    const size_t n = std::fread(magic, 1, 4, f);
    std::fclose(f);
    static constexpr uint8_t kMagic[4] = {'Y', 'S', 'K', 'N'};
    return n == 4 && std::memcmp(magic, kMagic, 4) == 0;
}

uint64_t type_bytes(int type) { return type == kTypeF32 ? 4 : 2; }

uint64_t elements(const std::vector<int64_t>& shape) {
    uint64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) throw std::runtime_error("vision: a negative tensor dimension");
        n *= (uint64_t) d;
    }
    return n;
}

// Minimal reader for .strata vision shard manifest JSON ("vision_config" numbers + "tensors" entries).
struct StrataVitTensor {
    int type = kTypeBF16;
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;
};

struct JsonCursor {
    const std::string& s;
    size_t p = 0;
    void ws() { while (p < s.size() && std::isspace((unsigned char) s[p])) ++p; }
    bool eat(char c) { ws(); if (p < s.size() && s[p] == c) { ++p; return true; } return false; }
    std::string str() {
        ws();
        if (p >= s.size() || s[p] != '"') throw std::runtime_error("vision: expected JSON string");
        ++p;
        std::string out;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) ++p;
            out.push_back(s[p++]);
        }
        if (p >= s.size()) throw std::runtime_error("vision: unterminated JSON string");
        ++p;
        return out;
    }
    double num() {
        ws();
        char* end = nullptr;
        const double v = std::strtod(s.c_str() + p, &end);
        if (end == s.c_str() + p) throw std::runtime_error("vision: expected JSON number");
        p = (size_t) (end - s.c_str());
        return v;
    }
    void skip() {
        ws();
        if (p >= s.size()) return;
        const char c = s[p];
        if (c == '"') { (void) str(); return; }
        if (c == '{') {
            ++p;
            if (eat('}')) return;
            do { (void) str(); eat(':'); skip(); } while (eat(','));
            eat('}');
            return;
        }
        if (c == '[') {
            ++p;
            if (eat(']')) return;
            do { skip(); } while (eat(','));
            eat(']');
            return;
        }
        while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' && !std::isspace((unsigned char) s[p])) ++p;
    }
};

}  // namespace

Vision::Vision() = default;

Vision::~Vision() {
    if (staged_) detach();
    drop_scratch();
    for (void* p : allocs_) gpu::free(p);
}

const uint16_t* Vision::upload_f16_dev(const uint16_t* src, int64_t count) {
    const size_t bytes = (size_t) count * sizeof(uint16_t);
    if (staged_) {
        constexpr size_t kChunkMax = 32ull << 20;
        auto round256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        if (staged_chunks_.empty() ||
            (!staged_chunks_.back().empty() && round256(staged_chunks_.back().size()) + bytes > kChunkMax)) {
            staged_chunks_.emplace_back();
        }
        auto& chunk = staged_chunks_.back();
        const size_t off = round256(chunk.size());
        chunk.resize(off + bytes, 0);
        if (bytes > 0) std::memcpy(chunk.data() + off, src, bytes);
        staged_refs_.push_back({staged_chunks_.size() - 1, (uint64_t) off});
        return reinterpret_cast<const uint16_t*>((uintptr_t) staged_refs_.size());
    }
    uint16_t* d = image::alloc<uint16_t>(allocs_, count, "vision");
    put(d, src, bytes);
    return d;
}

const float* Vision::upload_f32_dev(const float* src, int64_t count) {
    const size_t bytes = (size_t) count * sizeof(float);
    if (staged_) {
        constexpr size_t kChunkMax = 32ull << 20;
        auto round256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        if (staged_chunks_.empty() ||
            (!staged_chunks_.back().empty() && round256(staged_chunks_.back().size()) + bytes > kChunkMax)) {
            staged_chunks_.emplace_back();
        }
        auto& chunk = staged_chunks_.back();
        const size_t off = round256(chunk.size());
        chunk.resize(off + bytes, 0);
        if (bytes > 0) std::memcpy(chunk.data() + off, src, bytes);
        staged_refs_.push_back({staged_chunks_.size() - 1, (uint64_t) off});
        return reinterpret_cast<const float*>((uintptr_t) staged_refs_.size());
    }
    float* d = image::alloc<float>(allocs_, count, "vision");
    put(d, src, bytes);
    return d;
}

Vision::W Vision::linear(const std::string& name) {
    const TensorInfo* t = image::find_checked(*g_, name + ".weight");
    if (t == nullptr || t->shape.size() != 2) throw std::runtime_error("vision: no " + name);
    W w;
    w.k = (int64_t) t->shape[0];
    w.n = (int64_t) t->shape[1];
    const TensorInfo* b = image::find_checked(*g_, name + ".bias");
    if (b != nullptr && ((int) b->type != kTypeF32 || (int64_t) b->elements() != w.n))   // #29: read as w.n floats
        throw std::runtime_error("vision: " + name + ".bias does not match its weight");
    const int type = (int) t->type;
    if (pool_) {
        if (!weight_type_ok(type))
            throw std::runtime_error("vision: " + name + ": type " + std::to_string(t->type));
        const void* data = g_->tensor_data(*t);
        const int64_t k = w.k;
        auto row = [&](int o, float* dst) {
            for (int64_t i = 0; i < k; ++i) dst[i] = weight_at(data, type, (size_t) (o * k + i));
            return true;
        };
        const bool ok = i8_ ? kernels::cpu::i8_pack_rows(*pool_, (int) w.k, (int) w.n, kCpuI8Block,
                                                         kernels::cpu::i8_gemm_weight_levels(isa_), row, w.q8)
                            : kernels::cpu::bf16_pack_rows(*pool_, (int) w.k, (int) w.n, row, w.b16);
        if (!ok) throw std::runtime_error("vision: " + name + ": cannot pack it");
        w.b = b != nullptr ? reinterpret_cast<const float*>(g_->tensor_data(*b)) : nullptr;
        weight_bytes_ += w.b16.bytes() + w.q8.bytes() + (b ? (uint64_t) w.n * 4 : 0);
        return w;
    }
    weight_bytes_ += (uint64_t) (w.n * w.k) * 2 + (b ? (uint64_t) w.n * 4 : 0);
    if (dry_) return w;
    if (!weight_type_ok(type))
        throw std::runtime_error("vision: " + name + ": type " + std::to_string(t->type));
    std::vector<uint16_t> h((size_t) (w.n * w.k));
    if (type == kTypeF16) {
        std::memcpy(h.data(), g_->tensor_data(*t), h.size() * 2);
    } else {
        for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(weight_at(g_->tensor_data(*t), type, i));
    }
    w.w = upload_f16_dev(h.data(), (int64_t) h.size());
    if (b != nullptr) {
        w.b = upload_f32_dev(reinterpret_cast<const float*>(g_->tensor_data(*b)), w.n);
    }
    return w;
}

const float* Vision::upload_f32(const float* src, int64_t count) {
    weight_bytes_ += (uint64_t) count * 4;
    if (pool_) {
        owned_f32_.emplace_back(src, src + count);
        return owned_f32_.back().data();
    }
    if (dry_) return nullptr;
    return upload_f32_dev(src, count);
}

Vision::W Vision::linear_from_f32(int64_t n, int64_t k, const float* w_f32, const float* b_f32) {
    W w;
    w.n = n;
    w.k = k;
    if (pool_) {
        auto row = [&](int o, float* dst) {
            std::memcpy(dst, w_f32 + (size_t) o * (size_t) k, (size_t) k * sizeof(float));
            return true;
        };
        const bool ok = i8_ ? kernels::cpu::i8_pack_rows(*pool_, (int) k, (int) n, kCpuI8Block,
                                                         kernels::cpu::i8_gemm_weight_levels(isa_), row, w.q8)
                            : kernels::cpu::bf16_pack_rows(*pool_, (int) k, (int) n, row, w.b16);
        if (!ok) throw std::runtime_error("vision: cannot pack linear weight");
        weight_bytes_ += w.b16.bytes() + w.q8.bytes();
        if (b_f32 != nullptr) w.b = upload_f32(b_f32, n);
        return w;
    }
    weight_bytes_ += (uint64_t) (n * k) * 2;
    if (!dry_) {
        std::vector<uint16_t> h((size_t) (n * k));
        for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(w_f32[i]);
        w.w = upload_f16_dev(h.data(), (int64_t) h.size());
    }
    if (b_f32 != nullptr) w.b = upload_f32(b_f32, n);
    return w;
}

Vision::W Vision::linear_concat3(const std::string& a, const std::string& b, const std::string& c) {
    const std::string names[3] = {a, b, c};
    int64_t k = 0, total_n = 0;
    bool has_bias = false;
    const TensorInfo* ts[3]{};
    const TensorInfo* bs[3]{};
    for (int i = 0; i < 3; ++i) {
        ts[i] = image::find_checked(*g_, names[i] + ".weight");
        if (ts[i] == nullptr || ts[i]->shape.size() != 2 || !weight_type_ok((int) ts[i]->type))
            throw std::runtime_error("vision: no " + names[i]);
        if (i == 0) k = (int64_t) ts[i]->shape[0];
        else if ((int64_t) ts[i]->shape[0] != k) throw std::runtime_error("vision: QKV width mismatch");
        total_n += (int64_t) ts[i]->shape[1];
        bs[i] = image::find_checked(*g_, names[i] + ".bias");
        if (bs[i] != nullptr) {
            if ((int) bs[i]->type != kTypeF32 || (int64_t) bs[i]->elements() != (int64_t) ts[i]->shape[1])
                throw std::runtime_error("vision: " + names[i] + ".bias mismatch");
            has_bias = true;
        }
    }
    std::vector<float> wf((size_t) (total_n * k));
    std::vector<float> bf(has_bias ? (size_t) total_n : 0, 0.f);
    int64_t row_off = 0;
    for (int i = 0; i < 3; ++i) {
        const int64_t ni = (int64_t) ts[i]->shape[1];
        const void* data = g_->tensor_data(*ts[i]);
        const int type = (int) ts[i]->type;
        for (int64_t e = 0; e < ni * k; ++e) wf[(size_t) (row_off * k + e)] = weight_at(data, type, (size_t) e);
        if (bs[i] != nullptr) std::memcpy(bf.data() + row_off, g_->tensor_data(*bs[i]), (size_t) ni * 4);
        row_off += ni;
    }
    return linear_from_f32(total_n, k, wf.data(), has_bias ? bf.data() : nullptr);
}

Vision::Norm Vision::norm(const std::string& name) {
    Norm n;
    for (const char* part : {".weight", ".bias"}) {
        const TensorInfo* t = image::find_checked(*g_, name + part);
        if (t == nullptr || (int) t->type != kTypeF32) throw std::runtime_error("vision: no " + name);
        const auto c = (int64_t) t->elements();
        weight_bytes_ += (uint64_t) c * 4;
        if (pool_) {
            (part[1] == 'w' ? n.w : n.b) = reinterpret_cast<const float*>(g_->tensor_data(*t));
            continue;
        }
        if (dry_) continue;
        (part[1] == 'w' ? n.w : n.b) = upload_f32_dev(reinterpret_cast<const float*>(g_->tensor_data(*t)), c);
    }
    return n;
}

void Vision::collect_staged_bindings() {
    staged_bindings_.clear();
    auto bind16 = [&](const uint16_t*& p) {
        if (p == nullptr) return;
        const size_t idx = (size_t) (reinterpret_cast<uintptr_t>(p) - 1u);
        staged_bindings_.push_back({&p, nullptr, staged_refs_[idx].chunk, staged_refs_[idx].off});
        p = nullptr;
    };
    auto bind32 = [&](const float*& p) {
        if (p == nullptr) return;
        const size_t idx = (size_t) (reinterpret_cast<uintptr_t>(p) - 1u);
        staged_bindings_.push_back({nullptr, &p, staged_refs_[idx].chunk, staged_refs_[idx].off});
        p = nullptr;
    };
    auto bind_norm = [&](Norm& n) { bind32(n.w); bind32(n.b); };
    auto bind_w = [&](W& w) { bind16(w.w); bind32(w.b); };
    auto bind_merger = [&](Merger& m) { bind_norm(m.norm); bind_w(m.fc1); bind_w(m.fc2); };
    bind16(patch_w_);
    bind32(patch_b_);
    bind_norm(pre_ln_);
    for (Layer& l : layers_) {
        bind_norm(l.ln1);
        bind_norm(l.ln2);
        bind_w(l.qkv);
        bind_w(l.o);
        bind_w(l.up);
        bind_w(l.down);
        bind32(l.ls1);
        bind32(l.ls2);
    }
    bind_merger(final_);
    for (Merger& m : deepstack_) bind_merger(m);
}

bool Vision::open_staged(const std::string& path, std::string& err) {
    s_ = nullptr;
    dry_ = false;
    staged_ = true;
    attached_ = false;
    staged_chunks_.clear();
    staged_refs_.clear();
    staged_bindings_.clear();
    if (!read(path, err)) {
        staged_ = false;
        staged_chunks_.clear();
        staged_refs_.clear();
        return false;
    }
    collect_staged_bindings();
    g_.reset();
    return true;
}

bool Vision::open(const std::string& path, void* stream, std::string& err, bool dry) {
    s_ = stream;
    dry_ = dry;
    if (!read(path, err)) return false;
    if (dry_) return true;
    return gemm_.init(s_, 16, err);
}

bool Vision::open_cpu(const std::string& path, int threads, std::string& err) {
    if (!kernels::cpu::cpu_avx2_ok()) {
        err = "the CPU vision encoder needs AVX2";
        return false;
    }
    pool_ = std::make_unique<kernels::cpu::ExpertPool>(std::max(1, threads), true, true, 0, 0, true);
    const std::vector<int> cores = kernels::cpu::physical_cores(false);
    if (pool_->workers() > 0 && !cores.empty()) host_cpu_ = cores[0];
    const char* e = strata::env_get("VISION_CPU_I8");
    i8_ = e == nullptr || std::strcmp(e, "0") != 0;   // the default: the int8 products; =0 the BF16 ones
    isa_ = kernels::cpu::i8_gemm_isa();
    return read(path, err);
}

// Inkling-2-Mini's ViT shape (its vision_config), before a file's own values replace it.
int64_t Vision::inkling_defaults() {
    C_ = 1024;
    heads_ = 16;
    ffn_ = 4096;
    patch_ = 20;
    merge_ = 2;
    out_dim_ = 2304;
    grid_ = 32;
    eps_ = 1e-5f;
    return 23;
}

// Reads an Inkling-2-Mini .strata vision shard (Section 0 JSON manifest + Section 1 BF16/F16/F32 weights) into the
// same Vision structs used for GGUF mmproj files.
bool Vision::read_strata(const std::string& path, std::string& err) {
    try {
        artifact::StrataFileReader rd;
        if (!rd.open(path, err)) return false;
        if (!rd.is_vision_shard()) {
            err = "vision: " + path + " is not a vision shard";
            return false;
        }
        int64_t layers = inkling_defaults();
        std::unordered_map<std::string, StrataVitTensor> tensors;
        JsonCursor jc{rd.manifest_json()};
        if (!jc.eat('{')) throw std::runtime_error("vision: invalid shard manifest JSON");
        if (!jc.eat('}')) {
            do {
                const std::string key = jc.str();
                jc.eat(':');
                if (key == "vision_config" && jc.eat('{')) {
                    if (!jc.eat('}')) {
                        do {
                            const std::string ck = jc.str();
                            jc.eat(':');
                            if (ck == "hidden_size") C_ = (int64_t) jc.num();
                            else if (ck == "num_hidden_layers") layers = (int64_t) jc.num();
                            else if (ck == "num_attention_heads") heads_ = (int64_t) jc.num();
                            else if (ck == "native_patch_size" || ck == "patch_size") patch_ = (int64_t) jc.num();
                            else if (ck == "adapter_merge_size" || ck == "spatial_merge_size") merge_ = (int64_t) jc.num();
                            else if (ck == "posemb_grid_size") grid_ = (int64_t) jc.num();
                            else if (ck == "text_hidden_size") out_dim_ = (int64_t) jc.num();
                            else if (ck == "layer_norm_eps") eps_ = (float) jc.num();
                            else if (ck == "mlp_ratio") ffn_ = (int64_t) std::llround((double) C_ * jc.num());
                            else jc.skip();
                        } while (jc.eat(','));
                        jc.eat('}');
                    }
                } else if (key == "tensors" && jc.eat('[')) {
                    if (!jc.eat(']')) {
                        do {
                            if (!jc.eat('{')) throw std::runtime_error("vision: bad tensor entry");
                            std::string tname;
                            StrataVitTensor vt;
                            if (!jc.eat('}')) {
                                do {
                                    const std::string tk = jc.str();
                                    jc.eat(':');
                                    if (tk == "name") tname = jc.str();
                                    else if (tk == "dtype") {
                                        const std::string dt = jc.str();
                                        if (dt == "bf16" || dt == "BF16") vt.type = kTypeBF16;
                                        else if (dt == "f16" || dt == "F16" || dt == "fp16") vt.type = kTypeF16;
                                        else if (dt == "f32" || dt == "F32" || dt == "fp32") vt.type = kTypeF32;
                                        else throw std::runtime_error("vision: unsupported shard dtype " + dt);
                                    } else if (tk == "shape" && jc.eat('[')) {
                                        if (!jc.eat(']')) {
                                            do { vt.shape.push_back((int64_t) jc.num()); } while (jc.eat(','));
                                            jc.eat(']');
                                        }
                                    } else if (tk == "offset") vt.off = (uint64_t) jc.num();
                                    else if (tk == "bytes") vt.bytes = (uint64_t) jc.num();
                                    else jc.skip();
                                } while (jc.eat(','));
                                jc.eat('}');
                            }
                            if (!tname.empty()) tensors[tname] = std::move(vt);
                        } while (jc.eat(','));
                        jc.eat(']');
                    }
                } else {
                    jc.skip();
                }
            } while (jc.eat(','));
            jc.eat('}');
        }
        std::vector<uint8_t> s1;
        if (!rd.read_section(1, s1, err)) return false;
        std::unordered_map<std::string, VitTensor> view;
        for (auto& [name, vt] : tensors) {
            if (vt.off + vt.bytes > s1.size()) throw std::runtime_error("vision: shard tensor out of range: " + name);
            if (vt.bytes < elements(vt.shape) * type_bytes(vt.type))
                throw std::runtime_error("vision: shard tensor shorter than its shape: " + name);
            view[name] = {vt.type, std::move(vt.shape), s1.data() + vt.off};
        }
        build_inkling_vit(view, layers, path);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Reads YASAKANI's Inkling-2-Mini vision container (.yskn version 2 whose header says inkling2_vision): the published
// BF16 model.visual.* tensors as they are, the same names and layout as the .strata shard's (the patch embedding
// [C][patch * patch * 3] in (row, column, channel) order), read in place from the mapped file.
bool Vision::read_yskn(const std::string& path, std::string& err) {
    try {
        const yskn::Container c(path);
        if (!c.is_v2() || c.kind() != yskn::ModelKind::Inkling2Vision) {
            err = "vision: " + path + " is a .yskn container of kind " + yskn::model_kind_name(c.kind()) +
                  ", not an Inkling-2 vision tower";
            return false;
        }
        int64_t layers = inkling_defaults();
        const yskn::V2ModelDesc& m = c.v2_model();
        if (m.has_vision_config) {
            const yskn::V2VisionConfig& vc = m.vision_config;
            if (vc.hidden_size > 0) C_ = vc.hidden_size;
            if (vc.num_hidden_layers > 0) layers = vc.num_hidden_layers;
            if (vc.num_attention_heads > 0) heads_ = vc.num_attention_heads;
            if (vc.native_patch_size > 0) patch_ = vc.native_patch_size;
            if (vc.adapter_merge_size > 0) merge_ = vc.adapter_merge_size;
            if (vc.posemb_grid_size > 0) grid_ = vc.posemb_grid_size;
            if (vc.layer_norm_eps > 0.f) eps_ = vc.layer_norm_eps;
            if (vc.mlp_ratio > 0.f) ffn_ = (int64_t) std::llround((double) C_ * (double) vc.mlp_ratio);
            if (vc.text_hidden_size > 0) out_dim_ = vc.text_hidden_size;
        }
        if (m.header_text_hidden_size > 0) out_dim_ = m.header_text_hidden_size;
        std::unordered_map<std::string, VitTensor> view;
        for (const yskn::V2TensorDesc& t : c.v2_tensors()) {
            int type = -1;
            if (t.encoding == yskn::V2Encoding::Bf16) type = kTypeBF16;
            else if (t.encoding == yskn::V2Encoding::F32) type = kTypeF32;
            else
                throw std::runtime_error("vision: " + t.name + " is " + yskn::v2_encoding_name(t.encoding) +
                                         " (the vision tower takes bf16 or f32)");
            const yskn::V2PartDesc* p = t.find_part("data");
            if (p == nullptr || p->nbytes < elements(t.shape) * type_bytes(type))
                throw std::runtime_error("vision: " + t.name + " has no data part of its shape");
            view[t.name] = {type, t.shape, c.part_data(*p)};
        }
        build_inkling_vit(view, layers, path);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Inkling-2-Mini's ViT from its 422 model.visual.* tensors (a .strata shard's or a .yskn container's): class token,
// interleaved 2D RoPE, GELU (erf) MLP, LayerScale, position embeddings resized without aligned corners, and the 2 x 2
// merge's projector (proj_in, proj_out) without a norm.
void Vision::build_inkling_vit(const std::unordered_map<std::string, VitTensor>& tensors, int64_t layers,
                               const std::string& path) {
    if (C_ <= 0 || heads_ <= 0 || patch_ <= 0) throw std::runtime_error("vision: bad shape in " + path);
    hd_ = C_ / heads_;
    if (hd_ > 128 || hd_ % 4 != 0) throw std::runtime_error("vision: head size " + std::to_string(hd_));
    has_cls_ = true;
    neox_rope_ = false;
    gelu_erf_mlp_ = true;
    align_corners_ = false;

    auto find = [&](const std::string& name) -> const VitTensor& {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("vision: missing tensor " + name + " in " + path);
        return it->second;
    };
    auto get_f32 = [&](const std::string& name) -> std::vector<float> {
        const VitTensor& vt = find(name);
        std::vector<float> out((size_t) elements(vt.shape));
        for (size_t i = 0; i < out.size(); ++i) out[i] = weight_at(vt.data, vt.type, i);
        return out;
    };
    auto s_norm = [&](const std::string& pfx) -> Norm {
        const std::vector<float> w = get_f32(pfx + ".weight");
        const std::vector<float> b = get_f32(pfx + ".bias");
        if ((int64_t) w.size() != C_ || (int64_t) b.size() != C_)
            throw std::runtime_error("vision: " + pfx + " norm size mismatch");
        return {upload_f32(w.data(), (int64_t) w.size()), upload_f32(b.data(), (int64_t) b.size())};
    };
    auto s_lin = [&](const std::string& pfx, bool has_b) -> W {
        const VitTensor& vt = find(pfx + ".weight");
        if (vt.shape.size() != 2) throw std::runtime_error("vision: bad linear " + pfx);
        const int64_t n = vt.shape[0], k = vt.shape[1];
        const std::vector<float> w = get_f32(pfx + ".weight");
        std::vector<float> b;
        if (has_b) {
            b = get_f32(pfx + ".bias");
            if ((int64_t) b.size() != n) throw std::runtime_error("vision: " + pfx + ".bias size mismatch");
        }
        return linear_from_f32(n, k, w.data(), has_b ? b.data() : nullptr);
    };

    // The patch embedding is HWC [C, patch, patch, 3]; transpose to CHW [C, 3, patch, patch] for layout()
    const int64_t pk = 3 * patch_ * patch_;
    const std::vector<float> pw_hwc = get_f32("model.visual.backbone.embeddings.patch_embedding.weight");
    if ((int64_t) pw_hwc.size() != C_ * pk) throw std::runtime_error("vision: patch_embedding size mismatch");
    std::vector<float> pw_chw((size_t) (C_ * pk));
    for (int64_t oc = 0; oc < C_; ++oc)
        for (int64_t ky = 0; ky < patch_; ++ky)
            for (int64_t kx = 0; kx < patch_; ++kx)
                for (int64_t c = 0; c < 3; ++c)
                    pw_chw[(size_t) (oc * pk + (c * patch_ + ky) * patch_ + kx)] =
                        pw_hwc[(size_t) (oc * pk + (ky * patch_ + kx) * 3 + c)];
    if (pool_) {
        patch16_ = linear_from_f32(C_, pk, pw_chw.data(), nullptr);
    } else {
        weight_bytes_ += (uint64_t) (C_ * pk) * 2;
        if (!dry_) {
            std::vector<uint16_t> h((size_t) (C_ * pk));
            for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(pw_chw[i]);
            patch_w_ = upload_f16_dev(h.data(), (int64_t) h.size());
        }
    }
    const std::vector<float> ce = get_f32("model.visual.backbone.embeddings.class_embedding");
    const std::vector<float> cp = get_f32("model.visual.backbone.embeddings.cls_position_embedding");
    if ((int64_t) ce.size() != C_ || (int64_t) cp.size() != C_)
        throw std::runtime_error("vision: class_embedding / cls_position_embedding size mismatch");
    cls_emb_.resize((size_t) C_);
    for (int64_t i = 0; i < C_; ++i) cls_emb_[(size_t) i] = ce[(size_t) i] + cp[(size_t) i];
    pos_ = get_f32("model.visual.backbone.embeddings.position_embedding");
    if ((int64_t) pos_.size() < grid_ * grid_ * C_) throw std::runtime_error("vision: position_embedding short");
    pre_ln_ = s_norm("model.visual.backbone.ln_pre");

    for (int64_t i = 0; i < layers; ++i) {
        const std::string p = "model.visual.backbone.layers." + std::to_string(i);
        Layer l;
        l.ln1 = s_norm(p + ".ln_1");
        l.ln2 = s_norm(p + ".ln_2");
        std::vector<float> qkvw((size_t) (3 * C_ * C_));
        std::vector<float> qkvb((size_t) (3 * C_));
        int64_t part = 0;
        for (const char* proj : {".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj"}) {
            const std::vector<float> w = get_f32(p + proj + ".weight");
            const std::vector<float> b = get_f32(p + proj + ".bias");
            if ((int64_t) w.size() != C_ * C_ || (int64_t) b.size() != C_)
                throw std::runtime_error("vision: " + p + proj + " size mismatch");
            std::memcpy(qkvw.data() + part * C_ * C_, w.data(), w.size() * 4);
            std::memcpy(qkvb.data() + part * C_, b.data(), b.size() * 4);
            ++part;
        }
        l.qkv = linear_from_f32(3 * C_, C_, qkvw.data(), qkvb.data());
        l.o = s_lin(p + ".self_attn.out_proj", true);
        l.up = s_lin(p + ".mlp.c_fc", true);
        l.down = s_lin(p + ".mlp.c_proj", true);
        const std::vector<float> g1 = get_f32(p + ".ls_1.gamma");
        const std::vector<float> g2 = get_f32(p + ".ls_2.gamma");
        if ((int64_t) g1.size() != C_ || (int64_t) g2.size() != C_)
            throw std::runtime_error("vision: " + p + " LayerScale size mismatch");
        l.ls1 = upload_f32(g1.data(), C_);
        l.ls2 = upload_f32(g2.data(), C_);
        layers_.push_back(l);
    }
    final_ = {Norm{}, s_lin("model.visual.proj_in", false), s_lin("model.visual.proj_out", false)};
    if (final_.fc1.k != C_ * merge_ * merge_) throw std::runtime_error("vision: the merger's input size");
    if (final_.fc2.n != out_dim_) throw std::runtime_error("vision: the merger's output size");
}

// Reads the embedded ViT weights (`v.*`) and `vision_config.*` metadata from a .rad v2 container.
bool Vision::read_rad(const std::string& path, std::string& err) {
    try {
        rad::RadReader r;
        if (!r.open(path, err)) return false;
        if (r.find("v.patch.weight") == nullptr) {
            err = "vision: " + path + " has no embedded vision tower (v.patch.weight)";
            return false;
        }
        // Inkling-2-Mini's CLIP-style tower (class token, LayerScale, fused qkv, proj_in/proj_out): place its v.*
        // tensors under the model.visual.* names build_inkling_vit reads, splitting the fused qkv into q/k/v.
        if (r.find("v.cls.weight") != nullptr) {
            int64_t layers = inkling_defaults();
            auto gi = [&](const char* k, int64_t def) -> int64_t {
                int64_t v = 0;
                return (r.get_i(k, v) && v > 0) ? v : def;
            };
            C_ = gi("vision_config.hidden_size", C_);
            heads_ = gi("vision_config.num_attention_heads", heads_);
            patch_ = gi("vision_config.native_patch_size", patch_);
            merge_ = gi("vision_config.adapter_merge_size", merge_);
            grid_ = gi("vision_config.posemb_grid_size", grid_);
            out_dim_ = gi("vision_config.text_hidden_size", out_dim_);
            layers = gi("vision_config.num_hidden_layers", layers);
            ffn_ = C_ * gi("vision_config.mlp_ratio", 4);
            double eps_d = eps_;
            if (r.get_f("vision_config.layer_norm_eps", eps_d) && eps_d > 0.0) eps_ = (float) eps_d;
            if (C_ % heads_ != 0 || C_ / heads_ % 4 != 0 || C_ / heads_ > 128)
                throw std::runtime_error("vision: unsupported .rad attention shape");
            const int64_t hd = C_ / heads_;
            std::unordered_map<std::string, VitTensor> view;
            std::vector<std::vector<uint8_t>> keep;   // Q/K rows reordered for the shared encoder
            auto codes = [&](const std::string& name, int& type, std::vector<int64_t>& shape) -> const void* {
                const auto* e = r.find(name);
                if (e == nullptr) throw std::runtime_error("vision: missing .rad tensor " + name);
                const rad::RadEncPlane* ep = nullptr;
                const rad::RadFilePlane* plane = nullptr;
                const uint8_t* p = r.find_plane(*e, "codes", &plane, &ep);
                if (p == nullptr || ep == nullptr) throw std::runtime_error("vision: no codes for " + name);
                if (ep->dtype == rad::kRadBf16) type = kTypeBF16;
                else if (ep->dtype == rad::kRadF32) type = kTypeF32;
                else throw std::runtime_error("vision: unsupported .rad vision dtype for " + name);
                shape.assign(e->shape, e->shape + e->rank);
                if (elements(shape) > plane->bytes / type_bytes(type))
                    throw std::runtime_error("vision: truncated .rad tensor " + name);
                return p;
            };
            auto add = [&](const std::string& vis, const std::string& rad_name) {
                VitTensor vt;
                vt.data = codes(rad_name, vt.type, vt.shape);
                view[vis] = std::move(vt);
            };
            auto split_qkv = [&](const std::string& name, const std::string& pfx, bool weight) {
                int type = 0;
                std::vector<int64_t> shape;
                const uint8_t* data = static_cast<const uint8_t*>(codes(name, type, shape));
                const std::vector<int64_t> expected = weight ? std::vector<int64_t>{3 * C_, C_}
                                                               : std::vector<int64_t>{3 * C_};
                if (shape != expected) throw std::runtime_error("vision: bad fused QKV shape for " + name);
                const size_t row_bytes = (size_t) (weight ? C_ : 1) * type_bytes(type);
                const size_t part_bytes = (size_t) C_ * row_bytes;
                const char* pn[3] = {"q_proj", "k_proj", "v_proj"};
                for (int j = 0; j < 3; ++j) {
                    const uint8_t* part = data + (size_t) j * part_bytes;
                    if (j < 2) {
                        // .rad folds split-half RoPE into Q/K. Restore adjacent pairs for build_inkling_vit.
                        auto& buf = keep.emplace_back(part_bytes);
                        for (int64_t row = 0; row < C_; ++row) {
                            const int64_t lane = row % hd;
                            const int64_t src = row - lane + lane / 2 + (lane % 2) * (hd / 2);
                            std::memcpy(buf.data() + (size_t) row * row_bytes, part + (size_t) src * row_bytes,
                                        row_bytes);
                        }
                        part = buf.data();
                    }
                    view[pfx + pn[j] + (weight ? ".weight" : ".bias")] =
                        {type, weight ? std::vector<int64_t>{C_, C_} : std::vector<int64_t>{C_}, part};
                }
            };
            const std::string eb = "model.visual.backbone.embeddings.";
            add(eb + "patch_embedding.weight", "v.patch.weight");
            add(eb + "class_embedding", "v.cls.weight");
            add(eb + "cls_position_embedding", "v.cls_pos.weight");
            add(eb + "position_embedding", "v.pos.weight");
            add("model.visual.backbone.ln_pre.weight", "v.ln_pre.weight");
            add("model.visual.backbone.ln_pre.bias", "v.ln_pre.bias");
            for (int64_t i = 0; i < layers; ++i) {
                const std::string vp = "v.blk." + std::to_string(i) + ".";
                const std::string lp = "model.visual.backbone.layers." + std::to_string(i);
                add(lp + ".ln_1.weight", vp + "ln_1.weight");
                add(lp + ".ln_1.bias", vp + "ln_1.bias");
                add(lp + ".ln_2.weight", vp + "ln_2.weight");
                add(lp + ".ln_2.bias", vp + "ln_2.bias");
                split_qkv(vp + "qkv.weight", lp + ".self_attn.", true);
                split_qkv(vp + "qkv.bias", lp + ".self_attn.", false);
                add(lp + ".self_attn.out_proj.weight", vp + "out_proj.weight");
                add(lp + ".self_attn.out_proj.bias", vp + "out_proj.bias");
                add(lp + ".mlp.c_fc.weight", vp + "c_fc.weight");
                add(lp + ".mlp.c_fc.bias", vp + "c_fc.bias");
                add(lp + ".mlp.c_proj.weight", vp + "c_proj.weight");
                add(lp + ".mlp.c_proj.bias", vp + "c_proj.bias");
                add(lp + ".ls_1.gamma", vp + "ls_1.gamma");
                add(lp + ".ls_2.gamma", vp + "ls_2.gamma");
            }
            add("model.visual.proj_in.weight", "v.proj_in.weight");
            add("model.visual.proj_out.weight", "v.proj_out.weight");
            build_inkling_vit(view, layers, path);
            return true;
        }
        has_cls_ = false;
        neox_rope_ = true;
        align_corners_ = true;
        gelu_erf_mlp_ = false;
        if (const char* act = r.get_s("vision_config.hidden_act");
            act != nullptr && std::strcmp(act, "gelu") == 0) {
            gelu_erf_mlp_ = true;
        }
        auto get_i = [&](const char* k, int64_t def) -> int64_t {
            int64_t v = 0;
            return (r.get_i(k, v) && v > 0) ? v : def;
        };
        C_ = get_i("vision_config.hidden_size", 1152);
        heads_ = get_i("vision_config.num_heads", 16);
        ffn_ = get_i("vision_config.intermediate_size", 4304);
        patch_ = get_i("vision_config.patch_size", 16);
        merge_ = get_i("vision_config.spatial_merge_size", 2);
        out_dim_ = get_i("vision_config.out_hidden_size", 4096);
        const int64_t layers = get_i("vision_config.depth", 27);
        const int64_t temporal = get_i("vision_config.temporal_patch_size", 2);
        double eps_d = 1e-6;
        if (r.get_f("vision_config.layer_norm_eps", eps_d) && eps_d > 0.0) eps_ = (float) eps_d;
        else eps_ = 1e-6f;
        if (C_ <= 0 || heads_ <= 0 || patch_ <= 0 || merge_ <= 0 || layers <= 0)
            throw std::runtime_error("vision: bad vision_config in " + path);
        hd_ = C_ / heads_;
        if (hd_ > 128 || hd_ % 4 != 0) throw std::runtime_error("vision: head size " + std::to_string(hd_));

        auto read_f32 = [&](const std::string& name, std::vector<int64_t>* shape_out = nullptr) -> std::vector<float> {
            const auto* e = r.find(name);
            if (e == nullptr) throw std::runtime_error("vision: missing .rad tensor " + name);
            uint64_t total = 1;
            if (shape_out) shape_out->clear();
            for (uint32_t d = 0; d < e->rank; ++d) {
                total *= (uint64_t) e->shape[d];
                if (shape_out) shape_out->push_back(e->shape[d]);
            }
            const rad::RadFilePlane* pc = nullptr;
            const rad::RadEncPlane* ec = nullptr;
            const uint8_t* ptr = r.find_plane(*e, "codes", &pc, &ec);
            if (!ptr) throw std::runtime_error("vision: missing codes plane for " + name);
            int gtype = -1;
            if (ec->dtype == rad::kRadF32) gtype = kTypeF32;
            else if (ec->dtype == rad::kRadBf16) gtype = kTypeBF16;
            else if (ec->dtype == rad::kRadF16) gtype = kTypeF16;
            else throw std::runtime_error("vision: unsupported .rad dtype for " + name);
            std::vector<float> out((size_t) total);
            for (size_t i = 0; i < out.size(); ++i) out[i] = weight_at(ptr, gtype, i);
            return out;
        };

        auto rad_norm = [&](const std::string& name) -> Norm {
            const std::vector<float> w = read_f32(name + ".weight");
            const std::vector<float> b = read_f32(name + ".bias");
            if ((int64_t) w.size() != C_ || (int64_t) b.size() != C_)
                throw std::runtime_error("vision: bad norm size for " + name);
            return {upload_f32(w.data(), C_), upload_f32(b.data(), C_)};
        };

        auto rad_lin = [&](const std::string& name) -> W {
            std::vector<int64_t> sh;
            const std::vector<float> w = read_f32(name + ".weight", &sh);
            if (sh.size() != 2) throw std::runtime_error("vision: expected 2D weight " + name);
            const int64_t n = sh[0], k = sh[1];
            std::vector<float> b;
            const float* bp = nullptr;
            if (r.find(name + ".bias") != nullptr) {
                b = read_f32(name + ".bias");
                if ((int64_t) b.size() != n) throw std::runtime_error("vision: bad bias size for " + name);
                bp = b.data();
            }
            return linear_from_f32(n, k, w.data(), bp);
        };

        // Patch embedding: v.patch.weight [C, 3, temporal, patch, patch] (sum temporal frames) + v.patch.bias [C].
        std::vector<int64_t> psh;
        const std::vector<float> pw_raw = read_f32("v.patch.weight", &psh);
        const std::vector<float> pb = read_f32("v.patch.bias");
        const int64_t pk = 3 * patch_ * patch_;
        if ((int64_t) pb.size() != C_) throw std::runtime_error("vision: v.patch.bias size mismatch");
        std::vector<float> pw((size_t) (C_ * pk), 0.0f);
        if (psh.size() == 5 && psh[0] == C_ && psh[1] == 3 && psh[2] == temporal && psh[3] == patch_ && psh[4] == patch_) {
            const int64_t pp = patch_ * patch_;
            for (int64_t o = 0; o < C_; ++o)
                for (int64_t c = 0; c < 3; ++c)
                    for (int64_t t = 0; t < temporal; ++t) {
                        const float* src = pw_raw.data() + ((o * 3 + c) * temporal + t) * pp;
                        float* dst = pw.data() + (o * 3 + c) * pp;
                        for (int64_t i = 0; i < pp; ++i) dst[i] += src[i];
                    }
        } else if ((int64_t) pw_raw.size() == C_ * pk) {
            pw = pw_raw;
        } else {
            throw std::runtime_error("vision: unexpected v.patch.weight shape in " + path);
        }
        if (pool_) {
            patch16_ = linear_from_f32(C_, pk, pw.data(), pb.data());
        } else {
            weight_bytes_ += (uint64_t) (C_ * pk) * 2 + (uint64_t) C_ * 4;
            if (!dry_) {
                std::vector<uint16_t> h((size_t) (C_ * pk));
                for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(pw[i]);
                patch_w_ = upload_f16_dev(h.data(), (int64_t) h.size());
                patch_b_ = upload_f32(pb.data(), C_);
                weight_bytes_ -= (uint64_t) C_ * 4;   // upload_f32 already accounted for bias
            }
        }

        // Learned position embeddings: v.pos.weight [grid*grid, C].
        std::vector<int64_t> pos_sh;
        pos_ = read_f32("v.pos.weight", &pos_sh);
        if (pos_sh.size() != 2 || pos_sh[1] != C_)
            throw std::runtime_error("vision: unexpected v.pos.weight shape in " + path);
        grid_ = (int64_t) std::lround(std::sqrt((double) pos_sh[0]));
        if (grid_ * grid_ != pos_sh[0]) throw std::runtime_error("vision: non-square v.pos.weight in " + path);

        layers_.clear();
        layers_.reserve((size_t) layers);
        for (int64_t i = 0; i < layers; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Layer l;
            l.ln1 = rad_norm(p + "norm1");
            l.ln2 = rad_norm(p + "norm2");
            l.qkv = rad_lin(p + "qkv");
            l.o = rad_lin(p + "proj");
            l.up = rad_lin(p + "fc1");
            l.down = rad_lin(p + "fc2");
            layers_.push_back(std::move(l));
        }
        final_ = {rad_norm("v.merger.norm"), rad_lin("v.merger.fc1"), rad_lin("v.merger.fc2")};
        if (final_.fc1.k != C_ * merge_ * merge_) throw std::runtime_error("vision: merger fc1 input mismatch");
        if (final_.fc2.n != out_dim_) throw std::runtime_error("vision: merger fc2 output mismatch");
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// The file's shape and weights, each placed where the encoder runs (open: the GPU, open_cpu: the host, int8)
bool Vision::read(const std::string& path, std::string& err) {
    if (is_strata_file(path)) return read_strata(path, err);
    if (is_yskn_file(path)) return read_yskn(path, err);
    if (rad::RadReader::probe(path)) return read_rad(path, err);
    try {
        g_ = std::make_unique<GgufFile>(path);
        const MetaValue* pt = g_->get("clip.vision.projector_type");
        const bool inkling2 = pt != nullptr && pt->type == MetaType::STRING && pt->s == "inkling2v";
        has_cls_ = inkling2;
        neox_rope_ = !inkling2;
        gelu_erf_mlp_ = inkling2;
        align_corners_ = !inkling2;
        auto num = [&](const std::string& key, double def) {
            const MetaValue* v = g_->get(key);
            return v ? v->num() : def;
        };
        C_ = (int64_t) num("clip.vision.embedding_length", 1152);
        heads_ = (int64_t) num("clip.vision.attention.head_count", 16);
        ffn_ = (int64_t) num("clip.vision.feed_forward_length", 4304);
        patch_ = (int64_t) num("clip.vision.patch_size", 16);
        merge_ = (int64_t) num("clip.vision.spatial_merge_size", 2);
        out_dim_ = (int64_t) num("clip.vision.projection_dim", 4096);
        eps_ = (float) num("clip.vision.attention.layer_norm_epsilon", 1e-6);
        if (C_ <= 0 || heads_ <= 0 || patch_ <= 0) throw std::runtime_error("vision: bad shape in " + path);
        hd_ = C_ / heads_;
        if (hd_ > 128 || hd_ % 4 != 0) throw std::runtime_error("vision: head size " + std::to_string(hd_));
        const auto layers = (int64_t) num("clip.vision.block_count", 27);
        // the patch embedding: the two temporal kernels summed (the image is its own second frame)
        const TensorInfo* p0 = image::find_checked(*g_, "v.patch_embd.weight");
        const TensorInfo* p1 = image::find_checked(*g_, "v.patch_embd.weight.1");
        const TensorInfo* pb = image::find_checked(*g_, "v.patch_embd.bias");
        const int ptype = p0 != nullptr ? (int) p0->type : -1;
        if (p0 == nullptr || (!inkling2 && pb == nullptr) ||
            (ptype != kTypeF16 && ptype != kTypeF32 && ptype != kTypeBF16))
            throw std::runtime_error("vision: no patch embedding (F16, F32 or BF16)");
        const int64_t pk = 3 * patch_ * patch_;
        // #29: the reads below take their lengths from the header, so the tensors must be that long
        if ((int64_t) p0->elements() != C_ * pk || (p1 != nullptr && (p1->type != p0->type || p1->elements() != p0->elements()))
            || (pb != nullptr && ((int) pb->type != kTypeF32 || (int64_t) pb->elements() != C_)))
            throw std::runtime_error("vision: the patch embedding does not match the header");
        auto patch_at = [&, ptype, a = g_->tensor_data(*p0), b = p1 != nullptr ? g_->tensor_data(*p1) : nullptr](size_t i) {
            return weight_at(a, ptype, i) + (b != nullptr ? weight_at(b, ptype, i) : 0.f);
        };
        if (pool_) {
            auto row = [&](int o, float* dst) {
                for (int64_t i = 0; i < pk; ++i) dst[i] = patch_at((size_t) (o * pk + i));
                return true;
            };
            if (!(i8_ ? kernels::cpu::i8_pack_rows(*pool_, (int) pk, (int) C_, kCpuI8Block,
                                                   kernels::cpu::i8_gemm_weight_levels(isa_), row, patch16_.q8)
                      : kernels::cpu::bf16_pack_rows(*pool_, (int) pk, (int) C_, row, patch16_.b16)))
                throw std::runtime_error("vision: cannot pack the patch embedding");
            patch16_.n = C_;
            patch16_.k = pk;
            patch16_.b = pb != nullptr ? reinterpret_cast<const float*>(g_->tensor_data(*pb)) : nullptr;
            weight_bytes_ += patch16_.b16.bytes() + patch16_.q8.bytes() + (pb != nullptr ? (uint64_t) C_ * 4 : 0);
        } else {
            weight_bytes_ += (uint64_t) (C_ * pk) * 2 + (pb != nullptr ? (uint64_t) C_ * 4 : 0);
        }
        if (!dry_ && !pool_) {
            std::vector<uint16_t> h((size_t) (C_ * pk));
            for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(patch_at(i));
            patch_w_ = upload_f16_dev(h.data(), (int64_t) h.size());
            if (pb != nullptr) {
                patch_b_ = upload_f32_dev(reinterpret_cast<const float*>(g_->tensor_data(*pb)), C_);
            }
        }
        if (has_cls_) {
            const TensorInfo* ce = image::find_checked(*g_, "v.class_embd");
            const TensorInfo* cp = image::find_checked(*g_, "v.class_position_embd.weight");
            if (ce == nullptr || cp == nullptr || (int) ce->type != kTypeF32 || (int) cp->type != kTypeF32 ||
                (int64_t) ce->elements() != C_ || (int64_t) cp->elements() != C_)
                throw std::runtime_error("vision: missing or invalid class_embd / class_position_embd");
            const auto* a = reinterpret_cast<const float*>(g_->tensor_data(*ce));
            const auto* b = reinterpret_cast<const float*>(g_->tensor_data(*cp));
            cls_emb_.resize((size_t) C_);
            for (int64_t i = 0; i < C_; ++i) cls_emb_[(size_t) i] = a[i] + b[i];
            pre_ln_ = norm("v.pre_ln");
        }
        const TensorInfo* pe = image::find_checked(*g_, "v.position_embd.weight");
        if (pe == nullptr || (int) pe->type != kTypeF32 || pe->shape.size() < 2)
            throw std::runtime_error("vision: no position embeddings");
        grid_ = (int64_t) std::lround(std::sqrt((double) pe->shape[1]));
        if (grid_ * grid_ * C_ > (int64_t) pe->elements())
            throw std::runtime_error("vision: the position embeddings are shorter than the header says");
        pos_.resize((size_t) (grid_ * grid_ * C_));
        std::memcpy(pos_.data(), g_->tensor_data(*pe), pos_.size() * 4);
        for (int64_t i = 0; i < layers; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Layer l;
            l.ln1 = norm(p + "ln1");
            l.ln2 = norm(p + "ln2");
            if (image::find_checked(*g_, p + "attn_qkv.weight") != nullptr)
                l.qkv = linear(p + "attn_qkv");
            else
                l.qkv = linear_concat3(p + "attn_q", p + "attn_k", p + "attn_v");
            l.o = linear(p + "attn_out");
            l.up = linear(p + "ffn_up");
            l.down = linear(p + "ffn_down");
            if (const TensorInfo* g1 = image::find_checked(*g_, p + "ls1.weight"); g1 != nullptr) {
                if ((int) g1->type != kTypeF32 || (int64_t) g1->elements() != C_)
                    throw std::runtime_error("vision: bad " + p + "ls1.weight");
                l.ls1 = upload_f32(reinterpret_cast<const float*>(g_->tensor_data(*g1)), C_);
            }
            if (const TensorInfo* g2 = image::find_checked(*g_, p + "ls2.weight"); g2 != nullptr) {
                if ((int) g2->type != kTypeF32 || (int64_t) g2->elements() != C_)
                    throw std::runtime_error("vision: bad " + p + "ls2.weight");
                l.ls2 = upload_f32(reinterpret_cast<const float*>(g_->tensor_data(*g2)), C_);
            }
            const std::string ds = "v.deepstack." + std::to_string(i) + ".";
            if (image::find_checked(*g_, ds + "fc1.weight") != nullptr) {
                l.deepstack = (int) deepstack_.size();
                deepstack_.push_back({norm(ds + "norm"), linear(ds + "fc1"), linear(ds + "fc2")});
            }
            layers_.push_back(l);
        }
        if (inkling2)
            final_ = {Norm{}, linear("mm.1"), linear("mm.2")};
        else
            final_ = {norm("v.post_ln"), linear("mm.0"), linear("mm.2")};
        if (final_.fc2.n != out_dim_) throw std::runtime_error("vision: the merger's output size");
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

uint64_t Vision::scratch_bytes(int64_t patches) const {
    const int64_t T = has_cls_ ? patches + 1 : patches, TP = image::qi_attn_rows(T), wide = std::max(3 * C_, ffn_);
    return (uint64_t) T * ((uint64_t) C_ * 4 + (uint64_t) wide * 4 + (uint64_t) heads_ * 128 * 4 +
                           (uint64_t) std::max({C_, ffn_, 3 * patch_ * patch_}) * 2 + (uint64_t) heads_ * 128 * 2 +
                           (uint64_t) C_ * 2 + 8) +
           (uint64_t) TP * (uint64_t) heads_ * 128 * 2 * 3;
}

std::vector<uint64_t> Vision::staged_block_sizes(int64_t patches) const {
    std::vector<uint64_t> out;
    out.reserve(staged_chunks_.size() + 10);
    for (const auto& c : staged_chunks_) out.push_back((uint64_t) c.size());
    const int64_t S = has_cls_ ? patches + 1 : patches;
    const int64_t TP = image::qi_attn_rows(S);
    out.push_back((uint64_t) (S * C_) * sizeof(float));                                        // x_
    out.push_back((uint64_t) (S * std::max(3 * C_, ffn_)) * sizeof(float));                    // y_
    out.push_back((uint64_t) (S * heads_ * 128) * sizeof(float));                              // big_
    out.push_back((uint64_t) (S * std::max({C_, ffn_, 3 * patch_ * patch_})) * sizeof(uint16_t));   // h16_
    out.push_back((uint64_t) (TP * heads_ * 128) * sizeof(uint16_t));                          // q16_
    out.push_back((uint64_t) (TP * heads_ * 128) * sizeof(uint16_t));                          // k16_
    out.push_back((uint64_t) (TP * heads_ * 128) * sizeof(uint16_t));                          // v16_
    out.push_back((uint64_t) (S * heads_ * 128) * sizeof(uint16_t));                           // a16_
    out.push_back((uint64_t) (S * C_) * sizeof(uint16_t));                                     // o16_
    out.push_back((uint64_t) (2 * S) * sizeof(int32_t));                                       // yx_
    return out;
}

uint64_t Vision::arena_bytes(int64_t patches) const {
    uint64_t total = 0;
    for (const uint64_t b : staged_block_sizes(patches)) total += (b + 255u) & ~uint64_t(255u);
    return total;
}

bool Vision::attach(void* stream, const std::vector<std::pair<uint8_t*, uint64_t>>& spans, int64_t patches,
                    std::string& err) {
    if (!staged_) {
        err = "vision: encoder was not opened with open_staged";
        return false;
    }
    if (patches <= 0) {
        err = "vision: invalid patch count";
        return false;
    }
    if (attached_) detach();
    const std::vector<uint64_t> sizes = staged_block_sizes(patches);
    std::vector<ArenaBlockPlacement> placed;
    if (!pack_arena_blocks(spans, sizes, placed, 256)) {
        err = "vision: borrowed GPU spans cannot fit weights and scratch";
        return false;
    }
    const size_t n_chunks = staged_chunks_.size();
    std::vector<uint8_t*> chunk_dev(n_chunks, nullptr);
    for (size_t i = 0; i < n_chunks; ++i) {
        chunk_dev[i] = spans[placed[i].span_index].first + placed[i].offset;
        if (!staged_chunks_[i].empty() &&
            !gpu::copy_async(chunk_dev[i], staged_chunks_[i].data(), staged_chunks_[i].size(), stream)) {
            (void) gpu::stream_sync(stream);
            err = std::string("vision: weight upload failed: ") + gpu::last_error();
            return false;
        }
    }
    auto ptr_at = [&](size_t idx) -> uint8_t* {
        return spans[placed[idx].span_index].first + placed[idx].offset;
    };
    const int64_t S = has_cls_ ? patches + 1 : patches;
    const int64_t TP = image::qi_attn_rows(S);
    const size_t qkv_bytes = (size_t) (TP * heads_ * 128) * sizeof(uint16_t);
    x_ = reinterpret_cast<float*>(ptr_at(n_chunks + 0));
    y_ = reinterpret_cast<float*>(ptr_at(n_chunks + 1));
    big_ = reinterpret_cast<float*>(ptr_at(n_chunks + 2));
    h16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 3));
    q16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 4));
    k16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 5));
    v16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 6));
    a16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 7));
    o16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 8));
    yx_ = reinterpret_cast<int32_t*>(ptr_at(n_chunks + 9));
    if (!gpu::memset_async(q16_, 0, qkv_bytes, stream) ||
        !gpu::memset_async(k16_, 0, qkv_bytes, stream) ||
        !gpu::memset_async(v16_, 0, qkv_bytes, stream) ||
        !gpu::stream_sync(stream)) {
        err = std::string("vision: scratch init failed: ") + gpu::last_error();
        x_ = y_ = big_ = nullptr;
        h16_ = q16_ = k16_ = v16_ = a16_ = o16_ = nullptr;
        yx_ = nullptr;
        return false;
    }
    for (const StagedBinding& b : staged_bindings_) {
        uint8_t* addr = chunk_dev[b.chunk] + b.off;
        if (b.p16 != nullptr) *b.p16 = reinterpret_cast<const uint16_t*>(addr);
        else if (b.pf32 != nullptr) *b.pf32 = reinterpret_cast<const float*>(addr);
    }
    s_ = stream;
    gemm_.init_external(s_, nullptr, 0);
    cap_ = S;
    attached_ = true;
    return true;
}

void Vision::detach() {
    if (!attached_) return;
    if (s_ != nullptr) (void) gpu::stream_sync(s_);
    for (const StagedBinding& b : staged_bindings_) {
        if (b.p16 != nullptr) *b.p16 = nullptr;
        else if (b.pf32 != nullptr) *b.pf32 = nullptr;
    }
    x_ = y_ = big_ = nullptr;
    h16_ = q16_ = k16_ = v16_ = a16_ = o16_ = nullptr;
    yx_ = nullptr;
    cap_ = 0;
    s_ = nullptr;
    attached_ = false;
    gemm_.rebind(nullptr, 0);
}

void Vision::drop_scratch() {
    for (void* p : work_) gpu::free(p);
    work_.clear();
    cap_ = 0;
}

void Vision::grow(int64_t patches) {
    if (patches <= cap_) return;
    drop_scratch();
    const int64_t T = patches, TP = image::qi_attn_rows(T);
    x_ = image::alloc<float>(work_, T * C_, "vision");
    y_ = image::alloc<float>(work_, T * std::max(3 * C_, ffn_), "vision");
    big_ = image::alloc<float>(work_, T * heads_ * 128, "vision");
    h16_ = image::alloc<uint16_t>(work_, T * std::max({C_, ffn_, 3 * patch_ * patch_}), "vision");
    q16_ = image::alloc<uint16_t>(work_, TP * heads_ * 128, "vision", true);   // the rows past T stay zero
    k16_ = image::alloc<uint16_t>(work_, TP * heads_ * 128, "vision", true);
    v16_ = image::alloc<uint16_t>(work_, TP * heads_ * 128, "vision", true);
    a16_ = image::alloc<uint16_t>(work_, T * heads_ * 128, "vision");
    o16_ = image::alloc<uint16_t>(work_, T * C_, "vision");
    yx_ = image::alloc<int32_t>(work_, 2 * T, "vision");
    cap_ = patches;
}

void Vision::product(const uint16_t* x16, const W& w, float* y, int64_t T) {
    gemm_.f16(x16, w.w, y, T, w.n, w.k);
    if (w.b != nullptr) image::qi_bias_add(y, w.b, T, w.n, s_);
}

// rows tokens of in_dim (x, FP32, the merged tokens' patches side by side) -> out [rows][out_dim] (host); norm_merged:
// the LayerNorm over the merged token (DeepStack), else over each patch (the final merger)
void Vision::merger(const Merger& m, const float* x, int64_t rows, int64_t in_dim, bool norm_merged,
                      std::vector<float>& out) {
    const int64_t mm = merge_ * merge_;
    if (m.norm.w == nullptr) image::qi_f32_to_f16(x, rows * in_dim * mm, h16_, s_);
    else if (norm_merged) image::qi_layer_norm16(x, m.norm.w, m.norm.b, rows, in_dim * mm, eps_, h16_, s_);
    else image::qi_layer_norm16(x, m.norm.w, m.norm.b, rows * mm, in_dim, eps_, h16_, s_);
    product(h16_, m.fc1, big_, rows);
    image::qi_gelu_erf16(big_, rows * m.fc1.n, h16_, s_);
    product(h16_, m.fc2, y_, rows);
    out.resize((size_t) (rows * m.fc2.n));
    gpu::stream_sync(s_);
    if (!gpu::copy(out.data(), y_, out.size() * 4))
        throw std::runtime_error(std::string("vision: copy: ") + gpu::last_error());
}

// The patches [T][3 * patch * patch], their rows and columns [S][2] and their position embeddings [T][C], in the
// merge's order: what the GPU and the CPU start from
void Vision::layout(const float* rgb, int64_t width, int64_t height, std::vector<float>& patches,
                    std::vector<int32_t>& yx, std::vector<float>& pos) const {
    const int64_t unit = patch_ * merge_;
    if (width % unit != 0 || height % unit != 0 || width <= 0 || height <= 0)
        throw std::invalid_argument("vision: the sides must be multiples of " + std::to_string(unit));
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw, pk = 3 * patch_ * patch_;
    const int64_t S = has_cls_ ? T + 1 : T;
    patches.resize((size_t) (T * pk));
    yx.resize((size_t) (2 * S));
    pos.resize((size_t) (T * C_));
    if (has_cls_) {
        yx[0] = 0;
        yx[1] = 0;
    }
    auto coord = [&](int64_t i, int64_t n, int64_t& lo, int64_t& hi, float& f) {
        double g = 0.0;
        if (align_corners_) {
            g = n > 1 ? (double) i * (double) (grid_ - 1) / (double) (n - 1) : 0.0;
        } else {
            g = std::clamp(((double) i + 0.5) * (double) grid_ / (double) n - 0.5, 0.0, (double) (grid_ - 1));
        }
        lo = (int64_t) std::floor(g);
        hi = std::min(lo + 1, grid_ - 1);
        f = (float) (g - (double) lo);
    };
    int64_t t = 0;
    for (int64_t y2 = 0; y2 < ph / merge_; ++y2)
        for (int64_t x2 = 0; x2 < pw / merge_; ++x2)
            for (int64_t dy = 0; dy < merge_; ++dy)
                for (int64_t dx = 0; dx < merge_; ++dx, ++t) {
                    const int64_t py = y2 * merge_ + dy, px = x2 * merge_ + dx;
                    float* row = patches.data() + t * pk;
                    for (int64_t c = 0; c < 3; ++c)
                        for (int64_t ky = 0; ky < patch_; ++ky)
                            for (int64_t kx = 0; kx < patch_; ++kx)
                                row[(c * patch_ + ky) * patch_ + kx] =
                                    rgb[(c * height + py * patch_ + ky) * width + px * patch_ + kx];
                    if (has_cls_) {
                        // Axial 2D RoPE with CLS at 0: 1-indexed (w, h)
                        yx[(size_t) (2 * (t + 1))] = (int32_t) (px + 1);
                        yx[(size_t) (2 * (t + 1) + 1)] = (int32_t) (py + 1);
                    } else {
                        yx[(size_t) (2 * t)] = (int32_t) py;
                        yx[(size_t) (2 * t + 1)] = (int32_t) px;
                    }
                    int64_t y0, y1, x0, x1;
                    float fy, fx;
                    coord(py, ph, y0, y1, fy);
                    coord(px, pw, x0, x1, fx);
                    const float* a = pos_.data() + (y0 * grid_ + x0) * C_;
                    const float* b = pos_.data() + (y0 * grid_ + x1) * C_;
                    const float* c0 = pos_.data() + (y1 * grid_ + x0) * C_;
                    const float* d = pos_.data() + (y1 * grid_ + x1) * C_;
                    float* o = pos.data() + t * C_;
                    for (int64_t k = 0; k < C_; ++k)
                        o[k] = (1 - fy) * ((1 - fx) * a[k] + fx * b[k]) + fy * ((1 - fx) * c0[k] + fx * d[k]);
                }
}

VisionOut Vision::encode(const float* rgb, int64_t width, int64_t height) {
    if (pool_) return encode_cpu(rgb, width, height);
    std::vector<float> pf;
    std::vector<int32_t> yx;
    std::vector<float> pos;
    layout(rgb, width, height, pf, yx, pos);
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw, pk = 3 * patch_ * patch_;
    const int64_t S = has_cls_ ? T + 1 : T;
    if (staged_) {
        if (!attached_ || S > cap_)
            throw std::runtime_error("vision: dynamic encoder is not attached for " + std::to_string(S) + " patches");
    } else {
        grow(S);
    }
    const int64_t TP = image::qi_attn_rows(S);
    if (TP > S) {
        const size_t pad_off = (size_t) (S * heads_ * 128);
        const size_t pad_bytes = (size_t) ((TP - S) * heads_ * 128) * sizeof(uint16_t);
        if (!gpu::memset_async(q16_ + pad_off, 0, pad_bytes, s_) ||
            !gpu::memset_async(k16_ + pad_off, 0, pad_bytes, s_) ||
            !gpu::memset_async(v16_ + pad_off, 0, pad_bytes, s_))
            throw std::runtime_error(std::string("vision: qkv tail zero: ") + gpu::last_error());
    }
    std::vector<uint16_t> patches(pf.size());
    for (size_t i = 0; i < pf.size(); ++i) patches[i] = kernels::f16_from_f32(pf[i]);
    put(h16_, patches.data(), patches.size() * 2);
    put(yx_, yx.data(), yx.size() * 4);
    put(y_, pos.data(), pos.size() * 4);
    float* x_patches = has_cls_ ? x_ + C_ : x_;
    gemm_.f16(h16_, patch_w_, x_patches, T, C_, pk);
    if (patch_b_ != nullptr) image::qi_bias_add(x_patches, patch_b_, T, C_, s_);
    image::qi_axpy(x_patches, y_, 1.f, T * C_, s_);
    if (has_cls_) put(x_, cls_emb_.data(), (size_t) C_ * 4);
    if (pre_ln_.w != nullptr) image::qi_layer_norm_f32(x_, pre_ln_.w, pre_ln_.b, S, C_, eps_, x_, s_);
    VisionOut out;
    out.dim = out_dim_;
    out.rows = T / (merge_ * merge_);
    out.grid_h = ph / merge_;
    out.grid_w = pw / merge_;
    out.deepstack.resize(deepstack_.size());
    const float q_scale = std::sqrt(128.f / (float) hd_);   // the attention divides by sqrt(128), the head is hd_
    const char* i8_env = strata::env_get("IMAGE_ATTN_I8");
    const bool allow_i8 = !staged_ || (i8_env != nullptr && std::strcmp(i8_env, "1") == 0);
    for (const Layer& l : layers_) {
        image::qi_layer_norm16(x_, l.ln1.w, l.ln1.b, S, C_, eps_, h16_, s_);
        product(h16_, l.qkv, y_, S);
        image::qi_vit_qkv_rope16(y_, yx_, S, heads_, hd_, 10000.f, q_scale, q16_, k16_, v16_, s_, neox_rope_);
        image::qi_attention(q16_, k16_, v16_, S, heads_, 128, 0, a16_, s_, nullptr, 0, allow_i8);
        image::qi_unpad_heads16(a16_, S, heads_, hd_, o16_, s_);
        product(o16_, l.o, y_, S);
        if (l.ls1 != nullptr) image::qi_axpy_scale(x_, y_, l.ls1, S, C_, s_);
        else image::qi_axpy(x_, y_, 1.f, S * C_, s_);
        image::qi_layer_norm16(x_, l.ln2.w, l.ln2.b, S, C_, eps_, h16_, s_);
        product(h16_, l.up, y_, S);
        if (gelu_erf_mlp_) image::qi_gelu_erf16(y_, S * ffn_, h16_, s_);
        else image::qi_gelu16(y_, S * ffn_, h16_, s_);
        product(h16_, l.down, y_, S);
        if (l.ls2 != nullptr) image::qi_axpy_scale(x_, y_, l.ls2, S, C_, s_);
        else image::qi_axpy(x_, y_, 1.f, S * C_, s_);
        if (l.deepstack >= 0)
            merger(deepstack_[(size_t) l.deepstack], x_patches, out.rows, C_, true, out.deepstack[(size_t) l.deepstack]);
    }
    merger(final_, x_patches, out.rows, C_, false, out.main);
    return out;
}

// y [T][w.n] = x [T][w.k] . w^T + b on the CPU, the product on the pool (the int8 one: the rows quantized first)
void Vision::product_cpu(const float* x, const W& w, float* y, int64_t T) {
    if (!i8_) {
        kernels::cpu::bf16_linear(*pool_, w.b16, x, (size_t) w.k, (int) T, y, (size_t) w.n, w.b);
        return;
    }
    kernels::cpu::i8_quantize_rows(*pool_, isa_, x, (size_t) w.k, (int) T, (int) w.k, kCpuI8Block, rows8_);
    kernels::cpu::i8_linear(*pool_, isa_, w.q8, rows8_, y, (size_t) w.n, w.b);
}

void Vision::merger_cpu(const Merger& m, const float* x, int64_t rows, int64_t in_dim, bool norm_merged,
                        std::vector<float>& out) {
    namespace kc = kernels::cpu;
    const int64_t mm = merge_ * merge_;
    const float* in = x;
    if (m.norm.w != nullptr) {
        if (norm_merged) kc::vision_layer_norm(*pool_, x, rows, in_dim * mm, m.norm.w, m.norm.b, eps_, ch_.data());
        else kc::vision_layer_norm(*pool_, x, rows * mm, in_dim, m.norm.w, m.norm.b, eps_, ch_.data());
        in = ch_.data();
    }
    cbig_.resize((size_t) (rows * std::max(m.fc1.n, ffn_)));
    product_cpu(in, m.fc1, cbig_.data(), rows);
    kc::vision_gelu_erf(*pool_, cbig_.data(), rows * m.fc1.n);
    out.resize((size_t) (rows * m.fc2.n));
    product_cpu(cbig_.data(), m.fc2, out.data(), rows);
}

VisionOut Vision::encode_cpu(const float* rgb, int64_t width, int64_t height) {
    namespace kc = kernels::cpu;
    const kc::ScopedThreadPin pin(host_cpu_);
    std::vector<float> patches, pos;
    std::vector<int32_t> yx;
    layout(rgb, width, height, patches, yx, pos);
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw;
    const int64_t S = has_cls_ ? T + 1 : T;
    cx_.resize((size_t) (S * C_));
    ch_.resize((size_t) (S * std::max(C_, ffn_)));
    cy_.resize((size_t) (S * std::max(3 * C_, ffn_)));
    cbig_.resize((size_t) (S * ffn_));
    float* x_patches = has_cls_ ? cx_.data() + C_ : cx_.data();
    product_cpu(patches.data(), patch16_, x_patches, T);
    kc::vision_add(*pool_, x_patches, pos.data(), T * C_);
    if (has_cls_) std::memcpy(cx_.data(), cls_emb_.data(), (size_t) C_ * 4);
    if (pre_ln_.w != nullptr) {
        kc::vision_layer_norm(*pool_, cx_.data(), S, C_, pre_ln_.w, pre_ln_.b, eps_, ch_.data());
        std::memcpy(cx_.data(), ch_.data(), (size_t) (S * C_) * 4);
    }
    std::vector<float> cos, sin;
    kc::vision_rope_table(yx.data(), S, hd_, 10000.f, cos, sin);
    VisionOut out;
    out.dim = out_dim_;
    out.rows = T / (merge_ * merge_);
    out.grid_h = ph / merge_;
    out.grid_w = pw / merge_;
    out.deepstack.resize(deepstack_.size());
    for (const Layer& l : layers_) {
        kc::vision_layer_norm(*pool_, cx_.data(), S, C_, l.ln1.w, l.ln1.b, eps_, ch_.data());
        product_cpu(ch_.data(), l.qkv, cy_.data(), S);
        attn_.run(*pool_, cy_.data(), S, heads_, hd_, cos, sin, ch_.data(), i8_ ? &isa_ : nullptr, neox_rope_);
        product_cpu(ch_.data(), l.o, cy_.data(), S);
        if (l.ls1 != nullptr) kc::vision_add_scale(*pool_, cx_.data(), cy_.data(), l.ls1, S, C_);
        else kc::vision_add(*pool_, cx_.data(), cy_.data(), S * C_);
        kc::vision_layer_norm(*pool_, cx_.data(), S, C_, l.ln2.w, l.ln2.b, eps_, ch_.data());
        product_cpu(ch_.data(), l.up, cbig_.data(), S);
        if (gelu_erf_mlp_) kc::vision_gelu_erf(*pool_, cbig_.data(), S * ffn_);
        else kc::vision_gelu_tanh(*pool_, cbig_.data(), S * ffn_);
        product_cpu(cbig_.data(), l.down, cy_.data(), S);
        if (l.ls2 != nullptr) kc::vision_add_scale(*pool_, cx_.data(), cy_.data(), l.ls2, S, C_);
        else kc::vision_add(*pool_, cx_.data(), cy_.data(), S * C_);
        if (l.deepstack >= 0)
            merger_cpu(deepstack_[(size_t) l.deepstack], x_patches, out.rows, C_, true,
                       out.deepstack[(size_t) l.deepstack]);
    }
    merger_cpu(final_, x_patches, out.rows, C_, false, out.main);
    return out;
}

}  // namespace strata::core
