// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/plain_model.cpp - an MoE model with one residual stream, run from its GGUF (plain_model.hpp).
//
// The block follows llama.cpp's qwen35moe graph (src/models/qwen35moe.cpp at de7fa0a3) step for step:
//
//   GDN:        qkv = attn_qkv(h), z = attn_gate(h), beta = sigmoid(ssm_beta(h)), alpha = ssm_alpha(h)
//               conv over [history | qkv], SiLU on all of it; q, k l2-normalized (v head j reads q/k head j % h_k)
//               gate = softplus(alpha + dt) * ssm_a; the delta rule; y = rms_norm(o) * ssm_norm * silu(z)
//               out = ssm_out(y)
//   attention:  [q | gate] per head = attn_q(h), k = attn_k(h), v = attn_v(h); q, k rms-normed per head, then
//               rotated in their first 64 dims (text positions: every IMRoPE section at the same position)
//               softmax(q k / sqrt(d)) v over every cell, times sigmoid(gate); out = attn_output(.)
//   MoE:        softmax over the experts, top-k, the k weights renormalized; sum of w_j expert_j(h)
//               + sigmoid(ffn_gate_inp_shexp . h) * shared(h)
//
// and qwen3moe's (llm-jp-4.1, src/models/qwen3moe.cpp): every block a full attention without the gate, rotated over the
// whole head; the MoE without the shared expert; the second norm named ffn_norm.  qwen35's (Qwen3.5-9B,
// src/models/qwen35.cpp at de7fa0a3) is qwen35moe's with the MoE replaced by a dense SwiGLU, down(silu(gate(h)) * up(h)),
// in every block and in the MTP layer: no experts, so none of the tiers, the CPU pool or the window protocol.
#include "strata/core/context_fit.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/ernie5_5_layout.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/gguf_expert_source.hpp"
#include "strata/core/kv_elastic.hpp"
#include "strata/core/kv_grow_hold.hpp"
#include "strata/core/mapped_pages.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/startup_staging_pool.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/core/window_evict.hpp"
#include "strata/core/constraint_upload.hpp"
#include "strata/kernels/resident_plan_mirror.hpp"

#include "strata/core/plain_cpu.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/rad_reader.hpp"
#include "strata/artifact/safetensors_dir.hpp"
#include "strata/artifact/strata_manifest.hpp"
#include "strata/image/safetensors.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/rad_ops.hpp"
#include "strata/core/device.hpp"
#include "strata/core/link_probe.hpp"
#include "strata/core/split_predict.hpp"
#include "strata/core/split_role.hpp"
#include "strata/core/topology_probe.hpp"
#include "strata/core/twindex_capture.hpp"
#include "strata/program/split_rules.hpp"
#include "strata/core/expert_tier.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/pinned.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/wide_probe_cache.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/loop_ops.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/kv_i4r.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_tcq.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/loop_ops.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/yskn.hpp"
#include "strata/artifact/yskn.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/prompt_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/spec/copy_edit.hpp"
#include "strata/spec/spec_tree.hpp"
#include "strata/spec/window_hash.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/sampler_host.hpp"
#include "strata/kernels/draft_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/act_contract.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/platform/memory.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <numeric>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <set>
#include <tuple>
#include <type_traits>
#include <thread>
#include <utility>

namespace strata::core {
namespace {

namespace k = strata::kernels;

constexpr int kQ6K = 14;
constexpr int kQ80 = 8;
constexpr int kBF16 = 30;   // a BF16 file's projections: bf16_gemv_fp32_mmvf_multi on the FP32 rows
constexpr int kF32 = 0;
constexpr int kF16 = 1;

bool build_safetensors_expert_layout(const ModelSpec& s, std::string& err) {
    k::cpu::ExpertLayout lay{};
    const int64_t L = s.n_moe_layers();
    const int64_t E = s.n_expert;
    if (L <= 0 || E <= 0) {
        err = "plain model: safetensors model has no MoE layers";
        return false;
    }
    k::cpu::NativeFmt f{};
    if (!k::cpu::native_fmt(kBF16, kBF16, s.n_embd, s.n_ff_exp, f, err)) return false;
    lay.native = true;
    lay.n_layers = L;
    lay.n_expert = E;
    lay.fmt.assign((size_t) L, f);
    lay.bytes.assign((size_t) L, f.bytes);
    lay.offset.resize((size_t) L);
    for (int64_t l = 0; l < L; ++l)
        lay.offset[(size_t) l] = (uint64_t) l * (uint64_t) E * f.bytes;
    lay.block.clear();
    lay.block.reserve((size_t) L);
    for (int64_t l = 0; l < s.n_layer; ++l)
        if (s.layer_routes(l)) lay.block.push_back(l);
    lay.max_blob = f.bytes;
    lay.total = (uint64_t) L * (uint64_t) E * f.bytes;
    k::cpu::expert_layout_set(lay);
    return true;
}

/// ExpertSource backed by a mapped SafeTensorsDir (BF16 gate/up/down tensors per expert).
/// When host RAM permits, assembles all experts into one pinned (or pageable) arena for fast H2D / PCIe;
/// otherwise serves transient assembled blobs directly from the mapped safetensors shards.
class SafeTensorsExpertSource final : public ExpertSource {
public:
    bool open(artifact::SafeTensorsDir& dir, const ModelSpec& s, bool want_ram, std::string& err) {
        const auto& lay = k::cpu::expert_layout();
        n_layers_ = lay.n_layers;
        n_expert_ = lay.n_expert;
        if (n_layers_ <= 0 || n_expert_ <= 0 || lay.fmt.empty()) {
            err = "SafeTensorsExpertSource: invalid expert layout";
            return false;
        }
        const auto& f = lay.fmt[0];
        up_off_ = f.up_off;
        down_off_ = f.down_off;
        blob_bytes_ = f.bytes;
        gu_bytes_ = f.up_off;
        up_bytes_ = f.down_off - f.up_off;
        down_bytes_ = f.bytes - f.down_off;
        refs_.resize((size_t) (n_layers_ * n_expert_));
        try {
            for (int64_t ml = 0; ml < n_layers_; ++ml) {
                const int64_t blk = lay.block_of(ml);
                const std::string pfx = "model.layers." + std::to_string(blk) + ".mlp.experts.";
                for (int64_t e = 0; e < n_expert_; ++e) {
                    const std::string ep = pfx + std::to_string(e) + ".";
                    const auto vg = dir.view(ep + "gate_proj.weight", "BF16", {s.n_ff_exp, s.n_embd});
                    const auto vu = dir.view(ep + "up_proj.weight", "BF16", {s.n_ff_exp, s.n_embd});
                    const auto vd = dir.view(ep + "down_proj.weight", "BF16", {s.n_embd, s.n_ff_exp});
                    if (vg.bytes != gu_bytes_ || vu.bytes != up_bytes_ || vd.bytes != down_bytes_) {
                        err = "SafeTensorsExpertSource: byte size mismatch at " + ep;
                        return false;
                    }
                    refs_[(size_t) (ml * n_expert_ + e)] = Ref{vg.data, vu.data, vd.data};
                }
            }
        } catch (const std::exception& ex) {
            err = std::string("SafeTensorsExpertSource: ") + ex.what();
            return false;
        }
        if (want_ram) {
            const size_t total = (size_t) lay.total;
            strata::gpu::pin_reserve_take();
            void* p = nullptr;
            const bool pin_ok = strata::gpu::alloc_host(&p, total);
            strata::gpu::pin_reserve_release_soft();
            if (pin_ok && p != nullptr) {
                pinned_buf_ = static_cast<uint8_t*>(p);
                arena_base_ = pinned_buf_;
                is_pinned_ = true;
            } else {
                try {
                    pageable_buf_.resize(total);
                    arena_base_ = pageable_buf_.data();
                } catch (...) {
                    arena_base_ = nullptr;
                }
            }
            if (arena_base_ != nullptr) {
                const int64_t n_total = n_layers_ * n_expert_;
                const int nt = (int) std::max<unsigned>(1u, std::min<unsigned>(6u, std::thread::hardware_concurrency()));
                std::vector<std::thread> ts;
                ts.reserve((size_t) nt);
                for (int t = 0; t < nt; ++t) {
                    const int64_t i0 = n_total * t / nt;
                    const int64_t i1 = n_total * (t + 1) / nt;
                    ts.emplace_back([&, i0, i1] {
                        for (int64_t idx = i0; idx < i1; ++idx) {
                            const Ref& r = refs_[(size_t) idx];
                            uint8_t* dst = arena_base_ + (size_t) idx * blob_bytes_;
                            std::memcpy(dst, r.g, gu_bytes_);
                            std::memcpy(dst + up_off_, r.u, up_bytes_);
                            std::memcpy(dst + down_off_, r.d, down_bytes_);
                        }
                    });
                }
                for (auto& th : ts) th.join();
                return true;
            }
        }
        // Fallback: transient ring buffer for CPU pool / on-demand reads without duplicating 4.5 GiB in RAM.
        // Allocated lazily on first blob() call so full-VRAM resident runs spend 0 bytes / 0 ms here.
        ring_slots_ = 32;
        return true;
    }

    ~SafeTensorsExpertSource() override {
        if (pinned_buf_ != nullptr) {
            strata::gpu::free(pinned_buf_);
            pinned_buf_ = nullptr;
        }
    }

    const uint8_t* blob(int64_t layer, int64_t expert) override {
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return nullptr;
        const size_t idx = (size_t) (layer * n_expert_ + expert);
        reads_.fetch_add(1, std::memory_order_relaxed);
        if (arena_base_ != nullptr) return arena_base_ + idx * blob_bytes_;
        {
            std::lock_guard<std::mutex> lk(ring_mu_);
            if (ring_buf_.empty()) ring_buf_.resize((size_t) ring_slots_ * blob_bytes_);
        }
        const size_t slot = ring_next_.fetch_add(1, std::memory_order_relaxed) % (size_t) ring_slots_;
        uint8_t* dst = ring_buf_.data() + slot * blob_bytes_;
        const Ref& r = refs_[idx];
        std::memcpy(dst, r.g, gu_bytes_);
        std::memcpy(dst + up_off_, r.u, up_bytes_);
        std::memcpy(dst + down_off_, r.d, down_bytes_);
        return dst;
    }

    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override {
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_ || dst == nullptr) return false;
        const size_t idx = (size_t) (layer * n_expert_ + expert);
        if (arena_base_ != nullptr) {
            std::memcpy(dst, arena_base_ + idx * blob_bytes_, blob_bytes_);
            return true;
        }
        const Ref& r = refs_[idx];
        std::memcpy(dst, r.g, gu_bytes_);
        std::memcpy(dst + up_off_, r.u, up_bytes_);
        std::memcpy(dst + down_off_, r.d, down_bytes_);
        return true;
    }

    int64_t reads() const override { return reads_.load(std::memory_order_relaxed); }
    bool pinned(int64_t, int64_t) const override { return is_pinned_; }
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override {
        if (!is_pinned_ || arena_base_ == nullptr || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_)
            return nullptr;
        return arena_base_ + (size_t) (layer * n_expert_ + expert) * blob_bytes_;
    }
    bool transient(int64_t, int64_t) const override { return arena_base_ == nullptr; }

private:
    struct Ref { const uint8_t *g = nullptr, *u = nullptr, *d = nullptr; };
    int64_t n_layers_ = 0, n_expert_ = 0;
    size_t up_off_ = 0, down_off_ = 0, blob_bytes_ = 0, gu_bytes_ = 0, up_bytes_ = 0, down_bytes_ = 0;
    std::vector<Ref> refs_;
    uint8_t* pinned_buf_ = nullptr;
    std::vector<uint8_t> pageable_buf_;
    uint8_t* arena_base_ = nullptr;
    bool is_pinned_ = false;
    int64_t ring_slots_ = 0;
    std::mutex ring_mu_;
    std::vector<uint8_t> ring_buf_;
    std::atomic<size_t> ring_next_{0};
    std::atomic<int64_t> reads_{0};
};

// Matrices loaded by upload keep F16's exact values in F32; routed experts keep their file layout.
uint64_t uploaded_bytes(const TensorInfo& t) {
    const uint64_t bytes = tensor_payload_bytes(t);
    // The fused GDN beta/alpha is widened to F32 unless it is already BF16 or F32.
    if (t.name.find("ssm_beta_alpha.weight") != std::string::npos && t.type != kBF16 && t.type != kF32)
        return t.elements() * sizeof(float);
    return t.type == kF16 && t.shape.size() >= 2 && t.name.find("_exps.") == std::string::npos ? 2 * bytes : bytes;
}

bool mapped(size_t bytes, void** h, void** d) {
    if (!strata::gpu::alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return strata::gpu::device_pointer(d, *h);
}

// Whether the start's timings (the prompt attention's kernel, the experts' int8 rows) are left out: ROCm with the KV
// streamed (--kv-resident).  There a timing's buffers, allocated and freed, left a mapping a later kernel faulted on
// ("Page not present", llm-jp-4.1 int8 64K five starts of five; at 128K the start failed or hung) and without them
// it started every time (RX 9060 XT, ROCm 7.14, 2026-11-15); why is not known.  Without the stream the timings
// ran as they always had.  The untimed choices: the maker's attention, the int8 products at every size.
bool timings_left_out(bool kv_streams) {
    return kv_streams && Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_hip;
}

int clamp_loop_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, std::max(0, max_slot));
    return std::max(0, std::min(idx, cap));
}

bool json_find_val(const std::string& text, const std::string& key, size_t& pos) {
    const std::string pat = "\"" + key + "\"";
    size_t at = 0;
    while ((at = text.find(pat, at)) != std::string::npos) {
        size_t i = at + pat.size();
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) ++i;
        if (i < text.size() && text[i] == ':') {
            ++i;
            while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) ++i;
            pos = i;
            return true;
        }
        at += pat.size();
    }
    return false;
}

bool json_get_int(const std::string& text, const std::string& key, int& out) {
    size_t pos = 0;
    if (!json_find_val(text, key, pos)) return false;
    char* end = nullptr;
    const long v = std::strtol(text.c_str() + pos, &end, 10);
    if (end == text.c_str() + pos) return false;
    out = (int) v;
    return true;
}

bool json_get_float(const std::string& text, const std::string& key, float& out) {
    size_t pos = 0;
    if (!json_find_val(text, key, pos)) return false;
    char* end = nullptr;
    const double v = std::strtod(text.c_str() + pos, &end);
    if (end == text.c_str() + pos || !std::isfinite(v)) return false;
    out = (float) v;
    return true;
}

bool json_get_bool(const std::string& text, const std::string& key, bool& out) {
    size_t pos = 0;
    if (!json_find_val(text, key, pos)) return false;
    if (text.compare(pos, 4, "true") == 0) { out = true; return true; }
    if (text.compare(pos, 5, "false") == 0) { out = false; return true; }
    return false;
}

bool json_get_string(const std::string& text, const std::string& key, std::string& out) {
    size_t pos = 0;
    if (!json_find_val(text, key, pos) || pos >= text.size() || text[pos] != '"') return false;
    const size_t end = text.find('"', pos + 1);
    if (end == std::string::npos) return false;
    out = text.substr(pos + 1, end - pos - 1);
    return true;
}

uint64_t file_size_or_zero(const std::string& path) {
    if (path.empty()) return 0;
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    return ec ? 0 : (uint64_t) sz;
}

}  // namespace

void StepForm::init_probe(void* stream, const char* engine, bool dense, int64_t layers, int64_t width, int64_t kv_format) {
    if (probe_initialized_ || form_ != -1) return;
    probe_initialized_ = true;
    auto& queue = Runtime::get().stream(stream);
    const std::string key = std::string(engine) + ',' + tune_fields({dense, layers, width, kv_format});
    const TuneCache cache(queue);
    int64_t val[1]{};
    if (const auto found = cache.get("probe.step_form", key);
        found && parse_tune_fields(*found, val) && (val[0] == 0 || val[0] == 1)) form_ = (int) val[0];
    store_probe_ = [cache, key](int form) {
        cache.put("probe.step_form", key, std::to_string(form));
        cache.flush();
    };
}

void ShortPrefillGraphCache::init_probe(void* stream, const char* engine, bool dense, int64_t layers, int64_t width,
                                        int64_t kv_format) {
    if (probe_initialized_) return;
    probe_initialized_ = true;
    const int env = short_prefill_graph_env();
    if (env == 0) {
        form_ = 1;
        return;
    }
    if (hip_dynamic_queues_guard_blocks(stream, &hip_guard_logged_)) {
        form_ = 1;
        return;
    }
    if (env == 1) {
        form_ = 0;
        return;
    }
    if (form_ != -1) return;
    auto& queue = Runtime::get().stream(stream);
    const std::string key = std::string(engine) + ',' + tune_fields({dense, layers, width, kv_format});
    const TuneCache cache(queue);
    int64_t val[1]{};
    if (const auto found = cache.get("probe.short_prefill_graph", key);
        found && parse_tune_fields(*found, val) && (val[0] == 0 || val[0] == 1))
        form_ = (int) val[0];
    store_probe_ = [cache, key](int form) {
        cache.put("probe.short_prefill_graph", key, std::to_string(form));
        cache.flush();
    };
}

PlainModel::PlainModel() = default;

PlainModel::~PlainModel() {
    if (hash_file_ != nullptr) std::fclose(hash_file_);
    if (opt_.cpu && cpu_ != nullptr) {   // --device cpu: no GPU was opened, nothing of its to give back
        if (route_dump_ != nullptr) std::fclose(route_dump_);
        return;
    }
    next_.clear();   // the later stages read the root's experts and pool
    if (tp_degree_ > 1 && tp_rank_ == 0) {
        if (cs_ != nullptr) (void) strata::gpu::stream_sync(cs_);
        for (auto& peer : tp_peers_) {
            if (peer && peer->cs_ != nullptr) {
                const OnDevice on_p(peer->dev_);
                (void) strata::gpu::stream_sync(peer->cs_);
            }
        }
        if (tp_group_) {
            tp_group_->close();
            tp_group_.reset();
        }
        tp_peers_.clear();
    } else {
        tp_group_.reset();
    }
    const OnDevice on(dev_);
    if (vision_temp_buf_ != nullptr) {
        strata::gpu::free(vision_temp_buf_);
        vision_temp_buf_ = nullptr;
    }
    freeze_pool_.reset();   // before the copy sources or the compute stream leave
    if (complement_ != nullptr && root_ == this) complement_->set_foresight_swap(nullptr);
    disp_.fs = nullptr;
    fs_swap_.reset();
    if (mirror_table_d_ != nullptr) k::resident_plan_set_mirror(nullptr, nullptr);
    if (route_dump_ != nullptr && root_ == this) std::fclose(route_dump_);
    if (swap_cs_ != nullptr) strata::gpu::stream_sync(swap_cs_);
    if (cs_ != nullptr) strata::gpu::stream_sync(cs_);
    drop_short_prefill_graphs();
    strata::gpu::free(d_short_meta_);
    d_short_meta_ = nullptr;
    strata::gpu::free(h_short_meta_);
    h_short_meta_ = nullptr;
    kv_split_.free_all();
    ernie_.reset();
    suzume_.reset();
    loop_.reset();
    strata::gpu::free(tap_dev_);
    strata::gpu::free(ptap_dev_);
    for (auto* e : prompt_share_events_) if (e) strata::gpu::event_destroy(e);
    prompt_gemm_.reset();   // the products' state before the stream
    strata::gpu::free(prompt_host_);
    if (opt_.encoder)   // an encoder's prompt buffers are its own (encoder_buffers)
        for (uint8_t* p : prompt_dev_.at) strata::gpu::free(p);
    if (gemm_scratch_cap_elems_ > 0 || !prompt_dev_.at.empty())
        PrefillVramBudget::for_device(dev_).release(BudgetSlot::GemmScratch, cs_);
    for (auto* m : {&exec_, &sexec_})
        for (auto* g : *m) strata::gpu::graph_destroy(g);
    for (auto* m : {&segs_, &ssegs_})
        for (auto& v : *m)
            for (auto* g : v) strata::gpu::graph_destroy(g);
    for (auto* g : mexec_) strata::gpu::graph_destroy(g);
    for (auto* m : {&rexec_, &mrexec_})
        for (auto* g : *m) strata::gpu::graph_destroy(g);
    for (auto& v : msegs_)
        for (auto* g : v) strata::gpu::graph_destroy(g);
    for (auto* m : {&bexec_, &mbexec_})
        for (auto& [key, g] : *m) strata::gpu::graph_destroy(g);
    for (auto* m : {&bsegs_, &mbsegs_})
        for (auto& [key, v] : *m)
            for (auto* g : v) strata::gpu::graph_destroy(g);
    for (auto& h : helpers_) h.reset();   // (their streams before the memory below)
    for (size_t g = 0; n_snap_load_ >= 0 && g < gdn_snap_.size(); ++g)   // set_window_drafts' copies (not in allocs_)
        for (size_t t = (size_t) n_snap_load_; t < gdn_snap_[g].size(); ++t) {
            strata::gpu::free(gdn_snap_[g][t]);
            strata::gpu::free(conv_snap_[g][t]);
        }
    free_gdn_rec();
    strata::gpu::free(hist_dev_);
    twindex_.reset();
    for (void* p : allocs_) strata::gpu::free(p);
    for (void* p : {(void*) h_emb_, (void*) h_step_, (void*) h_pos_, (void*) h_out_, (void*) h_cand_, (void*) h_prob_,
                    (void*) h_nonfinite_, (void*) fill_tmp_, (void*) hand_host_, (void*) h_rroute_})
        strata::gpu::free(p);
    if (swap_ev_ != nullptr) strata::gpu::event_destroy(swap_ev_);
    for (auto* e : qsa_prof_win_ev_) if (e != nullptr) strata::gpu::event_destroy(e);
    for (auto& arr : qsa_prof_layer_ev_)
        for (auto* e : arr) if (e != nullptr) strata::gpu::event_destroy(e);
    if (swap_cs_ != nullptr) strata::gpu::stream_destroy(swap_cs_);
    if (cs_ != nullptr) strata::gpu::stream_destroy(cs_);
    src_own_.reset();   // release mapped pointers into st_dir_ before st_dir_ closes
}

// ---- .yskn matrices (strata/artifact/yskn.hpp, strata/kernels/yskn.hpp)

namespace {

// The .yskn's name of a GGUF matrix (YASAKANI's engine35.cpp names, llama.cpp's qwen35 ones), and how the GDN's V heads
// lie: 0 as they are, 1 the rows past q and k grouped (in_proj_qkv), 2 every row grouped (in_proj_z), 3 the columns
// grouped (out_proj).  llama.cpp's converter puts the V heads in tiled order (_LinearAttentionVReorderBase); YASAKANI
// keeps Hugging Face's grouped order, and the rotations mix the rows of a 512-block, so the order is mapped at the
// product's input or output instead of moving the codes.
bool yskn_name(const std::string& gguf, std::string& out, int& vorder) {
    vorder = 0;
    if (gguf == "output.weight") { out = "lm_head"; return true; }
    if (gguf.rfind("blk.", 0) != 0) return false;
    const size_t dot = gguf.find('.', 4);
    if (dot == std::string::npos) return false;
    const std::string l = gguf.substr(4, dot - 4), w = gguf.substr(dot + 1);
    static const struct { const char* g; const char* y; int v; } kMap[] = {
        {"attn_q.weight", "self_attn.q_proj", 0},       {"attn_k.weight", "self_attn.k_proj", 0},
        {"attn_v.weight", "self_attn.v_proj", 0},       {"attn_output.weight", "self_attn.o_proj", 0},
        {"attn_qkv.weight", "linear_attn.in_proj_qkv", 1}, {"attn_gate.weight", "linear_attn.in_proj_z", 2},
        {"ssm_out.weight", "linear_attn.out_proj", 3},  {"ffn_gate.weight", "mlp.gate_proj", 0},
        {"ffn_up.weight", "mlp.up_proj", 0},            {"ffn_down.weight", "mlp.down_proj", 0},
    };
    for (const auto& e : kMap)
        if (w == e.g) {
            out = "layers." + l + "." + e.y;
            vorder = e.v;
            return true;
        }
    return false;
}

// the work-items a row's columns are divided among: enough rows x workers to fill the device (its compute units times
// 256 lanes), clamped to 1 .. G (workers split the 512-groups unevenly when G is not divisible); XESTRATA_YSKN_WORKERS
// fixes it.  The load's upload and the VRAM estimate (auto_gpu_layers) ask the same question of the same device.
int yskn_workers(int rows, int cols, int64_t lanes) {
    const int G = cols / strata::yskn::kGroup;
    int want = (int) std::max<int64_t>(1, (lanes + rows - 1) / rows);
    if (const char* e = strata::env_get("YSKN_WORKERS"); e != nullptr) {
        char* end = nullptr;
        long v = std::strtol(e, &end, 10);
        if (end != e && v > 0) want = (int) std::min<long>(v, G);
    }
    return std::clamp(want, 1, G);
}

int64_t yskn_prompt_rows_for(uint64_t total_b) {
    return total_b > 0 && total_b <= (14ull << 30) ? 512 : kYsknPromptRows;
}

// the prompt scratch's three buffers (prompt_yskn, yskn_scratch): the FP16 matrix of the largest matrix but the head,
// the rotated input rows of the widest one, the rotated output rows of the tallest one (`prompt_rows` rows; the head
// takes the decode's product).  From the container's header, so the VRAM estimate (auto_gpu_layers, before the upload)
// and the load's allocation take the same bytes
void yskn_prompt_sizes(const strata::yskn::Container& c, int64_t prompt_rows, size_t& w16, size_t& x16, size_t& yrot) {
    size_t wmax = 0, cmax = 0, rmax = 0;
    for (const strata::yskn::TensorDesc& t : c.tensors()) {
        if (t.role == "embedding" || t.name == "lm_head") continue;
        wmax = std::max(wmax, (size_t) t.physical_rows * t.cols);
        cmax = std::max(cmax, (size_t) t.cols);
        rmax = std::max(rmax, (size_t) t.physical_rows);
    }
    w16 = wmax * 2;
    x16 = (size_t) prompt_rows * cmax * 2;
    yrot = (size_t) prompt_rows * rmax * 4;
}

}  // namespace

bool PlainModel::open_yskn(std::string& err) {
    const MetaValue* mv = model_->meta().get("xestrata.yskn.file");
    if (mv == nullptr || mv->type != MetaType::STRING || mv->s.empty()) return true;
    const std::string path = (std::filesystem::path(opt_.gguf).parent_path() / mv->s).string();
    try {
        yskn_ = std::make_unique<strata::yskn::Container>(path);
    } catch (const std::exception& e) {
        err = std::string("plain model: ") + e.what();
        return false;
    }
    const strata::yskn::ModelDesc& d = yskn_->model();
    if (d.arch != "qwen3_5" || spec_.arch != ModelArch::Qwen35 || d.hidden != spec_.n_embd || d.layers != spec_.n_layer ||
        d.ffn != spec_.n_ff) {
        err = "plain model: " + path + " is another model than its skeleton (" + d.arch + ", hidden " +
              std::to_string(d.hidden) + ", " + std::to_string(d.layers) + " layers)";
        return false;
    }
    if (opt_.cpu || opt_.encoder) {
        err = "plain model: a .yskn model runs on the GPU, as a chat model (no --device cpu or encoder)";
        return false;
    }
    std::fprintf(stderr, "xestrata plain: the matrices from %s (%zu coded)\n", path.c_str(), yskn_->tensors().size());
    return true;
}

bool PlainModel::upload_yskn(const std::string& name, W& w, std::string& err) {
    std::string yn;
    int vorder = 0;
    if (!yskn_name(name, yn, vorder)) return false;
    const strata::yskn::TensorDesc* t = yskn_->find_tensor(yn);
    if (t == nullptr) return false;
    if (t->role == "embedding") {
        err = "plain model: " + yn + " is an embedding table, not a matrix";
        return false;
    }
    auto dev = std::make_unique<k::YsknDev>();
    k::YsknDev& d = *dev;
    d.rows = t->physical_rows;
    d.rows_used = t->rows;
    d.cols = t->cols;
    d.bits = t->bits;
    std::vector<uint16_t> lut8;
    std::vector<float> tau;
    std::vector<int32_t> perm;
    try {
        strata::yskn::lut8_tau(*yskn_, *t, lut8, tau);
        if (vorder != 0) {   // grouped (k head, v per k, dim) -> tiled (v per k, k head, dim): llama.cpp's index map
            const int64_t nk = spec_.ssm_n_group, nv = spec_.ssm_dt_rank, dv = spec_.ssm_d_inner / nv,
                          vpk = nv / nk, qk = 2 * nk * spec_.ssm_d_state;
            const int64_t n = vorder == 3 ? d.cols : d.rows_used, base = vorder == 1 ? qk : 0;
            if (nv % nk != 0 || n - base != nv * dv) {
                err = "plain model: " + yn + "'s V heads are not the GDN's (" + std::to_string(n) + " rows)";
                return false;
            }
            perm.resize((size_t) n);
            for (int64_t i = 0; i < n; ++i) perm[(size_t) i] = (int32_t) i;
            for (int64_t i = 0; i < nk; ++i)
                for (int64_t j = 0; j < vpk; ++j)
                    for (int64_t c = 0; c < dv; ++c)
                        perm[(size_t) (base + (i * vpk + j) * dv + c)] = (int32_t) (base + (j * nk + i) * dv + c);
        }
        std::vector<uint32_t> words = strata::yskn::device_order(*yskn_, *t);
        d.lno_packed =
            strata::kernels::yskn_pack_lno_if_preferred(words.data(), words.size(), d.rows, d.cols, d.bits, cs_);
        auto put = [&](const void* src, size_t bytes) -> void* {
            void* p = strata::gpu::alloc_device(bytes);
            if (p == nullptr) return nullptr;
            allocs_.push_back(p);
            return strata::gpu::copy(p, src, bytes) ? p : nullptr;
        };
        auto get_signs = [&](const strata::yskn::RotDesc& rot, int len) -> const int8_t* {
            const auto key = std::make_tuple(rot.rule, rot.sign_seed, rot.sign_offset, len);
            if (const auto it = yskn_signs_.find(key); it != yskn_signs_.end()) return it->second;
            const std::vector<int8_t> s = strata::yskn::sign_stream(rot.rule, rot.sign_seed, rot.sign_offset, (size_t) len);
            const auto* p = static_cast<const int8_t*>(put(s.data(), s.size()));
            if (p != nullptr) yskn_signs_.emplace(key, p);
            return p;
        };
        d.words = static_cast<const uint32_t*>(put(words.data(), words.size() * 4));
        d.lut8 = static_cast<const uint16_t*>(put(lut8.data(), lut8.size() * 2));
        d.lut16 = static_cast<const uint16_t*>(put(yskn_->lut16(*t), (size_t) strata::yskn::kStates * 4));
        d.tau = static_cast<const float*>(put(tau.data(), tau.size() * 4));
        d.scale16 = static_cast<const uint16_t*>(put(yskn_->scale16(*t), (size_t) d.rows * 2));
        d.sign_in = get_signs(t->rot_in, d.cols);
        const bool ok_out = !t->has_rot_out || (d.sign_out = get_signs(t->rot_out, d.rows)) != nullptr;
        bool ok_perm = true;
        if (!perm.empty()) {
            const int32_t* p = nullptr;
            if (const auto it = yskn_perms_.find(vorder); it != yskn_perms_.end()) {
                p = it->second;
            } else {
                p = static_cast<const int32_t*>(put(perm.data(), perm.size() * 4));
                if (p != nullptr) yskn_perms_.emplace(vorder, p);
            }
            ok_perm = p != nullptr;
            (vorder == 3 ? d.perm_in : d.perm_out) = p;
        }
        if (!d.words || !d.lut8 || !d.lut16 || !d.tau || !d.scale16 || !d.sign_in || !ok_out || !ok_perm) {
            err = "plain model: no VRAM for " + yn + " (" + strata::gpu::last_error() + ")";
            return false;
        }
    } catch (const std::exception& e) {
        err = "plain model: " + yn + ": " + e.what();
        return false;
    }
    // the work-items a row's columns are divided among (yskn_workers): the device's lanes from its compute units
    const int64_t lanes =
        (int64_t) Runtime::get().stream(cs_).get_device().get_info<sycl::info::device::max_compute_units>() * 256;
    d.n_workers = yskn_workers(d.rows, d.cols, lanes);
    w.type = -1;   // no GGUF type: every reader of w checks yk first
    w.data = d.words;
    w.n_in = d.cols;
    w.n_out = d.rows_used;
    w.hdmd_block = 0;
    w.hdmd_signs = nullptr;
    w.hdmd_gdn_v_perm = false;
    w.yk = dev.get();
    yskn_devs_.push_back(std::move(dev));
    return true;
}

bool PlainModel::yskn_scratch(std::string& err) {
    if (yskn_devs_.empty()) return true;
    size_t bytes = 0;
    for (const auto& d : yskn_devs_) bytes = std::max(bytes, k::yskn_scratch_bytes(*d, opt_.max_t));
    // the prompt's scratch too, taken here (not at the first prompt): the VRAM the load leaves for the K/V pool and
    // the context's guidance (auto_gpu_layers counts the same bytes) must not hold it
    size_t fb = 0, tb = 0;
    strata::gpu::mem_info(&fb, &tb);
    yskn_prompt_rows_ = yskn_prompt_rows_for(tb);
    size_t w16 = 0, x16 = 0, yrot = 0;
    yskn_prompt_sizes(*yskn_, yskn_prompt_rows_, w16, x16, yrot);
    auto take = [&](size_t b) -> void* {
        void* p = strata::gpu::alloc_device(b);
        if (p != nullptr) allocs_.push_back(p);
        return p;
    };
    yskn_scratch_ = take(bytes);
    yskn_w16_ = static_cast<uint16_t*>(take(w16));
    yskn_x16_ = static_cast<uint16_t*>(take(x16));
    yskn_yrot_ = static_cast<float*>(take(yrot));
    if (yskn_scratch_ == nullptr || yskn_w16_ == nullptr || yskn_x16_ == nullptr || yskn_yrot_ == nullptr) {
        err = "plain model: no VRAM for the .yskn products' scratch";
        return false;
    }
    return true;
}

namespace {

bool rad_meta_i64(const strata::rad::RadReader& rd, std::initializer_list<const char*> keys, int64_t& out) {
    for (const char* k : keys) {
        if (rd.get_i(k, out)) return true;
        double d = 0.0;
        if (rd.get_f(k, d)) {
            out = (int64_t) std::llround(d);
            return true;
        }
    }
    return false;
}

bool rad_meta_f64(const strata::rad::RadReader& rd, std::initializer_list<const char*> keys, double& out) {
    for (const char* k : keys) {
        if (rd.get_f(k, out)) return true;
        int64_t iv = 0;
        if (rd.get_i(k, iv)) {
            out = (double) iv;
            return true;
        }
    }
    return false;
}

std::vector<std::string> rad_split_ws(const char* s) {
    std::vector<std::string> out;
    if (s == nullptr) return out;
    std::istringstream iss(s);
    std::string tok;
    while (iss >> tok) out.push_back(tok);
    return out;
}

bool read_rad_model_spec(const strata::rad::RadReader& rd, ModelSpec& s, bool& zero_centered_norm, std::string& err) {
    s = ModelSpec{};
    zero_centered_norm = false;
    const std::string arch_id(rd.arch_id());
    const char* mt = rd.get_s("text_config.model_type", rd.get_s("model_type", ""));
    const std::string mtype = mt != nullptr ? std::string(mt) : std::string();

    // Inkling-2-Mini's looped MoE (.rad arch "inkling2"): the whole shape, loop core and expert tiers are read by
    // plain_loop.cpp's rad_loop_spec / load_loop, not the dense path.  Recognise it here so load() dispatches there.
    if (arch_id == "inkling2" || mtype == "inkling2_loop" || mtype == "inkling2_loop_text") {
        s.arch = ModelArch::Inkling2Loop;
        s.arch_name = "inkling2_loop";
        return true;
    }

    int64_t n_exp = 0;
    rad_meta_i64(rd, {"n_expert", "text_config.num_experts", "num_experts"}, n_exp);
    if (n_exp > 0) {
        err = "plain model: .rad MoE container (" + arch_id + ", " + std::to_string(n_exp) +
              " experts) is not wired to dense PlainModel yet";
        return false;
    }

    if (arch_id == "qwen35" || mtype == "qwen3_5" || mtype == "qwen3_5_text") {
        s.arch = ModelArch::Qwen35;
        s.arch_name = "qwen35";
        zero_centered_norm = true;
    } else if (arch_id == "qwen3" || mtype == "qwen3") {
        s.arch = ModelArch::Qwen3;
        s.arch_name = "qwen3";
        zero_centered_norm = false;
    } else {
        err = "plain model: unsupported .rad architecture '" + arch_id + "' (model_type='" + mtype + "')";
        return false;
    }

    if (!rad_meta_i64(rd, {"n_layers", "text_config.num_hidden_layers", "num_hidden_layers"}, s.n_layer) ||
        !rad_meta_i64(rd, {"n_embd", "text_config.hidden_size", "hidden_size"}, s.n_embd) ||
        !rad_meta_i64(rd, {"n_head", "text_config.num_attention_heads", "num_attention_heads"}, s.n_head) ||
        !rad_meta_i64(rd, {"n_ff", "text_config.intermediate_size", "intermediate_size"}, s.n_ff) ||
        s.n_layer <= 0 || s.n_embd <= 0 || s.n_head <= 0 || s.n_ff <= 0) {
        err = "plain model: .rad metadata is missing required model dimensions";
        return false;
    }
    int64_t nkv = s.n_head;
    rad_meta_i64(rd, {"n_head_kv", "text_config.num_key_value_heads", "num_key_value_heads"}, nkv);
    int64_t hd = s.n_embd / s.n_head;
    rad_meta_i64(rd, {"head_dim", "text_config.head_dim"}, hd);
    s.key_length = hd;
    s.value_length = hd;

    s.context_length = 32768;
    rad_meta_i64(rd, {"n_ctx_train", "text_config.max_position_embeddings", "max_position_embeddings"},
                 s.context_length);
    s.rms_eps = 1e-6;
    rad_meta_f64(rd, {"rms_eps", "text_config.rms_norm_eps", "rms_norm_eps"}, s.rms_eps);
    s.rope_base = 1000000.0;
    rad_meta_f64(rd, {"rope_theta", "text_config.rope_parameters.rope_theta", "rope_parameters.rope_theta"},
                 s.rope_base);
    double prf = 1.0;
    rad_meta_f64(rd, {"text_config.partial_rotary_factor", "partial_rotary_factor",
                      "text_config.rope_parameters.partial_rotary_factor", "rope_parameters.partial_rotary_factor"},
                 prf);
    s.rope_dims = (prf > 0.0 && prf < 1.0) ? (int64_t) std::llround((double) hd * prf) : hd;

    if (const char* ms = rd.get_s("text_config.rope_parameters.mrope_section",
                                  rd.get_s("rope_parameters.mrope_section", nullptr));
        ms != nullptr) {
        for (const std::string& tok : rad_split_ws(ms)) {
            char* end = nullptr;
            const long long v = std::strtoll(tok.c_str(), &end, 10);
            if (end != tok.c_str() && v > 0) s.rope_sections.push_back((int64_t) v);
        }
    }

    s.n_head_kv.assign((size_t) s.n_layer, nkv);
    s.swa.assign((size_t) s.n_layer, false);
    s.recurrent.assign((size_t) s.n_layer, false);

    if (s.arch == ModelArch::Qwen35) {
        const char* lt = rd.get_s("text_config.layer_types", rd.get_s("layer_types", nullptr));
        const std::vector<std::string> ltypes = rad_split_ws(lt);
        int64_t full_iv = 4;
        rad_meta_i64(rd, {"text_config.full_attention_interval", "full_attention_interval"}, full_iv);
        s.full_attention_interval = full_iv;
        for (int64_t l = 0; l < s.n_layer; ++l) {
            if ((size_t) l < ltypes.size()) {
                s.recurrent[(size_t) l] = (ltypes[(size_t) l] == "linear_attention");
            } else {
                s.recurrent[(size_t) l] = full_iv > 0 ? (((l + 1) % full_iv) != 0) : false;
            }
        }
        s.ssm_d_conv = 4;
        s.ssm_d_state = 128;
        s.ssm_n_group = 16;
        s.ssm_dt_rank = 48;
        int64_t v_hd = 128;
        rad_meta_i64(rd, {"text_config.linear_conv_kernel_dim", "linear_conv_kernel_dim"}, s.ssm_d_conv);
        rad_meta_i64(rd, {"text_config.linear_key_head_dim", "linear_key_head_dim"}, s.ssm_d_state);
        rad_meta_i64(rd, {"text_config.linear_num_key_heads", "linear_num_key_heads"}, s.ssm_n_group);
        rad_meta_i64(rd, {"text_config.linear_num_value_heads", "linear_num_value_heads"}, s.ssm_dt_rank);
        rad_meta_i64(rd, {"text_config.linear_value_head_dim", "linear_value_head_dim"}, v_hd);
        s.ssm_d_inner = s.ssm_dt_rank * v_hd;
    }
    return true;
}

uint64_t rad_repacked_entry_bytes(const strata::rad::RadReader& rd, const strata::rad::RadFileEntry& e) {
    const strata::rad::RadEncoding& enc = rd.encoding(e);
    int64_t rows = 0, cols = 0;
    strata::rad::rad_enc_view(e.rank, e.shape, rows, cols);
    if (strata::rad::rad_enc_is(enc, "plain")) {
        const uint32_t dt = enc.plane[0].dtype;
        if (dt == strata::rad::kRadBf16 && e.rank >= 2) return (uint64_t) rows * (uint64_t) cols * 2u;
        return (uint64_t) rows * (uint64_t) cols * 4u;
    }
    strata::kernels::iqr::Form f{};
    if (!strata::kernels::iqr::classify_encoding(enc, f, rd.family(), nullptr)) return e.bytes;
    return strata::kernels::iqr::repacked_codes_bytes(f, (int) rows, (int) cols) +
           strata::kernels::iqr::repacked_scale_bytes(f, (int) rows, (int) cols) +
           strata::kernels::iqr::repacked_scale2_bytes(f, (int) rows, (int) cols) +
           strata::kernels::iqr::repacked_aux_bytes(f, (int) rows, (int) cols);
}

}  // namespace

bool PlainModel::open_rad(std::string& err) {
    rad_ = std::make_unique<strata::rad::RadReader>();
    if (!rad_->open(opt_.gguf, err)) {
        rad_.reset();
        return false;
    }
    if (rad_->is_mix_v2()) {
        err = "plain model: MIX2 v2 container '" + opt_.gguf +
              "' requires the qwen4exp MixLoader path (--native)";
        rad_.reset();
        return false;
    }
    if (!read_rad_model_spec(*rad_, spec_, rad_zero_centered_norm_, err)) {
        rad_.reset();
        return false;
    }
    if (opt_.cpu || opt_.encoder) {
        err = "plain model: a .rad model runs on the GPU as a chat model (no --device cpu or encoder)";
        rad_.reset();
        return false;
    }
    std::fprintf(stderr, "xestrata plain: .rad v2 container %s (arch=%s, quant=%s, %zu entries)\n", opt_.gguf.c_str(),
                 std::string(rad_->arch_id()).c_str(), std::string(rad_->quant()).c_str(), rad_->entry_count());
    return true;
}

bool PlainModel::upload_rad_f32(const std::string& name, uint64_t elements, const float*& out, std::string& err,
                                float add_offset, bool neg_exp) {
    const strata::rad::RadFileEntry* e = rad_->find(name);
    if (e == nullptr) {
        err = "plain model: .rad missing tensor " + name;
        return false;
    }
    const strata::rad::RadEncoding& enc = rad_->encoding(*e);
    if (!strata::rad::rad_enc_is(enc, "plain")) {
        err = "plain model: .rad tensor " + name + " is not plain (" + strata::rad::rad_enc_format(enc) + ")";
        return false;
    }
    uint64_t count = 1;
    for (uint32_t d = 0; d < e->rank; ++d) count *= (uint64_t) e->shape[d];
    if (count != elements) {
        err = "plain model: .rad tensor " + name + " has " + std::to_string(count) + " elements, expected " +
              std::to_string(elements);
        return false;
    }
    const uint32_t dt = enc.plane[0].dtype;
    const uint8_t* raw = rad_->plane_data(*e, 0);
    std::vector<float> vals((size_t) elements);
    if (dt == strata::rad::kRadF32) {
        std::memcpy(vals.data(), raw, (size_t) elements * sizeof(float));
    } else if (dt == strata::rad::kRadBf16) {
        const auto* h = reinterpret_cast<const uint16_t*>(raw);
        for (uint64_t i = 0; i < elements; ++i) vals[(size_t) i] = k::f32_from_bf16(h[i]);
    } else {
        err = "plain model: .rad tensor " + name + " has unsupported dtype " + strata::rad::rad_dtype_name(dt);
        return false;
    }
    if (neg_exp) {
        for (float& v : vals) v = -std::exp(v);
    } else if (add_offset != 0.0f) {
        for (float& v : vals) v += add_offset;
    }
    void* d = nullptr;
    if (!strata::gpu::alloc_device(&d, (size_t) elements * sizeof(float))) {
        err = "plain model: no VRAM for .rad tensor " + name;
        return false;
    }
    allocs_.push_back(d);
    if (!strata::gpu::copy(d, vals.data(), (size_t) elements * sizeof(float))) {
        err = "plain model: uploading .rad tensor " + name + " failed";
        return false;
    }
    rad_->drop_cache(e->offset, e->bytes);
    out = static_cast<const float*>(d);
    return true;
}

bool PlainModel::upload_rad(const std::string& name, W& w, std::string& err, bool optional) {
    const strata::rad::RadFileEntry* e = rad_->find(name);
    if (e == nullptr) {
        if (optional) return true;
        err = "plain model: .rad missing matrix " + name;
        return false;
    }
    const strata::rad::RadEncoding& enc = rad_->encoding(*e);
    int64_t rows = 0, cols = 0;
    strata::rad::rad_enc_view(e->rank, e->shape, rows, cols);
    if (strata::rad::rad_enc_is(enc, "plain")) {
        const uint32_t dt = enc.plane[0].dtype;
        const uint8_t* raw = rad_->plane_data(*e, 0);
        const size_t bytes = (size_t) rad_->plane(*e, 0).bytes;
        if (dt != strata::rad::kRadBf16 && dt != strata::rad::kRadF32) {
            err = "plain model: .rad plain matrix " + name + " has unsupported dtype " + strata::rad::rad_dtype_name(dt);
            return false;
        }
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, bytes)) {
            err = "plain model: no VRAM for .rad matrix " + name;
            return false;
        }
        allocs_.push_back(d);
        if (!strata::gpu::copy(d, raw, bytes)) {
            err = "plain model: uploading .rad matrix " + name + " failed";
            return false;
        }
        rad_->drop_cache(e->offset, e->bytes);
        w = W{};
        w.data = d;
        w.type = dt == strata::rad::kRadBf16 ? kBF16 : kF32;
        w.n_in = (int) cols;
        w.n_out = (int) rows;
        weight_at_.push_back(d);
        weight_bytes_.push_back(bytes);
        return true;
    }

    namespace iq = strata::kernels::iqr;
    iq::Form form{};
    int r_i = 0, c_i = 0;
    iq::CanonicalPlanes src{};
    if (!iq::extract_canonical_planes(*rad_, *e, form, r_i, c_i, src, &err)) {
        err = "plain model: .rad " + name + ": " + err;
        return false;
    }
    const size_t cb = iq::repacked_codes_bytes(form, r_i, c_i);
    const size_t sb = iq::repacked_scale_bytes(form, r_i, c_i);
    const size_t s2b = (form.scale == iq::ScaleKind::RowF32 && src.col_factor == nullptr)
                           ? 0u
                           : iq::repacked_scale2_bytes(form, r_i, c_i);
    const size_t ab = iq::repacked_aux_bytes(form, r_i, c_i);

    std::vector<uint8_t> h_codes(cb), h_scale(sb), h_scale2(s2b), h_aux(ab);
    if (!iq::repack_weight(form, r_i, c_i, src, h_codes.data(), cb, h_scale.data(), sb,
                           s2b > 0 ? h_scale2.data() : nullptr, s2b, ab > 0 ? h_aux.data() : nullptr, ab, &err)) {
        err = "plain model: .rad repack " + name + ": " + err;
        return false;
    }
    rad_->drop_cache(e->offset, e->bytes);

    auto put = [&](const void* p, size_t n) -> void* {
        if (n == 0) return nullptr;
        void* d = strata::gpu::alloc_device(n);
        if (d == nullptr) return nullptr;
        allocs_.push_back(d);
        if (!strata::gpu::copy(d, p, n)) return nullptr;
        weight_at_.push_back(d);
        weight_bytes_.push_back(n);
        return d;
    };

    auto dev = std::make_unique<iq::WeightDev>();
    dev->form = form;
    dev->rows = r_i;
    dev->cols = c_i;
    dev->codes = static_cast<const uint8_t*>(put(h_codes.data(), cb));
    dev->scale = put(h_scale.data(), sb);
    if (s2b > 0) dev->scale2 = put(h_scale2.data(), s2b);
    if (ab > 0) {
        void* da = put(h_aux.data(), ab);
        if (da == nullptr) {
            err = "plain model: no VRAM for .rad aux of " + name;
            return false;
        }
        if (form.kind == iq::Kind::Zero) dev->zeros = static_cast<const uint8_t*>(da);
        else dev->lut = static_cast<const int8_t*>(da);
    }
    if (dev->codes == nullptr || dev->scale == nullptr || (s2b > 0 && dev->scale2 == nullptr)) {
        err = "plain model: no VRAM for .rad matrix " + name + " (" + strata::gpu::last_error() + ")";
        return false;
    }
    if (form.rotated && form.scale == iq::ScaleKind::U8Group256RowBf16) iqr_act_mode_ = 1;

    w = W{};
    w.data = dev->codes;
    w.type = -1;
    w.n_in = c_i;
    w.n_out = r_i;
    w.iq = dev.get();
    iqr_devs_.push_back(std::move(dev));
    return true;
}

bool PlainModel::load_rad_embedding(std::string& err) {
    const strata::rad::RadFileEntry* e = rad_->find("token_embd.weight");
    if (e == nullptr) {
        err = "plain model: .rad missing token_embd.weight";
        return false;
    }
    int64_t rows = 0, cols = 0;
    strata::rad::rad_enc_view(e->rank, e->shape, rows, cols);
    if (cols != spec_.n_embd || rows <= 0) {
        err = "plain model: .rad token_embd.weight shape mismatch";
        return false;
    }
    n_vocab_ = rows;
    const strata::rad::RadEncoding& enc = rad_->encoding(*e);
    if (strata::rad::rad_enc_is(enc, "plain")) {
        const uint32_t dt = enc.plane[0].dtype;
        if (dt == strata::rad::kRadBf16) {
            emb_type_ = kBF16;
            emb_row_ = (size_t) spec_.n_embd * 2u;
        } else if (dt == strata::rad::kRadF32) {
            emb_type_ = kF32;
            emb_row_ = (size_t) spec_.n_embd * 4u;
        } else {
            err = "plain model: .rad plain token_embd.weight has unsupported dtype";
            return false;
        }
        emb_ = rad_->plane_data(*e, 0);
        return true;
    }

    namespace iq = strata::kernels::iqr;
    iq::Form form{};
    int r_i = 0, c_i = 0;
    iq::CanonicalPlanes src{};
    if (!iq::extract_canonical_planes(*rad_, *e, form, r_i, c_i, src, &err)) {
        err = "plain model: .rad token_embd.weight: " + err;
        return false;
    }
    rad_emb_ = std::make_unique<iq::WeightDev>();
    rad_emb_->form = form;
    rad_emb_->rows = r_i;
    rad_emb_->cols = c_i;
    rad_emb_->codes = src.codes;
    rad_emb_->scale = src.scale;
    rad_emb_->scale2 = (form.scale == iq::ScaleKind::RowF32) ? static_cast<const void*>(src.col_factor) : src.scale2;
    rad_emb_->lut = src.table;
    rad_emb_->zeros = src.zero;
    emb_ = nullptr;
    emb_type_ = -1;
    emb_row_ = 0;
    return true;
}

bool PlainModel::load_rad_head(std::string& err) {
    const float wadd = rad_zero_centered_norm_ ? 1.0f : 0.0f;
    if (!upload_rad_f32("output_norm.weight", (uint64_t) spec_.n_embd, out_norm_, err, wadd)) return false;
    if (opt_.encoder) return true;

    namespace iq = strata::kernels::iqr;
    int n_cls = 0;
    iq::VheadDev vh{};
    vh.n_vocab = (int) n_vocab_;
    vh.vocab_offset = 0;
    vh.cols = (int) spec_.n_embd;
    for (int b = 2; b <= 7; ++b) {
        const std::string wn = "output.k" + std::to_string(b) + ".weight";
        const std::string in = "output.k" + std::to_string(b) + ".ids";
        if (rad_->find(wn) == nullptr) continue;
        W cw{};
        if (!upload_rad(wn, cw, err)) return false;
        if (cw.iq == nullptr || cw.n_in != spec_.n_embd) {
            err = "plain model: .rad vhead class " + wn + " is not IQR or wrong width";
            return false;
        }
        const strata::rad::RadFileEntry* ie = rad_->find(in);
        if (ie == nullptr || rad_->plane(*ie, 0).bytes != (uint64_t) cw.n_out * sizeof(int32_t)) {
            err = "plain model: .rad vhead ids " + in + " missing or wrong size";
            return false;
        }
        void* d_ids = strata::gpu::alloc_device((size_t) cw.n_out * sizeof(int32_t));
        if (d_ids == nullptr || !strata::gpu::copy(d_ids, rad_->plane_data(*ie, 0), (size_t) cw.n_out * sizeof(int32_t))) {
            err = "plain model: uploading " + in + " failed";
            return false;
        }
        allocs_.push_back(d_ids);
        rad_->drop_cache(ie->offset, ie->bytes);
        vh.classes[n_cls].weight = *cw.iq;
        vh.classes[n_cls].ids = static_cast<const int32_t*>(d_ids);
        ++n_cls;
    }
    if (n_cls > 0) {
        vh.n_classes = n_cls;
        if (const strata::rad::RadFileEntry* ve = rad_->find("output.vrow");
            ve != nullptr && rad_->plane(*ve, 0).bytes == (uint64_t) n_vocab_ * sizeof(int32_t)) {
            void* d_vrow = strata::gpu::alloc_device((size_t) n_vocab_ * sizeof(int32_t));
            if (d_vrow == nullptr ||
                !strata::gpu::copy(d_vrow, rad_->plane_data(*ve, 0), (size_t) n_vocab_ * sizeof(int32_t))) {
                err = "plain model: uploading output.vrow failed";
                return false;
            }
            allocs_.push_back(d_vrow);
            rad_->drop_cache(ve->offset, ve->bytes);
            rad_vrow_ = static_cast<const int32_t*>(d_vrow);
            vh.vrow = rad_vrow_;
        }
        rad_vhead_ = std::make_unique<iq::VheadDev>(vh);
        head_ = W{};
        head_.type = -1;
        head_.n_in = (int) spec_.n_embd;
        head_.n_out = (int) n_vocab_;
        return true;
    }

    if (!upload_rad("output.weight", head_, err)) return false;
    if (head_.n_in != spec_.n_embd || head_.n_out != n_vocab_) {
        err = "plain model: .rad output.weight shape mismatch";
        return false;
    }
    return true;
}

bool PlainModel::load_block_rad(int64_t l, Block& b, std::string& err) {
    const ModelSpec& s = spec_;
    const uint64_t N = (uint64_t) s.n_embd;
    const float wadd = rad_zero_centered_norm_ ? 1.0f : 0.0f;
    const std::string p = "blk." + std::to_string(phys_layer_of(l)) + ".";
    const std::string ffn_norm_name =
        rad_->find(p + "ffn_norm.weight") != nullptr ? (p + "ffn_norm.weight") : (p + "post_attention_norm.weight");
    if (!upload_rad_f32(p + "attn_norm.weight", N, b.attn_norm, err, wadd) ||
        !upload_rad_f32(ffn_norm_name, N, b.post_norm, err, wadd))
        return false;

    if (b.recurrent) {
        const uint64_t C = (uint64_t) (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner);
        const int64_t HV = s.ssm_dt_rank;
        if (rad_->find(p + "ssm_inz.weight") != nullptr) {
            if (!upload_rad(p + "ssm_inz.weight", b.qkv_all, err)) return false;
            if (b.qkv_all.n_in != s.n_embd || b.qkv_all.n_out != (int64_t) C + s.ssm_d_inner) {
                err = "plain model: .rad " + p + "ssm_inz.weight shape mismatch";
                return false;
            }
            b.qkv.n_in = (int) s.n_embd;
            b.qkv.n_out = (int) C;
            b.z.n_in = (int) s.n_embd;
            b.z.n_out = (int) s.ssm_d_inner;
        } else {
            if (!upload_rad(p + "attn_qkv.weight", b.qkv, err) || !upload_rad(p + "attn_gate.weight", b.z, err))
                return false;
        }
        if (rad_->find(p + "ssm_ab.weight") != nullptr) {
            if (!upload_rad(p + "ssm_ab.weight", b.beta_alpha_all, err)) return false;
            if (b.beta_alpha_all.n_in != s.n_embd || b.beta_alpha_all.n_out != 2 * HV ||
                (b.beta_alpha_all.type != kBF16 && b.beta_alpha_all.type != kF32)) {
                err = "plain model: .rad " + p + "ssm_ab.weight shape or type mismatch";
                return false;
            }
            b.alpha = row_view(b.beta_alpha_all, 0, HV);
            b.beta = row_view(b.beta_alpha_all, HV, 2 * HV);
        } else {
            if (!upload_rad(p + "ssm_alpha.weight", b.alpha, err) || !upload_rad(p + "ssm_beta.weight", b.beta, err))
                return false;
        }
        const bool has_a_log = rad_->find(p + "ssm_a_log") != nullptr;
        if (!upload_rad(p + "ssm_out.weight", b.ssm_out, err) ||
            !upload_rad_f32(p + "ssm_conv1d.weight", C * (uint64_t) s.ssm_d_conv, b.conv, err, 0.0f) ||
            !upload_rad_f32(p + "ssm_dt.bias", (uint64_t) HV, b.dt, err, 0.0f) ||
            !upload_rad_f32(has_a_log ? (p + "ssm_a_log") : (p + "ssm_a"), (uint64_t) HV, b.a, err, 0.0f, has_a_log) ||
            !upload_rad_f32(p + "ssm_norm.weight", (uint64_t) s.ssm_d_state, b.ssm_norm, err, 0.0f))
            return false;
        if (b.ssm_out.n_in != s.ssm_d_inner || b.ssm_out.n_out != s.n_embd) {
            err = "plain model: .rad " + p + "ssm_out.weight shape mismatch";
            return false;
        }
    } else {
        const int64_t nkv = s.n_head_kv[(size_t) l], hd = s.key_length;
        const std::string qname =
            (has_gate_ && rad_->find(p + "attn_qg.weight") != nullptr) ? (p + "attn_qg.weight") : (p + "attn_q.weight");
        if (!upload_rad(qname, b.q, err) || !upload_rad(p + "attn_k.weight", b.k, err) ||
            !upload_rad(p + "attn_v.weight", b.v, err) || !upload_rad(p + "attn_output.weight", b.o, err))
            return false;
        if (rad_->find(p + "attn_q_norm.weight") != nullptr &&
            !upload_rad_f32(p + "attn_q_norm.weight", (uint64_t) hd, b.q_norm, err, wadd))
            return false;
        if (rad_->find(p + "attn_k_norm.weight") != nullptr &&
            !upload_rad_f32(p + "attn_k_norm.weight", (uint64_t) hd, b.k_norm, err, wadd))
            return false;
        const int64_t expect_q = (has_gate_ ? 2 : 1) * s.n_head * hd;
        if (b.q.n_out != expect_q || b.k.n_out != nkv * hd || b.v.n_out != nkv * hd || b.o.n_in != s.n_head * hd ||
            b.o.n_out != s.n_embd) {
            err = "plain model: .rad block " + std::to_string(l) + " attention projection shape mismatch";
            return false;
        }
        nkv_ = nkv;
    }

    if (rad_->find(p + "ffn_gate_up.weight") != nullptr) {
        if (!upload_rad(p + "ffn_gate_up.weight", b.gu_all, err) || !upload_rad(p + "ffn_down.weight", b.sh_down, err))
            return false;
        if (b.gu_all.n_in != s.n_embd || b.gu_all.n_out != 2 * s.n_ff || b.sh_down.n_in != s.n_ff ||
            b.sh_down.n_out != s.n_embd) {
            err = "plain model: .rad block " + std::to_string(l) + " FFN shape mismatch";
            return false;
        }
        b.sh_gate.n_in = (int) s.n_embd;
        b.sh_gate.n_out = (int) s.n_ff;
        b.sh_up.n_in = (int) s.n_embd;
        b.sh_up.n_out = (int) s.n_ff;
    } else {
        if (!upload_rad(p + "ffn_gate.weight", b.sh_gate, err) || !upload_rad(p + "ffn_up.weight", b.sh_up, err) ||
            !upload_rad(p + "ffn_down.weight", b.sh_down, err))
            return false;
    }
    return true;
}

bool PlainModel::rad_scratch(std::string& err) {
    if (rad_ == nullptr) return true;
    const ModelSpec& s = spec_;
    const int64_t max_k = std::max<int64_t>({s.n_embd, s.n_ff, s.ssm_d_inner, s.n_head * s.key_length});
    const int64_t C = 2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner;
    const size_t xq_b = strata::kernels::iqr::align256((size_t) opt_.max_t * (size_t) max_k);
    const size_t xs_b = strata::kernels::iqr::align256((size_t) opt_.max_t * (size_t) (max_k / 128) * sizeof(float));
    const size_t inz_b = C > 0 ? strata::kernels::iqr::align256((size_t) opt_.max_t * (size_t) (C + s.ssm_d_inner) * sizeof(float)) : 0u;
    const size_t vh_b = rad_vhead_ ? strata::kernels::iqr::logits_vocab_scratch_bytes(opt_.max_t, (int) s.n_embd) : 0u;
    auto take = [&](size_t b) -> void* {
        if (b == 0) return nullptr;
        void* p = strata::gpu::alloc_device(b);
        if (p != nullptr) allocs_.push_back(p);
        return p;
    };
    iqr_xq_ = static_cast<int8_t*>(take(xq_b));
    iqr_xs_ = static_cast<float*>(take(xs_b));
    rad_inz_ = inz_b > 0 ? static_cast<float*>(take(inz_b)) : nullptr;
    rad_vhead_scratch_ = vh_b > 0 ? take(vh_b) : nullptr;
    if (iqr_xq_ == nullptr || iqr_xs_ == nullptr || (inz_b > 0 && rad_inz_ == nullptr) ||
        (vh_b > 0 && rad_vhead_scratch_ == nullptr)) {
        err = "plain model: no VRAM for .rad IQR decode scratch";
        return false;
    }
    return true;
}

bool PlainModel::q8_in(const W& w) { return w.type != kBF16 && w.type != kF32 && w.yk == nullptr && w.iq == nullptr; }

bool PlainModel::upload(const GgufModel& m, const std::string& name, W& w, std::string& err, bool f32, bool widen) {
    size_t at = 0;
    const TensorInfo* t = m.find(name, &at);
    if (t == nullptr && yskn_) {
        if (upload_yskn(name, w, err)) return true;
        if (!err.empty()) return false;
    }
    if (t == nullptr || t->shape.size() < 2 || !m.in_bounds(*t, at)) {
        err = "plain model: " + name + " is missing, not a matrix, or truncated";
        return false;
    }
    w.type = (int) t->type;
    w.n_in = (int) t->shape[0];
    w.hdmd_block = 0;
    w.hdmd_signs = nullptr;
    w.hdmd_gdn_v_perm = false;
    if (hdmd_block_ > 0 && hdmd_weights_.count(name) != 0) {
        if (w.n_in % hdmd_block_ != 0) {
            err = "plain model: prism.hadamard block size does not divide input width of " + name;
            return false;
        }
        w.hdmd_block = hdmd_block_;
        if (!hdmd_dev_signs_.empty()) {
            const auto it = hdmd_dev_signs_.find(w.n_in);
            if (it == hdmd_dev_signs_.end()) {
                err = "plain model: prism.hadamard has no sign vector for width " + std::to_string(w.n_in) + " (" +
                      name + ")";
                return false;
            }
            w.hdmd_signs = it->second;
        }
        if (hdmd_gdn_v_grouped_ && name.find(".ssm_out.") != std::string::npos) {
            if (spec_.ssm_n_group <= 0 || spec_.ssm_dt_rank <= 0 || spec_.ssm_dt_rank % spec_.ssm_n_group != 0 ||
                w.n_in % spec_.ssm_dt_rank != 0) {
                err = "plain model: prism.hadamard.gdn_v_grouped head geometry mismatch for " + name;
                return false;
            }
            w.hdmd_gdn_v_perm = (spec_.ssm_dt_rank / spec_.ssm_n_group) > 1;
        }
    }
    uint64_t rows = 1;
    for (size_t i = 1; i < t->shape.size(); ++i) rows *= t->shape[i];
    w.n_out = (int) rows;
    const void* raw_src = m.shard(at).tensor_data(*t);
    const uint64_t raw_bytes = tensor_payload_bytes(*t);
    const void* src = raw_src;
    uint64_t bytes = raw_bytes;
    std::vector<float> wide;
    if (w.type == kF16 || (widen && w.type != kBF16 && w.type != kF32)) {
        f32 = true;
        wide.resize((size_t) w.n_in * rows);
        if (!k::cpu::native_row_to_float(w.type, src, wide.data(), (int64_t) wide.size())) {
            err = "plain model: widening " + name + " from " + t->type_name() + " failed";
            return false;
        }
        src = wide.data();
        bytes = (uint64_t) wide.size() * 4;
        w.type = kF32;
    }
    if (!k::native_mmvq_supported(w.type) && !((w.type == kBF16 || (f32 && w.type == kF32)) && w.n_in % 2 == 0)) {
        err = "plain model: " + name + " is " + t->type_name() + ", which the native matrix-vector kernels do not take";
        return false;
    }
    if (stream_into_ != nullptr) {   // a streamed block's: left in the file, laid out as below when it is copied
        if (!wide.empty()) src = widened_.emplace_back(std::move(wide)).data();
        stream_into_->push_back({&w, {src, bytes}, 0});
        if (w.type == kQ6K && k::native_q6_k_rows_ok(w.n_in)) w.type = k::kNativeQ6KRows;
        else if (w.type == kQ80 && k::native_q8_0_rows_ok(w.n_in)) w.type = k::kNativeQ8Rows;
        w.data = nullptr;
        return true;
    }
    void* d = nullptr;
    if (!strata::gpu::alloc_device(&d, bytes)) {
        err = "plain model: no VRAM for " + name;
        return false;
    }
    allocs_.push_back(d);
    if (!strata::gpu::copy(d, src, bytes)) {
        err = "plain model: uploading " + name + " failed";
        return false;
    }
    // Keep token_embd.weight resident when tied with the output head: emb_ reads it from the mapping on CPU.
    if (name != "token_embd.weight" && tp_degree_ <= 1) strata::core::release_mapped_pages(raw_src, (size_t) raw_bytes);
    if (w.type == kQ6K && k::native_q6_k_rows_ok(w.n_in)) {   // the same results, each row's loads aligned
        k::native_q6_k_to_rows(d, w.n_in, w.n_out, cs_);
        w.type = k::kNativeQ6KRows;
    } else if (w.type == kQ80 && k::native_q8_0_rows_ok(w.n_in)) {   // as Qwen3.8's dense weights (native_dense)
        k::native_q8_0_to_rows(d, w.n_in, w.n_out, cs_);
        w.type = k::kNativeQ8Rows;
    }
    w.data = d;
    weight_at_.push_back(d);
    weight_bytes_.push_back(bytes);
    if (k::native_mmvq_supported(w.type)) tune_wait_.push_back(&w);
    return true;
}

namespace {

struct TpGgufBlockGeom {
    int blck = 0;
    size_t bpb = 0;
    QuantFormat qfmt = QuantFormat::Unknown;
};

TpGgufBlockGeom tp_gguf_geom(int type) noexcept {
    switch (type) {
        case 0: return {1, 4, QuantFormat::Fp32};
        case 1: return {1, 2, QuantFormat::Fp16};
        case 30: return {1, 2, QuantFormat::Bf16};
        case 2: return {32, 18, QuantFormat::Q8_0};
        case 6: return {32, 22, QuantFormat::Q8_0};
        case 7: return {32, 24, QuantFormat::Q8_0};
        case 8: return {32, 34, QuantFormat::Q8_0};
        case 20: return {32, 18, QuantFormat::Q8_0};
        case 39: return {32, 17, QuantFormat::Q8_0};
        case 40: return {64, 36, QuantFormat::Q2_0};
        case 42: return {64, 18, QuantFormat::Q2_0};
        case 10: return {256, 84, QuantFormat::Q4_K};
        case 11: return {256, 110, QuantFormat::Q4_K};
        case 12: return {256, 144, QuantFormat::Q4_K};
        case 13: return {256, 176, QuantFormat::Q4_K};
        case 14: return {256, 210, QuantFormat::Q4_K};
        case 15: return {256, 292, QuantFormat::Q8_K};
        case 16: return {256, 66, QuantFormat::Q4_K};
        case 17: return {256, 74, QuantFormat::Q4_K};
        case 18: return {256, 98, QuantFormat::Iq3Xxs};
        case 19: return {256, 50, QuantFormat::Q4_K};
        case 21: return {256, 110, QuantFormat::Iq3S};
        case 22: return {256, 82, QuantFormat::Q4_K};
        case 23: return {256, 136, QuantFormat::Q4_K};
        case 29: return {256, 56, QuantFormat::Q4_K};
        default: return {};
    }
}

std::vector<ShardRange> coalesce_head_ranges(const std::vector<int64_t>& heads, int64_t stride, int64_t base_offset = 0) {
    std::vector<ShardRange> out;
    for (int64_t h : heads) {
        const int64_t b = base_offset + h * stride;
        if (!out.empty() && out.back().begin + out.back().len == b) {
            out.back().len += stride;
        } else {
            out.push_back({b, stride});
        }
    }
    return out;
}

}  // namespace

bool PlainModel::upload_tp_sliced(const GgufModel& m, const std::string& name,
                                  const std::vector<ShardRange>& row_ranges,
                                  const std::vector<ShardRange>& col_ranges,
                                  W& w, std::string& err, bool f32, bool widen) {
    if (tp_degree_ <= 1) return upload(m, name, w, err, f32, widen);
    size_t at = 0;
    const TensorInfo* t = m.find(name, &at);
    if (t == nullptr || t->shape.size() < 2 || !m.in_bounds(*t, at)) {
        err = "plain model TP: " + name + " is missing, not a matrix, or truncated";
        return false;
    }
    const TpGgufBlockGeom gm = tp_gguf_geom((int) t->type);
    if (gm.blck <= 0 || gm.bpb == 0) {
        err = "plain model TP: unsupported GGUF tensor type for " + name + " (" + t->type_name() + ")";
        return false;
    }
    const int64_t full_in = (int64_t) t->shape[0];
    int64_t full_out = 1;
    for (size_t i = 1; i < t->shape.size(); ++i) full_out *= (int64_t) t->shape[i];
    if (full_in <= 0 || full_out <= 0 || (full_in % gm.blck) != 0) {
        err = "plain model TP: invalid matrix shape for " + name;
        return false;
    }
    std::vector<ShardRange> rr = row_ranges.empty() ? std::vector<ShardRange>{{0, full_out}} : row_ranges;
    std::vector<ShardRange> cr = col_ranges.empty() ? std::vector<ShardRange>{{0, full_in}} : col_ranges;
    int64_t new_out = 0, new_in = 0;
    for (const ShardRange& rg : rr) {
        if (rg.begin < 0 || rg.len <= 0 || rg.begin > full_out - rg.len) {
            err = "plain model TP: O-slice out of bounds for " + name;
            return false;
        }
        new_out += rg.len;
    }
    for (const ShardRange& rg : cr) {
        if (rg.begin < 0 || rg.len <= 0 || rg.begin > full_in - rg.len ||
            (rg.begin % gm.blck) != 0 || (rg.len % gm.blck) != 0) {
            err = "plain model TP: I-slice out of bounds or unaligned for " + name;
            return false;
        }
        new_in += rg.len;
    }

    const size_t full_row_bytes = static_cast<size_t>(full_in / gm.blck) * gm.bpb;
    const size_t new_row_bytes = static_cast<size_t>(new_in / gm.blck) * gm.bpb;
    const auto* raw_bytes_ptr = static_cast<const uint8_t*>(m.shard(at).tensor_data(*t));
    std::vector<uint8_t> packed(static_cast<size_t>(new_out) * new_row_bytes);
    uint8_t* dst_p = packed.data();
    for (const ShardRange& rg : rr) {
        for (int64_t r = rg.begin; r < rg.begin + rg.len; ++r) {
            const uint8_t* src_row = raw_bytes_ptr + static_cast<size_t>(r) * full_row_bytes;
            for (const ShardRange& cg : cr) {
                const size_t off_b = static_cast<size_t>(cg.begin / gm.blck) * gm.bpb;
                const size_t len_b = static_cast<size_t>(cg.len / gm.blck) * gm.bpb;
                std::memcpy(dst_p, src_row + off_b, len_b);
                dst_p += len_b;
            }
        }
    }

    w = W{};
    w.type = (int) t->type;
    w.n_in = (int) new_in;
    w.n_out = (int) new_out;
    if (hdmd_block_ > 0 && hdmd_weights_.count(name) != 0) {
        if (w.n_in % hdmd_block_ != 0) {
            err = "plain model TP: prism.hadamard block size does not divide sliced width of " + name;
            return false;
        }
        w.hdmd_block = hdmd_block_;
        if (!hdmd_host_signs_.empty()) {
            const auto it = hdmd_host_signs_.find((int) full_in);
            if (it == hdmd_host_signs_.end()) {
                err = "plain model TP: missing prism.hadamard signs for " + name;
                return false;
            }
            if (col_ranges.empty()) {
                w.hdmd_signs = hdmd_dev_signs_.at((int) full_in);
            } else {
                std::vector<float> sliced_signs;
                sliced_signs.reserve((size_t) new_in);
                for (const ShardRange& cg : cr) {
                    sliced_signs.insert(sliced_signs.end(), it->second.begin() + cg.begin,
                                        it->second.begin() + cg.begin + cg.len);
                }
                void* ds = nullptr;
                if (!strata::gpu::alloc_device(&ds, sliced_signs.size() * sizeof(float)) ||
                    !strata::gpu::copy(ds, sliced_signs.data(), sliced_signs.size() * sizeof(float))) {
                    err = "plain model TP: failed to upload sliced hadamard signs for " + name;
                    return false;
                }
                allocs_.push_back(ds);
                w.hdmd_signs = static_cast<const float*>(ds);
            }
        }
        if (hdmd_gdn_v_grouped_ && name.find(".ssm_out.") != std::string::npos) {
            w.hdmd_gdn_v_perm = (spec_.ssm_dt_rank / spec_.ssm_n_group) > 1;
        }
    }

    const void* src = packed.data();
    uint64_t bytes = packed.size();
    std::vector<float> wide;
    if (w.type == kF16 || (widen && w.type != kBF16 && w.type != kF32)) {
        f32 = true;
        wide.resize(static_cast<size_t>(w.n_in) * static_cast<size_t>(w.n_out));
        if (!k::cpu::native_row_to_float(w.type, src, wide.data(), (int64_t) wide.size())) {
            err = "plain model TP: widening " + name + " from " + t->type_name() + " failed";
            return false;
        }
        src = wide.data();
        bytes = (uint64_t) wide.size() * 4;
        w.type = kF32;
    }
    if (!k::native_mmvq_supported(w.type) && !((w.type == kBF16 || (f32 && w.type == kF32)) && w.n_in % 2 == 0)) {
        err = "plain model TP: " + name + " is " + t->type_name() + ", unsupported by native kernels";
        return false;
    }
    void* d = nullptr;
    if (!strata::gpu::alloc_device(&d, bytes)) {
        err = "plain model TP: no VRAM for " + name;
        return false;
    }
    allocs_.push_back(d);
    if (!strata::gpu::copy(d, src, bytes)) {
        err = "plain model TP: uploading " + name + " failed";
        return false;
    }
    if (w.type == kQ6K && k::native_q6_k_rows_ok(w.n_in)) {
        k::native_q6_k_to_rows(d, w.n_in, w.n_out, cs_);
        w.type = k::kNativeQ6KRows;
    } else if (w.type == kQ80 && k::native_q8_0_rows_ok(w.n_in)) {
        k::native_q8_0_to_rows(d, w.n_in, w.n_out, cs_);
        w.type = k::kNativeQ8Rows;
    }
    w.data = d;
    weight_at_.push_back(d);
    weight_bytes_.push_back(bytes);
    if (k::native_mmvq_supported(w.type)) tune_wait_.push_back(&w);
    return true;
}

bool PlainModel::upload_f32_tp_sliced(const GgufModel& m, const std::string& name, uint64_t full_elements,
                                      int64_t inner_stride, const std::vector<ShardRange>& ranges,
                                      const float*& out, std::string& err) {
    if (tp_degree_ <= 1) return upload_f32(m, name, full_elements, out, err);
    size_t at = 0;
    const TensorInfo* t = m.find(name, &at);
    if (t == nullptr || (t->type != kF32 && t->type != kBF16) || t->elements() != full_elements || !m.in_bounds(*t, at)) {
        err = "plain model TP: " + name + " is missing, wrong type, or unexpected size";
        return false;
    }
    const void* raw_src = m.shard(at).tensor_data(*t);
    std::vector<float> full_vec;
    const float* full_f32 = nullptr;
    if (t->type == kBF16) {
        full_vec.resize(full_elements);
        const auto* h = static_cast<const uint16_t*>(raw_src);
        for (uint64_t i = 0; i < full_elements; ++i) {
            const uint32_t u = (uint32_t) h[i] << 16;
            std::memcpy(&full_vec[i], &u, 4);
        }
        full_f32 = full_vec.data();
    } else {
        full_f32 = static_cast<const float*>(raw_src);
    }
    std::vector<float> sliced;
    for (const ShardRange& rg : ranges) {
        const uint64_t off = static_cast<uint64_t>(rg.begin) * static_cast<uint64_t>(inner_stride);
        const uint64_t cnt = static_cast<uint64_t>(rg.len) * static_cast<uint64_t>(inner_stride);
        if (rg.begin < 0 || rg.len <= 0 || off > full_elements || cnt > full_elements - off) {
            err = "plain model TP: F32 slice out of bounds for " + name;
            return false;
        }
        sliced.insert(sliced.end(), full_f32 + off, full_f32 + off + cnt);
    }
    void* d = nullptr;
    if (!strata::gpu::alloc_device(&d, sliced.size() * sizeof(float))) {
        err = "plain model TP: no VRAM for " + name;
        return false;
    }
    allocs_.push_back(d);
    if (!strata::gpu::copy(d, sliced.data(), sliced.size() * sizeof(float))) {
        err = "plain model TP: uploading " + name + " failed";
        return false;
    }
    out = static_cast<const float*>(d);
    return true;
}

// each shape's decode layout on this GPU, before any graph captures it, its launches reading the weights uploaded so
// far: a span of their own (256 MiB at least) allocated and freed for each shape was kept by the B70's driver (its
// free memory 256 MiB short after the load, and a prompt's chunks short of room with it, 2026-11-07)
bool PlainModel::tune_uploaded(std::string& err) {
    try {
        for (const W* w : tune_wait_)
            k::native_mmvq_tune(w->type, w->data, w->n_in, w->n_out, cs_, (int) weight_at_.size(), weight_at_.data(),
                                weight_bytes_.data());
    } catch (const std::exception& e) {
        err = std::string("plain model: timing the decode products: ") + e.what();
        return false;
    }
    tune_wait_.clear();
    return true;
}

const char* PlainModel::head_name() const {
    if (st_dir_ != nullptr) return "lm_head.weight";
    if (rad_ != nullptr) return "output.weight";
    size_t at = 0;
    if (yskn_ && yskn_->find_tensor("lm_head") != nullptr) return "output.weight";
    return model_->find("output.weight", &at) != nullptr ? "output.weight" : "token_embd.weight";
}

bool PlainModel::upload_f32(const GgufModel& m, const std::string& name, uint64_t elements, const float*& out,
                            std::string& err) {
    size_t at = 0;
    const TensorInfo* t = m.find(name, &at);
    if (t == nullptr || (t->type != kF32 && t->type != kBF16) || t->elements() != elements || !m.in_bounds(*t, at)) {
        err = "plain model: " + name + " is missing, not F32 or BF16 or not " + std::to_string(elements) + " values";
        return false;
    }
    const void* raw_src = m.shard(at).tensor_data(*t);
    const uint64_t raw_bytes = tensor_payload_bytes(*t);
    const void* src = raw_src;
    std::vector<float> wide;
    if (t->type == kBF16) {
        wide.resize(elements);
        const auto* h = static_cast<const uint16_t*>(src);
        for (uint64_t i = 0; i < elements; ++i) {
            const uint32_t u = (uint32_t) h[i] << 16;
            std::memcpy(&wide[i], &u, 4);
        }
        src = wide.data();
    }
    void* d = nullptr;
    if (!strata::gpu::alloc_device(&d, elements * 4)) {
        err = "plain model: no VRAM for " + name;
        return false;
    }
    allocs_.push_back(d);
    if (!strata::gpu::copy(d, src, elements * 4)) {
        err = "plain model: uploading " + name + " failed";
        return false;
    }
    strata::core::release_mapped_pages(raw_src, (size_t) raw_bytes);
    out = (const float*) d;
    return true;
}

bool PlainModel::upload_st_bf16(const std::string& name, int64_t expect_out, int64_t expect_in, W& out,
                                std::string& err) {
    try {
        const auto v = st_dir_->view(name, "BF16", {expect_out, expect_in});
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) v.bytes)) {
            err = "plain model: no VRAM for " + name;
            return false;
        }
        allocs_.push_back(d);
        if (!strata::gpu::copy(d, v.data, (size_t) v.bytes)) {
            err = "plain model: uploading " + name + " failed";
            return false;
        }
        strata::core::release_mapped_pages(v.data, (size_t) v.bytes);
        out = W{};
        out.data = d;
        out.type = kBF16;
        out.n_in = (int) expect_in;
        out.n_out = (int) expect_out;
        weight_at_.push_back(d);
        weight_bytes_.push_back(v.bytes);
        return true;
    } catch (const std::exception& e) {
        err = std::string("plain model: ") + e.what();
        return false;
    }
}

bool PlainModel::upload_st_f32(const std::string& name, uint64_t elements, const float*& out, std::string& err) {
    try {
        const auto v = st_dir_->view(name);
        if ((uint64_t) v.elements() != elements || (v.dtype != "BF16" && v.dtype != "F32")) {
            err = "plain model: " + name + ": unexpected dtype " + v.dtype + " or element count";
            return false;
        }
        std::vector<float> wide;
        const void* src = v.data;
        if (v.dtype == "BF16") {
            wide.resize((size_t) elements);
            const auto* h = reinterpret_cast<const uint16_t*>(v.data);
            for (uint64_t i = 0; i < elements; ++i) {
                const uint32_t u = (uint32_t) h[i] << 16;
                std::memcpy(&wide[(size_t) i], &u, 4);
            }
            src = wide.data();
        }
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) elements * 4)) {
            err = "plain model: no VRAM for " + name;
            return false;
        }
        allocs_.push_back(d);
        if (!strata::gpu::copy(d, src, (size_t) elements * 4)) {
            err = "plain model: uploading " + name + " failed";
            return false;
        }
        strata::core::release_mapped_pages(v.data, (size_t) v.bytes);
        out = static_cast<const float*>(d);
        return true;
    } catch (const std::exception& e) {
        err = std::string("plain model: ") + e.what();
        return false;
    }
}

bool PlainModel::load_block_st(int64_t l, Block& b, std::string& err) {
    const ModelSpec& s = spec_;
    const uint64_t N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    const int64_t nkv = s.n_head_kv[(size_t) l], hd = s.key_length;
    const std::string p = "model.layers." + std::to_string(l) + ".";
    if (!upload_st_f32(p + "input_layernorm.weight", N, b.attn_norm, err) ||
        !upload_st_f32(p + "post_attention_layernorm.weight", N, b.post_norm, err))
        return false;
    if (!upload_st_bf16(p + "self_attn.q_proj.weight", s.n_head * hd, s.n_embd, b.q, err) ||
        !upload_st_bf16(p + "self_attn.k_proj.weight", nkv * hd, s.n_embd, b.k, err) ||
        !upload_st_bf16(p + "self_attn.v_proj.weight", nkv * hd, s.n_embd, b.v, err) ||
        !upload_st_bf16(p + "self_attn.o_proj.weight", s.n_embd, s.n_head * hd, b.o, err))
        return false;
    b.q_norm = nullptr;
    b.k_norm = nullptr;
    nkv_ = nkv;
    if (b.dense_ffn) {
        return upload_st_bf16(p + "mlp.gate_proj.weight", s.n_ff, s.n_embd, b.sh_gate, err) &&
               upload_st_bf16(p + "mlp.up_proj.weight", s.n_ff, s.n_embd, b.sh_up, err) &&
               upload_st_bf16(p + "mlp.down_proj.weight", s.n_embd, s.n_ff, b.sh_down, err);
    }
    if (!upload_st_f32(p + "mlp.gate.weight", N * E, b.router, err)) return false;
    if (has_shared_) {
        if (!upload_st_bf16(p + "mlp.shared_experts.gate_proj.weight", s.n_ff_shexp, s.n_embd, b.sh_gate, err) ||
            !upload_st_bf16(p + "mlp.shared_experts.up_proj.weight", s.n_ff_shexp, s.n_embd, b.sh_up, err) ||
            !upload_st_bf16(p + "mlp.shared_experts.down_proj.weight", s.n_embd, s.n_ff_shexp, b.sh_down, err))
            return false;
    }
    return true;
}

PlainModel::W PlainModel::row_view(const W& all, int64_t r0, int64_t r1) {
    // the engine's row layouts (upload) rewrite each row in place, so a row keeps its GGUF type's size
    const int gguf = all.type == k::kNativeQ8Rows ? kQ80 : all.type == k::kNativeQ6KRows ? kQ6K : all.type;
    const size_t row = gguf == kBF16 ? (size_t) all.n_in * 2
                       : gguf == kF32 ? (size_t) all.n_in * 4
                                      : k::cpu::native_row_bytes(gguf, all.n_in);
    W v = all;
    v.data = static_cast<const uint8_t*>(all.data) + (size_t) r0 * row;
    v.n_out = (int) (r1 - r0);
    return v;
}

int64_t PlainModel::phys_layer_of(int64_t l) const {
    if (loop_ad_.active) {
        if (l >= 0 && l < (int64_t) loop_ad_.visit_phys.size()) return loop_ad_.visit_phys[(size_t) l];
        if (l == spec_.n_layer) return loop_ad_.phys_layers;
    }
    return spec_.tensor_layer(l);
}

// Resident GGUF only. Upload into one allocation instead of allocating and copying the individual tensors a
// second time. Publish the pack and its decode views only after all uploads succeed.
bool PlainModel::upload_prompt_pack(const GgufModel& m, W& pack,
                                    std::initializer_list<std::pair<std::string, W*>> parts) {
    if (prompt_pack_limit_ == 0 || stream_into_ != nullptr || parts.size() < 2 || parts.size() > 3) return false;
    struct Slice {
        const void* src;
        uint64_t bytes;
        int rows;
        W* view;
    };
    std::array<Slice, 3> slices{};
    size_t n = 0;
    W combined;
    uint64_t bytes = 0;
    for (const auto& [name, view] : parts) {
        size_t shard = 0;
        const TensorInfo* t = m.find(name, &shard);
        if (!t || t->shape.size() != 2 || !m.in_bounds(*t, shard) || t->shape[0] != (uint64_t) spec_.n_embd ||
            t->shape[0] == 0 || t->shape[0] > INT_MAX || t->shape[0] % 2 != 0 ||
            t->shape[1] == 0 || t->shape[1] > (uint64_t) (INT_MAX - combined.n_out) || t->shape[1] % 16 != 0)
            return false;
        const int type = (int) t->type;
        const int block = hdmd_block_ > 0 && hdmd_weights_.count(name) != 0 ? hdmd_block_ : 0;
        // F16 widens in upload(); float projections and special permutation layouts stay on their existing routes.
        if (type == kF16 || type == kF32 || (!k::native_mmvq_supported(type) && type != kBF16) ||
            (n != 0 && (combined.type != type || combined.hdmd_block != block))) return false;
        if (n == 0) {
            combined.type = type;
            combined.n_in = (int) t->shape[0];
            combined.hdmd_block = block;
            if (block != 0 && combined.n_in % block != 0) return false;
            if (block != 0 && !hdmd_dev_signs_.empty()) {
                const auto it = hdmd_dev_signs_.find(combined.n_in);
                if (it == hdmd_dev_signs_.end()) return false;
                combined.hdmd_signs = it->second;
            }
        }
        const uint64_t row_bytes = type == kBF16 ? t->shape[0] * 2 : k::cpu::native_row_bytes(type, combined.n_in);
        const uint64_t len = tensor_payload_bytes(*t);
        // Each decode view keeps the alignment of a separately allocated weight.
        if (row_bytes == 0 || len != row_bytes * t->shape[1] || len > prompt_pack_limit_ - bytes || bytes % 256 != 0)
            return false;
        slices[n++] = {m.shard(shard).tensor_data(*t), len, (int) t->shape[1], view};
        bytes += len;
        combined.n_out += (int) t->shape[1];
    }
    auto* d = static_cast<uint8_t*>(strata::gpu::alloc_device(bytes));
    if (d == nullptr) return false;
    uint64_t offset = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!strata::gpu::copy(d + offset, slices[i].src, slices[i].bytes)) {
            strata::gpu::free(d);
            return false;
        }
        offset += slices[i].bytes;
    }
    allocs_.push_back(d);
    weight_at_.push_back(d);
    weight_bytes_.push_back(bytes);
    combined.data = d;
    if (combined.type == kQ6K && k::native_q6_k_rows_ok(combined.n_in)) {
        k::native_q6_k_to_rows(d, combined.n_in, combined.n_out, cs_);
        combined.type = k::kNativeQ6KRows;
    } else if (combined.type == kQ80 && k::native_q8_0_rows_ok(combined.n_in)) {
        k::native_q8_0_to_rows(d, combined.n_in, combined.n_out, cs_);
        combined.type = k::kNativeQ8Rows;
    }
    int row = 0;
    for (size_t i = 0; i < n; ++i) {
        const Slice& slice = slices[i];
        *slice.view = row_view(combined, row, row + slice.rows);
        row += slice.rows;
        if (k::native_mmvq_supported(combined.type)) tune_wait_.push_back(slice.view);
        release_mapped_pages(slice.src, slice.bytes);
    }
    pack = combined;
    return true;
}

bool PlainModel::load_block(const GgufModel& m, int64_t l, Block& b, std::string& err) {
    const ModelSpec& s = spec_;
    const bool loop = s.arch == ModelArch::SenseNovaLoop;
    const bool q35 = s.arch == ModelArch::Qwen35Moe || s.arch == ModelArch::Qwen35 || loop;
    const uint64_t N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    const std::string p = "blk." + std::to_string(phys_layer_of(l)) + ".";
    if (nemotron_) {
        if (!upload_f32(m, p + "attn_norm.weight", N, b.attn_norm, err)) return false;
        if (b.kind == BlockKind::Mamba2) {
            const k::Mamba2Params mp = mamba2_params();
            const uint64_t C = (uint64_t) mp.conv_channels();
            if (!upload(m, p + "ssm_in.weight", b.ssm_in, err) ||
                !upload(m, p + "ssm_out.weight", b.ssm_out, err) ||
                !upload_f32(m, p + "ssm_conv1d.weight", C * (uint64_t) s.ssm_d_conv, b.conv, err) ||
                !upload_f32(m, p + "ssm_dt.bias", (uint64_t) s.ssm_dt_rank, b.dt, err) ||
                !upload_f32(m, p + "ssm_a", (uint64_t) s.ssm_dt_rank, b.a, err) ||
                !upload_f32(m, p + "ssm_d", (uint64_t) s.ssm_dt_rank, b.ssm_d, err) ||
                !upload_f32(m, p + "ssm_norm.weight", (uint64_t) s.ssm_d_inner, b.ssm_norm, err))
                return false;
            if (m.find(p + "ssm_conv1d.bias") != nullptr &&
                !upload_f32(m, p + "ssm_conv1d.bias", C, b.conv_bias, err))
                return false;
            if (b.ssm_in.n_in != s.n_embd || b.ssm_in.n_out != mp.proj_dim() ||
                b.ssm_out.n_in != s.ssm_d_inner || b.ssm_out.n_out != s.n_embd) {
                err = "plain model: block " + std::to_string(l) + "'s Mamba-2 projections have unexpected shapes";
                return false;
            }
            return true;
        }
        if (b.kind == BlockKind::Attention) {
            const int64_t nkv = s.n_head_kv[(size_t) l], hd = s.key_length;
            if (!upload(m, p + "attn_q.weight", b.q, err) || !upload(m, p + "attn_k.weight", b.k, err) ||
                !upload(m, p + "attn_v.weight", b.v, err) || !upload(m, p + "attn_output.weight", b.o, err))
                return false;
            if (b.q.n_out != s.n_head * hd || b.k.n_out != nkv * hd || b.v.n_out != nkv * hd ||
                b.o.n_in != s.n_head * hd || nkv <= 0 || s.n_head % nkv != 0 || (nkv_ != 0 && nkv != nkv_)) {
                err = "plain model: block " + std::to_string(l) + "'s attention projections have unexpected shapes";
                return false;
            }
            nkv_ = nkv;
            return true;
        }
        if (!upload_f32(m, p + "ffn_gate_inp.weight", N * E, b.router, err)) return false;
        if (m.find(p + "exp_probs_b.bias") != nullptr &&
            !upload_f32(m, p + "exp_probs_b.bias", E, b.router_b, err))
            return false;
        if (has_shared_) {
            if (!upload(m, p + "ffn_up_shexp.weight", b.sh_up, err) ||
                !upload(m, p + "ffn_down_shexp.weight", b.sh_down, err))
                return false;
            if (b.sh_up.n_in != s.n_embd || b.sh_up.n_out != s.n_ff_shexp ||
                b.sh_down.n_in != s.n_ff_shexp || b.sh_down.n_out != s.n_embd) {
                err = "plain model: block " + std::to_string(l) + "'s shared expert has unexpected shapes";
                return false;
            }
        }
        return true;
    }
    if (!upload_f32(m, p + "attn_norm.weight", N, b.attn_norm, err) ||
        !upload_f32(m, p + (q35 ? "post_attention_norm.weight" : "ffn_norm.weight"), N, b.post_norm, err))
        return false;
    if (plamo_) {   // llama.cpp's plamo3: the norms after the attention and the FFN (their names carry no ".weight")
        b.swa = s.layer_swa(l);
        if (!upload_f32(m, p + "post_attention_norm", N, b.attn_post, err) ||
            !upload_f32(m, p + "post_ffw_norm", N, b.ffn_post, err))
            return false;
    }
    if (tp_degree_ > 1) {
        // Tensor Parallelism rank-local weight loading using pre-validated ShardManifest (v2 §4.2–§4.4).
        if (b.recurrent) {
            const GdnTpMap& gm = tp_manifest_.gdn;
            const int64_t S = gm.S;
            const auto& kh = gm.global_k_heads[(size_t) tp_rank_];
            const auto& vh = gm.global_v_heads[(size_t) tp_rank_];
            std::vector<ShardRange> qkv_ranges;
            for (const auto& rg : coalesce_head_ranges(kh, S, 0)) qkv_ranges.push_back(rg);
            for (const auto& rg : coalesce_head_ranges(kh, S, gm.h_k * S)) qkv_ranges.push_back(rg);
            for (const auto& rg : coalesce_head_ranges(vh, S, 2 * gm.h_k * S)) qkv_ranges.push_back(rg);
            const std::vector<ShardRange> z_ranges = coalesce_head_ranges(vh, S, 0);
            const std::vector<ShardRange> vhead_ranges = coalesce_head_ranges(vh, 1, 0);
            const uint64_t full_C = (uint64_t) (2 * gm.h_k * S + gm.h_v * S);
            const uint64_t local_C = (uint64_t) (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner);
            if (!upload_tp_sliced(m, p + "attn_qkv.weight", qkv_ranges, {}, b.qkv, err) ||
                !upload_tp_sliced(m, p + "attn_gate.weight", z_ranges, {}, b.z, err) ||
                !upload_tp_sliced(m, p + "ssm_alpha.weight", vhead_ranges, {}, b.alpha, err, true) ||
                !upload_tp_sliced(m, p + "ssm_beta.weight", vhead_ranges, {}, b.beta, err, true) ||
                (b.alpha.type != kBF16 && b.alpha.type != kF32 &&
                 (!upload_tp_sliced(m, p + "ssm_alpha.weight", vhead_ranges, {}, b.alpha_f, err, true, true) ||
                  !upload_tp_sliced(m, p + "ssm_beta.weight", vhead_ranges, {}, b.beta_f, err, true, true))) ||
                !upload_tp_sliced(m, p + "ssm_out.weight", {}, z_ranges, b.ssm_out, err) ||
                !upload_f32_tp_sliced(m, p + "ssm_conv1d.weight", full_C * (uint64_t) s.ssm_d_conv,
                                      s.ssm_d_conv, qkv_ranges, b.conv, err) ||
                !upload_f32_tp_sliced(m, p + "ssm_dt.bias", (uint64_t) gm.h_v, 1, vhead_ranges, b.dt, err) ||
                !upload_f32_tp_sliced(m, p + "ssm_a", (uint64_t) gm.h_v, 1, vhead_ranges, b.a, err) ||
                !upload_f32(m, p + "ssm_norm.weight", (uint64_t) s.ssm_d_state, b.ssm_norm, err))
                return false;
            if ((uint64_t) b.qkv.n_out != local_C || b.z.n_out != s.ssm_d_inner || b.alpha.n_out != s.ssm_dt_rank ||
                b.beta.n_out != s.ssm_dt_rank || b.ssm_out.n_in != s.ssm_d_inner) {
                err = "plain model TP: block " + std::to_string(l) + " GDN sliced shape mismatch";
                return false;
            }
        } else {
            const AttnTpMap& am = tp_manifest_.attn;
            const int64_t hd = s.key_length;
            const int64_t nkv = s.n_head_kv[(size_t) l];
            const int64_t q_mul = has_gate_ ? 2 : 1;
            const ShardRange qr = {am.q_heads[(size_t) tp_rank_].begin * q_mul * hd,
                                   am.q_heads[(size_t) tp_rank_].len * q_mul * hd};
            const ShardRange kvr = {am.kv_heads[(size_t) tp_rank_].begin * hd,
                                    am.kv_heads[(size_t) tp_rank_].len * hd};
            const ShardRange wor = am.wo_i_slices[(size_t) tp_rank_];
            if (!upload_tp_sliced(m, p + "attn_q.weight", {qr}, {}, b.q, err) ||
                !upload_tp_sliced(m, p + "attn_k.weight", {kvr}, {}, b.k, err) ||
                !upload_tp_sliced(m, p + "attn_v.weight", {kvr}, {}, b.v, err) ||
                !upload_tp_sliced(m, p + "attn_output.weight", {}, {wor}, b.o, err) ||
                !upload_f32(m, p + "attn_q_norm.weight", (uint64_t) hd, b.q_norm, err) ||
                !upload_f32(m, p + "attn_k_norm.weight", (uint64_t) hd, b.k_norm, err))
                return false;
            if (b.q.n_out != q_mul * s.n_head * hd || b.k.n_out != nkv * hd || b.v.n_out != nkv * hd ||
                b.o.n_in != s.n_head * hd || nkv <= 0 || s.n_head % nkv != 0 || (nkv_ != 0 && nkv != nkv_)) {
                err = "plain model TP: block " + std::to_string(l) + " attention sliced shape mismatch";
                return false;
            }
            nkv_ = nkv;
        }
        if (dense_) {
            const ShardRange fr = tp_manifest_.ffn_slices[(size_t) tp_rank_];
            if (!upload_tp_sliced(m, p + "ffn_gate.weight", {fr}, {}, b.sh_gate, err) ||
                !upload_tp_sliced(m, p + "ffn_up.weight", {fr}, {}, b.sh_up, err) ||
                !upload_tp_sliced(m, p + "ffn_down.weight", {}, {fr}, b.sh_down, err))
                return false;
            if (b.sh_gate.n_in != s.n_embd || b.sh_gate.n_out != s.n_ff || b.sh_up.n_in != s.n_embd ||
                b.sh_up.n_out != s.n_ff || b.sh_down.n_in != s.n_ff || b.sh_down.n_out != s.n_embd) {
                err = "plain model TP: block " + std::to_string(l) + " dense FFN sliced shape mismatch";
                return false;
            }
            return true;
        }
        if (tp_rank_ == 0) {
            if (!upload_f32(m, p + "ffn_gate_inp.weight", N * E, b.router, err)) return false;
        }
        if (!has_shared_) return true;
        const ShardRange sfr = tp_manifest_.ffn_slices[(size_t) tp_rank_];
        if (!upload_f32(m, p + "ffn_gate_inp_shexp.weight", N, b.sh_gate_inp, err) ||
            !upload_tp_sliced(m, p + "ffn_gate_shexp.weight", {sfr}, {}, b.sh_gate, err) ||
            !upload_tp_sliced(m, p + "ffn_up_shexp.weight", {sfr}, {}, b.sh_up, err) ||
            !upload_tp_sliced(m, p + "ffn_down_shexp.weight", {}, {sfr}, b.sh_down, err))
            return false;
        if (b.sh_gate.type != b.sh_up.type || b.sh_gate.n_out != s.n_ff_shexp || b.sh_down.n_in != s.n_ff_shexp) {
            err = "plain model TP: block " + std::to_string(l) + " shared expert sliced shape mismatch";
            return false;
        }
        return true;
    }
    if (b.recurrent) {
        const uint64_t C = (uint64_t) (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner);
        if (loop) {
            if (!upload(m, p + "attn_qkv_gate.weight", b.qkv_all, err) ||
                !upload(m, p + "ssm_beta_alpha.weight", b.beta_alpha_all, err, true, true)) return false;
            if (b.qkv_all.n_in != s.n_embd || b.beta_alpha_all.n_in != s.n_embd ||
                b.qkv_all.n_out != (int64_t) C + s.ssm_d_inner || b.beta_alpha_all.n_out != 2 * s.ssm_dt_rank) {
                err = "plain model: block " + std::to_string(l) + "'s fused GDN projections have other shapes";
                return false;
            }
            const int64_t qkv_rows = (int64_t) C;
            b.qkv = row_view(b.qkv_all, 0, qkv_rows);
            b.z = row_view(b.qkv_all, qkv_rows, qkv_rows + s.ssm_d_inner);
            b.beta = row_view(b.beta_alpha_all, 0, s.ssm_dt_rank);
            b.alpha = row_view(b.beta_alpha_all, s.ssm_dt_rank, 2 * s.ssm_dt_rank);
            for (const W* w : {&b.qkv, &b.z})
                if (k::native_mmvq_supported(w->type)) tune_wait_.push_back(w);
        } else if (!upload(m, p + "attn_qkv.weight", b.qkv, err) || !upload(m, p + "attn_gate.weight", b.z, err) ||
                   !upload(m, p + "ssm_alpha.weight", b.alpha, err, true) ||
                   !upload(m, p + "ssm_beta.weight", b.beta, err, true) ||
                   (b.alpha.type != kBF16 && b.alpha.type != kF32 &&
                    (!upload(m, p + "ssm_alpha.weight", b.alpha_f, err, true, true) ||
                     !upload(m, p + "ssm_beta.weight", b.beta_f, err, true, true)))) return false;
        if (!upload(m, p + "ssm_out.weight", b.ssm_out, err) ||
            !upload_f32(m, p + "ssm_conv1d.weight", C * (uint64_t) s.ssm_d_conv, b.conv, err) ||
            !upload_f32(m, p + "ssm_dt.bias", (uint64_t) s.ssm_dt_rank, b.dt, err) ||
            !upload_f32(m, p + "ssm_a", (uint64_t) s.ssm_dt_rank, b.a, err) ||
            !upload_f32(m, p + "ssm_norm.weight", (uint64_t) s.ssm_d_state, b.ssm_norm, err))
            return false;
        if ((uint64_t) b.qkv.n_out != C || b.z.n_out != s.ssm_d_inner || b.alpha.n_out != s.ssm_dt_rank ||
            b.beta.n_out != s.ssm_dt_rank || b.ssm_out.n_in != s.ssm_d_inner) {
            err = "plain model: block " + std::to_string(l) + "'s GDN projections have other shapes";
            return false;
        }
    } else {
        const int64_t nkv = s.n_head_kv[(size_t) l], hd = s.key_length;
        if (plamo_) {   // one [q | k | v] matrix, read as its three row ranges
            if (!upload(m, p + "attn_qkv.weight", b.qkv_all, err)) return false;
            if (b.qkv_all.n_out != (s.n_head + 2 * nkv) * hd) {
                err = "plain model: block " + std::to_string(l) + "'s attn_qkv has another shape";
                return false;
            }
            b.q = row_view(b.qkv_all, 0, s.n_head * hd);
            b.k = row_view(b.qkv_all, s.n_head * hd, (s.n_head + nkv) * hd);
            b.v = row_view(b.qkv_all, (s.n_head + nkv) * hd, (s.n_head + 2 * nkv) * hd);
            for (const W* w : {&b.q, &b.k, &b.v})
                if (k::native_mmvq_supported(w->type)) tune_wait_.push_back(w);
        }
        // PLaMo GGUF already has [Q|K|V]. The recurrent GGUF bundle above is [QKV|Z], not these three matrices.
        if (prompt_pack_limit_ != 0 && !plamo_ && l < s.n_layer && b.attn >= 0 &&
            (has_gate_ ? 2 : 1) * s.n_head * hd + 2 * nkv * hd <= 2 * s.n_ff)
            upload_prompt_pack(m, b.prompt_qkv,
                               {{p + "attn_q.weight", &b.q}, {p + "attn_k.weight", &b.k}, {p + "attn_v.weight", &b.v}});
        if ((!plamo_ && b.prompt_qkv.data == nullptr &&
             (!upload(m, p + "attn_q.weight", b.q, err) || !upload(m, p + "attn_k.weight", b.k, err) ||
              !upload(m, p + "attn_v.weight", b.v, err))) ||
            !upload(m, p + "attn_output.weight", b.o, err) ||
            !upload_f32(m, p + "attn_q_norm.weight", (uint64_t) hd, b.q_norm, err) ||
            !upload_f32(m, p + "attn_k_norm.weight", (uint64_t) hd, b.k_norm, err))
            return false;
        if (b.q.n_out != (has_gate_ ? 2 : 1) * s.n_head * hd || b.k.n_out != nkv * hd || b.v.n_out != nkv * hd ||
            b.o.n_in != s.n_head * hd || nkv <= 0 || s.n_head % nkv != 0 || (nkv_ != 0 && nkv != nkv_)) {
            err = "plain model: block " + std::to_string(l) + "'s attention projections have other shapes";
            return false;
        }
        nkv_ = nkv;
    }
    if (loop && s.physical_layer(l) >= s.mhc_start && s.physical_layer(l) < s.mhc_end) {
        if (!upload(m, p + "hc_attn_fn.weight", b.hc_attn_fn, err, true) ||
            !upload_f32(m, p + "hc_attn_fn.bias", 8, b.hc_attn_bias, err) ||
            !upload(m, p + "hc_ffn_fn.weight", b.hc_ffn_fn, err, true) ||
            !upload_f32(m, p + "hc_ffn_fn.bias", 8, b.hc_ffn_bias, err)) return false;
        if (b.hc_attn_fn.type != kF32 || b.hc_ffn_fn.type != kF32 || b.hc_attn_fn.n_in != 2 * s.n_embd ||
            b.hc_ffn_fn.n_in != 2 * s.n_embd || b.hc_attn_fn.n_out != 8 || b.hc_ffn_fn.n_out != 8) {
            err = "plain model: block " + std::to_string(l) + "'s mHC router has another shape or type";
            return false;
        }
    }
    if (dense_) {   // qwen35's FFN, in the shared expert's fields (the same products, without the gate or the router)
        if (plamo_) {   // one [gate | up] matrix (ffn_up, 2 n_ff rows: llama.cpp's swiglu takes the first half as gate)
            if (!upload(m, p + "ffn_up.weight", b.gu_all, err) || !upload(m, p + "ffn_down.weight", b.sh_down, err))
                return false;
            if (b.gu_all.n_out != 2 * s.n_ff) {
                err = "plain model: block " + std::to_string(l) + "'s ffn_up is not 2 x feed_forward_length";
                return false;
            }
            b.sh_gate = row_view(b.gu_all, 0, s.n_ff);
            b.sh_up = row_view(b.gu_all, s.n_ff, 2 * s.n_ff);
            for (const W* w : {&b.sh_gate, &b.sh_up})
                if (k::native_mmvq_supported(w->type)) tune_wait_.push_back(w);
        } else {
            if (prompt_pack_limit_ != 0 && l < s.n_layer)
                upload_prompt_pack(m, b.prompt_gu, {{p + "ffn_gate.weight", &b.sh_gate}, {p + "ffn_up.weight", &b.sh_up}});
            if ((b.prompt_gu.data == nullptr &&
                 (!upload(m, p + "ffn_gate.weight", b.sh_gate, err) || !upload(m, p + "ffn_up.weight", b.sh_up, err))) ||
                !upload(m, p + "ffn_down.weight", b.sh_down, err)) return false;
        }
        if (b.sh_gate.n_in != s.n_embd || b.sh_gate.n_out != s.n_ff || b.sh_up.n_in != s.n_embd ||
            b.sh_up.n_out != s.n_ff || b.sh_down.n_in != s.n_ff || b.sh_down.n_out != s.n_embd) {
            err = "plain model: block " + std::to_string(l) + "'s FFN has other shapes";
            return false;
        }
        return true;
    }
    if (!upload_f32(m, p + "ffn_gate_inp.weight", N * E, b.router, err)) return false;
    if (!has_shared_) return true;
    if (!upload_f32(m, p + "ffn_gate_inp_shexp.weight", N, b.sh_gate_inp, err) ||
        !upload(m, p + "ffn_gate_shexp.weight", b.sh_gate, err) ||
        !upload(m, p + "ffn_up_shexp.weight", b.sh_up, err) ||
        !upload(m, p + "ffn_down_shexp.weight", b.sh_down, err))
        return false;
    if (b.sh_gate.type != b.sh_up.type || b.sh_gate.n_out != s.n_ff_shexp || b.sh_down.n_in != s.n_ff_shexp) {
        err = "plain model: block " + std::to_string(l) + "'s shared expert has other shapes";
        return false;
    }
    return true;
}

std::vector<PlainModel::HostSpan> PlainModel::block_spans(int64_t l) const {
    std::vector<HostSpan> out;
    if (l >= 0 && l < (int64_t) streamed_.size())
        for (const Streamed& st : streamed_[(size_t) l]) out.push_back(st.span);
    return out;
}

void PlainModel::set_block_source(BlockSource* src, std::vector<std::vector<uint64_t>> offsets) {
    block_src_ = src;
    for (size_t l = 0; l < streamed_.size() && l < offsets.size(); ++l)
        for (size_t i = 0; i < streamed_[l].size() && i < offsets[l].size(); ++i) streamed_[l][i].offset = offsets[l][i];
}

void PlainModel::prepare_block(int64_t l, uint8_t* region) {
    for (const Streamed& st : streamed_[(size_t) l]) {
        void* d = region + st.offset;
        if (st.w->type == k::kNativeQ6KRows) k::native_q6_k_to_rows(d, st.w->n_in, st.w->n_out, cs_);
        else if (st.w->type == k::kNativeQ8Rows) k::native_q8_0_to_rows(d, st.w->n_in, st.w->n_out, cs_);
    }
}

void PlainModel::bind_block(int64_t l) {
    if (block_src_ == nullptr || l < 0 || l >= (int64_t) streamed_.size()) return;
    const uint8_t* region = block_src_->begin((int) l);
    for (Streamed& st : streamed_[(size_t) l]) st.w->data = region + st.offset;
}

void PlainModel::unbind_block(int64_t l) {
    if (block_src_ != nullptr && l >= 0 && l < (int64_t) streamed_.size()) block_src_->end((int) l);
}

std::vector<PlainModel*> PlainModel::chain() {
    std::vector<PlainModel*> c{this};
    for (auto& n : next_) c.push_back(n.get());
    return c;
}

std::vector<PlainModel*> PlainModel::tp_all_ranks() {
    std::vector<PlainModel*> out{this};
    for (auto& p : tp_peers_) out.push_back(p.get());
    return out;
}

void PlainModel::apply_tp_spec_slice() {
    if (tp_degree_ <= 1) return;
    tp_full_spec_ = spec_;
    if (tp_manifest_.has_attn) {
        spec_.n_head = tp_manifest_.attn.q_heads[(size_t) tp_rank_].len;
        const int64_t kv_local = tp_manifest_.attn.kv_heads[(size_t) tp_rank_].len;
        for (int64_t& nkv : spec_.n_head_kv) {
            if (nkv > 0) nkv = kv_local;
        }
    }
    if (tp_manifest_.has_gdn) {
        spec_.ssm_n_group = tp_manifest_.gdn.h_k_r;
        spec_.ssm_dt_rank = tp_manifest_.gdn.h_v_r;
        spec_.ssm_d_inner = tp_manifest_.gdn.h_v_r * tp_manifest_.gdn.S;
    }
    if (tp_manifest_.has_dense_ffn) {
        const int64_t ff_local = tp_manifest_.ffn_slices[(size_t) tp_rank_].len;
        if (spec_.dense()) spec_.n_ff = ff_local;
        else spec_.n_ff_shexp = ff_local;
    }
}

bool PlainModel::init_tp_group_and_manifest(std::string& err) {
    tp_degree_ = 1;
    tp_rank_ = 0;
    tp_devices_.clear();
    tp_group_.reset();
    tp_peers_.clear();

    const bool explicit_tp = (opt_.tp == "2" || opt_.tp == "4");
    if (opt_.tp == "off" || layer_split_off_env()) return true;
    if (!explicit_tp && opt_.tp != "auto") {
        err = "plain model: unsupported --tp value '" + opt_.tp + "' (expected auto, off, 2, or 4)";
        return false;
    }

    auto reject_or_fallback = [&](const std::string& reason) -> bool {
        if (explicit_tp) {
            err = "plain model: --tp " + opt_.tp + " unavailable: " + reason;
            return false;
        }
        return true;
    };

    const bool arch_ok = (spec_.arch == ModelArch::Qwen35 || spec_.arch == ModelArch::Qwen35Moe ||
                          spec_.arch == ModelArch::Qwen3 || spec_.arch == ModelArch::Qwen3Moe);
    if (!arch_ok || model_ == nullptr || yskn_ != nullptr || rad_ != nullptr || st_dir_ != nullptr ||
        loop_ad_.active) {
        return reject_or_fallback("architecture or container format is not TP-supported");
    }
    if (opt_.cpu || opt_.encoder || opt_.stream_blocks || opt_.dry || opt_.batch_slots > 0 ||
        !opt_.qsa_indexer.empty() || (opt_.gpu_layers >= 0 && opt_.gpu_layers < spec_.n_layer)) {
        return reject_or_fallback(
            "incompatible with cpu, encoder, stream_blocks, dry, --batch, --qsa-indexer, or --gpu-layers");
    }
    if (explicit_tp && !opt_.split_at.empty()) {
        return reject_or_fallback("cannot combine explicit --tp with explicit --layer-split");
    }
    if (explicit_tp && opt_.pipeline_windows_origin == Origin::Explicit && opt_.pipeline_windows > 0) {
        return reject_or_fallback("cannot combine explicit --tp with --pipeline-windows > 0");
    }

    // Enumerate candidate discrete devices (respecting --split-device order if provided).
    std::vector<int> cand;
    bool allow_same_dev = false;
    const int n_vis = Runtime::count();
    if (n_vis > 0 && !device_info(0).integrated) cand.push_back(0);
    if (!opt_.split_devices.empty()) {
        for (int d : opt_.split_devices) {
            if (d >= 0 && d < n_vis && !device_info(d).integrated) {
                if (std::find(cand.begin(), cand.end(), d) != cand.end()) {
                    if (!explicit_tp) continue;
                    allow_same_dev = true;
                }
                cand.push_back(d);
            }
        }
    } else {
        for (int d = 1; d < n_vis; ++d) {
            if (!device_info(d).integrated) cand.push_back(d);
        }
    }

    int target_n = 0;
    if (explicit_tp) {
        target_n = (opt_.tp == "4") ? 4 : 2;
        if ((int) cand.size() < target_n) {
            return reject_or_fallback("requires " + std::to_string(target_n) + " discrete GPUs, found " +
                                      std::to_string(cand.size()));
        }
    } else {
        // --tp auto: ONLY consider TP on homogeneous same-backend P2P-capable discrete GPUs (v2 §2.4, §7 G4/G5-TP).
        if (cand.size() < 2u || !p2p_allowed()) return true;
        auto all_homog_p2p = [&](int n) -> bool {
            if ((int) cand.size() < n) return false;
            const DeviceInfo d0 = device_info(cand[0]);
            for (int i = 1; i < n; ++i) {
                const DeviceInfo di = device_info(cand[(size_t) i]);
                if (di.name != d0.name || !gpu::same_backend(cand[0], cand[(size_t) i]) ||
                    !gpu::peer_access(cand[0], cand[(size_t) i]) || !gpu::peer_access(cand[(size_t) i], cand[0])) {
                    return false;
                }
            }
            return true;
        };
        if (all_homog_p2p(4)) target_n = 4;
        else if (all_homog_p2p(2)) target_n = 2;
        else return true;
    }

    std::vector<int> devs(cand.begin(), cand.begin() + target_n);
    // Inspect real GGUF tensor formats BEFORE allocating any GPU memory (v2 §4.2, B10–B12).
    ShardManifestSpec mspec{};
    mspec.tp_degree = target_n;
    mspec.ordered_devices = devs;
    mspec.generation = 1;
    mspec.n_layers = spec_.n_layer;
    mspec.n_head = spec_.n_head;
    mspec.head_dim = spec_.key_length;
    mspec.n_expert = spec_.dense() ? 0 : spec_.n_expert;
    mspec.n_ff = spec_.dense() ? spec_.n_ff : (spec_.n_ff_shexp > 0 ? spec_.n_ff_shexp : 0);

    bool found_attn = false, found_gdn = false, found_ffn = false;
    for (int64_t l = 0; l < spec_.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        size_t at = 0;
        if (spec_.recurrent[(size_t) l]) {
            if (!found_gdn) {
                const TensorInfo* ts = model_->find(p + "ssm_out.weight", &at);
                if (ts == nullptr) return reject_or_fallback("missing " + p + "ssm_out.weight");
                mspec.has_gdn = true;
                mspec.gdn_h_k = spec_.ssm_n_group;
                mspec.gdn_h_v = spec_.ssm_dt_rank;
                mspec.gdn_s = spec_.ssm_d_state;
                mspec.gdn_grouped = (rad_ != nullptr &&
                                     (spec_.arch == ModelArch::Qwen35Moe || spec_.arch == ModelArch::Qwen35 ||
                                      spec_.arch == ModelArch::SenseNovaLoop));
                mspec.ssm_out_fmt = tp_gguf_geom((int) ts->type).qfmt;
                found_gdn = true;
            }
        } else {
            if (!found_attn) {
                const TensorInfo* to = model_->find(p + "attn_output.weight", &at);
                if (to == nullptr) return reject_or_fallback("missing " + p + "attn_output.weight");
                mspec.n_head_kv = spec_.n_head_kv[(size_t) l];
                mspec.wo_fmt = tp_gguf_geom((int) to->type).qfmt;
                found_attn = true;
            }
        }
        if (!found_ffn && mspec.n_ff > 0) {
            const std::string dname = spec_.dense() ? (p + "ffn_down.weight") : (p + "ffn_down_shexp.weight");
            const TensorInfo* td = model_->find(dname, &at);
            if (td == nullptr) return reject_or_fallback("missing " + dname);
            mspec.down_fmt = tp_gguf_geom((int) td->type).qfmt;
            found_ffn = true;
        }
    }
    if (!found_attn) mspec.n_head = 0;

    ShardManifest manifest{};
    std::string merr;
    if (!build_shard_manifest(mspec, manifest, merr)) {
        return reject_or_fallback(merr);
    }

    CollectiveCodec codec = CollectiveCodec::Fp32;
    bool codec_auto = true;
    std::string cerr;
    if (!resolve_tp_codec(strata::env_get("TP_CODEC"), codec, codec_auto, cerr, /*allow_auto_bf16=*/false)) {
        err = "plain model TP: " + cerr;
        return false;
    }

    if (!explicit_tp) {
        // Under --tp auto, reject heterogeneous pairs before touching secondary GPUs (G4) and enforce the v2 §7 L400
        // certification gate until homogeneous P2P G3 (< 1e-5) + G5-TP (>= 1.05x) certification completes.
        const auto d0 = device_info(devs[0]);
        for (size_t r = 1u; r < devs.size(); ++r) {
            const auto dr = device_info(devs[r]);
            if (dr.integrated || dr.name != d0.name || !strata::gpu::same_backend(devs[0], devs[r])) {
                return true;
            }
        }
        const auto tp_auto_certified = []() noexcept -> bool { return false; };
        if (!tp_auto_certified()) return true;
        CollectiveProbeResult pr{};
        std::string perr;
        if (!CollectiveGroup::probe_group(devs, codec, pr, perr) || !pr.p2p_copy_ok || pr.ar_rtt_1row_ms <= 0.0) {
            return true;
        }
        // Estimate per-token decode cost for single-GPU vs per-sync-segment TP (v2 §2.3, M06).
        const double alone_step_ms = 10.0;
        const double head_ms = 0.5;
        const double per_seg_alone_ms = (alone_step_ms - head_ms) / std::max(1.0, 2.0 * static_cast<double>(spec_.n_layer));
        const double per_seg_rank_ms = per_seg_alone_ms / static_cast<double>(target_n);
        const double payload_b = static_cast<double>(spec_.n_embd) * static_cast<double>(collective_codec_bytes(codec));
        const double payload_ms = (pr.ar_bw_bytes_per_ms > 0.0) ? (payload_b / pr.ar_bw_bytes_per_ms) : 0.0;
        const double coll_ms = std::max(pr.ar_rtt_1row_ms, payload_ms);
        const double router_ms = spec_.dense() ? 0.0 : pr.ar_rtt_1row_ms * 0.5;
        TpCostInputs tci{};
        tci.tp_degree = target_n;
        tci.same_backend_p2p = pr.p2p_copy_ok;
        tci.auto_certified = tp_auto_certified();
        tci.head_draft_commit_ms = head_ms;
        tci.avg_committed_tokens = 1.0;
        tci.segments.reserve(static_cast<size_t>(spec_.n_layer) * 2u);
        for (int64_t l = 0; l < spec_.n_layer; ++l) {
            TpSyncSegment attn_seg;
            attn_seg.rank_compute_ms.assign(static_cast<size_t>(target_n), per_seg_rank_ms);
            attn_seg.collective_ms = coll_ms;
            tci.segments.push_back(std::move(attn_seg));
            TpSyncSegment ffn_seg;
            ffn_seg.rank_compute_ms.assign(static_cast<size_t>(target_n), per_seg_rank_ms);
            ffn_seg.collective_ms = coll_ms + router_ms;
            tci.segments.push_back(std::move(ffn_seg));
        }
        double tp_ms_per_tok = 0.0;
        if (!evaluate_tp_cost(tci, tp_ms_per_tok) || tp_ms_per_tok * 1.05 > alone_step_ms) return true;
    } else if (!allow_same_dev && core::topology_probe_force_fresh()) {
        CollectiveProbeResult pr{};
        std::string perr;
        (void) CollectiveGroup::probe_group(devs, codec, pr, perr);
    }

    auto grp = std::make_shared<CollectiveGroup>();
    GroupSpec gs{};
    gs.ordered_devices = devs;
    gs.transport = CollectiveTransport::Auto;
    gs.codec = codec;
    gs.max_rows = std::max<int64_t>(opt_.max_t, 16);
    gs.H = spec_.n_embd;
    const size_t route_b = static_cast<size_t>(std::max<int64_t>(opt_.max_t, 16)) *
                           static_cast<size_t>(std::max<int64_t>(spec_.n_expert_used, 16)) * 8u + 128u;
    const size_t qsa_b = static_cast<size_t>(std::max<int64_t>(opt_.max_t, 16)) * 4096u * sizeof(int32_t);
    gs.max_broadcast_bytes = std::max(route_b, qsa_b);
    gs.epoch = 1;
    gs.allow_same_device = allow_same_dev;
    std::string gerr;
    if (!grp->init(gs, gerr)) {
        return reject_or_fallback("CollectiveGroup init failed: " + gerr);
    }

    tp_degree_ = target_n;
    tp_rank_ = 0;
    tp_devices_ = std::move(devs);
    tp_manifest_ = std::move(manifest);
    tp_group_ = std::move(grp);
    opt_.split_auto = false;
    opt_.split_at.clear();
    opt_.remote_device.clear();
    opt_.pipeline_windows = 0;
    opt_.pipeline_windows_auto = false;
    apply_tp_spec_slice();
    return true;
}

bool PlainModel::load_tp_rank(const PlainOptions& opt, PlainModel* root, int rank, int degree,
                              std::shared_ptr<CollectiveGroup> group, const ShardManifest& manifest,
                              const ModelSpec& full_spec, int dev, std::string& err) {
    opt_ = opt;
    opt_.spec = 0;  // MTP drafter & LM head live exclusively on Rank 0 (v2 §4.4, B15)
    opt_.split_auto = false;
    opt_.split_at.clear();
    opt_.remote_device.clear();
    opt_.pipeline_windows = 0;
    opt_.pipeline_windows_auto = false;
    root_ = root;
    tp_rank_ = rank;
    tp_degree_ = degree;
    tp_group_ = std::move(group);
    tp_manifest_ = manifest;
    tp_devices_ = manifest.ordered_devices;
    spec_ = full_spec;
    apply_tp_spec_slice();
    lb_ = 0;
    le_ = spec_.n_layer;
    dev_ = dev;
    route_dump_ = root->route_dump_;
    const OnDevice on(dev_);
    try {
        model_ = std::make_unique<GgufModel>(GgufModel::open(opt_.gguf));
    } catch (const std::exception& e) {
        err = std::string("plain model TP rank ") + std::to_string(rank) + ": " + e.what();
        return false;
    }
    return load_arch(err);
}

bool PlainModel::load(const PlainOptions& opt, std::string& err) {
    opt_ = opt;
    if (!opt_.dump_routing.empty()) {
        route_dump_ = std::fopen(opt_.dump_routing.c_str(), "wb");
        if (route_dump_ == nullptr) {
            err = "plain model: cannot write " + opt_.dump_routing;
            return false;
        }
    }
    // (a window wider than the CPU kernels' MAXT tokens: the CPU's experts take it in jobs of MAXT, plain_prompt.cpp
    // and expert_pool_dispatch_multi)
    if (opt_.max_t < 1 || opt_.max_t > k::kVerifyMaxT || (opt_.max_cells != 0 && opt_.max_cells < 16)) {
        err = "plain model: the window or the context is out of range";
        return false;
    }
    // the window rule's sizes: a wide window's (up to max_t), else the 8 rows it always had
    if (opt_.max_t > k::kVerifyNarrowT) policy_ = strata::spec::DraftPolicy(opt_.max_t);
    if (opt_.cpu) {
        if (opt_.tp == "2" || opt_.tp == "4") {
            err = "plain model: --tp " + opt_.tp + " is not compatible with --device cpu";
            return false;
        }
        if (opt_.max_cells == 0) opt_.max_cells = 32768;
        return cpu_load(err);
    }
    // the processor's own graphics through Level Zero: the first Level Zero adapter only (plain_generate.cpp's
    // linkless_gpu_adapter chooses it before the devices are listed; a user's SYCL_UR_USE_LEVEL_ZERO_V2=1 is refused)
    if (const sycl::device& dev = Runtime::get().device();
        integrated_gpu(dev) && dev.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        const char* v2 = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
        if (v2 == nullptr || std::strcmp(v2, "0") != 0) {
            err = "plain model: on the processor's own graphics this model needs SYCL_UR_USE_LEVEL_ZERO_V2=0 (the "
                  "driver aborts with the other Level Zero adapter)";
            return false;
        }
    }
    // .strata v1.1 container (Inkling-2-Mini), or a .yskn v2 Inkling-2-Mini text model: dispatch directly to load_loop
    // after running the lifted common topology entry (Inkling2Loop: Split unsupported, Alone/Helper via common selector).
    if (strata::artifact::is_strata_file(opt_.gguf) || strata::artifact::is_yskn_text_file(opt_.gguf)) {
        if (opt_.tp == "2" || opt_.tp == "4") {
            err = "plain model: --tp " + opt_.tp + " is not supported for Inkling-2-Mini loop models";
            return false;
        }
        if (opt_.kv_i4r != 0) {
            err = "plain model: --kv i4r/i6r is not supported for Inkling-2-Mini loop models";
            return false;
        }
        if (!prepare_auto_topology(/*supports_split=*/false, /*supports_helper=*/true, err)) return false;
        return load_loop(err);
    }
    // Secondary ERNIE 5.5 safetensors directory (`ernie5_5_moe`): lifted common topology check before load_ernie.
    if (ernie5_5::is_ernie5_5_dir(opt_.gguf)) {
        if (opt_.tp == "2" || opt_.tp == "4") {
            err = "plain model: --tp " + opt_.tp + " is not supported for ERNIE 5.5 models";
            return false;
        }
        if (opt_.kv_i4r != 0) {
            err = "plain model: --kv i4r/i6r is not supported for ERNIE 5.5 models";
            return false;
        }
        if (!prepare_auto_topology(/*supports_split=*/false, /*supports_helper=*/true, err)) return false;
        return load_ernie(err);
    }
    if (is_suzume_safetensors_dir(opt_.gguf)) {
        if (opt_.tp == "2" || opt_.tp == "4") {
            err = "plain model: --tp " + opt_.tp + " is not supported for Suzume models";
            return false;
        }
        if (!prepare_auto_topology(/*supports_split=*/false, /*supports_helper=*/false, err)) return false;
        return load_suzume(err);
    }
    // Generic .rad v2 / MIX1 v1 container: open directly via RadReader without GGUF skeleton.
    if (strata::rad::RadReader::probe(opt_.gguf) || strata::rad::RadReader::probe_mix(opt_.gguf)) {
        if (Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero)
            strata::platform::drop_file_cache(opt_.gguf);
        if (!open_rad(err)) return false;
        // A looped MoE .rad (Inkling-2-Mini) runs through the loop engine, as the GGUF / .yskn / .strata ones do.
        if (spec_.arch == ModelArch::Inkling2Loop) {
            if (opt_.kv_i4r != 0) {
                err = "plain model: --kv i4r/i6r is not supported for Inkling-2-Mini loop models";
                return false;
            }
            if (!prepare_auto_topology(/*supports_split=*/false, /*supports_helper=*/true, err)) return false;
            return load_loop(err);
        }
        if (!prepare_loop_adapter(err)) return false;
    } else if (is_deepseek_v2_safetensors_dir(opt_.gguf)) {
        try {
            const std::filesystem::path cfg_path = std::filesystem::path(opt_.gguf) / "config.json";
            std::ifstream cf(cfg_path, std::ios::binary);
            if (!cf) {
                err = "plain model: cannot open " + cfg_path.string();
                return false;
            }
            const std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            if (!read_deepseek_v2_config_json(cfg, spec_, err)) return false;
            st_dir_ = std::make_unique<artifact::SafeTensorsDir>(opt_.gguf);
            if (Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero)
                for (const std::string& sp : st_dir_->shard_paths()) strata::platform::drop_file_cache(sp);
        } catch (const std::exception& e) {
            err = std::string("plain model: ") + e.what();
            return false;
        }
    } else {
        // On Level Zero (xe) the device's allocations need free RAM beside them, and the file cache does not count as free
        // there: the model's files left in the cache by a program that read them just before refused the VRAM tier's
        // allocation (B70, 2026-10-19).  So the model's own files leave the cache first; they are read from the drive.
        try {
            if (Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero)
                for (const std::string& path : gguf_split_paths(opt_.gguf)) strata::platform::drop_file_cache(path);
            model_ = std::make_unique<GgufModel>(GgufModel::open(opt_.gguf));
        } catch (const std::exception& e) {
            err = std::string("plain model: ") + e.what();
            return false;
        }
        if (!read_model_spec(model_->meta(), spec_, err) || !open_yskn(err)) return false;
        if (spec_.arch == ModelArch::Ernie55) {
            if (opt_.kv_i4r != 0) {
                err = "plain model: --kv i4r/i6r is not supported for ERNIE 5.5 models";
                return false;
            }
            if (!prepare_auto_topology(/*supports_split=*/false, /*supports_helper=*/true, err)) return false;
            model_.reset();
            return load_ernie(err);
        }
        if (spec_.arch == ModelArch::Inkling2Loop) {
            if (opt_.kv_i4r != 0) {
                err = "plain model: --kv i4r/i6r is not supported for Inkling-2-Mini loop models";
                return false;
            }
            if (!prepare_auto_topology(/*supports_split=*/false, /*supports_helper=*/true, err)) return false;
            return load_loop(err);
        }
        if (!prepare_loop_adapter(err)) return false;
    }
    if (!init_tp_group_and_manifest(err)) return false;
    if (tp_degree_ <= 1 && !prepare_auto_topology(/*supports_split=*/true, /*supports_helper=*/!spec_.dense(), err))
        return false;
    if (!moe_top_k_check(err)) return false;
    auto_max_cells_ = (opt_.max_cells == 0);
    if (auto_max_cells_) {
        int64_t cap = spec_.context_length > 0 ? spec_.context_length : 131072;
        k::RopeScaling rf_tmp, rs_tmp;
        std::string rerr;
        if (rope_scalings(spec_, opt_, rf_tmp, rs_tmp, rerr) &&
            rf_tmp.type != k::RopeScalingType::None && rf_tmp.factor > 1.0 && rf_tmp.orig_ctx >= 1.0) {
            cap = std::max<int64_t>(cap, (int64_t) std::llround(rf_tmp.orig_ctx * rf_tmp.factor));
        }
        if (spec_.arch == ModelArch::Glm5Next || spec_.arch == ModelArch::GigaChat4 ||
            spec_.idx_top_k > 0 || !opt_.qsa_indexer.empty()) {
            cap = std::min<int64_t>(cap, (int64_t) k::kTopkMaxCells);
        }
        auto_max_cap_ = std::clamp<int64_t>(cap, 2048, 262144);
        // Temporary floor while checking layer split / dense GPU block fit; load_qwen / load_glm5 resolves the
        // exact post-weight ceiling on single-GPU runs.
        opt_.max_cells = (opt_.split_auto || !opt_.split_at.empty())
                             ? std::min<int64_t>(auto_max_cap_, 32768)
                             : std::min<int64_t>(auto_max_cap_, 4096);
    }
    if (spec_.arch == ModelArch::SenseNovaLoop) {
        if (opt_.cpu || opt_.encoder || opt_.stream_blocks || !tap_req_.empty() ||
            (opt_.gpu_layers >= 0 && opt_.gpu_layers < spec_.n_layer)) {
            err = "plain model: this SenseNova-Loop path needs GPU-resident blocks"; return false;
        }
    }
    // the layer split: its points (given, or from the GPUs' memory), each rising inside the trunk, a GPU each
    const int64_t nl = spec_.n_layer;
    // the GPUs a split takes, as generate.cpp's: the runtime's first, then the ones --split-device names, else the
    // other cards (the processor's own graphics only by name: its memory is the RAM, which holds the experts already)
    if (opt_.split_auto || !opt_.split_at.empty()) {
        split_devs_.assign(1, 0);
        if (!opt_.split_devices.empty())
            split_devs_.insert(split_devs_.end(), opt_.split_devices.begin(), opt_.split_devices.end());
        else
            for (int d = 1; d < Runtime::count(); ++d)
                if (!device_info(d).integrated) split_devs_.push_back(d);
        for (size_t i = 1; i < split_devs_.size(); ++i)
            if (split_devs_[i] <= 0 || split_devs_[i] >= Runtime::count() ||
                std::count(split_devs_.begin(), split_devs_.end(), split_devs_[i]) > 1) {
                err = "plain model: --split-device names GPU " + std::to_string(split_devs_[i]) +
                      ", not another usable one";
                return false;
            }
    }
    if (opt_.split_auto && !split_auto_points(err)) return false;
    if (auto_max_cells_ && opt_.split_at.empty()) opt_.max_cells = std::min<int64_t>(auto_max_cap_, 4096);
    const std::vector<int64_t>& at = opt_.split_at;
    for (size_t i = 0; i < at.size(); ++i)
        if (at[i] < 1 || at[i] >= nl || (i > 0 && at[i] <= at[i - 1])) {
            err = "plain model: --layer-split takes rising blocks from 1 to " + std::to_string(nl - 1);
            return false;
        }
    if (!at.empty() && at.size() + 1 > split_devs_.size()) {
        err = "plain model: --layer-split needs " + std::to_string(at.size() + 1) + " GPUs, " +
              std::to_string(split_devs_.size()) + " are there for it";
        return false;
    }
    lb_ = 0;
    le_ = at.empty() ? nl : at[0];
    dev_ = tp_degree_ > 1 ? tp_devices_[0] : (at.empty() ? -1 : split_devs_[0]);
    // --gpu-layers: a dense model's blocks after the first N on the CPU (their weights in the RAM, read from the GGUF
    // and packed as --device cpu's), the head on the GPU; not given, from the free VRAM
    if (tp_degree_ <= 1 && opt_.gpu_layers < 0 && spec_.dense() && at.empty() && !opt_.split_auto &&
        opt_.batch_slots == 0 && !opt_.encoder && !opt_.vision && k::cpu::cpu_avx2_ok() && !auto_gpu_layers(err))
        return false;
    // Multi-GPU dense layer split: resolve auto KV format and KV streaming uniformly across all stages.
    if (tp_degree_ <= 1 && spec_.dense() && !at.empty() && opt_.batch_slots == 0 && !opt_.encoder &&
        !auto_gpu_layers(err))
        return false;
    if (spec_.arch == ModelArch::SenseNovaLoop && opt_.gpu_layers >= 0 && opt_.gpu_layers < nl) {
        err = "plain model: SenseNova-Loop does not run blocks on the CPU"; return false;
    }
    if (loop_ad_.active && opt_.gpu_layers >= 0 && opt_.gpu_layers < nl) {
        err = "plain model: Looped Qwen3.8 requires all " + std::to_string(nl) +
              " visits resident on GPU (refusing CPU offload across loop core layers " +
              std::to_string(loop_ad_.core_start) + ".." + std::to_string(loop_ad_.core_end - 1) +
              "; try --kv int8 / --kv tcq4, --kv-resident auto, shorter --max-cells, or --loop-passes 1)";
        return false;
    }
    if (opt_.gpu_layers >= 0 && opt_.gpu_layers < nl && (yskn_ || rad_)) {
        err = "plain model: a .yskn or .rad model's matrices run on the GPU only: every block on it (--gpu-layers, the "
              "free VRAM)";
        return false;
    }
    if (opt_.gpu_layers >= 0 && opt_.gpu_layers < nl) {
        if (!spec_.dense() || !at.empty() || opt_.split_auto || opt_.batch_slots > 0 || opt_.encoder || opt_.vision) {
            err = "plain model: --gpu-layers splits a dense model (qwen35, plamo3) between one GPU and the CPU, with no "
                  "layer split, --batch, pictures or encoder";
            return false;
        }
        if (opt_.gpu_layers == 0) {
            opt_.cpu = true;
            return cpu_load(err);
        }
        if (!k::cpu::cpu_avx2_ok()) {
            err = "plain model: --gpu-layers puts blocks on the CPU, which needs AVX2";
            return false;
        }
        le_ = opt_.gpu_layers;
        opt_.spec = 0;   // the MTP layer reads the last block's rows on the GPU: not with a CPU tail
        if (auto_max_cells_) {
            opt_.max_cells = std::min<int64_t>(auto_max_cap_, 8192);
            auto_max_cells_ = false;
        }
        cpu_tail_ = std::make_unique<PlainCpu>();
        if (!cpu_tail_->load(*model_, spec_, opt_, err, le_, nl)) return false;
        std::fprintf(stderr, "xestrata plain: blocks %lld .. %lld on the CPU (%s), the first %lld and the head on the GPU\n",
                     (long long) le_, (long long) (nl - 1), cpu_tail_->describe().c_str(), (long long) le_);
    }
    // --remote-device / --expert-cache-device1..3: helper GPUs no stage runs on, their contexts made before the
    // experts' RAM copy is registered with any GPU (RemoteExperts::preflight, as generate.cpp's)
    std::vector<int> split_excl;
    if (!at.empty())
        split_excl.assign(split_devs_.begin(), split_devs_.begin() + (std::ptrdiff_t) at.size() + 1);
    if (!preflight_helpers(split_excl, err)) return false;
    {
        const OnDevice on(dev_);
        if (!load_arch(err)) return false;
    }
    for (size_t i = 0; i < at.size(); ++i) {
        auto st = std::make_unique<PlainModel>();
        const int64_t lb = at[i], le = i + 1 < at.size() ? at[i + 1] : nl;
        if (!st->load_stage(opt_, this, lb, le, split_devs_[i + 1], err)) return false;
        next_.push_back(std::move(st));
    }
    if (tp_degree_ > 1) {
        for (int r = 1; r < tp_degree_; ++r) {
            auto peer = std::make_unique<PlainModel>();
            if (!peer->load_tp_rank(opt_, this, r, tp_degree_, tp_group_, tp_manifest_, tp_full_spec_,
                                    tp_devices_[(size_t) r], err)) {
                return false;
            }
            tp_peers_.push_back(std::move(peer));
        }
    }
    finish_experts();
    if (!open_helpers(err)) return false;
    strata::gpu::pin_reserve_release();   // loaded: the pinned memory's last reserve goes back
    set_adapt_period(4 * (int64_t) opt_.adapt_every);
    adapt_auto_ = adapt_period_ > 0 && !opt_.adapt_every_given;
    for (PlainModel* st : (tp_degree_ > 1 ? tp_all_ranks() : chain())) {
        const OnDevice on(st->dev_);
        if (!st->reset(err)) return false;
    }
    register_wss_norms();
    if (tp_degree_ > 1) {
        std::string where;
        for (int r = 0; r < tp_degree_; ++r) {
            where += (where.empty() ? "" : ", ") + strata::gpu::device_name(tp_devices_[(size_t) r]) + " (rank " +
                     std::to_string(r) + ")";
        }
        std::fprintf(stderr, "xestrata plain: tensor parallelism TP=%d (%s, codec=%s): %s\n", tp_degree_,
                     collective_transport_name(tp_group_->transport()), collective_codec_name(tp_group_->codec()),
                     where.c_str());
    } else if (!next_.empty()) {
        std::string where;
        for (PlainModel* st : chain())
            where += (where.empty() ? "" : ", ") + strata::gpu::device_name(st->dev_) + " blocks " +
                     std::to_string(st->lb_) + ".." + std::to_string(st->le_ - 1);
        std::fprintf(stderr, "xestrata plain: a layer split: %s\n", where.c_str());
    }
    return true;
}

void PlainModel::register_wss_norms() {
    if (cpu_ != nullptr || root_ != this) return;
    const size_t N = static_cast<size_t>(spec_.n_embd);
    if (N == 0) return;
    const std::vector<PlainModel*> stages = tp_degree_ > 1 ? tp_all_ranks() : chain();
    for (PlainModel* st : stages) {
        const int dev = st->dev_ >= 0 ? st->dev_ : 0;
        const bool zc = st->rad_zero_centered_norm_;
        for (int64_t l = st->lb_; l < st->le_; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            if (st->glm_ && (size_t) l < st->gblocks_.size()) {
                const GBlock& gb = st->gblocks_[(size_t) l];
                if (gb.attn_norm != nullptr)
                    wss_mgr_.register_norm(dev, pfx + "attn_norm", const_cast<float*>(gb.attn_norm), N,
                                           NormWssManager::NormFormat::F32, false, true);
                if (gb.ffn_norm != nullptr)
                    wss_mgr_.register_norm(dev, pfx + "ffn_norm", const_cast<float*>(gb.ffn_norm), N,
                                           NormWssManager::NormFormat::F32, false, true);
                if (gb.attn_norm_g.w != nullptr)
                    wss_mgr_.register_norm(dev, pfx + "attn_norm_g", const_cast<float*>(gb.attn_norm_g.w), N,
                                           NormWssManager::NormFormat::F32, false, true);
                if (gb.attn_post_g.w != nullptr)
                    wss_mgr_.register_norm(dev, pfx + "attn_post_g", const_cast<float*>(gb.attn_post_g.w), N,
                                           NormWssManager::NormFormat::F32, false, true);
                if (gb.ffn_norm_g.w != nullptr)
                    wss_mgr_.register_norm(dev, pfx + "ffn_norm_g", const_cast<float*>(gb.ffn_norm_g.w), N,
                                           NormWssManager::NormFormat::F32, false, true);
                if (gb.ffn_post_g.w != nullptr)
                    wss_mgr_.register_norm(dev, pfx + "ffn_post_g", const_cast<float*>(gb.ffn_post_g.w), N,
                                           NormWssManager::NormFormat::F32, false, true);
            } else if ((size_t) l < st->blocks_.size()) {
                const Block& b = st->blocks_[(size_t) l];
                if (b.attn_norm != nullptr)
                    wss_mgr_.register_norm(dev, pfx + "attn_norm", const_cast<float*>(b.attn_norm), N,
                                           NormWssManager::NormFormat::F32, zc, true);
                if (b.post_norm != nullptr)
                    wss_mgr_.register_norm(dev, pfx + "post_norm", const_cast<float*>(b.post_norm), N,
                                           NormWssManager::NormFormat::F32, zc, true);
                if (b.attn_post != nullptr)
                    wss_mgr_.register_norm(dev, pfx + "attn_post", const_cast<float*>(b.attn_post), N,
                                           NormWssManager::NormFormat::F32, zc, true);
                if (b.ffn_post != nullptr)
                    wss_mgr_.register_norm(dev, pfx + "ffn_post", const_cast<float*>(b.ffn_post), N,
                                           NormWssManager::NormFormat::F32, zc, true);
            }
        }
        if (st->out_norm_ != nullptr) {
            wss_mgr_.register_norm(dev, "output_norm", const_cast<float*>(st->out_norm_), N,
                                   NormWssManager::NormFormat::F32, zc, true);
        }
        if (st->out_norm_g_.w != nullptr) {
            wss_mgr_.register_norm(dev, "output_norm_g", const_cast<float*>(st->out_norm_g_.w), N,
                                   NormWssManager::NormFormat::F32, false, true);
        }
    }
}

bool PlainModel::apply_norm_wss(float scale, uint64_t seed, bool* changed, std::string& err) {
    if (changed != nullptr) *changed = false;
    if (cpu_ != nullptr) return true;
    return root_->wss_mgr_.apply(scale, seed, spec_.n_layer, changed, err);
}

bool PlainModel::load_stage(const PlainOptions& opt, PlainModel* root, int64_t lb, int64_t le, int dev,
                            std::string& err) {
    opt_ = opt;
    if (opt.reserve_later_mib >= 0) opt_.reserve_mib = opt.reserve_later_mib;   // --vram-reserve-later-mib
    root_ = root;
    lb_ = lb;
    le_ = le;
    dev_ = dev;
    route_dump_ = root->route_dump_;
    const OnDevice on(dev_);
    if (strata::rad::RadReader::probe(opt_.gguf) || strata::rad::RadReader::probe_mix(opt_.gguf)) {
        if (!open_rad(err)) return false;
        return load_arch(err);
    }
    try {
        model_ = std::make_unique<GgufModel>(GgufModel::open(opt_.gguf));
    } catch (const std::exception& e) {
        err = std::string("plain model: ") + e.what();
        return false;
    }
    if (!read_model_spec(model_->meta(), spec_, err) || !open_yskn(err)) return false;
    return load_arch(err);
}

bool PlainModel::load_arch(std::string& err) {
    return (spec_.arch == ModelArch::Glm5Next || spec_.arch == ModelArch::GigaChat4) ? load_glm5(err) : load_qwen(err);
}

// The Usuzumi llama.cpp patch's three counts: K for the windows, Kp for the prompt's chunks (unset: K), Kc for a looped
// core during the prompt (plain_loop.cpp's; none here).  Checked once, on the root (a later stage takes its options).
bool PlainModel::moe_top_k_check(std::string& err) {
    PlainOptions& o = opt_;
    if (o.moe_top_k_core > 0) {
        std::fprintf(stderr, "xestrata plain: --moe-top-k-core %d: this model has no looped core (ignored)\n",
                     o.moe_top_k_core);
        o.moe_top_k_core = 0;
    }
    if (!o.llkv_path.empty()) {
        std::fprintf(stderr, "xestrata plain: --llkv-path: this model has no looped core (ignored)\n");
        o.llkv_path.clear();
    }
    if (o.moe_top_k <= 0 && o.moe_top_k_prefill <= 0 && o.moe_ced_native_k <= 0 && o.moe_ced_theta <= 0.0f) return true;
    if (spec_.n_expert <= 0 || spec_.n_expert_used <= 0) {
        std::fprintf(stderr, "xestrata plain: --moe-top-k/--moe-ced-*: this model routes no experts (ignored)\n");
        o.moe_top_k = o.moe_top_k_prefill = o.moe_ced_native_k = 0;
        o.moe_ced_theta = 0.0f;
        return true;
    }
    for (const auto& [name, v] : {std::pair<const char*, int>{"--moe-top-k", o.moe_top_k},
                                  std::pair<const char*, int>{"--moe-top-k-prefill", o.moe_top_k_prefill}})
        if (v > spec_.n_expert_used) {
            err = std::string("plain model: ") + name + " " + std::to_string(v) + " is past the model's " +
                  std::to_string(spec_.n_expert_used) + " routed experts a token";
            return false;
        }
    if (o.moe_ced_native_k > spec_.n_expert) {
        err = "plain model: --moe-ced-native-k " + std::to_string(o.moe_ced_native_k) +
              " exceeds expert count " + std::to_string(spec_.n_expert);
        return false;
    }
    std::fprintf(stderr, "xestrata plain: routed experts a token: %lld in the windows, %lld in the prompt's chunks (the "
                         "model's %lld; CED native_k=%lld, theta=%.3f)\n",
                 (long long) moe_k(), (long long) moe_kp(), (long long) spec_.n_expert_used,
                 (long long) moe_ced_native_k_eff(), (double) o.moe_ced_theta);
    return true;
}

namespace {

bool kv_rot_supported(const ModelSpec& s) {
    const int hd = static_cast<int>(s.key_length);
    return (hd == 128 || hd == 256) && s.swa_window == 0 &&
           s.arch != ModelArch::Glm5Next && s.arch != ModelArch::GigaChat4 &&
           s.arch != ModelArch::DeepseekV2 && s.arch != ModelArch::Ernie55 &&
           s.arch != ModelArch::Inkling2Loop && s.arch != ModelArch::Plamo3 &&
           s.arch != ModelArch::NemotronH;
}

uint64_t kv_row_bytes_for(const ModelSpec& s, bool i8, int q4, int tcq, int i4r = 0) {
    const int hd = static_cast<int>(s.key_length);
    const uint64_t i8_row = static_cast<uint64_t>(hd) + static_cast<uint64_t>(hd / k::KV_Q8_GROUP) * 2;
    if (i4r != 0)
        return k::kv_i4r_plane_bytes_per_head(hd, i4r, false) +
               k::kv_i4r_plane_bytes_per_head(hd, i4r, true);
    if (tcq != 0) return 2 * k::kv_tcq_bytes_per_head(hd, tcq);
    if (q4 == 1) return 2 * k::kv_q4_bytes_per_head(hd);
    if (q4 == 2) return i8_row + k::kv_q4_bytes_per_head(hd);
    return i8 ? 2 * i8_row : 4 * static_cast<uint64_t>(hd);
}

uint64_t plan_kv_row_bytes(const ModelSpec& s, const PlainOptions& opt) {
    if (!opt.kv_auto || opt.kv_int8 || opt.kv_q4 != 0 || opt.kv_tcq != 0 || opt.kv_i4r != 0)
        return kv_row_bytes_for(s, opt.kv_int8, opt.kv_q4, opt.kv_tcq, opt.kv_i4r);
    if (opt.kv_prefer_rot && kv_rot_supported(s)) return kv_row_bytes_for(s, false, 0, 0, 6);
    return kv_row_bytes_for(s, false, 0, 0, 0);
}

uint64_t plan_attn_layer_kv_bytes(const ModelSpec& s, const PlainOptions& opt, int64_t cells, int64_t nkv) {
    const uint64_t c = static_cast<uint64_t>(std::max<int64_t>(cells, 0));
    if (s.arch == ModelArch::Glm5Next || s.arch == ModelArch::GigaChat4) {
        const int64_t g_qk_rope = s.arch == ModelArch::GigaChat4 ? s.rope_dims : 0;
        const int64_t g_lat_w = s.kv_lora_rank + g_qk_rope;
        const bool need_ic = s.idx_top_k > 0 && s.idx_kpool > 1;
        const bool need_pl = s.idx_top_k > 0 && s.idx_kpool > 0;
        const uint64_t id = static_cast<uint64_t>(std::max<int64_t>(s.idx_key_length, 0));
        const uint64_t kpool = static_cast<uint64_t>(std::max<int64_t>(s.idx_kpool, 1));
        const uint64_t per_cell =
            (need_ic ? 2 * id * 4 : 0ull) +
            (need_pl ? (id * 4 + kpool - 1) / kpool : 0ull) +
            (opt.kv_ram ? 0ull : static_cast<uint64_t>(std::max<int64_t>(g_lat_w, 0)) * 2);
        return c * per_cell;
    }
    return c * static_cast<uint64_t>(std::max<int64_t>(nkv, 1)) * plan_kv_row_bytes(s, opt);
}

uint64_t gdn_layer_state_bytes(const ModelSpec& s) {
    if (s.ssm_d_state <= 0 || s.ssm_dt_rank <= 0) return 0;
    return static_cast<uint64_t>(s.ssm_d_state * s.ssm_dt_rank * s.ssm_d_state +
                                 (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner) * 3) * 4;
}

// Estimates pre-KV VRAM that an unloaded later split stage (si >= 1, blocks [s_lb, s_le)) will occupy:
// non-expert block weights (excluding MoE experts when !dense), output head and MTP non-expert weights on the last
// stage, plus recurrent GDN states and snapshot buffers.
uint64_t stage_fixed_non_kv_bytes(const ModelSpec& s, const PlainOptions& opt, const GgufModel* model,
                                  const strata::rad::RadReader* rad, const strata::yskn::Container* yskn,
                                  const char* head_nm, bool dense, bool model_mtp, int64_t phys_nl, int64_t s_lb,
                                  int64_t s_le, bool is_last, int n_snap, uint64_t fallback_per_layer_b) {
    uint64_t weight_b = 0;
    if (rad != nullptr) {
        for (size_t i = 0; i < rad->entry_count(); ++i) {
            const strata::rad::RadFileEntry& e = rad->entry(i);
            const std::string_view nm = rad->entry_name(e);
            if (nm.rfind("blk.", 0) == 0) {
                const int64_t l = std::strtoll(nm.data() + 4, nullptr, 10);
                if (l >= s_lb && l < s_le) weight_b += rad_repacked_entry_bytes(*rad, e);
            } else if (is_last && (nm == "output_norm.weight" || nm == "output.weight" || nm == "output.vrow" ||
                                   nm.rfind("output.k", 0) == 0)) {
                weight_b += rad_repacked_entry_bytes(*rad, e);
            }
        }
    } else if (model != nullptr) {
        const bool ext_mtp = model_mtp && !opt.mtp_safetensors.empty();
        for (size_t i = 0; i < model->size(); ++i) {
            for (const TensorInfo& ti : model->shard(i).tensors()) {
                if (ti.name.rfind("blk.", 0) == 0) {
                    if (!dense && ti.name.find("_exps.weight") != std::string::npos) continue;
                    const int64_t l = std::strtoll(ti.name.c_str() + 4, nullptr, 10);
                    if ((l >= s_lb && l < s_le) || (is_last && model_mtp && !ext_mtp && l == phys_nl))
                        weight_b += uploaded_bytes(ti);
                } else if (is_last && (ti.name == head_nm || ti.name == "output_norm.weight")) {
                    weight_b += uploaded_bytes(ti);
                }
            }
        }
        if (is_last && ext_mtp) weight_b += file_size_or_zero(opt.mtp_safetensors);
    }
    if (yskn != nullptr) {
        for (const strata::yskn::TensorDesc& t : yskn->tensors()) {
            if (t.role == "embedding") continue;
            uint64_t b = t.stream_bytes + 24576 + static_cast<uint64_t>(t.physical_rows) * 6 +
                         static_cast<uint64_t>(t.cols) + (t.has_rot_out ? static_cast<uint64_t>(t.physical_rows) : 0ull);
            if (t.name.find("linear_attn.out_proj") != std::string::npos) b += static_cast<uint64_t>(t.cols) * 4;
            else if (t.name.find("linear_attn.in_proj_qkv") != std::string::npos ||
                     t.name.find("linear_attn.in_proj_z") != std::string::npos)
                b += static_cast<uint64_t>(t.rows) * 4;
            if (t.name.rfind("layers.", 0) == 0) {
                const int64_t l = std::strtoll(t.name.c_str() + 7, nullptr, 10);
                if (l >= s_lb && l < s_le) weight_b += b;
            } else if (is_last && t.name == "lm_head") {
                weight_b += b;
            }
        }
    }
    if (weight_b == 0 && fallback_per_layer_b > 0 && s_le > s_lb) {
        weight_b = fallback_per_layer_b * static_cast<uint64_t>(s_le - s_lb);
    }
    uint64_t gdn_b = 0;
    const uint64_t rb = gdn_layer_state_bytes(s);
    if (rb > 0) {
        int64_t n_gdn = 0;
        for (int64_t l = s_lb; l < s_le; ++l)
            if (s.recurrent[static_cast<size_t>(l)]) ++n_gdn;
        const uint64_t mult = static_cast<uint64_t>(1 + std::max(0, n_snap)) *
                              (!is_last && model_mtp && opt.pipeline_windows >= 2 ? 2ull : 1ull);
        gdn_b = static_cast<uint64_t>(n_gdn) * rb * mult;
    }
    return weight_b + gdn_b;
}

}  // namespace

// --kv not given: the FP16 cache unless it leaves blocks off the GPU (whose CPU forward costs far more than the
// cache's rounding); then the first of INT8, tcq5 and tcq4 (heads of 256, not PLaMo 3's: kv_tcq.hpp) with which the
// GPU holds them all, else the smallest.  In this order each rounds the cache a little more than the one before.
// Not bound by the context length: the quality line is read as the increase over the FP16 floor (a second FP16 run
// at the same settings), and on Qwen3.6 32K that increase is int8 +0.0006, tcq5 +0.0016 nat (kl_median, 2026-11-15
// user decision), so the pick keeps taking the least rounding that fits.  The dense and the MoE pick share this; an
// explicit --kv is untouched.
template <typename Fits, typename KvRow>
void PlainModel::auto_kv_format(Fits fits, KvRow kv_row, int64_t nl) {
    if (!(opt_.kv_auto && opt_.kv_i4r == 0 && opt_.kv_tcq == 0 && opt_.kv_q4 == 0 && !opt_.kv_int8)) return;
    const ModelSpec& s = spec_;
    const int hd = (int) s.key_length;
    // i6r is the default K/V where the model takes the rotated midrise codes (kv_i4r.hpp): head_dim 128 or 256, no
    // sliding-window ring, and not an architecture with its own cache (MLA's latent, ERNIE-5.5's fp8, Inkling-2-Mini /
    // PLaMo 3's window, NemotronH's hybrid).  Anything else keeps the FP16 / int8 / trellis pick below.  The row bytes
    // are computed here (not through kv_row, whose MoE form has no i4r term) so both the dense and MoE fits agree.
    const bool rot_ok = kv_rot_supported(s);
    if (opt_.kv_prefer_rot && rot_ok) {
        // tight VRAM prefers the smaller i4r to keep expert headroom; otherwise i6r (the default) first
        const int order[2] = {tight_vram_ ? 4 : 6, tight_vram_ ? 6 : 4};
        for (int bits : order) {
            if (fits(k::kv_i4r_plane_bytes_per_head(hd, bits, false) +
                         k::kv_i4r_plane_bytes_per_head(hd, bits, true), nullptr) == nl) {
                opt_.kv_i4r = bits;
                std::fprintf(stderr, "xestrata plain: the K/V cache in i%dr (rotated %d-bit; --kv fp16 keeps 16-bit%s)\n",
                             bits, bits, bits == 4 ? ", tight VRAM" : "");
                return;
            }
        }
        // neither rotated form holds every block: fall through to the int8 / trellis pick (and the caller's streaming)
    }
    const int64_t f16 = fits(kv_row(false, 0, 0), nullptr);
    if (f16 >= nl) return;   // FP16 holds every block: keep it
    // (a streamed cache takes no trellis code: it has no host copy)
    const bool tc_ok = s.key_length == 256 && s.arch != ModelArch::Plamo3 && kv_stream_slots_ == 0;
    struct Pick { bool i8; int tcq; const char* name; };
    const Pick picks[] = {{true, 0, "int8"}, {false, 5, "tcq5"}, {false, 4, "tcq4"}};
    const Pick* take = &picks[0];
    for (const Pick& p : picks) {
        if (p.tcq != 0 && !tc_ok) continue;
        take = &p;
        if (fits(kv_row(p.i8, 0, p.tcq), nullptr) == nl) break;
    }
    opt_.kv_int8 = take->i8;
    opt_.kv_tcq = take->tcq;
    std::fprintf(stderr, "xestrata plain: the K/V cache in %s (with FP16's, the GPU would hold %lld of the %lld "
                         "blocks; --kv fp16 keeps it)\n", take->name, (long long) f16, (long long) nl);
}

// The points from the GPUs' memory and links.  Each GPU's share of the MoE layers is in proportion to the memory it has
// for them (its free memory, less its reserve, and the head on the last), so that each GPU's tier holds about the same
// part of its layers' experts; except a GPU whose link from the host is less than half the first's: it takes only the
// layers its tier holds whole, since a prompt chunk copies each of its layers' missed experts over that link.  GLM-5.3-
// Flash on a B70 and an RTX 4070 behind the chipset (Gen4 x4, 4.3x slower): a 4K prompt 100 tok/s with the 4070's
// share by memory (11 layers), 149 with the 2 layers and the MTP layer it holds whole, 165 on the B70 alone; the
// decode 12.0, 11.3 and 10.8 tok/s (2026-10-20).
bool PlainModel::auto_gpu_layers(std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t nl = s.n_layer;
    const bool is_split = !opt_.split_at.empty();
    size_t f = 0, t = 0;
    {
        const OnDevice on(dev_);
        if (!strata::gpu::mem_info(&f, &t)) { err = "plain model: the device's memory is unknown"; return false; }
    }
    const uint64_t free_b = counted_free(f, f, opt_.vram_free_mib);   // (mem_info applies XESTRATA_VRAM_LIMIT_MIB)
    const VramTierProfile vp = detect_vram_tier_profile(t, free_b);
    tight_vram_ = is_split ? false : vp.tight;
    tight_omit_mtp_ = false;
    // each block's weights; the head and the final norm; a block's K/V (a sliding-window layer's ring: the window and
    // a prompt chunk) or recurrent state.  When loop_ad_.active, base weights belong only to physical layers (shared
    // across passes), while per-visit GDN state, Full-Attn KV and QSA indexers count for every visit.
    const int64_t phys_nl = loop_ad_.active ? loop_ad_.phys_layers : nl;
    std::vector<uint64_t> phys_block((size_t) phys_nl, 0);
    std::vector<uint64_t> block((size_t) nl, 0);
    uint64_t head = 0, mtp_weights = 0;
    const bool ext_mtp = !opt_.mtp_safetensors.empty() && opt_.spec >= 2 &&
                         (s.arch == ModelArch::Qwen35 || s.arch == ModelArch::SenseNovaLoop);
    const bool mtp = ext_mtp || (model_ != nullptr && opt_.spec >= 2 && s.n_nextn == 1 &&
                                 (s.arch == ModelArch::Qwen35 || s.arch == ModelArch::SenseNovaLoop) &&
                                 model_->find("blk." + std::to_string(phys_nl) + ".nextn.eh_proj.weight") != nullptr);
    if (rad_ != nullptr) {
        for (size_t i = 0; i < rad_->entry_count(); ++i) {
            const strata::rad::RadFileEntry& e = rad_->entry(i);
            const std::string_view nm = rad_->entry_name(e);
            if (nm.rfind("blk.", 0) == 0) {
                const int64_t l = std::strtoll(nm.data() + 4, nullptr, 10);
                if (l >= 0 && l < phys_nl) phys_block[(size_t) l] += rad_repacked_entry_bytes(*rad_, e);
            } else if (nm == "output_norm.weight" || nm == "output.weight" || nm == "output.vrow" ||
                       nm.rfind("output.k", 0) == 0) {
                head += rad_repacked_entry_bytes(*rad_, e);
            }
        }
    } else if (model_ != nullptr) {
        for (size_t i = 0; i < model_->size(); ++i)
            for (const TensorInfo& ti : model_->shard(i).tensors()) {
                const uint64_t b = uploaded_bytes(ti);
                if (ti.name.rfind("blk.", 0) == 0) {
                    const int64_t l = std::strtoll(ti.name.c_str() + 4, nullptr, 10);
                    if (l >= 0 && l < phys_nl) phys_block[(size_t) l] += b;
                    else if (mtp && !ext_mtp && l == phys_nl) mtp_weights += b;
                } else if (ti.name == head_name() || ti.name == "output_norm.weight") {
                    head += b;
                }
            }
    }
    if (ext_mtp) mtp_weights = file_size_or_zero(opt_.mtp_safetensors);
    if (loop_ad_.active) {
        // Pre-folded WorkspaceEntry, CrossPassMixer and per-pass LoRAs beside base weights
        const uint64_t ckpt_b = file_size_or_zero(opt_.loop_ckpt);
        head += ckpt_b + (uint64_t) std::max(0, loop_ad_.num_passes - 1) * (100ull << 20);
    }
    uint64_t yskn_scratch_b = 0;
    if (yskn_) {   // the matrices the skeleton lacks: their codes, tables, scales and signs, and the products' scratch
        const int64_t lanes = (int64_t) Runtime::get().device().get_info<sycl::info::device::max_compute_units>() * 256;
        for (const strata::yskn::TensorDesc& t : yskn_->tensors()) {
            if (t.role == "embedding") continue;
            // the codes in the device order, the int8 and FP16 tables (24 KiB), tau and the scale (6 a row), the
            // signs, the GDN's V-head order (upload_yskn)
            uint64_t b = t.stream_bytes + 24576 + (uint64_t) t.physical_rows * 6 + (uint64_t) t.cols +
                         (t.has_rot_out ? (uint64_t) t.physical_rows : 0);
            if (t.name.find("linear_attn.out_proj") != std::string::npos) b += (uint64_t) t.cols * 4;
            else if (t.name.find("linear_attn.in_proj_qkv") != std::string::npos ||
                     t.name.find("linear_attn.in_proj_z") != std::string::npos)
                b += (uint64_t) t.rows * 4;
            if (t.name.rfind("layers.", 0) == 0) {
                const int64_t l = std::strtoll(t.name.c_str() + 7, nullptr, 10);
                if (l >= 0 && l < nl) block[(size_t) l] += b;
            } else if (t.name == "lm_head") {
                head += b;
            }
            k::YsknDev d;
            d.rows = t.physical_rows;
            d.cols = t.cols;
            d.n_workers = yskn_workers(d.rows, d.cols, lanes);
            yskn_scratch_b = std::max<uint64_t>(yskn_scratch_b, k::yskn_scratch_bytes(d, opt_.max_t));
        }
        size_t w16 = 0, x16 = 0, yrot = 0;
        yskn_prompt_sizes(*yskn_, yskn_prompt_rows_for(t), w16, x16, yrot);
        yskn_scratch_b += w16 + x16 + yrot;
    }
    const int64_t nkv = std::max<int64_t>(1, s.n_head_kv.empty() ? 1 : *std::max_element(s.n_head_kv.begin(), s.n_head_kv.end()));
    const int64_t chunk = std::max<int64_t>(opt_.prompt_chunk, opt_.max_t);
    // a cell's K and V of one KV head in the --kv format (int8, q4: kv_q4 1 or 2, tcq: its bits, i4r: its bits)
    const auto kv_row = [&](bool i8, int q4, int tcq, int i4r = 0) -> uint64_t {
        const int hd = (int) s.key_length;
        const uint64_t i8_row = (uint64_t) hd + (uint64_t) hd / k::KV_Q8_GROUP * 2;
        if (i4r != 0)
            return k::kv_i4r_plane_bytes_per_head(hd, i4r, false) + k::kv_i4r_plane_bytes_per_head(hd, i4r, true);
        if (tcq != 0) return 2 * k::kv_tcq_bytes_per_head(hd, tcq);
        if (q4 == 1) return 2 * k::kv_q4_bytes_per_head(hd);
        if (q4 == 2) return i8_row + k::kv_q4_bytes_per_head(hd);
        return i8 ? 2 * i8_row : 4 * (uint64_t) hd;
    };
    std::vector<uint64_t> kv_cells((size_t) nl, 0);
    const char* qsa_mode_env = strata::env_get("QSA_MODE");
    const std::string qsa_mode_s = qsa_mode_env ? std::string(qsa_mode_env) : std::string();
    const bool qsa_env_off = qsa_mode_s == "off";
    const bool qsa_pre_loop = qsa_mode_s == "pre_loop";
    const char* qsa_dense = strata::env_get("SENSENOVA_QSA_DENSE");
    const bool qsa_sn = s.arch == ModelArch::SenseNovaLoop && !qsa_env_off &&
                        !(qsa_dense && std::strtol(qsa_dense, nullptr, 10) != 0);
    const bool qsa_q35_sidecar = s.arch == ModelArch::Qwen35 && !qsa_env_off && !opt_.qsa_indexer.empty();
    const bool qsa_q35_gguf = s.arch == ModelArch::Qwen35 && !qsa_env_off && opt_.qsa_indexer.empty();
    if (qsa_q35_sidecar) head += file_size_or_zero(opt_.qsa_indexer);
    const int64_t qsa_cut = loop_ad_.active ? loop_ad_.core_start : 24;
    const int64_t snap_mult = 1 + (mtp ? std::min<int64_t>(opt_.spec - 1, opt_.max_t - 1) : 0);
    const bool gdn_defer_auto = !glm_ && !(mtp && opt_.pipeline_windows >= 2);
    uint64_t rec_snap_b = 0;
    int64_t n_gdn_auto = 0;
    std::vector<bool> phys_counted((size_t) phys_nl, false);
    const int64_t plan_cells = (is_split && auto_max_cells_) ? auto_max_cap_ : opt_.max_cells;
    for (int64_t l = 0; l < nl; ++l) {
        if (is_split && std::binary_search(opt_.split_at.begin(), opt_.split_at.end(), l))
            std::fill(phys_counted.begin(), phys_counted.end(), false);
        const int64_t pl = phys_layer_of(l);
        if (pl >= 0 && pl < phys_nl && !phys_counted[(size_t) pl]) {
            block[(size_t) l] += phys_block[(size_t) pl];
            phys_counted[(size_t) pl] = true;
        }
        if (s.arch == ModelArch::SenseNovaLoop && l != pl && l < phys_nl && !phys_counted[(size_t) l]) {
            // SenseNova-Loop stores per-visit QSA indexer tensors under blk.<visit>.indexer.* for looped visits.
            block[(size_t) l] += phys_block[(size_t) l];
            phys_counted[(size_t) l] = true;
        }
        const bool has_qsa_here =
            !s.recurrent[(size_t) l] && (!qsa_pre_loop || pl < qsa_cut) &&
            ((qsa_sn && model_ != nullptr && model_->find("blk." + std::to_string(l) + ".indexer.q_proj.weight") != nullptr) ||
             qsa_q35_sidecar ||
             (qsa_q35_gguf && model_ != nullptr && model_->find("blk." + std::to_string(pl) + ".indexer.q_proj.weight") != nullptr));
        if (has_qsa_here)
            block[(size_t) l] += (uint64_t) (plan_cells / 4 + 1) * 128 * 4 +
                                 (uint64_t) (4 + 3 * opt_.max_t) * 128 * 4 + 4;
        const int64_t cells = s.layer_swa(l) ? std::min<int64_t>(plan_cells, s.swa_window + chunk) : plan_cells;
        if (s.recurrent[(size_t) l]) {
            const uint64_t rb = (uint64_t) (s.ssm_d_state * s.ssm_dt_rank * s.ssm_d_state +
                                            (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner) * 3) * 4;
            block[(size_t) l] += (gdn_defer_auto ? uint64_t{1} : (uint64_t) snap_mult) * rb;
            rec_snap_b += rb;
            ++n_gdn_auto;
        } else {
            kv_cells[(size_t) l] = (uint64_t) (cells * nkv);
        }
    }
    const uint64_t gdn_rec_b = (uint64_t) n_gdn_auto * (uint64_t) opt_.max_t *
                               (uint64_t) (2 * (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner) + 2 * s.ssm_dt_rank) * 4;
    const uint64_t draft_snap_b = opt_.draft_windows > 0
                                      ? (gdn_defer_auto ? gdn_rec_b : (uint64_t) opt_.draft_windows * rec_snap_b)
                                      : (mtp && gdn_defer_auto ? gdn_rec_b : 0);
    uint64_t mtp_kv_cells = mtp ? (uint64_t) plan_cells * (uint64_t) nkv : 0;
    if (is_split) {
        const int n_stages = static_cast<int>(opt_.split_at.size()) + 1;
        std::vector<int64_t> stage_lb(static_cast<size_t>(n_stages), 0);
        std::vector<int64_t> stage_le(static_cast<size_t>(n_stages), nl);
        std::vector<uint64_t> stage_free(static_cast<size_t>(n_stages), 0);
        std::vector<uint64_t> stage_reserve(static_cast<size_t>(n_stages), 0);
        for (int si = 0; si < n_stages; ++si) {
            const size_t idx = static_cast<size_t>(si);
            stage_lb[idx] = si == 0 ? 0 : opt_.split_at[idx - 1];
            stage_le[idx] = si + 1 < n_stages ? opt_.split_at[idx] : nl;
            size_t sf = 0, st = 0;
            {
                const OnDevice on(split_devs_[idx]);
                if (!strata::gpu::mem_info(&sf, &st)) {
                    err = "plain model: a GPU's memory is unknown";
                    return false;
                }
            }
            const uint64_t sfree = si == 0 ? counted_free(sf, sf, opt_.vram_free_mib) : static_cast<uint64_t>(sf);
            const VramTierProfile svp = detect_vram_tier_profile(st, sfree);
            const uint64_t spad =
                (yskn_ || rad_) && opt_.draft_reserve_bytes > 0 ? (448ull << 20) : svp.prompt_pad_bytes;
            const int64_t res_mib =
                si == 0 ? opt_.reserve_mib : (opt_.reserve_later_mib >= 0 ? opt_.reserve_later_mib : opt_.reserve_mib);
            stage_free[idx] = sfree;
            stage_reserve[idx] =
                (res_mib >= 0 ? (static_cast<uint64_t>(res_mib) << 20)
                              : core::vram_room(st, /*parts*/ 1, kTierRoomLeast) + spad) +
                yskn_scratch_b + (si + 1 == n_stages ? head + draft_snap_b + opt_.draft_reserve_bytes : 0);
        }
        const auto fits_stages = [&](uint64_t row, uint64_t* bytes) -> int64_t {
            int64_t fit_n = 0;
            uint64_t sum_b = 0;
            bool all_ok = true;
            for (int si = 0; si < n_stages; ++si) {
                const size_t idx = static_cast<size_t>(si);
                uint64_t used = stage_reserve[idx] + (si + 1 == n_stages ? mtp_weights + mtp_kv_cells * row : 0);
                if (used > stage_free[idx]) all_ok = false;
                for (int64_t l = stage_lb[idx]; l < stage_le[idx]; ++l) {
                    const uint64_t need_l = block[static_cast<size_t>(l)] + kv_cells[static_cast<size_t>(l)] * row;
                    if (used + need_l <= stage_free[idx]) {
                        used += need_l;
                        ++fit_n;
                    } else {
                        all_ok = false;
                    }
                    sum_b += need_l;
                }
            }
            if (bytes != nullptr) *bytes += sum_b + mtp_weights + mtp_kv_cells * row;
            return all_ok ? nl : std::min<int64_t>(fit_n, std::max<int64_t>(nl - 1, 0));
        };
        auto_kv_format(fits_stages, kv_row, nl);
        const int64_t fit_s = fits_stages(kv_row(opt_.kv_int8, opt_.kv_q4, opt_.kv_tcq, opt_.kv_i4r), nullptr);
        if (!auto_max_cells_ && fit_s < nl && opt_.kv_resident < 0 && opt_.max_cells >= 65536 &&
            (opt_.kv_tcq == 0 || opt_.kv_auto)) {
            const int64_t ps = attn_shapes().page_size;
            const int64_t ring = std::min<int64_t>(opt_.max_cells, (32768 + opt_.max_t + ps - 1) / ps * ps);
            for (int64_t l = 0; l < nl; ++l)
                if (!s.recurrent[static_cast<size_t>(l)] && !s.layer_swa(l))
                    kv_cells[static_cast<size_t>(l)] = static_cast<uint64_t>(ring * nkv);
            if (mtp) mtp_kv_cells = static_cast<uint64_t>(ring * nkv);
            if (opt_.kv_tcq != 0) {
                opt_.kv_tcq = 0;
                opt_.kv_int8 = fits_stages(kv_row(false, 0, 0), nullptr) < nl;
                std::fprintf(stderr, "xestrata plain: the K/V cache in %s for KV streaming\n",
                             opt_.kv_int8 ? "int8" : "fp16");
            }
            kv_stream_auto_ = true;
            if (first())
                std::fprintf(stderr, "xestrata plain: the resident K/V does not fit beside the weights: KV streaming "
                                     "(auto), the last 32768 cells a layer in VRAM\n");
        }
        return true;
    }
    // the window's and the prompt's buffers and the driver's share: the layer split's reserve (split_auto_points)
    // - the device's room, core::vram_room, plus the 1 GiB this stage's windows and prompt path take (a .yskn model
    // counts its prompt scratch in yskn_scratch_b and open_dense shrinks the chunk when a post-load drafter reserves
    // VRAM beside it)
    const uint64_t prompt_pad = (yskn_ || rad_) && opt_.draft_reserve_bytes > 0 ? (448ull << 20) : vp.prompt_pad_bytes;
    const uint64_t reserve = (opt_.reserve_mib >= 0
                                  ? (uint64_t) opt_.reserve_mib << 20
                                  : core::vram_room(t, /*parts*/ 1, kTierRoomLeast) + prompt_pad) +
                             draft_snap_b + opt_.draft_reserve_bytes;
    // the blocks the GPU holds in order with the K/V's rows of `row` bytes, and the bytes they take
    const auto fits = [&](uint64_t row, uint64_t* bytes) {
        uint64_t used = head + reserve + yskn_scratch_b + mtp_weights + mtp_kv_cells * row;
        int64_t n = 0;
        while (n < nl && used + block[(size_t) n] + kv_cells[(size_t) n] * row <= free_b) {
            used += block[(size_t) n] + kv_cells[(size_t) n] * row;
            ++n;
        }
        if (bytes != nullptr) *bytes += mtp_weights + mtp_kv_cells * row;
        if (bytes != nullptr)
            for (int64_t l = 0; l < nl; ++l) *bytes += block[(size_t) l] + kv_cells[(size_t) l] * row;
        return n;
    };
    auto_kv_format(fits, kv_row, nl);
    uint64_t total = 0;
    int64_t fit = fits(kv_row(opt_.kv_int8, opt_.kv_q4, opt_.kv_tcq, opt_.kv_i4r), &total);
    // Tight VRAM profile (#18): omit optional built-in MTP head when keeping it would spill trunk blocks onto CPU.
    if (fit < nl && vp.omit_aux_head_on_spill && mtp && !ext_mtp) {
        const uint64_t saved_w = mtp_weights, saved_kv = mtp_kv_cells;
        mtp_weights = 0;
        mtp_kv_cells = 0;
        uint64_t total_no_mtp = 0;
        const int64_t fit_no_mtp = fits(kv_row(opt_.kv_int8, opt_.kv_q4, opt_.kv_tcq, opt_.kv_i4r), &total_no_mtp);
        if (fit_no_mtp > fit) {
            const int64_t fit_before = fit;
            tight_omit_mtp_ = true;
            fit = fit_no_mtp;
            total = total_no_mtp;
            std::fprintf(stderr,
                         "xestrata plain: tight VRAM profile (%.1f GiB): omitting optional MTP head to avoid "
                         "spilling trunk blocks (%lld -> %lld of %lld blocks on GPU; XESTRATA_TIGHT_VRAM=0 keeps it)\n",
                         static_cast<double>(t) / 1073741824.0, static_cast<long long>(fit_before),
                         static_cast<long long>(fit_no_mtp), static_cast<long long>(nl));
        } else {
            mtp_weights = saved_w;
            mtp_kv_cells = saved_kv;
        }
    }
    // --kv-resident auto: where no K/V format keeps every block on the GPU, plan the streaming ring instead
    // (resolve_kv_resident checks the RAM and plans it): streaming reads the whole non-resident context over PCIe
    // every token, so it is only for the contexts the resident form cannot hold -- where that form fits, streaming
    // measured 45-76% slower decode (B70, RTX 4070, RX 9060 XT, 2026-11-15).  Qwen3.8's auto (29ad2c249) has no
    // VRAM condition: its QSA reads only the selected cells, so streaming costs it nothing.  The trellis codes have
    // no host copy (kv_q8.hpp): an auto pick of one goes back to FP16, or int8 where FP16's ring leaves blocks off.
    if (fit < nl && opt_.kv_resident < 0 && opt_.max_cells >= 65536 && (opt_.kv_tcq == 0 || opt_.kv_auto)) {
        const int64_t ps = attn_shapes().page_size;
        const int64_t ring = std::min<int64_t>(opt_.max_cells, (32768 + opt_.max_t + ps - 1) / ps * ps);
        for (int64_t l = 0; l < nl; ++l)
            if (!s.recurrent[(size_t) l] && !s.layer_swa(l)) kv_cells[(size_t) l] = (uint64_t) (ring * nkv);
        if (mtp) mtp_kv_cells = (uint64_t) ring * (uint64_t) nkv;
        if (opt_.kv_tcq != 0) {
            opt_.kv_tcq = 0;
            opt_.kv_int8 = fits(kv_row(false, 0, 0), nullptr) < nl;
            std::fprintf(stderr, "xestrata plain: the K/V cache in %s for KV streaming\n", opt_.kv_int8 ? "int8" : "fp16");
        }
        total = 0;
        fit = fits(kv_row(opt_.kv_int8, opt_.kv_q4, opt_.kv_tcq, opt_.kv_i4r), &total);
        kv_stream_auto_ = true;
        if (first())
            std::fprintf(stderr, "xestrata plain: the resident K/V does not fit beside the weights: KV streaming "
                                 "(auto), the last 32768 cells a layer in VRAM\n");
    }
    if (fit == nl) return true;   // every block on the GPU (gpu_layers stays -1)
    if (loop_ad_.active) {
        std::fprintf(stderr, "xestrata plain: WARNING: %.2f GiB VRAM free, Looped (T=%d) needs %.2f GiB for all %lld "
                             "visits (head+adapter+reserve %.2f GiB, blocks+KV+state %.2f GiB; only %lld visits fit); "
                             "not offloading loop core layers %d..%d onto CPU\n",
                     static_cast<double>(free_b) / 1073741824.0, loop_ad_.num_passes,
                     static_cast<double>(head + reserve + yskn_scratch_b + total) / 1073741824.0, (long long) nl,
                     static_cast<double>(head + reserve + yskn_scratch_b) / 1073741824.0,
                     static_cast<double>(total) / 1073741824.0,
                     (long long) fit, loop_ad_.core_start, loop_ad_.core_end - 1);
    }
    opt_.gpu_layers = head + reserve + yskn_scratch_b > free_b ? 0 : fit;   // below the head and the reserve: the CPU alone
    std::fprintf(stderr, "xestrata plain: %.2f GiB of VRAM free, the head and a reserve %.2f GiB, the blocks %.2f GiB: %s\n",
                 static_cast<double>(free_b) / 1073741824.0,
                 static_cast<double>(head + reserve + yskn_scratch_b) / 1073741824.0,
                 static_cast<double>(total) / 1073741824.0,
                 opt_.gpu_layers == 0 ? "the CPU alone" : ("the first " + std::to_string(fit) + " blocks on the GPU").c_str());
    return true;
}

bool PlainModel::prepare_auto_topology(bool supports_split, bool supports_helper, std::string& err) {
    if (layer_split_off_env()) {
        set_single_gpu_latch(true);
        opt_.split_auto = false;
        opt_.split_at.clear();
        opt_.split_devices.clear();
        opt_.split_roles_helper = false;
        opt_.split_roles_mode = SplitRolesMode::Any;
        opt_.split_roles_explicit = false;
        opt_.split_skip_if_fits = false;
        opt_.remote_device.clear();
        opt_.expert_cache_remote = {};
        opt_.pipeline_windows = 0;
        opt_.pipeline_windows_auto = false;
        opt_.tp = "off";
        opt_.batch_groups = 1;
        return true;
    }

    const char* role_env = strata::env_get("SPLIT_ROLE");
    const std::string role = role_env != nullptr ? role_env : "";
    if (!role.empty() && role != "split" && role != "helper") {
        err = "plain model: XESTRATA_SPLIT_ROLE must be 'split' or 'helper' (got '" + role + "')";
        return false;
    }

    const bool has_manual_remote = !opt_.remote_device.empty() || opt_.expert_cache_remote[0] > 0 ||
                                   opt_.expert_cache_remote[1] > 0 || opt_.expert_cache_remote[2] > 0;
    const bool has_split_roles =
        opt_.split_roles_explicit || opt_.split_roles_helper || opt_.split_roles_mode != SplitRolesMode::Any;

    // Standalone --split-roles or XESTRATA_SPLIT_ROLE promotes to --layer-split auto (v5 §4.3.2).
    if (!opt_.split_auto && opt_.split_at.empty() && !has_manual_remote && (has_split_roles || !role.empty())) {
        opt_.split_auto = true;
    }

    // Contradiction checks (v5 §4.3.1): fixed K + explicit helper/auto-elastic or auto-only flags, or manual remote
    // mixed with auto/roles/role force.
    if (!opt_.split_at.empty()) {
        if (!supports_split) {
            err = "plain model: explicit --layer-split is not supported for this model architecture";
            return false;
        }
        if (role == "helper" || (opt_.split_roles_explicit && opt_.split_roles_mode != SplitRolesMode::Any) ||
            opt_.split_roles_helper) {
            err = "plain model: explicit --layer-split contradicts helper role restriction";
            return false;
        }
    }
    if (has_manual_remote && (opt_.split_auto || has_split_roles || !role.empty())) {
        err = "plain model: manual --remote-device / --expert-cache-device1..3 cannot be combined with "
              "--layer-split auto, --split-roles, or XESTRATA_SPLIT_ROLE";
        return false;
    }
    if (role == "split" && !supports_split) {
        err = "plain model: XESTRATA_SPLIT_ROLE=split is not supported for this model architecture";
        return false;
    }
    if (role == "helper" && !supports_helper) {
        err = "plain model: XESTRATA_SPLIT_ROLE=helper is not supported for this model architecture";
        return false;
    }
    if (role == "split" && (opt_.split_roles_explicit || opt_.split_roles_helper) &&
        (opt_.split_roles_mode != SplitRolesMode::Any || opt_.split_roles_helper)) {
        err = "plain model: XESTRATA_SPLIT_ROLE=split contradicts explicit --split-roles restriction";
        return false;
    }

    // For non-split architectures (Inkling2Loop, Ernie55, Suzume): resolve Alone vs Helper directly through the
    // shared 8-row selector when --layer-split auto is active (v5 §4.3.2).
    if (!supports_split && opt_.split_auto) {
        std::vector<int> cands{0};
        if (!opt_.split_devices.empty()) {
            cands.insert(cands.end(), opt_.split_devices.begin(), opt_.split_devices.end());
        } else {
            for (int d = 1; d < Runtime::count(); ++d)
                if (!device_info(d).integrated) cands.push_back(d);
        }
        const bool can_helper =
            supports_helper && cands.size() >= 2u && opt_.batch_slots <= 0 && opt_.pipeline_windows <= 0;
        SplitRoleInputs ri;
        ri.alone_ms = 1.0;
        ri.split_ms = 1e30;
        ri.feasible_alone = true;
        ri.feasible_split = false;
        ri.helper_eligible = can_helper;
        ri.helper_held = can_helper ? 1 : 0;
        ri.helper_ms = can_helper ? 0.5 : 1e30;
        ri.roles_helper = opt_.split_roles_helper;
        ri.roles_mode = opt_.split_roles_mode;
        ri.roles_explicit = opt_.split_roles_explicit;
        ri.skip_if_fits = opt_.split_skip_if_fits;
        ri.role = role;
        const SplitRoleChoice ch = choose_split_role(ri);
        if (ch.role == SplitRole::Error) {
            err = "plain model: role selection failed: " + ch.error_reason;
            return false;
        }
        opt_.split_auto = false;
        opt_.split_at.clear();
        if (ch.role == SplitRole::Helper && cands.size() >= 2u) {
            opt_.remote_device = std::to_string(cands[1]);
        }
    }
    return true;
}

bool PlainModel::split_auto_points(std::string& err) {
    opt_.split_at.clear();
    const int n = (int) split_devs_.size();
    if (n < 2) {
        const char* role_env = strata::env_get("SPLIT_ROLE");
        if (role_env != nullptr && role_env[0] != '\0') {
            err = std::string("plain model: XESTRATA_SPLIT_ROLE=") + role_env + " requires at least 2 usable GPUs";
            return false;
        }
        opt_.split_auto = false;
        split_devs_.clear();
        return true;
    }
    const ModelSpec& s = spec_;
    const int64_t M = s.n_moe_layers();
    if (M == 0) {
        // Dense model (M == 0): bypass old `M < n` silent exit and place dense blocks across GPUs (H = false,
        // v5 §4.3.2-4.3.3) through the shared 8-row selector!
        const char* role_env = strata::env_get("SPLIT_ROLE");
        const std::string role = role_env != nullptr ? role_env : "";
        if (role == "helper" ||
            (opt_.split_roles_explicit && opt_.split_roles_mode == SplitRolesMode::Helper) ||
            opt_.split_roles_helper) {
            err = "plain model: dense model has no MoE experts for helper role";
            return false;
        }
        const int64_t nl = s.n_layer;
        const int64_t phys_nl = loop_ad_.active ? loop_ad_.phys_layers : nl;
        std::vector<uint64_t> phys_block(static_cast<size_t>(phys_nl), 0);
        std::vector<uint64_t> yskn_b(static_cast<size_t>(nl), 0);
        uint64_t head = 0, mtp_weights = 0;
        const bool ext_mtp = !opt_.mtp_safetensors.empty() && opt_.spec >= 2 &&
                             (s.arch == ModelArch::Qwen35 || s.arch == ModelArch::SenseNovaLoop);
        const bool mtp = ext_mtp || (model_ != nullptr && opt_.spec >= 2 && s.n_nextn == 1 &&
                                     (s.arch == ModelArch::Qwen35 || s.arch == ModelArch::SenseNovaLoop) &&
                                     model_->find("blk." + std::to_string(phys_nl) + ".nextn.eh_proj.weight") != nullptr);
        if (rad_ != nullptr) {
            for (size_t i = 0; i < rad_->entry_count(); ++i) {
                const strata::rad::RadFileEntry& e = rad_->entry(i);
                const std::string_view nm = rad_->entry_name(e);
                if (nm.rfind("blk.", 0) == 0) {
                    const int64_t l = std::strtoll(nm.data() + 4, nullptr, 10);
                    if (l >= 0 && l < phys_nl) phys_block[static_cast<size_t>(l)] += rad_repacked_entry_bytes(*rad_, e);
                } else if (nm == "output_norm.weight" || nm == "output.weight" || nm == "output.vrow" ||
                           nm.rfind("output.k", 0) == 0) {
                    head += rad_repacked_entry_bytes(*rad_, e);
                }
            }
        } else if (model_ != nullptr) {
            for (size_t i = 0; i < model_->size(); ++i)
                for (const TensorInfo& ti : model_->shard(i).tensors()) {
                    const uint64_t b = uploaded_bytes(ti);
                    if (ti.name.rfind("blk.", 0) == 0) {
                        const int64_t l = std::strtoll(ti.name.c_str() + 4, nullptr, 10);
                        if (l >= 0 && l < phys_nl) phys_block[static_cast<size_t>(l)] += b;
                        else if (mtp && !ext_mtp && l == phys_nl) mtp_weights += b;
                    } else if (ti.name == head_name() || ti.name == "output_norm.weight") {
                        head += b;
                    }
                }
        }
        if (ext_mtp) mtp_weights = file_size_or_zero(opt_.mtp_safetensors);
        if (loop_ad_.active) {
            const uint64_t ckpt_b = file_size_or_zero(opt_.loop_ckpt);
            head += ckpt_b + static_cast<uint64_t>(std::max(0, loop_ad_.num_passes - 1)) * (100ull << 20);
        }
        uint64_t yskn_dev_scratch = 0;
        if (yskn_) {
            const int64_t lanes =
                static_cast<int64_t>(Runtime::get().device().get_info<sycl::info::device::max_compute_units>()) * 256;
            for (const strata::yskn::TensorDesc& td : yskn_->tensors()) {
                if (td.role == "embedding") continue;
                uint64_t b = td.stream_bytes + 24576 + static_cast<uint64_t>(td.physical_rows) * 6 +
                             static_cast<uint64_t>(td.cols) +
                             (td.has_rot_out ? static_cast<uint64_t>(td.physical_rows) : 0);
                if (td.name.find("linear_attn.out_proj") != std::string::npos) b += static_cast<uint64_t>(td.cols) * 4;
                else if (td.name.find("linear_attn.in_proj_qkv") != std::string::npos ||
                         td.name.find("linear_attn.in_proj_z") != std::string::npos)
                    b += static_cast<uint64_t>(td.rows) * 4;
                if (td.name.rfind("layers.", 0) == 0) {
                    const int64_t l = std::strtoll(td.name.c_str() + 7, nullptr, 10);
                    if (l >= 0 && l < nl) yskn_b[static_cast<size_t>(l)] += b;
                } else if (td.name == "lm_head") {
                    head += b;
                }
                k::YsknDev d;
                d.rows = td.physical_rows;
                d.cols = td.cols;
                d.n_workers = yskn_workers(d.rows, d.cols, lanes);
                yskn_dev_scratch = std::max<uint64_t>(yskn_dev_scratch, k::yskn_scratch_bytes(d, opt_.max_t));
            }
        }
        const auto yskn_scratch_for = [&](size_t dev_total_b) -> uint64_t {
            if (!yskn_) return 0;
            size_t w16 = 0, x16 = 0, yrot = 0;
            yskn_prompt_sizes(*yskn_, yskn_prompt_rows_for(dev_total_b), w16, x16, yrot);
            return yskn_dev_scratch + w16 + x16 + yrot;
        };
        const int64_t nkv = std::max<int64_t>(
            1, s.n_head_kv.empty() ? 1 : *std::max_element(s.n_head_kv.begin(), s.n_head_kv.end()));
        const int64_t chunk = std::max<int64_t>(opt_.prompt_chunk, opt_.max_t);
        const char* qsa_mode_env = strata::env_get("QSA_MODE");
        const std::string qsa_mode_s = qsa_mode_env ? std::string(qsa_mode_env) : std::string();
        const bool qsa_env_off = qsa_mode_s == "off";
        const bool qsa_pre_loop = qsa_mode_s == "pre_loop";
        const char* qsa_dense = strata::env_get("SENSENOVA_QSA_DENSE");
        const bool qsa_sn = s.arch == ModelArch::SenseNovaLoop && !qsa_env_off &&
                            !(qsa_dense && std::strtol(qsa_dense, nullptr, 10) != 0);
        const bool qsa_q35_sidecar = s.arch == ModelArch::Qwen35 && !qsa_env_off && !opt_.qsa_indexer.empty();
        const bool qsa_q35_gguf = s.arch == ModelArch::Qwen35 && !qsa_env_off && opt_.qsa_indexer.empty();
        if (qsa_q35_sidecar) head += file_size_or_zero(opt_.qsa_indexer);
        const int64_t qsa_cut = loop_ad_.active ? loop_ad_.core_start : 24;
        const int64_t snap_mult = 1 + (mtp ? std::min<int64_t>(opt_.spec - 1, opt_.max_t - 1) : 0);
        const bool gdn_defer_auto = !glm_ && !(mtp && opt_.pipeline_windows >= 2);
        const auto eval_need = [&](int64_t cells_cap, std::vector<uint64_t>& fixed_l, std::vector<uint64_t>& kv_l,
                                   uint64_t& mtp_kv, uint64_t& draft_snap) {
            fixed_l.assign(static_cast<size_t>(nl), 0);
            kv_l.assign(static_cast<size_t>(nl), 0);
            std::vector<bool> phys_counted(static_cast<size_t>(phys_nl), false);
            uint64_t rec_snap_b = 0;
            int64_t n_gdn = 0;
            for (int64_t l = 0; l < nl; ++l) {
                const size_t ul = static_cast<size_t>(l);
                fixed_l[ul] = yskn_b[ul];
                const int64_t pl = phys_layer_of(l);
                if (pl >= 0 && pl < phys_nl && !phys_counted[static_cast<size_t>(pl)]) {
                    fixed_l[ul] += phys_block[static_cast<size_t>(pl)];
                    phys_counted[static_cast<size_t>(pl)] = true;
                }
                if (s.arch == ModelArch::SenseNovaLoop && l != pl && l < phys_nl && !phys_counted[ul]) {
                    fixed_l[ul] += phys_block[ul];
                    phys_counted[ul] = true;
                }
                const bool has_qsa_here =
                    !s.recurrent[ul] && (!qsa_pre_loop || pl < qsa_cut) &&
                    ((qsa_sn && model_ != nullptr &&
                      model_->find("blk." + std::to_string(l) + ".indexer.q_proj.weight") != nullptr) ||
                     qsa_q35_sidecar ||
                     (qsa_q35_gguf && model_ != nullptr &&
                      model_->find("blk." + std::to_string(pl) + ".indexer.q_proj.weight") != nullptr));
                if (has_qsa_here)
                    fixed_l[ul] += static_cast<uint64_t>(cells_cap / 4 + 1) * 128 * 4 +
                                   static_cast<uint64_t>(4 + 3 * opt_.max_t) * 128 * 4 + 4;
                if (s.recurrent[ul]) {
                    const uint64_t rb = gdn_layer_state_bytes(s);
                    fixed_l[ul] += (gdn_defer_auto ? uint64_t{1} : static_cast<uint64_t>(snap_mult)) * rb;
                    rec_snap_b += rb;
                    ++n_gdn;
                } else {
                    const int64_t cells = s.layer_swa(l) ? std::min<int64_t>(cells_cap, s.swa_window + chunk) : cells_cap;
                    kv_l[ul] = static_cast<uint64_t>(cells * nkv);
                }
            }
            const uint64_t gdn_rec_b =
                static_cast<uint64_t>(n_gdn) * static_cast<uint64_t>(opt_.max_t) *
                static_cast<uint64_t>(2 * (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner) + 2 * s.ssm_dt_rank) * 4;
            draft_snap = opt_.draft_windows > 0
                             ? (gdn_defer_auto ? gdn_rec_b : static_cast<uint64_t>(opt_.draft_windows) * rec_snap_b)
                             : (mtp && gdn_defer_auto ? gdn_rec_b : 0);
            mtp_kv = mtp ? static_cast<uint64_t>(cells_cap) * static_cast<uint64_t>(nkv) : 0;
        };
        const bool kv_auto_unpicked =
            opt_.kv_auto && !opt_.kv_int8 && opt_.kv_q4 == 0 && opt_.kv_tcq == 0 && opt_.kv_i4r == 0;
        const bool rot_ok = kv_rot_supported(s);
        const uint64_t plan_kv_row = plan_kv_row_bytes(s, opt_);
        const int64_t alone_cells = auto_max_cells_ ? std::min<int64_t>(auto_max_cap_, 4096) : opt_.max_cells;
        const int64_t split_cells = opt_.max_cells;
        std::vector<uint64_t> fixed_alone, kv_alone;
        uint64_t mtp_kv_alone = 0, draft_snap_alone = 0;
        eval_need(alone_cells, fixed_alone, kv_alone, mtp_kv_alone, draft_snap_alone);

        std::vector<size_t> dev_f(static_cast<size_t>(n), 0), dev_t(static_cast<size_t>(n), 0);
        std::vector<uint64_t> dev_free(static_cast<size_t>(n), 0);
        for (int d = 0; d < n; ++d) {
            const size_t ud = static_cast<size_t>(d);
            const OnDevice on(split_devs_[ud]);
            if (!strata::gpu::mem_info(&dev_f[ud], &dev_t[ud])) {
                err = "plain model: a GPU's memory is unknown";
                return false;
            }
            dev_free[ud] = d == 0 ? counted_free(dev_f[0], dev_f[0], opt_.vram_free_mib)
                                  : static_cast<uint64_t>(dev_f[ud]);
        }
        const uint64_t U =
            static_cast<uint64_t>(std::max<int64_t>(opt_.prompt_chunk > 0 ? opt_.prompt_chunk : opt_.max_t, opt_.max_t));
        const uint64_t N = static_cast<uint64_t>(std::max<int64_t>(s.n_embd, 0));
        const uint64_t NH = static_cast<uint64_t>(std::max<int64_t>(s.n_head, 0));
        const uint64_t HD = static_cast<uint64_t>(std::max<int64_t>(s.key_length, 0));
        const uint64_t NKV = static_cast<uint64_t>(nkv);
        const uint64_t FS = static_cast<uint64_t>(std::max<int64_t>(s.n_ff, 0));
        const uint64_t ZV = static_cast<uint64_t>(std::max<int64_t>(s.ssm_d_inner, 0));
        const uint64_t C = static_cast<uint64_t>(std::max<int64_t>(2 * s.ssm_n_group * s.ssm_d_state, 0)) + ZV;
        const uint64_t HV = static_cast<uint64_t>(std::max<int64_t>(s.ssm_dt_rank, 0));
        const uint64_t QW = 2 * NH * HD;
        const uint64_t max_in = std::max<uint64_t>({N, ZV, NH * HD, FS});
        const uint64_t core_act_b =
            opt_.prompt_chunk > 0
                ? U * (5 * N * 4 + max_in * 2 + (QW + 3 * NH * HD + 3 * NKV * HD) * 4 + 2 * FS * 4 +
                       (ZV > 0 ? (2 * C + 2 * ZV + 4 * HV) * 4 + ZV * 2 : 0))
                : 0ull;
        const uint64_t gemm_and_rt_b = 2 * FS * N * 2 + (768ull << 20);
        const VramTierProfile vp0 = detect_vram_tier_profile(dev_t[0], dev_free[0]);
        const uint64_t alone_pad =
            (yskn_ || rad_) && opt_.draft_reserve_bytes > 0
                ? (448ull << 20)
                : std::max<uint64_t>(vp0.prompt_pad_bytes, core_act_b + gemm_and_rt_b);
        const uint64_t res0_alone =
            (opt_.reserve_mib >= 0 ? (static_cast<uint64_t>(opt_.reserve_mib) << 20)
                                   : core::vram_room(dev_t[0], /*parts*/ 1, kTierRoomLeast) + alone_pad) +
            draft_snap_alone + opt_.draft_reserve_bytes + yskn_scratch_for(dev_t[0]) + head + mtp_weights;
        uint64_t total_alone = mtp_kv_alone * plan_kv_row;
        for (int64_t l = 0; l < nl; ++l)
            total_alone += fixed_alone[static_cast<size_t>(l)] + kv_alone[static_cast<size_t>(l)] * plan_kv_row;
        const bool alone_fits =
            (total_alone + head > 0 && res0_alone <= dev_free[0] && total_alone <= dev_free[0] - res0_alone);
        if (alone_fits && opt_.split_skip_if_fits && role != "split") {
            opt_.split_at.clear();
            split_devs_.clear();
            opt_.split_auto = false;
            return true;
        }
        std::vector<double> room(static_cast<size_t>(n), 0.0);
        std::vector<uint64_t> fixed_split, kv_split;
        uint64_t chosen_split_row = plan_kv_row;
        double room_sum = 0.0;
        const auto check_split_with = [&](uint64_t row_b, int64_t cells_cap) -> bool {
            if (nl < n) return false;
            std::vector<uint64_t> f_try, kv_try;
            uint64_t mtp_kv_try = 0, draft_snap_try = 0;
            eval_need(cells_cap, f_try, kv_try, mtp_kv_try, draft_snap_try);
            std::vector<double> room_try(static_cast<size_t>(n), 0.0);
            double sum_try = 0.0;
            bool all_pos = true;
            for (int d = 0; d < n; ++d) {
                const size_t ud = static_cast<size_t>(d);
                const VramTierProfile vpd = detect_vram_tier_profile(dev_t[ud], dev_free[ud]);
                const uint64_t pad_d =
                    (yskn_ || rad_) && opt_.draft_reserve_bytes > 0 ? (448ull << 20) : vpd.prompt_pad_bytes;
                const int64_t res_mib_d =
                    d == 0 ? opt_.reserve_mib : (opt_.reserve_later_mib >= 0 ? opt_.reserve_later_mib : opt_.reserve_mib);
                const uint64_t tail_d =
                    d == n - 1 ? (head + mtp_weights + mtp_kv_try * row_b + draft_snap_try + opt_.draft_reserve_bytes)
                               : 0ull;
                const uint64_t res_d =
                    (res_mib_d >= 0 ? (static_cast<uint64_t>(res_mib_d) << 20)
                                    : core::vram_room(dev_t[ud], /*parts*/ 1, kTierRoomLeast) + pad_d) +
                    yskn_scratch_for(dev_t[ud]) + tail_d;
                const uint64_t r = dev_free[ud] > res_d ? (dev_free[ud] - res_d) : 0ull;
                if (r == 0) all_pos = false;
                room_try[ud] = static_cast<double>(r);
                sum_try += room_try[ud];
            }
            uint64_t body_try = 0;
            for (int64_t l = 0; l < nl; ++l)
                body_try += f_try[static_cast<size_t>(l)] + kv_try[static_cast<size_t>(l)] * row_b;
            if (!all_pos || sum_try <= 0.0 || static_cast<double>(body_try) > sum_try) return false;
            room = std::move(room_try);
            fixed_split = std::move(f_try);
            kv_split = std::move(kv_try);
            chosen_split_row = row_b;
            room_sum = sum_try;
            return true;
        };
        bool split_fits = check_split_with(plan_kv_row, split_cells);
        if (!split_fits && kv_auto_unpicked) {
            const uint64_t min_res_row =
                (opt_.kv_prefer_rot && rot_ok)
                    ? kv_row_bytes_for(s, false, 0, 0, 4)
                    : ((s.key_length == 256 && s.arch != ModelArch::Plamo3)
                           ? kv_row_bytes_for(s, false, 0, 4, 0)
                           : kv_row_bytes_for(s, true, 0, 0, 0));
            if (min_res_row < plan_kv_row) split_fits = check_split_with(min_res_row, split_cells);
        }
        if (!split_fits && opt_.kv_resident != 0 && split_cells >= 65536 && (opt_.kv_tcq == 0 || opt_.kv_auto)) {
            const int64_t ps = attn_shapes().page_size;
            const int64_t ring_cells = std::min<int64_t>(split_cells, (32768 + opt_.max_t + ps - 1) / ps * ps);
            const uint64_t stream_row = kv_auto_unpicked ? kv_row_bytes_for(s, true, 0, 0, 0) : plan_kv_row;
            split_fits = check_split_with(stream_row, ring_cells);
        }
        if (!alone_fits && !split_fits && role != "split" && !opt_.split_roles_helper &&
            !(opt_.split_roles_explicit && opt_.split_roles_mode == SplitRolesMode::Helper)) {
            opt_.split_at.clear();
            split_devs_.clear();
            opt_.split_auto = false;
            return true;
        }
        std::vector<int64_t> dense_cuts;
        if (split_fits) {
            std::vector<double> cum_cost(static_cast<size_t>(nl) + 1, 0.0);
            for (int64_t l = 0; l < nl; ++l) {
                const size_t ul = static_cast<size_t>(l);
                const double lc = static_cast<double>(fixed_split[ul] + kv_split[ul] * chosen_split_row);
                cum_cost[ul + 1] = cum_cost[ul] + lc;
            }
            const double total_cost = cum_cost[static_cast<size_t>(nl)];
            int64_t prev_l = 0;
            double cum_room = 0.0;
            for (int d = 0; d + 1 < n; ++d) {
                cum_room += room[static_cast<size_t>(d)];
                const int64_t min_l = prev_l + 1;
                const int64_t max_l = nl - (n - 1 - d);
                int64_t best_l = min_l;
                if (total_cost > 0.0) {
                    const double target = (cum_room / room_sum) * total_cost;
                    double best_diff = std::fabs(cum_cost[static_cast<size_t>(min_l)] - target);
                    for (int64_t cand = min_l + 1; cand <= max_l; ++cand) {
                        const double diff = std::fabs(cum_cost[static_cast<size_t>(cand)] - target);
                        if (diff < best_diff) {
                            best_diff = diff;
                            best_l = cand;
                        }
                    }
                } else {
                    const int64_t take = std::max<int64_t>(
                        1, static_cast<int64_t>(std::llround((room[static_cast<size_t>(d)] / room_sum) *
                                                             static_cast<double>(nl))));
                    best_l = std::clamp<int64_t>(prev_l + take, min_l, max_l);
                }
                prev_l = best_l;
                dense_cuts.push_back(best_l);
            }
        }
        SplitRoleInputs ri;
        ri.alone_ms = alone_fits ? 1.0 : 1e30;
        ri.split_ms = split_fits ? 1.05 : 1e30;
        ri.feasible_alone = alone_fits;
        ri.feasible_split = split_fits;
        ri.alone_holds_all = alone_fits;
        ri.helper_eligible = false;
        ri.helper_held = 0;
        ri.roles_helper = opt_.split_roles_helper;
        ri.roles_mode = opt_.split_roles_mode;
        ri.roles_explicit = opt_.split_roles_explicit;
        ri.skip_if_fits = opt_.split_skip_if_fits;
        ri.role = role;
        const SplitRoleChoice ch = choose_split_role(ri);
        if (ch.role == SplitRole::Error) {
            err = "plain model: dense --layer-split auto: " + ch.error_reason;
            return false;
        }
        if (ch.role == SplitRole::Split) {
            opt_.split_at = std::move(dense_cuts);
        } else {
            opt_.split_at.clear();
            split_devs_.clear();
            opt_.split_auto = false;
        }
        return true;
    }
    if (M < n || model_ == nullptr) return true;
    const int64_t nl = s.n_layer;
    uint64_t head = 0;
    if (size_t at = 0; const TensorInfo* t = model_->find(head_name(), &at)) head += uploaded_bytes(*t);
    if (size_t at = 0; const TensorInfo* t = model_->find("output_norm.weight", &at)) head += uploaded_bytes(*t);
    const bool mtp = opt_.spec >= 2 && model_->find("blk." + std::to_string(nl) + ".nextn.eh_proj.weight") != nullptr;
    // a MoE layer's experts (the largest layer's three tensors: a file's layers can differ in type), plus total expert
    // and non-expert (dense trunk + KV + GDN) bytes so 256K context is deducted from each stage's expert headroom.
    std::vector<uint64_t> blk_b(static_cast<size_t>(nl), 0), exp_up_b(static_cast<size_t>(nl), 0);
    uint64_t mtp_non_exp_w = 0, mtp_exp_b = 0;
    for (size_t i = 0; i < model_->size(); ++i)
        for (const TensorInfo& ti : model_->shard(i).tensors()) {
            if (ti.name.rfind("blk.", 0) != 0) continue;
            const int64_t l = std::strtoll(ti.name.c_str() + 4, nullptr, 10);
            const bool is_exp = ti.name.find("_exps.weight") != std::string::npos;
            if (l >= 0 && l < nl) {
                const uint64_t b = uploaded_bytes(ti);
                blk_b[static_cast<size_t>(l)] += b;
                if (is_exp) exp_up_b[static_cast<size_t>(l)] += b;
            } else if (mtp && l == nl) {
                if (is_exp) mtp_exp_b += tensor_payload_bytes(ti);
                else mtp_non_exp_w += uploaded_bytes(ti);
            }
        }
    uint64_t layer_b = 0, total_exp_b = mtp_exp_b;
    for (int64_t l = 0; l < nl; ++l) {
        if (!s.layer_routes(l)) continue;
        uint64_t b = 0;
        for (const char* w : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"})
            if (size_t at = 0; const TensorInfo* t = model_->find("blk." + std::to_string(l) + "." + w + ".weight", &at))
                b += tensor_payload_bytes(*t);
        layer_b = std::max(layer_b, b);
        total_exp_b += b;
    }
    const int64_t nkv = std::max<int64_t>(
        1, s.n_head_kv.empty() ? 1 : *std::max_element(s.n_head_kv.begin(), s.n_head_kv.end()));
    const int64_t chunk = std::max<int64_t>(opt_.prompt_chunk, opt_.max_t);
    const auto non_exp_for = [&](int64_t cells_cap, uint64_t& mtp_ne_out) -> uint64_t {
        uint64_t tot = 0;
        for (int64_t l = 0; l < nl; ++l) {
            const size_t ul = static_cast<size_t>(l);
            const uint64_t d_w = blk_b[ul] > exp_up_b[ul] ? (blk_b[ul] - exp_up_b[ul]) : 0ull;
            const int64_t cells = s.layer_swa(l) ? std::min<int64_t>(cells_cap, s.swa_window + chunk) : cells_cap;
            const uint64_t state_kv =
                s.recurrent[ul] ? gdn_layer_state_bytes(s) : plan_attn_layer_kv_bytes(s, opt_, cells, nkv);
            tot += d_w + state_kv;
        }
        mtp_ne_out = mtp ? (mtp_non_exp_w + plan_attn_layer_kv_bytes(s, opt_, cells_cap, nkv)) : 0ull;
        return tot;
    };
    uint64_t mtp_non_exp_b = 0;
    const uint64_t total_non_exp_b = non_exp_for(opt_.max_cells, mtp_non_exp_b);
    std::vector<double> room(static_cast<size_t>(n), 0.0), link(static_cast<size_t>(n), 0.0);
    std::vector<uint64_t> dev_free_b(static_cast<size_t>(n), 0), dev_base_res(static_cast<size_t>(n), 0);
    double room_sum = 0.0;
    for (int d = 0; d < n; ++d) {
        const size_t ud = static_cast<size_t>(d);
        const OnDevice on(split_devs_[ud]);
        size_t f = 0, t = 0;
        if (!strata::gpu::mem_info(&f, &t)) { err = "plain model: a GPU's memory is unknown"; return false; }
        const uint64_t free_b = d == 0 ? counted_free(f, f, opt_.vram_free_mib) : static_cast<uint64_t>(f);
        const int64_t res_mib_d =
            d == 0 ? opt_.reserve_mib : (opt_.reserve_later_mib >= 0 ? opt_.reserve_later_mib : opt_.reserve_mib);
        const uint64_t base_res = res_mib_d >= 0 ? (static_cast<uint64_t>(res_mib_d) << 20)
                                                 : core::vram_room(t, /*parts*/ 1, kTierRoomLeast);
        dev_free_b[ud] = free_b;
        dev_base_res[ud] = base_res;
        const uint64_t stage_non_exp = std::max<uint64_t>(
            1ull << 30, total_non_exp_b / static_cast<uint64_t>(n) + (d == n - 1 ? mtp_non_exp_b : 0) + (512ull << 20));
        const uint64_t reserve = base_res + stage_non_exp + (d == n - 1 ? head : 0);
        room[ud] = free_b > reserve ? static_cast<double>(free_b - reserve) : 0.0;
        room_sum += room[ud];
        link[ud] = std::max(0.0, probe_host_to_device_gbps()) * 1e9;
    }
    if (room_sum <= 0.0) {
        for (int d = 0; d < n; ++d) {
            const size_t ud = static_cast<size_t>(d);
            const uint64_t reserve = dev_base_res[ud] + (1ull << 30) + (d == n - 1 ? head : 0);
            room[ud] = dev_free_b[ud] > reserve ? static_cast<double>(dev_free_b[ud] - reserve) : 0.0;
        }
    }
    const std::vector<int64_t> count = choose_split_by_room(M, layer_b, mtp, room, link);
    if (count.empty()) return true;
    int64_t seen = 0, l = 0, want = 0;
    for (int d = 0; d + 1 < n; ++d) {
        want += count[static_cast<size_t>(d)];
        while (l < nl && seen < want) seen += s.layer_routes(l++) ? 1 : 0;
        if (l >= nl) break;
        opt_.split_at.push_back(l);
    }
    if (static_cast<int>(opt_.split_at.size()) != n - 1) opt_.split_at.clear();
    if (opt_.profile.empty() && opt_.split_skip_mode != SkipIfFitsMode::Off &&
        opt_.expert_cache_remote[0] <= 0 && opt_.expert_cache_remote[1] <= 0 && opt_.expert_cache_remote[2] <= 0 &&
        opt_.remote_device.empty()) {
        const int64_t alone_cells = auto_max_cells_ ? std::min<int64_t>(auto_max_cap_, 4096) : opt_.max_cells;
        uint64_t mtp_ne_alone = 0;
        const uint64_t non_exp_alone = non_exp_for(alone_cells, mtp_ne_alone);
        const uint64_t need_alone = dev_base_res[0] + (1ull << 30) + head + non_exp_alone + mtp_ne_alone + total_exp_b;
        if (total_exp_b > 0 && need_alone <= dev_free_b[0]) {
            const char* role_env = strata::env_get("SPLIT_ROLE");
            const std::string role = role_env != nullptr ? role_env : "";
            SplitRoleInputs ri;
            ri.alone_ms = 1.0;
            ri.split_ms = 1.05;
            ri.feasible_alone = true;
            ri.feasible_split = !opt_.split_at.empty();
            ri.alone_holds_all = true;
            ri.helper_eligible = false;
            ri.helper_held = 0;
            ri.roles_helper = opt_.split_roles_helper;
            ri.roles_mode = opt_.split_roles_mode;
            ri.roles_explicit = opt_.split_roles_explicit;
            ri.skip_if_fits = opt_.split_skip_if_fits ||
                              (opt_.split_skip_mode == SkipIfFitsMode::Auto && opt_.pipeline_windows <= 1 &&
                               opt_.batch_groups <= 1);
            ri.role = role;
            const SplitRoleChoice ch = choose_split_role(ri);
            if (ch.role == SplitRole::Error) {
                err = "plain model: --layer-split auto: " + ch.error_reason;
                return false;
            }
            if (ch.role != SplitRole::Split) {
                std::fprintf(stderr, "xestrata plain: --layer-split auto: %s holds all experts and context - one GPU\n",
                             strata::gpu::device_name(split_devs_[0]).c_str());
                opt_.split_at.clear();
                split_devs_.clear();
                opt_.split_auto = false;
                return true;
            }
        }
    }
    for (int d = 0; d < n; ++d)
        std::fprintf(stderr, "xestrata plain: --layer-split auto: %s, %.1f GiB for experts, %.1f GB/s from the host: %lld "
                             "MoE layers\n", strata::gpu::device_name(split_devs_[static_cast<size_t>(d)]).c_str(),
                     room[static_cast<size_t>(d)] / 1073741824.0, link[static_cast<size_t>(d)] / 1e9,
                     static_cast<long long>(count[static_cast<size_t>(d)]));
    return split_auto_role(err);
}

// The second GPU's role in --layer-split auto, as generate.cpp's (core/split_role.hpp): a stage of the split the
// memory gave (split_auto_points), a helper expert cache beside the first GPU alone, or no second GPU at all.  The
// windows are predicted from the same measured bandwidths and the profile, and the choice keeps the same margins
// (XESTRATA_SPLIT_GAIN_PCT, XESTRATA_SPLIT_HELPER_GAIN_PCT): the prediction prices decode only, and the split reads a
// prompt on both GPUs while the helper reads every layer on the first.  Needs --expert-profile, as generate.cpp's auto
// does; without one the split by memory stands.  Two GPUs only; an explicit --expert-cache-deviceN stands too.
bool PlainModel::split_auto_role(std::string& err) {
    const int n = (int) split_devs_.size();
    if (n != 2) return true;
    if (opt_.expert_cache_remote[0] > 0 || opt_.expert_cache_remote[1] > 0 || opt_.expert_cache_remote[2] > 0 ||
        !opt_.remote_device.empty())
        return true;
    const ModelSpec& s = spec_;
    const int64_t L = s.n_layer, E = s.n_expert, M = s.n_moe_layers();
    if (M < 1 || E < 1 || opt_.profile.empty() || model_ == nullptr) return true;
    // The choice prices a single-token decode window and is unreliable for plain's MTP verify window (which pipelines
    // the stages across the GPUs).  Measured (B70 + RTX 4070, both models MTP): ornith alone decoded 6.7% faster than
    // the split (the choice right); q36 alone decoded 6% slower at 1K and 18.5% slower at 32K, the prompt 13.5% slower
    // at 32K (the choice wrong).  The prediction gives the two nearly the same margin, so it cannot tell them apart.
    // Default off for plain, then: the capacity-led split stands unless XESTRATA_SPLIT_ROLE_AUTO=1 asks for the choice.
    // XESTRATA_SPLIT_ROLE=split/helper forces a role either way.  generate.cpp keeps its own use of the shared choice.
    const char* role_auto = strata::env_get("SPLIT_ROLE_AUTO");
    const char* role_force = strata::env_get("SPLIT_ROLE");
    // Explicit --split-roles, --layer-split auto with new mode, default SkipIfFitsMode::Auto (unless
    // XESTRATA_SPLIT_ROLE_AUTO=0), or XESTRATA_SPLIT_ROLE activate the shared role selector.
    const bool auto_off = role_auto != nullptr && std::string(role_auto) == "0";
    const bool explicit_new_req =
        opt_.split_roles_explicit || opt_.split_roles_helper || opt_.split_roles_mode != SplitRolesMode::Any;
    const bool auto_skip_req =
        !auto_off && (opt_.split_skip_if_fits || opt_.split_skip_mode == SkipIfFitsMode::Auto);
    const bool choice_on = explicit_new_req || auto_skip_req ||
                           (role_auto != nullptr && std::string(role_auto) == "1") ||
                           (role_force != nullptr && role_force[0] != '\0');
    if (!choice_on) return true;
    // the profile, its MoE layer indices read as the trunk's blocks (the prediction's layers are the blocks).  A
    // profile with the MTP layer (the tier's, finish_experts) serves the trunk-only prediction too: its pairs dropped.
    std::vector<std::pair<int32_t, int32_t>> prof;
    int64_t pslots = 0;
    std::string perr;
    if (!read_expert_profile(opt_.profile, M, E, prof, pslots, perr)) {
        std::string perr2;
        if (!read_expert_profile(opt_.profile, M + 1, E, prof, pslots, perr2)) {
            std::fprintf(stderr, "xestrata plain: --layer-split auto: %s; the split by memory stands\n", perr.c_str());
            return true;
        }
        prof.erase(std::remove_if(prof.begin(), prof.end(), [&](const auto& p) { return p.first >= M; }), prof.end());
    }
    for (auto& p : prof) p.first = (int32_t) (p.first + s.n_dense_lead);
    // each block's bytes: its experts' (all E) and its dense ones; the head's
    std::vector<uint64_t> blk_b((size_t) L, 0), exp_b((size_t) L, 0);
    for (size_t i = 0; i < model_->size(); ++i)
        for (const TensorInfo& ti : model_->shard(i).tensors()) {
            if (ti.name.rfind("blk.", 0) != 0) continue;
            const int64_t l = std::strtoll(ti.name.c_str() + 4, nullptr, 10);
            if (l < 0 || l >= L) continue;
            const uint64_t b = uploaded_bytes(ti);
            blk_b[(size_t) l] += b;
            if (ti.name.find("_exps.weight") != std::string::npos) exp_b[(size_t) l] += b;
        }
    uint64_t head = 0;
    if (size_t at = 0; const TensorInfo* t = model_->find(head_name(), &at)) head = uploaded_bytes(*t);
    std::vector<double> blob((size_t) L, 0.0);
    std::vector<int64_t> dense_l((size_t) L, 0), kv_l((size_t) L, 0);
    uint64_t dense_all = 0;
    const int64_t nkv = std::max<int64_t>(1, s.n_head_kv.empty() ? 1 : *std::max_element(s.n_head_kv.begin(), s.n_head_kv.end()));
    const int64_t chunk = std::max<int64_t>(opt_.prompt_chunk, opt_.max_t);
    for (int64_t l = 0; l < L; ++l) {
        blob[(size_t) l] = (double) exp_b[(size_t) l] / (double) E;
        dense_l[(size_t) l] = (int64_t) (blk_b[(size_t) l] - exp_b[(size_t) l]);
        dense_all += (uint64_t) dense_l[(size_t) l];
        const int64_t cells = s.layer_swa(l) ? std::min<int64_t>(opt_.max_cells, s.swa_window + chunk) : opt_.max_cells;
        kv_l[(size_t) l] = s.recurrent[(size_t) l]
                               ? static_cast<int64_t>(gdn_layer_state_bytes(s))
                               : static_cast<int64_t>(plan_attn_layer_kv_bytes(s, opt_, cells, nkv));
    }
    // the measurements, per GPU (the first, then the second): free memory, read bandwidth, link, small-copy latency
    std::vector<int64_t> free0((size_t) n), reserve((size_t) n);
    std::vector<double> bw((size_t) n), link_gbps((size_t) n), side_ms((size_t) n);
    double cpu_bw = core::split_cpu_bandwidth();
    // the CPU's misses at the pool's own rate on this model's experts where that is below the RAM's read rate
    // (split_miss_rate, generate.cpp's too).  The experts' layout is read here for it, before anything is loaded;
    // load_qwen and open_experts read it again as they did (with the MTP block where the model has one).
    bool have_layout = false;
    {
        std::vector<int64_t> blocks;
        for (int64_t l = 0; l < L; ++l)
            if (s.layer_routes(l)) blocks.push_back(l);
        std::string lerr;
        have_layout = expert_layout_from_gguf(opt_.gguf, blocks, E, s.n_embd, s.n_ff_exp, lerr);
        core::ExpertFacts facts;
        facts.layers = M;
        facts.n_expert = E;
        facts.layer = M / 2;
        facts.pool_rows = have_layout;
        const core::MissRate miss =
            core::split_miss_rate(facts, {opt_.pool_workers, opt_.pool_host_works, opt_.pool_tasks}, cpu_bw);
        if (miss.expert_ms > 0.0)
            std::fprintf(stderr, "xestrata plain: --layer-split auto: the CPU pool computes an expert of this model in "
                                 "%.3f ms (%.0f GB/s)%s\n", miss.expert_ms, miss.expert_rate / 1e6,
                         miss.rate < cpu_bw ? ": the misses are priced by it" : "");
        else
            std::fprintf(stderr, "xestrata plain: --layer-split auto: the CPU pool's time an expert is not measured "
                                 "(%s): the RAM's read rate prices the misses\n",
                         have_layout ? miss.why.c_str() : lerr.c_str());
        cpu_bw = miss.rate;
    }
    const double rows = strata::env_get("SPLIT_ROWS") ? std::strtod(strata::env_get("SPLIT_ROWS"), nullptr) : 3.0;
    const double hand_bytes = rows * (double) s.n_embd * sizeof(float);
    for (int d = 0; d < n; ++d) {
        const OnDevice on(split_devs_[(size_t) d]);
        size_t f = 0, t = 0;
        if (!strata::gpu::mem_info(&f, &t)) { err = "plain model: a GPU's memory is unknown"; return false; }
        free0[(size_t) d] = (int64_t) (d == 0 ? counted_free(f, f, opt_.vram_free_mib) : f);
        reserve[(size_t) d] = (int64_t) ((d == 0 && opt_.reserve_mib >= 0
                                              ? (uint64_t) opt_.reserve_mib << 20
                                              : core::vram_room(t, /*parts*/ 1, kTierRoomLeast)) +
                                         (1ull << 30));
        bw[(size_t) d] = core::split_gpu_bandwidth(split_devs_[(size_t) d]);
        link_gbps[(size_t) d] = std::max(0.0, probe_host_to_device_gbps());
        const double copy_ms = core::probe_copy_latency_ms();
        side_ms[(size_t) d] = link_gbps[(size_t) d] > 0.0 && copy_ms >= 0.0
                                  ? copy_ms + hand_bytes / (link_gbps[(size_t) d] * 1e6) : 0.05;
    }
    // XESTRATA_SPLIT_LINK_MIN=r (opt-in, upstream becf4a3d9a): the gap from which the scale applies, 4 unless set
    const std::vector<double> link_scale = strata::program::split_rules::link_miss_scale(
        link_gbps, strata::program::split_rules::link_scale_min_resolve(strata::env_get("SPLIT_LINK_MIN")));
    std::vector<int> order((size_t) n);
    for (int d = 0; d < n; ++d) order[(size_t) d] = d;
    auto capacity = [&](int i, int64_t lo, int64_t hi, bool last) -> int64_t {
        if (hi < 0) hi = L;
        int64_t w = 0;
        for (int64_t l = lo; l < hi; ++l) w += dense_l[(size_t) l] + kv_l[(size_t) l];
        return free0[(size_t) order[(size_t) i]] - reserve[(size_t) order[(size_t) i]] - w - (last ? (int64_t) head : 0);
    };
    const double mass_exp = strata::env_get("SPLIT_MASS_EXP") ? std::strtod(strata::env_get("SPLIT_MASS_EXP"), nullptr) : 0.8;
    std::vector<double> mass(prof.size());
    for (size_t r = 0; r < prof.size(); ++r) mass[r] = std::pow((double) r + 1.0, -mass_exp);
    const bool mtp = opt_.spec >= 2 && model_->find("blk." + std::to_string(L) + ".nextn.eh_proj.weight") != nullptr;
    core::SplitPrediction model;
    model.layers = L;
    model.profile = prof;
    model.mass = mass;
    model.gpu_bw = bw;
    model.link_scale = link_scale;
    model.side_ms = side_ms;
    model.order = order;
    model.capacity = capacity;
    model.cost = [&](int64_t l, int64_t) { return (int64_t) std::ceil(blob[(size_t) l]); };
    model.blob_bytes = [&](int64_t l) { return blob[(size_t) l]; };
    model.prompt_min = 0;
    model.cpu_bw = cpu_bw;
    model.rows = rows;
    model.experts_per_row = (double) moe_k();
    model.dense_layer = (double) dense_all / (double) L;
    model.tail_keep = 1.0;   // the plain engine skips no route tail
    model.head_bytes = (double) head;
    model.drafts = mtp;
    model.pipelined = false;
    // the split the memory gave, and the first GPU alone
    const core::SplitPredictionResult split_r = core::predict_layer_split(model, opt_.split_at);
    const core::SplitPredictionResult alone_r = core::predict_layer_split(model, {});
    const double split_ms = split_r.startable ? split_r.ms : 1e30;
    const double alone_ms = alone_r.startable ? alone_r.ms : 1e30;
    const bool alone_holds_all = alone_r.startable && alone_r.held == (int64_t) prof.size();
    std::fprintf(stderr, "xestrata plain: --layer-split auto: %s alone would take %.1f ms per window (its cache holds "
                         "%lld of %zu profiled pairs, ~%.1f%% of the routed mass%s)\n",
                 strata::gpu::device_name(split_devs_[0]).c_str(), alone_r.ms, (long long) alone_r.held, prof.size(),
                 100.0 * alone_r.held_mass, alone_holds_all ? ": every pair" : "");
    // the second GPU as a helper expert cache
    const char* role_env = strata::env_get("SPLIT_ROLE");
    const std::string role = role_env != nullptr ? role_env : "";
    const char* gain_env = strata::env_get("SPLIT_GAIN_PCT");
    const double gain = (gain_env != nullptr ? std::strtod(gain_env, nullptr) : 5.0) / 100.0;
    // a model whose experts a helper does not compute (BF16 ones, RemoteExperts::computes_layout): no helper role
    std::string helper_why;
    const bool helper_takes = !have_layout || RemoteExperts::computes_layout(helper_why);
    if (!helper_takes && (role == "helper" || opt_.split_roles_helper)) {
        err = "plain model: " + helper_why + "; use a layer split instead";
        return false;
    }
    const bool helper_eligible = helper_takes && opt_.pipeline_windows <= 0 && opt_.batch_slots <= 0 && role != "split";
    core::HelperCachePrediction hc;
    if (helper_eligible) {
        const core::HelperLayerProbe hp =
            core::probe_helper_layer_cached(split_devs_[0], split_devs_[1], "host_staging",
                                            strata::env_auto("REMOTE_FP16") != 0 ? "fp16" : "f32",
                                            strata::env_auto("REMOTE_REDUCE") != 0, "plain");
        double submit_ms = hp.ok() ? hp.submit_ms : 0.0;
        double layer_ms = hp.ok() ? (hp.submit_ms + hp.exec_after_submit_ms) : -1.0;
        if (layer_ms < 0.0) { layer_ms = 2.0 * side_ms[1]; submit_ms = 0.0; }
        const double rt = layer_ms + (link_gbps[1] > 0.0 ? 2.0 * hand_bytes / (link_gbps[1] * 1e6) : 0.0);
        core::HelperCacheInputs hi;
        hi.layers = L;
        hi.profile = prof;
        hi.mass = mass;
        hi.cost = model.cost;
        hi.blob_bytes = model.blob_bytes;
        hi.cap0 = std::max<int64_t>(capacity(0, 0, -1, true), 0);
        hi.caph = free0[1] - ((int64_t) (512 + 256) << 20);
        hi.bw0 = bw[0];
        hi.bwh = bw[1];
        hi.cpu_bw = cpu_bw;
        hi.link_scale0 = link_scale[0];
        hi.rows = rows;
        hi.experts_per_row = (double) moe_k();
        hi.dense_layer = model.dense_layer;
        hi.tail_keep = model.tail_keep;
        hi.head_bytes = (double) head;
        hi.rt = rt;
        hi.submit_ms = submit_ms;
        hi.drafts = mtp;
        hc = core::predict_helper_cache(hi);
    }
    const char* hgain_env = strata::env_get("SPLIT_HELPER_GAIN_PCT");
    const double hgain = hgain_env != nullptr ? std::strtod(hgain_env, nullptr) / 100.0 : gain;
    core::SplitRoleInputs ri;
    ri.alone_ms = alone_ms;
    ri.split_ms = split_ms;
    ri.helper_ms = hc.ms;
    ri.alone_holds_all = alone_holds_all;
    ri.helper_held = hc.held;
    ri.gain = gain;
    ri.helper_gain = hgain;
    ri.roles_helper = opt_.split_roles_helper;
    ri.roles_mode = opt_.split_roles_mode;
    ri.roles_explicit = opt_.split_roles_explicit;
    ri.feasible_alone = alone_r.startable;
    ri.feasible_split = split_r.startable;
    const bool effective_skip =
        opt_.split_skip_if_fits ||
        (opt_.split_skip_mode == SkipIfFitsMode::Auto && opt_.pipeline_windows <= 1 && opt_.batch_groups <= 1);
    ri.skip_if_fits = effective_skip;
    ri.helper_eligible = helper_eligible;
    ri.role = role;
    const core::SplitRoleChoice choice = core::choose_split_role(ri);
    if (choice.role == core::SplitRole::Error) {
        err = "plain model: --layer-split auto: " + choice.error_reason;
        return false;
    }
    if (helper_eligible)
        std::fprintf(stderr, "xestrata plain: --layer-split auto: %s as a helper expert cache instead: %.1f ms per window "
                             "(%lld more experts there, ~%.1f%% of the routed mass on the GPUs) against %.1f split -> %s\n",
                     strata::gpu::device_name(split_devs_[1]).c_str(), hc.ms, (long long) hc.held, 100.0 * hc.kept_mass,
                     split_ms, choice.helper_chosen ? "the helper" : "the split");
    if (choice.role == core::SplitRole::SkipIfFits) {
        std::fprintf(stderr, "xestrata plain: layer split skipped (--split-skip-if-fits): %s holds every one of the %zu "
                             "profiled pairs - one GPU\n", strata::gpu::device_name(split_devs_[0]).c_str(), prof.size());
        opt_.split_at.clear();
        split_devs_.clear();
        opt_.split_auto = false;
    } else if (choice.role == core::SplitRole::Helper) {
        opt_.remote_device = std::to_string(split_devs_[1]);
        opt_.expert_cache_remote[0] = (int) hc.held;
        opt_.split_at.clear();
        split_devs_.clear();
        std::fprintf(stderr, "xestrata plain: --layer-split auto: the second GPU a helper expert cache (%lld experts)\n",
                     (long long) hc.held);
    } else if (choice.role == core::SplitRole::Alone) {
        std::fprintf(stderr, "xestrata plain: --layer-split auto: %s alone (%.1f ms per window) - %s\n",
                     strata::gpu::device_name(split_devs_[0]).c_str(), alone_ms,
                     choice.has_contender ? "the second GPU's role is not predicted shorter by margin"
                                          : "no feasible secondary GPU role");
        opt_.split_at.clear();
        split_devs_.clear();
        opt_.split_auto = false;
    }
    return true;
}

bool PlainModel::rope_scalings(const ModelSpec& s, const PlainOptions& opt, k::RopeScaling& full, k::RopeScaling& swa,
                               std::string& err) {
    if (s.no_rope) {
        full = k::RopeScaling{};
        swa = k::RopeScaling{};
        return true;
    }
    using RST = k::RopeScalingType;
    k::RopeScaling rs;
    rs.freq_base = opt.rope_freq_base > 0 ? opt.rope_freq_base : s.rope_base;
    const std::string type = !opt.rope_scaling.empty() ? opt.rope_scaling : s.rope_scaling_type;
    if (!type.empty() && type != "none" && type != "linear" && type != "yarn") {
        err = "plain model: rope scaling type '" + type + "' - none, linear or yarn only";
        return false;
    }
    rs.type = type == "yarn" ? RST::YaRN : type == "linear" ? RST::Linear : RST::None;
    if (rs.type != RST::None) {
        rs.factor = opt.rope_scale > 0 ? opt.rope_scale : s.rope_scaling_factor > 1.0 ? s.rope_scaling_factor : 1.0;
        rs.orig_ctx = opt.yarn_orig_ctx > 0 ? opt.yarn_orig_ctx
                      : s.rope_scaling_orig_ctx >= 1 ? s.rope_scaling_orig_ctx : (double) s.context_length;
        rs.ext_factor = opt.yarn_ext_factor >= 0 ? opt.yarn_ext_factor : rs.type == RST::YaRN ? 1.0 : 0.0;
    }
    rs.attn_factor = opt.yarn_attn_factor;
    // MLA with YaRN (GigaChat 4 / DeepSeek): RoPE keeps unit amplitude (cancelling rope_scaled_angle's log term)
    // while softmax kq_scale carries the full mscale^2 (llama-context.cpp yarn_attn_factor_adjust).
    if (s.arch == ModelArch::GigaChat4 && rs.type != RST::None && rs.ext_factor != 0.0)
        rs.attn_factor = opt.yarn_attn_factor / (1.0 + 0.1 * std::log(1.0 / rs.freq_scale()));
    // the file's ramp bounds where it writes them (plamo3, gigachat4), else the options'
    rs.beta_fast = s.yarn_beta_fast > 0 ? s.yarn_beta_fast : opt.yarn_beta_fast;
    rs.beta_slow = s.yarn_beta_slow > 0 ? s.yarn_beta_slow : opt.yarn_beta_slow;
    if (opt.rope_freq_scale > 0 && rs.type == RST::None) {   // llama.cpp: a linear scaling of 1 / scale
        rs.type = RST::Linear;
        rs.factor = 1.0 / opt.rope_freq_scale;
    }
    if (const char* why = k::rope_scaling_invalid(rs)) {
        err = std::string("plain model: the rope scaling: ") + why;
        return false;
    }
    full = rs;
    swa = k::RopeScaling{};   // a sliding-window layer: its own base, not scaled
    swa.freq_base = s.rope_base_swa > 0 ? s.rope_base_swa : rs.freq_base;
    return true;
}

bool PlainModel::load_qwen(std::string& err) {
    const ModelSpec& s = spec_;
    if (s.arch != ModelArch::Qwen35Moe && s.arch != ModelArch::Qwen3Moe && s.arch != ModelArch::Qwen35 &&
        s.arch != ModelArch::Plamo3 && s.arch != ModelArch::Qwen3 && s.arch != ModelArch::SenseNovaLoop &&
        s.arch != ModelArch::NemotronH && s.arch != ModelArch::DeepseekV2) {
        err = "plain model: " + s.arch_name + " is not run by this engine yet";
        return false;
    }
    const bool q35 = s.arch == ModelArch::Qwen35Moe || s.arch == ModelArch::Qwen35 || s.arch == ModelArch::SenseNovaLoop;
    const bool ds2 = s.arch == ModelArch::DeepseekV2;
    dense_ = s.dense();
    plamo_ = s.arch == ModelArch::Plamo3;
    nemotron_ = s.arch == ModelArch::NemotronH;
    // a dense model's decode windows with a graph or straight onto the stream, whichever is faster on this GPU
    // (StepForm, timed in stage_forward).  The other models keep their graphs: their windows answer the CPU's rings
    // between graph segments.  Under TP, bypass single-GPU whole-window graph capture (B16).
    if (tp_degree_ > 1) step_form_.fix(1);
    else if (!dense_) step_form_.fix(0);
    if ((opt_.encoder || opt_.stream_blocks) &&
        (!opt_.encoder || !dense_ || !opt_.split_at.empty() || opt_.split_auto)) {
        err = "plain model: an encoder (streamed or not) is a dense model (qwen35, qwen3) on one GPU";
        return false;
    }
    if (plamo_ && (opt_.encoder || opt_.vision || opt_.kv_q4 != 0 || opt_.kv_tcq != 0)) {
        err = "plain model: plamo3 is not an encoder, has no pictures and keeps its K/V in FP16 or int8";
        return false;
    }
    if (opt_.encoder || nemotron_ || ds2) opt_.spec = 0;   // no decode / stateless v1: no MTP layer, no drafts
    has_gate_ = q35;
    has_shared_ = (q35 && !dense_) || (nemotron_ && s.n_ff_shexp > 0) || (ds2 && s.n_ff_shexp > 0);
    bool shape_ok = s.key_length == s.value_length && (s.key_length == 128 || s.key_length == 256) &&
                    (s.no_rope || s.rope_dims == 64 || s.rope_dims == s.key_length) && s.n_expert_used <= 15 &&
                    (s.n_dense_lead == 0 || (ds2 && s.n_dense_lead > 0 && s.n_dense_lead < s.n_layer && s.n_ff > 0));
    if (q35)
        shape_ok = shape_ok && s.ssm_d_state == 128 && s.ssm_d_conv == 4 && s.ssm_n_group > 0 && s.n_embd % 8 == 0 &&
                   s.ssm_dt_rank % s.ssm_n_group == 0 && s.ssm_d_inner == s.ssm_dt_rank * s.ssm_d_state &&
                   (dense_ ? s.n_ff > 0 : s.n_ff_shexp > 0);
    if (nemotron_ || ds2)
        shape_ok = shape_ok && s.n_embd % 32 == 0 && s.n_ff_exp % 32 == 0 &&
                   (s.n_ff_shexp == 0 || s.n_ff_shexp % 32 == 0);
    if (!shape_ok) {
        err = "plain model: a shape this engine's kernels are not built for";
        return false;
    }
    cs_ = strata::gpu::stream_create();
    if (cs_ == nullptr) { err = "plain model: stream create failed"; return false; }
    // process constants, before any graph: the rotation (its base, and the scaling the options or the file ask for, as
    // generate.cpp resolves it), and the GDN output gate (SiLU in qwen35moe)
    if (!rope_scalings(s, opt_, rope_full_, rope_swa_, err)) return false;
    k::rope_scaling_set(rope_full_);
    k::gdn_set_silu_gate(q35);
    k::gdn_set_grouped_heads(rad_ != nullptr && q35);

    if (rad_ != nullptr) {
        if (!load_rad_embedding(err)) return false;
        if (last() || cpu_tail_ != nullptr) {
            if (!load_rad_head(err)) return false;
        }
    } else if (st_dir_ != nullptr) {
        try {
            const auto ev = st_dir_->view("model.embed_tokens.weight", "BF16");
            if (ev.shape.size() != 2 || ev.shape[1] != s.n_embd) {
                err = "plain model: model.embed_tokens.weight has unexpected shape";
                return false;
            }
            n_vocab_ = ev.shape[0];
            emb_type_ = kBF16;
            emb_row_ = (size_t) s.n_embd * 2;
            emb_ = ev.data;
        } catch (const std::exception& e) {
            err = std::string("plain model: ") + e.what();
            return false;
        }
        if (last() || cpu_tail_ != nullptr) {
            if (!upload_st_bf16("lm_head.weight", n_vocab_, s.n_embd, head_, err) ||
                !upload_st_f32("model.norm.weight", (uint64_t) s.n_embd, out_norm_, err))
                return false;
        }
    } else {
        const GgufModel& m = *model_;
        if (!load_hadamard(err)) return false;
        if (!load_embedding(err)) return false;
        const bool load_head = (last() || cpu_tail_ != nullptr) && !(tp_degree_ > 1 && tp_rank_ > 0);
        if (load_head) {   // the head: the last stage's (an encoder's: none; a CPU tail's: here; TP rank 0 only)
            if ((!opt_.encoder && !upload(m, head_name(), head_, err)) ||
                !upload_f32(m, "output_norm.weight", (uint64_t) s.n_embd, out_norm_, err))
                return false;
            if (!opt_.encoder && (head_.n_in != s.n_embd || head_.n_out != n_vocab_)) {
                err = std::string("plain model: ") + head_name() + "'s shape";
                return false;
            }
        }
    }

    const uint64_t N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    // Native .rad [QKV|Z] / [gate|up] already use their IQR paths; safetensors, .yskn and borrowed/streamed
    // blocks keep their own layouts. GGUF packs replace the original bytes; the corresponding activation slab
    // below also replaces existing slots, so neither reserves extra prefill VRAM under W0-3.
    if (tp_degree_ <= 1 && dense_ && model_ != nullptr && !rad_ && !yskn_ && !opt_.encoder && !opt_.stream_blocks &&
        !loop_ad_.active && opt_.prompt_chunk > 0 && s.n_ff > 0 && s.n_ff % 64 == 0 &&
        strata::env_auto("COMBINE_QKV_GU") != 0 && !prefill::prefill_fp32_ref_enabled() && !k::no_xmx() &&
        k::has_form(k::MatrixForm::f16_grouped)) {
        const auto b = PrefillVramBudget::for_device(dev_).snapshot();
        // Preserve the ordinary reserve and draft headroom. The weight pack must fit as ONE allocation.
        const uint64_t reserve = (opt_.reserve_mib >= 0 ? (uint64_t) opt_.reserve_mib << 20
                                                       : core::vram_room(b.total_eff, 1, kTierRoomLeast)) +
                                 opt_.draft_reserve_bytes;
        const uint64_t room = b.free_eff > reserve ? b.free_eff - reserve : 0;
        if (!b.tight && !b.integrated && room >= (1ull << 30)) prompt_pack_limit_ = std::min(room, b.max_alloc_eff);
    }
    blocks_.resize((size_t) s.n_layer);
    // the attention's K/V heads, the same in every block (checked as the blocks load)
    for (int64_t l = 0; l < s.n_layer && nkv_ == 0; ++l)
        if (s.single_mixer ? s.block_kind[(size_t) l] == BlockKind::Attention : !s.recurrent[(size_t) l])
            nkv_ = s.n_head_kv[(size_t) l];
    int64_t n_gdn = 0, n_attn = 0;
    bool rad_warm_started = false;
    bool rad_seen_rec = false, rad_seen_attn = false;
    auto start_rad_onednn_warm = [&](int64_t l_end) {
        if (rad_ == nullptr || rad_warm_started || opt_.dry) return;
        std::set<std::tuple<int, int64_t, int64_t, int64_t, bool>> seen;
        std::vector<k::I8GroupWarmShape> warm_shapes;
        auto add_shape = [&](int out_kind, int64_t rows, int64_t cols, int64_t gk, bool acc) {
            if (rows <= 0 || cols <= 0 || (cols % k::iqr::kBlockK) != 0) return;
            if (seen.emplace(out_kind, rows, cols, gk, acc).second) {
                warm_shapes.push_back({out_kind, rows, cols, gk, acc});
            }
        };
        auto add_iq = [&](const W& w, bool also_acc = false) {
            if (w.iq == nullptr) return;
            const int64_t gk =
                (w.iq->form.scale == k::iqr::ScaleKind::U8Group256RowBf16) ? 256 : k::iqr::kBlockK;
            add_shape(0, w.iq->rows, w.iq->cols, gk, false);
            if (also_acc) add_shape(0, w.iq->rows, w.iq->cols, gk, true);
        };
        auto add_iq_pair = [&](const W& w0, const W& w1) {
            if (w0.iq == nullptr || w1.iq == nullptr || w0.iq->cols != w1.iq->cols ||
                w0.iq->form.has_256_group() != w1.iq->form.has_256_group())
                return;
            const int64_t gk =
                (w0.iq->form.scale == k::iqr::ScaleKind::U8Group256RowBf16) ? 256 : k::iqr::kBlockK;
            add_shape(0, w0.iq->rows + w1.iq->rows, w0.iq->cols, gk, false);
        };
        for (int64_t li = lb_; li < l_end; ++li) {
            const Block& blk = blocks_[(size_t) li];
            for (const W* w : {&blk.qkv_all, &blk.qkv, &blk.z, &blk.q, &blk.k, &blk.v, &blk.gu_all, &blk.sh_gate,
                               &blk.sh_up}) {
                add_iq(*w);
            }
            add_iq(blk.ssm_out, true);
            add_iq(blk.o, true);
            add_iq(blk.sh_down, true);
            add_iq_pair(blk.qkv, blk.z);
            add_iq_pair(blk.k, blk.v);
            add_iq_pair(blk.sh_gate, blk.sh_up);
        }
        if (!warm_shapes.empty()) {
            std::vector<int64_t> ms{1024, 2048, 4096};
            if (opt_.prompt_chunk >= 8192) ms.push_back(8192);
            k::onednn_i8_group_warm_async(warm_shapes, ms, cs_);
            rad_warm_started = true;
        }
    };
    for (int64_t l = 0; l < s.n_layer; ++l) {   // the indices count every block; this stage loads its own
        Block& b = blocks_[(size_t) l];
        b.kind = s.single_mixer ? s.block_kind[(size_t) l]
                                : (s.recurrent[(size_t) l] ? BlockKind::Gdn : BlockKind::Attention);
        b.recurrent = s.recurrent[(size_t) l];
        b.dense_ffn = (!dense_ && l < s.n_dense_lead);
        if (b.recurrent) b.gdn = n_gdn++;
        else if (!s.single_mixer || b.kind == BlockKind::Attention) b.attn = n_attn++;
        if (opt_.stream_blocks) {
            streamed_.resize((size_t) s.n_layer);
            stream_into_ = &streamed_[(size_t) l];
        }
        bool ok = true;
        if (l >= lb_ && l < le_) {
            if (st_dir_ != nullptr) {
                ok = load_block_st(l, b, err);
            } else {
                int64_t prior = lb_;
                if (s.arch == ModelArch::SenseNovaLoop || loop_ad_.active)
                    while (prior < l && phys_layer_of(prior) != phys_layer_of(l)) ++prior;
                else prior = l;
                if (prior < l) {
                    const int64_t gdn = b.gdn, attn = b.attn;
                    b = blocks_[(size_t) prior];
                    b.gdn = gdn; b.attn = attn;
                } else {
                    ok = (rad_ != nullptr) ? load_block_rad(l, b, err) : load_block(*model_, l, b, err);
                }
            }
        }
        stream_into_ = nullptr;
        if (!ok) return false;
        if (rad_ != nullptr && !rad_warm_started && l >= lb_ && l < le_) {
            if (b.recurrent) rad_seen_rec = true;
            else rad_seen_attn = true;
            if (rad_seen_rec && rad_seen_attn) start_rad_onednn_warm(l + 1);
        }
    }
    if (st_dir_ == nullptr) {
        if (!load_qsa_indexers(model_.get(), n_attn, err)) return false;
        if (loop_ad_.active && !load_loop_adapter(err)) return false;
    }
    if (!setup_taps(err)) return false;
    // the MTP layer, when the window checks drafts and either --mtp-safetensors or the GGUF has it (its K/V the last
    // attention block's): the last stage's
    const bool ext_mtp = !opt_.mtp_safetensors.empty() && opt_.spec >= 2 && q35;
    {
        const std::string p = "blk." + std::to_string(phys_layer_of(s.n_layer)) + ".nextn.";
        model_mtp_ = st_dir_ == nullptr &&
                     (ext_mtp || (model_ != nullptr && !tight_omit_mtp_ && opt_.spec >= 2 && q35 && s.n_nextn == 1 &&
                                  model_->find(p + "eh_proj.weight") != nullptr));
        has_mtp_ = model_mtp_ && last();
    }
    if (opt_.dry) {   // the sizes only (encoder_buffer_bytes takes nkv_ and the blocks' shapes, read above)
        if (!opt_.encoder || !opt_.stream_blocks) {
            err = "plain model: a dry load is a streamed encoder's";
            return false;
        }
        return true;
    }
    if (has_mtp_) {
        mtp_allocs_[0] = allocs_.size();   // the layer's own weights (release_mtp)
        mtp_.attn = n_attn++;
        if (ext_mtp) {
            if (!load_mtp_safetensors(err)) return false;
        } else {
            const GgufModel& m = *model_;
            const std::string p = "blk." + std::to_string(phys_layer_of(s.n_layer)) + ".nextn.";
            if (!load_block(m, s.n_layer, mtp_, err) || !upload(m, p + "eh_proj.weight", mtp_eh_, err) ||
                !upload_f32(m, p + "enorm.weight", N, mtp_enorm_, err) ||
                !upload_f32(m, p + "hnorm.weight", N, mtp_hnorm_, err))
                return false;
            if (mtp_eh_.n_in != 2 * s.n_embd || mtp_eh_.n_out != s.n_embd) {
                err = "plain model: the MTP layer's eh_proj has another shape";
                return false;
            }
            mtp_head_norm_ = out_norm_;
            if (m.find(p + "shared_head_norm.weight") != nullptr &&
                !upload_f32(m, p + "shared_head_norm.weight", N, mtp_head_norm_, err))
                return false;
        }
        mtp_allocs_[1] = allocs_.size();
    }

    if (nkv_ == 0) { err = "plain model: the model has no attention block"; return false; }
    if ((opt_.kv_q4 != 0 || opt_.kv_tcq != 0) && s.key_length != 256) {
        err = "plain model: --kv q4_0, k8v4, tcq4 and tcq5 rotate heads of 256 (kv_q4.hpp, kv_tcq.hpp); this model's "
              "are " + std::to_string((long long) s.key_length) + " wide";
        return false;
    }
    if (opt_.kv_i4r != 0 && (!k::kv_i4r_hd_ok(s.key_length) || (s.key_length != 128 && s.key_length != 256))) {
        err = "plain model: --kv i4r and i6r require power-of-two head_dim 128 or 256 (kv_i4r.hpp); this model's "
              "are " + std::to_string((long long) s.key_length) + " wide";
        return false;
    }
    if (rad_ != nullptr) {
        // Fallback for single-type or short .rad models that did not trigger early async warm-up during block upload.
        start_rad_onednn_warm(le_);
    } else if (model_ != nullptr && !yskn_ && !opt_.encoder && !opt_.dry && k::onednn_dense_ok(cs_)) {
        // Overlap oneDNN dense FP16 matmul JIT compilation for 1K/2K/4K prompt shapes with expert RAM/VRAM loading.
        std::set<std::pair<int64_t, int64_t>> seen;
        std::vector<k::DenseWarmShape> dnn_shapes;
        auto add_dnn = [&](const W& w) {
            if (!w.iq && !w.yk && w.data != nullptr && w.n_out > 0 && w.n_in > 0 &&
                seen.emplace(w.n_out, w.n_in).second) {
                dnn_shapes.push_back({false, w.n_out, w.n_in});
            }
        };
        for (int64_t l = lb_; l < le_; ++l) {
            const Block& b = blocks_[(size_t) l];
            for (const W* w : {&b.qkv, &b.z, &b.alpha, &b.beta, &b.ssm_in, &b.ssm_out, &b.q, &b.k, &b.v, &b.o,
                               &b.sh_gate, &b.sh_up, &b.sh_down}) {
                add_dnn(*w);
            }
        }
        if (has_mtp_) add_dnn(mtp_eh_);
        if (!dnn_shapes.empty()) {
            k::onednn_dense_warm_async(dnn_shapes, {1024, 2048, 4096}, cs_);
        }
    }
    if (!tune_uploaded(err) || !yskn_scratch(err) || !rad_scratch(err)) return false;
    if (yskn_ != nullptr && !yskn_devs_.empty()) {
        // the decode's matrix form: time its row boundary on the largest body matrix (once a GPU, before any graph)
        const k::YsknDev* big = nullptr;
        for (const auto& d : yskn_devs_) {
            if (d.get() == head_.yk) continue;
            if (big == nullptr || (int64_t) d->rows * d->cols > (int64_t) big->rows * big->cols) big = d.get();
        }
        if (big == nullptr) big = yskn_devs_.front().get();
        k::yskn_mma_tune(*big, yskn_scratch_, cs_);
    }
    // the BF16 projections' GEMV forms timed in place (using already-uploaded weights, no duplicate allocation) for
    // each shape a window takes, including lm_head, before any graph is recorded
    try {
        auto tune = [&](const Block& b) {
            for (const W* w : {&b.qkv, &b.z, &b.alpha, &b.beta, &b.ssm_in, &b.ssm_out, &b.q, &b.k, &b.v, &b.o,
                               &b.sh_gate, &b.sh_up, &b.sh_down})
                if (w->type == kBF16 && w->data != nullptr)
                    k::bf16_gemv_fp32_mmvf_multi_tune(w->n_in, w->n_out, cs_,
                                                      static_cast<const uint16_t*>(w->data), opt_.max_t);
        };
        for (int64_t l = lb_; l < le_; ++l) tune(blocks_[(size_t) l]);
        if (head_.type == kBF16 && head_.data != nullptr)
            k::bf16_gemv_fp32_mmvf_multi_tune(head_.n_in, head_.n_out, cs_,
                                              static_cast<const uint16_t*>(head_.data), opt_.max_t);
        // the GDN recurrence's forms (Qwen3.8's verify-window kernel), one a window size
        if (!nemotron_ && std::any_of(blocks_.begin() + lb_, blocks_.begin() + le_, [](const Block& b) { return b.recurrent; }))
            k::gdn_step_tune((int) (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner), (int) s.ssm_n_group,
                             (int) s.ssm_dt_rank, cs_);
        if (has_mtp_) {
            tune(mtp_);
            if (mtp_eh_.type == kBF16 && mtp_eh_.data != nullptr)
                k::bf16_gemv_fp32_mmvf_multi_tune(mtp_eh_.n_in, mtp_eh_.n_out, cs_,
                                                  static_cast<const uint16_t*>(mtp_eh_.data), opt_.max_t);
        }
    } catch (const std::exception& e) {
        err = std::string("plain model: timing the BF16 products and the GDN recurrence: ") + e.what();
        return false;
    }
    // per-sequence state (for GDN: ssm_d_inner == ssm_dt_rank * ssm_d_state; for Mamba-2: H * P * S == ssm_d_inner * ssm_d_state)
    const int64_t C = 2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner;
    state_bytes_ = (size_t) (s.ssm_d_inner * s.ssm_d_state) * 4;
    conv_bytes_ = (size_t) (C * (s.ssm_d_conv - 1)) * 4;
    const k::QsaShapes qs = attn_shapes();
    gdn_state_.assign((size_t) n_gdn, nullptr);
    gdn_conv_.assign((size_t) n_gdn, nullptr);
    gdn_local_idx_.assign((size_t) n_gdn, -1);
    gdn_norm_.assign((size_t) n_gdn, nullptr);
    n_gdn_local_ = 0;
    for (int64_t l = lb_; l < le_; ++l) {
        const Block& b = blocks_[(size_t) l];
        if (b.recurrent) {
            gdn_local_idx_[(size_t) b.gdn] = n_gdn_local_++;
            gdn_norm_[(size_t) b.gdn] = b.ssm_norm;
        }
    }
    gdn_conv_off_ = (int64_t) (state_bytes_ / 4);
    gdn_slab_stride_ = ((gdn_conv_off_ + (int64_t) (conv_bytes_ / 4) + 63) / 64) * 64;
    gdn_qkv_stride_ = (int64_t) opt_.max_t * C;
    gdn_h_stride_ = (int64_t) opt_.max_t * C;
    gdn_gb_stride_ = (int64_t) opt_.max_t * s.ssm_dt_rank;
    gdn_slab_ = nullptr;
    if (n_gdn_local_ > 0 &&
        strata::gpu::alloc_device(&gdn_slab_, (size_t) n_gdn_local_ * (size_t) gdn_slab_stride_ * 4)) {
        allocs_.push_back(gdn_slab_);
        for (int64_t l = lb_; l < le_; ++l) {
            const Block& b = blocks_[(size_t) l];
            if (!b.recurrent) continue;
            const int64_t idx = gdn_local_idx_[(size_t) b.gdn];
            gdn_state_[(size_t) b.gdn] = gdn_slab_ + idx * gdn_slab_stride_;
            gdn_conv_[(size_t) b.gdn] = gdn_slab_ + idx * gdn_slab_stride_ + gdn_conv_off_;
        }
    } else {
        gdn_slab_ = nullptr;
        for (int64_t l = lb_; l < le_; ++l) {
            const Block& b = blocks_[(size_t) l];
            if (b.recurrent) {
                float *st = nullptr, *cv = nullptr;
                if (!strata::gpu::alloc_device(&st, state_bytes_) || !strata::gpu::alloc_device(&cv, conv_bytes_)) {
                    strata::gpu::free(st);
                    err = "plain model: no VRAM for the recurrent states";
                    return false;
                }
                allocs_.push_back(st);
                allocs_.push_back(cv);
                gdn_state_[(size_t) b.gdn] = st;
                gdn_conv_[(size_t) b.gdn] = cv;
            }
        }
    }
    const bool was_auto_max_cells = auto_max_cells_;
    auto resolve_qwen_auto_max_cells = [&](bool before_gdn_snap) -> bool {
        if (!auto_max_cells_ || !first() || cpu_tail_ != nullptr) return true;
        auto_max_cells_ = false;
        if (opt_.encoder) {
            opt_.max_cells = std::min<int64_t>(auto_max_cap_, 32768);
            return true;
        }
        size_t fb = 0, tb = 0;
        if (!strata::gpu::mem_info(&fb, &tb) || fb == 0) {
            opt_.max_cells = std::min<int64_t>(auto_max_cap_, 32768);
            return true;
        }
        const uint64_t free_b = counted_free(fb, fb, opt_.vram_free_mib);
        const bool is_split = !last() && !opt_.split_at.empty() && split_devs_.size() >= opt_.split_at.size() + 1;
        const int n_stages = is_split ? static_cast<int>(opt_.split_at.size()) + 1 : 1;
        const int64_t phys_nl = loop_ad_.active ? loop_ad_.phys_layers : s.n_layer;
        const bool want_pl_est = model_mtp_ && opt_.pipeline_windows >= 2 && is_split;
        const int n_snap_est = before_gdn_snap ? 0 : ((!glm_ && !want_pl_est) ? 0 : n_snap_);
        uint64_t fallback_per_layer_b = 0;
        if (st_dir_ != nullptr && le_ > lb_) {
            fallback_per_layer_b = strata::gpu::device_held() / static_cast<uint64_t>(le_ - lb_);
        }
        struct StageBudget {
            int64_t lb = 0, le = 0;
            bool is_last = true;
            uint64_t tb = 0, free_post = 0;
            uint64_t lay_total = 0, one_slot = 0;
        };
        std::vector<StageBudget> stages(static_cast<size_t>(n_stages));
        for (int si = 0; si < n_stages; ++si) {
            const size_t idx = static_cast<size_t>(si);
            auto& sb = stages[idx];
            sb.lb = si == 0 ? 0 : opt_.split_at[idx - 1];
            sb.le = si + 1 < n_stages ? opt_.split_at[idx] : s.n_layer;
            sb.is_last = (si + 1 == n_stages);
            if (si == 0) {
                sb.tb = tb;
                sb.free_post = free_b;
            } else {
                size_t sf = 0, st = 0;
                {
                    const OnDevice on(split_devs_[idx]);
                    if (!strata::gpu::mem_info(&sf, &st) || sf == 0) {
                        opt_.max_cells = std::min<int64_t>(auto_max_cap_, 32768);
                        return true;
                    }
                }
                const uint64_t fixed_s = stage_fixed_non_kv_bytes(s, opt_, model_.get(), rad_.get(), yskn_.get(),
                                                                  head_name(), dense_, model_mtp_, phys_nl, sb.lb,
                                                                  sb.le, sb.is_last, n_snap_est, fallback_per_layer_b);
                sb.tb = st;
                sb.free_post = static_cast<uint64_t>(sf) > fixed_s ? (static_cast<uint64_t>(sf) - fixed_s) : 0ull;
            }
        }
        uint64_t lay_total = 0, lay_max_blob = 0;
        if (!dense_) {
            std::vector<int64_t> moe_blocks;
            for (int64_t l = 0; l < s.n_layer; ++l)
                if (s.layer_routes(l)) moe_blocks.push_back(l);
            if (model_mtp_ && !mtp_dense_) moe_blocks.push_back(s.n_layer);
            std::string lerr;
            if (st_dir_ != nullptr ? build_safetensors_expert_layout(s, lerr)
                                   : expert_layout_from_gguf(opt_.gguf, moe_blocks, s.n_expert, s.n_embd, s.n_ff_exp, lerr)) {
                const auto& lay = k::cpu::expert_layout();
                lay_total = lay.total;
                lay_max_blob = lay.max_blob;
                for (int si = 0; si < n_stages; ++si) {
                    auto& sb = stages[static_cast<size_t>(si)];
                    for (size_t li = 0; li < lay.bytes.size() && li < lay.block.size(); ++li) {
                        const int64_t bl = lay.block[li];
                        if ((bl >= sb.lb && bl < sb.le) ||
                            (sb.is_last && model_mtp_ && !mtp_dense_ && bl == s.n_layer)) {
                            sb.one_slot += lay.bytes[li];
                            sb.lay_total += lay.bytes[li] * static_cast<uint64_t>(lay.n_expert);
                        }
                    }
                }
            }
            if (opt_.kv_auto && opt_.kv_i4r == 0 && opt_.kv_tcq == 0 && opt_.kv_q4 == 0 && !opt_.kv_int8 &&
                lay_total > 0) {
                std::vector<uint64_t> kv_room_ref(static_cast<size_t>(n_stages), 0);
                for (int si = 0; si < n_stages; ++si) {
                    const size_t idx = static_cast<size_t>(si);
                    const auto& sb = stages[idx];
                    const VramTierProfile svp = detect_vram_tier_profile(sb.tb, sb.free_post, sb.lay_total);
                    if (si == 0) tight_vram_ = svp.tight;
                    const int64_t res_mib_s =
                        si == 0 ? opt_.reserve_mib
                                : (opt_.reserve_later_mib >= 0 ? opt_.reserve_later_mib : opt_.reserve_mib);
                    const uint64_t res_est = res_mib_s >= 0 ? (static_cast<uint64_t>(res_mib_s) << 20)
                                                            : core::vram_room(sb.tb, 1, kTierRoomLeast) + svp.prompt_pad_bytes;
                    const uint64_t free_after_res = sb.free_post > res_est ? (sb.free_post - res_est) : 0ull;
                    const uint64_t tier_cap = svp.prefer_compressed_kv ? (free_after_res / 2) : (sb.free_post / 2);
                    const uint64_t tier_b =
                        sb.lay_total > 0 ? std::min<uint64_t>(sb.lay_total + lay_max_blob, tier_cap) : 0ull;
                    kv_room_ref[idx] = free_after_res > tier_b ? (free_after_res - tier_b) : 0ull;
                }
                const int64_t ref_cells = std::min<int64_t>(auto_max_cap_, 32768);
                const int hd = static_cast<int>(qs.head_dim);
                auto kv_row = [&](bool i8, int q4, int tcq) -> uint64_t {
                    const uint64_t i8_row = (uint64_t) hd + (uint64_t) hd / k::KV_Q8_GROUP * 2;
                    if (tcq != 0) return 2 * k::kv_tcq_bytes_per_head(hd, tcq);
                    if (q4 == 1) return 2 * k::kv_q4_bytes_per_head(hd);
                    if (q4 == 2) return i8_row + k::kv_q4_bytes_per_head(hd);
                    return i8 ? 2 * i8_row : 4 * (uint64_t) hd;
                };
                auto fits_ref = [&](uint64_t row, uint64_t* bytes) -> int64_t {
                    uint64_t total_kv = 0;
                    bool all_ok = true;
                    for (int si = 0; si < n_stages; ++si) {
                        const size_t idx = static_cast<size_t>(si);
                        const auto& sb = stages[idx];
                        uint64_t kv = 0;
                        for (int64_t l = sb.lb; l < sb.le; ++l) {
                            if (blocks_[static_cast<size_t>(l)].attn < 0) continue;
                            const int64_t c = s.layer_swa(l)
                                                  ? std::min<int64_t>(ref_cells, s.swa_window + std::max<int64_t>(opt_.prompt_chunk, opt_.max_t))
                                                  : ref_cells;
                            kv += static_cast<uint64_t>(c) * static_cast<uint64_t>(qs.n_head_kv) * row;
                        }
                        const bool stage_mtp = (si == 0 && !is_split) ? has_mtp_ : (sb.is_last && model_mtp_);
                        if (stage_mtp) kv += static_cast<uint64_t>(ref_cells) * static_cast<uint64_t>(qs.n_head_kv) * row;
                        total_kv += kv;
                        if (kv > kv_room_ref[idx]) all_ok = false;
                    }
                    if (bytes != nullptr) *bytes = total_kv;
                    return all_ok ? n_attn : 0;
                };
                auto_kv_format(fits_ref, kv_row, n_attn);
            }
        }
        const size_t hd = (size_t) qs.head_dim;
        auto kv_one_block = [&](int64_t want) -> uint64_t {
            const uint64_t cells_h = (uint64_t) std::max<int64_t>(want, 0) * (uint64_t) qs.n_head_kv;
            const uint64_t codes = cells_h * hd, scales = cells_h * (hd / k::KV_Q8_GROUP) * 2,
                           q4 = cells_h * (uint64_t) k::kv_q4_bytes_per_head((int) hd);
            return opt_.kv_i4r != 0 ? cells_h * (k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, false) +
                                                k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, true))
                   : opt_.kv_tcq != 0 ? 2 * cells_h * k::kv_tcq_bytes_per_head((int) hd, opt_.kv_tcq)
                   : opt_.kv_q4 == 1 ? 2 * q4
                   : opt_.kv_q4 == 2 ? codes + scales + q4
                   : opt_.kv_int8 ? 2 * codes + 2 * scales : 4 * codes;
        };
        const int64_t swa_cap = s.swa_window > 0
            ? ((s.swa_window + std::max<int64_t>(opt_.prompt_chunk, opt_.max_t) + qs.page_size - 1) / qs.page_size * qs.page_size)
            : 0;
        const uint64_t slot_mult = (uint64_t) (1 + std::max(0, opt_.batch_slots));
        auto kv_need_for = [&](const StageBudget& sb, int si, int64_t want) -> uint64_t {
            const int64_t aligned = (std::max<int64_t>(want, qs.page_size) + qs.page_size - 1) / qs.page_size * qs.page_size;
            uint64_t total = 0;
            for (int64_t l = sb.lb; l < sb.le; ++l) {
                if (blocks_[static_cast<size_t>(l)].attn < 0) continue;
                const int64_t c = (s.layer_swa(l) && swa_cap > 0 && opt_.batch_slots == 0)
                                      ? std::min<int64_t>(aligned, swa_cap)
                                      : aligned;
                total += slot_mult * kv_one_block(c);
                if (sparse_qsa_) total += (uint64_t) (aligned / 4 + 1) * 128 * 4 + (uint64_t) (4 + 3 * opt_.max_t) * 128 * 4 + 4;
            }
            const bool stage_mtp = (si == 0 && !is_split) ? has_mtp_ : (sb.is_last && model_mtp_);
            if (stage_mtp) total += slot_mult * kv_one_block(aligned);
            const int64_t pages = aligned / qs.page_size;
            total += (uint64_t) pages * 8;
            if (opt_.vision) total += (uint64_t) aligned * 12;
            total += (uint64_t) opt_.max_t * (uint64_t) k::qsa_decode_attn_scratch_floats(
                         sparse_qsa_ ? std::max<int64_t>(aligned, 2052) : aligned, qs) * 4;
            if (sparse_qsa_) total += (uint64_t) opt_.max_t * (uint64_t) (aligned / 4 + 1) * 4;
            return total;
        };
        int64_t chosen_cells = auto_max_cap_;
        for (int si = 0; si < n_stages; ++si) {
            const auto& sb = stages[static_cast<size_t>(si)];
            const VramTierProfile vp_s = detect_vram_tier_profile(sb.tb, sb.free_post, sb.lay_total);
            if (si == 0) tight_vram_ = tight_vram_ || vp_s.tight;
            const int64_t res_mib_s =
                si == 0 ? opt_.reserve_mib
                        : (opt_.reserve_later_mib >= 0 ? opt_.reserve_later_mib : opt_.reserve_mib);
            const uint64_t base_reserve =
                (res_mib_s >= 0 ? (static_cast<uint64_t>(res_mib_s) << 20)
                                : core::vram_room(sb.tb, 1, kTierRoomLeast)) +
                (sb.is_last ? opt_.draft_reserve_bytes : 0ull);
            int64_t n_gdn_s = 0;
            for (int64_t l = sb.lb; l < sb.le; ++l)
                if (s.recurrent[static_cast<size_t>(l)]) ++n_gdn_s;
            uint64_t snap_extra = 0;
            if ((before_gdn_snap || (si > 0 && !want_pl_est)) && n_gdn_s > 0 &&
                (model_mtp_ || opt_.draft_windows > 0 || opt_.suffix_draft > 0)) {
                snap_extra = static_cast<uint64_t>(n_gdn_s) * static_cast<uint64_t>(opt_.max_t) *
                             static_cast<uint64_t>(2 * C + 2 * s.ssm_dt_rank) * 4;
            }
            const uint64_t win_buf_est =
                static_cast<uint64_t>(opt_.max_t) *
                    static_cast<uint64_t>((8 * s.n_embd + 2 * C + 3 * s.ssm_d_inner + (sb.is_last ? n_vocab_ : 0)) * 4) +
                (64ull << 20);
            uint64_t healthy_post = 0, hard_post = 0;
            if (dense_) {
                const uint64_t pad = (yskn_ || rad_) && opt_.draft_reserve_bytes > 0 ? (448ull << 20) : vp_s.prompt_pad_bytes;
                healthy_post = std::max<uint64_t>(pad, 256ull << 20);
                hard_post = 128ull << 20;
            } else {
                const uint64_t scratch_pad = dynamic_mmvq_scratch_on() ? (32ull << 20) : (64ull << 20);
                const uint64_t window_b = tier_window_bytes(opt_.max_t, s.n_expert_used, s.n_embd, lay_max_blob,
                                                            vp_s.moe_staging_blobs, scratch_pad);
                const uint64_t fixed_sum = base_reserve + snap_extra + win_buf_est + window_b;
                const uint64_t rem_after_fixed = sb.free_post > fixed_sum ? (sb.free_post - fixed_sum) : 0ull;
                uint64_t healthy_tier = 0, hard_tier = 0;
                if (sb.lay_total > 0 || lay_total == 0) {
                    const uint64_t full_tier = sb.lay_total > 0 ? (sb.lay_total + lay_max_blob) : UINT64_MAX;
                    const uint64_t min_slots_b = std::max<uint64_t>(512ull << 20, 4 * sb.one_slot);
                    healthy_tier = std::min<uint64_t>(
                        full_tier, std::max<uint64_t>({1536ull << 20, rem_after_fixed / 4, min_slots_b}));
                    hard_tier = std::min<uint64_t>(full_tier, min_slots_b);
                }
                healthy_post = window_b + healthy_tier;
                hard_post = window_b + hard_tier;
            }
            const uint64_t fixed_core = base_reserve + snap_extra + win_buf_est;
            const uint64_t room_healthy =
                sb.free_post > fixed_core + healthy_post ? (sb.free_post - fixed_core - healthy_post) : 0ull;
            auto kv_need_stage = [&](int64_t want) -> uint64_t { return kv_need_for(sb, si, want); };
            auto fit = strata::core::context_that_fits(chosen_cells, room_healthy, kv_need_stage);
            if (fit.cells < 4096) {
                const uint64_t room_hard =
                    sb.free_post > fixed_core + hard_post ? (sb.free_post - fixed_core - hard_post) : 0ull;
                const auto fit2 = strata::core::context_that_fits(chosen_cells, room_hard, kv_need_stage);
                if (fit2.cells > fit.cells) fit = fit2;
            }
            chosen_cells = std::min<int64_t>(chosen_cells, fit.cells > 0 ? fit.cells : 2048);
        }
        opt_.max_cells = std::clamp<int64_t>(chosen_cells, 2048, auto_max_cap_);
        uint64_t total_kv_b = 0;
        for (int si = 0; si < n_stages; ++si)
            total_kv_b += kv_need_for(stages[static_cast<size_t>(si)], si, opt_.max_cells);
        std::fprintf(stderr,
                     "xestrata plain: --max-context auto resolved ceiling to %lld tokens (%.2f GiB full K/V budget)\n",
                     (long long) opt_.max_cells, (double) total_kv_b / 1073741824.0);
        return true;
    };
    if (sparse_qsa_) {
        if (!resolve_qwen_auto_max_cells(true)) return false;
        qsa_index_.resize((size_t) n_attn);
        qsa_tail_snap_.resize((size_t) n_attn);
        qsa_ord_of_.assign((size_t) n_attn, -1);
        std::vector<int64_t> phys_qsa;
        for (int64_t l = 0; l < s.n_layer; ++l) {
            if (s.recurrent[(size_t) l]) continue;
            const int64_t pl = phys_layer_of(l);
            if (std::find(phys_qsa.begin(), phys_qsa.end(), pl) == phys_qsa.end()) phys_qsa.push_back(pl);
        }
        std::sort(phys_qsa.begin(), phys_qsa.end());
        const int64_t unique_qsa = (int64_t) phys_qsa.size();
        int64_t total_qsa = 0;
        std::vector<int64_t> visit_phys_idx;
        const int64_t pre_loop_cut = loop_ad_.active ? loop_ad_.core_start : 24;
        for (int64_t l = 0; l < s.n_layer; ++l) {
            const Block& b = blocks_[(size_t) l];
            if (!s.recurrent[(size_t) l] && b.attn >= 0 && (size_t) b.attn < qsa_ord_of_.size() &&
                !(qsa_mode_ == QsaMode::PreLoop && phys_layer_of(l) >= pre_loop_cut)) {
                qsa_ord_of_[(size_t) b.attn] = total_qsa++;
                const int64_t pl = phys_layer_of(l);
                const auto it = std::lower_bound(phys_qsa.begin(), phys_qsa.end(), pl);
                visit_phys_idx.push_back((int64_t) (it - phys_qsa.begin()));
            }
        }
        // the pooled keys of max_cells as it is rounded up to whole pages below, which reset() clears
        const int64_t cells = (opt_.max_cells + qs.page_size - 1) / qs.page_size * qs.page_size;
        const int64_t qsa_blocks = cells / 4 + 1;
        const int64_t tw_max_nq = std::max<int64_t>(16, opt_.max_t);
        TwindexFit tw_fit;
        TwindexStartupDecision tw_dec;
        bool tw_want = false;
        int64_t tw_native_first = 0;
        if (twindex_requested() && total_qsa > 0 && unique_qsa > 0 && !twindex_indexer_hash_.empty()) {
            const auto& tw_cfg = twindex_config();
            tw_native_first = std::clamp<int64_t>(tw_cfg.native_first, 0, total_qsa);
            std::string tw_err;
            bool tw_not_found = false;
            std::vector<std::string> tw_hints;
            if (!opt_.gguf.empty()) tw_hints.push_back(opt_.gguf);
            if (!opt_.qsa_indexer.empty()) tw_hints.push_back(opt_.qsa_indexer);
            TwindexFit base_fit;
            bool fit_ok = twindex_load_fit(twindex_indexer_hash_, total_qsa, tw_fit, tw_err, tw_hints, &tw_not_found);
            if (!fit_ok && !tw_not_found && total_qsa != unique_qsa) {
                std::string phys_err;
                bool phys_not_found = false;
                if (twindex_load_fit(twindex_indexer_hash_, unique_qsa, base_fit, phys_err, tw_hints, &phys_not_found)) {
                    tw_fit.path = base_fit.path;
                    tw_fit.indexer_sha256 = base_fit.indexer_sha256;
                    tw_fit.n_layers = total_qsa;
                    tw_fit.idx_dim = base_fit.idx_dim;
                    tw_fit.proj_dim = base_fit.proj_dim;
                    tw_fit.idx_rot = base_fit.idx_rot;
                    tw_fit.flags = base_fit.flags;
                    tw_fit.mu.resize((size_t) total_qsa);
                    tw_fit.proj_a.resize((size_t) total_qsa);
                    tw_fit.proj_bt.resize((size_t) total_qsa);
                    for (int64_t qi = 0; qi < total_qsa; ++qi) {
                        const size_t pi = (size_t) visit_phys_idx[(size_t) qi];
                        tw_fit.mu[(size_t) qi] = base_fit.mu[pi];
                        tw_fit.proj_a[(size_t) qi] = base_fit.proj_a[pi];
                        tw_fit.proj_bt[(size_t) qi] = base_fit.proj_bt[pi];
                    }
                    fit_ok = true;
                }
            }
            if (fit_ok) {
                int64_t stage_qsa = 0;
                for (size_t a = 0; a < qsa_weights_.size(); ++a)
                    if (qsa_weights_[a].q.data && a < qsa_ord_of_.size() && qsa_ord_of_[a] >= tw_native_first)
                        ++stage_qsa;
                int64_t stage_attn = 0;
                for (int64_t i = 0; i < n_attn; ++i) {
                    bool mine = has_mtp_ && i == mtp_.attn;
                    for (int64_t l = lb_; l < le_ && !mine; ++l) mine = blocks_[(size_t) l].attn == i;
                    if (mine && !(opt_.encoder && i > 0)) ++stage_attn;
                }
                const uint64_t hd = static_cast<uint64_t>(qs.head_dim);
                const uint64_t i8_row = hd + hd / k::KV_Q8_GROUP * 2;
                const uint64_t kv_row =
                    opt_.kv_i4r != 0 ? k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, false) +
                                       k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, true)
                    : opt_.kv_tcq != 0 ? 2 * k::kv_tcq_bytes_per_head((int) hd, opt_.kv_tcq)
                    : opt_.kv_q4 == 1 ? 2 * static_cast<uint64_t>(k::kv_q4_bytes_per_head((int) hd))
                    : opt_.kv_q4 == 2 ? (i8_row + static_cast<uint64_t>(k::kv_q4_bytes_per_head((int) hd)))
                    : opt_.kv_int8 ? 2 * i8_row : 4 * hd;
                const uint64_t est_kv = static_cast<uint64_t>(stage_attn) * static_cast<uint64_t>(cells) *
                                        static_cast<uint64_t>(qs.n_head_kv) * kv_row;
                const uint64_t reserve_b =
                    opt_.reserve_mib >= 0 ? (static_cast<uint64_t>(opt_.reserve_mib) << 20) : (512ull << 20);
                size_t f_vram = 0, t_vram = 0;
                const bool vram_ok = strata::gpu::mem_info(&f_vram, &t_vram) && f_vram > 0;
                const uint64_t free_b = vram_ok ? counted_free(f_vram, f_vram, opt_.vram_free_mib) : 0;
                const uint64_t avail_vram =
                    (vram_ok && free_b > est_kv + reserve_b) ? (free_b - est_kv - reserve_b) : 0;
                if (stage_qsa > 0) {
                    tw_dec = twindex_decide_startup(stage_qsa, qsa_blocks, tw_max_nq, avail_vram, vram_ok,
                                                    /*with_current=*/true, /*native_use_rows=*/false, rope_full_,
                                                    qsa_bf16_table_, tw_fit, "xestrata plain", cs_);
                    tw_want = tw_dec.enable;
                }
            } else if (!tw_not_found || tw_cfg.force_on()) {
                std::fprintf(stderr, "xestrata plain: twindex disabled: %s (falling back to native QSA)\n",
                             tw_err.c_str());
            }
        }
        auto take = [&](auto*& p, size_t bytes) {
            if (!strata::gpu::alloc_device(&p, bytes)) return false;
            allocs_.push_back(p);
            return strata::gpu::memset(p, 0, bytes);
        };
        std::vector<const float*> tw_pooled((size_t) std::max<int64_t>(total_qsa, 0), nullptr);
        for (size_t a = 0; a < qsa_weights_.size(); ++a) {
            if (!qsa_weights_[a].q.data) continue;
            auto& ib = qsa_index_[a];
            const int64_t qi = a < qsa_ord_of_.size() ? qsa_ord_of_[a] : -1;
            const bool layer_tw = tw_want && qi >= tw_native_first;
            bool pool_ok = false;
            if (layer_tw) {
                const size_t pbytes = (size_t) qsa_blocks * 128 * 4;
                void* hp = nullptr;
                void* dp = nullptr;
                if (strata::gpu::alloc_host(&hp, pbytes) && strata::gpu::device_pointer(&dp, hp)) {
                    std::memset(hp, 0, pbytes);
                    ib.pooled = static_cast<float*>(dp);
                    allocs_.push_back(dp);
                    pool_ok = true;
                } else {
                    std::fprintf(stderr, "xestrata plain: twindex: cannot pin %.1f MiB of host RAM (falling back to VRAM)\n",
                                 (double) pbytes / 1048576.0);
                    tw_want = false;
                }
            }
            if (!pool_ok) pool_ok = take(ib.pooled, (size_t) qsa_blocks * 128 * 4);
            if (!take(ib.tail, size_t(3) * 128 * 4) || !take(ib.dead, size_t(128) * 4) ||
                !pool_ok || !take(ib.block_pos, 4)) {
                err = "plain model: no VRAM for the QSA indexer state";
                return false;
            }
            if (tw_want && qi >= tw_native_first) tw_pooled[(size_t) qi] = ib.pooled;
            for (int t = 0; t < opt_.max_t - 1; ++t) {
                float* copy = nullptr;
                if (!take(copy, size_t(3) * 128 * 4)) { err = "plain model: no VRAM for QSA tail copies"; return false; }
                qsa_tail_snap_[a].push_back(copy);
            }
        }
        if (tw_want) {
            auto tw = std::make_unique<TwindexEngine>();
            std::string tw_err;
            if (tw->init(tw_fit, tw_pooled, qsa_blocks, tw_max_nq, rope_full_, qsa_bf16_table_, tw_err, 0, true, &tw_dec)) {
                twindex_ = std::move(tw);
            } else {
                std::fprintf(stderr, "xestrata plain: twindex init failed: %s (falling back to native QSA)\n",
                             tw_err.c_str());
            }
        }
        if (const char* pe = strata::env_get("QSA_SCAN_PROFILE"); pe != nullptr && pe[0] != '\0' && std::strtol(pe, nullptr, 10) != 0) {
            qsa_scan_prof_ = true;
            const bool want_events = !k::gpu_stamp_available() || step_form_.form() == 1;
            if (!want_events) {
                const size_t n_stamps = 2 + (size_t) n_attn * 4;
                if (take(qsa_prof_dev_, n_stamps * sizeof(unsigned long long))) {
                    qsa_prof_host_.assign(n_stamps, 0);
                } else {
                    qsa_scan_prof_ = false;
                }
            } else {
                qsa_scan_prof_events_ = true;
                step_form_.fix(1);
                bool ok_ev = strata::gpu::event_create(&qsa_prof_win_ev_[0], true) &&
                             strata::gpu::event_create(&qsa_prof_win_ev_[1], true);
                qsa_prof_layer_ev_.assign((size_t) n_attn, {nullptr, nullptr, nullptr, nullptr});
                for (size_t a = 0; ok_ev && a < qsa_weights_.size(); ++a) {
                    if (!qsa_weights_[a].q.data) continue;
                    for (int k = 0; ok_ev && k < 4; ++k)
                        ok_ev = strata::gpu::event_create(&qsa_prof_layer_ev_[a][(size_t) k], true);
                }
                if (!ok_ev) { qsa_scan_prof_ = false; qsa_scan_prof_events_ = false; }
            }
        }
    }
    // the states after a window's rows but its last, for going back to the last accepted draft: a window checks up to
    // spec - 1 drafts (at most the window kernel's snapshots); every stage's recurrent blocks
    // (--suffix-draft, --lookup-chain: as many as a window's drafts can be, MTP layer or not)
    // (--draft dflash2: DFlash2's windows, draft_windows.  Those past what the MTP layer and the lookup need are the
    // drafter's, as set_window_drafts' are: set_window_drafts may free them, n_snap_load_ marks where they start)
    // Resolve --pipeline-windows auto after split topology and model MTP eligibility are known (v2 §3.3, M08).
    if (opt_.pipeline_windows_auto && opt_.pipeline_windows <= 0 && !opt_.split_at.empty() && cpu_tail_ == nullptr) {
        if (model_mtp_ && !sparse_qsa_ && opt_.split_at.size() == 1 && opt_.batch_slots == 0 && opt_.spec >= 2) {
            opt_.pipeline_windows = 2;
        } else {
            opt_.pipeline_windows = 1;
        }
    }
    const int widest = std::min(opt_.max_t, k::kVerifyMaxT + 1) - 1;
    const bool want_pl = model_mtp_ && opt_.pipeline_windows >= 2 && !opt_.split_at.empty() && cpu_tail_ == nullptr;
    const bool host_spec_on = strata::spec::CopyEditDrafter::copy_index_enabled() ||
                              strata::spec::CopyEditDrafter::edit_copy_enabled() ||
                              strata::spec::OmegaTreeBuilder::enabled();
    const int lookup = (opt_.suffix_draft > 0 || opt_.lookup_chain > 0 || opt_.ngram_chain > 0 ||
                        (host_spec_on && widest > 0 && !glm_ && !want_pl)) ? widest : 0;
    const int beside = std::min(opt_.draft_windows, widest);
    if (!nemotron_ && (model_mtp_ || lookup > 0 || beside > 0)) {
        if (model_mtp_) opt_.spec = std::min({opt_.spec, opt_.max_t, k::kVerifyMaxT + 1});
        n_mtp_ = model_mtp_ ? opt_.spec - 1 : 0;
        n_snap_load_ = std::max(n_mtp_, lookup);
        n_snap_ = std::max(n_snap_load_, beside);
        if (!glm_ && !want_pl && n_gdn_local_ > 0) {
            if (n_snap_ > 0 && !alloc_gdn_rec(err)) return false;
        } else {
            gdn_snap_.assign(gdn_state_.size(), {});
            conv_snap_.assign(gdn_state_.size(), {});
            for (size_t g = 0; g < gdn_state_.size(); ++g)
                for (int t = 0; t < n_snap_ && gdn_state_[g] != nullptr; ++t) {
                    float *st = nullptr, *cv = nullptr;
                    if (!strata::gpu::alloc_device(&st, (size_t) (s.ssm_d_state * s.ssm_dt_rank * s.ssm_d_state) * 4) ||
                        !strata::gpu::alloc_device(&cv, (size_t) (C * (s.ssm_d_conv - 1)) * 4)) {
                        strata::gpu::free(st);
                        err = "plain model: no VRAM for the recurrent states' copies (--spec)";
                        return false;
                    }
                    if (t < n_snap_load_) {
                        allocs_.push_back(st);
                        allocs_.push_back(cv);
                    }
                    gdn_snap_[g].push_back(st);
                    conv_snap_[g].push_back(cv);
                }
        }
    }
    // the CPU tail's recurrent layers keep the same row copies in RAM (its blocks run row by row to take them)
    if (cpu_tail_ != nullptr) cpu_tail_->set_snap_rows(n_snap_);
    // --pipeline-windows 2: on a stage before the last, the copies a guessed window may have to give back (pl_save)
    if (model_mtp_ && n_snap_ > 0 && opt_.pipeline_windows >= 2 && !last()) {
        pl_bak_state_.assign(gdn_state_.size(), {});
        pl_bak_conv_.assign(gdn_state_.size(), {});
        pl_pre_state_.assign(gdn_state_.size(), nullptr);
        pl_pre_conv_.assign(gdn_state_.size(), nullptr);
        const size_t sb = (size_t) (s.ssm_d_state * s.ssm_dt_rank * s.ssm_d_state) * 4, cb = (size_t) (C * (s.ssm_d_conv - 1)) * 4;
        auto take = [&](float*& p, size_t bytes) {
            if (!strata::gpu::alloc_device(&p, bytes)) return false;
            allocs_.push_back(p);
            return true;
        };
        bool ok = true;
        for (size_t g = 0; g < gdn_state_.size() && ok; ++g) {
            if (gdn_state_[g] == nullptr) continue;
            ok = take(pl_pre_state_[g], sb) && take(pl_pre_conv_[g], cb);
            for (int t = 0; t < n_snap_ && ok; ++t) {
                float *st = nullptr, *cv = nullptr;
                ok = take(st, sb) && take(cv, cb);
                pl_bak_state_[g].push_back(st);
                pl_bak_conv_[g].push_back(cv);
            }
        }
        pl_ready_ = ok;
        if (!ok)
            std::fprintf(stderr, "xestrata plain: --pipeline-windows 2: no VRAM for the guessed windows' copies on %s; the "
                                 "decode stays serial\n", strata::gpu::device_name(dev_).c_str());
    }
    // the drafts' head over a token subset (Qwen3.8's draft head, mtp.cpp): on the RX 9060 XT the whole Q8_0 head of
    // Qwen3.6's 248,320 tokens took 1.7 ms a draft, at the card's bandwidth, 2026-10-15.  The engine's row layouts
    // (upload) rewrite each row in place, so a row keeps its GGUF type's size.
    if (((has_mtp_ && n_mtp_ > 0) || !opt_.draft_model.empty()) && !opt_.draft_vocab.empty() && head_.data != nullptr) {
        const int gguf_type = head_.type == k::kNativeQ8Rows    ? kQ80
                              : head_.type == k::kNativeQ6KRows ? kQ6K
                                                                : head_.type;
        const size_t row = head_.type == kBF16 ? (size_t) head_.n_in * 2
                                               : k::cpu::native_row_bytes(gguf_type, head_.n_in);
        const W& hw = mtp_head_.data != nullptr ? mtp_head_ : head_;
        const bool zc_ok = DraftSubset::zero_copy_enabled() && !opt_.coupled_draft &&
                           (hw.type == kBF16 || hw.type == kF32 || k::native_mmvq_indexed_supported(hw.type));
        subset_ = std::make_shared<DraftSubset>();   // the shared part (core/draft_head), as Qwen3.8's drafter's
        if (zc_ok) {
            if (!subset_->load_zero_copy(opt_.draft_vocab, n_vocab_, DraftSubset::kDynamicSlots, "xestrata plain", err))
                return false;
            if (subset_->size() > 0) {
                dhead_ = nullptr;
                dvocab_ = subset_->ids();
                n_dvocab_ = subset_->size();
            }
        } else {
            if (!subset_->load(opt_.draft_vocab, n_vocab_, head_.data, row, cs_, "xestrata plain", err)) return false;
            if (subset_->size() > 0) {
                dhead_ = const_cast<uint8_t*>(subset_->rows());
                dvocab_ = subset_->ids();
                n_dvocab_ = subset_->size();
            }
        }
    }
    if (!resolve_qwen_auto_max_cells(false)) return false;
    n_pages_ = (opt_.max_cells + qs.page_size - 1) / qs.page_size;
    opt_.max_cells = n_pages_ * qs.page_size;
    // the sliding-window layers' ring (plamo3): the window and the most cells a run writes at once (a prompt chunk, a
    // window), whole pages, so that a chunk's last writes leave the cells its first query sees; none where the
    // context is not longer than that
    attn_swa_.assign((size_t) n_attn, false);
    for (int64_t l = 0; l < s.n_layer; ++l)
        if (blocks_[(size_t) l].attn >= 0) attn_swa_[(size_t) blocks_[(size_t) l].attn] = blocks_[(size_t) l].swa;
    // XESTRATA_PLAIN_RING=0: those layers' pools as long as the others' (A/B)
    static const bool ring_env = [] {
        const char* v = strata::env_get("PLAIN_RING");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    if (s.swa_window > 0 && opt_.batch_slots == 0 && ring_env) {
        const int64_t run = std::max<int64_t>(opt_.prompt_chunk, opt_.max_t);
        const int64_t pages = (s.swa_window + run + qs.page_size - 1) / qs.page_size;
        if (pages < n_pages_) ring_pages_ = pages;
        if (ring_pages_ > 0 && first())
            std::fprintf(stderr, "xestrata plain: the sliding-window layers' K/V in a ring of %lld cells (window %lld)\n",
                         (long long) ring_pages_ * qs.page_size, (long long) s.swa_window);
    }
    // --kv not given, a MoE model: resolve the K/V format BEFORE resolve_kv_resident so kv_resident_fits_vram sees the
    // chosen compressed format (i6r/i4r/int8) rather than unpicked FP16 sizes, evaluating all stages on a layer split.
    if (!dense_ && root_ == this && !opt_.encoder && opt_.kv_auto && opt_.kv_i4r == 0 && opt_.kv_tcq == 0 &&
        opt_.kv_q4 == 0 && !opt_.kv_int8) {
        size_t f = 0, t = 0;
        std::vector<int64_t> moe_blocks;
        for (int64_t l = 0; l < s.n_layer; ++l)
            if (s.layer_routes(l)) moe_blocks.push_back(l);
        if (model_mtp_ && !mtp_dense_) moe_blocks.push_back(s.n_layer);
        if (strata::gpu::mem_info(&f, &t) &&
            (st_dir_ != nullptr ? build_safetensors_expert_layout(s, err)
                                : expert_layout_from_gguf(opt_.gguf, moe_blocks, s.n_expert, s.n_embd, s.n_ff_exp, err))) {
            const auto& lay = k::cpu::expert_layout();
            const bool is_split = !opt_.split_at.empty() && split_devs_.size() >= opt_.split_at.size() + 1;
            const int n_stages = is_split ? static_cast<int>(opt_.split_at.size()) + 1 : 1;
            const int64_t phys_nl = loop_ad_.active ? loop_ad_.phys_layers : s.n_layer;
            const bool want_pl_est = model_mtp_ && opt_.pipeline_windows >= 2 && is_split && cpu_tail_ == nullptr;
            const int n_snap_est = (!glm_ && !want_pl_est) ? 0 : n_snap_;
            uint64_t fallback_per_layer_b = 0;
            if (st_dir_ != nullptr && le_ > lb_) {
                fallback_per_layer_b = strata::gpu::device_held() / static_cast<uint64_t>(le_ - lb_);
            }
            struct MoeStage {
                int64_t lb = 0, le = 0;
                bool is_last = true;
                uint64_t kv_room = 0;
                uint64_t free_after_res = 0;
            };
            std::vector<MoeStage> mstages(static_cast<size_t>(n_stages));
            bool stages_ok = true;
            for (int si = 0; si < n_stages; ++si) {
                const size_t idx = static_cast<size_t>(si);
                auto& ms = mstages[idx];
                ms.lb = si == 0 ? 0 : opt_.split_at[idx - 1];
                ms.le = si + 1 < n_stages ? opt_.split_at[idx] : s.n_layer;
                ms.is_last = (si + 1 == n_stages);
                uint64_t s_tb = t, s_free_post = 0;
                if (si == 0) {
                    s_free_post = counted_free(f, f, opt_.vram_free_mib);
                } else {
                    size_t sf = 0, st = 0;
                    {
                        const OnDevice on(split_devs_[idx]);
                        if (!strata::gpu::mem_info(&sf, &st)) {
                            stages_ok = false;
                            break;
                        }
                    }
                    const uint64_t fixed_s = stage_fixed_non_kv_bytes(s, opt_, model_.get(), rad_.get(), yskn_.get(),
                                                                      head_name(), dense_, model_mtp_, phys_nl, ms.lb,
                                                                      ms.le, ms.is_last, n_snap_est,
                                                                      fallback_per_layer_b);
                    s_tb = st;
                    s_free_post = static_cast<uint64_t>(sf) > fixed_s ? (static_cast<uint64_t>(sf) - fixed_s) : 0ull;
                }
                uint64_t s_lay_total = 0;
                for (size_t li = 0; li < lay.bytes.size() && li < lay.block.size(); ++li) {
                    const int64_t bl = lay.block[li];
                    if ((bl >= ms.lb && bl < ms.le) ||
                        (ms.is_last && model_mtp_ && !mtp_dense_ && bl == s.n_layer)) {
                        s_lay_total += lay.bytes[li] * static_cast<uint64_t>(lay.n_expert);
                    }
                }
                const VramTierProfile svp = detect_vram_tier_profile(s_tb, s_free_post, s_lay_total);
                if (si == 0) tight_vram_ = svp.tight;
                const int64_t res_mib_s =
                    si == 0 ? opt_.reserve_mib
                            : (opt_.reserve_later_mib >= 0 ? opt_.reserve_later_mib : opt_.reserve_mib);
                const uint64_t s_reserve =
                    res_mib_s >= 0 ? (static_cast<uint64_t>(res_mib_s) << 20)
                                   : core::vram_room(s_tb, /*parts*/ 1, kTierRoomLeast) + svp.prompt_pad_bytes;
                ms.free_after_res = s_free_post > s_reserve ? (s_free_post - s_reserve) : 0ull;
                const uint64_t tier_cap = svp.prefer_compressed_kv ? (ms.free_after_res / 2) : (s_free_post / 2);
                const uint64_t tier_b =
                    s_lay_total > 0 ? std::min<uint64_t>(s_lay_total + lay.max_blob, tier_cap) : 0ull;
                ms.kv_room = ms.free_after_res > tier_b ? (ms.free_after_res - tier_b) : 0ull;
            }
            if (stages_ok) {
                int64_t explicit_res = opt_.kv_vram > 0 ? opt_.kv_vram : (opt_.kv_resident > 0 ? opt_.kv_resident : 0);
                if (explicit_res <= 0) {
                    if (const char* e = strata::env_get("KV_VRAM")) {
                        const long long v = std::strtoll(e, nullptr, 10);
                        if (v > 0) explicit_res = v;
                    }
                }
                const int64_t explicit_slots =
                    explicit_res > 0 ? (explicit_res + opt_.max_t + qs.page_size - 1) / qs.page_size : 0;
                const bool explicit_stream = explicit_slots > 0 && explicit_slots < n_pages_ && !glm_ && !opt_.cpu &&
                                             cpu_tail_ == nullptr && !opt_.encoder && opt_.batch_slots == 0;
                const int hd = static_cast<int>(qs.head_dim);
                auto kv_row = [&](bool i8, int q4, int tcq) -> uint64_t {
                    const uint64_t i8_row = (uint64_t) hd + (uint64_t) hd / k::KV_Q8_GROUP * 2;
                    if (tcq != 0) return 2 * k::kv_tcq_bytes_per_head(hd, tcq);
                    if (q4 == 1) return 2 * k::kv_q4_bytes_per_head(hd);
                    if (q4 == 2) return i8_row + k::kv_q4_bytes_per_head(hd);
                    return i8 ? 2 * i8_row : 4 * (uint64_t) hd;
                };
                auto stage_kv_bytes = [&](const MoeStage& ms, int si, uint64_t row) -> uint64_t {
                    uint64_t kv = 0;
                    for (int64_t l = ms.lb; l < ms.le; ++l) {
                        const int64_t a = blocks_[static_cast<size_t>(l)].attn;
                        if (a < 0 || (opt_.encoder && a > 0)) continue;
                        const bool is_swa = s.layer_swa(l);
                        const int64_t cells = (explicit_stream && !is_swa)
                                                  ? explicit_slots * qs.page_size
                                                  : (is_swa && ring_pages_ > 0)
                                                        ? std::min<int64_t>(opt_.max_cells, ring_pages_ * qs.page_size)
                                                        : opt_.max_cells;
                        kv += static_cast<uint64_t>(cells) * static_cast<uint64_t>(qs.n_head_kv) * row;
                    }
                    const bool stage_mtp = (si == 0 && !is_split) ? has_mtp_ : (ms.is_last && model_mtp_);
                    if (stage_mtp) {
                        const int64_t cells = explicit_stream ? explicit_slots * qs.page_size : opt_.max_cells;
                        kv += static_cast<uint64_t>(cells) * static_cast<uint64_t>(qs.n_head_kv) * row;
                    }
                    return kv;
                };
                auto fits = [&](uint64_t row, uint64_t* bytes) -> int64_t {
                    uint64_t total_kv = 0;
                    bool all_ok = true;
                    for (int si = 0; si < n_stages; ++si) {
                        const auto& ms = mstages[static_cast<size_t>(si)];
                        const uint64_t kv = stage_kv_bytes(ms, si, row);
                        total_kv += kv;
                        if (kv > ms.kv_room) all_ok = false;
                    }
                    if (bytes != nullptr) *bytes = total_kv;
                    return all_ok ? n_attn : 0;   // the whole cache on the GPU(s), or the pick rounds it
                };
                auto_kv_format(fits, kv_row, n_attn);
                if (opt_.kv_tcq != 0) {
                    bool tcq_fits_res = true;
                    const uint64_t tcq_row = kv_row(false, 0, opt_.kv_tcq);
                    for (int si = 0; si < n_stages; ++si) {
                        const auto& ms = mstages[static_cast<size_t>(si)];
                        if (stage_kv_bytes(ms, si, tcq_row) > ms.free_after_res) tcq_fits_res = false;
                    }
                    if (explicit_stream || (!tcq_fits_res && opt_.kv_resident < 0 && opt_.max_cells >= 65536)) {
                        opt_.kv_tcq = 0;
                        opt_.kv_int8 = true;
                        std::fprintf(stderr, "xestrata plain: the K/V cache in int8 for KV streaming\n");
                    }
                }
            }
        }
    }
    // --kv-resident: resolve auto/off/N, then plan the streamed layers' ring (the trailing cells in VRAM, the rest in
    // the host copy). The sliding-window layers keep their own ring; the MTP layer's attention streams too. The ring
    // holds the resident cells and a window's own (a verify window appends its drafts before it reads, and a rejected
    // draft's cells must not overwrite the tail the next window reads).
    if (!resolve_kv_resident(err)) return false;
    attn_stream_.assign((size_t) n_attn, false);
    kv_host_.assign((size_t) n_attn, k::KvHostPools{});
    if (kv_resident_cells_ > 0) {
        const int64_t slots = (kv_resident_cells_ + opt_.max_t + qs.page_size - 1) / qs.page_size;
        if (slots < n_pages_) {
            kv_stream_slots_ = slots;
            for (size_t a = 0; a < (size_t) n_attn; ++a) attn_stream_[a] = !attn_swa_[a];
        } else {
            kv_resident_cells_ = 0;   // the whole context fits the ring: fully resident, as without --kv-resident
        }
    }
    if (kv_stream_slots_ > 0 && first()) {
        if (kv_split_cpu_)
            std::fprintf(stderr, "xestrata plain: split GPU+CPU KV decode: the last %lld cells a layer in VRAM, "
                                 "older cells in RAM on %d CPU threads (~%.2f GiB of host copy)\n",
                         (long long) kv_resident_cells_, kv_split_cpu_threads(),
                         (double) kv_host_bytes() / 1073741824.0);
        else
            std::fprintf(stderr, "xestrata plain: KV streaming: the last %lld cells a layer in VRAM, the rest in RAM "
                                 "(~%.2f GiB of host copy)\n", (long long) kv_resident_cells_,
                         (double) kv_host_bytes() / 1073741824.0);
    }
    // the decode attention's form for this GPU (an fp16 cache), timed before any graph is recorded and before the cache
    // takes its VRAM (an encoder does not decode)
    if (!opt_.kv_int8 && opt_.kv_q4 == 0 && opt_.kv_tcq == 0 && opt_.kv_i4r == 0 && !opt_.encoder) {
        try {
            k::qsa_dense_attn_tune(qs, opt_.max_cells, cs_);
        } catch (const std::exception& e) {
            err = std::string("plain model: timing the decode attention: ") + e.what();
            return false;
        }
    }
    // and the prompt attention's kernel (prompt_attn: the matrix engines', the FP16 one or the decode one), as long
    // as the VRAM is free; GLM-5.3-Flash's prompt takes its own (plain_prompt_glm5.cpp)
    if (opt_.prompt_chunk > 0 && !glm_)
        k::prompt_attn_tune(qs, opt_.kv_i4r != 0 ? 5 : opt_.kv_tcq != 0 ? 4 : opt_.kv_q4 == 1 ? 2 : opt_.kv_q4 == 2 ? 3 : opt_.kv_int8 ? 1 : 0,
                            opt_.max_cells, cs_, !timings_left_out(kv_stream_slots_ > 0));
    {
        const size_t cells = (size_t) (n_pages_ * qs.n_head_kv * qs.page_size);
        k_pool_.assign((size_t) n_attn, nullptr);
        v_pool_.assign((size_t) n_attn, nullptr);
        k_q_.assign((size_t) n_attn, nullptr);
        v_q_.assign((size_t) n_attn, nullptr);
        k_scale_.assign((size_t) n_attn, nullptr);
        v_scale_.assign((size_t) n_attn, nullptr);
        k_q4_.assign((size_t) n_attn, nullptr);
        v_q4_.assign((size_t) n_attn, nullptr);
        k_tc_.assign((size_t) n_attn, nullptr);
        v_tc_.assign((size_t) n_attn, nullptr);
        tc_ring_.assign((size_t) n_attn, nullptr);
        k_i4r_.assign((size_t) n_attn, nullptr);
        v_i4r_.assign((size_t) n_attn, nullptr);
        k_sink_.assign((size_t) n_attn, nullptr);
        v_sink_.assign((size_t) n_attn, nullptr);
        tcq_defer_ = strata::env_auto("KV_TCQ_DEFER") != 0;
        // 3-tier elastic K/V growth:
        //   Tier 1 (2 MiB VMM): VMM K/V + VMM-segmented ExpertCache (or free-VRAM reserve on dense)
        //   Tier 2 (64 KiB VMM, e.g. Arc Pro B70): VMM K/V + 384 MiB USM-piece ExpertCache (zero prefill slowdown)
        //   Tier 3 (non-VMM or XESTRATA_KV_GROW=3): per-layer USM K/V realloc (1+1/L peak) + USM-piece ExpertCache
        const char* ev_grow = strata::env_get("KV_GROW");
        int want_grow = opt_.kv_grow;
        if (ev_grow != nullptr && ev_grow[0] != '\0') {
            if (ev_grow[0] == '0') want_grow = 0;
            else if (ev_grow[0] == '2') want_grow = 2;
            else if (ev_grow[0] == '3') want_grow = 3;
            else want_grow = 1;
        }
        const char* iv_env = strata::env_get("KV_GROW_INIT");
        const long long init_raw = iv_env != nullptr ? std::strtoll(iv_env, nullptr, 10) : 0;
        const int64_t init_cells = init_raw > 0 ? (int64_t) init_raw : 16384;
        const bool asked = want_grow > 0 ||
                           (want_grow < 0 && (was_auto_max_cells || vmm_large_pages() || (serve_ && vmm_available())));
        const char* why = !(first() && last()) ? "a layer split"
                        : cpu_tail_ != nullptr ? "a CPU tail"
                        : opt_.batch_slots > 0 ? "--batch"
                        : opt_.encoder ? "an encoder"
                        : kv_stream_slots_ > 0 ? "KV streaming keeps the K/V's VRAM fixed (the ring)"
                        : nullptr;
        kv_elastic_tier_ = 0;
        if (asked && why == nullptr && opt_.max_cells > init_cells) {
            if (want_grow == 3 || !vmm_available()) {
                kv_elastic_tier_ = 3;
            } else if (want_grow != 2 && vmm_large_pages() && (dense_ || opt_.vram_segment_mib >= 64)) {
                kv_elastic_tier_ = 1;
            } else {
                kv_elastic_tier_ = 2;
            }
        }
        const bool grow = kv_elastic_tier_ > 0;
        if (want_grow > 0 && !grow && why != nullptr)
            std::fprintf(stderr, "xestrata plain: --kv-grow is off: %s\n", why);
        if (kv_elastic_tier_ == 1 && !dense_) opt_.vram_elastic = true;   // Tier 1: VMM-segmented ExpertCache
        kv_usm_attn_.assign((size_t) n_attn, false);
        kv_usm_pages_ = kv_elastic_tier_ == 3
            ? (std::min<int64_t>(opt_.max_cells, init_cells) + qs.page_size - 1) / qs.page_size
            : 0;
        if (grow) {
            std::fprintf(stderr,
                         "xestrata plain: elastic K/V tier %d active (initial %lld -> ceiling %lld tokens); "
                         "a parked conversation's cells %s\n",
                         kv_elastic_tier_, (long long) std::min<int64_t>(opt_.max_cells, init_cells),
                         (long long) opt_.max_cells,
                         strata::core::kv_grow_hold() ? "stay while it waits" : "go back after each request");
        }
        // #5715: the room this stage's K/V cache has, read before any of it is allocated, so a start that does not fit
        // says the largest context that does (context_fit.hpp) instead of the number of cells it stopped at
        size_t kv_room_b = 0, kv_total_b = 0;
        const bool kv_room_known = strata::gpu::mem_info(&kv_room_b, &kv_total_b) && kv_room_b > 0;
        const size_t kv_head_dim = (size_t) qs.head_dim;
        // one attention block's K/V at a context of `want` tokens (alloc_kv): every KV head has its own cells
        auto kv_block_bytes = [&](int64_t want) -> uint64_t {
            const uint64_t cells = (uint64_t) std::max<int64_t>(want, 0) * (uint64_t) qs.n_head_kv;
            const uint64_t codes = cells * kv_head_dim, scales = cells * (kv_head_dim / k::KV_Q8_GROUP) * 2,
                           q4 = cells * (uint64_t) k::kv_q4_bytes_per_head((int) kv_head_dim);
            return opt_.kv_i4r != 0 ? cells * (k::kv_i4r_plane_bytes_per_head((int) kv_head_dim, opt_.kv_i4r, false) +
                                              k::kv_i4r_plane_bytes_per_head((int) kv_head_dim, opt_.kv_i4r, true))
                   : opt_.kv_tcq != 0 ? 2 * cells * k::kv_tcq_bytes_per_head((int) kv_head_dim, opt_.kv_tcq)
                   : opt_.kv_q4 == 1 ? 2 * q4
                   : opt_.kv_q4 == 2 ? codes + scales + q4
                   : opt_.kv_int8 ? 2 * codes + 2 * scales : 4 * codes;
        };
        auto kv_bytes_at = [&](int64_t want) -> uint64_t {   // this stage's blocks at a context of `want` tokens
            uint64_t total = 0;
            for (int64_t i2 = 0; i2 < n_attn; ++i2) {
                bool mine2 = has_mtp_ && i2 == mtp_.attn;
                for (int64_t l = lb_; l < le_ && !mine2; ++l) mine2 = blocks_[(size_t) l].attn == i2;
                if (!mine2 || (opt_.encoder && i2 > 0)) continue;   // an encoder's layers share the first's cells
                if (sparse_qsa_ && (size_t) i2 < qsa_index_.size() && qsa_index_[(size_t) i2].tail) {
                    if (!(twindex_ && twindex_->ready()))
                        total += (uint64_t) (want / 4 + 1) * 128 * 4;
                    total += (uint64_t) (4 + 3 * opt_.max_t) * 128 * 4 + 4;
                }
                if (kv_streamed((size_t) i2))   // streamed: the ring's VRAM, fixed (the rest is the host copy, in RAM)
                    total += kv_block_bytes(kv_stream_slots_ * qs.page_size);
                else
                    total += kv_block_bytes(ringed((size_t) i2) ? std::min<int64_t>(want, ring_pages_ * qs.page_size)
                                                                : want);
            }
            return total;
        };
        for (int64_t i = 0; i < n_attn; ++i) {   // this stage's attention blocks, the MTP layer on the last
            bool mine = has_mtp_ && i == mtp_.attn;
            for (int64_t l = lb_; l < le_ && !mine; ++l) mine = blocks_[(size_t) l].attn == i;
            if (!mine) continue;
            const size_t a = (size_t) i;
            KvPtrs p;
            // an encoder reads the whole prompt in one chunk (encode), so a layer's attention reads only the K/V it
            // wrote itself: every layer shares the first's cells (Qwen3-VL-8B's 36 layers of 4096 cells: 16 MiB, not
            // 590)
            if (opt_.encoder && i > 0 &&
                (k_pool_[0] != nullptr || k_q_[0] != nullptr || k_q4_[0] != nullptr || k_tc_[0] != nullptr ||
                 k_i4r_[0] != nullptr)) {
                k_pool_[a] = k_pool_[0];
                v_pool_[a] = v_pool_[0];
                k_scale_[a] = k_scale_[0];
                v_scale_[a] = v_scale_[0];
                k_q_[a] = k_q_[0];
                v_q_[a] = v_q_[0];
                k_q4_[a] = k_q4_[0];
                v_q4_[a] = v_q4_[0];
                k_tc_[a] = k_tc_[0];
                v_tc_[a] = v_tc_[0];
                tc_ring_[a] = tc_ring_[0];
                k_i4r_[a] = k_i4r_[0];
                v_i4r_[a] = v_i4r_[0];
                k_sink_[a] = k_sink_[0];
                v_sink_[a] = v_sink_[0];
                continue;
            }
            const bool vmm_here = (kv_elastic_tier_ == 1 || kv_elastic_tier_ == 2) && !kv_streamed(a) && !ringed(a);
            const bool usm_grow_here = (kv_elastic_tier_ == 3) && !kv_streamed(a) && !ringed(a);
            kv_usm_attn_[a] = usm_grow_here;
            const size_t vram_cells = kv_streamed(a) ? (size_t) (kv_stream_slots_ * qs.n_head_kv * qs.page_size)
                                    : ringed(a) ? (size_t) (ring_pages_ * qs.n_head_kv * qs.page_size)
                                    : usm_grow_here ? (size_t) (kv_usm_pages_ * qs.n_head_kv * qs.page_size) : cells;
            const bool ok = alloc_kv(p, vram_cells, vmm_here);
            k_pool_[a] = p.k_pool;
            v_pool_[a] = p.v_pool;
            k_scale_[a] = p.k_scale;
            v_scale_[a] = p.v_scale;
            k_q_[a] = p.k_q;
            v_q_[a] = p.v_q;
            k_q4_[a] = p.k_q4;
            v_q4_[a] = p.v_q4;
            k_tc_[a] = p.k_tc;
            v_tc_[a] = p.v_tc;
            tc_ring_[a] = p.tc_ring;
            k_i4r_[a] = p.k_i4r;
            v_i4r_[a] = p.v_i4r;
            k_sink_[a] = p.k_sink;
            v_sink_[a] = p.v_sink;
            if (ok && kv_streamed(a) && !alloc_kv_host(a, err)) return false;
            if (!ok) {
                err = "plain model: no VRAM for the K/V cache (" + std::to_string(opt_.max_cells) + " cells)";
                if (kv_room_known) {   // #5715: the context that would fit, from this engine's own K/V figure
                    const auto fit = strata::core::context_that_fits(opt_.max_cells, kv_room_b, kv_bytes_at);
                    char msg[512];
                    if (fit.cells > 0)
                        std::snprintf(msg, sizeof msg,
                                      "plain model: a context of %lld tokens does not fit on this graphics card: its K/V "
                                      "cache needs %.2f GiB and only %.2f GiB is free; a context of %lld tokens fits here",
                                      (long long) opt_.max_cells, (double) fit.need / 1073741824.0,
                                      (double) fit.room / 1073741824.0, (long long) fit.cells);
                    else
                        std::snprintf(msg, sizeof msg,
                                      "plain model: a context of %lld tokens does not fit on this graphics card: its K/V "
                                      "cache needs %.2f GiB and only %.2f GiB is free (not even 1024 tokens fit here)",
                                      (long long) opt_.max_cells, (double) fit.need / 1073741824.0,
                                      (double) fit.room / 1073741824.0);
                    err = msg;
                }
                return false;
            }
        }
        std::vector<int32_t> table((size_t) n_pages_);
        for (int64_t i = 0; i < n_pages_; ++i) table[(size_t) i] = (int32_t) i;
        if (!strata::gpu::alloc_device(&page_table_, table.size() * 4) ||
            !strata::gpu::copy(page_table_, table.data(), table.size() * 4)) {
            err = "plain model: the page table";
            return false;
        }
        allocs_.push_back(page_table_);
        if (ring_pages_ > 0) {   // logical page p in the ring's page p % ring_pages_
            for (int64_t i = 0; i < n_pages_; ++i) table[(size_t) i] = (int32_t) (i % ring_pages_);
            if (!strata::gpu::alloc_device(&swa_table_, table.size() * 4) ||
                !strata::gpu::copy(swa_table_, table.data(), table.size() * 4)) {
                err = "plain model: the sliding-window layers' page table";
                return false;
            }
            allocs_.push_back(swa_table_);
        }
        if (kv_stream_slots_ > 0) {   // the streamed layers' ring: logical page p in page p % kv_stream_slots_
            for (int64_t i = 0; i < n_pages_; ++i) table[(size_t) i] = (int32_t) (i % kv_stream_slots_);
            if (!strata::gpu::alloc_device(&kv_stream_table_, table.size() * 4) ||
                !strata::gpu::copy(kv_stream_table_, table.data(), table.size() * 4)) {
                err = "plain model: the streamed layers' page table";
                return false;
            }
            allocs_.push_back(kv_stream_table_);
        }
        ++page_table_epoch_;
        if (kv_elastic_tier_ == 1 || kv_elastic_tier_ == 2) {
            kv_cells_ = 0;
            if (!kv_map(std::min<int64_t>(opt_.max_cells, init_cells), err)) return false;
        } else if (kv_elastic_tier_ == 3) {
            kv_cells_ = std::min<int64_t>(opt_.max_cells, kv_usm_pages_ * qs.page_size);
        }
    }
    if (opt_.batch_slots > 0 && !opt_.vision && !opt_.encoder && !alloc_batch_slots(err)) return false;
    // --vision: every cell's rotary position from the table (kernels/mrope.hpp), the identity until a request with
    // pictures writes it; set before any graph is recorded, which reads the pointer
    if (opt_.vision) {
        std::vector<int32_t> pos3((size_t) opt_.max_cells * 3);
        for (int64_t c = 0; c < opt_.max_cells; ++c)
            for (int i = 0; i < 3; ++i) pos3[(size_t) (c * 3 + i)] = (int32_t) c;
        if (!strata::gpu::alloc_device(&mrope_, pos3.size() * 4) ||
            !strata::gpu::copy(mrope_, pos3.data(), pos3.size() * 4)) {
            err = "plain model: the rotary positions' table";
            return false;
        }
        allocs_.push_back(mrope_);
        // for the file's rotation and sections (Qwen3.5's 64 and 11/11/10, Qwen3-VL's 128 and 24/20/20)
        const auto& sec = s.rope_sections;
        k::mrope_table_set(mrope_, (int) s.rope_dims, sec.size() >= 3 ? (int) sec[1] : 11,
                           sec.size() >= 3 ? (int) sec[2] : 11);
    }

    // the window's buffers
    const uint64_t T = (uint64_t) opt_.max_t, NH = (uint64_t) s.n_head, HD = (uint64_t) s.key_length;
    const uint64_t NKV = (uint64_t) qs.n_head_kv, HV = (uint64_t) s.ssm_dt_rank, ZV = (uint64_t) s.ssm_d_inner;
    const uint64_t K = (uint64_t) s.n_expert_used,
                   FS = (uint64_t) (dense_ ? s.n_ff : std::max<int64_t>(s.n_ff_shexp, s.n_dense_lead > 0 ? s.n_ff : 0));
    const bool loop = s.arch == ModelArch::SenseNovaLoop;
    hand_w_ = loop ? 2 * s.n_embd : s.n_embd;
    if (!mapped(T * N * 4, (void**) &h_emb_, (void**) &m_emb_) ||
        !mapped(T * k::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) ||
        !mapped(T * (NH + NKV) * 4, (void**) &h_pos_, (void**) &m_pos_) ||
        !mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) || !mapped(16, (void**) &h_prob_, (void**) &m_prob_) ||
        (!first() && !mapped(T * (uint64_t) hand_w_ * 4, (void**) &h_in_, (void**) &m_in_)) ||
        (!last() && !mapped(T * (uint64_t) hand_w_ * 4, (void**) &h_hand_, (void**) &m_hand_))) {
        err = "plain model: mapped staging allocation failed";
        return false;
    }
    attn_scratch_floats_ = (int64_t) k::qsa_decode_attn_scratch_floats(
        sparse_qsa_ ? std::max<int64_t>(opt_.max_cells, 2052) : opt_.max_cells, qs);
    const uint64_t max_in = std::max<uint64_t>({N, ZV, NH * HD, FS, has_mtp_ ? 2 * N : 0});
    xq_max_in_ = static_cast<int>(max_in);
    dyn_scratch_ = dynamic_mmvq_scratch_on();
    auto dev = [&](auto** p, uint64_t bytes) {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) std::max<uint64_t>(bytes, 256))) return false;
        allocs_.push_back(d);
        *p = (std::remove_reference_t<decltype(*p)>) d;
        return true;
    };
    if (!dev(&step_, T * k::kStepCount * 4) || !dev(&pos_, T * (NH + NKV) * 4) || !dev(&x_, T * N * 4) ||
        !dev(&hn_, T * N * 4) || !dev(&mix_, T * N * 4) ||
        (!dyn_scratch_ && !dev(&xq_, k::native_q8_1_bytes((int) max_in, (int) T))) ||
        (hdmd_block_ > 0 && !dev(&hdmd_buf_, T * max_in * 4)) ||
        (nemotron_ && !dev(&m2_proj_, T * (uint64_t) mamba2_params().proj_dim() * 4)) ||
        !dev(&qkv_, T * (uint64_t) C * 4) || !dev(&hc_, T * (uint64_t) C * 4) || !dev(&z_, T * ZV * 4) ||
        !dev(&beta_, T * HV * 4) || !dev(&gate_, T * HV * 4) || !dev(&y_, T * ZV * 4) || !dev(&counts_, (T + 1) * 4) ||
        !dev(&qfull_, T * std::max(NH * 2 * HD, 2 * N) * 4) ||
        !dev(&qcur_, T * NH * HD * 4) || !dev(&kraw_, T * NKV * HD * 4) || !dev(&kcur_, T * NKV * HD * 4) ||
        !dev(&vcur_, T * NKV * HD * 4) || !dev(&attn_, T * NH * HD * 4) || !dev(&attn32_, T * NH * HD * 4) ||
        !dev(&attn_scratch_, T * (uint64_t) attn_scratch_floats_ * 4) || !dev(&rlog_, T * E * 4) ||
        !dev(&ids_, T * K * 4) || !dev(&w_, T * K * 4) || !dev(&shared_, T * N * 4) || !dev(&sh_g_, (T + 4) * 4) ||
        !dev(&sh_gate_, T * std::max<uint64_t>(FS * 2, (uint64_t) C + ZV) * 4) || !dev(&sh_up_, T * FS * 4) ||
        !dev(&moe_out_, T * N * 4) ||
        !dev(&logits_, T * (uint64_t) n_vocab_ * 4) || (has_mtp_ && !dev(&mtp_h_, T * N * 4))) {
        err = "plain model: no VRAM for the window's buffers";
        return false;
    }
    if (sparse_qsa_ && (!dev(&qsa_raw_, T * 128 * 4) || !dev(&qsa_query_, T * 512 * 4) ||
        !dev(&qsa_scores_, T * (uint64_t) (opt_.max_cells / 4 + 1) * 4) || !dev(&qsa_ids_, T * 2052 * 4))) {
        err = "plain model: no VRAM for the QSA window buffers"; return false;
    }
    if (loop && (!dev(&g_hs_, T * 2 * N * 4) || !dev(&g_mixes_, T * 8 * 4) ||
                 !dev(&g_post_, T * 2 * 4) || !dev(&g_comb_, T * 4 * 4) || !dev(&g_y_, T * N * 4))) {
        err = "plain model: no VRAM for the loop's mHC buffers"; return false;
    }
    if (loop_ad_.active &&
        (!dev(&loop_ad_.anchor, T * N * 4) || !dev(&loop_ad_.m0, T * N * 4) || !dev(&loop_ad_.m_prev, T * N * 4) ||
         !dev(&loop_ad_.m_penult, T * N * 4) || !dev(&loop_ad_.rank_buf, T * (uint64_t) loop_ad_.max_rank * 4))) {
        err = "plain model: no VRAM for the looped adapter window buffers"; return false;
    }
    std::vector<int32_t> counts((size_t) T + 1);
    for (size_t i = 0; i < counts.size(); ++i) counts[i] = (int32_t) i;
    if (!strata::gpu::copy(counts_, counts.data(), counts.size() * 4)) { err = "plain model: the uploads failed"; return false; }
    if (!strata::gpu::stream_sync(cs_)) { err = "plain model: the uploads failed"; return false; }
    const int init_cap = std::max(1, std::min(opt_.max_t, 4));
    if (dyn_scratch_ && xq_max_in_ > 0) {
        const size_t need = k::native_q8_1_bytes(xq_max_in_, init_cap);
        if (!xq_dyn_.ensure(need, err)) {
            err = "plain model dynamic MMVQ scratch: " + err;
            return false;
        }
        xq_ = xq_dyn_.data();
        xq_dyn_.set_batch_cap(init_cap);
    }
    if (!(tp_degree_ > 1 && tp_rank_ > 0)) setup_int2();   // before the expert tier takes what VRAM is left
    if (!(dense_ ? open_dense(err) : open_experts(err))) return false;
    if (k::onednn_dense_ok(cs_)) k::onednn_dense_warm_wait();
    if (tp_degree_ <= 1 && dense_ && !opt_.encoder && !opt_.dry && !prefill::prefill_fp32_ref_enabled() &&
        opt_.prompt_chunk >= prefill::Gemm::kLlmW8a8Rows && opt_.max_cells >= prefill::Gemm::kLlmW8a8Rows) {
        (void) prefill::Gemm::llm_w8a8_bf16(cs_, true);
    }
    if (opt_.prompt_chunk > 0 && first() && last() && (dense_ || tier_whole_))
        dynamic_chunk_cap_ = prefill::dynamic_chunk_cap(dev_);
    init_exec_slots();
    if (dyn_scratch_ && !ensure_batch_scratch(init_cap, err)) return false;
    return true;
}

void PlainModel::init_exec_slots() {
    const size_t n = (size_t) opt_.max_t + 1;
    exec_.assign(n, nullptr);
    segs_.assign(n, {});
    sexec_.assign(n, nullptr);
    ssegs_.assign(n, {});
    mexec_.assign(n, nullptr);
    msegs_.assign(n, {});
    rexec_.assign(n, nullptr);
    mrexec_.assign(n, nullptr);
    exec_tw_.assign(n, int8_t{-1});
    rexec_tw_.assign(n, int8_t{-1});
    sexec_qsa_mode_.assign(n, int8_t{-1});
}

bool PlainModel::prompt_int8() const {
    if (!spec_.moe_has_gate) return false;
    const char* v = strata::env_get("PLAIN_MMQ");
    if (v != nullptr && std::strtol(v, nullptr, 10) == 0) return false;
    if (!prefill::mmq::chosen()) return false;
    // the products' outputs in 128s (2 n_ff and n_embd), their K in blocks of 32; gate's rows right before up's
    const int64_t N = spec_.n_embd, FF = spec_.n_ff_exp;
    if (N % 128 != 0 || (2 * FF) % 128 != 0 || FF % 32 != 0) return false;
    for (const auto& f : k::cpu::expert_layout().fmt) {
        if (!k::iq_mmq_type_ok(f.gu_type) || !k::iq_mmq_type_ok(f.d_type)) return false;
        if (k::cpu::native_mixed_gu(f) ? !k::iq_mmq_type_ok(f.up_type)   // gate and up: a product each
                                       : f.up_off != (size_t) FF * k::iq_mmq_row_bytes(f.gu_type, N))
            return false;
    }
    return true;
}

int64_t PlainModel::prompt_int8_below() const {
    // STRATA_PLAIN_MMQ=1: the int8 products at every size, untimed
    if (const char* v = strata::env_get("PLAIN_MMQ"); v != nullptr && v[0] != '\0') return INT64_MAX;
    const auto& lay = k::cpu::expert_layout();
    if (dense_ || spec_.n_expert <= 0 || !lay.native || lay.fmt.empty()) return INT64_MAX;
    if (timings_left_out(kv_stream_slots_ > 0)) return INT64_MAX;   // int8 at every size, untimed
    // as prompt_routed launches them: the experts in VRAM in one int8 launch, kGroup a launch on the FP16 path
    prefill::mmq::ExpertLaunches launches;
    launches.n_expert = spec_.n_expert;
    launches.int8_group = (int) spec_.n_expert;
    launches.f16_group = PromptBufs::kGroup;
    return prefill::mmq::int8_rows_below(lay.fmt.front(), (size_t) lay.blob_bytes(0), INT64_MAX, launches);
}

void PlainModel::dense_weight_bounds(int64_t& max_elems, int64_t& max_k) const {
    max_elems = (int64_t) mtp_eh_.n_in * mtp_eh_.n_out;
    max_k = mtp_eh_.n_in;
    auto scan = [&](const W* w) {
        if (w->n_in <= 0 || w->n_out <= 0) return;
        max_elems = std::max<int64_t>(max_elems, (int64_t) w->n_in * w->n_out);
        max_k = std::max<int64_t>(max_k, (int64_t) w->n_in);
    };
    std::vector<const Block*> all;
    all.reserve(blocks_.size() + 1);
    for (const Block& bl : blocks_) all.push_back(&bl);
    if (has_mtp_) all.push_back(&mtp_);
    for (const Block* bl : all)
        for (const W* w : {&bl->qkv, &bl->z, &bl->qkv_all, &bl->alpha, &bl->beta, &bl->beta_alpha_all,
                           &bl->ssm_in, &bl->ssm_out, &bl->q, &bl->k, &bl->v, &bl->o,
                           &bl->gu_all, &bl->sh_gate, &bl->sh_up, &bl->sh_down})
            scan(w);
    if (prompt_pack_limit_ != 0)
        for (const Block* bl : all) {
            scan(&bl->prompt_qkv);
            scan(&bl->prompt_gu);
        }
    auto scan_gblock = [&](const GBlock& g) {
        for (const W* w : {&g.hc_attn_fn, &g.hc_ffn_fn, &g.q, &g.k, &g.v, &g.f_a, &g.f_b, &g.beta, &g.g_a, &g.g_b,
                           &g.gdn_qkv, &g.gdn_z, &g.gdn_alpha, &g.gdn_beta, &g.q_a, &g.q_b, &g.kv_a, &g.attn_gate,
                           &g.idx_q_b, &g.idx_k, &g.idx_gate, &g.idx_proj_w, &g.o, &g.ffn_gate, &g.ffn_up,
                           &g.ffn_down})
            scan(w);
    };
    for (const GBlock& g : gblocks_) scan_gblock(g);
    if (glm_ && has_mtp_) scan_gblock(gmtp_);
}

void PlainModel::prompt_carve(int64_t T, PromptBufs& b, uint8_t* dev, uint8_t* host, uint64_t& dev_bytes,
                              uint64_t& host_bytes, PromptPieces* pieces, bool* pieces_overflow) const {
    const ModelSpec& s = spec_;
    const auto& lay = k::cpu::expert_layout();
    const uint64_t N = (uint64_t) s.n_embd, NH = (uint64_t) s.n_head, HD = (uint64_t) s.key_length, NKV = (uint64_t) nkv_;
    const uint64_t HV = (uint64_t) s.ssm_dt_rank, ZV = (uint64_t) s.ssm_d_inner;
    const uint64_t C = (uint64_t) (2 * s.ssm_n_group * s.ssm_d_state) + ZV, E = (uint64_t) s.n_expert;
    // FS: the shared expert's width, or qwen35's dense FFN's (its products go through the same buffers)
    const uint64_t K = (uint64_t) s.n_expert_used,
                   FS = (uint64_t) (dense_ ? s.n_ff : std::max<int64_t>(s.n_ff_shexp, s.n_dense_lead > 0 ? s.n_ff : 0));
    const uint64_t FF = (uint64_t) s.n_ff_exp;
    // the MTP layer's input rows ([embedding | trunk row], 2 N wide) go through qfull and x16
    const uint64_t U = (uint64_t) T, TK = U * K,
                   QW = std::max<uint64_t>((has_gate_ ? 2u : 1u) * NH * HD, (has_mtp_ || loop_ad_.active) ? 2 * N : 0);
    // MLA/DSA models' widest inputs: mHC streams (when g_hc_ > 1), MLA output, dense/shared FFN, KDA, LoRA ranks
    const uint64_t gw = glm_ ? std::max<uint64_t>({(uint64_t) g_hc_ * N, NH * (uint64_t) s.value_length_mla,
                                                   (uint64_t) s.n_ff, (uint64_t) s.n_ff_shexp,
                                                   NH * (uint64_t) s.kda_head_dim,
                                                   (uint64_t) s.q_lora_rank, (uint64_t) s.kv_lora_rank})
                             : 0;
    const uint64_t max_in = std::max<uint64_t>({N, ZV, glm_ ? uint64_t{0} : NH * HD, FS, FF, has_mtp_ ? 2 * N : 0, gw});
    b.T = T;
    b.gu_elems = (int64_t) ((s.moe_has_gate ? 2 : 1) * FF * N);
    b.d_elems = (int64_t) (N * FF);
    b.int8 = prompt_int8();
    b.int8_below = b.int8 ? prompt_int8_below() : INT64_MAX;
    if (b.int8_below == 0) {   // FP16 at every size
        b.int8 = false;
        b.int8_below = INT64_MAX;
    }
    // the FP16 path's straight products timed for each layer's format here (prefill::mmq::direct_rows_most, kept), not
    // in the first prompt
    if (const auto& lay = k::cpu::expert_layout(); !dense_ && lay.native && !lay.mixed())
        for (size_t l = 0; l < lay.fmt.size(); ++l)
            (void) prefill::mmq::direct_rows_most(lay.fmt[l], (size_t) lay.blob_bytes((int64_t) l));
    // Largest dense weight (C1): dynamically sized from W0-3 PrefillVramBudget (Tier 1) rather than a fixed 64 MiB cap.
    int64_t max_w_elems = 0, max_w_k = 0;
    dense_weight_bounds(max_w_elems, max_w_k);
    const int64_t min_strip_elems = std::min<int64_t>(max_w_elems, 16LL * std::max<int64_t>(max_w_k, 1));
    if (max_w_elems <= 0) {
        b.gemm_elems = 0;
    } else if (gemm_scratch_cap_elems_ > 0) {
        b.gemm_elems = std::min<int64_t>(max_w_elems, std::max<int64_t>(gemm_scratch_cap_elems_, min_strip_elems));
    } else {
        const uint64_t planned_b = PrefillVramBudget::for_device(dev_).plan_gemm_scratch_bytes(
            static_cast<uint64_t>(max_w_elems) * 2, static_cast<uint64_t>(min_strip_elems) * 2);
        b.gemm_elems = std::min<int64_t>(max_w_elems, std::max<int64_t>(static_cast<int64_t>(planned_b / 2), min_strip_elems));
    }
    uint64_t at = 0, in = 0;   // in: the bytes taken in piece pi
    size_t pi = 0;
    bool overflow = false;
    const bool sizing = pieces != nullptr && pieces->bytes.empty() && pieces->at.empty();
    const uint64_t cap = sizing ? max_alloc_bytes() : 0;
    if (sizing) pieces->bytes.clear();
    auto take = [&](auto*& ptr, uint64_t bytes) {
        using P = std::remove_reference_t<decltype(ptr)>;
        const uint64_t n = (std::max<uint64_t>(bytes, 1) + 255) & ~255ull;
        if (pieces == nullptr) {
            ptr = dev ? (P) (dev + at) : nullptr;
        } else if (sizing) {
            if (in > 0 && in + n > cap) {
                ++pi;
                in = 0;
            }
            if (pieces->bytes.size() <= pi) pieces->bytes.push_back(0);
            pieces->bytes[pi] = in + n;
            ptr = nullptr;
            in += n;
        } else {
            while (pi < pieces->bytes.size() && in + n > pieces->bytes[pi]) {
                ++pi;
                in = 0;
            }
            if (pi >= pieces->bytes.size() || in + n > pieces->bytes[pi]) {
                overflow = true;
                ptr = nullptr;
            } else {
                ptr = pi < pieces->at.size() && pieces->at[pi] != nullptr ? (P) (pieces->at[pi] + in) : nullptr;
                in += n;
            }
        }
        at += n;
    };
    take(b.x, U * N * 4); take(b.hn, U * N * 4); take(b.mix, U * N * 4); take(b.x16, U * max_in * 2);
    // For MLA/DSA models (glm_), two per-chunk ping-pong slabs g_absT / g_abs ([U][NH * KVR]) cover every
    // mutually disjoint phase scratch (GDN qkv/z/y/h/y16, MLA abs/lat/vo/iq, MoE gu/hh, dense/shared SwiGLU ffg/ffu),
    // cutting device scratch per token in half so prompt_borrow fits 2x longer chunks with half as many PCIe misses.
    const uint64_t glm_slab_w = glm_ ? NH * (uint64_t) s.kv_lora_rank : 0;
    const bool glm_alias_gdn = glm_ && s.kda_head_dim == 0 && C > 0 && (C + 2 * ZV) <= glm_slab_w &&
                               (C * 4 + ZV * 2) <= glm_slab_w * 4;
    const bool glm_alias_moe = glm_ && !dense_ && (K * 2 * FF) <= glm_slab_w && (K * FF) <= glm_slab_w;
    if (glm_) {
        take(b.g_absT, U * glm_slab_w * 4);
        take(b.g_abs, U * glm_slab_w * 4);
    }
    if (glm_alias_gdn) {
        b.qkv = b.g_absT;
        b.z = b.g_absT != nullptr ? b.g_absT + U * C : nullptr;
        b.y = b.g_absT != nullptr ? b.g_absT + U * (C + ZV) : nullptr;
        b.h = b.g_abs;
        b.y16 = b.g_abs != nullptr ? reinterpret_cast<uint16_t*>(b.g_abs + U * C) : nullptr;
    } else {
        take(b.qkv, nemotron_ ? 0 : U * C * 4); take(b.z, nemotron_ ? 0 : U * ZV * 4);
        take(b.h, U * C * 4); take(b.y, U * ZV * 4); take(b.y16, U * ZV * 2);
        if (nemotron_) {
            const k::Mamba2Params mp = mamba2_params();
            take(b.m2_proj, U * (uint64_t) mp.proj_dim() * 4);
            take(b.m2_ssd, k::mamba2_ssd_scratch_bytes(mp));
        }
    }
    take(b.ab, nemotron_ ? 0 : U * 2 * HV * 4); take(b.gate, nemotron_ ? 0 : U * HV * 4);
    take(b.beta, nemotron_ ? 0 : U * HV * 4);
    if (!glm_) {
        take(b.qfull, U * QW * 4); take(b.qcur, U * NH * HD * 4); take(b.kraw, U * NKV * HD * 4);
        take(b.kcur, U * NKV * HD * 4); take(b.vcur, U * NKV * HD * 4); take(b.attn, U * NH * HD * 4);
        take(b.attn32, U * NH * HD * 4);
    }
    take(b.steps, U * k::kStepCount * 4);
    if (!glm_) { take(b.pos_q, U * NH * 4); take(b.pos_k, U * NKV * 4); }
    if (sparse_qsa_) {
        const uint64_t qsa_row_bytes = ((uint64_t) (opt_.max_cells / 4 + 1) + 2052) * 4;
        const uint64_t qsa_cap_bytes = (tight_vram_ ? 32ull : 64ull) << 20;
        const uint64_t raw_rows = std::clamp<uint64_t>(qsa_cap_bytes / std::max<uint64_t>(qsa_row_bytes, 1), 64, 1024);
        const uint64_t rows = std::min<uint64_t>(U, std::max<uint64_t>(4, (raw_rows / 4) * 4));
        b.qsa_rows = (int64_t) rows;
        take(b.qsa_raw, U * 128 * 4); take(b.qsa_query, U * 512 * 4);
        take(b.qsa_scores, rows * (uint64_t) (opt_.max_cells / 4 + 1) * 4);
        take(b.qsa_ids, rows * 2052 * 4);
    }
    if (loop_ad_.active) {
        take(b.loop_anchor, U * N * 4);
        take(b.loop_m0, U * N * 4);
        take(b.loop_m_prev, U * N * 4);
        take(b.loop_m_penult, U * N * 4);
        take(b.loop_rank, U * (uint64_t) loop_ad_.max_rank * 4);
    }
    take(b.rlog, U * E * 4); take(b.ids, TK * 4); take(b.w, TK * 4); take(b.shared, U * N * 4);
    if (!glm_) {
        take(b.sh_g, (U + 4) * 4);
        if (rad_ != nullptr) {
            take(b.sh_gate, U * std::max<uint64_t>(FS * 2, C + ZV) * 4);
            b.sh_up = b.sh_gate != nullptr ? b.sh_gate + U * FS : nullptr;
            take(b.iqr_xq, U * max_in);
            take(b.iqr_xs, U * (max_in / 128) * 4);
        } else if (prompt_pack_limit_ != 0 && U * 2 * FS * 4 <= prompt_pack_limit_) {
            // During attention this slab holds [Q|K|V], then [gate|up] or the two old planes during FFN.
            // Each plane was already a multiple of 256 bytes. Preserve the total arena charge.
            take(b.sh_gate, U * 2 * FS * 4);
            b.sh_up = b.sh_gate != nullptr ? b.sh_gate + U * FS : nullptr;
        } else {
            take(b.sh_gate, U * FS * 4);
            take(b.sh_up, U * FS * 4);
        }
    }
    // the FP16 path's: the routed rows and the SwiGLU in FP16, kGroup experts' FP16 weights, the down product's rows
    // in grouped order (the int8 one writes them in routing order, straight into parts); beside the int8 products'
    // where a chunk of T tokens reaches int8_below rows an expert spread over every expert.  They are 0.9 GB at 8192
    // tokens of Qwen3.6-35B-A3B, and taken where a layer could not reach it they halved the chunk the tier lends (the
    // RTX 4070, 32K: 16384 -> 8192 tokens, its missed experts read 1.4 times as often, 2622 -> 1963 tok/s).  Only
    // where every expert has its slot (tier_whole_): elsewhere a layer's routed experts are seldom all in VRAM, which
    // the FP16 path needs (prompt_routed), and the buffers the prompt borrows from the tier left more of them out
    // (Ornith-1.5-35B-A3B GSQ-RCO 3bit on the RTX 4070, 197 slots a layer, a 32K prompt: 23,714 experts read from RAM
    // with the int8 products' buffers alone, 27,187 with these, 2,934 -> 2,824 tok/s, 2026-11-12)
    b.f16 = !b.int8 ||
            (tier_whole_ && b.int8_below != INT64_MAX && (int64_t) TK >= b.int8_below * (int64_t) E);
    const uint64_t f16 = b.f16 ? 1 : 0;
    bool any_tail = false;
    for (const auto& f : lay.fmt) any_tail = any_tail || f.tail_off != 0;
    const uint64_t dm_need = (b.f16 || any_tail) ? 1 : 0;
    take(b.xs16, f16 * TK * N * 2);
    if (glm_alias_moe) {
        b.gu = b.g_absT;
        b.hh = b.g_abs;
    } else if (rad_ != nullptr && dense_ && loop_ad_.active) {
        take(b.gu, U * FS * 4); take(b.hh, 0);
    } else {
        take(b.gu, TK * (s.moe_has_gate ? 2 : 1) * FF * 4); take(b.hh, TK * FF * 4);
    }
    take(b.h16, f16 * TK * FF * 2);
    take(b.dm, dm_need * TK * N * 4); take(b.parts, TK * N * 4); take(b.moe_out, U * N * 4);
    take(b.src, TK * 4); take(b.slot, TK * 4); take(b.bounds, (E + 1) * 4); take(b.entry, TK * 4);
    take(b.dq_gu, f16 * (uint64_t) PromptBufs::kGroup * (uint64_t) b.gu_elems * 2);
    take(b.dq_d, f16 * (uint64_t) PromptBufs::kGroup * (uint64_t) b.d_elems * 2);
    take(b.stage, 2 * (uint64_t) PromptBufs::kGroup * lay.max_blob);   // two halves: one copied while one is read
    // the int8 activations: values, then a scale and a sum per 32 (iq_mmq_act_bytes); twice as many where a product
    // reads them with every block repeated (Q2_K, iq_mmq_type_dup), and a second copy of the routed rows for a layer
    // whose gate and up differ in that
    bool dup = false, dup_mixed = false;
    for (const auto& f : lay.fmt) {
        const int up = f.up_type >= 0 ? f.up_type : f.gu_type;
        dup = dup || k::iq_mmq_type_dup(f.gu_type) || k::iq_mmq_type_dup(up) || k::iq_mmq_type_dup(f.d_type);
        dup_mixed = dup_mixed || k::iq_mmq_type_dup(f.gu_type) != k::iq_mmq_type_dup(up);
    }
    for (const Block& bl : blocks_)
        for (const W* w : {&bl.qkv, &bl.z, &bl.ssm_out, &bl.q, &bl.k, &bl.v, &bl.o})
            dup = dup || k::iq_mmq_type_dup(w->type);
    if (has_mtp_)
        for (const W* w : {&mtp_.qkv, &mtp_.z, &mtp_.ssm_out, &mtp_.q, &mtp_.k, &mtp_.v, &mtp_.o})
            dup = dup || k::iq_mmq_type_dup(w->type);
    auto scan_dup = [&](const GBlock& g) {
        for (const W* w : {&g.q, &g.k, &g.v, &g.gdn_qkv, &g.gdn_z, &g.o, &g.q_a, &g.q_b, &g.kv_a, &g.k_b, &g.v_b,
                           &g.attn_gate, &g.idx_q_b, &g.idx_k, &g.idx_proj_w, &g.ffn_gate, &g.ffn_up, &g.ffn_down})
            dup = dup || k::iq_mmq_type_dup(w->type);
    };
    for (const GBlock& g : gblocks_) scan_dup(g);
    if (glm_ && has_mtp_) scan_dup(gmtp_);
    dup = dup || (has_mtp_ && k::iq_mmq_type_dup(mtp_eh_.type));
    const uint64_t rep = dup ? 2 : 1;
    const uint64_t xq_cols = rep * std::max<uint64_t>(TK * N, U * max_in);   // the routed rows', or a dense input's
    take(b.xq, xq_cols + 2 * (xq_cols / 32) * 4); take(b.hq, rep * (TK * FF + 2 * TK * (FF / 32) * 4));
    take(b.xq2, dup_mixed && b.int8 ? rep * (TK * N + 2 * TK * (N / 32) * 4) : 0);
    if (!(dup_mixed && b.int8) && (dev != nullptr || (pieces != nullptr && !sizing))) b.xq2 = nullptr;
    take(b.identity, std::max(TK, U) * 4);   // a dense product's T rows too (a dense model routes none)
    take(b.wtab, E * sizeof(void*)); take(b.rbounds, (2 * E + 2) * 4); take(b.dense_bounds, 2 * sizeof(int32_t));
    // the CPU's share of the missed experts (plain_prompt.cpp): at most a window's tokens an expert, so 8 E rows
    b.cpu_cap = std::min<int64_t>((int64_t) TK, (int64_t) k::cpu::MAXT * (int64_t) E);
    take(b.cpu, (uint64_t) b.cpu_cap * N * 4); take(b.cpu_row, (uint64_t) b.cpu_cap * 4);
    take(b.gemm_scratch, (uint64_t) b.gemm_elems * 2);
    if (kv_stream_slots_ > 0) {   // --kv-resident: one attention layer's whole K/V, staged from the host copy per
        const auto qs = attn_shapes();   // layer and chunk (the identity layout, page_table_ its table)
        const uint64_t pairs = (uint64_t) n_pages_ * NKV * (uint64_t) qs.page_size;
        const uint64_t codes = pairs * HD, scales = pairs * (HD / k::KV_Q8_GROUP) * 2,
                       q4 = pairs * (uint64_t) k::kv_q4_bytes_per_head((int) HD);
        if (opt_.kv_i4r != 0) {
            const uint64_t i4k = pairs * (uint64_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, false);
            const uint64_t i4v = pairs * (uint64_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, true);
            take(b.kv_stage.k_i4r, i4k); take(b.kv_stage.v_i4r, i4v);
            b.kv_stage.i4r_bits = opt_.kv_i4r;
        } else if (opt_.kv_q4 == 1) { take(b.kv_stage.k_q4, q4); take(b.kv_stage.v_q4, q4); }
        else if (opt_.kv_q4 == 2) {
            take(b.kv_stage.k_q, codes); take(b.kv_stage.k_scale, scales); take(b.kv_stage.v_q4, q4);
        } else if (opt_.kv_int8) {
            take(b.kv_stage.k_q, codes); take(b.kv_stage.v_q, codes);
            take(b.kv_stage.k_scale, scales); take(b.kv_stage.v_scale, scales);
        } else { take(b.kv_stage.k_pool, codes * 2); take(b.kv_stage.v_pool, codes * 2); }
    }
    if (s.arch == ModelArch::SenseNovaLoop) {
        take(b.g_hs, U * 2 * N * 4); take(b.g_mixes, U * 8 * 4); take(b.g_post, U * 2 * 4);
        take(b.g_comb, U * 4 * 4); take(b.g_y, U * N * 4);
    }
    if (glm_) {   // plain_prompt_glm5.cpp
        const uint64_t HC = (uint64_t) g_hc_, MIX = HC > 1 ? (2 + HC) * HC : 0;
        const uint64_t S = (uint64_t) s.kda_head_dim, GC = NH * S;
        const uint64_t QLR = (uint64_t) s.q_lora_rank, KVR = (uint64_t) s.kv_lora_rank;
        const uint64_t QK = (uint64_t) s.key_length_mla, VD = (uint64_t) s.value_length_mla;
        const uint64_t IH = (uint64_t) s.idx_n_head, ID = (uint64_t) s.idx_key_length;
        const uint64_t FW = (uint64_t) std::max<int64_t>(s.n_ff, s.n_ff_shexp);
        const uint64_t blocks = s.idx_kpool > 0 ? (uint64_t) (opt_.max_cells / s.idx_kpool + 1) : 0;
        const uint64_t score_rows = s.idx_kpool == 1 ? std::min<uint64_t>(U, 64) : U;
        b.g_score_rows = (int64_t) score_rows;
        uint64_t cap = 0;
        if (s.idx_top_k > 0 && s.idx_kpool > 0) {
            k::QsaShapes qs;
            qs.idx_block = s.idx_kpool;
            qs.idx_top_k = s.idx_top_k;
            cap = (uint64_t) k::qsa_selection_width(k::kTopkMaxCells, qs);
        }
        if (HC > 1) {
            take(b.g_hs, U * HC * N * 4); take(b.g_mixes, U * MIX * 4); take(b.g_post, U * HC * 4);
            take(b.g_comb, U * HC * HC * 4); take(b.g_y, U * N * 4);
        }
        take(b.g_steps, U * k::kStepCount * 4);
        if (S > 0) {
            for (float** p : {&b.g_q, &b.g_k, &b.g_v, &b.g_qc, &b.g_kc, &b.g_vc, &b.g_f, &b.g_gate, &b.g_g2, &b.g_o, &b.g_oy})
                take(*p, U * GC * 4);
            take(b.g_fa, U * S * 4); take(b.g_ga, U * S * 4); take(b.g_beta, U * NH * 4);
        }
        take(b.g_qa, U * QLR * 4); take(b.g_qr, U * QLR * 4); take(b.g_qb, U * NH * QK * 4);
        take(b.g_qbT, U * std::max<uint64_t>(NH * QK, has_mtp_ ? 2 * N : 0) * 4);
        b.g_lat = b.g_absT;
        b.g_latT = b.g_abs;
        take(b.g_kv, U * KVR * 4);
        if (VD <= KVR) {
            b.g_voT = b.g_absT;
            b.g_vo = b.g_abs;
        } else {
            take(b.g_voT, U * NH * VD * 4);
            take(b.g_vo, U * NH * VD * 4);
        }
        if (g_qk_rope_ > 0) {
            take(b.g_qpe, U * NH * (uint64_t) g_qk_rope_ * 4);
            take(b.g_kpe, U * (uint64_t) g_qk_rope_ * 4);
            take(b.g_kvraw, U * (uint64_t) g_lat_w_ * 4);
        }
        if (g_gated_attn_) take(b.g_agate, U * NH * VD * 4);
        if (s.norm_gate_rank > 0) {
            take(b.g_gn_h, U * (uint64_t) s.norm_gate_rank * 4);
            take(b.g_gn_g, U * std::max<uint64_t>({N, QLR, KVR}) * 4);
        }
        if (s.idx_top_k > 0) {
            if (IH * ID <= glm_slab_w) b.g_iq = b.g_absT;
            else take(b.g_iq, U * IH * ID * 4);
            take(b.g_ik, U * ID * 4);
            if (s.idx_kpool > 1) take(b.g_ig, U * ID * 4);
            take(b.g_iw, U * IH * 4);
            take(b.g_scores, score_rows * blocks * 4); take(b.g_ids, U * cap * 4);
        }
        if (FW <= glm_slab_w) {
            b.g_ffg = b.g_absT;
            b.g_ffu = b.g_abs;
        } else {
            take(b.g_ffg, U * FW * 4); take(b.g_ffu, U * FW * 4);
        }
    }
    dev_bytes = at;
    at = 0;
    auto hold = [&](auto*& ptr, uint64_t bytes) {
        ptr = host ? (std::remove_reference_t<decltype(ptr)>) (host + at) : nullptr;
        at += (std::max<uint64_t>(bytes, 1) + 255) & ~255ull;
    };
    hold(b.emb, U * N * 4); hold(b.h_embed_ids, U * sizeof(int32_t));
    hold(b.h_ids, TK * 4); hold(b.h_src, TK * 4); hold(b.h_slot, TK * 4); hold(b.h_bounds, (E + 1) * 4);
    hold(b.h_entry, TK * 4);
    hold(b.h_wtab, E * sizeof(void*)); hold(b.h_rbounds, (2 * E + 2) * 4);
    hold(b.h_hn, U * N * 4); hold(b.h_cpu, (uint64_t) b.cpu_cap * N * 4); hold(b.h_cpu_row, (uint64_t) b.cpu_cap * 4);
    hold(b.h_nact, U * k::cpu::kNativeActBytes); hold(b.h_dense_bounds, 2 * sizeof(int32_t));
    hold(b.h_stage, 2 * (uint64_t) PromptBufs::kGroup * lay.max_blob);
    host_bytes = at;
    if (pieces_overflow != nullptr) *pieces_overflow = overflow;
}

bool PlainModel::prompt_carve_pieces_fit(int64_t T, const PromptPieces& pieces) const {
    if (pieces.bytes.empty()) return false;
    PromptBufs probe = pb_;
    PromptPieces copy = pieces;
    copy.at.clear();
    uint64_t db = 0, hb = 0;
    bool overflow = false;
    prompt_carve(T, probe, nullptr, nullptr, db, hb, &copy, &overflow);
    return !overflow;
}

bool PlainModel::plan_tier_borrow(int64_t T, int64_t& out_first, PromptPieces* out_pieces) const {
    const int64_t n = cache_.slots();
    if (n < 2 || cache_.slot_offsets() == nullptr) return false;
    const int64_t lowest = lend_lowest(n);
    if (lowest >= n) return false;
    PromptBufs probe = pb_;
    uint64_t db = 0, hb = 0;
    prompt_carve(T, probe, nullptr, nullptr, db, hb);
    const int64_t total_end = cache_.bytes_of(n);
    if ((uint64_t) std::max<int64_t>(0, total_end - cache_.bytes_of(lowest)) < db) return false;
    int64_t first = n;
    while (first > lowest && (uint64_t) (total_end - cache_.bytes_of(first)) < db) --first;
    if (!cache_.usm_elastic()) {
        if ((uint64_t) (total_end - cache_.bytes_of(first)) < db) return false;
        out_first = first;
        if (out_pieces != nullptr) *out_pieces = PromptPieces{};
        return true;
    }
    std::vector<std::pair<uint8_t*, uint64_t>> spans;
    for (;;) {
        cache_.collect_usm_borrow_pieces(first, spans);
        PromptPieces pp;
        pp.bytes.reserve(spans.size());
        pp.at.reserve(spans.size());
        for (const auto& [ptr, bytes] : spans) {
            pp.at.push_back(ptr);
            pp.bytes.push_back(bytes);
        }
        if (prompt_carve_pieces_fit(T, pp)) {
            out_first = first;
            if (out_pieces != nullptr) *out_pieces = std::move(pp);
            return true;
        }
        if (first <= lowest) return false;
        // Step down across the partial leading span to expose the preceding full USM piece.
        const uint64_t lead_b = spans.empty() ? 0 : spans.front().second;
        int64_t next_first = first - 1;
        if (lead_b > 0) {
            const int64_t target_off = cache_.bytes_of(first) - 1;
            while (next_first > lowest && cache_.bytes_of(next_first) > target_off) --next_first;
        }
        first = std::max<int64_t>(lowest, next_first);
        if (first == lowest) {
            cache_.collect_usm_borrow_pieces(first, spans);
            PromptPieces pp2;
            for (const auto& [ptr, bytes] : spans) {
                pp2.at.push_back(ptr);
                pp2.bytes.push_back(bytes);
            }
            if (prompt_carve_pieces_fit(T, pp2)) {
                out_first = first;
                if (out_pieces != nullptr) *out_pieces = std::move(pp2);
                return true;
            }
            return false;
        }
    }
}

bool PlainModel::alloc_prompt_dev(int64_t T, uint64_t room) {
    PromptPieces p;
    uint64_t db = 0, hb = 0;
    PromptBufs sized = pb_;
    prompt_carve(T, sized, nullptr, nullptr, db, hb, &p);
    if (db > room) return false;
    for (const uint64_t n : p.bytes) {
        void* d = nullptr;
        if (n > max_alloc_bytes() || !strata::gpu::alloc_device(&d, (size_t) n)) {
            for (uint8_t* q : p.at) strata::gpu::free(q);
            return false;
        }
        p.at.push_back(static_cast<uint8_t*>(d));
    }
    prompt_dev_ = std::move(p);
    prompt_dev_T_ = T;
    return true;
}

bool PlainModel::encoder_buffers(int64_t T, std::string& err) {
    if (!prompt_dev_.at.empty() && prompt_dev_T_ >= T && enc_host_T_ >= T) return true;
    encoder_release();
    if (enc_host_T_ < T) {   // the pinned staging for the longer chunk too
        uint64_t db = 0, hb = 0;
        prompt_carve(T, pb_, nullptr, nullptr, db, hb);
        void* h = nullptr;
        if (!strata::gpu::alloc_host(&h, hb)) {
            err = "plain model: no pinned memory for the encoder's " + std::to_string(T) + " tokens";
            return false;
        }
        strata::gpu::free(prompt_host_);
        prompt_host_ = h;
        enc_host_T_ = T;
    }
    if (!alloc_prompt_dev(T, UINT64_MAX)) {
        err = "plain model: no VRAM for the encoder's buffers of " + std::to_string(T) + " tokens (" +
              std::to_string(encoder_buffer_bytes(T) >> 20) + " MiB)";
        return false;
    }
    uint64_t db = 0, hb = 0;
    prompt_carve(T, pb_, nullptr, (uint8_t*) prompt_host_, db, hb);
    opt_.prompt_chunk = T;
    return true;
}

void PlainModel::encoder_release() {
    if (!opt_.encoder || prompt_dev_.at.empty()) return;
    strata::gpu::stream_sync(cs_);
    for (uint8_t* p : prompt_dev_.at) strata::gpu::free(p);
    prompt_dev_ = PromptPieces();
    prompt_dev_T_ = 0;
}

uint64_t PlainModel::encoder_buffer_bytes(int64_t T) {
    PromptPieces p;
    PromptBufs sized = pb_;
    uint64_t db = 0, hb = 0;
    prompt_carve(T, sized, nullptr, nullptr, db, hb, &p);
    return db;
}

bool PlainModel::open_experts(std::string& err) {
    const ModelSpec& s = spec_;
    const bool mtp_moe = model_mtp_ && !mtp_dense_;
    n_moe_ = s.n_moe_layers() + (mtp_moe ? 1 : 0);
    const int64_t L = n_moe_, E = s.n_expert;
    // this stage's MoE layers: its blocks', then the MTP layer's (the tiers' last MoE layer)
    moe_local_.clear();
    for (int64_t l = lb_; l < le_; ++l)
        if (s.layer_routes(l)) moe_local_.push_back(s.moe_index(l));
    moe_trunk_ = (int64_t) moe_local_.size();
    if (has_mtp_ && !mtp_dense_) moe_local_.push_back(L - 1);
    const int64_t LS = (int64_t) moe_local_.size();
    level_zero_ = Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero;
    if (root_ == this) {
        if (st_dir_ != nullptr) {
            if (!build_safetensors_expert_layout(s, err)) return false;
        } else {
            std::vector<int64_t> blocks;
            for (int64_t l = 0; l < s.n_layer; ++l)
                if (s.layer_routes(l)) blocks.push_back(l);
            if (mtp_moe) blocks.push_back(s.n_layer);   // the MTP layer's experts: the tiers' last MoE layer
            if (!expert_layout_from_gguf(opt_.gguf, blocks, E, s.n_embd, s.n_ff_exp, err)) return false;
        }
        if (s.moe_act != 0) {
            auto lay_copy = k::cpu::expert_layout();
            for (auto& f : lay_copy.fmt) f.act = s.moe_act;
            k::cpu::expert_layout_set(lay_copy);
        }
    }
    const auto& lay = k::cpu::expert_layout();
    if (const std::vector<std::string> bad = native_layer_problems(true); !bad.empty()) {
        err = "plain model: " + bad.front();
        return false;
    }
    // the RAM tier: every expert loaded into pinned RAM when the host has the room (the GPU reads them over PCIe and
    // the pool from RAM), else the GGUF read in place through the page cache.  The room is the resident copy's (#11,
    // resident_pin_fits): the pinned experts and 8 GiB beside them
    // On Level Zero the device's own allocations also need RAM beside the pinned experts: on the B70 (xe, 32 GiB) with
    // 100 GiB of host memory registered and 14 GiB left, 2 GiB device allocations were refused or the device was lost;
    // with 85 GiB and 29 GiB left, 24 GiB of them ran (2026-10-19).  So the room there counts the VRAM as well (every
    // Level Zero GPU's, with a layer split).  The root opens the tier; the later stages read from it.
    if (root_ == this) {
        const bool stream_req = (opt_.stream_experts || strata::env_auto("STREAM_EXPERTS") == 1) &&
                                !opt_.mmap_experts && opt_.resident_gib == 0;
        in_ram_ = !opt_.mmap_experts && !stream_req && opt_.resident_gib == 0;
        // a shared arena an engine before this one filled (the server's, across an image job's unload) is in RAM
        // already, and counted as used: its RAM is not asked for again
        if (in_ram_ && !(!opt_.shared_arena.empty() && PinnedArena::shared_filled(opt_.shared_arena))) {
            detail::HostMemory hm;
            const uint64_t need = lay.total + lay.max_blob;
            uint64_t beside = 8ull << 30;
            const int n_dev = opt_.split_at.empty() ? 1 : (int) opt_.split_at.size() + 1;
            for (int d = 0; d < n_dev; ++d) {
                const OnDevice on(opt_.split_at.empty() ? -1 : split_devs_[(size_t) d]);
                size_t f = 0, t = 0;
                if (Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero &&
                    strata::gpu::mem_info(&f, &t))
                    beside += (uint64_t) t;
            }
            beside = detail::ram_headroom(beside);   // the RAM the user asked to leave free (--ram-reserve-mib)
            std::string why;
            const uint64_t cma = strata::platform::cma_free_bytes();   // not for pinned pages (upstream #3698)
            if (detail::host_available_memory(hm) &&
                !detail::resident_pin_fits(need, 0, beside, std::min(hm.available - std::min(hm.available, cma),
                                                                     hm.cgroup_limit), why)) {
                std::fprintf(stderr, "xestrata plain: the experts need %.1f GiB of RAM and %.1f GiB beside them, %.1f GiB "
                                     "is available: read in place\n",
                             (double) need / 1073741824.0, (double) beside / 1073741824.0,
                             (double) std::min(hm.available, hm.cgroup_limit) / 1073741824.0);
                in_ram_ = false;
            }
        }
        if (st_dir_ != nullptr) {
            // If all experts fit in VRAM on a single non-elastic GPU, skip allocating and copying a multi-GiB pinned
            // host arena: fill_tier copies straight from mapped safetensors via small per-thread pinned buffers.
            bool want_st_ram = in_ram_;
            if (want_st_ram && !opt_.vram_elastic && kv_elastic_tier_ == 0 && first() && last()) {
                size_t fb = 0, tb = 0;
                if (strata::gpu::mem_info(&fb, &tb)) {
                    const uint64_t avail = counted_free(fb, fb, opt_.vram_free_mib);
                    if (avail >= lay.total + (1536ull << 20)) want_st_ram = false;
                }
            }
            auto st_src = std::make_unique<SafeTensorsExpertSource>();
            if (!st_src->open(*st_dir_, s, want_st_ram, err)) return false;
            in_ram_ = !st_src->transient(0, 0);
            src_own_ = std::move(st_src);
        } else if (in_ram_) {
            auto arena = std::make_unique<ArenaExpertSource>();
            arena->set_gguf(opt_.gguf);
            strata::gpu::pin_reserve_take();   // the pinned buffers after the arena keep their room (gpu.hpp)
            const bool arena_ok = arena->open(std::string(), L, E, /*threads=*/6, err, opt_.shared_arena);
            strata::gpu::pin_reserve_release_soft();
            if (!arena_ok) {
                if (startup_retry_enabled()) {
                    std::fprintf(stderr,
                                 "xestrata plain: expert arena open failed (%s); relaxing startup to file-backed "
                                 "resident mode (XESTRATA_STARTUP_RETRY=0 disables)\n",
                                 err.c_str());
                    err.clear();
                    in_ram_ = false;
                    opt_.mmap_experts = false;
                    opt_.resident_gib = 0;
                    opt_.shared_arena.clear();
                } else {
                    return false;
                }
            } else {
                if (!arena->ram_warning().empty())
                    std::fprintf(stderr, "xestrata plain: WARNING: %s\n", arena->ram_warning().c_str());
                std::fprintf(stderr, "xestrata plain: experts in RAM, %.2f GiB at %.2f GiB/s\n",
                             (double) lay.total / 1073741824.0, arena->load_gib_per_second());
                src_own_ = std::move(arena);
            }
        }
        if (st_dir_ == nullptr && !in_ram_) {
            if (stream_req) {
                auto gguf = std::make_unique<GgufExpertSource>();
                if (!gguf->open(opt_.gguf, L, E, err)) return false;
                std::fprintf(stderr, "xestrata plain: experts streamed from GGUF on demand (--stream-experts): no host arena\n");
                src_own_ = std::move(gguf);
            } else {
                auto file = std::make_unique<FileExpertSource>();
                file->set_gguf(opt_.gguf);
                if (const char* v = strata::env_get("FETCH_THREADS"))   // the prompt's read-ahead threads, as generate.cpp
                    if (const long n = std::strtol(v, nullptr, 10); n > 0) file->set_fetch_threads((int) std::min<long>(n, 256));
                if (!file->open(std::string(), L, E, err)) return false;
                src_own_ = std::move(file);
            }
        }
        src_ = src_own_.get();
        pool_own_ = std::make_unique<k::cpu::ExpertPool>(opt_.pool_workers, /*pin=*/true, opt_.pool_host_works,
                                                         /*first_core=*/0, opt_.pool_tasks);
        pool_ = pool_own_.get();
    } else {
        in_ram_ = root_->in_ram_;
        src_ = root_->src_;
        pool_ = root_->pool_;
    }

    if (opt_.vram_elastic) {   // #533: in segments, as generate.cpp's cache; one GPU only (a split has a tier per GPU)
        const char* why = !(first() && last()) ? "a layer split has a tier per GPU"
                        : opt_.vram_segment_mib < 64 ? "--vram-segment-mib is below 64"
                        : !strata::gpu::vmem_usable() ? "this GPU's runtime has no virtual memory it can use" : nullptr;
        if (why != nullptr) {
            std::fprintf(stderr, "xestrata plain: --vram-elastic is off: %s\n", why);
            opt_.vram_elastic = false;
        }
    }
    // --draft dflash2's 16-row windows: a tier that cannot give up their room later (not elastic) leaves it now, so
    // the start can measure them against the 8-row windows; the drafter gives them back where the 8-row windows are
    // faster (that VRAM then stays free: the tier is not opened again)
    if (!opt_.vram_elastic && opt_.draft_windows_wide > n_snap_) {
        std::string e;
        if (!set_window_drafts(opt_.draft_windows_wide, e))
            std::fprintf(stderr, "xestrata plain: %s: DFlash2's windows stay at %d rows\n", e.c_str(), n_snap_ + 1);
    }
    // the VRAM tier: what the device has left, less the window's arena and a reserve, in slots of each layer's blob,
    // the same number for every layer of this stage
    uint64_t free_b = 0;
    {
        size_t f = 0, t = 0;
        if (!strata::gpu::mem_info(&f, &t)) { err = "plain model: the device's memory is unknown"; return false; }
        free_b = f;
        total_b_ = t;
        free_b = counted_free(free_b, free_b, opt_.vram_free_mib);   // (mem_info applies STRATA_VRAM_LIMIT_MIB)
    }
    // the prompt path's host buffers, for its longest chunk; the device ones are borrowed from the tier a prompt at a
    // time (prompt_borrow), so the tier is sized from all the free memory
    // pinned memory can be short (WSL 2 caps it): the chunk is halved until its buffers fit, and with none the prompt
    // is read through the decode windows (--prompt-chunk 0), said
    if (opt_.prompt_chunk > 0) {
        const int64_t asked = opt_.prompt_chunk;
        uint64_t db = 0, hb = 0;
        for (; opt_.prompt_chunk >= 16; opt_.prompt_chunk /= 2) {
            prompt_carve(opt_.prompt_chunk, pb_, nullptr, nullptr, db, hb);
            if (strata::gpu::alloc_host(&prompt_host_, hb)) break;
            prompt_host_ = nullptr;
        }
        // a layer split's: the rows between the stages, for the longest chunk (the stages' chunks may be shorter)
        if (prompt_host_ != nullptr && !(first() && last()) &&
            !strata::gpu::alloc_host(&hand_host_, (size_t) (asked * hand_w_) * 4)) {
            strata::gpu::free(prompt_host_);
            prompt_host_ = nullptr;
        }
        if (prompt_host_ == nullptr) {
            std::fprintf(stderr, "xestrata plain: no pinned memory for the prompt path's chunks (%lld tokens asked): "
                                 "prompts are read through the decode windows\n", (long long) asked);
            opt_.prompt_chunk = 0;
        } else {
            if (opt_.prompt_chunk != asked)
                std::fprintf(stderr, "xestrata plain: the prompt path's chunks are %lld tokens (the pinned memory for %lld "
                                     "was not there)\n", (long long) opt_.prompt_chunk, (long long) asked);
            prompt_carve(opt_.prompt_chunk, pb_, nullptr, (uint8_t*) prompt_host_, db, hb);
        }
    }
    const VramTierProfile vp_win = detect_vram_tier_profile(total_b_, free_b, lay.total);
    tight_vram_ = vp_win.tight;
    const uint64_t scratch_pad = dynamic_mmvq_scratch_on() ? (32ull << 20) : (64ull << 20);
    const uint64_t window_b =
        tier_window_bytes(opt_.max_t, s.n_expert_used, s.n_embd, lay.max_blob, vp_win.moe_staging_blobs, scratch_pad) +
        (last() ? opt_.draft_reserve_bytes : 0ull);
    uint64_t per_layer_b = 0;
    for (int64_t l : moe_local_) per_layer_b += lay.bytes[(size_t) l];
    // the room, the reserve and the slots a layer takes by the tiers' one rule (plan_tier_room, expert_tier.hpp)
    const TierRoom fits = plan_tier_room(free_b, total_b_, window_b, opt_.reserve_mib, opt_.expert_slots, per_layer_b,
                                         L, E);
    const uint64_t reserve = fits.reserve, room = fits.room;
    const int64_t q = fits.q;
    if (q < 1 && LS > 0) {
        err = "plain model: no VRAM is left for the expert tier (" + std::to_string(free_b >> 20) +
              " MiB free); reduce --max-context, --batch or --vram-reserve-mib, or close other GPU programs";
        return false;
    }
    // the xe driver gives VRAM only with as much RAM free beside it, and the file cache does not count as free there
    // (78 GiB of pinned experts, a model file in the cache: the tier's 24 GiB refused with 17 GiB free, B70,
    // 2026-10-19): the OS is made to give the cache back first
    if (level_zero_) strata::platform::make_free_ram(per_layer_b * (uint64_t) q + (2ull << 30));
    // the slots each layer gets: with a profile, as Qwen3.8-Flash-Next's tier fills from one (generate.cpp), the
    // profile's pairs in its order over all the layers while the tier's bytes last; without one, the layers alike
    // (a profile of the trunk's layers serves a load with the MTP layer as well, and one with the MTP layer a load
    // without it: its pairs dropped)
    std::vector<char> local((size_t) L, 0);
    for (int64_t l : moe_local_) local[(size_t) l] = 1;
    if (!opt_.profile.empty()) {
        int64_t ranked_slots = 0;
        std::string err2;
        if (!read_expert_profile(opt_.profile, L, E, prior_, ranked_slots, err)) {
            const int64_t other = model_mtp_ ? L - 1 : L + 1;
            if (!read_expert_profile(opt_.profile, other, E, prior_, ranked_slots, err2)) return false;
            prior_.erase(std::remove_if(prior_.begin(), prior_.end(), [&](const auto& p) { return p.first >= L; }),
                         prior_.end());
            err.clear();
        }
    }
    // Ornith-1.5 (qwen35moe) the layers alike: the order over all the layers lost hits there (RTX 4070, Q6_K,
    // 256 tokens: 72.8-73.1% -> 70.8%, 91.1 / 90.8 -> 87.5 / 87.6 tok/s, 2026-10-26)
    const bool alike = s.arch == ModelArch::Qwen35Moe;
    const std::vector<int64_t> quota =
        plan_tier_fill(opt_.profile.empty() ? nullptr : &prior_, L, E, fits,
                       [&](int64_t l) { return lay.bytes[(size_t) l]; },
                       [&](int64_t l) { return local[(size_t) l] != 0; }, alike)
            .quota;
    std::vector<int64_t> slot_bytes;
    free_.assign((size_t) L, {});
    slot_layer_.clear();
    const int64_t most = *std::max_element(quota.begin(), quota.end());
    for (int64_t i = 0; i < most; ++i)   // the layers in turn while each has slots (prompt_borrow takes the last)
        for (int64_t l : moe_local_)
            if (i < quota[(size_t) l]) {
                free_[(size_t) l].push_back((int32_t) slot_bytes.size());
                slot_layer_.push_back(l);
                slot_bytes.push_back((int64_t) lay.bytes[(size_t) l]);
            }
    // the free memory read again just before the tier is opened: what was allocated since it was read above (the
    // prompt path's pinned buffers count against the device on some drivers) comes off the last slots, so the tier
    // and the reserve still fit (GLM-5.3-Flash without its MTP layer asked 164 MiB more than the B70 had free and the
    // start stopped, 2026-11-13)
    if (opt_.expert_slots < 0) {
        size_t f = 0, t = 0;
        if (strata::gpu::mem_info(&f, &t)) {
            const uint64_t now = counted_free(f, f, opt_.vram_free_mib);
            const uint64_t limit = now > window_b + reserve ? now - window_b - reserve : 0;
            const size_t before = slot_bytes.size();
            for (const size_t keep = tier_slots_within(slot_bytes, limit); slot_bytes.size() > keep;) {
                free_[(size_t) slot_layer_.back()].pop_back();   // (before the reverse: its last is this slot)
                slot_layer_.pop_back();
                slot_bytes.pop_back();
            }
            if (slot_bytes.size() < before)
                std::fprintf(stderr, "xestrata plain: %lld MiB of VRAM free now, less than when the tier was planned: "
                                     "%zu slots instead of %zu\n", (long long) (now >> 20), slot_bytes.size(), before);
        }
    }
    for (auto& f : free_) std::reverse(f.begin(), f.end());   // taken from the back: the lowest slot first
    cache_.set_max_piece(max_alloc_bytes());   // in pieces where the tier passes the device's largest allocation
    if (opt_.vram_elastic) cache_.set_segment_bytes(opt_.vram_segment_mib << 20);   // Tier 1 VMM segments
    else if (kv_elastic_tier_ >= 2 && opt_.expert_slots != 0) cache_.set_usm_elastic(384ull << 20);
    if (!slot_bytes.empty()) {
        int fake_fails = strata::env_get("TEST_CACHE_FAIL")
                             ? static_cast<int>(std::strtol(strata::env_get("TEST_CACHE_FAIL"), nullptr, 10))
                             : 0;
        const bool can_retry = opt_.expert_slots < 0 && startup_retry_enabled();
        int failed = 0;
        for (;;) {
            bool ok = false;
            if (fake_fails > 0) {
                --fake_fails;
                err = "ExpertCache: device allocation failed: out of memory (XESTRATA_TEST_CACHE_FAIL)";
            } else {
                ok = cache_.open_sized(slot_bytes, L, E, err);
            }
            if (ok) break;
            if (!can_retry || failed >= 8 || slot_bytes.size() <= 1) return false;
            uint64_t total_req = 0;
            for (const int64_t sb : slot_bytes) total_req += static_cast<uint64_t>((sb + 255) / 256 * 256);
            uint64_t target = total_req / 4 * 3;
            size_t fb = 0, tb = 0;
            if (strata::gpu::mem_info(&fb, &tb)) {
                const uint64_t now = counted_free(fb, fb, opt_.vram_free_mib);
                const uint64_t lim = now > window_b + reserve + (64ull << 20) ? now - window_b - reserve - (64ull << 20) : 0;
                if (lim > 0) target = std::min<uint64_t>(target, lim);
            }
            size_t keep = tier_slots_within(slot_bytes, target);
            if (keep >= slot_bytes.size()) keep = slot_bytes.size() * 3 / 4;
            if (keep == 0) return false;
            // Rebuild free_ per-layer queues symmetrically after trimming the tail slots.
            slot_bytes.resize(keep);
            slot_layer_.resize(keep);
            for (auto& fv : free_) fv.clear();
            for (size_t idx = 0; idx < keep; ++idx) free_[static_cast<size_t>(slot_layer_[idx])].push_back(static_cast<int32_t>(idx));
            for (auto& fv : free_) std::reverse(fv.begin(), fv.end());
            ++failed;
            std::fprintf(stderr, "xestrata plain: %s; retrying a smaller expert tier (%zu slots, attempt %d)\n",
                         err.c_str(), slot_bytes.size(), failed);
            err.clear();
        }
    }
    n_slots_ = (int64_t) slot_bytes.size();
    tier_whole_ = (q == E) && (n_slots_ == static_cast<int64_t>(moe_local_.size()) * E);
    const uint64_t raw_left = room > per_layer_b * (uint64_t) q ? room - per_layer_b * (uint64_t) q : 0;
    const uint64_t kv_future = kv_unmapped_reserve_bytes();
    const uint64_t beside_after_kv = raw_left > kv_future ? (raw_left - kv_future) : 0;
    if (!opt_.prompt_chunk_given && opt_.prompt_chunk > 0 && prompt_host_ != nullptr && first() && last())
        auto_prompt_chunk(tier_whole_ ? beside_after_kv : 0);
    // every expert has its slot and VRAM is left beside the tier: the prompt's buffers there, for the longest chunk
    // they fit (prompt_borrow then lends no slot, so the prompt reads no expert from RAM)
    {
        const uint64_t left = beside_after_kv;
        const bool is_uma = integrated_gpu(Runtime::get().device());
        PrefillVramBudget& budget = PrefillVramBudget::for_device(dev_);
        budget.configure(left, reserve, tight_vram_, is_uma);
        const bool cuda_blas = Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_cuda &&
                               strata::env_auto("NO_BLAS") != 1;
        const uint32_t max_cu = Runtime::get().device().get_info<sycl::info::device::max_compute_units>();
        const uint64_t ws_plan = budget.plan_cublaslt_workspace_bytes(cuda_blas, left) +
                                 budget.plan_splitk_workspace_bytes(!k::no_xmx(), max_cu, left);
        if (tier_whole_ && opt_.prompt_chunk > 0 && prompt_host_ != nullptr) {
            const uint64_t prompt_room = left > ws_plan ? (left - ws_plan) : left;
            int64_t max_w_elems = 0, max_w_k = 0;
            dense_weight_bounds(max_w_elems, max_w_k);
            const int64_t min_strip = std::min<int64_t>(max_w_elems, 16LL * std::max<int64_t>(max_w_k, 1));
            for (int64_t T = opt_.prompt_chunk; T >= 16; T /= 2) {
                gemm_scratch_cap_elems_ = std::max<int64_t>(min_strip, 1);
                PromptBufs probe = pb_;
                PromptPieces pp;
                uint64_t core_db = 0, core_hb = 0;
                prompt_carve(T, probe, nullptr, nullptr, core_db, core_hb, &pp);
                if (core_db > prompt_room) continue;
                const uint64_t base_gemm_b = static_cast<uint64_t>(probe.gemm_elems) * 2;
                const uint64_t core_no_gemm = core_db > base_gemm_b ? (core_db - base_gemm_b) : 0;
                const uint64_t rem_for_gemm = prompt_room > core_no_gemm ? (prompt_room - core_no_gemm) : 0;
                const uint64_t planned_b = budget.plan_gemm_scratch_bytes(
                    static_cast<uint64_t>(max_w_elems) * 2, static_cast<uint64_t>(min_strip) * 2, rem_for_gemm);
                int64_t cap_elems = std::max<int64_t>(min_strip, static_cast<int64_t>(planned_b / 2));
                bool got = false;
                while (cap_elems >= min_strip) {
                    gemm_scratch_cap_elems_ = std::max<int64_t>(cap_elems, 1);
                    if (alloc_prompt_dev(T, prompt_room)) { got = true; break; }
                    if (cap_elems <= min_strip) break;
                    cap_elems = std::max<int64_t>(min_strip, cap_elems / 2);
                }
                if (got) {
                    for (uint8_t* p : prompt_dev_.at) allocs_.push_back(p);
                    budget.reserve_external(BudgetSlot::GemmScratch, static_cast<uint64_t>(pb_.gemm_elems) * 2);
                    upload_prompt_embedding(prompt_room, T);
                    break;
                }
            }
        }
    }
    res_.assign((size_t) (L * E), -1);
    heat_.assign((size_t) (L * E), 0.0);
    if (!strata::gpu::alloc_host(&fill_tmp_, (size_t) lay.max_blob)) {
        err = "plain model: pinned staging for the slot fills";
        return false;
    }

    for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l)
        if (lay.fmt[l].had_gu || lay.fmt[l].had_d) {   // APR: only Qwen3.8's verify window rotates its experts' input
            err = "plain model: Hadamard-folded experts (hadamard.txt) are not supported for this model";
            return false;
        }
    if (n_slots_ <= 0) {
        err = "plain model: the decode windows need the VRAM expert tier";
        return false;
    }
    MoeWindowShape ws;
    ws.n_embd = s.n_embd;
    ws.n_expert = E;
    ws.k = moe_k();
    ws.max_t = opt_.max_t;
    ws.has_helpers = std::any_of(root_->helper_dev_.begin(), root_->helper_dev_.end(), [](int d) { return d >= 0; });
    if (ws.has_helpers) {
        ws.max_rings = (int) std::max<int64_t>(1, L + 2);
    }
    MoeWindowTier tier;
    tier.cache_base = cache_.device_slot(0);
    tier.blob = (int64_t) lay.max_blob;
    tier.slot_off = cache_.slot_offsets();
    tier.n_slots = n_slots_;
    if (!win_.init(ws, tier, err)) return false;
    win_.sink()->pcie_mode = 2;   // the PCIe share staged by the copy kernel inside the window (the split's timing)
    (void) vpr_.init(serve_, cache_.elastic(), "xestrata plain");
    // the windows with every routed expert in VRAM run without the host (resident_plan), as Qwen3.8-Flash-Next's:
    // the residency table on the device, and the ids the host counts after the window (res_count)
    if (win_.device_plans() && MoeWindow::resident_graph_on() && (int64_t) opt_.max_t * moe_k() <= 256) {
        void* d = nullptr;
        if (strata::gpu::alloc_device(&d, res_.size() * 4) &&
            mapped((uint64_t) L * (uint64_t) opt_.max_t * (uint64_t) s.n_expert_used * 4, (void**) &h_rroute_,
                   (void**) &m_rroute_)) {
            allocs_.push_back(d);
            res_d_ = (int32_t*) d;
            res_shadow_.assign(res_.size(), -2);   // differs from every slot: the first window uploads the table
        } else if (d != nullptr) {
            strata::gpu::free(d);
        }
    }

    disp_.pool = pool_;
    disp_.src = src_;
    disp_.n_expert = E;
    disp_.total_layers = L;
    disp_.cache = &cache_;
    disp_.cache_base = tier.cache_base;
    disp_.cache_blob = (int64_t) lay.max_blob;
    disp_.cache_slot_off = n_slots_ > 0 ? cache_.slot_offsets() : nullptr;
    disp_.host_res = res_.data();
    disp_.plan = win_.sink();
    disp_.pcie_num = 0;
    if (opt_.adapt_every > 0 && opt_.adapt_swaps > 0) {
        disp_.usage.assign((size_t) (L * E), 0.0f);
        // the counts from the rows a window keeps (after_rows), as Qwen3.8-Flash-Next's: the trunk's routing kept
        // here; the MTP layer's, run once a draft, counted as it runs
        disp_.usage_by_window = true;
        disp_.route_rec_layers = s.n_moe_layers();
        disp_.route_rec_t = opt_.max_t;
        disp_.route_rec.assign((size_t) (s.n_moe_layers() * opt_.max_t * s.n_expert_used), -1);
    }
    if (!disp_.usage.empty() || lend_prompt_refill_enabled()) prompt_routed_.assign((size_t) (L * E), 0);
    trunk_layers_.assign(moe_local_.begin(), moe_local_.begin() + moe_trunk_);
    // (also after the RAM copy of what no VRAM tier holds is pinned, and on a later stage once the root's RAM is
    // registered on its GPU: finish_experts)
    if (in_ram_ && root_ == this) {
        // the later stages' GPUs first: the PCIe share's move into host USM (make_kernel_readable) keeps the mapping
        // where one of them is of another runtime, which could not register the moved memory (finish_experts)
        for (size_t i = 1; i < split_devs_.size() && !opt_.split_at.empty() && i <= opt_.split_at.size(); ++i) {
            std::string why;
            if (src_->register_on(split_devs_[i], why)) src_->hold_registration(split_devs_[i]);
            // (a refusal is said once the stage is loaded)
        }
        pinned_split();
    }
    // the adaptive tier's copy stream: its rounds bring experts in beside the windows (adapt)
    swap_cs_ = strata::gpu::stream_create();
    if (swap_cs_ == nullptr || !strata::gpu::event_create(&swap_ev_)) {
        err = "plain model: the adaptive tier's copy stream";
        return false;
    }
    // the tier from a profile, after the split's timing (which needs experts in RAM outside the VRAM): its ranking,
    // each of this stage's layers up to its slots.  Without a profile each layer's tier takes its first experts (the
    // adaptive tier moves them), so that the RAM copy below leaves out what VRAM holds; with the experts in RAM or read
    // in place, the round after the first prompt fills the free slots with those it routed to instead - but not when
    // no round comes (--adapt-every 0: the tier stayed empty and the CPU computed every expert, 59.1 tok/s against
    // 143.5 for Qwen3.6 UD-Q4_K_XL wholly in the B70's VRAM, 2026-11-01), nor in a layer whose slots take all its
    // experts: there is no choice to wait for, and the rounds would fill 10,496 slots 2,048 and then 96 at a time.
    std::vector<std::pair<int64_t, int32_t>> want;
    const bool rounds = opt_.adapt_every > 0 && opt_.adapt_swaps > 0;
    if (!opt_.profile.empty()) {   // prior_ read above, where it sized the layers' slots
        for (const auto& [l, e] : prior_) want.emplace_back(l, e);
    } else {
        for (int64_t l : moe_local_)
            if (!((in_ram_ || opt_.mmap_experts) && rounds && (int64_t) free_[(size_t) l].size() < E))
                for (int32_t e = 0; e < (int32_t) E; ++e) want.emplace_back(l, e);
    }
    int64_t filled = 0;
    if (!fill_tier(want, filled, err)) return false;
    if (!opt_.profile.empty())
        std::fprintf(stderr, "xestrata plain: the VRAM tier filled from %s: %lld experts\n", opt_.profile.c_str(),
                     (long long) filled);
    // the slots the prompt path lends for its longest chunk (prompt_borrow): their experts are kept in RAM too.
    // When lendable VRAM cannot even hold prompt_carve(16), fall back automatically to decode-window prefill (--prompt-chunk 0).
    lend_from_ = -1;
    if (opt_.prompt_chunk > 0 && prompt_dev_.at.empty()) {
        const int64_t lowest = n_slots_ > 1 ? lend_lowest(n_slots_) : n_slots_;
        const uint64_t lendable =
            (cache_.slot_offsets() != nullptr && n_slots_ > 1 && lowest < n_slots_)
                ? (uint64_t) (cache_.bytes_of(n_slots_) - cache_.bytes_of(lowest))
                : 0;
        int64_t max_w_elems = 0, max_w_k = 0;
        dense_weight_bounds(max_w_elems, max_w_k);
        const int64_t min_strip = std::min<int64_t>(max_w_elems, 16LL * std::max<int64_t>(max_w_k, 1));
        gemm_scratch_cap_elems_ = std::max<int64_t>(min_strip, 1);
        uint64_t min_db = 0, min_hb = 0;
        prompt_carve(16, pb_, nullptr, nullptr, min_db, min_hb);
        int64_t min_first = -1;
        if (!plan_tier_borrow(16, min_first)) {
            std::fprintf(stderr, "xestrata plain: lendable VRAM (%.1f MiB) < prompt_carve(16) (%.1f MiB): "
                                 "prompts fall back to decode windows (--prompt-chunk 0)\n",
                         (double) lendable / 1048576.0, (double) min_db / 1048576.0);
            if (prompt_host_ != nullptr) { strata::gpu::free(prompt_host_); prompt_host_ = nullptr; }
            if (hand_host_ != nullptr) { strata::gpu::free(hand_host_); hand_host_ = nullptr; }
            opt_.prompt_chunk = 0;
        } else {
            uint64_t base_db = 0, base_hb = 0;
            int64_t fit_T = 16;
            for (int64_t t = opt_.prompt_chunk; t >= 16; t /= 2) {
                int64_t try_first = -1;
                if (plan_tier_borrow(t, try_first)) { fit_T = t; break; }
            }
            prompt_carve(fit_T, pb_, nullptr, nullptr, base_db, base_hb);
            const uint64_t base_gemm_b = static_cast<uint64_t>(pb_.gemm_elems) * 2;
            const uint64_t core_no_gemm = base_db > base_gemm_b ? (base_db - base_gemm_b) : 0;
            const uint64_t rem_for_gemm = lendable > core_no_gemm ? (lendable - core_no_gemm) : 0;
            const uint64_t planned_b = PrefillVramBudget::for_device(dev_).plan_gemm_scratch_bytes(
                static_cast<uint64_t>(max_w_elems) * 2, static_cast<uint64_t>(min_strip) * 2, rem_for_gemm);
            gemm_scratch_cap_elems_ = std::max<int64_t>(min_strip, static_cast<int64_t>(planned_b / 2));
            uint64_t db = 0, hb = 0;
            prompt_carve(opt_.prompt_chunk, pb_, nullptr, nullptr, db, hb);
            int64_t planned_first = lowest;
            if (plan_tier_borrow(fit_T, planned_first)) lend_from_ = planned_first;
            else lend_from_ = lowest;
        }
    }
    if (!prompt_dev_.at.empty())
        std::fprintf(stderr, "xestrata plain: the prompt's buffers beside the tier, chunks of up to %lld tokens\n",
                     (long long) prompt_dev_T_);
    // upstream 3220dbc0e0, a5104df5bf (as generate.cpp's): the processor's own graphics (its memory is the system RAM)
    // with every expert in its tier: the model file's cached pages are a second copy of the tier's bytes in the same
    // RAM, and are given back; the experts of the slots the prompt path lends keep theirs (their refill reads them).
    // No output bit changes.  XESTRATA_UMA_DROP_PAGES=0 keeps the pages.
    if (auto* file = dynamic_cast<FileExpertSource*>(src_own_.get());
        file != nullptr && tier_whole_ && first() && last() && integrated_gpu(Runtime::get().device()) &&
        strata::env_auto("UMA_DROP_PAGES") != 0) {
        const int64_t keep_from = lend_from_ >= 0 ? lend_from_ : INT64_MAX;
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t freed = file->drop_cached_pages([&](int64_t l, int64_t e) {
            const int32_t sl = res_[(size_t) (l * E + e)];
            return sl < 0 || sl >= keep_from;   // not in the tier (read from the file), or lent
        });
        if (freed > 0)
            std::fprintf(stderr, "xestrata plain: this GPU shares the system RAM and holds every expert: the model file's "
                                 "cached pages of %.2f GiB of experts are given back (%.1f ms; XESTRATA_UMA_DROP_PAGES=0 "
                                 "keeps them)\n", (double) freed / 1073741824.0,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    init_decode_kv_boost();
    free_b_ = free_b;
    return true;
}

// qwen35's part of the load in place of open_experts: every weight is in VRAM already (load_qwen uploaded them), and
// the prompt path's buffers of their own (prompt_dev_) take the longest chunk up to --prompt-chunk that fits beside
// them.  No longer chunk is chosen by itself, as the MoE models' auto_prompt_chunk does: a chunk streams no experts
// here, so a longer one saves only launches, and the VRAM stays for the picture reader and the image engine.
bool PlainModel::open_dense(std::string& err) {
    n_moe_ = 0;
    moe_local_.clear();
    moe_trunk_ = 0;
    level_zero_ = Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero;
    uint64_t free_b = 0;
    {
        size_t f = 0, t = 0;
        if (!strata::gpu::mem_info(&f, &t)) { err = "plain model: the device's memory is unknown"; return false; }
        free_b = f;
        total_b_ = t;
        free_b = counted_free(free_b, free_b, opt_.vram_free_mib);   // (mem_info applies STRATA_VRAM_LIMIT_MIB)
    }
    // what is allocated after (the products' libraries, the graphs, and any post-load drafter) and the driver's
    // margin, as open_experts leaves
    const uint64_t kv_future = kv_unmapped_reserve_bytes();
    const uint64_t reserve = (opt_.reserve_mib >= 0 ? (uint64_t) opt_.reserve_mib << 20
                                                    : core::vram_room(total_b_, /*parts*/ 1, kTierRoomLeast)) +
                             opt_.draft_reserve_bytes + kv_future;
    const uint64_t room = free_b > reserve ? free_b - reserve : 0;
    const bool is_uma = integrated_gpu(Runtime::get().device());
    tight_vram_ = tight_vram_ || detect_vram_tier_profile(total_b_, free_b, 0).tight;
    // After weights and KV are resident, leave the original GEMM and activation layout on a tight budget.
    // Decode can still use the already uploaded row views, with no extra resident charge.
    if (tight_vram_ || room < (1ull << 30)) prompt_pack_limit_ = 0;
    PrefillVramBudget& budget = PrefillVramBudget::for_device(dev_);
    budget.configure(room, reserve, tight_vram_, is_uma);
    const bool cuda_blas = Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_cuda &&
                           strata::env_auto("NO_BLAS") != 1;
    const uint32_t max_cu = Runtime::get().device().get_info<sycl::info::device::max_compute_units>();
    const uint64_t ws_plan = budget.plan_cublaslt_workspace_bytes(cuda_blas, room) +
                             budget.plan_splitk_workspace_bytes(!k::no_xmx(), max_cu, room);
    const uint64_t prompt_room = room > ws_plan ? (room - ws_plan) : room;
    int64_t max_w_elems = 0, max_w_k = 0;
    dense_weight_bounds(max_w_elems, max_w_k);
    const int64_t min_strip = std::min<int64_t>(max_w_elems, 16LL * std::max<int64_t>(max_w_k, 1));
    if (opt_.prompt_chunk > 0) {
        const int64_t asked = opt_.prompt_chunk;
        for (int64_t T = asked; T >= 16; T /= 2) {
            gemm_scratch_cap_elems_ = std::max<int64_t>(min_strip, 1);
            PromptBufs probe = pb_;
            PromptPieces pp;
            uint64_t core_db = 0, core_hb = 0;
            prompt_carve(T, probe, nullptr, nullptr, core_db, core_hb, &pp);
            if (core_db > prompt_room) continue;
            const uint64_t base_gemm_b = static_cast<uint64_t>(probe.gemm_elems) * 2;
            const uint64_t core_no_gemm = core_db > base_gemm_b ? (core_db - base_gemm_b) : 0;
            const uint64_t rem_for_gemm = prompt_room > core_no_gemm ? (prompt_room - core_no_gemm) : 0;
            const uint64_t planned_b = budget.plan_gemm_scratch_bytes(
                static_cast<uint64_t>(max_w_elems) * 2, static_cast<uint64_t>(min_strip) * 2, rem_for_gemm);
            int64_t cap_elems = std::max<int64_t>(min_strip, static_cast<int64_t>(planned_b / 2));
            bool got = false;
            while (cap_elems >= min_strip) {
                gemm_scratch_cap_elems_ = std::max<int64_t>(cap_elems, 1);
                if (alloc_prompt_dev(T, prompt_room)) { got = true; break; }
                if (cap_elems <= min_strip) break;
                cap_elems = std::max<int64_t>(min_strip, cap_elems / 2);
            }
            if (!got) continue;
            uint64_t db = 0, hb = 0;
            prompt_carve(T, pb_, nullptr, nullptr, db, hb);
            if (strata::gpu::alloc_host(&prompt_host_, hb)) {
                // an encoder's are its own, freed between prompts (encoder_release) and made again for the next
                if (!opt_.encoder)
                    for (uint8_t* p : prompt_dev_.at) allocs_.push_back(p);
                if (!opt_.encoder) upload_prompt_embedding(room, T);
                opt_.prompt_chunk = T;
                enc_host_T_ = T;
                prompt_carve(T, pb_, nullptr, (uint8_t*) prompt_host_, db, hb);
                budget.reserve_external(BudgetSlot::GemmScratch, static_cast<uint64_t>(pb_.gemm_elems) * 2);
                break;
            }
            for (uint8_t* p : prompt_dev_.at) strata::gpu::free(p);
            prompt_dev_ = PromptPieces();
            prompt_host_ = nullptr;
        }
        // a layer split's: the rows between the stages
        if (!prompt_dev_.at.empty() && !(first() && last()) &&
            !strata::gpu::alloc_host(&hand_host_, (size_t) (asked * hand_w_) * 4)) {
            strata::gpu::free(prompt_host_);
            prompt_host_ = nullptr;
        }
        if (prompt_host_ == nullptr) {
            std::fprintf(stderr, "xestrata plain: no memory for the prompt path's chunks (%lld tokens asked): prompts are "
                                 "read through the decode windows\n", (long long) asked);
            opt_.prompt_chunk = 0;
        } else if (opt_.prompt_chunk != asked) {
            std::fprintf(stderr, "xestrata plain: the prompt path's chunks are %lld tokens (the memory for %lld was not "
                                 "there)\n", (long long) opt_.prompt_chunk, (long long) asked);
        }
    }
    init_decode_kv_boost();
    free_b_ = free_b;
    return true;
}

// The prompt path's lending, as Qwen3.8-Flash-Next's --prefill auto (generate.cpp's plan_lend): a chunk's buffers
// borrow at most prefill::lend_pct of the tier's slots and leave 128 (half of a smaller tier), and only from its last
// piece.  85%: Qwen3.6 UD-Q4_K_XL's 32K prompt on the B70 (2026-10-26) read at 711 tok/s with the half the tier lent
// until then (2048-token chunks in 8 GB), 802 at 70-90% (4096); in 16 GB 855 in 4096-token chunks, 897 in 8192 and
// 917 in 16384 (85%: half the tier held 8192).
constexpr int64_t kPlainLendPct = 85;

int64_t PlainModel::lend_lowest(int64_t n) const {
    const int64_t pct = std::clamp<int64_t>(strata::prefill::lend_pct(kPlainLendPct), 1, 99);
    const int64_t piece_floor = cache_.usm_elastic() ? 0 : cache_.last_piece_first();
    return std::max({n - n * pct / 100, std::min<int64_t>(128, n / 2), piece_floor});
}

// --prompt-chunk not given: the largest of prefill.hpp's kAutoChunks (as Qwen3.8's --prefill auto) whose buffers the
// tier lends (lend_lowest), or that fit in the `beside` bytes left beside a tier that holds every expert; the pinned
// host buffers made again for it.  At most kAutoSplitMax: the chunk is chosen once here for every prompt, and the
// bigger ones pay only for a prompt read in one chunk (prefill.hpp).  One GPU: a layer split's stages share the rows' buffers of the chunk asked.
void PlainModel::auto_prompt_chunk(uint64_t beside) {
    const int64_t c = strata::prefill::auto_chunk(opt_.max_cells, [&](int64_t t) {
        uint64_t db = 0, hb = 0;
        prompt_carve(t, pb_, nullptr, nullptr, db, hb);
        if (beside > 0 && db <= beside && db <= max_alloc_bytes()) return true;
        int64_t first = -1;
        return plan_tier_borrow(t, first);
    }, std::min(strata::prefill::auto_max(), strata::prefill::kAutoSplitMax));
    // only upward: a chunk below the one asked kept the old way (prompt_borrow halves it until it fits) read faster.
    // The RX 9060 XT, llm-jp-4.1 16K at 8 GiB of VRAM and 20 GiB of RAM (2026-10-26): the chunk chosen here 2048, 310
    // tok/s; 4096 asked (borrowed at prompt time) 352, at either lending share
    if (c <= opt_.prompt_chunk) return;
    uint64_t db = 0, hb = 0;
    prompt_carve(c, pb_, nullptr, nullptr, db, hb);
    void* h = nullptr;
    if (!strata::gpu::alloc_host(&h, hb)) {
        std::fprintf(stderr, "xestrata plain: prompt chunks of %lld tokens would fit the tier, but not their %llu MiB of "
                             "pinned memory: %lld\n", (long long) c, (unsigned long long) (hb >> 20),
                     (long long) opt_.prompt_chunk);
        return;
    }
    strata::gpu::free(prompt_host_);
    prompt_host_ = h;
    opt_.prompt_chunk = c;
    prompt_carve(c, pb_, nullptr, (uint8_t*) prompt_host_, db, hb);
    std::fprintf(stderr, "xestrata plain: prompt chunks of %lld tokens (the largest the tier lends, --prompt-chunk sets "
                         "it)\n", (long long) c);
}

// The PCIe split of the missed experts between the CPU and PCIe (after Project Maya's CPU lane): the times measured
// now, while no expert is in VRAM; only from pinned RAM.
void PlainModel::pinned_split() {
    // WSL 2: an RTX 2050 there failed at this point with CUDA error 700 (an illegal address) while the experts' RAM
    // was read by the GPU's kernels; --no-pcie-split started and answered.  The cause is not known, so under WSL 2 the
    // split is off unless STRATA_WSL_PCIE_SPLIT=1 asks for it.
    static const bool wsl_split = [] {
        const char* v = strata::env_get("WSL_PCIE_SPLIT");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    if (moe_local_.empty()) return;
    const char* keep = !opt_.pcie_split ? "--no-pcie-split"
                       : strata::platform::under_wsl() && !wsl_split
                           ? "under WSL 2: the GPU reading the experts' RAM failed there; XESTRATA_WSL_PCIE_SPLIT=1 tries it"
                           : nullptr;
    const bool fixed = opt_.pcie_frac >= 0.0 && opt_.pcie_split;
    if (fixed) keep = "--pcie-frac is given";
    const bool measured = setup_pcie_split(disp_, n_moe_, split_, false, keep, fixed ? opt_.pcie_frac : 0.0,
                                           "xestrata plain");   // overlap: after the hits
    const std::string model_key = std::filesystem::path(opt_.gguf).filename().string() + ":L" +
                                  std::to_string(spec_.n_layer) + ":E" + std::to_string(spec_.n_expert);
    const int cpu_w = disp_.pool != nullptr ? disp_.pool->workers() : 0;
    const int pmode = win_.sink() != nullptr ? win_.sink()->pcie_mode : 2;
    if (fixed) {   // --pcie-frac: that share in every window, read where the GPU can read it
        disp_.pcie_split = nullptr;
        disp_.pcie_num = (int) std::lround(std::clamp(opt_.pcie_frac, 0.0, 1.0) * 256.0);
        pcie_probe_ = -1;
        std::string why;
        if (disp_.pcie_num > 0 && !src_->make_kernel_readable(why)) {
            std::fprintf(stderr, "xestrata plain: the experts stay registered for copies (%s): the CPU takes every "
                                 "missed expert\n", why.c_str());
            disp_.pcie_num = 0;
        }
        return;
    }
    const int gpu_idx = dev_ >= 0 ? dev_ : current_device();
    pcie_auto_.init(model_key, strata::gpu::device_name(gpu_idx), cpu_w, pmode, /*explicit_frac=*/false, disp_,
                    measured ? &split_ : nullptr, "xestrata plain");
    if (!measured) return;
    // the decode's PCIe share (its size from the times: pcie_split_m): chosen by the first windows (pcie_probe), which
    // Qwen3.8-Flash-Next's engine does not do; STRATA_PLAIN_DECODE_PCIE=1 / 0: on / off.
    // Warm-start from persisted pcie-share.json when available.
    if (const char* v = strata::env_get("PLAIN_DECODE_PCIE")) {
        disp_.pcie_num = std::strtol(v, nullptr, 10) != 0 ? 256 : 0;
    } else if (pcie_auto_.saved_decode_pcie() >= 0) {
        disp_.pcie_num = pcie_auto_.saved_decode_pcie() > 0 ? 256 : 0;
        pcie_probe_ = -1;
    } else {
        disp_.pcie_num = 256;
        pcie_probe_ = 0;
    }
    // The arena moves where the GPU can read it (Level Zero's registration is for copies) here, when the split's
    // table reads any expert over PCIe - not after the first prompt by its routing, as generate.cpp's
    // (pcie_move_if_pays): there the move's seconds went into the first answer's wait, the B70's prompt of llm-jp-4.1
    // 0.5-0.8 -> 8.5 s and of Qwen3.6 0.6 -> 5.8 s (both moved: 7.5 and 5.2 s), the load as much shorter (2026-10-26).
    bool any = false;
    for (int f = 1; f <= 16 && !any; ++f) any = pcie_split_m(split_, false, f, f) > 0;
    std::string why;
    if (any && !src_->pcie_layer(split_.layer) && !src_->make_kernel_readable(why)) {
        std::fprintf(stderr, "xestrata plain: the experts stay registered for copies (%s): the CPU takes every "
                             "missed expert\n", why.c_str());
        disp_.pcie_split = nullptr;
        disp_.pcie_num = 0;
        pcie_probe_ = -1;
    }
}

// After every stage's tier: the experts that do not all fit in RAM, the ones no VRAM tier holds pinned there, as far
// as the RAM allows, the rest read in place (generate.cpp's resident RAM mode), so that a model which fits the RAM and
// the VRAM together reads none from the drive.  On Level Zero the RAM beside them counts half the VRAM: the devices'
// allocations are made by then, and on the B70 GLM-5.3-Flash ran with 88.5 GiB pinned here and 26 GiB left
// (2026-10-19).
// --expert-cache-device1..3: each helper fills from the profile's pairs, then the others expert by expert across the
// layers, none any stage's tier holds (remote_placement), and computes the rows routed to its experts in every
// stage's windows; a dense model, or one without helpers, has none
// The free slots of each layer take `want`'s pairs in order (those the layer has none for, or holds, are passed by),
// read on several threads, each through pinned memory of its own: one at a time, GLM-5.3-Flash's 2,646 experts
// (22.9 GB) took 19.5 s from the drive, 1.2 GB/s (B70, 990 Pro, 2026-10-19).  `filled` gets how many.
bool PlainModel::fill_tier(const std::vector<std::pair<int64_t, int32_t>>& want, int64_t& filled, std::string& err) {
    const int64_t E = spec_.n_expert;
    std::vector<PipelineFillItem> todo;
    for (const auto& [l, e] : want) {
        if (l < 0 || (size_t) l >= free_.size() || e < 0 || e >= E) continue;
        if (tp_degree_ > 1 && tp_manifest_.has_moe && !tp_manifest_.moe.is_owned(l, e, tp_rank_)) continue;
        auto& f = free_[(size_t) l];
        if (f.empty() || res_[(size_t) (l * E + e)] >= 0) continue;
        todo.push_back({l, e, f.back()});
        f.pop_back();
    }
    filled = (int64_t) todo.size();
    if (todo.empty()) return true;
    const OnDevice on(dev_);
    StartupStagingScope startup_stage;
    if (!fill_slots_pipeline(cache_, todo, src_, err)) {
        if (err.empty()) err = "plain model: an expert could not be read for the VRAM tier";
        else err.insert(0, "plain model: ");
        return false;
    }
    for (const PipelineFillItem& f : todo) res_[(size_t) (f.layer * E + f.expert)] = f.slot;
    return true;
}

bool PlainModel::preflight_helpers(const std::vector<int>& exclude_devs, std::string& err) {
    helper_dev_.fill(-1);
    helper_fit_.fill(false);
    helper_is_auto_ = false;
    if (opt_.expert_cache_remote_placement != "stripe" && opt_.expert_cache_remote_placement != "layer") {
        err = "plain model: --expert-cache-remote-placement takes stripe or layer";
        return false;
    }
    if (!opt_.remote_device.empty()) {
        std::vector<int> rdevs;
        bool is_auto = false;
        if (!parse_remote_devices(opt_.remote_device, exclude_devs, rdevs, is_auto, err)) {
            err.insert(0, "plain model: ");
            return false;
        }
        helper_is_auto_ = is_auto;
        if (rdevs.empty() && is_auto) {
            std::fprintf(stderr, "xestrata plain: --remote-device auto: no secondary GPU available\n");
            return true;
        }
        size_t out_r = 0;
        for (size_t r = 0; r < rdevs.size() && out_r < 3; ++r) {
            double free_gib = 0;
            if (!RemoteExperts::preflight(rdevs[r], free_gib, err)) {
                if (is_auto && device_info(rdevs[r]).integrated) {
                    std::fprintf(stderr,
                                 "xestrata plain: skipping integrated helper GPU %d (%s); using CPU\n",
                                 rdevs[r], err.c_str());
                    err.clear();
                    continue;
                }
                err.insert(0, "plain model: --remote-device GPU " + std::to_string(rdevs[r]) + ": ");
                return false;
            }
            helper_dev_[out_r] = rdevs[r];
            helper_fit_[out_r] = opt_.expert_cache_remote[out_r] <= 0;
            std::fprintf(stderr, "xestrata plain: helper GPU %d (%s), %.2f GiB free before the experts' RAM copy%s\n",
                         rdevs[r], strata::gpu::device_name(rdevs[r]).c_str(), free_gib,
                         helper_fit_[out_r] ? " (auto-fit)" : "");
            ++out_r;
        }
        return true;
    }
    const auto igpu_mode = remote_igpu_mode();
    for (int r = 0, next = 1; r < 3; ++r) {
        if (opt_.expert_cache_remote[(size_t) r] <= 0) continue;
        while (next < Runtime::count() &&
               (std::find(exclude_devs.begin(), exclude_devs.end(), next) != exclude_devs.end() ||
                (igpu_mode == RemoteIgpuMode::Off && device_info(next).integrated)))
            ++next;
        double free_gib = 0;
        if (next >= Runtime::count() || !RemoteExperts::preflight(next, free_gib, err)) {
            err = "plain model: --expert-cache-device" + std::to_string(r + 1) + ": " +
                  (next >= Runtime::count() ? std::string("no GPU left that runs no stage") : err);
            return false;
        }
        // Standalone --expert-cache-deviceN choosing an iGPU under Auto mode requires probe_igpu_vs_cpu (v5 §1.1 rank 6).
        if (device_info(next).integrated && igpu_mode == RemoteIgpuMode::Auto) helper_is_auto_ = true;
        std::fprintf(stderr, "xestrata plain: helper GPU %d (%s), %.2f GiB free before the experts' RAM copy\n", next,
                     strata::gpu::device_name(next).c_str(), free_gib);
        helper_dev_[(size_t) r] = next++;
    }
    return true;
}

bool PlainModel::open_helpers(std::string& err) {
    if (dense_ || std::all_of(helper_dev_.begin(), helper_dev_.end(), [](int d) { return d < 0; })) return true;
    const int64_t L = n_moe_, E = spec_.n_expert;
    if (L <= 0 || E <= 0 || src_ == nullptr) return true;
    std::vector<uint8_t> claimed((size_t) (L * E), 0);
    for (PlainModel* st : chain())
        for (size_t i = 0; i < st->res_.size() && i < claimed.size(); ++i)
            if (st->res_[i] >= 0) claimed[i] = 1;
    std::array<int, 3> caps{};
    const int max_slots = (int) std::min<int64_t>(INT32_MAX, L * E);
    for (int r = 0; r < 3; ++r) {
        if (helper_dev_[(size_t) r] < 0) continue;
        caps[(size_t) r] = helper_fit_[(size_t) r] ? max_slots : opt_.expert_cache_remote[(size_t) r];
    }
    const auto by = remote_placement(remote_ranking(prior_, L, E), L, E, caps,
                                     opt_.expert_cache_remote_placement == "layer",
                                     [&](int32_t l, int32_t e) { return claimed[(size_t) (l * E + e)] != 0; });
    for (int r = 0; r < 3; ++r) {
        if (helper_dev_[(size_t) r] < 0) continue;
        if (by[(size_t) r].empty()) {
            if (helper_fit_[(size_t) r]) {
                std::fprintf(stderr,
                             "xestrata plain: helper GPU %d skipped (all experts already resident on GPU 0)\n",
                             helper_dev_[(size_t) r]);
                continue;
            }
            err = "plain model: GPU" + std::to_string(helper_dev_[(size_t) r]) +
                  " experts: no unclaimed experts remain";
            return false;
        }
        const bool is_igpu = device_info(helper_dev_[(size_t) r]).integrated;
        if (is_igpu && helper_is_auto_) {
            const auto igpu_mode = remote_igpu_mode();
            if (igpu_mode == RemoteIgpuMode::Auto && pool_ != nullptr) {
                RemoteIgpuProbe probe;
                std::string perr;
                (void) RemoteExperts::probe_igpu_vs_cpu(helper_dev_[(size_t) r], L, E, by[(size_t) r], cache_, *src_,
                                                        claimed, *pool_, probe, perr);
                if (!probe.ok || !probe.adopt) {
                    std::fprintf(stderr,
                                 "xestrata plain: helper GPU %d (%s) iGPU probe (%d experts): %s -> keeping experts on "
                                 "CPU (XESTRATA_REMOTE_IGPU=1 forces iGPU)\n",
                                 helper_dev_[(size_t) r], strata::gpu::device_name(helper_dev_[(size_t) r]).c_str(),
                                 probe.sample_experts, probe.note.empty() ? perr.c_str() : probe.note.c_str());
                    continue;
                }
                std::fprintf(stderr,
                             "xestrata plain: helper GPU %d (%s) iGPU probe (%d experts): %s -> adopting iGPU helper "
                             "(XESTRATA_REMOTE_IGPU=0 disables)\n",
                             helper_dev_[(size_t) r], strata::gpu::device_name(helper_dev_[(size_t) r]).c_str(),
                             probe.sample_experts, probe.note.c_str());
            } else if (igpu_mode == RemoteIgpuMode::Force) {
                std::fprintf(stderr,
                             "xestrata plain: helper GPU %d (%s) integrated helper forced by XESTRATA_REMOTE_IGPU=1\n",
                             helper_dev_[(size_t) r], strata::gpu::device_name(helper_dev_[(size_t) r]).c_str());
            }
        }
        auto h = std::make_unique<RemoteExperts>();
        if (!h->open(helper_dev_[(size_t) r], caps[(size_t) r], L, E, by[(size_t) r], cache_, *src_, claimed, err,
                     helper_fit_[(size_t) r], opt_.max_t, (int) moe_k())) {
            if (is_igpu && helper_is_auto_) {
                std::fprintf(stderr, "xestrata plain: integrated helper GPU %d skipped (%s); using CPU\n",
                             helper_dev_[(size_t) r], err.c_str());
                err.clear();
                continue;
            }
            err.insert(0, "plain model: ");
            return false;
        }
        std::fprintf(stderr, "xestrata plain: helper GPU %d (%s) holds %lld more experts (%.2f GiB), placed %s\n",
                     helper_dev_[(size_t) r], strata::gpu::device_name(helper_dev_[(size_t) r]).c_str(),
                     (long long) h->resident(), h->gib(),
                     opt_.expert_cache_remote_placement.c_str());
        for (PlainModel* st : chain()) {
            if (st->disp_.remote_count < 3) st->disp_.remote[st->disp_.remote_count++] = h.get();
            st->disp_.configured_helper_count = std::max(st->disp_.configured_helper_count, st->disp_.remote_count);
        }
        helpers_[(size_t) r] = std::move(h);
    }
    configured_helper_count_ = 0;
    dedicated_helper_idx_ = -1;
    helper_slot_cap_ = 0;
    helper_ranked_.clear();
    int single_idx = -1;
    for (int r = 0; r < 3; ++r) {
        if (helpers_[(size_t) r] != nullptr && helpers_[(size_t) r]->device() >= 0) {
            ++configured_helper_count_;
            single_idx = r;
        }
    }
    if (configured_helper_count_ == 1 && single_idx >= 0) {
        dedicated_helper_idx_ = single_idx;
        helper_slot_cap_ = caps[(size_t) single_idx];
        helper_ranked_ = by[(size_t) single_idx];
    }
    helper_open_ = configured_helper_count_ > 0;
    return true;
}

std::vector<int> PlainModel::stage_devices() const {
    std::vector<int> out;
    if (cpu_ != nullptr) return out;
    if (tp_degree_ > 1 && !tp_devices_.empty()) return tp_devices_;
    out.push_back(dev_ >= 0 ? dev_ : 0);
    for (const auto& st : next_) {
        if (st && st->dev_ >= 0) out.push_back(st->dev_);
    }
    return out;
}

std::vector<int> PlainModel::configured_helper_devices() const {
    std::vector<int> out;
    if (cpu_ != nullptr) return out;
    if (ernie_ != nullptr) {
        return ernie_helper_devices();
    }
    for (int r = 0; r < 3; ++r) {
        if (helpers_[(size_t) r] != nullptr && helpers_[(size_t) r]->device() >= 0) {
            out.push_back(helpers_[(size_t) r]->device());
        } else if (configured_helper_count_ == 1 && dedicated_helper_idx_ == r && helper_dev_[(size_t) r] >= 0) {
            // Preserve configured helper device identity across OFF / NO_ROOM (v5 §3.4, §5.1).
            out.push_back(helper_dev_[(size_t) r]);
        }
    }
    return out;
}

bool PlainModel::helper_lendable() const noexcept {
    if (cpu_ != nullptr || ernie_ != nullptr || helper_broken_) return false;
    if (!next_.empty() || opt_.batch_slots > 0 || opt_.pipeline_windows > 0) return false;
    if (configured_helper_count_ != 1 || dedicated_helper_idx_ < 0 || dedicated_helper_idx_ >= 3) return false;
    if (helper_dev_[(size_t) dedicated_helper_idx_] < 0 || src_ == nullptr || helper_ranked_.empty()) return false;
    return true;
}

uint64_t PlainModel::helper_held_bytes() const noexcept {
    if (cpu_ != nullptr) return 0;
    if (ernie_ != nullptr) return ernie_helper_bytes();
    uint64_t total = 0;
    for (int r = 0; r < 3; ++r) {
        if (helpers_[(size_t) r] != nullptr && helpers_[(size_t) r]->device() >= 0) {
            total += helpers_[(size_t) r]->device_bytes();
        }
    }
    return total;
}

uint64_t PlainModel::helper_fixed_bytes() const noexcept {
    if (cpu_ != nullptr) return 0;
    uint64_t total = 0;
    for (int d : configured_helper_devices()) {
        total += RemoteExperts::fixed_residual_bytes(d);
    }
    return total;
}

bool PlainModel::helper_command(bool want_on, int64_t& experts_out, int64_t& free_mib_out, int64_t& held_mib_out,
                                std::string& status_out, std::string& code_out, std::string& err) {
    experts_out = 0;
    free_mib_out = 0;
    held_mib_out = 0;
    status_out.clear();
    code_out.clear();

    const bool structurally_lendable =
        cpu_ == nullptr && ernie_ == nullptr && next_.empty() && opt_.batch_slots <= 0 && opt_.pipeline_windows <= 0 &&
        configured_helper_count_ == 1 && dedicated_helper_idx_ >= 0 && dedicated_helper_idx_ < 3 &&
        helper_dev_[(size_t) dedicated_helper_idx_] >= 0 && src_ != nullptr && !helper_ranked_.empty();
    if (!structurally_lendable) {
        code_out = "refused";
        err = "HELPER: no lendable dedicated helper GPU configured";
        return false;
    }
    if (helper_broken_) {
        code_out = "unknown";
        err = "HELPER: helper GPU is isolated after prior drain failure";
        return false;
    }

    const size_t idx = (size_t) dedicated_helper_idx_;
    const int hdev = helper_dev_[idx];
    auto read_hfree_mib = [&]() -> int64_t {
        size_t hf = 0, ht = 0;
        const OnDevice od(hdev);
        (void) strata::gpu::mem_info(&hf, &ht);
        return (int64_t) (hf >> 20);
    };

    // Settle any pending async adaptive-tier swaps across the entire chain before detaching or rebuilding claimed
    // (v5 §3.4).
    for (PlainModel* st : chain()) {
        if (!st->settle_swaps(true, err)) {
            helper_broken_ = true;
            code_out = "unknown";
            return false;
        }
    }

    if (!want_on) {
        if (!helper_open_ && helpers_[idx] == nullptr) {
            status_out = "off";
            free_mib_out = read_hfree_mib();
            return true;
        }
        // Detach all published references first, moving ownership to a local temporary before checked drain_and_close.
        for (PlainModel* st : chain()) {
            st->disp_.remote_count = 0;
            for (int r = 0; r < 3; ++r) st->disp_.remote[r] = nullptr;
        }
        std::unique_ptr<RemoteExperts> tmp = std::move(helpers_[idx]);
        bool ok = true;
        if (tmp) ok = tmp->drain_and_close(err);
        if (!ok) {
            helper_broken_ = true;
            helper_open_ = false;
            code_out = "unknown";
            return false;
        }
        helper_open_ = false;
        status_out = "off";
        experts_out = 0;
        held_mib_out = 0;
        free_mib_out = read_hfree_mib();
        return true;
    }

    // want_on == true
    if (helper_open_ && helpers_[idx] != nullptr && helpers_[idx]->device() >= 0 && helpers_[idx]->resident() > 0) {
        status_out = "open";
        experts_out = helpers_[idx]->resident();
        const uint64_t hb = helpers_[idx]->device_bytes();
        held_mib_out = (int64_t) ((hb + (1ull << 20) - 1ull) >> 20);
        free_mib_out = read_hfree_mib();
        return true;
    }

    const int64_t L = n_moe_;
    const int64_t E = spec_.n_expert;
    if (L <= 0 || E <= 0) {
        code_out = "error";
        err = "HELPER on: invalid MoE geometry";
        return false;
    }
    std::vector<uint8_t> claimed((size_t) (L * E), 0);
    for (PlainModel* st : chain()) {
        for (size_t i = 0; i < st->res_.size() && i < claimed.size(); ++i) {
            if (st->res_[i] >= 0) claimed[i] = 1;
        }
    }
    bool no_room = false;
    auto h = std::make_unique<RemoteExperts>();
    if (!h->open(hdev, helper_slot_cap_, L, E, helper_ranked_, cache_, *src_, claimed, err, /*fit=*/true,
                 opt_.max_t, (int) moe_k(), 0, &no_room)) {
        helper_open_ = false;
        if (no_room) {
            err.clear();
            status_out = "no_room";
            experts_out = 0;
            held_mib_out = 0;
            free_mib_out = read_hfree_mib();
            return true;
        }
        code_out = "error";
        return false;
    }

    helpers_[idx] = std::move(h);
    for (PlainModel* st : chain()) {
        st->disp_.remote[0] = helpers_[idx].get();
        st->disp_.remote_count = 1;
    }
    helper_open_ = true;
    status_out = "open";
    experts_out = helpers_[idx]->resident();
    const uint64_t hb = helpers_[idx]->device_bytes();
    held_mib_out = (int64_t) ((hb + (1ull << 20) - 1ull) >> 20);
    free_mib_out = read_hfree_mib();
    return true;
}

void PlainModel::finish_experts() {
    if (dense_) {   // no experts: every stage's weights in its VRAM
        for (PlainModel* st : chain())
            std::fprintf(stderr, "xestrata plain: a dense model, every weight in VRAM, %lld MiB free after it, prompt "
                                 "chunks of %lld tokens\n", (long long) (st->free_b_ >> 20), (long long) st->opt_.prompt_chunk);
        return;
    }
    const int64_t E = spec_.n_expert;
    if (auto* gguf = dynamic_cast<GgufExpertSource*>(src_); gguf != nullptr) {
        std::vector<uint8_t> in_vram((size_t) (n_moe_ * E), 0);
        std::vector<uint8_t> queued((size_t) (n_moe_ * E), 0);
        for (PlainModel* st : chain())
            for (int64_t l : st->moe_local_)
                for (int64_t e = 0; e < E; ++e)
                    if (st->res_[(size_t) (l * E + e)] >= 0) in_vram[(size_t) (l * E + e)] = 1;
        std::vector<std::pair<int64_t, int64_t>> miss;
        auto push_miss = [&](int64_t l, int64_t e) {
            if (l < 0 || l >= n_moe_ || e < 0 || e >= E) return;
            const size_t idx = (size_t) (l * E + e);
            if (in_vram[idx] != 0 || queued[idx] != 0) return;
            queued[idx] = 1;
            miss.emplace_back(l, e);
        };
        for (const auto& [l, e] : prior_) push_miss(l, e);
        for (int64_t e = 0; e < E; ++e)
            for (int64_t l = 0; l < n_moe_; ++l) push_miss(l, e);
        const size_t n_true_miss = miss.size();
        if (lend_from_ >= 0) {
            for (int64_t l : moe_local_)
                for (int64_t e = 0; e < E; ++e)
                    if (const int32_t sl = res_[(size_t) (l * E + e)]; sl >= lend_from_)
                        miss.emplace_back(l, e);
        }
        uint64_t cap = 0;
        const char* mv = strata::env_get("MIRROR_MIB");
        if (mv != nullptr && mv[0] != '\0') {
            const long long mib = std::strtoll(mv, nullptr, 10);
            cap = mib > 0 ? (uint64_t) mib << 20 : 0;
        } else if (!integrated_gpu(Runtime::get().device())) {
            detail::HostMemory hm;
            uint64_t auto_headroom = 8ull << 30;
            for (PlainModel* st : chain())
                if (st->level_zero_) auto_headroom += st->total_b_ / 2;
            const uint64_t headroom = detail::ram_headroom(auto_headroom);
            if (headroom != auto_headroom)
                std::fprintf(stderr, "xestrata plain: RAM headroom %.2f GiB (auto %.2f GiB)\n",
                             (double) headroom / 1073741824.0, (double) auto_headroom / 1073741824.0);
            if (detail::host_available_memory(hm)) {
                const uint64_t cma = strata::platform::cma_free_bytes();
                const uint64_t avail = std::min(hm.available - std::min(hm.available, cma), hm.cgroup_limit);
                cap = avail > headroom ? avail - headroom : 0;
            }
        }
        if (!miss.empty() && cap > 0) {
            std::string merr;
            const auto tm = std::chrono::steady_clock::now();
            const int64_t got = gguf->mirror(miss, cap, 8, merr);
            if (got < 0) {
                std::fprintf(stderr, "xestrata plain: mirroring experts outside VRAM: %s (read from GGUF)\n",
                             merr.c_str());
            } else if (got > 0) {
                std::fprintf(stderr, "xestrata plain: %lld of %zu experts outside VRAM (+ %zu lent) mirrored in pinned "
                                     "host memory (%.2f GiB, %.1f s)\n",
                             (long long) got, n_true_miss, miss.size() - n_true_miss,
                             (double) gguf->mirrored_bytes() / 1073741824.0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - tm).count());
                if (res_d_ != nullptr) {
                    std::vector<unsigned long long> tab((size_t) (n_moe_ * E), 0ull);
                    bool any_readable = false;
                    for (int64_t l = 0; l < n_moe_; ++l)
                        for (int64_t e = 0; e < E; ++e) {
                            const unsigned long long addr = gguf->mirror_address(l, e);
                            if (addr != 0ull && strata::gpu::kernels_read_host(reinterpret_cast<const void*>(addr))) {
                                tab[(size_t) (l * E + e)] = addr;
                                any_readable = true;
                            }
                        }
                    if (any_readable) {
                        void* td = nullptr;
                        if (strata::gpu::alloc_device(&td, tab.size() * sizeof(unsigned long long)) &&
                            strata::gpu::copy(td, tab.data(), tab.size() * sizeof(unsigned long long))) {
                            allocs_.push_back(td);
                            mirror_table_d_ = static_cast<unsigned long long*>(td);
                            k::resident_plan_set_mirror(res_d_, mirror_table_d_, nullptr,
                                                        static_cast<long long>(n_moe_) * static_cast<long long>(E));
                        } else if (td != nullptr) {
                            strata::gpu::free(td);
                        }
                    }
                }
            }
        }
    } else if (auto* file = dynamic_cast<FileExpertSource*>(src_);
               file != nullptr && !in_ram_ && (!opt_.mmap_experts || opt_.resident_gib != 0)) {
        std::vector<std::pair<int32_t, int32_t>> held, others;
        std::vector<int32_t> slots;
        uint64_t headroom = 8ull << 30;
        for (PlainModel* st : chain()) {
            for (int64_t l : st->moe_local_)
                for (int64_t e = 0; e < E; ++e)
                    if (const int32_t r = st->res_[(size_t) (l * E + e)]; r >= 0) {
                        if (st == this) {
                            held.emplace_back((int32_t) l, (int32_t) e);
                            slots.push_back(r);
                        } else {
                            others.emplace_back((int32_t) l, (int32_t) e);
                        }
                    }
            if (st->level_zero_) headroom += st->total_b_ / 2;
        }
        // and a fifth of the RAM (up to 16 GiB) on a PC whose GPUs are not Level Zero ones: GLM-5.3-Flash UD-IQ1_S's
        // 53 GiB copy beside 8 GiB on a 62.7 GiB PC went into swap and the GPU's next wait never returned (RX 9060 XT,
        // ROCm 7.14, five starts, 2026-10-20); with 12 GiB more it ran (41 GiB copied, decode 2.6 tok/s).  Why the swap
        // with 8 GiB left is not known: dropping the files' cache before and during the copy changed nothing.
        if (!level_zero_)
            headroom += std::min<uint64_t>(strata::platform::total_physical_memory() / 5, 16ull << 30);
        const uint64_t auto_headroom = headroom;
        headroom = detail::ram_headroom(headroom);   // --ram-reserve-mib / XESTRATA_RAM_HEADROOM_MIB
        if (headroom != auto_headroom)
            std::fprintf(stderr, "xestrata plain: RAM headroom %.2f GiB (auto %.2f GiB)\n",
                         (double) headroom / 1073741824.0, (double) auto_headroom / 1073741824.0);
        // the order the RAM takes them in: the profile's, else each layer's experts in turn
        std::vector<std::pair<int32_t, int32_t>> order = prior_;
        if (order.empty())
            for (int32_t e = 0; e < (int32_t) E; ++e)
                for (int32_t l = 0; l < (int32_t) n_moe_; ++l) order.emplace_back(l, e);
        // STRATA_RESIDENT_PIN=0: never page-locked, 1: always; else as the RAM allows (#11), as generate.cpp
        using Pin = FileExpertSource::Pin;
        const char* pin_env = strata::env_get("RESIDENT_PIN");
        const Pin pin = opt_.resident_pageable || (pin_env != nullptr && std::strcmp(pin_env, "0") == 0) ? Pin::off
                        : pin_env != nullptr && std::strcmp(pin_env, "1") == 0                          ? Pin::on
                                                                                                         : Pin::automatic;
        std::string why;
        // --resident-budget-gib: at most that much, still within what the RAM allows
        const uint64_t budget = opt_.resident_gib > 0 ? (uint64_t) (opt_.resident_gib * 1073741824.0)
                                                      : FileExpertSource::kResidentWhatFits;
#if defined(_WIN32)
        if (!file->unbuffered()) {
            std::string uwhy;
            if (file->begin_startup_unbuffered(uwhy))
                std::fprintf(stderr, "xestrata plain: RAM copy reads unbuffered (%s)\n", uwhy.c_str());
        }
#endif
        bool comp_ok = file->pin_complement(n_slots_, held, slots, why, pin, others, lend_from_, headroom, budget, &order);
        if (!comp_ok && pin != Pin::off && startup_retry_enabled()) {
            const uint64_t relaxed_budget = (budget > 0 && budget != FileExpertSource::kResidentWhatFits)
                                                ? (budget / 2)
                                                : FileExpertSource::kResidentWhatFits;
            std::fprintf(stderr,
                         "xestrata plain: pinned resident complement failed (%s); retrying pageable with relaxed budget\n",
                         why.c_str());
            why.clear();
            comp_ok = file->pin_complement(n_slots_, held, slots, why, Pin::off, others, lend_from_, headroom,
                                           relaxed_budget, &order);
        }
        if (!comp_ok) {
            std::fprintf(stderr, "xestrata plain: the experts outside the VRAM tier do not fit in RAM (%s): read in "
                                 "place\n", why.c_str());
        } else {
            if (opt_.adapt_every > 0 && opt_.adapt_swaps > 0 && !file->reserve_exchanges(opt_.adapt_swaps, why))
                std::fprintf(stderr, "xestrata plain: no exchange buffers (%s): an expert the adaptive tier evicts is "
                                     "read in place after\n", why.c_str());
            std::fprintf(stderr, "xestrata plain: the experts outside the VRAM tier in RAM: %.2f GiB (%lld experts%s)\n",
                         (double) file->resident_bytes() / 1073741824.0, (long long) file->resident_count(),
                         file->complement_pinned() ? ", pinned" : "");
            for (PlainModel* st : chain()) st->complement_ = file;
        }
#if defined(_WIN32)
        {
            std::string ewhy;
            if (!file->end_startup_unbuffered(ewhy))
                std::fprintf(stderr, "xestrata plain: startup unbuffered end: %s\n", ewhy.c_str());
        }
#endif
    }
    // a later stage's GPU copies from the root's RAM copy as from its own pinned memory once it is registered there.
    // Where it cannot be (one maker's pinned host memory on another's GPU: the B70's on the RTX 4070), each copy is a
    // pageable one that the host waits for, and that stage's tier keeps what the profile filled: its adaptive rounds
    // took GLM-5.3-Flash's decode from 14.8 to 12.6 tok/s (B70 + 4070, 2026-10-20)
    for (auto& st : next_) {
        std::string why;
        if (!src_->register_on(st->dev_, why)) {
            // no round fills it then: without a profile, its free slots take each layer's first experts now (an empty
            // tier left the RTX 4070's 21 layers of Qwen3.6-35B-A3B to the CPU: 72.1 against 188.8 tok/s, 2026-11-01)
            st->disp_.usage.clear();
            std::vector<std::pair<int64_t, int32_t>> want;
            for (int64_t l : st->moe_local_)
                for (int32_t e = 0; e < (int32_t) E; ++e) want.emplace_back(l, e);
            int64_t filled = 0;
            std::string ferr;
            const OnDevice on(st->dev_);
            const bool ok = st->fill_tier(want, filled, ferr);
            std::fprintf(stderr, "xestrata plain: %s: %s's copies from RAM are pageable, its VRAM tier stays as it is "
                                 "filled now (%lld experts%s)\n", why.c_str(), strata::gpu::device_name(st->dev_).c_str(),
                         (long long) filled, ok ? "" : ("; " + ferr).c_str());
        }
    }
    for (PlainModel* st : chain()) {   // the GPU reads its share of the misses from the pinned RAM
        const OnDevice on(st->dev_);
        const auto* gguf_mirror = dynamic_cast<const GgufExpertSource*>(src_);
        const bool gguf_can_pcie = gguf_mirror != nullptr && gguf_mirror->mirrored_bytes() > 0 &&
                                   (st == this || gguf_mirror->registered_on(st->dev_));
        if ((st->complement_ != nullptr && st->complement_->complement_pinned()) || (in_ram_ && st != this) ||
            gguf_can_pcie)
            st->pinned_split();
    }
    ram_adapt2_.init_from_env();
    if (!opt_.cpu && n_moe_ > 0 && opt_.batch_slots <= 0) {
        std::vector<int> fs_devs;
        std::vector<int> fs_card((size_t) n_moe_, 0);
        const auto ch = chain();
        for (size_t ci = 0; ci < ch.size(); ++ci) {
            fs_devs.push_back(ch[ci]->dev_);
            for (int64_t l : ch[ci]->moe_local_)
                if (l >= 0 && l < n_moe_) fs_card[(size_t) l] = (int) ci;
        }
        fs_swap_.reset(foresight_swap_from_env(n_moe_, E, fs_card, fs_devs));
        if (fs_swap_) {
            for (PlainModel* st : ch) st->disp_.fs = fs_swap_.get();
            if (complement_ != nullptr) complement_->set_foresight_swap(fs_swap_.get());
        }
    }
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        std::fprintf(stderr, "xestrata plain: %lld MoE layers x %lld experts, %lld VRAM slots (%lld a layer, %.2f GiB), "
                             "%d CPU workers, %lld MiB free before the tier\n",
                     (long long) st->moe_local_.size(), (long long) E, (long long) st->n_slots_,
                     (long long) (st->moe_local_.empty() ? 0 : st->n_slots_ / (int64_t) st->moe_local_.size()),
                     (double) st->cache_.bytes() / 1073741824.0, st->pool_->workers(), (long long) (st->free_b_ >> 20));
    }
}

int64_t PlainModel::resident() const {
    if (ernie_) return ernie_resident();
    if (loop_) return loop_resident();
    int64_t n = 0;
    for (int32_t r : res_) n += r >= 0;
    for (const auto& st : next_) n += st->resident();
    return n;
}

std::vector<int> PlainModel::pool_worker_cpus() const {
    if (pool_ != nullptr) return pool_->worker_cpus();
    if (cpu_ != nullptr) return cpu_->worker_cpus();
    if (cpu_tail_ != nullptr) return cpu_tail_->worker_cpus();
    return {};
}

const char* PlainModel::experts_ram() const {
    if (ernie_) return ernie_experts_ram() > 0 ? "resident" : "none";
    if (dense_) return "none";
    if (in_ram_) return "arena";
    if (complement_ != nullptr && complement_->resident_count() > 0) return "resident";
    if (const auto* gguf = dynamic_cast<const GgufExpertSource*>(src_); gguf != nullptr && gguf->mirrored_bytes() > 0)
        return "resident";
    return "none";
}

uint64_t PlainModel::experts_ram_bytes() const {
    if (ernie_) return ernie_experts_ram_bytes();
    if (dense_) return 0;
    if (in_ram_) return (uint64_t) k::cpu::expert_layout().total;
    if (complement_ != nullptr) return (uint64_t) complement_->resident_bytes();
    if (const auto* gguf = dynamic_cast<const GgufExpertSource*>(src_); gguf != nullptr)
        return gguf->mirrored_bytes();
    return 0;
}

int64_t PlainModel::slots() const {
    if (ernie_) return ernie_slots();
    if (loop_) return loop_slots();
    int64_t n = cache_.slots();   // the live ones: --vram-elastic's shrinks give the tail back
    for (const auto& st : next_) n += st->slots();
    return n;
}

int64_t PlainModel::hits() const {
    if (ernie_) return ernie_hits();
    if (loop_) return loop_hits();
    int64_t n = disp_.cache_hits;
    for (const auto& st : next_) n += st->hits();
    return n;
}

int64_t PlainModel::misses() const {
    if (ernie_) return ernie_misses();
    if (loop_) return loop_misses();
    int64_t n = disp_.cache_refused;
    for (const auto& st : next_) n += st->misses();
    return n;
}

int64_t PlainModel::swaps() const {
    if (ernie_) return ernie_swaps();
    if (loop_) return loop_swaps();
    int64_t n = swaps_total_;
    for (const auto& st : next_) n += st->swaps();
    return n;
}

PlainModel::KvPtrs PlainModel::kv_ptrs(size_t a, int slot) const {
    KvPtrs p;
    if (slot >= 0) {
        const SlotSession& ss = bslots_[(size_t) slot];
        p = {ss.k_pool[a], ss.v_pool[a], ss.k_scale[a], ss.v_scale[a], ss.k_q[a], ss.v_q[a], ss.k_q4[a], ss.v_q4[a],
             ss.k_tc[a], ss.v_tc[a], ss.tc_ring[a], ss.k_i4r[a], ss.v_i4r[a], ss.k_sink[a], ss.v_sink[a]};
    } else if (decode_boost_active_ && kv_streamed(a) && a < boost_kv_.size()) {
        p = boost_kv_[a];
    } else {
        p = {k_pool_[a], v_pool_[a], k_scale_[a], v_scale_[a], k_q_[a], v_q_[a], k_q4_[a], v_q4_[a], k_tc_[a],
             v_tc_[a], tc_ring_[a], k_i4r_[a], v_i4r_[a], k_sink_[a], v_sink_[a]};
    }
    return p;
}

void PlainModel::init_decode_kv_boost() {
    boost_kv_.clear();
    boost_stream_table_ = nullptr;
    boost_slots_ = 0;
    boost_cells_ = 0;
    decode_boost_active_ = false;
    if (strata::env_auto("REUSE_PREFILL_VRAM") == 0) return;
    if (kv_stream_slots_ <= 0 || kv_split_cpu_ || opt_.batch_slots > 0 || glm_ || ernie_ || loop_ || opt_.encoder ||
        opt_.kv_tcq != 0 || prompt_dev_.at.empty() || prompt_dev_.at.size() != prompt_dev_.bytes.size()) {
        return;
    }
    std::vector<size_t> streamed;
    for (size_t a = 0; a < k_pool_.size(); ++a) {
        if (kv_streamed(a)) streamed.push_back(a);
    }
    if (streamed.empty()) return;
    const k::QsaShapes qs = attn_shapes();
    const size_t HD = (size_t) qs.head_dim;
    const size_t cpp = (size_t) (qs.n_head_kv * qs.page_size);
    const size_t p_i4k = opt_.kv_i4r != 0 ? cpp * (size_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, false) : 0;
    const size_t p_i4v = opt_.kv_i4r != 0 ? cpp * (size_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, true) : 0;
    const size_t p_q4 = cpp * (size_t) k::kv_q4_bytes_per_head((int) HD);
    const size_t p_codes = cpp * HD;
    const size_t p_scales = cpp * (HD / k::KV_Q8_GROUP) * 2;
    const size_t p_f16 = cpp * HD * 2;
    auto align256 = [](uint64_t n) -> uint64_t { return (n + 255u) & ~uint64_t{255u}; };
    auto try_pack = [&](int64_t slots, std::vector<KvPtrs>* out, uint64_t* used_bytes) -> bool {
        std::vector<uint64_t> cursors(prompt_dev_.at.size(), 0);
        auto take = [&](uint64_t nbytes) -> uint8_t* {
            const uint64_t need = align256(nbytes);
            for (size_t i = 0; i < prompt_dev_.at.size(); ++i) {
                if (cursors[i] + need <= prompt_dev_.bytes[i]) {
                    uint8_t* ptr = prompt_dev_.at[i] + cursors[i];
                    cursors[i] += need;
                    return ptr;
                }
            }
            return nullptr;
        };
        if (out != nullptr) out->assign(k_pool_.size(), KvPtrs{});
        for (size_t a : streamed) {
            KvPtrs kp{};
            kp.k_sink = k_sink_[a];
            kp.v_sink = v_sink_[a];
            if (opt_.kv_i4r != 0) {
                kp.k_i4r = take((uint64_t) slots * p_i4k);
                kp.v_i4r = take((uint64_t) slots * p_i4v);
                if (!kp.k_i4r || !kp.v_i4r) return false;
            } else if (opt_.kv_q4 == 1) {
                kp.k_q4 = take((uint64_t) slots * p_q4);
                kp.v_q4 = take((uint64_t) slots * p_q4);
                if (!kp.k_q4 || !kp.v_q4) return false;
            } else if (opt_.kv_q4 == 2) {
                kp.k_q = reinterpret_cast<int8_t*>(take((uint64_t) slots * p_codes));
                kp.k_scale = reinterpret_cast<uint16_t*>(take((uint64_t) slots * p_scales));
                kp.v_q4 = take((uint64_t) slots * p_q4);
                if (!kp.k_q || !kp.k_scale || !kp.v_q4) return false;
            } else if (opt_.kv_int8) {
                kp.k_q = reinterpret_cast<int8_t*>(take((uint64_t) slots * p_codes));
                kp.v_q = reinterpret_cast<int8_t*>(take((uint64_t) slots * p_codes));
                kp.k_scale = reinterpret_cast<uint16_t*>(take((uint64_t) slots * p_scales));
                kp.v_scale = reinterpret_cast<uint16_t*>(take((uint64_t) slots * p_scales));
                if (!kp.k_q || !kp.v_q || !kp.k_scale || !kp.v_scale) return false;
            } else {
                kp.k_pool = reinterpret_cast<uint16_t*>(take((uint64_t) slots * p_f16));
                kp.v_pool = reinterpret_cast<uint16_t*>(take((uint64_t) slots * p_f16));
                if (!kp.k_pool || !kp.v_pool) return false;
            }
            if (out != nullptr) (*out)[a] = kp;
        }
        if (used_bytes != nullptr) {
            uint64_t tot = 0;
            for (uint64_t c : cursors) tot += c;
            *used_bytes = tot;
        }
        return true;
    };
    int64_t lo = kv_stream_slots_ + 16, hi = n_pages_, best = 0;
    if (lo > hi) return;
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (try_pack(mid, nullptr, nullptr)) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    if (best <= kv_stream_slots_) return;
    uint64_t used_b = 0;
    std::vector<KvPtrs> carved;
    if (!try_pack(best, &carved, &used_b)) return;
    std::vector<int32_t> tbl((size_t) n_pages_);
    for (int64_t i = 0; i < n_pages_; ++i) tbl[(size_t) i] = (int32_t) (i % best);
    if (!strata::gpu::alloc_device((void**) &boost_stream_table_, tbl.size() * sizeof(int32_t)) ||
        !strata::gpu::copy(boost_stream_table_, tbl.data(), tbl.size() * sizeof(int32_t))) {
        if (boost_stream_table_ != nullptr) {
            strata::gpu::free(boost_stream_table_);
            boost_stream_table_ = nullptr;
        }
        return;
    }
    allocs_.push_back(boost_stream_table_);
    boost_kv_ = std::move(carved);
    boost_slots_ = best;
    boost_cells_ = best >= n_pages_ ? opt_.max_cells
                                    : std::max<int64_t>(kv_resident_cells_, best * qs.page_size - opt_.max_t);
    decode_boost_active_ = true;
    std::fprintf(stderr,
                 "xestrata plain: decode KV boost active (%lld -> %lld resident cells/layer reusing %.0f MiB idle "
                 "prefill scratch)\n",
                 (long long) kv_resident_cells_, (long long) boost_cells_, (double) used_b / 1048576.0);
}

void PlainModel::activate_decode_kv_boost(int64_t upto_pos) {
    if (boost_slots_ <= 0 || decode_boost_active_) return;
    decode_boost_active_ = true;
    if (upto_pos <= 0) return;
    const k::QsaShapes qs = attn_shapes();
    const int64_t pages = std::min<int64_t>(n_pages_, (upto_pos + qs.page_size - 1) / qs.page_size);
    const int64_t b0 = std::max<int64_t>(0, pages - boost_slots_);
    const int fmt = opt_.kv_i4r == 4 ? k::kKvI4r : opt_.kv_i4r == 6 ? k::kKvI6r
                  : opt_.kv_i4r == 5 ? k::kKvK5v4
                  : opt_.kv_q4 == 1 ? k::kKvQ4 : opt_.kv_q4 == 2 ? k::kKvHybrid
                  : opt_.kv_int8 ? k::kKvInt8 : k::kKvF16;
    for (size_t a = 0; a < k_pool_.size(); ++a) {
        if (kv_streamed(a)) k::kv_ring_restore(kv_pools(a), kv_host_[a], fmt, b0, pages, boost_slots_, qs, cs_);
    }
    (void) strata::gpu::stream_sync(cs_);
}

k::QsaAttnPools PlainModel::kv_pools(size_t a, int slot) const {
    const KvPtrs p = kv_ptrs(a, slot);
    k::QsaAttnPools pools;
    pools.k_pool = p.k_pool;
    pools.v_pool = p.v_pool;
    pools.k_q = p.k_q;
    pools.v_q = p.v_q;
    pools.k_scale = p.k_scale;
    pools.v_scale = p.v_scale;
    pools.k_q4 = p.k_q4;
    pools.v_q4 = p.v_q4;
    pools.k_tc = p.k_tc;
    pools.v_tc = p.v_tc;
    pools.tc_bits = opt_.kv_tcq;
    pools.tc_ring = p.tc_ring;
    pools.tc_ring_kv = (int) attn_shapes().n_head_kv;
    pools.k_i4r = p.k_i4r;
    pools.v_i4r = p.v_i4r;
    pools.i4r_bits = opt_.kv_i4r;
    pools.k_sink = p.k_sink;
    pools.v_sink = p.v_sink;
    pools.kv_sink_tokens = (pools.k_sink != nullptr && pools.v_sink != nullptr) ? k::kv_sink_tokens() : 0;
    pools.page_table = table_of(a);   // the identity (a ring's for a sliding-window layer): a slot's pools have the
                                      // live session's shape
    if (slot < 0 && kv_streamed(a)) {   // the streamed layer: the host copy and the trailing cells the ring holds
        pools.host = kv_host_[a];
        pools.resident = (int32_t) active_kv_resident_cells();
        pools.sparse_host = sparse_qsa_;
    }
    if (slot < 0 && tree_cur_ != nullptr && tree_mask_dev_ != nullptr) {
        pools.tree_mask = tree_mask_dev_;
        pools.tree_pos0 = tree_pos0_;
    }
    return pools;
}

std::vector<PlainModel::StatePart> PlainModel::kv_planes(size_t a, int slot, size_t cells) const {
    const KvPtrs p = kv_ptrs(a, slot);
    const size_t HD = (size_t) attn_shapes().head_dim;
    const size_t codes = cells * HD, scales = cells * (HD / k::KV_Q8_GROUP) * 2,
                 q4 = cells * (size_t) k::kv_q4_bytes_per_head((int) HD),
                 tc = cells * (size_t) k::kv_tcq_bytes_per_head((int) HD, opt_.kv_tcq),
                 i4k = opt_.kv_i4r != 0 ? cells * (size_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, false) : 0,
                 i4v = opt_.kv_i4r != 0 ? cells * (size_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, true) : 0;
    std::vector<StatePart> v;
    if (p.k_i4r != nullptr) {
        v = {{p.k_i4r, i4k}, {p.v_i4r, i4v}};
        if (p.k_sink != nullptr && p.v_sink != nullptr) {
            const size_t sb =
                (size_t) k::kv_sink_plane_bytes(attn_shapes().n_head_kv, (int64_t) HD, k::kv_sink_tokens());
            v.push_back({p.k_sink, sb});
            v.push_back({p.v_sink, sb});
        }
    } else if (p.k_tc != nullptr) {
        v = {{p.k_tc, tc}, {p.v_tc, tc}};
        if (p.tc_ring != nullptr)   // the whole ring and its coded bound, whatever the cells
            v.push_back({p.tc_ring, k::kv_tcq_ring_bytes((int) HD, (int) attn_shapes().n_head_kv)});
    }
    else if (p.k_pool != nullptr) v = {{p.k_pool, codes * 2, 2}, {p.v_pool, codes * 2, 2}};
    else if (p.k_q4 != nullptr) v = {{p.k_q4, q4}, {p.v_q4, q4}};
    else if (p.v_q4 != nullptr) v = {{p.k_q, codes}, {p.k_scale, scales}, {p.v_q4, q4}};
    else if (p.k_q != nullptr) v = {{p.k_q, codes}, {p.v_q, codes}, {p.k_scale, scales}, {p.v_scale, scales}};
    return v;
}

std::vector<PlainModel::StatePart> PlainModel::kv_host_planes(size_t a, size_t cells) const {
    const k::KvHostPools& h = kv_host_[a];
    const size_t HD = (size_t) attn_shapes().head_dim;
    const size_t codes = cells * HD, scales = cells * (HD / k::KV_Q8_GROUP) * 2,
                 q4 = cells * (size_t) k::kv_q4_bytes_per_head((int) HD),
                 i4k = opt_.kv_i4r != 0 ? cells * (size_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, false) : 0,
                 i4v = opt_.kv_i4r != 0 ? cells * (size_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, true) : 0;
    std::vector<StatePart> v;
    if (h.k_i4r != nullptr) v = {{h.k_i4r, i4k}, {h.v_i4r, i4v}};
    else if (h.k_pool != nullptr) v = {{h.k_pool, codes * 2, 2}, {h.v_pool, codes * 2, 2}};
    else if (h.k_q4 != nullptr) v = {{h.k_q4, q4}, {h.v_q4, q4}};
    else if (h.v_q4 != nullptr) v = {{h.k_q, codes}, {h.k_scale, scales}, {h.v_q4, q4}};
    else if (h.k_q != nullptr) v = {{h.k_q, codes}, {h.v_q, codes}, {h.k_scale, scales}, {h.v_scale, scales}};
    return v;
}

uint64_t PlainModel::kv_host_bytes() const {
    const k::QsaShapes qs = attn_shapes();
    const uint64_t HD = (uint64_t) qs.head_dim;
    const uint64_t pairs = (uint64_t) n_pages_ * qs.n_head_kv * qs.page_size;   // one layer, the whole context
    const uint64_t codes = pairs * HD, scales = pairs * (HD / k::KV_Q8_GROUP) * 2,
                   q4 = pairs * (uint64_t) k::kv_q4_bytes_per_head((int) HD);
    const uint64_t per = opt_.kv_i4r != 0 ? pairs * (k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, false) +
                                                k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, true))
                       : opt_.kv_q4 == 1 ? 2 * q4
                       : opt_.kv_q4 == 2 ? codes + scales + q4
                       : opt_.kv_int8 ? 2 * codes + 2 * scales : 4 * codes;
    uint64_t layers = 0;   // the attention layers that would stream: non-recurrent, non-sliding-window, and the MTP's
    for (int64_t l = 0; l < spec_.n_layer; ++l)
        if (!spec_.recurrent[(size_t) l] && !spec_.layer_swa(l)) ++layers;
    if (has_mtp_) ++layers;
    return per * layers;
}

// Does the whole context's K/V fit the remaining VRAM at the point resolve_kv_resident runs (all dense weights, head,
// MTP, Looped adapter, QSA indexers, GDN states and draft head are already allocated in VRAM and reflected in
// mem_info's free memory; only the elastic MoE expert tier and prompt scratch are allocated afterward)?
bool PlainModel::kv_resident_fits_vram() const {
    size_t f = 0, t = 0;
    {
        const OnDevice on(dev_);
        if (!strata::gpu::mem_info(&f, &t)) return true;   // unknown: the RAM rule alone decides
    }
    const uint64_t free_b = counted_free(f, f, opt_.vram_free_mib);
    const uint64_t reserve = opt_.reserve_mib >= 0
                                 ? (uint64_t) opt_.reserve_mib << 20
                                 : core::vram_room(t, /*parts*/ 1, kTierRoomLeast) + (1ull << 30);
    // the whole context's K/V of this stage's attention blocks (the MTP layer's too), as alloc_kv takes it
    const k::QsaShapes qs = attn_shapes();
    const uint64_t cells = (uint64_t) opt_.max_cells * (uint64_t) qs.n_head_kv;
    const uint64_t codes = cells * (size_t) qs.head_dim, scales = cells * ((size_t) qs.head_dim / k::KV_Q8_GROUP) * 2,
                   q4 = cells * (uint64_t) k::kv_q4_bytes_per_head((int) qs.head_dim);
    const uint64_t one = opt_.kv_i4r != 0 ? cells * (k::kv_i4r_plane_bytes_per_head((int) qs.head_dim, opt_.kv_i4r, false) +
                                                   k::kv_i4r_plane_bytes_per_head((int) qs.head_dim, opt_.kv_i4r, true))
                       : opt_.kv_q4 == 1 ? 2 * q4
                       : opt_.kv_q4 == 2 ? codes + scales + q4
                       : opt_.kv_int8 ? 2 * codes + 2 * scales : 4 * codes;
    uint64_t kv = 0;
    for (int64_t l = lb_; l < le_; ++l)
        if (blocks_[(size_t) l].attn >= 0 && !attn_swa_[(size_t) blocks_[(size_t) l].attn]) kv += one;
    if (has_mtp_ && !attn_swa_[(size_t) mtp_.attn]) kv += one;
    if (reserve + kv > free_b) return false;
    if (root_ == this && !opt_.split_at.empty() && split_devs_.size() >= opt_.split_at.size() + 1) {
        const int n_stages = static_cast<int>(opt_.split_at.size()) + 1;
        const int64_t phys_nl = loop_ad_.active ? loop_ad_.phys_layers : spec_.n_layer;
        const bool want_pl = model_mtp_ && opt_.pipeline_windows >= 2 && cpu_tail_ == nullptr;
        const int n_snap_est = (!glm_ && !want_pl) ? 0 : n_snap_;
        uint64_t fallback_per_layer_b = 0;
        if (st_dir_ != nullptr && le_ > lb_) {
            const OnDevice on(dev_);
            fallback_per_layer_b = strata::gpu::device_held() / static_cast<uint64_t>(le_ - lb_);
        }
        for (int si = 1; si < n_stages; ++si) {
            const size_t idx = static_cast<size_t>(si);
            const int64_t s_lb = opt_.split_at[idx - 1];
            const int64_t s_le = si + 1 < n_stages ? opt_.split_at[idx] : spec_.n_layer;
            const bool is_last = (si + 1 == n_stages);
            size_t sf = 0, st = 0;
            {
                const OnDevice on(split_devs_[idx]);
                if (!strata::gpu::mem_info(&sf, &st)) continue;
            }
            const int64_t res_mib_s = opt_.reserve_later_mib >= 0 ? opt_.reserve_later_mib : opt_.reserve_mib;
            const uint64_t s_res = res_mib_s >= 0 ? (static_cast<uint64_t>(res_mib_s) << 20)
                                                  : core::vram_room(st, /*parts*/ 1, kTierRoomLeast) + (1ull << 30);
            const uint64_t s_fixed = stage_fixed_non_kv_bytes(spec_, opt_, model_.get(), rad_.get(), yskn_.get(),
                                                              head_name(), dense_, model_mtp_, phys_nl, s_lb, s_le,
                                                              is_last, n_snap_est, fallback_per_layer_b);
            uint64_t s_kv = 0;
            for (int64_t l = s_lb; l < s_le; ++l)
                if (blocks_[static_cast<size_t>(l)].attn >= 0 && !spec_.layer_swa(l)) s_kv += one;
            if (is_last && model_mtp_) s_kv += one;
            if (s_res + s_fixed + s_kv > static_cast<uint64_t>(sf)) return false;
        }
    }
    return true;
}

bool PlainModel::resolve_kv_resident(std::string& err) {
    kv_resident_cells_ = 0;
    kv_split_cpu_ = false;
    int64_t kv_vram = opt_.kv_vram;
    if (kv_vram <= 0) {
        if (const char* e = strata::env_get("KV_VRAM")) {
            const long long v = std::strtoll(e, nullptr, 10);
            if (v > 0) kv_vram = v;
        }
    }
    if (glm_ || opt_.cpu || cpu_tail_ != nullptr || opt_.encoder || opt_.batch_slots > 0) {
        if ((opt_.kv_resident > 0 || kv_vram > 0) && first())
            std::fprintf(stderr, "xestrata plain: %s is off: %s\n", kv_vram > 0 ? "--kv-vram" : "--kv-resident",
                         glm_ ? "MLA/DSA caches stream with --kv-ram"
                              : opt_.encoder ? "an encoder reads no decode context"
                              : opt_.batch_slots > 0 ? "--batch" : "the CPU's forward");
        opt_.kv_resident = 0;
        opt_.kv_vram = 0;
        return true;
    }
    if (opt_.kv_tcq != 0) {   // the trellis-coded pools have no host copy (kv_q8.hpp)
        if ((opt_.kv_resident > 0 || kv_vram > 0) && first())
            std::fprintf(stderr, "xestrata plain: %s is off: the trellis-coded K/V (tcq4/tcq5) has no host copy\n",
                         kv_vram > 0 ? "--kv-vram" : "--kv-resident");
        opt_.kv_resident = 0;
        opt_.kv_vram = 0;
        return true;
    }
    if (kv_vram > 0) {
        const int64_t want = std::max<int64_t>(kv_vram, attn_shapes().page_size);
        opt_.kv_vram = want;
        opt_.kv_resident = want;
        kv_resident_cells_ = want;
        kv_split_cpu_ = true;
        return true;
    }
    int64_t want = opt_.kv_resident;
    if (want == 0) return true;
    if (want < 0) {   // auto: from 64K up, only where the resident K/V does not fit the GPU, and the RAM holds it
        if (opt_.max_cells < 65536) { opt_.kv_resident = 0; return true; }
        // the VRAM rule (2026-11-15): stream only where the resident K/V does not fit beside the model's own
        // weights -- auto_gpu_layers already planned the ring for a dense model (kv_stream_auto_); here, a MoE's
        // dense part and head (the expert tier is elastic: its partial residency on a small card is normal, not a
        // block pushed out).  Where the resident form fits, streaming measured 45-76% slower decode (B70, RTX 4070,
        // RX 9060 XT): it must not be the default there.  Qwen3.8's rule (29ad2c249) has no VRAM condition: its
        // QSA reads only the selected cells, so streaming costs it nothing.
        if (!kv_stream_auto_ && kv_resident_fits_vram()) { opt_.kv_resident = 0; return true; }
        uint64_t experts = 0;
        if (!dense_) {
            if (root_ == this) {   // the layout open_experts reads again (metadata only); the stages inherit it
                std::vector<int64_t> blocks;
                for (int64_t l = 0; l < spec_.n_layer; ++l)
                    if (spec_.layer_routes(l)) blocks.push_back(l);
                if (model_mtp_) blocks.push_back(spec_.n_layer);
                if (!expert_layout_from_gguf(opt_.gguf, blocks, spec_.n_expert, spec_.n_embd, spec_.n_ff_exp, err))
                    return false;
            }
            const auto& lay = k::cpu::expert_layout();
            experts = lay.total + lay.max_blob;
        }
        const uint64_t need = experts + (8ull << 30) + kv_host_bytes() + (1ull << 30);   // the arena's 8 GiB beside
        const auto avail = strata::core::available_host_bytes();
        if (!avail || *avail < need) {
            if (first())
                std::fprintf(stderr, "xestrata plain: KV streaming off: the experts and the KV host copy need %.1f GiB "
                                     "of RAM, %.1f GiB is available\n", (double) need / 1073741824.0,
                             avail ? (double) *avail / 1073741824.0 : 0.0);
            opt_.kv_resident = 0;
            return true;
        }
        want = 32768;   // the resident cells setup's --kv-resident 32768 keeps
    }
    want = std::max<int64_t>(want, attn_shapes().page_size);
    opt_.kv_resident = want;   // resolved: a layer split's stages inherit it
    kv_resident_cells_ = want;
    return true;
}

bool PlainModel::alloc_kv_host(size_t a, std::string& err) {
    const k::QsaShapes qs = attn_shapes();
    const size_t HD = (size_t) qs.head_dim;
    const size_t pairs = (size_t) (n_pages_ * qs.n_head_kv * qs.page_size);
    const size_t codes = pairs * HD, scales = pairs * (HD / k::KV_Q8_GROUP) * 2,
                 q4 = pairs * (size_t) k::kv_q4_bytes_per_head((int) HD),
                 i4k = opt_.kv_i4r != 0 ? pairs * (size_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, false) : 0,
                 i4v = opt_.kv_i4r != 0 ? pairs * (size_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, true) : 0;
    // One pinned block a layer, the pools its slices (Qwen3.8-Flash-Next's layer.cpp, the same form).
    const size_t bytes = (opt_.kv_i4r != 0 ? i4k + i4v
                        : opt_.kv_q4 == 1 ? 2 * q4
                        : opt_.kv_q4 == 2 ? codes + scales + q4
                        : opt_.kv_int8 ? 2 * codes + 2 * scales : 4 * codes) + size_t{4} * 256;
    void* hp = nullptr;
    void* dp = nullptr;
    if (!mapped(bytes, &hp, &dp)) { err = "plain model: no RAM for the streamed K/V host copy"; return false; }
    allocs_.push_back(hp);   // host USM, freed in the destructor (as --kv-ram's latent)
    uint8_t* cur = (uint8_t*) dp;
    uint64_t used = 0;
    auto take = [&](auto*& q, size_t n) {
        using P = std::remove_reference_t<decltype(q)>;
        q = (P) (cur + used);
        used = (used + n * sizeof(std::remove_pointer_t<P>) + 15) & ~(uint64_t) 15;
    };
    k::KvHostPools h;
    if (opt_.kv_i4r != 0) { take(h.k_i4r, i4k); take(h.v_i4r, i4v); h.i4r_bits = opt_.kv_i4r; }
    else if (opt_.kv_q4 == 1) { take(h.k_q4, q4); take(h.v_q4, q4); }
    else if (opt_.kv_q4 == 2) { take(h.k_q, codes); take(h.k_scale, scales / 2); take(h.v_q4, q4); }
    else if (opt_.kv_int8) { take(h.k_q, codes); take(h.v_q, codes); take(h.k_scale, scales / 2); take(h.v_scale, scales / 2); }
    else { take(h.k_pool, codes); take(h.v_pool, codes); }
    kv_host_[a] = h;
    return true;
}

bool PlainModel::alloc_kv(KvPtrs& p, size_t cells, bool vmm) {
    const size_t HD = (size_t) attn_shapes().head_dim;
    const size_t codes = cells * HD, scales = cells * (HD / k::KV_Q8_GROUP) * 2,
                 q4 = cells * (size_t) k::kv_q4_bytes_per_head((int) HD);
    bool ok = true;
    auto take = [&](auto*& q, size_t bytes) {
        if (!ok) return false;
        if (vmm) {   // --kv-grow: addresses for every cell, memory mapped later (kv_map)
            auto r = std::make_unique<VmmRange>();
            if (!r->reserve(bytes)) return ok = false;
            q = (std::remove_reference_t<decltype(q)>) r->base();
            kv_vmm_page_bytes_.push_back(bytes / (size_t) n_pages_);
            kv_vmm_.push_back(std::move(r));
            return true;
        }
        if (!strata::gpu::alloc_device(&q, bytes) || !strata::gpu::memset(q, 0, bytes)) return ok = false;
        allocs_.push_back(q);
        return true;
    };
    if (opt_.kv_i4r != 0) {
        const size_t i4k = cells * (size_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, false);
        const size_t i4v = cells * (size_t) k::kv_i4r_plane_bytes_per_head((int) HD, opt_.kv_i4r, true);
        take(p.k_i4r, i4k);
        take(p.v_i4r, i4v);
        // Configurable BF16 attention-sink planes (default 4, up to Sink-16) live outside --kv-grow VMM mapping.
        if (ok && k::kv_sink_enabled()) {
            const size_t sb =
                (size_t) k::kv_sink_plane_bytes(attn_shapes().n_head_kv, (int64_t) HD, k::kv_sink_tokens());
            if (!strata::gpu::alloc_device(&p.k_sink, sb) || !strata::gpu::memset(p.k_sink, 0, sb) ||
                !strata::gpu::alloc_device(&p.v_sink, sb) || !strata::gpu::memset(p.v_sink, 0, sb))
                return false;
            allocs_.push_back(p.k_sink);
            allocs_.push_back(p.v_sink);
        }
    } else if (opt_.kv_tcq != 0) {
        const size_t tc = cells * (size_t) k::kv_tcq_bytes_per_head((int) HD, opt_.kv_tcq);
        take(p.k_tc, tc);
        take(p.v_tc, tc);
        // the ring outside --kv-grow's mapping (which follows the cells): small and read by position
        const size_t ring = k::kv_tcq_ring_bytes((int) HD, (int) attn_shapes().n_head_kv);
        if (ok && tcq_defer_) {
            if (!strata::gpu::alloc_device(&p.tc_ring, ring) || !strata::gpu::memset(p.tc_ring, 0, ring)) return false;
            allocs_.push_back(p.tc_ring);
        }
    } else if (opt_.kv_q4 == 1) {
        take(p.k_q4, q4);
        take(p.v_q4, q4);
    } else if (opt_.kv_q4 == 2) {
        take(p.k_q, codes);
        take(p.k_scale, scales);
        take(p.v_q4, q4);
    } else if (opt_.kv_int8) {
        take(p.k_q, codes);
        take(p.v_q, codes);
        take(p.k_scale, scales);
        take(p.v_scale, scales);
    } else {
        take(p.k_pool, codes * 2);
        take(p.v_pool, codes * 2);
    }
    return ok;
}

bool PlainModel::kv_map(int64_t cells, std::string& err) {
    const k::QsaShapes qs = attn_shapes();
    const uint64_t G = vmm_granularity();
    const int64_t pages = (cells + qs.page_size - 1) / qs.page_size;
    for (size_t i = 0; i < kv_vmm_.size(); ++i) {
        VmmRange& r = *kv_vmm_[i];
        int64_t lo = 0;
        while (lo < r.chunks() && r.mapped(lo)) ++lo;
        const int64_t hi = std::min<int64_t>(r.chunks(), (int64_t) ((pages * kv_vmm_page_bytes_[i] + G - 1) / G));
        if (hi <= lo) continue;
        if (!kv_elastic_map(r, lo, hi, [] { return (VmmChunk) 0; })) {
            err = std::string("plain model: no VRAM for the K/V's ") + std::to_string((long long) cells) + " cells (" +
                  strata::gpu::last_error() + ")";
            return false;
        }
    }
    if (!strata::gpu::device_sync()) { err = std::string("plain model: ") + strata::gpu::last_error(); return false; }
    kv_cells_ = std::max(kv_cells_, std::min(cells, pages * qs.page_size));
    return true;
}

uint64_t PlainModel::kv_unmapped_reserve_bytes() const {
    if (kv_cells_ < 0 || kv_elastic_tier_ == 0) return 0;
    if (kv_elastic_tier_ == 1 || kv_elastic_tier_ == 2) {
        const uint64_t G = vmm_granularity();
        uint64_t b = 0;
        for (const auto& r : kv_vmm_) {
            b += (uint64_t) std::max<int64_t>(0, r->chunks() - r->mapped_count()) * G;
        }
        return b;
    }
    const k::QsaShapes qs = attn_shapes();
    const uint64_t cells_page = (uint64_t) qs.n_head_kv * (uint64_t) qs.page_size;
    const uint64_t hd = (uint64_t) qs.head_dim;
    const uint64_t codes = cells_page * hd, scales = cells_page * (hd / k::KV_Q8_GROUP) * 2,
                   q4 = cells_page * (uint64_t) k::kv_q4_bytes_per_head((int) hd);
    const uint64_t layer_page_b =
        opt_.kv_i4r != 0 ? cells_page * (k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, false) +
                                         k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, true))
        : opt_.kv_tcq != 0 ? 2 * cells_page * k::kv_tcq_bytes_per_head((int) hd, opt_.kv_tcq)
        : opt_.kv_q4 == 1 ? 2 * q4
        : opt_.kv_q4 == 2 ? codes + scales + q4
        : opt_.kv_int8 ? 2 * codes + 2 * scales : 4 * codes;
    uint64_t n_el = 0;
    for (bool on : kv_usm_attn_) if (on) ++n_el;
    const uint64_t rem_pages = (uint64_t) std::max<int64_t>(0, n_pages_ - kv_usm_pages_);
    return n_el * rem_pages * layer_page_b + (uint64_t) n_pages_ * layer_page_b;
}

bool PlainModel::kv_usm_resize(int64_t target_pages, std::string& err) {
    target_pages = std::clamp<int64_t>(target_pages, 1, n_pages_);
    if (target_pages == kv_usm_pages_) return true;
    if (!barrier_before_kv_mutate(err)) return false;
    if (!strata::gpu::device_sync()) {
        err = std::string("plain model: ") + strata::gpu::last_error();
        return false;
    }
    const k::QsaShapes qs = attn_shapes();
    const size_t cells_page = (size_t) (qs.n_head_kv * qs.page_size);
    const size_t hd = (size_t) qs.head_dim;
    const size_t codes_p = cells_page * hd, scales_p = cells_page * (hd / k::KV_Q8_GROUP) * 2,
                 q4_p = cells_page * (size_t) k::kv_q4_bytes_per_head((int) hd);
    auto resize_one = [&](auto*& ptr, size_t page_bytes) -> bool {
        if (ptr == nullptr) return true;
        const size_t old_b = (size_t) kv_usm_pages_ * page_bytes;
        const size_t new_b = (size_t) target_pages * page_bytes;
        void* np = nullptr;
        if (!strata::gpu::alloc_device(&np, new_b)) {
            err = std::string("plain model: no VRAM to resize K/V plane (") + strata::gpu::last_error() + ")";
            return false;
        }
        const size_t cp_b = std::min(old_b, new_b);
        if ((cp_b > 0 && !strata::gpu::copy(np, ptr, cp_b)) ||
            (new_b > cp_b && !strata::gpu::memset(static_cast<uint8_t*>(np) + cp_b, 0, new_b - cp_b))) {
            strata::gpu::free(np);
            err = std::string("plain model: K/V resize copy failed (") + strata::gpu::last_error() + ")";
            return false;
        }
        auto it = std::find(allocs_.begin(), allocs_.end(), static_cast<void*>(ptr));
        if (it != allocs_.end()) *it = np;
        else allocs_.push_back(np);
        strata::gpu::free(ptr);
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(np);
        return true;
    };
    for (size_t a = 0; a < k_pool_.size(); ++a) {
        if (a >= kv_usm_attn_.size() || !kv_usm_attn_[a]) continue;
        bool ok = true;
        if (opt_.kv_i4r != 0) {
            const size_t p_kb = cells_page * (size_t) k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, false);
            const size_t p_vb = cells_page * (size_t) k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, true);
            ok = resize_one(k_i4r_[a], p_kb) && resize_one(v_i4r_[a], p_vb);
        } else if (opt_.kv_tcq != 0) {
            const size_t p_b = cells_page * (size_t) k::kv_tcq_bytes_per_head((int) hd, opt_.kv_tcq);
            ok = resize_one(k_tc_[a], p_b) && resize_one(v_tc_[a], p_b);
        } else if (opt_.kv_q4 == 1) {
            ok = resize_one(k_q4_[a], q4_p) && resize_one(v_q4_[a], q4_p);
        } else if (opt_.kv_q4 == 2) {
            ok = resize_one(k_q_[a], codes_p) && resize_one(k_scale_[a], scales_p) && resize_one(v_q4_[a], q4_p);
        } else if (opt_.kv_int8) {
            ok = resize_one(k_q_[a], codes_p) && resize_one(v_q_[a], codes_p) &&
                 resize_one(k_scale_[a], scales_p) && resize_one(v_scale_[a], scales_p);
        } else {
            ok = resize_one(k_pool_[a], codes_p * 2) && resize_one(v_pool_[a], codes_p * 2);
        }
        if (!ok) {
            drop_all_window_graphs();
            strata::core::graph_epoch_bump();
            return false;
        }
    }
    if (!strata::gpu::device_sync()) {
        err = std::string("plain model: ") + strata::gpu::last_error();
        return false;
    }
    kv_usm_pages_ = target_pages;
    kv_cells_ = std::min<int64_t>(opt_.max_cells, target_pages * qs.page_size);
    drop_all_window_graphs();
    strata::core::graph_epoch_bump();
    return true;
}

// --kv-grow's steps (generate.cpp's): the K/V grows by whole 8,192 cells, and gives back what lies two steps past a
// request's need
constexpr int64_t kKvGrowStep = 8192;

bool PlainModel::kv_grow_to(int64_t cells, std::string& err) {
    if (kv_cells_ < 0 || cells <= kv_cells_) return true;
    const int64_t target = std::min<int64_t>(opt_.max_cells, kv_elastic_target(cells, kKvGrowStep));
    const k::QsaShapes qs = attn_shapes();
    const int64_t pages = std::min<int64_t>(n_pages_, (target + qs.page_size - 1) / qs.page_size);
    uint64_t need = 0;
    if (kv_elastic_tier_ == 3) {
        const uint64_t cells_page = (uint64_t) qs.n_head_kv * (uint64_t) qs.page_size;
        const uint64_t hd = (uint64_t) qs.head_dim;
        const uint64_t codes = cells_page * hd, scales = cells_page * (hd / k::KV_Q8_GROUP) * 2,
                       q4 = cells_page * (uint64_t) k::kv_q4_bytes_per_head((int) hd);
        const uint64_t layer_page_b =
            opt_.kv_i4r != 0 ? cells_page * (k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, false) +
                                             k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, true))
            : opt_.kv_tcq != 0 ? 2 * cells_page * k::kv_tcq_bytes_per_head((int) hd, opt_.kv_tcq)
            : opt_.kv_q4 == 1 ? 2 * q4
            : opt_.kv_q4 == 2 ? codes + scales + q4
            : opt_.kv_int8 ? 2 * codes + 2 * scales : 4 * codes;
        uint64_t n_el = 0;
        for (bool on : kv_usm_attn_) if (on) ++n_el;
        const uint64_t add_pages = (uint64_t) std::max<int64_t>(0, pages - kv_usm_pages_);
        need = n_el * add_pages * layer_page_b + (uint64_t) pages * (layer_page_b / 2 + 1);
    } else {
        const uint64_t G = vmm_granularity();
        for (size_t i = 0; i < kv_vmm_.size(); ++i) {
            const int64_t hi = std::min<int64_t>(kv_vmm_[i]->chunks(), (int64_t) ((pages * kv_vmm_page_bytes_[i] + G - 1) / G));
            need += (uint64_t) std::max<int64_t>(0, hi - kv_vmm_[i]->mapped_count()) * G;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (freeze_pool_) freeze_pool_->release_idle_vram();
    const int64_t slots0 = cache_.slots();
    if (cache_.elastic()) {   // the tier gives up its last segments/pieces for them, beside its usual reserve
        const int64_t reserve = opt_.reserve_mib >= 0 ? opt_.reserve_mib
                                                       : (int64_t) (core::vram_room(total_b_, 1, kTierRoomLeast) >> 20);
        std::string answer;
        if (!vram(reserve + (int64_t) (need >> 20) + 1, answer, err)) return false;
    }
    if (kv_elastic_tier_ == 3) {
        if (!kv_usm_resize(pages, err)) {
            if (conversation_park_vram_release_all() == 0 || !kv_usm_resize(pages, err)) return false;
        }
    } else {
        if (!kv_map(target, err)) {
            if (conversation_park_vram_release_all() == 0 || !kv_map(target, err)) return false;
        }
    }
    ++kv_layout_epoch_;
    short_prefill_graphs_.clear(cs_);
    std::fprintf(stderr, "xestrata plain: the K/V grown to %lld cells (%.2f GiB more); the expert tier %lld -> %lld slots, "
                         "in %.0f ms\n", (long long) kv_cells_, (double) need / 1073741824.0, (long long) slots0,
                 (long long) cache_.slots(),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

bool PlainModel::kv_trim(int64_t cells, int64_t hold, std::string& err) {
    if (kv_cells_ < 0) return true;
    const int64_t target = kv_elastic_target(std::max<int64_t>(cells, hold), kKvGrowStep);
    if (kv_cells_ < target + 2 * kKvGrowStep) return true;
    if (!advance_kv_generation(err)) return false;
    if (!settle_swaps(true, err)) return false;
    if (!strata::gpu::device_sync()) { err = std::string("plain model: ") + strata::gpu::last_error(); return false; }
    ++kv_layout_epoch_;
    short_prefill_graphs_.clear(cs_);
    const k::QsaShapes qs = attn_shapes();
    const int64_t pages = std::clamp<int64_t>((target + qs.page_size - 1) / qs.page_size, 1, n_pages_);
    const int64_t from = kv_cells_, slots0 = cache_.slots();
    if (kv_elastic_tier_ == 3) {
        if (!kv_usm_resize(pages, err)) return false;
    } else {
        const uint64_t G = vmm_granularity();
        for (size_t i = 0; i < kv_vmm_.size(); ++i) {
            VmmRange& r = *kv_vmm_[i];
            const int64_t keep = (int64_t) ((pages * kv_vmm_page_bytes_[i] + G - 1) / G);
            kv_elastic_unmap(r, keep, r.chunks(), [](VmmChunk h) { vmm_chunk_free(h); });
        }
        kv_cells_ = std::min<int64_t>(opt_.max_cells, pages * qs.page_size);
    }
    std::string answer;
    if (cache_.elastic() && !vram(-1, answer, err)) return false;   // the tier takes the VRAM back
    pcie_auto_.flush();
    std::fprintf(stderr, "xestrata plain: the K/V trimmed from %lld to %lld cells; the expert tier %lld -> %lld slots\n",
                 (long long) from, (long long) kv_cells_, (long long) slots0, (long long) cache_.slots());
    return true;
}

void PlainModel::kv_append_cells(size_t a, int slot, const int32_t* steps, int n, const float* kc, const float* vc,
                                 strata::gpu::Stream cs, const k::KvHostPools* stage, bool host_by_dma) {
    const KvPtrs p = kv_ptrs(a, slot);
    const k::QsaShapes qs = attn_shapes();
    const int row = (int) (qs.n_head_kv * qs.head_dim);
    // --kv-resident: the host copy gets every cell (the identity layout), the VRAM ring its resident pages, and the
    // prompt's staging pool its copy; the one shared append (kv_q8.hpp), so the cells are bit for bit a fully
    // resident layer's (the individual kv_append_* are its wrappers).  The trellis-coded pools have no host copy.
    const bool streamed = slot < 0 && kv_streamed(a) && !(host_by_dma && stage != nullptr);
    const k::KvHostPools host = streamed ? kv_host_[a] : k::KvHostPools{};
    auto base = [&]() {
        k::KvAppend ap;
        ap.step = steps; ap.step_stride = k::kStepCount; ap.cur_stride = row; ap.n_tok = n;
        ap.page_table = table_of(a);
        ap.k_pool = p.k_pool; ap.v_pool = p.v_pool;
        ap.k_q = p.k_q; ap.v_q = p.v_q; ap.k_scale = p.k_scale; ap.v_scale = p.v_scale;
        ap.k_q4 = p.k_q4; ap.v_q4 = p.v_q4;
        ap.k_i4r = p.k_i4r; ap.v_i4r = p.v_i4r; ap.i4r_bits = opt_.kv_i4r;
        ap.k_sink = p.k_sink; ap.v_sink = p.v_sink;
        return ap;
    };
    if (p.k_i4r != nullptr) {   // rotated midrise 4/6-bit (kv_i4r.hpp)
        k::KvAppend ap = base();
        ap.k = kc; ap.v = vc;
        ap.host = streamed ? &host : nullptr; ap.stage = stage;
        k::kv_append_cells(ap, qs, cs);
    } else if (p.k_tc != nullptr) {   // trellis-coded (Y5): no host copy, the ring and the codebook on the device
        k::KvAppend ka;
        ka.step = steps;
        ka.step_stride = k::kStepCount;
        ka.k = kc;
        ka.v = vc;
        ka.cur_stride = row;
        ka.n_tok = n;
        ka.k_tc = p.k_tc;
        ka.v_tc = p.v_tc;
        ka.tc_bits = opt_.kv_tcq;
        ka.tc_ring = p.tc_ring;
        ka.page_table = table_of(a);
        k::kv_append_cells(ka, qs, cs);
    } else if (p.k_q4 != nullptr) {   // Q4_0 (rotated)
        k::KvAppend ap = base();
        ap.k = kc; ap.v = vc;
        ap.host = streamed ? &host : nullptr; ap.stage = stage;
        k::kv_append_cells(ap, qs, cs);
    } else if (p.v_q4 != nullptr) {   // K8V4: K's INT8 half, V's Q4_0 half (the folded calls, as Qwen3.8's prompt)
        const k::KvHostPools hk = k::kv_hybrid_k_half(host), hv = k::kv_hybrid_v_half(host);
        const k::KvHostPools sk = stage ? k::kv_hybrid_k_half(*stage) : k::KvHostPools{};
        const k::KvHostPools sv = stage ? k::kv_hybrid_v_half(*stage) : k::KvHostPools{};
        k::KvAppend ak = base();
        ak.k = kc; ak.v = kc; ak.k_q = p.k_q; ak.v_q = p.k_q; ak.k_scale = p.k_scale; ak.v_scale = p.k_scale;
        ak.k_q4 = nullptr; ak.v_q4 = nullptr;
        ak.host = streamed ? &hk : nullptr; ak.stage = stage ? &sk : nullptr;
        k::kv_append_cells(ak, qs, cs);
        k::KvAppend av = base();
        av.k = vc; av.v = vc; av.k_q4 = p.v_q4; av.v_q4 = p.v_q4;
        av.k_q = nullptr; av.v_q = nullptr; av.k_scale = nullptr; av.v_scale = nullptr;
        av.host = streamed ? &hv : nullptr; av.stage = stage ? &sv : nullptr;
        k::kv_append_cells(av, qs, cs);
    } else {   // FP16 or INT8
        k::KvAppend ap = base();
        ap.k = kc; ap.v = vc;
        ap.host = streamed ? &host : nullptr; ap.stage = stage;
        k::kv_append_cells(ap, qs, cs);
    }
}

// #533, as generate.cpp's VRAM command: a shrink gives back the cache's last segments, the experts in their slots
// become misses (the CPU's or PCIe's, as any expert outside the tier) and the slots leave the layers' free lists; the
// prompt's loan takes the end of what is left (prompt_borrow).  A grow maps them again and puts each slot's expert
// back, or, when the adaptive tier already brought that one back, the layer's most-routed missing expert.
bool PlainModel::arena_drop(const std::string& line, std::string& answer, std::string& err) {
    auto* arena = dynamic_cast<ArenaExpertSource*>(src_own_.get());
    if (arena == nullptr) { err = "the experts are not in an arena"; return false; }
    return arena_drop_command(*arena, line, prior_, answer, err);
}

bool PlainModel::vram(int64_t reserve_mib, std::string& answer, std::string& err) {
    if (!cache_.elastic()) {
        err = "VRAM needs an engine started with --vram-elastic or an elastic USM-piece tier (--serve, one GPU)";
        return false;
    }
    const uint64_t ep0 = cache_.off_epoch();
    if (reserve_mib < 0)
        reserve_mib = opt_.reserve_mib >= 0 ? opt_.reserve_mib
                                            : (int64_t) (core::vram_room(total_b_, 1, kTierRoomLeast) >> 20);
    if (!settle_swaps(true, err)) return false;   // the adaptive tier's copies land first
    if (complement_ != nullptr && !complement_->sync_and_clear_cold_backups()) {
        err = "VRAM: cold backup background DMA failed to synchronize";
        return false;
    }
    if (!strata::gpu::device_sync()) { err = std::string("VRAM: ") + strata::gpu::last_error(); return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t E = spec_.n_expert, LS = (int64_t) moe_local_.size();
    size_t free_b = 0, total_b = 0;
    strata::gpu::mem_info(&free_b, &total_b);
    const int64_t want_free = reserve_mib << 20, mapped = cache_.mapped_bytes(), before = cache_.slots();
    // what stays at least: two slots a layer, so the prompt's loan has room (it halves its chunk down to 16 tokens)
    const int64_t floor_slots = std::min<int64_t>(cache_.full_slots(), 2 * LS);
    std::string note;
    if ((int64_t) free_b < want_free) {
        int64_t keep = mapped - (want_free - (int64_t) free_b);
        if (keep < cache_.bytes_of(floor_slots)) {
            keep = cache_.bytes_of(floor_slots);
            note = " (the tier keeps its smallest size)";
        }
        if (!cache_.shrink(keep, err)) return false;
        const int64_t live = cache_.slots();
        for (size_t i = 0; i < res_.size(); ++i)
            if (res_[i] >= live) {
                vram_evicted_.emplace_back((int32_t) i, res_[i]);
                res_[i] = -1;
            }
        for (auto& f : free_) f.erase(std::remove_if(f.begin(), f.end(), [&](int32_t s) { return s >= live; }), f.end());
    } else if (mapped < cache_.full_bytes()) {
        const int64_t had = cache_.slots();
        if (std::string unpin_note; maybe_unpin_on_ram_pressure(src_, 0, unpin_note) > 0)
            std::fprintf(stderr, "xestrata plain: dynamic unpin under RAM pressure: %s\n", unpin_note.c_str());
        std::string gerr;
        if (!cache_.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
        const int64_t live = cache_.slots();
        std::vector<char> taken((size_t) cache_.full_slots(), 0);
        std::vector<std::pair<int32_t, int32_t>> keep_out;
        for (const auto& [i, slot] : vram_evicted_) {
            if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
            const int64_t layer = i / E;
            int64_t pick = i;
            if (res_[(size_t) i] >= 0) {   // back already (the adaptive tier): the layer's most-routed miss
                pick = -1;
                float best = -1.0f;
                for (int64_t e = 0; e < E; ++e) {
                    const size_t j = (size_t) (layer * E + e);
                    if (res_[j] >= 0) continue;
                    const float u = disp_.usage.empty() ? 0.0f : disp_.usage[j];
                    if (u > best) { best = u; pick = (int64_t) j; }
                }
            }
            if (pick < 0) continue;
            if (!src_->copy_blob(layer, pick % E, fill_tmp_) ||
                !cache_.fill_slot_queued(slot, fill_tmp_, err, (int64_t) k::cpu::expert_layout().blob_bytes(layer)) ||
                !cache_.sync_queued(err)) {   // one staging buffer: each fill lands before the next is read
                err.insert(0, err.empty() ? "VRAM: refilling the tier failed: an expert could not be read"
                                          : "VRAM: refilling the tier failed: ");
                return false;
            }
            res_[(size_t) pick] = slot;
            taken[(size_t) slot] = 1;
        }
        vram_evicted_.swap(keep_out);
        // the slots mapped again that held no expert: back to their layers' free lists
        for (int64_t s = had; s < live; ++s)
            if (!taken[(size_t) s]) free_[(size_t) slot_layer_[(size_t) s]].push_back((int32_t) s);
    }
    if (cache_.off_epoch() != ep0 && !win_.sync_slot_offsets(cache_.slot_offsets(), cache_.full_slots())) {
        err = "VRAM: failed to synchronize device expert slot offsets";
        return false;
    }
    strata::gpu::mem_info(&free_b, &total_b);
    std::fprintf(stderr, "xestrata plain: VRAM %lld MiB kept free: the expert tier %lld -> %lld of %lld slots (%.2f of "
                         "%.2f GiB), %lld MiB free now, in %.0f ms%s\n", (long long) reserve_mib, (long long) before,
                 (long long) cache_.slots(), (long long) cache_.full_slots(),
                 (double) cache_.mapped_bytes() / 1073741824.0, (double) cache_.full_bytes() / 1073741824.0,
                 (long long) (free_b >> 20),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), note.c_str());
    char line[256];
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld "
                  "expert_cache_mib=%lld expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld",
                  (long long) reserve_mib, (long long) cache_.slots(), (long long) cache_.full_slots(),
                  (long long) (cache_.mapped_bytes() >> 20), (long long) (cache_.full_bytes() >> 20),
                  (long long) (free_b >> 20), (long long) opt_.prompt_chunk);
    answer = line;
    return true;
}

int64_t PlainModel::offloaded() const {
    if (ernie_) return ernie_offloaded();
    if (loop_) return loop_offloaded();
    int64_t n = disp_.offload_entries;
    for (const auto& st : next_) n += st->offloaded();
    return n;
}

// the arena holds every expert in RAM; read in place, the RAM copy and the files count apart (FileExpertSource)
int64_t PlainModel::ram_reads() const {
    if (ernie_) return ernie_ram_reads();
    if (loop_) return loop_ram_reads();
    if (src_ == nullptr) return 0;   // a dense model
    if (in_ram_) return src_->reads();
    if (const auto* file = dynamic_cast<const FileExpertSource*>(src_)) return file->ram_reads();
    return 0;
}

int64_t PlainModel::file_reads() const {
    if (ernie_) return ernie_file_reads();
    if (loop_) return loop_file_reads();
    if (in_ram_ || src_ == nullptr) return 0;
    if (const auto* file = dynamic_cast<const FileExpertSource*>(src_)) return file->file_reads();
    if (const auto* gguf = dynamic_cast<const GgufExpertSource*>(src_)) return gguf->reads();
    return 0;
}

uint64_t PlainModel::file_read_bytes() const {
    if (ernie_) return ernie_file_read_bytes();
    if (loop_) return loop_file_read_bytes();
    if (in_ram_ || src_ == nullptr) return 0;
    if (const auto* file = dynamic_cast<const FileExpertSource*>(src_)) return file->file_read_bytes();
    return 0;
}

k::QsaShapes PlainModel::attn_shapes() const {
    k::QsaShapes q = k::qsa_real_shapes();
    q.n_head = spec_.n_head;
    q.n_head_kv = nkv_;
    q.head_dim = spec_.key_length;
    q.n_rot = spec_.rope_dims;
    // pages of 64 cells: a page's cells of a KV head are one run of rows, which the prompt's attention reads 64 at
    // a time where they are (flash_attn.hpp); Qwen3.8-Flash-Next's 4 are its indexer's blocks, which these lack
    q.page_size = 64;
    return q;
}

std::vector<int64_t> PlainModel::split_points() const {
    std::vector<int64_t> at(next_.size());
    for (size_t i = 0; i < next_.size(); ++i) at[i] = next_[i]->lb_;
    return at;
}

bool PlainModel::set_positions(const int32_t* pos3, int64_t n, std::string& err) {
    if (n < 0 || n > opt_.max_cells) { err = "plain model: positions past the context"; return false; }
    if (ernie_) return true;
    if (loop_) return true;   // Inkling2Loop uses 1D relative positions, not 3D M-RoPE
    int64_t last_non_id = 0;
    for (int64_t c = 0; c < n; ++c) {
        const int32_t ci = (int32_t) c;
        if (pos3[(size_t) c * 3] != ci || pos3[(size_t) c * 3 + 1] != ci || pos3[(size_t) c * 3 + 2] != ci) {
            last_non_id = c + 1;
        }
    }
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (st->mrope_ == nullptr) { err = "plain model: the engine was started without --vision"; return false; }
        if (n > 0 && !strata::gpu::copy(st->mrope_, pos3, (size_t) n * 3 * 4)) {
            err = std::string("plain model: the rotary positions: ") + strata::gpu::last_error();
            return false;
        }
        st->mrope_non_identity_end_ =
            (n >= st->mrope_non_identity_end_) ? last_non_id : std::max(st->mrope_non_identity_end_, last_non_id);
    }
    return true;
}

bool PlainModel::load_hadamard(std::string& err) {
    const GgufFile& f = model_->shard(0);
    const MetaValue* ver = f.get("prism.hadamard.version");
    const MetaValue* tied_kv = f.get("prism.hadamard.tied_output");
    const bool tied_output = tied_kv != nullptr && tied_kv->u != 0;
    if (ver == nullptr) {
        if (tied_output) {
            err = "plain model: prism.hadamard.tied_output requires prism.hadamard.version = 2";
            return false;
        }
        return true;
    }
    if (ver->u != 1 && ver->u != 2) {
        err = "plain model: unsupported prism.hadamard.version " + std::to_string(ver->u);
        return false;
    }
    if ((ver->u == 2) != tied_output) {
        err = "plain model: prism.hadamard version 2 requires tied_output=true; version 1 forbids it";
        return false;
    }
    const MetaValue* bs = f.get("prism.hadamard.block_size");
    const MetaValue* tf = f.get("prism.hadamard.transform");
    const MetaValue* ax = f.get("prism.hadamard.axis");
    const MetaValue* sm = f.get("prism.hadamard.sign_mode");
    if (bs == nullptr || tf == nullptr || ax == nullptr || sm == nullptr) {
        err = "plain model: incomplete prism.hadamard metadata";
        return false;
    }
    const uint64_t block = bs->u;
    if (block < 2 || block > 4096 || (block & (block - 1)) != 0) {
        err = "plain model: invalid prism.hadamard.block_size " + std::to_string(block);
        return false;
    }
    if (tf->s != "normalized-sylvester-walsh-hadamard") {
        err = "plain model: unsupported prism.hadamard.transform " + tf->s;
        return false;
    }
    if (ax->s != "input-last-dimension") {
        err = "plain model: unsupported prism.hadamard.axis " + ax->s;
        return false;
    }
    if (sm->s != "identity" && sm->s != "explicit") {
        err = "plain model: unsupported prism.hadamard.sign_mode " + sm->s;
        return false;
    }
    const std::vector<std::string> wnames = f.string_array("prism.hadamard.weight_names");
    if (wnames.empty()) {
        err = "plain model: prism.hadamard.weight_names is empty";
        return false;
    }
    hdmd_block_ = (int) block;
    const MetaValue* gv = f.get("prism.hadamard.gdn_v_grouped");
    hdmd_gdn_v_grouped_ = gv != nullptr && gv->u != 0;
    for (const std::string& w : wnames) hdmd_weights_.insert(w);
    for (const std::string& w : f.string_array("prism.hadamard.inverse_weight_names")) hdmd_inv_weights_.insert(w);
    if (tied_output) hdmd_weights_.insert("token_embd.weight");

    if (sm->s == "explicit") {
        const std::vector<int32_t> widths = f.int32_array("prism.hadamard.sign_widths");
        const std::vector<int32_t> values = f.int32_array("prism.hadamard.sign_values");
        if (widths.empty()) {
            err = "plain model: prism.hadamard.sign_mode is explicit but sign_widths is empty";
            return false;
        }
        size_t off = 0;
        for (const int32_t width : widths) {
            if (width <= 0 || width % hdmd_block_ != 0 || off + (size_t) width > values.size() ||
                hdmd_host_signs_.count(width) != 0) {
                err = "plain model: invalid prism.hadamard sign width " + std::to_string(width);
                return false;
            }
            std::vector<float> vec((size_t) width);
            for (int32_t i = 0; i < width; ++i) {
                const int32_t v = values[off + (size_t) i];
                if (v != 1 && v != -1) {
                    err = "plain model: prism.hadamard sign values must be +/-1";
                    return false;
                }
                vec[(size_t) i] = (float) v;
            }
            off += (size_t) width;
            void* d = nullptr;
            if (!strata::gpu::alloc_device(&d, (size_t) width * sizeof(float))) {
                err = "plain model: no VRAM for prism.hadamard sign vector";
                return false;
            }
            allocs_.push_back(d);
            if (!strata::gpu::copy(d, vec.data(), (size_t) width * sizeof(float))) {
                err = "plain model: uploading prism.hadamard sign vector failed";
                return false;
            }
            hdmd_dev_signs_.emplace(width, static_cast<const float*>(d));
            hdmd_host_signs_.emplace(width, std::move(vec));
        }
        if (off != values.size()) {
            err = "plain model: prism.hadamard.sign_values length mismatch";
            return false;
        }
    }
    if (hdmd_inv_weights_.count("token_embd.weight") != 0) {
        if (spec_.n_embd % hdmd_block_ != 0) {
            err = "plain model: prism.hadamard block size does not divide n_embd for token_embd.weight";
            return false;
        }
        if (!hdmd_host_signs_.empty()) {
            const auto it = hdmd_host_signs_.find((int) spec_.n_embd);
            if (it == hdmd_host_signs_.end()) {
                err = "plain model: prism.hadamard has no sign vector for token_embd.weight";
                return false;
            }
            emb_inv_signs_ = it->second.data();
        }
    }
    return true;
}

bool PlainModel::load_embedding(std::string& err) {
    // the embedding stays in the mapping: a token's row is dequantized on the host (embed)
    const GgufModel& m = *model_;
    size_t at = 0;
    const TensorInfo* t = m.find("token_embd.weight", &at);
    if (t == nullptr && yskn_ != nullptr) yskn_emb_ = yskn_->find_tensor("embed_tokens");
    if (t == nullptr && yskn_emb_ != nullptr) {
        // YASAKANI's coded table (engine35.cpp's checks): rows of the vocabulary, the hidden size, row layout, an H512
        // input rotation; its residual tables (.res, .res2) of the same rotation add before it
        const strata::yskn::TensorDesc& d = *yskn_emb_;
        if (d.role != "embedding" || d.layout != "row" || d.cols != spec_.n_embd || d.has_rot_out) {
            err = "plain model: the .yskn's embed_tokens is not the coded embedding this engine reads";
            return false;
        }
        for (const char* r : {"embed_tokens.res", "embed_tokens.res2"})
            if (const strata::yskn::TensorDesc* e = yskn_->find_tensor(r)) {
                if (e->layout != "row" || e->rows != d.rows || e->cols != d.cols ||
                    e->rot_in.sign_offset != d.rot_in.sign_offset || e->rot_in.sign_seed != d.rot_in.sign_seed) {
                    err = std::string("plain model: the .yskn's ") + r + " is not a residual of embed_tokens";
                    return false;
                }
                yskn_emb_extra_.push_back(e);
            }
        yskn_emb_signs_ = strata::yskn::sign_stream(d.rot_in.rule, d.rot_in.sign_seed, d.rot_in.sign_offset, (size_t) d.cols);
        n_vocab_ = d.rows;
        emb_ = nullptr;
        emb_row_ = 0;
        return true;
    }
    if (t == nullptr || t->shape.size() != 2 || t->shape[0] != (uint64_t) spec_.n_embd || !m.in_bounds(*t, at)) {
        err = "plain model: token_embd.weight is missing or of another width";
        return false;
    }
    emb_type_ = (int) t->type;
    n_vocab_ = (int64_t) t->shape[1];
    emb_row_ = k::cpu::native_row_bytes(emb_type_, spec_.n_embd);
    if (emb_row_ == 0) { err = "plain model: token_embd.weight's type has no host dequantizer"; return false; }
    emb_ = m.shard(at).tensor_data(*t);
    return true;
}

void PlainModel::set_embeddings(const std::vector<const float*>* rows) {
    for (PlainModel* st : chain()) st->emb_rows_ = rows;
}

bool PlainModel::embed(int32_t tok, int64_t pos, float* dst, bool mtp) const {
    if (tok < 0 || tok >= n_vocab_) return false;
    if (!mtp && emb_rows_ != nullptr && pos >= 0 && pos < (int64_t) emb_rows_->size() &&
        (*emb_rows_)[(size_t) pos] != nullptr) {
        std::memcpy(dst, (*emb_rows_)[(size_t) pos], (size_t) spec_.n_embd * 4);
        return true;
    }
    const bool use_mtp = mtp && mtp_emb_ != nullptr;
    if (!use_mtp && rad_emb_ != nullptr) {
        strata::kernels::iqr::cpu::embed_lookup(*rad_emb_, &tok, 1, dst, spec_.n_embd);
        return true;
    }
    if (!use_mtp && yskn_emb_ != nullptr) {   // decoded on the host, rounded to BF16 as YASAKANI's embedding kernel writes it
        strata::yskn::embedding_row(*yskn_, *yskn_emb_, yskn_emb_extra_, yskn_emb_signs_, tok, dst);
        for (int64_t i = 0; i < spec_.n_embd; ++i) dst[i] = k::f32_from_bf16(k::bf16_from_f32(dst[i]));
        return true;
    }
    const uint8_t* src = use_mtp ? mtp_emb_ : emb_;
    const int etype = use_mtp ? mtp_emb_type_ : emb_type_;
    const size_t erow = use_mtp ? mtp_emb_row_ : emb_row_;
    if (etype == kBF16) {
        const auto* h = reinterpret_cast<const uint16_t*>(src + (size_t) tok * erow);
        for (int64_t i = 0; i < spec_.n_embd; ++i) {
            const uint32_t u = (uint32_t) h[i] << 16;
            std::memcpy(&dst[i], &u, 4);
        }
    } else if (!k::cpu::native_row_to_float(etype, src + (size_t) tok * erow, dst, spec_.n_embd)) {
        return false;
    }
    if (!use_mtp && hdmd_block_ > 0 && hdmd_inv_weights_.count("token_embd.weight") != 0) {
        k::cpu::hadamard_rotate(dst, (int) spec_.n_embd, hdmd_block_, nullptr);
        if (emb_inv_signs_ != nullptr)
            for (int64_t i = 0; i < spec_.n_embd; ++i) dst[i] *= emb_inv_signs_[i];
    }
    return true;
}

// The canonical table is optional and uses what is left of the same room as the chunk, never an independent budget.
void PlainModel::upload_prompt_embedding(uint64_t room, int64_t chunk) {
    if (!first() || rad_emb_ == nullptr || prefill::prefill_fp32_ref_enabled()) return;
    size_t free = 0, total = 0;
    if (!strata::gpu::mem_info(&free, &total) || core::integrated_gpu(Runtime::get().device())) return;
    uint64_t db = 0, hb = 0;
    PromptBufs sized = pb_;
    prompt_carve(chunk, sized, nullptr, nullptr, db, hb);
    if (db >= room) return;

    namespace iq = k::iqr;
    iq::CanonicalPlanes src{};
    iq::Form form{};
    int nr = 0, nc = 0;
    const auto* entry = rad_->find("token_embd.weight");
    if (entry == nullptr || !iq::extract_canonical_planes(*rad_, *entry, form, nr, nc, src)) return;
    const void* data[] = {src.codes, src.scale, rad_emb_->scale2, src.table, src.zero};
    const size_t bytes[] = {src.codes_bytes, src.scale_bytes,
                            form.scale == iq::ScaleKind::RowF32 ? src.col_factor_count * sizeof(float)
                                                                : src.scale2_bytes,
                            src.table_entries, src.zero_bytes};
    size_t offset[5]{}, need = 0;
    for (size_t i = 0; i < 5; ++i) {
        offset[i] = need;
        need = (need + bytes[i] + 63) & ~size_t{63};
    }
    // Keep the remaining headroom for shared prefill workspaces as well as this read-only table.
    if (need > max_alloc_bytes() || need > std::min<uint64_t>(free, room - db) / 2) return;
    auto dev = std::make_unique<iq::WeightDev>(*rad_emb_);
    auto* base = static_cast<uint8_t*>(strata::gpu::alloc_device(need));
    if (base == nullptr) return;
    const uint8_t* plane[5]{};
    for (size_t i = 0; i < 5; ++i) {
        if (bytes[i] == 0) continue;
        if (!strata::gpu::copy(base + offset[i], data[i], bytes[i])) {
            strata::gpu::free(base);
            return;
        }
        plane[i] = base + offset[i];
    }
    dev->codes = plane[0];
    dev->scale = plane[1];
    dev->scale2 = plane[2];
    dev->lut = reinterpret_cast<const int8_t*>(plane[3]);
    dev->zeros = plane[4];
    allocs_.push_back(base);
    prompt_rad_emb_ = std::move(dev);
}

bool PlainModel::prompt_embed(const int32_t* tokens, int64_t rows, int64_t pos, PromptBufs& p, std::string& err,
                              int64_t available, bool mtp) {
    const int64_t N = spec_.n_embd;
    if (available == 0) available = rows;
    for (int64_t i = 0; i < available; ++i)
        if (tokens[i] < 0 || tokens[i] >= n_vocab_) {
            err = "plain prompt: a token is out of the vocabulary";
            return false;
        }
    const auto token = [=](int64_t i) { return tokens[std::min(i, available - 1)]; };
    const bool fp32 = prefill::prefill_fp32_ref_enabled() || emb_rows_ != nullptr;
    if (!fp32 && prompt_rad_emb_ != nullptr && !(mtp && mtp_emb_ != nullptr)) {
        for (int64_t i = 0; i < rows; ++i) p.h_embed_ids[i] = token(i);
        auto* ids = reinterpret_cast<int32_t*>(p.x16);   // the FP16 arena is idle until the first norm
        if (strata::gpu::copy_async(ids, p.h_embed_ids, (size_t) rows * sizeof(int32_t), cs_)) {
            k::iqr::embed_lookup(*prompt_rad_emb_, ids, (int) rows, p.x, N, cs_);
            return true;
        }
    } else {
        embed_ahead(tokens, available);
        std::atomic<bool> ok{true};
        auto* h16 = reinterpret_cast<uint16_t*>(p.emb);
        auto fill = [&](int i) {
            if (fp32) {
                if (!embed(token(i), pos + i, p.emb + i * N, mtp)) ok.store(false, std::memory_order_relaxed);
            } else {
                thread_local std::vector<float> row;
                row.resize((size_t) N);
                if (!embed(token(i), pos + i, row.data(), mtp)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                for (int64_t c = 0; c < N; ++c)
                    h16[i * N + c] = k::f16_from_f32(std::clamp(row[(size_t) c], -65504.0f, 65504.0f));
            }
        };
        {
            std::unique_lock<std::mutex> turn(root_->pool_mu_, std::defer_lock);
            if (root_->piping_) turn.lock();
            if (pool_ != nullptr) pool_->run_items((int) rows, 16, 32, fill);
            else for (int i = 0; i < rows; ++i) fill(i);
        }
        if (!ok.load(std::memory_order_relaxed)) {
            err = "plain prompt: embedding decode failed";
            return false;
        }
        if (fp32) {
            if (strata::gpu::copy_async(p.x, p.emb, (size_t) (rows * N) * sizeof(float), cs_)) return true;
        } else if (strata::gpu::copy_async(p.x16, h16, (size_t) (rows * N) * sizeof(uint16_t), cs_)) {
            k::loop_f16_to_f32(p.x16, p.x, rows * N, cs_);
            return true;
        }
    }
    err = std::string("plain prompt: embedding upload: ") + strata::gpu::last_error();
    return false;
}

// The rows' pages read ahead (platform::advise_willneed: the system's read-ahead, every row's asked at once, read in
// parallel): a prompt's rows that are not in the page cache otherwise come from the disk one fault at a time as embed
// reads them (the B70, whose weights' upload left the mapping's pages uncached: 2694 major faults, 452 ms of a 4K
// prompt's 1.30 s, Qwen3.5-9B; the RTX 4070's 12 ms, 2026-11-07)
void PlainModel::embed_ahead(const int32_t* tokens, int64_t n) const {
    if (emb_ == nullptr || emb_row_ == 0) return;
    for (int64_t t = 0; t < n; ++t)
        if (tokens[t] >= 0 && tokens[t] < n_vocab_)
            strata::platform::advise_willneed(emb_ + (size_t) tokens[t] * emb_row_, emb_row_);
}

void PlainModel::set_sampler(const strata::kernels::SamplerParams& sp) {
    sampler_ = sp;
    bonus_sampler_on_ = false;
    if (ernie_) ernie_set_sampler(sp);
    if (suzume_) suzume_set_sampler(sp);
    if (loop_) loop_set_sampler(sp);
    for (auto& st : next_) {
        st->sampler_ = sp;
        st->bonus_sampler_on_ = false;
    }
}

void PlainModel::set_bonus_sampler(const strata::kernels::SamplerParams* sp) {
    if (sp != nullptr) {
        bonus_sampler_ = *sp;
        bonus_sampler_on_ = true;
    } else {
        bonus_sampler_on_ = false;
    }
    if (ernie_) ernie_set_bonus_sampler(sp);
    if (loop_) loop_set_bonus_sampler(sp);
    for (auto& st : next_) st->set_bonus_sampler(sp);
}

void PlainModel::set_phase_sampling(const strata::kernels::SamplerParams& base,
                                    const strata::program::PhaseSampling& ps,
                                    strata::program::SamplingPhase phase,
                                    bool grammar_active,
                                    int staged_hist_n) {
    base_sampler_ = base;
    phase_sampling_ = ps;
    cur_phase_ = phase;
    phase_grammar_ = grammar_active;
    phase_hist_n_ = staged_hist_n;
    for (auto& st : next_) {
        st->base_sampler_ = base;
        st->phase_sampling_ = ps;
        st->cur_phase_ = phase;
        st->phase_grammar_ = grammar_active;
        st->phase_hist_n_ = staged_hist_n;
    }
    set_sampler(strata::program::resolve_phase_sampling(base_sampler_, phase_sampling_, cur_phase_, phase_grammar_,
                                                        phase_hist_n_));
}

void PlainModel::advance_phase(const int32_t* toks, int n) {
    if ((!phase_sampling_.active() && !base_sampler_.edt) || toks == nullptr || n <= 0) return;
    const strata::program::SamplingPhase prev = cur_phase_;
    for (int i = 0; i < n; ++i) cur_phase_ = strata::program::step_phase(phase_sampling_, cur_phase_, toks[i]);
    for (auto& st : next_) st->cur_phase_ = cur_phase_;
    if (cur_phase_ != prev) {
        set_sampler(strata::program::resolve_phase_sampling(base_sampler_, phase_sampling_, cur_phase_, phase_grammar_,
                                                            phase_hist_n_));
    }
}

void PlainModel::set_phase_grammar(bool grammar_active) {
    if (phase_grammar_ == grammar_active) return;
    phase_grammar_ = grammar_active;
    for (auto& st : next_) st->phase_grammar_ = grammar_active;
    if (phase_sampling_.active() || base_sampler_.edt) {
        set_sampler(strata::program::resolve_phase_sampling(base_sampler_, phase_sampling_, cur_phase_, phase_grammar_,
                                                            phase_hist_n_));
    }
}

// --device cpu: the model file and its spec as for a GPU, then the CPU's forward (plain_cpu.hpp) in place of the
// stages.  The CPU must run AVX2 (plain_cpu.cpp is compiled for it), checked here before any of its code runs.
bool PlainModel::cpu_load(std::string& err) {
    if (!k::cpu::cpu_avx2_ok()) {
        err = "plain model: --device cpu needs a CPU with AVX2";
        return false;
    }
    try {
        model_ = std::make_unique<GgufModel>(GgufModel::open(opt_.gguf));
    } catch (const std::exception& e) {
        err = std::string("plain model: ") + e.what();
        return false;
    }
    if (!read_model_spec(model_->meta(), spec_, err) || !moe_top_k_check(err)) return false;
    if (opt_.vision || opt_.encoder || opt_.batch_slots > 0 || !opt_.split_at.empty() || opt_.split_auto) {
        err = "plain model: --device cpu runs one conversation of text: no pictures, batches or layer split";
        return false;
    }
    opt_.spec = 0;   // no MTP layer read: no drafts
    cpu_ = std::make_unique<PlainCpu>();
    if (!cpu_->load(*model_, spec_, opt_, err)) {
        cpu_.reset();
        return false;
    }
    n_vocab_ = cpu_->vocab();
    std::fprintf(stderr, "xestrata plain: the forward on the CPU: %s\n", cpu_->describe().c_str());
    return true;
}

// The CPU's run and its picks: the last `rows` tokens' logits, each row's draw from its position as pick() takes it
bool PlainModel::cpu_run(const int32_t* tokens, int64_t n, int64_t pos, int rows, int32_t* out, float* logits,
                         std::string& err) {
    cpu_logits_.resize((size_t) rows * (size_t) n_vocab_);
    if (!cpu_->run(tokens, n, pos, rows, cpu_logits_.data(), err)) return false;
    if (serve_ && std::any_of(cpu_logits_.begin(), cpu_logits_.end(), [](float v) { return !std::isfinite(v); }))
        cpu_nonfinite_ = true;
    k::SamplerParams sp = sampler_;
    sp.counter = (uint64_t) (pos + n - rows);
    sp.logit_bias = cpu_bias_.empty() ? nullptr : cpu_bias_.data();
    sp.logit_bias_alt = cpu_bias_alt_.empty() ? nullptr : cpu_bias_alt_.data();
    sp.logit_bias_alt_mask = cpu_bias_alt_.empty() ? 0 : cpu_bias_alt_mask_;
    sp.allowed = cpu_allowed_.empty() ? nullptr : cpu_allowed_.data();
    const bool hist = cpu_hist_len_ > 0 && sp.penalty_last_n > 0;
    std::vector<int> picks((size_t) rows);
    k::sample_tokens_host(cpu_logits_.data(), rows, (int) n_vocab_, hist ? cpu_hist_.data() : nullptr,
                          hist ? cpu_hist_len_ : 0, sp, picks.data());
    for (int i = 0; i < rows; ++i) out[i] = picks[(size_t) i];
    if (logits != nullptr) std::memcpy(logits, cpu_logits_.data(), cpu_logits_.size() * 4);
    progress_beat();   // the serve watchdog, as the GPU windows' (stage_forward)
    progress_tick();
    return true;
}

bool PlainModel::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (ernie_) return ernie_set_logit_bias(bias, err);
    if (suzume_) return suzume_set_logit_bias(bias, err);
    if (loop_) return loop_set_logit_bias(bias, err);
    if (cpu_ != nullptr) {
        if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
            err = "plain model: a logit bias of another vocabulary";
            return false;
        }
        cpu_bias_ = bias;
        return true;
    }
    PlainModel& t = tail();
    const OnDevice on(t.dev_);
    t.bias_on_ = !bias.empty();
    if (!t.bias_on_) return true;
    if (bias.size() != (size_t) n_vocab_) { err = "plain model: a logit bias of another vocabulary"; return false; }
    if (!constraint_upload(t.bias_dev_, bias.data(), bias.size() * 4, bias.size() * 4)) {
        t.bias_on_ = false;
        err = std::string("plain model: the logit bias: ") + strata::gpu::last_error();
        return false;
    }
    if (t.bias_dev_ != nullptr && std::find(t.allocs_.begin(), t.allocs_.end(), (void*) t.bias_dev_) == t.allocs_.end())
        t.allocs_.push_back(t.bias_dev_);
    return true;
}

bool PlainModel::set_logit_bias_alt(const std::vector<float>& bias, std::string& err) {
    if (ernie_) return ernie_set_logit_bias_alt(bias, err);
    if (suzume_) return suzume_set_logit_bias_alt(bias, err);
    if (loop_) return loop_set_logit_bias_alt(bias, err);
    if (cpu_ != nullptr) {
        if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
            err = "plain model: an alternate logit bias of another vocabulary";
            return false;
        }
        cpu_bias_alt_ = bias;
        if (bias.empty()) cpu_bias_alt_mask_ = 0;
        return true;
    }
    PlainModel& t = tail();
    const OnDevice on(t.dev_);
    t.bias_alt_on_ = !bias.empty();
    if (!t.bias_alt_on_) {
        t.bias_alt_mask_ = 0;
        return true;
    }
    if (bias.size() != (size_t) n_vocab_) {
        err = "plain model: an alternate logit bias of another vocabulary";
        return false;
    }
    if (!constraint_upload(t.bias_alt_dev_, bias.data(), bias.size() * 4, bias.size() * 4)) {
        t.bias_alt_on_ = false;
        t.bias_alt_mask_ = 0;
        err = std::string("plain model: the alternate logit bias: ") + strata::gpu::last_error();
        return false;
    }
    if (t.bias_alt_dev_ != nullptr &&
        std::find(t.allocs_.begin(), t.allocs_.end(), (void*) t.bias_alt_dev_) == t.allocs_.end())
        t.allocs_.push_back(t.bias_alt_dev_);
    return true;
}

void PlainModel::set_logit_bias_alt_mask(uint64_t mask) {
    if (ernie_) { ernie_set_logit_bias_alt_mask(mask); return; }
    if (suzume_) { suzume_set_logit_bias_alt_mask(mask); return; }
    if (loop_) { loop_set_logit_bias_alt_mask(mask); return; }
    if (cpu_ != nullptr) { cpu_bias_alt_mask_ = mask; return; }
    tail().bias_alt_mask_ = mask;
}

bool PlainModel::set_allowed(const uint32_t* row, std::string& err) {
    if (ernie_) return ernie_set_allowed_rows(row, row != nullptr ? 1 : 0, err);
    if (suzume_) return suzume_set_allowed_rows(row, row != nullptr ? 1 : 0, err);
    if (loop_) return loop_set_allowed(row, err);
    if (cpu_ != nullptr) {   // the same row for each of a window's rows
        const size_t words = (size_t) (n_vocab_ + 31) / 32;
        cpu_allowed_.clear();
        if (row != nullptr)
            for (int r = 0; r < opt_.max_t; ++r) cpu_allowed_.insert(cpu_allowed_.end(), row, row + words);
        return true;
    }
    PlainModel& t = tail();
    const OnDevice on(t.dev_);
    t.allowed_on_ = row != nullptr;
    if (!t.allowed_on_) return true;
    const size_t words = (size_t) (n_vocab_ + 31) / 32, T = (size_t) opt_.max_t;
    std::vector<uint32_t> rows(words * T);
    for (size_t r = 0; r < T; ++r) std::copy(row, row + words, rows.begin() + (std::ptrdiff_t) (r * words));
    const bool uploaded = constraint_upload(t.allowed_dev_, rows.data(), words * T * 4, rows.size() * 4);
    if (t.allowed_dev_ != nullptr &&
        std::find(t.allocs_.begin(), t.allocs_.end(), (void*) t.allowed_dev_) == t.allocs_.end())
        t.allocs_.push_back(t.allowed_dev_);   // kept even when the copy failed, as before
    if (!uploaded) {
        t.allowed_on_ = false;
        err = std::string("plain model: the grammar's mask: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool PlainModel::set_allowed_rows(const uint32_t* rows, int T, std::string& err) {
    if (ernie_) return ernie_set_allowed_rows(rows, T, err);
    if (suzume_) return suzume_set_allowed_rows(rows, T, err);
    if (loop_) return loop_set_allowed_rows(rows, T, err);
    if (cpu_ != nullptr) {
        if (rows != nullptr && (T < 1 || T > opt_.max_t)) { err = "plain model: mask rows out of range"; return false; }
        const size_t words = (size_t) (n_vocab_ + 31) / 32;
        cpu_allowed_.assign(rows, rows == nullptr ? rows : rows + words * (size_t) T);
        if (rows != nullptr) cpu_allowed_.resize(words * (size_t) opt_.max_t, ~0u);
        return true;
    }
    PlainModel& t = tail();
    const OnDevice on(t.dev_);
    t.allowed_on_ = rows != nullptr;
    if (!t.allowed_on_) return true;
    const size_t words = (size_t) (n_vocab_ + 31) / 32;
    if (T < 1 || T > opt_.max_t) { t.allowed_on_ = false; err = "plain model: mask rows out of range"; return false; }
    const bool uploaded = constraint_upload(t.allowed_dev_, rows, words * (size_t) opt_.max_t * 4, words * (size_t) T * 4);
    if (t.allowed_dev_ != nullptr &&
        std::find(t.allocs_.begin(), t.allocs_.end(), (void*) t.allowed_dev_) == t.allocs_.end())
        t.allocs_.push_back(t.allowed_dev_);   // kept even when the copy failed, as before
    if (!uploaded) {
        t.allowed_on_ = false;
        err = std::string("plain model: the window's masks: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool PlainModel::set_history(const int32_t* tokens, int n, std::string& err) {
    if (ernie_) return ernie_set_history(tokens, n, err);
    if (suzume_) return suzume_set_history(tokens, n, err);
    if (loop_) return loop_set_history(tokens, n, err);
    if (cpu_ != nullptr) {   // the same history for each of a window's rows
        cpu_hist_len_ = std::max(0, n);
        cpu_hist_.clear();
        for (int r = 0; r < opt_.max_t && cpu_hist_len_ > 0; ++r) cpu_hist_.insert(cpu_hist_.end(), tokens, tokens + n);
        return true;
    }
    PlainModel& t = tail();
    const OnDevice on(t.dev_);
    t.hist_len_ = std::max(0, n);
    if (t.hist_len_ == 0) return true;
    const size_t T = (size_t) opt_.max_t;
    if ((size_t) t.hist_len_ > t.hist_cap_) {
        int32_t* d = nullptr;
        const size_t cap = std::max((size_t) t.hist_len_, (size_t) t.hist_cap_ * 2);
        if (!strata::gpu::alloc_device(&d, cap * T * sizeof(int32_t))) {
            t.hist_len_ = 0;
            err = std::string("plain model: the penalties' history: ") + strata::gpu::last_error();
            return false;
        }
        strata::gpu::free(t.hist_dev_);   // picks run after the window graph, and the stream has finished
        t.hist_dev_ = d;
        t.hist_cap_ = cap;
    }
    std::vector<int32_t> rows((size_t) t.hist_len_ * T);
    for (size_t r = 0; r < T; ++r) std::copy(tokens, tokens + n, rows.begin() + (std::ptrdiff_t) (r * (size_t) n));
    if (!strata::gpu::copy(t.hist_dev_, rows.data(), rows.size() * 4)) {
        t.hist_len_ = 0;
        err = std::string("plain model: the penalties' history: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

void PlainModel::set_slot_history(int slot, const int32_t* tail, int64_t n) {
    if (loop_) { loop_set_slot_history(slot, tail, n); return; }
    PlainModel& t = this->tail();
    if (slot < 0 || slot >= t.batch_slot_count()) return;
    if ((int) t.slot_tail_.size() <= slot) t.slot_tail_.resize((size_t) slot + 1);
    if (n > 0) t.slot_tail_[(size_t) slot].assign(tail, tail + n);
    else t.slot_tail_[(size_t) slot].clear();
}

bool PlainModel::set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err) {
    if (loop_) return loop_set_slot_logit_bias(slot, bias, err);
    PlainModel& t = tail();
    if (slot < 0 || slot >= t.batch_slot_count()) return true;
    if ((int) t.slot_bias_dev_.size() <= slot) {
        t.slot_bias_dev_.resize((size_t) slot + 1, nullptr);
        t.slot_bias_on_.resize((size_t) slot + 1, 0);
    }
    if (bias.empty()) {   // its array stays for the slot's next bias; only this request's rows stop reading it
        t.slot_bias_on_[(size_t) slot] = 0;
        return true;
    }
    if (cpu_ != nullptr) { err = "plain model: a slot's logit_bias needs a GPU"; return false; }
    if (bias.size() != (size_t) t.n_vocab_) { err = "plain model: logit_bias vocabulary size mismatch"; return false; }
    const OnDevice on(t.dev_);
    float*& dev = t.slot_bias_dev_[(size_t) slot];
    const size_t bytes = bias.size() * sizeof(float);
    if (dev == nullptr) {
        if (!strata::gpu::alloc_device(&dev, bytes)) {
            err = "plain model: cannot allocate the slot's logit_bias";
            return false;
        }
        t.allocs_.push_back(dev);
    }
    if (!strata::gpu::copy(dev, bias.data(), bytes)) {   // its own array: a request's bias is its row's alone
        err = "plain model: cannot upload the slot's logit_bias";
        return false;
    }
    t.slot_bias_on_[(size_t) slot] = 1;
    return true;
}

bool PlainModel::ensure_cand_buf(std::string& err) {
    if (h_cand_ != nullptr) return true;
    const size_t rows = (size_t) std::max(opt_.max_t, (int) k::kWindowMaxT);
    if (!mapped(rows * sizeof(k::SampleCandidates), (void**) &h_cand_, (void**) &m_cand_)) {
        err = "plain model: mapped candidate staging allocation failed";
        return false;
    }
    return true;
}

void PlainModel::pick(const float* logits, int T, int64_t pos, int32_t* out, strata::gpu::Stream cs) const {
    k::SamplerParams sp = sampler_;
    sp.counter = (uint64_t) pos;   // row t's draw: position pos + t
    sp.logit_bias = bias_on_ ? bias_dev_ : nullptr;
    sp.logit_bias_alt = bias_alt_on_ ? bias_alt_dev_ : nullptr;
    sp.logit_bias_alt_mask = bias_alt_on_ ? bias_alt_mask_ : 0;
    sp.allowed = allowed_on_ ? allowed_dev_ : nullptr;
    const bool hist = hist_len_ > 0 && sp.penalty_last_n > 0;
    const bool split_bonus = bonus_sampler_on_ && T >= 2;
    if (split_bonus) {
        k::SamplerParams bsp = bonus_sampler_;
        bsp.counter = (uint64_t) (pos + T - 1);
        bsp.logit_bias = sp.logit_bias;
        bsp.logit_bias_alt = sp.logit_bias_alt;
        bsp.logit_bias_alt_mask = (T - 1 < 64) ? ((sp.logit_bias_alt_mask >> (T - 1)) & 1ull) : 0ull;
        const size_t words = ((size_t) n_vocab_ + 31) / 32;
        bsp.allowed = allowed_on_ && allowed_dev_ != nullptr ? allowed_dev_ + (size_t) (T - 1) * words : nullptr;
        const bool b_hist = hist_len_ > 0 && bsp.penalty_last_n > 0;
        const float* b_logits = logits + (size_t) (T - 1) * (size_t) n_vocab_;
        int32_t* b_out = out != nullptr ? out + (T - 1) : nullptr;
        if (capture_cands_ && m_cand_ != nullptr && !sp.greedy && sp.temperature > 0.0f) {
            k::sample_candidates(logits, T - 1, (int) n_vocab_, hist ? hist_dev_ : nullptr, hist ? hist_len_ : 0, sp,
                                 m_cand_, out, cs);
            k::sample_candidates(b_logits, 1, (int) n_vocab_, b_hist ? hist_dev_ : nullptr, b_hist ? hist_len_ : 0,
                                 bsp, m_cand_ + (T - 1), b_out, cs);
            return;
        }
        k::sample_tokens(logits, T - 1, (int) n_vocab_, hist ? hist_dev_ : nullptr, hist ? hist_len_ : 0, sp, out, cs);
        k::sample_tokens(b_logits, 1, (int) n_vocab_, b_hist ? hist_dev_ : nullptr, b_hist ? hist_len_ : 0, bsp, b_out,
                         cs);
        return;
    }
    if (capture_cands_ && m_cand_ != nullptr && !sp.greedy && sp.temperature > 0.0f) {
        k::sample_candidates(logits, T, (int) n_vocab_, hist ? hist_dev_ : nullptr, hist ? hist_len_ : 0, sp, m_cand_,
                             out, cs);
        return;
    }
    k::sample_tokens(logits, T, (int) n_vocab_, hist ? hist_dev_ : nullptr, hist ? hist_len_ : 0, sp, out, cs);
}

void PlainModel::dump_routes(int64_t layer, const int32_t* ids, int64_t n, int64_t k) {
    if (route_dump_ == nullptr || k <= 0) return;
    const int32_t head[2] = {(int32_t) layer, (int32_t) k};
    const std::vector<float> w((size_t) k, 0.0f);
    for (int64_t t = 0; t < n; ++t) {
        std::fwrite(head, sizeof head, 1, route_dump_);
        std::fwrite(ids + t * k, sizeof(int32_t), (size_t) k, route_dump_);
        std::fwrite(w.data(), sizeof(float), (size_t) k, route_dump_);
    }
}

std::vector<PlainModel::StatePart> PlainModel::state_parts(int64_t tokens, bool recurrent_only, int slot) const {
    std::vector<StatePart> parts;
    const ModelSpec& s = spec_;
    tokens = std::clamp<int64_t>(tokens, 0, opt_.max_cells);
    const SlotSession* ss = slot >= 0 ? &bslots_[(size_t) slot] : nullptr;
    for (size_t g = 0; g < gdn_state_.size(); ++g) {   // the recurrent layers: whole (this stage's)
        if (gdn_state_[g] == nullptr) continue;
        parts.push_back({ss ? ss->gdn_state[g] : gdn_state_[g], state_bytes_, 4});
        parts.push_back({ss ? ss->gdn_conv[g] : gdn_conv_[g], conv_bytes_, 4});
    }
    for (const auto& ib : qsa_index_) {
        if (!ib.tail) continue;
        parts.push_back({ib.tail, size_t(3) * 128 * 4, 4});
        parts.push_back({ib.dead, size_t(128) * 4, 4});
        parts.push_back({ib.pooled, (size_t) (tokens / 4 + 1) * 128 * 4, 4});
        parts.push_back({ib.block_pos, 4, 4});
    }
    if (recurrent_only && ring_pages_ == 0) return parts;
    if (glm_) {   // per DSA/MLA block: its latent and indexer rows a cell, the pools that the cells close
        const int64_t lat_w = g_lat_w_ > 0 ? g_lat_w_ : s.kv_lora_rank;
        const int64_t ID = s.idx_key_length;
        const int64_t pools = s.idx_kpool > 0 ? std::min<int64_t>(g_max_blocks_, tokens / s.idx_kpool + 1) : 0;
        for (size_t d = 0; d < g_latent_.size(); ++d) {
            if (g_latent_[d] == nullptr) continue;
            parts.push_back({g_latent_[d], (size_t) (tokens * lat_w) * 2, 2});
            if (g_idx_cache_[d] != nullptr) parts.push_back({g_idx_cache_[d], (size_t) (tokens * 2 * ID) * 4, 4});
            if (g_pooled_[d] != nullptr && pools > 0) parts.push_back({g_pooled_[d], (size_t) (pools * ID) * 4, 4});
        }
        return parts;
    }
    // the attention layers (the MTP layer's too): the pages that hold the tokens, page by page in order (the page
    // table is the identity); a sliding-window layer's ring, the pages of the window before `tokens` (the ring's
    // state, as a recurrent layer's: a checkpoint takes it too), in the ring's order
    const k::QsaShapes qs = attn_shapes();
    const int64_t pages = std::min<int64_t>(n_pages_, (tokens + qs.page_size - 1) / qs.page_size);
    const size_t cells = (size_t) (pages * qs.n_head_kv * qs.page_size);
    for (size_t a = 0; a < k_pool_.size(); ++a) {
        if (ringed(a)) {
            if (tokens <= 0) continue;
            const int64_t lp0 = std::max<int64_t>(0, tokens - s.swa_window) / qs.page_size;
            const int64_t lp1 = (tokens - 1) / qs.page_size;   // the window's logical pages lp0 .. lp1
            const std::vector<StatePart> whole =
                kv_planes(a, slot, (size_t) (ring_pages_ * qs.n_head_kv * qs.page_size));
            for (int64_t lp = lp0; lp <= lp1;) {   // runs of the ring's pages, each to its end or the window's
                const int64_t r0 = lp % ring_pages_, n = std::min(lp1 + 1 - lp, ring_pages_ - r0);
                for (const StatePart& w : whole) {
                    const size_t per = w.bytes / (size_t) ring_pages_;
                    parts.push_back({static_cast<uint8_t*>(w.dev) + (size_t) r0 * per, (size_t) n * per, w.typesize});
                }
                lp += n;
            }
            continue;
        }
        if (recurrent_only) continue;
        if (slot < 0 && kv_streamed(a)) {   // the authoritative host copy (the identity layout), not the VRAM ring
            for (StatePart p : kv_host_planes(a, cells)) {
                p.host = true;
                parts.push_back(p);
            }
            const KvPtrs kv = kv_ptrs(a, -1);
            if (kv.k_sink != nullptr && kv.v_sink != nullptr) {
                const size_t sb = (size_t) k::kv_sink_plane_bytes(qs.n_head_kv, qs.head_dim, k::kv_sink_tokens());
                parts.push_back({kv.k_sink, sb});
                parts.push_back({kv.v_sink, sb});
            }
            continue;
        }
        const KvPtrs kv = kv_ptrs(a, slot);
        const size_t complete = (size_t) std::min(pages, tokens / qs.page_size);
        for (StatePart p : kv_planes(a, slot, cells)) {
            // A draft can revisit the MTP layer's prior cell. Its KV, TCQ's side ring, and BF16 sinks are not append-only.
            if (slot < 0 && pages > 0 && p.dev != kv.tc_ring && p.dev != kv.k_sink && p.dev != kv.v_sink &&
                !(has_mtp_ && (size_t) mtp_.attn == a))
                p.stable_prefix = p.bytes / (size_t) pages * complete;
            parts.push_back(p);
        }
    }
    return parts;
}

size_t PlainModel::Snapshot::bytes() const {
    size_t n = 0;
    for (const auto& p : parts) n += p.size();
    for (const auto& f : frozen) n += f.total_bytes();
    return n;
}

bool PlainModel::Snapshot::usable() const {
    return std::all_of(frozen.begin(), frozen.end(), [](const auto& f) {
        return f.state() == FreezeState::FrozenInVram || f.state() == FreezeState::ReadyHost;
    });
}

bool PlainModel::Snapshot::visit_host_parts(
    const std::function<bool(const std::vector<std::vector<uint8_t>>&, const std::vector<uint8_t>&)>& visit,
    std::string& err) const {
    if (frozen.empty()) return visit(parts, typesize);
    for (const auto& f : frozen)
        if (!f.wait_host_ready(err) || !visit(f.host_parts(), f.typesizes())) return false;
    return true;
}

size_t PlainModel::state_bytes(int64_t tokens) const {
    if (ernie_) return ernie_state_bytes(tokens);
    if (suzume_) return suzume_state_bytes(tokens);
    if (loop_) return loop_state_bytes(tokens);
    if (cpu_ != nullptr) return cpu_->state_bytes(tokens, true);
    size_t n = 0;
    for (const StatePart& p : state_parts(tokens)) n += p.bytes;
    for (const auto& st : next_) n += st->state_bytes(tokens);
    if (cpu_tail_ != nullptr) n += cpu_tail_->state_bytes(tokens, true);
    return n;
}

void PlainModel::log_state_hash(int64_t tokens) {
    if (ernie_ || suzume_ || loop_ || glm_ || cpu_ || cpu_tail_ || nemotron_ || tokens <= 0) return;
    uint64_t gdn = 14695981039346656037ull, kv = gdn, index = gdn;
    std::vector<uint8_t> buf(64 << 10);
    const auto hash = [&](const void* ptr, size_t bytes, bool host, uint64_t& h) {
        const auto* src = static_cast<const uint8_t*>(ptr);
        for (size_t off = 0; off < bytes;) {
            const size_t len = std::min(buf.size(), bytes - off);
            if (!host && !strata::gpu::copy(buf.data(), src + off, len)) return false;
            const uint8_t* p = host ? src + off : buf.data();
            for (size_t i = 0; i < len; ++i) h = (h ^ p[i]) * 1099511628211ull;
            off += len;
        }
        return true;
    };
    for (const PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!strata::gpu::stream_sync(st->cs_)) return;
        for (size_t g = 0; g < st->gdn_state_.size(); ++g) {
            if (!st->gdn_state_[g]) continue;
            if (!hash(st->gdn_state_[g], st->state_bytes_, false, gdn) ||
                !hash(st->gdn_conv_[g], st->conv_bytes_, false, gdn)) return;
        }
        for (const auto& ib : st->qsa_index_) {
            if (!ib.tail) continue;
            if (!hash(ib.tail, size_t{3} * 128 * sizeof(float), false, index) ||
                !hash(ib.dead, 128 * sizeof(float), false, index) ||
                !hash(ib.pooled, (size_t) (tokens / 4 + 1) * 128 * sizeof(float), false, index) ||
                !hash(ib.block_pos, sizeof(int32_t), false, index)) return;
        }
        const auto qs = st->attn_shapes();
        const size_t ps = (size_t) qs.page_size, heads = (size_t) qs.n_head_kv;
        if (ps == 0 || heads == 0 || st->ring_pages_ != 0) return;
        const size_t complete = (size_t) tokens / ps, tail = (size_t) tokens % ps;
        const size_t pages = complete + (tail != 0), cells = pages * ps * heads;
        for (size_t a = 0; a < st->k_pool_.size(); ++a) {
            const bool host = st->kv_streamed(a);
            const auto planes = host ? st->kv_host_planes(a, cells) : st->kv_planes(a, -1, cells);
            for (const auto& p : planes) {
                const KvPtrs kp = st->kv_ptrs(a, -1);
                if (!p.dev || p.dev == kp.tc_ring || p.dev == kp.k_sink || p.dev == kp.v_sink) continue;
                const size_t step = p.bytes / cells;
                if (!hash(p.dev, complete * ps * heads * step, host, kv)) return;
                for (size_t head = 0; tail != 0 && head < heads; ++head) {
                    const size_t off = (complete * heads + head) * ps * step;
                    if (!hash(static_cast<const uint8_t*>(p.dev) + off, tail * step, host, kv)) return;
                }
            }
        }
    }
    std::fprintf(stderr, "STATE_HASH L=%lld gdn=%016llx kv=%016llx pooled=%016llx\n", (long long) tokens,
                 (unsigned long long) gdn, (unsigned long long) kv, (unsigned long long) index);
}

// --device cpu: the CPU's parts, every one FP32
static void cpu_snapshot(const PlainCpu& c, int64_t tokens, bool kv, PlainModel::Snapshot& snap) {
    snap = PlainModel::Snapshot{};
    snap.tokens = tokens;
    c.save(tokens, kv, snap.parts);
    snap.typesize.assign(snap.parts.size(), 4);
}

bool PlainModel::recurrent() const {
    if (ernie_) return true;   // HCA ring buffer + compressor tail
    if (suzume_) return true;  // Reservoir + SDA memory + TokenBinding + SWA ring
    if (loop_) return true;
    if (cpu_ != nullptr || (cpu_tail_ != nullptr && cpu_tail_->recurrent())) return true;
    for (const PlainModel* st : const_cast<PlainModel*>(this)->chain())
        if (!st->gdn_state_.empty() || st->ring_pages_ > 0) return true;
    return false;
}

bool PlainModel::can_rewind(int64_t to, int64_t end) const {
    if (ernie_) return false;
    if (suzume_) return false;
    if (loop_) return false;
    if (cpu_ != nullptr) return !cpu_->recurrent() && to >= 0;   // its K/V keeps every cell
    if (cpu_tail_ != nullptr && cpu_tail_->recurrent()) return false;
    for (const PlainModel* st : const_cast<PlainModel*>(this)->chain()) {
        if (!st->gdn_state_.empty()) return false;
        if (st->ring_pages_ == 0) continue;
        const int64_t e = end < 0 ? st->ring_end_ : end;
        const int64_t from = end < 0 ? st->ring_from_ : std::max<int64_t>(0, end - spec_.swa_window);
        if (to > e || std::max<int64_t>(0, to - spec_.swa_window + 1) < from) return false;
    }
    return to >= 0;
}

void PlainModel::ring_advance(int64_t pos, int64_t n) {
    if (ring_pages_ == 0) return;
    if (pos == 0) ring_from_ = 0;
    ring_end_ = pos + n;
    // the cells written over: those a ring's length before the last written
    ring_from_ = std::max(ring_from_, ring_end_ - ring_pages_ * attn_shapes().page_size);
}

bool PlainModel::tail_and_head(int T, int64_t pos, std::string& err) {
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain model: the window: ") + strata::gpu::last_error();
        return false;
    }
    if (!cpu_tail_->run_blocks(h_hand_, T, pos, err)) return false;
    const int64_t N = spec_.n_embd;
    k::copy_from_mapped(x_, m_hand_, (int64_t) T * N, cs_);
    k::native_qsa_rms_norm_weighted(x_, out_norm_, hn_, (int) N, T, (float) spec_.rms_eps, cs_);
    head_logits(hn_, T, cs_);
    pick(logits_, T, pos, m_out_, cs_);
    return true;
}

bool PlainModel::save_state(int64_t tokens, Snapshot& snap, std::string& err) {
    if (nemotron_) { err = "plain model: nemotron_h does not support state snapshots"; return false; }
    if (ernie_) return ernie_save_state(tokens, snap, err);
    if (suzume_) return suzume_save_state(tokens, snap, err);
    if (loop_) return loop_save_state(tokens, snap, err);
    if (cpu_ != nullptr) { cpu_snapshot(*cpu_, tokens, true, snap); return true; }
    return save_parts(tokens, false, snap, err);
}

bool PlainModel::restore_state(const Snapshot& snap, std::string& err) {
    if (nemotron_) { err = "plain model: nemotron_h does not support state snapshots"; return false; }
    if (ernie_) return ernie_restore_state(snap, err);
    if (suzume_) return suzume_restore_state(snap, err);
    if (loop_) return loop_restore_state(snap, err);
    if (cpu_ != nullptr) return cpu_->restore(snap.parts, true, err);
    return restore_parts(snap, false, err);
}

bool PlainModel::save_recurrent(int64_t tokens, Snapshot& snap, std::string& err) {
    if (nemotron_) { err = "plain model: nemotron_h does not support state snapshots"; return false; }
    if (ernie_) return ernie_save_state(tokens, snap, err);
    if (suzume_) return suzume_save_state(tokens, snap, err);
    if (loop_) return loop_save_state(tokens, snap, err);
    if (cpu_ != nullptr) { cpu_snapshot(*cpu_, tokens, false, snap); return true; }
    return save_parts(tokens, true, snap, err);
}

bool PlainModel::restore_recurrent(const Snapshot& snap, std::string& err) {
    if (nemotron_) { err = "plain model: nemotron_h does not support state snapshots"; return false; }
    if (ernie_) return ernie_restore_state(snap, err);
    if (suzume_) return suzume_restore_state(snap, err);
    if (loop_) return loop_restore_state(snap, err);
    if (cpu_ != nullptr) return cpu_->restore(snap.parts, false, err);
    return restore_parts(snap, true, err);
}

int PlainModel::batch_slot_count() const {
    if (loop_) return loop_batch_slot_count();
    int n = (int) bslots_.size();
    for (const auto& st : next_) n = std::min(n, st->batch_slot_count());
    return n;
}

bool PlainModel::save_slot(int b, int64_t tokens, Snapshot& snap, std::string& err) {
    if (loop_) return loop_save_state(tokens, snap, err, b);
    if (b < 0 || b >= batch_slot_count()) { err = "plain model: no such batch slot"; return false; }
    return save_parts(tokens, false, snap, err, b);
}

bool PlainModel::copy_session(int from, int to, int64_t tokens, bool recurrent_only, std::string& err) {
    if (loop_) return loop_copy_session(from, to, tokens, recurrent_only, err);
    const int n = batch_slot_count();
    if (from < -1 || to < -1 || from >= n || to >= n || from == to) { err = "plain model: no such batch slot"; return false; }
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (to < 0 && !st->advance_kv_generation(err)) return false;
        if (!st->settle_swaps(true, err)) return false;
        const std::vector<StatePart> src = st->state_parts(tokens, recurrent_only, from);
        const std::vector<StatePart> dst = st->state_parts(tokens, recurrent_only, to);
        std::vector<strata::gpu::CopyOp> ops;
        ops.reserve(src.size());
        for (size_t i = 0; i < src.size(); ++i)
            if (src[i].bytes > 0) ops.push_back({dst[i].dev, src[i].dev, src[i].bytes});
        if (!ops.empty() && !strata::gpu::copy_batch_async(ops.data(), ops.size(), st->cs_, "plain session copy")) {
            err = std::string("plain model: copying a session: ") + strata::gpu::last_error();
            return false;
        }
        if (!strata::gpu::stream_sync(st->cs_)) {
            err = std::string("plain model: copying a session: ") + strata::gpu::last_error();
            return false;
        }
        if (to < 0) {
            st->cur_ = -1;
            st->drafts_.clear();
            st->draft_dists_.clear();
            st->mtp_h_set_ = false;
        }
    }
    return true;
}

// --batch: each slot's copy of what alloc'd the live session's state above (this stage's recurrent and attention
// blocks, the MTP layer's on the last), while the slots take at most half the VRAM free now: the expert tier sizes
// itself from what is left after them (open_experts)
bool PlainModel::alloc_batch_slots(std::string& err) {
    const k::QsaShapes qs = attn_shapes();
    const int want = std::min(opt_.batch_slots, opt_.max_t);
    // --batch-mtp: each slot's recurrent states after its first row as well (a draft that fails goes back to them)
    const bool snaps = opt_.batch_mtp && model_mtp_;
    size_t one = 0;
    for (const StatePart& p : state_parts(opt_.max_cells)) one += p.bytes;
    if (snaps)
        for (const float* g : gdn_state_)
            if (g != nullptr) one += state_bytes_ + conv_bytes_;
    size_t free_b = 0, total_b = 0;
    const size_t room = strata::gpu::mem_info(&free_b, &total_b) ? free_b / 2 : 0;
    const size_t cells = (size_t) (n_pages_ * qs.n_head_kv * qs.page_size);
    for (int b = 0; b < want && (size_t) (b + 1) * one <= room; ++b) {
        SlotSession ss;
        ss.gdn_state.assign(gdn_state_.size(), nullptr);
        ss.gdn_conv.assign(gdn_conv_.size(), nullptr);
        ss.gdn_snap.assign(snaps ? gdn_state_.size() : 0, nullptr);
        ss.conv_snap.assign(snaps ? gdn_conv_.size() : 0, nullptr);
        for (auto* v : {&ss.k_pool, &ss.v_pool, &ss.k_scale, &ss.v_scale, &ss.k_sink, &ss.v_sink})
            v->assign(k_pool_.size(), nullptr);
        for (auto* v : {&ss.k_q, &ss.v_q}) v->assign(k_pool_.size(), nullptr);
        for (auto* v : {&ss.k_q4, &ss.v_q4, &ss.k_tc, &ss.v_tc, &ss.tc_ring, &ss.k_i4r, &ss.v_i4r})
            v->assign(k_pool_.size(), nullptr);
        bool ok = true;
        auto take = [&](auto*& p, size_t bytes) {
            if (!ok || !strata::gpu::alloc_device(&p, bytes) || !strata::gpu::memset(p, 0, bytes)) return ok = false;
            allocs_.push_back(p);
            return true;
        };
        for (size_t g = 0; g < gdn_state_.size(); ++g)
            if (gdn_state_[g] != nullptr) {
                take(ss.gdn_state[g], state_bytes_);
                take(ss.gdn_conv[g], conv_bytes_);
                if (snaps) {
                    take(ss.gdn_snap[g], state_bytes_);
                    take(ss.conv_snap[g], conv_bytes_);
                }
            }
        for (size_t a = 0; a < k_pool_.size(); ++a) {
            if (kv_planes(a, -1, 1).empty()) continue;   // another stage's block
            KvPtrs p;
            ok = ok && alloc_kv(p, cells);
            ss.k_pool[a] = p.k_pool;
            ss.v_pool[a] = p.v_pool;
            ss.k_scale[a] = p.k_scale;
            ss.v_scale[a] = p.v_scale;
            ss.k_q[a] = p.k_q;
            ss.v_q[a] = p.v_q;
            ss.k_q4[a] = p.k_q4;
            ss.v_q4[a] = p.v_q4;
            ss.k_tc[a] = p.k_tc;
            ss.v_tc[a] = p.v_tc;
            ss.tc_ring[a] = p.tc_ring;
            ss.k_i4r[a] = p.k_i4r;
            ss.v_i4r[a] = p.v_i4r;
            ss.k_sink[a] = p.k_sink;
            ss.v_sink[a] = p.v_sink;
        }
        if (!ok) break;   // what this slot took stays in allocs_ (freed with the model)
        bslots_.push_back(std::move(ss));
    }
    bslot_snaps_ = snaps;
    if (!strata::gpu::stream_sync(cs_)) { err = std::string("plain model: ") + strata::gpu::last_error(); return false; }
    std::fprintf(stderr, "xestrata plain: %d of %d batch slots (%zu MiB each%s)\n", (int) bslots_.size(),
                 opt_.batch_slots, one >> 20,
                 (int) bslots_.size() < opt_.batch_slots
                     ? opt_.batch_slots > opt_.max_t ? ", a window holds --max-t rows" : ", half the VRAM free at most"
                     : "");
    return true;
}

// Every stage's parts in order, each copied on its own GPU
bool PlainModel::save_parts(int64_t tokens, bool recurrent_only, Snapshot& snap, std::string& err, int slot) {
    snap.tokens = tokens;
    snap.parts.clear();
    snap.typesize.clear();
    snap.frozen.clear();
    for (PlainModel* st : (tp_degree_ > 1 ? tp_all_ranks() : chain())) {
        const OnDevice on(st->dev_);
        if (!st->settle_swaps(true, err)) return false;
        if (!strata::gpu::stream_sync(st->cs_)) {
            err = std::string("plain model: ") + strata::gpu::last_error();
            return false;
        }
        for (const StatePart& p : st->state_parts(tokens, recurrent_only, slot)) {
            snap.parts.emplace_back(p.bytes);
            snap.typesize.push_back((uint8_t) p.typesize);
            if (p.bytes > 0 && !strata::gpu::copy(snap.parts.back().data(), p.dev, p.bytes)) {
                err = std::string("plain model: saving the state: ") + strata::gpu::last_error();
                return false;
            }
        }
    }
    if (cpu_tail_ != nullptr) {   // the CPU's blocks after the GPU's (their K/V cells but for a checkpoint: the RAM
                                  // keeps every one)
        cpu_tail_->save(tokens, !recurrent_only, snap.parts);
        snap.typesize.resize(snap.parts.size(), 4);
    }
    return true;
}

bool PlainModel::freeze_state(int64_t tokens, bool recurrent_only, Snapshot& snap, std::string& err, int slot) {
    const bool legacy_off = strata::env_auto(recurrent_only ? "CKPT_ASYNC" : "PARK_ASYNC") == 0;
    if (ernie_ || suzume_ || loop_ || nemotron_ || cpu_ || cpu_tail_ || legacy_off || strata::env_auto("ASYNC_CKPT") == 0) {
        if (slot >= 0) return save_slot(slot, tokens, snap, err);
        return recurrent_only ? save_recurrent(tokens, snap, err) : save_state(tokens, snap, err);
    }
    if (slot >= batch_slot_count()) { err = "plain model: no such batch slot"; return false; }
    snap = Snapshot{};
    snap.tokens = tokens;
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->settle_swaps(true, err)) return false;
        const auto parts = st->state_parts(tokens, recurrent_only, slot);
        const size_t n_gdn = slot < 0 && st->gdn_slab_ ? 2 * (size_t) st->n_gdn_local_ : 0;
        const size_t slab_bytes = (size_t) st->n_gdn_local_ * (size_t) st->gdn_slab_stride_ * sizeof(float);
        std::vector<StateSpan> spans;
        spans.reserve(parts.size());
        for (size_t i = 0; i < parts.size(); ++i) {
            const StatePart& p = parts[i];
            spans.push_back({p.dev, p.bytes, (uint8_t) p.typesize, true, p.host, p.stable_prefix,
                             i < n_gdn ? st->gdn_slab_ : nullptr, i < n_gdn ? slab_bytes : 0});
        }
        // A streamed layer's authoritative host pages can have been written by the compute stream.
        if (std::any_of(parts.begin(), parts.end(), [](const auto& p) { return p.host; }) &&
            !strata::gpu::stream_sync(st->cs_)) { err = strata::gpu::last_error(); return false; }
        if (!st->freeze_pool_) st->freeze_pool_ = std::make_unique<StateFreezePool>(st->dev_);
        auto h = st->freeze_pool_->freeze_async(tokens, spans, st->cs_, st->kv_gen_, err);
        if (h.state() == FreezeState::Failed) {
            if (err.empty()) h.wait_host_ready(err);
            return false;
        }
        snap.frozen.push_back(std::move(h));
    }
    return true;
}

bool PlainModel::advance_kv_generation(std::string& err) {
    if (freeze_pool_ && !freeze_pool_->barrier_before_kv_mutate(kv_gen_, err)) {
        std::fprintf(stderr, "xestrata: checkpoint copy failed before a KV change: %s\n", err.c_str());
        // A failed snapshot is disposable. Only failure to drain the GPU makes the session unusable.
        if (!strata::gpu::device_sync()) { err = strata::gpu::last_error(); return false; }
        err.clear();
    }
    ++kv_gen_;
    return true;
}

bool PlainModel::barrier_before_kv_mutate(std::string& err) {
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->advance_kv_generation(err)) return false;
    }
    return true;
}

void PlainModel::cancel_frozen_states() {
    for (PlainModel* st : chain()) if (st->freeze_pool_) st->freeze_pool_->cancel_and_join_all();
}

bool PlainModel::restore_parts(const Snapshot& snap, bool recurrent_only, std::string& err) {
    const auto stages = tp_degree_ > 1 ? tp_all_ranks() : chain();
    if (!snap.usable() || (!snap.frozen.empty() && stages.size() != snap.frozen.size())) {
        err = "plain model: snapshot is unavailable";
        return false;
    }
    // A recurrent-only restore can rewind the append cursor. Later writes would then overwrite the saved KV prefix.
    if (!barrier_before_kv_mutate(err)) return false;
    size_t i = 0, n = 0;
    if (snap.frozen.empty()) {
        for (PlainModel* st : stages) n += st->state_parts(snap.tokens, recurrent_only).size();
        if (cpu_tail_ != nullptr) {
            if (n > snap.parts.size()) { err = "plain model: a state of another model"; return false; }
            const std::vector<std::vector<uint8_t>> rest(snap.parts.begin() + (std::ptrdiff_t) n, snap.parts.end());
            if (!cpu_tail_->restore(rest, !recurrent_only, err)) return false;
        } else if (n != snap.parts.size()) {
            err = "plain model: a state of another model";
            return false;
        }
        for (PlainModel* st : stages)
            for (const StatePart& p : st->state_parts(snap.tokens, recurrent_only))
                if (p.bytes != snap.parts[i++].size()) { err = "plain model: a state of another shape"; return false; }
    }
    // The saved conversation may require pages the current request's KV grow has not seen.
    if (!recurrent_only)
        for (PlainModel* st : stages) {
            const OnDevice on(st->dev_);
            if (!st->kv_grow_to(snap.tokens, err)) return false;
        }
    i = 0;
    for (size_t stage = 0; stage < stages.size(); ++stage) {
        PlainModel* st = stages[stage];
        const OnDevice on(st->dev_);
        if (!st->settle_swaps(true, err)) return false;
        const auto parts = st->state_parts(snap.tokens, recurrent_only);
        const std::vector<std::vector<uint8_t>>* host = &snap.parts;
        bool restored = false;
        if (!snap.frozen.empty()) {
            const auto& h = snap.frozen[stage];
            std::vector<void*> dst;
            dst.reserve(parts.size());
            for (const auto& p : parts) dst.push_back(p.dev);
            err.clear();
            restored = h.try_restore_from_vram(dst, st->cs_, err);
            if (!restored) {
                if (!err.empty() || !h.wait_host_ready(err)) return false;
                host = &h.host_parts();
                i = 0;
                if (parts.size() != host->size()) { err = "plain model: a state of another model"; return false; }
                for (size_t j = 0; j < parts.size(); ++j)
                    if (parts[j].bytes != (*host)[j].size()) { err = "plain model: a state of another shape"; return false; }
            }
        }
        if (!restored) {
            if (!strata::gpu::stream_sync(st->cs_)) { err = strata::gpu::last_error(); return false; }
            for (const StatePart& p : parts) {
                const auto& data = (*host)[i++];
                if (p.bytes > 0 && !strata::gpu::copy(p.dev, data.data(), p.bytes)) {
                    err = std::string("plain model: restoring the state: ") + strata::gpu::last_error();
                    return false;
                }
            }
        }
        st->cur_ = -1;
        st->drafts_.clear();
        st->draft_dists_.clear();
        st->mtp_h_set_ = false;
        // the rings hold the window before the state's tokens, and nothing older
        st->ring_end_ = snap.tokens;
        st->ring_from_ = std::max<int64_t>(0, snap.tokens - spec_.swa_window);
        if (!recurrent_only && st->kv_stream_slots_ > 0) {   // refill the streamed layers' ring from the host copy
            const int64_t slots = st->active_kv_stream_slots();
            const k::QsaShapes qs = st->attn_shapes();
            const int64_t pages = (snap.tokens + qs.page_size - 1) / qs.page_size;
            const int64_t b0 = std::max<int64_t>(0, pages - slots);
            const int fmt = st->opt_.kv_i4r == 4 ? k::kKvI4r : st->opt_.kv_i4r == 6 ? k::kKvI6r
                          : st->opt_.kv_i4r == 5 ? k::kKvK5v4
                          : st->opt_.kv_q4 == 1 ? k::kKvQ4 : st->opt_.kv_q4 == 2 ? k::kKvHybrid
                          : st->opt_.kv_int8 ? k::kKvInt8 : k::kKvF16;
            for (size_t a = 0; a < st->k_pool_.size(); ++a)
                if (st->kv_streamed(a))
                    k::kv_ring_restore(st->kv_pools(a), st->kv_host_[a], fmt, b0, pages, slots, qs, st->cs_);
        }
        if (st->twindex_ && st->twindex_->ready()) st->twindex_->recompress_all(snap.tokens / 4, st->cs_);
    }
    return true;
}

bool PlainModel::reset(std::string& err) {
    if (ernie_) return ernie_reset(err);
    if (suzume_) return suzume_reset(err);
    if (loop_) return loop_reset(err);
    if (cpu_ != nullptr) {
        cpu_->reset();
        return true;
    }
    for (auto& st : next_) {
        const OnDevice on(st->dev_);
        if (!st->reset(err)) return false;
    }
    if (tp_degree_ > 1 && tp_rank_ == 0) {
        for (auto& peer : tp_peers_) {
            const OnDevice on(peer->dev_);
            if (!peer->reset(err)) return false;
        }
    }
    if (!advance_kv_generation(err)) return false;
    if (glm_) return reset_glm5(err);
    if (cs_ != nullptr && !strata::gpu::stream_sync(cs_)) {
        err = std::string("plain model: ") + strata::gpu::last_error();
        return false;
    }
    if (cpu_tail_ != nullptr) cpu_tail_->reset();
    bool ok = true;
    for (float* p : gdn_state_) ok = ok && (p == nullptr || strata::gpu::memset(p, 0, state_bytes_));
    for (float* p : gdn_conv_) ok = ok && (p == nullptr || strata::gpu::memset(p, 0, conv_bytes_));
    const k::QsaShapes qs = attn_shapes();
    const size_t cells = (size_t) (n_pages_ * qs.n_head_kv * qs.page_size);
    // (--kv-grow: the cells mapped)
    const size_t live = kv_cells_ < 0 ? cells
                                      : (size_t) ((kv_cells_ + qs.page_size - 1) / qs.page_size * qs.n_head_kv * qs.page_size);
    for (size_t i = 0; i < k_pool_.size(); ++i) {
        // a streamed layer's VRAM is the ring (the host copy keeps its cells: a fresh sequence reads only below its
        // own count, and the appends overwrite them); a sliding-window layer's ring; the rest the mapped cells
        const size_t n = kv_streamed(i) ? (size_t) (active_kv_stream_slots() * qs.n_head_kv * qs.page_size)
                       : ringed(i) ? (size_t) (ring_pages_ * qs.n_head_kv * qs.page_size) : live;
        for (const StatePart& p : kv_planes(i, -1, n))
            ok = ok && strata::gpu::memset(p.dev, 0, p.bytes);
    }
    for (const auto& ib : qsa_index_) {
        if (!ib.tail) continue;
        ok = ok && strata::gpu::memset(ib.tail, 0, size_t(3) * 128 * 4) && strata::gpu::memset(ib.dead, 0, size_t(128) * 4) &&
             strata::gpu::memset(ib.pooled, 0, (size_t) (opt_.max_cells / 4 + 1) * 128 * 4) &&
             strata::gpu::memset(ib.block_pos, 0, 4);
    }
    if (twindex_ && twindex_->ready()) twindex_->reset_all(nullptr);
    ring_end_ = ring_from_ = 0;
    cur_ = -1;
    drafts_.clear();
    draft_dists_.clear();
    if (!ok) err = "plain model: resetting the state failed";
    return ok;
}

void PlainModel::pool_fn(void* user, const float* x_f, const int32_t* ids, const float* w, int64_t n_tok, int64_t k,
                         float* out, int64_t tb, int64_t layer) {
    PlainModel* m = (PlainModel*) user;
    // --batch-groups: the stages' threads take the pool (and its dispatch's buffers and helpers) one at a time
    std::unique_lock<std::mutex> turn(m->root_->pool_mu_, std::defer_lock);
    if (m->root_->piping_ || m->tp_degree_ > 1) turn.lock();
    const int64_t E = m->spec_.n_expert;
    std::vector<int32_t> tp_ids;
    const int32_t* use_ids = ids;
    if (m->tp_degree_ > 1 && m->tp_manifest_.has_moe) {
        tp_ids.assign(ids, ids + n_tok * k);
        for (int64_t i = 0; i < n_tok * k; ++i) {
            if (tp_ids[(size_t) i] >= 0 && tp_ids[(size_t) i] < E &&
                !m->tp_manifest_.moe.is_owned(layer, tp_ids[(size_t) i], m->tp_rank_)) {
                tp_ids[(size_t) i] = -1;
            }
        }
        use_ids = tp_ids.data();
    }
    for (int64_t i = 0; i < n_tok * k; ++i)
        if (use_ids[i] >= 0 && use_ids[i] < E) m->heat_[(size_t) (layer * E + use_ids[i])] += 1.0;
    if (m->tp_rank_ == 0) m->dump_routes(layer, ids, n_tok, k);
    m->disp_.layers = layer;
    m->disp_.lat_tb = tb;
    m->disp_.route_w = w;
    expert_pool_dispatch_multi(m->disp_, x_f, use_ids, n_tok, k, out);
}

bool PlainModel::record_block(const Block& b, int64_t ml, int T, uint32_t& ring, std::vector<strata::gpu::Graph*>& segs,
                              strata::gpu::Stream cs, std::string& err, bool tail_only, TpBlockPhase tp_phase) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HD = s.key_length, HV = s.ssm_dt_rank, HK = s.ssm_n_group;
    const int64_t ZV = s.ssm_d_inner, S = s.ssm_d_state, C = 2 * HK * S + ZV, E = s.n_expert;
    const int64_t FS = (dense_ || b.dense_ffn) ? s.n_ff : s.n_ff_shexp;
    const float eps = (float) s.rms_eps;
    const k::QsaShapes qs = attn_shapes();
    const int64_t NKV = qs.n_head_kv;
    const k::RopeScaling& rs = rope_of(b);
    const int32_t* pos_q = pos_;
    const int32_t* pos_k = pos_ + (size_t) opt_.max_t * NH;
    bool xq_is_rot = false;
    const float* yskn_x_cur = nullptr;
    const int8_t* yskn_si_cur = nullptr;
    const int32_t* yskn_pi_cur = nullptr;
    int yskn_cols_cur = 0, yskn_t_cur = 0;
    const auto iqr_mode = iqr_act_mode_ == 1 ? k::iqr::ActScaleMode::Group256 : k::iqr::ActScaleMode::Group128;
    const float* iqr_x_cur = nullptr;
    int iqr_k_cur = 0, iqr_t_cur = 0;
    bool iqr_g256_cur = (iqr_act_mode_ == 1);
    auto iqr_pair = [&](const W& w0, const W& w1, const float* x, float* y0, float* y1, int ncols) -> bool {
        static const bool pair_on = [] {
            const char* v = strata::env_get("LFUSE_PAIR");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        if (!pair_on || w0.iq == nullptr || w1.iq == nullptr || !w0.iq->form.rotated || !w1.iq->form.rotated ||
            w0.iq->cols != w1.iq->cols || w0.iq->form.has_256_group() != w1.iq->form.has_256_group()) {
            return false;
        }
        const bool g256 = w0.iq->form.has_256_group();
        const bool reuse = x == iqr_x_cur && w0.n_in == iqr_k_cur && ncols == iqr_t_cur && g256 == iqr_g256_cur;
        if (!reuse) {
            const auto sm = g256 ? k::iqr::ActScaleMode::Group256 : k::iqr::ActScaleMode::Group128;
            k::iqr::had_quant_act_i8(x, w0.n_in, ncols, w0.n_in, iqr_xq_, iqr_xs_, sm, cs);
            iqr_x_cur = x == hn_ ? x : nullptr;
            iqr_k_cur = w0.n_in;
            iqr_t_cur = ncols;
            iqr_g256_cur = g256;
        }
        if ((w0.iq->rows % 128) != 0 && (w1.iq->rows % 128) == 0) {
            k::iqr::gemm_pair_ex(*w1.iq, *w0.iq, iqr_xq_, iqr_xs_, ncols, y1, w1.n_out, 0, y0, w0.n_out, 0, cs);
        } else {
            k::iqr::gemm_pair_ex(*w0.iq, *w1.iq, iqr_xq_, iqr_xs_, ncols, y0, w0.n_out, 0, y1, w1.n_out, 0, cs);
        }
        return true;
    };
    auto proj = [&](const W& w, const float* x, float* y, int ncols, bool quantize) {
        if (w.iq != nullptr) {
            const bool g256 = w.iq->form.has_256_group();
            const bool reuse = x == iqr_x_cur && w.n_in == iqr_k_cur && ncols == iqr_t_cur && g256 == iqr_g256_cur;
            if (!reuse) {
                const auto sm = g256 ? k::iqr::ActScaleMode::Group256 : k::iqr::ActScaleMode::Group128;
                k::iqr::had_quant_act_i8(x, w.n_in, ncols, w.n_in, iqr_xq_, iqr_xs_, sm, cs);
                iqr_x_cur = x == hn_ ? x : nullptr;
                iqr_k_cur = w.n_in;
                iqr_t_cur = ncols;
                iqr_g256_cur = g256;
            }
            k::iqr::gemm(*w.iq, iqr_xq_, iqr_xs_, ncols, y, w.n_out, cs);
            return;
        }
        if (w.yk != nullptr) {   // a .yskn matrix: from the FP32 rows (its own rotation and int8, reused across shared inputs)
            const k::YsknDev& d = *w.yk;
            if (ncols <= k::kYsknMaxRows || (ncols <= k::kYsknMmaRows && k::yskn_mma_take(ncols, cs))) {
                const k::YsknScratch ys = k::yskn_scratch_parts(d, yskn_scratch_);
                const bool reuse = x == yskn_x_cur && d.sign_in == yskn_si_cur && d.perm_in == yskn_pi_cur &&
                                   d.cols == yskn_cols_cur && ncols == yskn_t_cur;
                if (!reuse) k::yskn_act(d, x, w.n_in, ncols, ys.xq, ys.alpha, cs);
                k::yskn_gemv_auto(d, ys.xq, ys.alpha, ncols, ys.part, cs);
                k::yskn_finish(d, ys.part, ys.alpha, ncols, y, w.n_out, cs);
                yskn_x_cur = x == hn_ ? x : nullptr;
                yskn_si_cur = d.sign_in;
                yskn_pi_cur = d.perm_in;
                yskn_cols_cur = d.cols;
                yskn_t_cur = ncols;
            } else {
                yskn_x_cur = nullptr;
                k::yskn_proj(d, x, w.n_in, ncols, y, w.n_out, yskn_scratch_, cs);
            }
            return;
        }
        if (w.hdmd_block > 0) {
            if (!quantize && xq_is_rot && !w.hdmd_gdn_v_perm && x == hn_ && w.type != kBF16 && w.type != kF32) {
                k::native_mmvq(w.type, w.data, xq_, y, w.n_in, w.n_out, ncols, cs);
                return;
            }
            if (w.hdmd_gdn_v_perm) {
                k::gdn_v_tiled_to_grouped(x, hdmd_buf_, ncols, (int) (w.n_in / HV), (int) HK, (int) (HV / HK), cs);
                k::hadamard_rows(hdmd_buf_, hdmd_buf_, ncols, w.n_in, w.hdmd_block, w.hdmd_signs, cs);
            } else {
                k::hadamard_rows(x, hdmd_buf_, ncols, w.n_in, w.hdmd_block, w.hdmd_signs, cs);
            }
            if (w.type == kBF16) {
                k::bf16_gemv_fp32_mmvf_multi(hdmd_buf_, w.n_in, static_cast<const uint16_t*>(w.data), y, w.n_out,
                                             w.n_in, w.n_out, ncols, cs);
                return;
            }
            if (w.type == kF32) {
                k::f32_gemv_fp32_mmvf_multi(hdmd_buf_, w.n_in, static_cast<const float*>(w.data), y, w.n_out, w.n_in,
                                            w.n_out, ncols, cs);
                return;
            }
            k::quantize_q8_1(hdmd_buf_, xq_, w.n_in, ncols, k::Q81Rule::Decode, cs);
            k::native_mmvq(w.type, w.data, xq_, y, w.n_in, w.n_out, ncols, cs);
            xq_is_rot = !w.hdmd_gdn_v_perm && x == hn_;
            return;
        }
        if (w.type == kBF16) {   // from the FP32 rows x (row stride n_in), as llama.cpp's float products
            k::bf16_gemv_fp32_mmvf_multi(x, w.n_in, static_cast<const uint16_t*>(w.data), y, w.n_out, w.n_in, w.n_out,
                                         ncols, cs);
            return;
        }
        if (w.type == kF32) {
            k::f32_gemv_fp32_mmvf_multi(x, w.n_in, static_cast<const float*>(w.data), y, w.n_out, w.n_in, w.n_out,
                                        ncols, cs);
            return;
        }
        if (quantize || xq_is_rot) {
            k::quantize_q8_1(x, xq_, w.n_in, ncols, k::Q81Rule::Decode, cs);
            xq_is_rot = false;
        }
        k::native_mmvq(w.type, w.data, xq_, y, w.n_in, w.n_out, ncols, cs);
    };
    const bool mhc = b.hc_attn_fn.data != nullptr;
    const int64_t visit = (&b >= blocks_.data() && &b < blocks_.data() + blocks_.size()) ? &b - blocks_.data() : -1;
    const BlockLoopLoras* lr =
        (loop_ad_.active && visit >= 0 && (size_t) visit < loop_ad_.visit_loras.size() &&
         loop_ad_.visit_loras[(size_t) visit].any())
            ? &loop_ad_.visit_loras[(size_t) visit]
            : nullptr;
    auto add_lora = [&](const LoopLoraPair& p, const float* x, int64_t ldx, float* y, int64_t ldy, int64_t n_in,
                        int64_t n_out) {
        if (p.a != nullptr)
            k::loop_lora_add(x, ldx, p.a, p.b_eff, y, ldy, loop_ad_.rank_buf, T, (int) n_in, (int) n_out, p.rank, cs);
    };
    auto route = [&](const W& fn, const float* bias) {
        k::f32_gemv_fp32_mmvf_multi(g_hs_, 2 * N, static_cast<const float*>(fn.data), g_mixes_, 8, 2 * N, 8, T, cs);
        k::glm5_hc_pre(g_hs_, g_mixes_, nullptr, bias, 1e-6f, 0, (int) s.mhc_iterations,
                       g_y_, g_post_, g_comb_, N, T, cs, 2, (float) s.mhc_pre_scale);
    };
    const bool rows = !row_slot_.empty();
    const bool tail_cut = tail_only && T > 1 && !rows && !mhc && !b.recurrent && b.attn >= 0 && !sparse_qsa_ &&
                          tree_cur_ == nullptr && !lr && b.qkv_all.data == nullptr;
    auto slot_of = [&](int t) -> const SlotSession& { return bslots_[(size_t) row_slot_[(size_t) t]]; };
    const int ffn_t = tail_cut ? 1 : T;
    float* const ffn_x = tail_cut ? x_ + (size_t) (T - 1) * N : x_;

    if (tp_phase == TpBlockPhase::PostFfnOnly) {
        steer_block_out(b, ffn_t, moe_out_, cs, 1);
        if (mhc) {
            k::glm5_hc_post(moe_out_, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs, 2);
            if (s.physical_layer(visit) == s.mhc_end - 1) k::glm5_hc_mean(g_hs_, x_, N, T, cs, 2);
        } else if (b.ffn_post != nullptr) {
            k::native_qsa_rms_norm_weighted(moe_out_, b.ffn_post, hn_, (int) N, ffn_t, eps, cs);
            k::add_inplace(ffn_x, hn_, (int64_t) ffn_t * N, cs);
        } else {
            k::add_inplace(ffn_x, moe_out_, (int64_t) ffn_t * N, cs);
        }
        if (!mhc || s.physical_layer(visit) == s.mhc_end - 1) {
            steer(b, ffn_t, ffn_x, cs);
            if (!tail_cut) tap_block(b, T, cs);
        }
        return true;
    }

    if (tp_phase == TpBlockPhase::Full || tp_phase == TpBlockPhase::AttnOnly) {
    if (mhc) {
        if (s.physical_layer(visit) == s.mhc_start) k::glm5_hc_init(x_, g_hs_, N, T, cs, 2);
        route(b.hc_attn_fn, b.hc_attn_bias);
    }
    // the norm writes the q8_1 rows the projections read as well (not needed when every matrix is .yskn, .rad or BF16/F32)
    yskn_x_cur = nullptr;
    iqr_x_cur = nullptr;
    const bool iqr_attn = !nemotron_ && (b.recurrent ? (b.qkv_all.iq != nullptr || b.qkv.iq != nullptr) : (b.q.iq != nullptr));
    const bool attn_no_q8 = yskn_ || rad_ || (!b.recurrent && !nemotron_ && !sparse_qsa_ && b.qkv_all.data == nullptr &&
                                              !q8_in(b.q) && !q8_in(b.k) && !q8_in(b.v));
    if (iqr_attn) {
        const bool need_hn = b.recurrent || lr != nullptr ||
                             (sparse_qsa_ && (size_t) b.attn < qsa_weights_.size() &&
                              qsa_weights_[(size_t) b.attn].q.data != nullptr);
        k::iqr::rmsnorm_had_quant_i8(mhc ? g_y_ : x_, nullptr, b.attn_norm, T, (int) N, eps, 0.0f, iqr_xq_, iqr_xs_,
                                     need_hn ? hn_ : nullptr, iqr_mode, cs);
        iqr_x_cur = hn_;
        iqr_k_cur = (int) N;
        iqr_t_cur = T;
        iqr_g256_cur = (iqr_act_mode_ == 1);
    } else if (attn_no_q8) {
        k::native_qsa_rms_norm_weighted(mhc ? g_y_ : x_, b.attn_norm, hn_, (int) N, T, eps, cs);
    } else {
        k::native_qsa_rms_norm_weighted_q8_1(mhc ? g_y_ : x_, b.attn_norm, hn_, xq_, (int) N, T, eps, cs);
    }
    if (nemotron_) {
        if (b.kind == BlockKind::Mamba2) {
            proj(b.ssm_in, hn_, m2_proj_, T, false);
            k::mamba2_step(mamba2_params(), m2_proj_, b.conv, b.conv_bias, b.dt, b.a, b.ssm_d, b.ssm_norm,
                           gdn_conv_[(size_t) b.gdn], gdn_state_[(size_t) b.gdn], hc_, y_, nullptr, y_, nullptr, T, cs);
            proj(b.ssm_out, y_, mix_, T, true);
            steer_block_out(b, T, mix_, cs, 0);
            k::add_inplace(x_, mix_, (int64_t) T * N, cs);
        } else if (b.kind == BlockKind::Attention) {
            const int64_t a = b.attn;
            proj(b.q, hn_, qcur_, T, false);
            proj(b.k, hn_, kcur_, T, false);
            proj(b.v, hn_, vcur_, T, false);
            kv_append_cells((size_t) a, -1, step_, T, kcur_, vcur_, cs);
            if (eager_kv_split_ && kv_streamed((size_t) a)) {
                if (!kv_split_.attend_dense(qcur_, kv_pools((size_t) a), step_, h_step_, opt_.max_cells, qs,
                                            attn_scratch_, attn_, T, window_of(b), cs, err))
                    return false;
            } else {
                k::qsa_dense_attn_batch(qcur_, kv_pools((size_t) a), step_, opt_.max_cells, qs, attn_scratch_, attn_, T,
                                        cs, window_of(b));
            }
            proj(b.o, attn_, mix_, T, true);
            steer_block_out(b, T, mix_, cs, 0);
            k::add_inplace(x_, mix_, (int64_t) T * N, cs);
        } else {
            k::f32_gemv_fp32_mmvf_multi(hn_, N, b.router, rlog_, E, N, E, T, cs);
            k::glm5_router_sigmoid(rlog_, b.router_b, T, (int) E, (int) moe_k(), s.expert_weights_norm,
                                   (float) s.expert_weights_scale, ids_, w_, cs, (int) moe_ced_native_k_eff(),
                                   opt_.moe_ced_theta);
            moe_ring(ml, T, ring, nullptr, cs);
            if (has_shared_) {
                if (q8_in(b.sh_up) && q8_in(b.sh_down)) {
                    k::native_mmvq(b.sh_up.type, b.sh_up.data, xq_, sh_up_, (int) N, (int) FS, T, cs);
                    k::relu2_q8_1(sh_up_, xq_, (int) FS, T, cs);
                    k::native_mmvq(b.sh_down.type, b.sh_down.data, xq_, shared_, (int) FS, (int) N, T, cs);
                } else {
                    proj(b.sh_up, hn_, sh_up_, T, true);
                    k::relu2_f32(sh_up_, sh_up_, (int64_t) T * FS, cs);
                    proj(b.sh_down, sh_up_, shared_, T, true);
                }
            }
            if (!moe_experts(ml, T, ring, segs, cs, err)) return false;
            win_.combine(0, 0, T, w_, has_shared_ ? shared_ : nullptr, moe_out_, nullptr, cs, res_rec_);
            steer_block_out(b, T, moe_out_, cs, 1);
            k::add_inplace(x_, moe_out_, (int64_t) T * N, cs);
        }
        steer(b, T, x_, cs);
        tap_block(b, T, cs);
        return true;
    }
    // a batch window (row_slot_): each row reads and writes its own slot's state, the rows' products shared
    if (b.recurrent) {
        float* state = gdn_state_[(size_t) b.gdn];
        float* hist = gdn_conv_[(size_t) b.gdn];
        const bool defer_gdn = !rows && T > 1 && gdn_rec_qkv_ != nullptr && gdn_local_idx_[(size_t) b.gdn] >= 0;
        const int64_t gidx = defer_gdn ? gdn_local_idx_[(size_t) b.gdn] : 0;
        float* qkv_buf = defer_gdn ? gdn_rec_qkv_ + gidx * gdn_qkv_stride_ : qkv_;
        float* z_buf = z_;
        float* hc_buf = defer_gdn ? gdn_rec_h_ + gidx * gdn_h_stride_ : hc_;
        float* gate_buf = defer_gdn ? gdn_rec_gate_ + gidx * gdn_gb_stride_ : gate_;
        float* beta_buf = defer_gdn ? gdn_rec_beta_ + gidx * gdn_gb_stride_ : beta_;
        if (b.qkv_all.iq != nullptr) {
            k::iqr::gemm(*b.qkv_all.iq, iqr_xq_, iqr_xs_, T, rad_inz_, C + ZV, cs);
            if (T == 1 && !defer_gdn && !lr) {
                qkv_buf = rad_inz_;
                z_buf = rad_inz_ + C;
            } else {
                k::rad_ops::split_rows_f32(rad_inz_, qkv_buf, z_buf, T, C, ZV, cs);
                if (lr) add_lora(lr->gdn_qkv, hn_, N, qkv_buf, C, N, C);
            }
        } else {
            const bool paired =
                iqr_pair(b.qkv, b.z, hn_, qkv_buf, z_buf, T) ||
                (!attn_no_q8 && !iqr_attn && b.qkv.iq == nullptr && b.z.iq == nullptr &&
                 b.qkv.yk == nullptr && b.z.yk == nullptr && b.qkv.hdmd_block == 0 &&
                 b.z.hdmd_block == 0 && q8_in(b.qkv) && q8_in(b.z) &&
                 k::native_mmvq_pair2(b.qkv.type, b.qkv.data, b.z.type, b.z.data, xq_, qkv_buf, z_buf,
                                      (int) N, (int) C, T, cs, (int) ZV));
            if (!paired) proj(b.qkv, hn_, qkv_buf, T, false);
            if (lr) add_lora(lr->gdn_qkv, hn_, N, qkv_buf, C, N, C);
            if (!paired) proj(b.z, hn_, z_buf, T, false);
        }
        // Qwen3.8's verify-window kernels (verify_kernels.hpp), at most kVerifyMaxT rows a launch: alpha/beta with their
        // gates in one; the conv, SiLU and q/k norms of every row in one; the recurrence and the output norm in one,
        // writing ssm_out's q8_1 input as well.  With defer_gdn (T > 1), state and conv history stay untouched during
        // verify and commit_gdn commits only the accepted rows via gdn_commit_layers.
        const bool q8_out = q8_in(b.ssm_out) && b.ssm_out.hdmd_block == 0;
        const size_t q8_row = (size_t) (ZV / 32) * 36;
        const W& wa = b.alpha_f.type >= 0 ? b.alpha_f : b.alpha;
        const W& wb = b.alpha_f.type >= 0 ? b.beta_f : b.beta;
        auto ab = [&](int t0, int n) {
            if (wa.type == kBF16)
                k::gdn_ab_multi(hn_ + (size_t) t0 * N, static_cast<const uint16_t*>(wa.data),
                                static_cast<const uint16_t*>(wb.data), b.dt, b.a, gate_buf + (size_t) t0 * HV,
                                beta_buf + (size_t) t0 * HV, (int) N, (int) HV, n, cs);
            else
                k::gdn_ab_multi(hn_ + (size_t) t0 * N, static_cast<const float*>(wa.data),
                                static_cast<const float*>(wb.data), b.dt, b.a, gate_buf + (size_t) t0 * HV,
                                beta_buf + (size_t) t0 * HV, (int) N, (int) HV, n, cs);
        };
        // rows [t0, t0 + n) from the conv history `hist` and the state `st`, both left after the n rows unless
        // defer_gdn holds them for commit_gdn; conv_snaps / st_snaps: per-row copies when not deferred
        auto run = [&](float* hist, float* st, int t0, int n, const k::GdnRowCopies& conv_snaps,
                       const k::GdnRowCopies& st_snaps) {
            const float* q = qkv_buf + (size_t) t0 * C;
            k::gdn_conv_l2_multi(hist, q, b.conv, hc_buf + (size_t) t0 * C, (int) C, (int) (2 * HK), eps, n, cs, 0,
                                 n == 1, defer_gdn ? nullptr : &conv_snaps);
            if (n > 1 && !defer_gdn) k::gdn_conv_commit(hist, q, (int) C, counts_ + n, cs);
            k::gdn_step_norm_multi(st, hc_buf + (size_t) t0 * C, (int) C, gate_buf + (size_t) t0 * HV,
                                   beta_buf + (size_t) t0 * HV, z_buf + (size_t) t0 * ZV, b.ssm_norm, eps,
                                   y_ + (size_t) t0 * ZV, (int) HK, (int) HV, n, defer_gdn ? nullptr : counts_ + n, cs,
                                   0, q8_out ? (void*) (xq_ + (size_t) t0 * q8_row) : nullptr,
                                   defer_gdn ? nullptr : &st_snaps);
        };
        const int n_snaps = (rows || defer_gdn) ? 0 : std::min(T - 1, n_snap_);
        if (lr && (lr->gdn_a.a || lr->gdn_b.a)) {
            float* araw = qfull_;
            float* braw = qfull_ + (size_t) T * (size_t) HV;
            proj(wa, hn_, araw, T, false);
            proj(wb, hn_, braw, T, false);
            add_lora(lr->gdn_a, hn_, N, araw, HV, N, HV);
            add_lora(lr->gdn_b, hn_, N, braw, HV, N, HV);
            k::loop_gdn_ab_gates(araw, braw, b.dt, b.a, gate_buf, beta_buf, T, (int) HV, cs);
        } else {
            for (int t0 = 0; t0 < T; t0 += k::kVerifyMaxT) ab(t0, std::min(T - t0, k::kVerifyMaxT));
        }
        if (tree_cur_ != nullptr) {
            // Speculative tree verify (omega mode): evaluate each tree node in topological order from its parent's
            // GDN state & conv history, leaving gdn_state_ / gdn_conv_ untouched until commit_tree commits the winning
            // accepted path (100% bitwise identical to sequential autoregressive GDN recurrence).
            const strata::spec::SpecTree& tr = *tree_cur_;
            int child_cnt[strata::spec::SpecTree::kMaxNodes] = {};
            for (int i = 1; i < T; ++i) {
                const int p = tr.parent[i];
                if (p >= 0 && p < T) ++child_cnt[p];
            }
            for (int i0 = 0; i0 < T;) {
                int len = 1;
                while (i0 + len < T && tr.parent[i0 + len] == i0 + len - 1) ++len;
                float* src_s = i0 == 0 ? state : tree_gdn_tmp_[(size_t) tr.parent[i0]];
                const float* src_c = i0 == 0 ? hist : tree_conv_tmp_[(size_t) tr.parent[i0]];
                k::GdnRowCopies conv_snaps{}, st_snaps{};
                for (int k = 0; k < len; ++k) {
                    const int u = i0 + k;
                    const bool need = (k + 1 < len) ? (child_cnt[u] > 1) : (child_cnt[u] > 0);
                    if (need) {
                        conv_snaps.p[k] = tree_conv_tmp_[(size_t) u];
                        st_snaps.p[k] = tree_gdn_tmp_[(size_t) u];
                        conv_snaps.n = st_snaps.n = k + 1;
                    }
                }
                k::gdn_conv_l2_multi(src_c, qkv_buf + (size_t) i0 * C, b.conv,
                                     hc_buf + (size_t) i0 * C, (int) C, (int) (2 * HK), eps, len, cs, 0, false,
                                     conv_snaps.n > 0 ? &conv_snaps : nullptr);
                k::gdn_step_norm_multi(src_s, hc_buf + (size_t) i0 * C, (int) C,
                                       gate_buf + (size_t) i0 * HV, beta_buf + (size_t) i0 * HV,
                                       z_buf + (size_t) i0 * ZV, b.ssm_norm, eps, y_ + (size_t) i0 * ZV,
                                       (int) HK, (int) HV, len, nullptr, cs, 0,
                                       q8_out ? (void*) (xq_ + (size_t) i0 * q8_row) : nullptr,
                                       st_snaps.n > 0 ? &st_snaps : nullptr);
                i0 += len;
            }
        } else if (rows)
            for (int t = 0; t < T;) {   // a slot's rows from its own state (--batch-mtp: two, the state after the first kept)
                const SlotSession& sl = slot_of(t);
                const int n = first_of_two(t) ? 2 : 1;
                k::GdnRowCopies conv_snaps, st_snaps;
                if (n == 2) {
                    conv_snaps.p[0] = sl.conv_snap[(size_t) b.gdn];
                    st_snaps.p[0] = sl.gdn_snap[(size_t) b.gdn];
                    conv_snaps.n = st_snaps.n = 1;
                }
                run(sl.gdn_conv[(size_t) b.gdn], sl.gdn_state[(size_t) b.gdn], t, n, conv_snaps, st_snaps);
                t += n;
            }
        else
            for (int t0 = 0; t0 < T; t0 += k::kVerifyMaxT) {
                const int n = std::min(T - t0, k::kVerifyMaxT);
                k::GdnRowCopies conv_snaps, st_snaps;
                for (int t = t0; t < std::min(t0 + n, n_snaps); ++t) {
                    conv_snaps.p[t - t0] = conv_snap_[(size_t) b.gdn][(size_t) t];
                    st_snaps.p[t - t0] = gdn_snap_[(size_t) b.gdn][(size_t) t];
                    conv_snaps.n = st_snaps.n = t - t0 + 1;
                }
                run(hist, state, t0, n, conv_snaps, st_snaps);
            }
        if (q8_out) k::native_mmvq(b.ssm_out.type, b.ssm_out.data, xq_, mix_, (int) ZV, (int) N, T, cs);
        else proj(b.ssm_out, y_, mix_, T, b.ssm_out.hdmd_block > 0);
        if (lr) add_lora(lr->gdn_out, y_, ZV, mix_, N, ZV, N);
    } else if (tail_cut) {
        // KV-only catch-up for rows 0..T-2; compute Q, attention, O and FFN/MoE for row T - 1 only.
        const int64_t a = b.attn;
        const int64_t t_last = T - 1;
        if (!iqr_pair(b.k, b.v, hn_, kraw_, vcur_, T)) {
            proj(b.k, hn_, kraw_, T, false);
            proj(b.v, hn_, vcur_, T, false);
        }
        if (b.k_norm != nullptr)
            k::native_qsa_rms_norm_rope(kraw_, (int) HD, b.k_norm, kcur_, (int) (T * NKV), (int) HD,
                                        (int) s.rope_dims, eps, rs, pos_k, cs);
        else
            k::native_rope_apply(kraw_, kcur_, (int) (T * NKV), (int) HD, (int) s.rope_dims, rs, pos_k, cs);
        if (opt_.kv_i4r != 0) {
            k::fwht_i4r(kcur_, (int64_t) T * NKV, (int) HD, false, cs);
            k::fwht_i4r(vcur_, (int64_t) T * NKV, (int) HD, false, cs);
        } else if (opt_.kv_tcq != 0) {
            k::fwht256_signed(kcur_, (int64_t) T * NKV, false, cs);
            k::fwht256_signed(vcur_, (int64_t) T * NKV, false, cs);
        } else if (opt_.kv_q4 == 1) {
            k::fwht256_inplace_cuda(kcur_, (int64_t) T * NKV, cs);
            k::fwht256_inplace_cuda(vcur_, (int64_t) T * NKV, cs);
        } else if (opt_.kv_q4 == 2) {
            k::fwht256_inplace_cuda(vcur_, (int64_t) T * NKV, cs);
        }
        kv_append_cells((size_t) a, -1, step_, T, kcur_, vcur_, cs);

        if (b.q.iq != nullptr && b.q.iq->form.rotated && iqr_x_cur == hn_ && iqr_k_cur == (int) N && iqr_t_cur == T &&
            iqr_g256_cur == b.q.iq->form.has_256_group()) {
            const int64_t s_stride = N / (iqr_g256_cur ? 256 : 128);
            k::iqr::gemm(*b.q.iq, iqr_xq_ + (size_t) t_last * (size_t) N, iqr_xs_ + (size_t) t_last * (size_t) s_stride,
                         1, qfull_, b.q.n_out, cs);
        } else {
            const float* hn_last = hn_ + (size_t) t_last * N;
            proj(b.q, hn_last, qfull_, 1, true);
        }
        if (b.q_norm != nullptr)
            k::native_qsa_rms_norm_rope(qfull_, (int) ((has_gate_ ? 2 : 1) * HD), b.q_norm, qcur_, (int) NH, (int) HD,
                                        (int) s.rope_dims, eps, rs, pos_q + (size_t) t_last * NH, cs);
        else
            k::native_rope_apply(qfull_, qcur_, (int) NH, (int) HD, (int) s.rope_dims, rs,
                                 pos_q + (size_t) t_last * NH, cs);
        if (opt_.kv_i4r != 0) k::fwht_i4r(qcur_, NH, (int) HD, false, cs);
        else if (opt_.kv_tcq != 0) k::fwht256_signed(qcur_, NH, false, cs);
        else if (opt_.kv_q4 == 1) k::fwht256_inplace_cuda(qcur_, NH, cs);

        const int32_t* step_last = step_ + (size_t) t_last * k::kStepCount;
        if (eager_kv_split_ && kv_streamed((size_t) a)) {
            if (!kv_split_.attend_dense(qcur_, kv_pools((size_t) a), step_last,
                                        h_step_ + (size_t) t_last * k::kStepCount, opt_.max_cells, qs, attn_scratch_,
                                        attn_, 1, window_of(b), cs, err))
                return false;
        } else {
            k::qsa_dense_attn_batch(qcur_, kv_pools((size_t) a), step_last, opt_.max_cells, qs, attn_scratch_, attn_, 1,
                                    cs, window_of(b));
        }
        if (opt_.kv_i4r != 0) k::fwht_i4r(attn_, NH, (int) HD, true, cs);
        else if (opt_.kv_tcq != 0) k::fwht256_signed(attn_, NH, true, cs);
        else if (opt_.kv_q4 != 0) k::fwht256_inplace_cuda(attn_, NH, cs);
        if (has_gate_) {
            k::native_qsa_gate_apply(attn_, qfull_, attn32_, (int) NH, (int) HD, cs);
            proj(b.o, attn32_, mix_, 1, true);
        } else {
            proj(b.o, attn_, mix_, 1, true);
        }
    } else {
        const int64_t a = b.attn;
        // plamo3's fused Q, K and V: one product for one row (its Q, K and V side by side in qfull_, which holds twice
        // the queries), three for more (a row's three would interleave with the next's)
        float *kr = kraw_, *vc = vcur_;
        if (b.qkv_all.data != nullptr && T == 1) {
            proj(b.qkv_all, hn_, qfull_, T, false);
            kr = qfull_ + NH * HD;
            vc = kr + NKV * HD;
        } else if (T == 1 && b.q.type == kBF16 && b.k.type == kBF16 && b.v.type == kBF16 &&
                   b.q.hdmd_block == 0 && b.k.hdmd_block == 0 && b.v.hdmd_block == 0 &&
                   k::bf16_gemv_fp32_triple(hn_, static_cast<const uint16_t*>(b.q.data), qfull_, b.q.n_out,
                                            static_cast<const uint16_t*>(b.k.data), kraw_, b.k.n_out,
                                            static_cast<const uint16_t*>(b.v.data), vcur_, b.v.n_out, b.q.n_in, cs)) {
        } else {
            proj(b.q, hn_, qfull_, T, false);
            if (!iqr_pair(b.k, b.v, hn_, kraw_, vcur_, T)) {
                proj(b.k, hn_, kraw_, T, false);
                proj(b.v, hn_, vcur_, T, false);
            }
        }
        if (lr) {
            const int64_t qw = (has_gate_ ? 2 : 1) * NH * HD;
            add_lora(lr->attn_q, hn_, N, qfull_, qw, N, qw);
            add_lora(lr->attn_k, hn_, N, kr, NKV * HD, N, NKV * HD);
            add_lora(lr->attn_v, hn_, N, vc, NKV * HD, N, NKV * HD);
        }
        if (b.q_norm != nullptr)
            k::native_qsa_rms_norm_rope(qfull_, (int) ((has_gate_ ? 2 : 1) * HD), b.q_norm, qcur_, (int) (T * NH), (int) HD,
                                        (int) s.rope_dims, eps, rs, pos_q, cs);
        else
            k::native_rope_apply(qfull_, qcur_, (int) (T * NH), (int) HD, (int) s.rope_dims, rs, pos_q, cs);
        if (b.k_norm != nullptr)
            k::native_qsa_rms_norm_rope(kr, (int) HD, b.k_norm, kcur_, (int) (T * NKV), (int) HD,
                                        (int) s.rope_dims, eps, rs, pos_k, cs);
        else
            k::native_rope_apply(kr, kcur_, (int) (T * NKV), (int) HD, (int) s.rope_dims, rs, pos_k, cs);
        // --kv q4_0: K, V and the queries rotated (kv_q4.hpp); k8v4: V alone; tcq4/5 or i4r/i6r: all three with signs
        // (kv_tcq.hpp, kv_i4r.hpp); the output back below
        if (opt_.kv_i4r != 0) {
            k::fwht_i4r(kcur_, (int64_t) T * NKV, (int) HD, false, cs);
            k::fwht_i4r(vc, (int64_t) T * NKV, (int) HD, false, cs);
            k::fwht_i4r(qcur_, (int64_t) T * NH, (int) HD, false, cs);
        } else if (opt_.kv_tcq != 0) {
            k::fwht256_signed(kcur_, (int64_t) T * NKV, false, cs);
            k::fwht256_signed(vc, (int64_t) T * NKV, false, cs);
            k::fwht256_signed(qcur_, (int64_t) T * NH, false, cs);
        } else if (opt_.kv_q4 == 1) {
            k::fwht256_inplace_cuda(kcur_, (int64_t) T * NKV, cs);
            k::fwht256_inplace_cuda(vc, (int64_t) T * NKV, cs);
            k::fwht256_inplace_cuda(qcur_, (int64_t) T * NH, cs);
        } else if (opt_.kv_q4 == 2) {
            k::fwht256_inplace_cuda(vc, (int64_t) T * NKV, cs);
        }
        if (!rows) {
            kv_append_cells((size_t) a, -1, step_, T, kcur_, vc, cs);
        } else {
            for (int t = 0; t < T; ++t)
                kv_append_cells((size_t) a, row_slot_[(size_t) t], step_ + (size_t) t * k::kStepCount, 1,
                                kcur_ + (size_t) t * NKV * HD, vc + (size_t) t * NKV * HD, cs);
        }
        auto append_qsa_indexer = [&](const QsaWeights& w, const k::QsaIndexerBuffers& ib) -> bool {
            if (!rows && (T == 1 || qsa_tail_snap_[(size_t) a].empty())) {
                k::native_qsa_indexer_append_steps(qsa_raw_, step_ + k::kStepPos, k::kStepCount, T, 0, w.k_norm, eps,
                                                   ib, qs, opt_.max_cells, rs, cs, w.block_norm, qsa_bf16_table_);
                return true;
            }
            for (int t = 0; t < T; ++t) {
                k::native_qsa_indexer_append(qsa_raw_ + (size_t) t * 128, step_ + (size_t) t * k::kStepCount,
                                             0, w.k_norm, eps, ib, qs, opt_.max_cells, rs, cs, w.block_norm,
                                             qsa_bf16_table_);
                if (t < T - 1 && t < (int) qsa_tail_snap_[(size_t) a].size() &&
                    !strata::gpu::copy_async(qsa_tail_snap_[(size_t) a][(size_t) t], ib.tail, size_t(3) * 128 * 4, cs)) {
                    err = "plain model: copying the QSA tail"; return false;
                }
            }
            return true;
        };
        if (sparse_qsa_ && qsa_short_ && (size_t) a < qsa_weights_.size() && qsa_weights_[(size_t) a].q.data) {
            // dense runtime override (!qsa_runtime_on_): keep indexer keys current, attend densely
            const QsaWeights& w = qsa_weights_[(size_t) a];
            const auto& ib = qsa_index_[(size_t) a];
            proj(w.k, hn_, qsa_raw_, T, false);
            if (!append_qsa_indexer(w, ib)) return false;
            if (twindex_ && (size_t) a < qsa_ord_of_.size() && twindex_->has_layer(qsa_ord_of_[(size_t) a])) {
                const k::TwindexRopeArgs rp = k::twindex_make_rope_args(rs, 64, qsa_bf16_table_, 0);
                twindex_->compress_steps(qsa_ord_of_[(size_t) a], step_ + k::kStepPos, k::kStepCount, T, opt_.max_cells,
                                         cs, &rp);
            }
            if (eager_kv_split_ && kv_streamed((size_t) a)) {
                if (!kv_split_.attend_dense(qcur_, kv_pools((size_t) a), step_, h_step_, opt_.max_cells, qs,
                                            attn_scratch_, attn_, T, window_of(b), cs, err))
                    return false;
            } else {
                k::qsa_dense_attn_batch(qcur_, kv_pools((size_t) a), step_, opt_.max_cells, qs, attn_scratch_, attn_, T,
                                        cs, window_of(b));
            }
        } else if (sparse_qsa_ && qsa_below_bound_ && (size_t) a < qsa_weights_.size() && qsa_weights_[(size_t) a].q.data) {
            // Below the QSA exactness bound (pos + 1 <= 2051): keep indexer keys current, reuse qsa_ids_ filled once
            // at the start of record_window, skip per-layer query/scores/top-k, and attend with qsa_decode_attn_batch.
            const QsaWeights& w = qsa_weights_[(size_t) a];
            const auto& ib = qsa_index_[(size_t) a];
            proj(w.k, hn_, qsa_raw_, T, false);
            if (!append_qsa_indexer(w, ib)) return false;
            if (twindex_ && (size_t) a < qsa_ord_of_.size() && twindex_->has_layer(qsa_ord_of_[(size_t) a])) {
                const k::TwindexRopeArgs rp = k::twindex_make_rope_args(rs, 64, qsa_bf16_table_, 0);
                twindex_->compress_steps(qsa_ord_of_[(size_t) a], step_ + k::kStepPos, k::kStepCount, T, opt_.max_cells,
                                         cs, &rp);
            }
            const bool prof = qsa_scan_prof_ && !qsa_short_;
            auto prof_mark = [&](int slot) {
                if (!prof) return;
                if (qsa_scan_prof_events_) strata::gpu::event_record(qsa_prof_layer_ev_[(size_t) a][(size_t) slot], cs);
                else k::gpu_stamp(qsa_prof_dev_, (int) (2 + (size_t) a * 4 + (size_t) slot), cs);
            };
            prof_mark(0);
            prof_mark(1);
            prof_mark(2);
            if (eager_kv_split_ && kv_streamed((size_t) a)) {
                if (!kv_split_.attend_sparse(qcur_, kv_pools((size_t) a), qsa_ids_, step_, h_step_, 2052, qs,
                                             attn_scratch_, attn_, T, cs, err))
                    return false;
            } else {
                k::qsa_decode_attn_batch(qcur_, kv_pools((size_t) a), qsa_ids_, step_, 2052, qs, attn_scratch_, attn_,
                                         T, cs);
            }
            prof_mark(3);
        } else if (sparse_qsa_ && (size_t) a < qsa_weights_.size() && qsa_weights_[(size_t) a].q.data) {
            const QsaWeights& w = qsa_weights_[(size_t) a];
            const auto& ib = qsa_index_[(size_t) a];
            proj(w.q, hn_, qsa_query_, T, false);
            proj(w.k, hn_, qsa_raw_, T, false);
            k::native_qsa_rms_norm_rope(qsa_query_, 128, w.q_norm, qsa_query_, T * 4, 128, 64, eps, rs, pos_k, cs,
                                        qsa_bf16_table_);
            if (!append_qsa_indexer(w, ib)) return false;
            const bool tw_ready =
                twindex_ && (size_t) a < qsa_ord_of_.size() && twindex_->has_layer(qsa_ord_of_[(size_t) a]);
            const k::TwindexRopeArgs tw_rp =
                tw_ready ? k::twindex_make_rope_args(rs, 64, qsa_bf16_table_, 0) : k::TwindexRopeArgs{};
            if (tw_ready)
                twindex_->compress_steps(qsa_ord_of_[(size_t) a], step_ + k::kStepPos, k::kStepCount, T, opt_.max_cells,
                                         cs, &tw_rp);
            const bool use_tw = tw_ready && qsa_use_tw_;
            const int64_t blocks = opt_.max_cells / 4 + 1;
            const bool prof = qsa_scan_prof_ && !qsa_short_;
            auto prof_mark = [&](int slot) {
                if (!prof) return;
                if (qsa_scan_prof_events_) strata::gpu::event_record(qsa_prof_layer_ev_[(size_t) a][(size_t) slot], cs);
                else k::gpu_stamp(qsa_prof_dev_, (int) (2 + (size_t) a * 4 + (size_t) slot), cs);
            };
            prof_mark(0);
            if (use_tw) {
                twindex_->select(qsa_ord_of_[(size_t) a], ib.dead, qsa_query_, step_, T, 2052, true, qs, qsa_ids_, cs,
                                 0, &tw_rp);
                prof_mark(1);
                prof_mark(2);
            } else {
                k::qsa_block_scores(ib.pooled, ib.dead, qsa_query_, step_, T, blocks, qs, qsa_scores_, cs);
                prof_mark(1);
                k::qsa_block_topk_with_current(qsa_scores_, step_, T, blocks, 2052, qs, qsa_ids_, cs);
                prof_mark(2);
            }
            if (eager_kv_split_ && kv_streamed((size_t) a)) {
                if (!kv_split_.attend_sparse(qcur_, kv_pools((size_t) a), qsa_ids_, step_, h_step_, 2052, qs,
                                             attn_scratch_, attn_, T, cs, err))
                    return false;
            } else {
                k::qsa_decode_attn_batch(qcur_, kv_pools((size_t) a), qsa_ids_, step_, 2052, qs, attn_scratch_, attn_,
                                         T, cs);
            }
            prof_mark(3);
        } else if (rows) {   // each row over its own slot's cells
            for (int t = 0; t < T; ++t)
                k::qsa_dense_attn_batch(qcur_ + (size_t) t * NH * HD, kv_pools((size_t) a, row_slot_[(size_t) t]),
                                        step_ + (size_t) t * k::kStepCount, opt_.max_cells, qs, attn_scratch_,
                                        attn_ + (size_t) t * NH * HD, 1, cs, window_of(b));
        } else {
            if (eager_kv_split_ && kv_streamed((size_t) a)) {
                if (!kv_split_.attend_dense(qcur_, kv_pools((size_t) a), step_, h_step_, opt_.max_cells, qs,
                                            attn_scratch_, attn_, T, window_of(b), cs, err))
                    return false;
            } else {
                k::qsa_dense_attn_batch(qcur_, kv_pools((size_t) a), step_, opt_.max_cells, qs, attn_scratch_, attn_, T,
                                        cs, window_of(b));
            }
        }
        if (opt_.kv_i4r != 0) k::fwht_i4r(attn_, (int64_t) T * NH, (int) HD, true, cs);
        else if (opt_.kv_tcq != 0) k::fwht256_signed(attn_, (int64_t) T * NH, true, cs);
        else if (opt_.kv_q4 != 0) k::fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        if (has_gate_) {
            k::native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
            proj(b.o, attn32_, mix_, T, true);
            if (lr) add_lora(lr->attn_o, attn32_, NH * HD, mix_, N, NH * HD, N);
        } else {
            proj(b.o, attn_, mix_, T, true);
            if (lr) add_lora(lr->attn_o, attn_, NH * HD, mix_, N, NH * HD, N);
        }
    }
    if (tp_phase == TpBlockPhase::AttnOnly) return true;
    }  // end AttnOnly / Full mixer section
    steer_block_out(b, ffn_t, mix_, cs, 0);
    bool ffn_add_pending = false;
    if (mhc) {
        k::glm5_hc_post(mix_, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs, 2);
        route(b.hc_ffn_fn, b.hc_ffn_bias);
    } else if (b.attn_post != nullptr) {   // plamo3: the mixer's output normed before the add
        k::native_qsa_rms_norm_weighted(mix_, b.attn_post, hn_, (int) N, ffn_t, eps, cs);
        k::add_inplace(ffn_x, hn_, (int64_t) ffn_t * N, cs);
    } else {
        ffn_add_pending = true;
    }

    auto post_norm = [&](bool with_q8) {
        if (ffn_add_pending) {
            k::native_qsa_add_rms_norm_weighted(ffn_x, mix_, b.post_norm, hn_, (int) N, ffn_t, eps, cs,
                                                with_q8 ? xq_ : nullptr);
            ffn_add_pending = false;
        } else if (with_q8) {
            k::native_qsa_rms_norm_weighted_q8_1(mhc ? g_y_ : ffn_x, b.post_norm, hn_, xq_, (int) N, ffn_t, eps, cs);
        } else {
            k::native_qsa_rms_norm_weighted(mhc ? g_y_ : ffn_x, b.post_norm, hn_, (int) N, ffn_t, eps, cs);
        }
    };

    if (dense_ || b.dense_ffn) {   // qwen35's FFN or a leading dense block: the shared expert's products, from the norm's q8_1 rows where the weights take them
        const bool iqr_ffn = (b.gu_all.iq != nullptr || (b.sh_gate.iq != nullptr && b.sh_up.iq != nullptr)) &&
                             b.sh_down.iq != nullptr;
        const bool hdmd_ffn = !iqr_ffn && b.sh_gate.hdmd_block > 0 && b.sh_gate.hdmd_block == b.sh_up.hdmd_block &&
                              b.sh_gate.hdmd_signs == b.sh_up.hdmd_signs && q8_in(b.sh_gate) && q8_in(b.sh_up) &&
                              q8_in(b.sh_down);
        const bool q8 = !iqr_ffn && q8_in(b.sh_gate) && q8_in(b.sh_up) && q8_in(b.sh_down) &&
                        b.sh_gate.hdmd_block == 0 && b.sh_up.hdmd_block == 0 && b.sh_down.hdmd_block == 0;
        if (iqr_ffn) {
            const float* fn_in = ffn_add_pending ? mix_ : (mhc ? g_y_ : ffn_x);
            float* fn_res = ffn_add_pending ? ffn_x : nullptr;
            k::iqr::rmsnorm_had_quant_i8(fn_in, fn_res, b.post_norm, ffn_t, (int) N, eps, 0.0f, iqr_xq_, iqr_xs_,
                                         lr ? hn_ : nullptr, iqr_mode, cs);
            ffn_add_pending = false;
            const bool has_down_lora = lr != nullptr && lr->mlp_down.a != nullptr;
            if (b.gu_all.iq != nullptr) {
                k::iqr::gemm(*b.gu_all.iq, iqr_xq_, iqr_xs_, ffn_t, sh_gate_, 2 * FS, cs);
                if (lr && lr->mlp_up.a) add_lora(lr->mlp_up, hn_, N, sh_gate_ + FS, 2 * FS, N, FS);
                k::iqr::gated_had_quant_i8(sh_gate_, nullptr, ffn_t, (int) FS, k::iqr::ActMode::SiLU, iqr_xq_, iqr_xs_,
                                           has_down_lora ? sh_up_ : nullptr, iqr_mode, cs);
            } else {
                static const bool pair_on = [] {
                    const char* v = strata::env_get("LFUSE_PAIR");
                    return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                }();
                if (pair_on && b.sh_gate.iq->form.rotated && b.sh_up.iq->form.rotated &&
                    b.sh_gate.iq->cols == b.sh_up.iq->cols &&
                    b.sh_gate.iq->form.has_256_group() == b.sh_up.iq->form.has_256_group()) {
                    if ((b.sh_gate.iq->rows % 128) != 0 && (b.sh_up.iq->rows % 128) == 0) {
                        k::iqr::gemm_pair_ex(*b.sh_up.iq, *b.sh_gate.iq, iqr_xq_, iqr_xs_, ffn_t, sh_up_, FS, 0,
                                             sh_gate_, FS, 0, cs);
                    } else {
                        k::iqr::gemm_pair_ex(*b.sh_gate.iq, *b.sh_up.iq, iqr_xq_, iqr_xs_, ffn_t, sh_gate_, FS, 0,
                                             sh_up_, FS, 0, cs);
                    }
                } else {
                    k::iqr::gemm(*b.sh_gate.iq, iqr_xq_, iqr_xs_, ffn_t, sh_gate_, FS, cs);
                    k::iqr::gemm(*b.sh_up.iq, iqr_xq_, iqr_xs_, ffn_t, sh_up_, FS, cs);
                }
                if (lr && lr->mlp_up.a) add_lora(lr->mlp_up, hn_, N, sh_up_, FS, N, FS);
                k::iqr::gated_had_quant_i8(sh_gate_, sh_up_, ffn_t, (int) FS, k::iqr::ActMode::SiLU, iqr_xq_, iqr_xs_,
                                           has_down_lora ? sh_up_ : nullptr, iqr_mode, cs);
            }
            const bool fused_add = tp_degree_ <= 1 && !mhc && b.ffn_post == nullptr && !has_down_lora &&
                                   !k::cvec().covers_block_out(s.physical_layer(visit));
            k::iqr::gemm(*b.sh_down.iq, iqr_xq_, iqr_xs_, ffn_t, fused_add ? ffn_x : moe_out_, N, cs, fused_add);
            if (fused_add) {
                steer(b, ffn_t, ffn_x, cs);
                if (!tail_cut) tap_block(b, T, cs);
                return true;
            }
            if (has_down_lora) add_lora(lr->mlp_down, sh_up_, FS, moe_out_, N, FS, N);
        } else if (hdmd_ffn) {
            post_norm(false);
            k::hadamard_rows(hn_, hdmd_buf_, ffn_t, N, b.sh_gate.hdmd_block, b.sh_gate.hdmd_signs, cs);
            k::quantize_q8_1(hdmd_buf_, xq_, (int) N, ffn_t, k::Q81Rule::Decode, cs);
            if (!k::native_mmvq_pair2(b.sh_gate.type, b.sh_gate.data, b.sh_up.type, b.sh_up.data, xq_, sh_gate_,
                                      sh_up_, (int) N, (int) FS, ffn_t, cs)) {
                k::native_mmvq(b.sh_gate.type, b.sh_gate.data, xq_, sh_gate_, (int) N, (int) FS, ffn_t, cs);
                k::native_mmvq(b.sh_up.type, b.sh_up.data, xq_, sh_up_, (int) N, (int) FS, ffn_t, cs);
            }
            if (lr) add_lora(lr->mlp_up, hn_, N, sh_up_, FS, N, FS);
            k::native_swiglu_f32(sh_gate_, sh_up_, sh_gate_, (int) FS, ffn_t, cs);
            proj(b.sh_down, sh_gate_, moe_out_, ffn_t, true);
            if (lr) add_lora(lr->mlp_down, sh_gate_, FS, moe_out_, N, FS, N);
        } else if (!q8) {
            yskn_x_cur = nullptr;
            post_norm(false);
            const bool yskn_ffn = b.sh_gate.yk != nullptr && b.sh_up.yk != nullptr && b.sh_down.yk != nullptr && !lr &&
                                  (ffn_t <= k::kYsknMaxRows || (ffn_t <= k::kYsknMmaRows && k::yskn_mma_take(ffn_t, cs))) &&
                                  b.sh_up.yk->perm_out == nullptr && b.sh_down.yk->perm_in == nullptr &&
                                  b.sh_up.yk->rows == b.sh_up.yk->rows_used && b.sh_up.yk->rows == b.sh_down.yk->cols;
            if (yskn_ffn) {
                const k::YsknDev& wg = *b.sh_gate.yk;
                const k::YsknDev& wu = *b.sh_up.yk;
                const k::YsknDev& wd = *b.sh_down.yk;
                const k::YsknScratch sg = k::yskn_scratch_parts(wg, yskn_scratch_);
                k::yskn_act(wg, hn_, b.sh_gate.n_in, ffn_t, sg.xq, sg.alpha, cs);
                // sh_up_ ([max_t, FS] FP32) is unused here and holds xq_down + alpha_down without aliasing yskn_scratch_
                auto* tmp = reinterpret_cast<uint8_t*>(sh_up_);
                const size_t xq_bytes = (((size_t) ffn_t * (size_t) wd.cols) + 255) / 256 * 256;
                auto* xq_d = reinterpret_cast<int8_t*>(tmp);
                auto* alpha_d = reinterpret_cast<float*>(tmp + xq_bytes);
                const bool dual_fuse = wg.n_workers == 1 && wg.perm_out == nullptr && wg.rows == wg.rows_used &&
                                       wg.rows == wd.cols && wu.sign_in == wg.sign_in && wu.perm_in == wg.perm_in &&
                                       wu.cols == wg.cols;
                if (dual_fuse) {
                    // sh_gate_ is allocated as T * FS * 8 bytes (exact fit for nw=1 int64 part_gate)
                    auto* part_g = reinterpret_cast<int64_t*>(sh_gate_);
                    k::yskn_gemv_auto(wg, sg.xq, sg.alpha, ffn_t, part_g, cs);
                    const k::YsknScratch su = k::yskn_scratch_parts(wu, yskn_scratch_);
                    k::yskn_gemv_auto(wu, su.xq, su.alpha, ffn_t, su.part, cs);
                    k::yskn_finish_gate_up_swiglu_act(wg, part_g, wu, su.part, su.alpha, wd, ffn_t, xq_d, alpha_d, cs);
                } else {
                    k::yskn_gemv_auto(wg, sg.xq, sg.alpha, ffn_t, sg.part, cs);
                    k::yskn_finish(wg, sg.part, sg.alpha, ffn_t, sh_gate_, FS, cs);
                    const k::YsknScratch su = k::yskn_scratch_parts(wu, yskn_scratch_);
                    if (wu.sign_in != wg.sign_in || wu.perm_in != wg.perm_in || wu.cols != wg.cols)
                        k::yskn_act(wu, hn_, b.sh_up.n_in, ffn_t, su.xq, su.alpha, cs);
                    k::yskn_gemv_auto(wu, su.xq, su.alpha, ffn_t, su.part, cs);
                    k::yskn_finish_swiglu_act(wu, su.part, su.alpha, sh_gate_, FS, wd, ffn_t, xq_d, alpha_d, cs);
                }
                const k::YsknScratch sd = k::yskn_scratch_parts(wd, yskn_scratch_);
                k::yskn_gemv_auto(wd, xq_d, alpha_d, ffn_t, sd.part, cs);
                const bool fused_add = tp_degree_ <= 1 && !mhc && b.ffn_post == nullptr &&
                                       !k::cvec().covers_block_out(s.physical_layer(visit));
                if (fused_add) {
                    k::yskn_finish(wd, sd.part, alpha_d, ffn_t, ffn_x, N, cs, true);
                    steer(b, ffn_t, ffn_x, cs);
                    if (!tail_cut) tap_block(b, T, cs);
                    return true;
                }
                k::yskn_finish(wd, sd.part, alpha_d, ffn_t, moe_out_, N, cs);
            } else {
                if (ffn_t == 1 && !lr && b.sh_gate.type == kBF16 && b.sh_up.type == kBF16 &&
                    b.sh_gate.hdmd_block == 0 && b.sh_up.hdmd_block == 0 &&
                    k::bf16_gemv_fp32_swiglu(hn_, static_cast<const uint16_t*>(b.sh_gate.data),
                                             static_cast<const uint16_t*>(b.sh_up.data), sh_gate_, N, FS, cs)) {
                } else {
                    proj(b.sh_gate, hn_, sh_gate_, ffn_t, true);   // (each quantizes hn_ again: a file may mix the types)
                    proj(b.sh_up, hn_, sh_up_, ffn_t, true);
                    if (lr) add_lora(lr->mlp_up, hn_, N, sh_up_, FS, N, FS);
                    k::native_swiglu_f32(sh_gate_, sh_up_, sh_gate_, (int) FS, ffn_t, cs);
                }
                proj(b.sh_down, sh_gate_, moe_out_, ffn_t, true);
                if (lr) add_lora(lr->mlp_down, sh_gate_, FS, moe_out_, N, FS, N);
            }
        } else {
            post_norm(true);
            float* up = sh_up_;
            if (b.gu_all.data != nullptr && ffn_t == 1) {   // plamo3's fused gate and up: one product for one row
                k::native_mmvq(b.gu_all.type, b.gu_all.data, xq_, sh_gate_, (int) N, (int) (2 * FS), ffn_t, cs);
                up = sh_gate_ + FS;
            } else if (!k::native_mmvq_pair2(b.sh_gate.type, b.sh_gate.data, b.sh_up.type, b.sh_up.data, xq_, sh_gate_,
                                             sh_up_, (int) N, (int) FS, ffn_t, cs)) {
                k::native_mmvq(b.sh_gate.type, b.sh_gate.data, xq_, sh_gate_, (int) N, (int) FS, ffn_t, cs);
                k::native_mmvq(b.sh_up.type, b.sh_up.data, xq_, sh_up_, (int) N, (int) FS, ffn_t, cs);
            }
            if (lr) add_lora(lr->mlp_up, hn_, N, up, FS, N, FS);
            if (lr && lr->mlp_down.a) {
                k::native_swiglu_f32(sh_gate_, up, sh_gate_, (int) FS, ffn_t, cs);
                k::quantize_q8_1(sh_gate_, xq_, (int) FS, ffn_t, k::Q81Rule::Decode, cs);
                k::native_mmvq(b.sh_down.type, b.sh_down.data, xq_, moe_out_, (int) FS, (int) N, ffn_t, cs);
                add_lora(lr->mlp_down, sh_gate_, FS, moe_out_, N, FS, N);
            } else {
                k::native_swiglu_q8_1(sh_gate_, up, xq_, (int) FS, ffn_t, cs);
                k::native_mmvq(b.sh_down.type, b.sh_down.data, xq_, moe_out_, (int) FS, (int) N, ffn_t, cs);
            }
        }
        if (tp_phase == TpBlockPhase::FfnOnly) return true;
        steer_block_out(b, ffn_t, moe_out_, cs, 1);
        if (mhc) {
            k::glm5_hc_post(moe_out_, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs, 2);
            if (s.physical_layer(visit) == s.mhc_end - 1) k::glm5_hc_mean(g_hs_, x_, N, T, cs, 2);
        } else if (b.ffn_post != nullptr) {   // plamo3: the FFN's output normed before the add
            k::native_qsa_rms_norm_weighted(moe_out_, b.ffn_post, hn_, (int) N, ffn_t, eps, cs);
            k::add_inplace(ffn_x, hn_, (int64_t) ffn_t * N, cs);
        } else {
            k::add_inplace(ffn_x, moe_out_, (int64_t) ffn_t * N, cs);
        }
        if (!mhc || s.physical_layer(visit) == s.mhc_end - 1) {
            steer(b, ffn_t, ffn_x, cs);
            if (!tail_cut) tap_block(b, T, cs);
        }
        return true;
    }

    // the MoE: route, publish, the shared expert while the host serves, then the experts and the combine
    const bool sh_q8 = has_shared_ && q8_in(b.sh_gate) && q8_in(b.sh_up) && q8_in(b.sh_down);
    if (tp_pre_routed_) {
        // Under TP MoE, tp_stage_forward already ran post_norm, broadcast Rank 0's ids/weights, and filtered ownership.
        moe_ring(ml, ffn_t, ring, nullptr, cs);
    } else {
        post_norm(sh_q8);
        k::f32_gemv_fp32_mmvf_multi(hn_, N, b.router, rlog_, E, N, E, ffn_t, cs);
        moe_ring(ml, ffn_t, ring, rlog_, cs);
    }
    const bool gated_sh = has_shared_ && s.shared_expert_gated;
    if (has_shared_ && !sh_q8) {   // in FP32 between the products
        if (ffn_t == 1 && b.sh_gate.type == kBF16 && b.sh_up.type == kBF16 &&
            b.sh_gate.hdmd_block == 0 && b.sh_up.hdmd_block == 0 &&
            k::bf16_gemv_fp32_swiglu(hn_, static_cast<const uint16_t*>(b.sh_gate.data),
                                     static_cast<const uint16_t*>(b.sh_up.data), sh_gate_, N, FS, cs)) {
        } else {
            proj(b.sh_gate, hn_, sh_gate_, ffn_t, true);
            proj(b.sh_up, hn_, sh_up_, ffn_t, true);
            k::native_swiglu_f32(sh_gate_, sh_up_, sh_gate_, (int) FS, ffn_t, cs);
        }
        proj(b.sh_down, sh_gate_, shared_, ffn_t, true);
        if (gated_sh) k::f32_gemv_fp32_mmvf_multi(hn_, N, b.sh_gate_inp, sh_g_, 1, N, 1, ffn_t, cs);
    } else if (has_shared_) {
        if (!k::native_mmvq_pair(b.sh_gate.type, b.sh_gate.data, b.sh_up.data, xq_, sh_gate_, sh_up_, (int) N,
                                 (int) FS, ffn_t, cs)) {
            k::native_mmvq(b.sh_gate.type, b.sh_gate.data, xq_, sh_gate_, (int) N, (int) FS, ffn_t, cs);
            k::native_mmvq(b.sh_up.type, b.sh_up.data, xq_, sh_up_, (int) N, (int) FS, ffn_t, cs);
        }
        k::native_swiglu_q8_1(sh_gate_, sh_up_, xq_, (int) FS, ffn_t, cs);
        k::native_mmvq(b.sh_down.type, b.sh_down.data, xq_, shared_, (int) FS, (int) N, ffn_t, cs);
        if (gated_sh) k::f32_gemv_fp32_mmvf_multi(hn_, N, b.sh_gate_inp, sh_g_, 1, N, 1, ffn_t, cs);
    }
    if (!moe_experts(ml, ffn_t, ring, segs, cs, err)) return false;
    const bool fuse_add = tp_degree_ <= 1 && res_rec_ && !k::cvec().covers_block_out(s.physical_layer(visit));
    if (fuse_add) {
        win_.combine(0, 0, ffn_t, w_, has_shared_ ? shared_ : nullptr, ffn_x, gated_sh ? sh_g_ : nullptr, cs, true, true);
    } else {
        win_.combine(0, 0, ffn_t, w_, has_shared_ ? shared_ : nullptr, moe_out_, gated_sh ? sh_g_ : nullptr, cs, res_rec_);
        if (tp_phase == TpBlockPhase::FfnOnly) return true;
        steer_block_out(b, ffn_t, moe_out_, cs, 1);
        k::add_inplace(ffn_x, moe_out_, (int64_t) ffn_t * N, cs);
    }
    steer(b, ffn_t, ffn_x, cs);
    if (!tail_cut) tap_block(b, T, cs);
    return true;
}

// A MoE layer's routing for the window's ring: published to the host (its CPU experts and plan) or, in the window's
// graph for every routed expert in VRAM (res_rec_), the plan built on the device and the ids kept for the host's counts
// (res_count); then the experts' input rows.  `rlog`: the router's logits, routed here (the softmax top k, with the
// doorbell in the same launch where that takes the shape); null: ids_ / w_ routed already (GLM's sigmoid router).
void PlainModel::moe_ring(int64_t ml, int T, uint32_t& ring, const float* rlog, strata::gpu::Stream cs) {
    const int64_t E = spec_.n_expert, K = moe_k();
    const bool rnorm = softmax_router_norm();
    const float rscale = (float) spec_.routed_scaling_factor;
    const int ced_nk = (int) moe_ced_native_k_eff();
    const float ced_th = opt_.moe_ced_theta;
    const bool ced_on = (ced_nk > (int) K) || (ced_th > 0.0f && ced_th < 0.99f);
    ++ring;
    if (res_rec_) {
        if (rlog != nullptr) k::router_top10(rlog, T, (int) E, (int) K, ids_, w_, cs, rnorm, rscale, ced_nk, ced_th);
        win_.resident_plan(res_d_ + ml * E, 0, T, ids_, ring, cs);
        if (!tier_whole_ || opt_.vram_elastic || route_dump_ != nullptr || !disp_.usage.empty())
            k::copy_i32_from_mapped(m_rroute_ + (size_t) (ring - 1) * (size_t) (opt_.max_t * K), ids_, (int64_t) T * K, cs);
    } else if (rlog == nullptr || !rnorm || rscale != 1.0f || ced_on || !win_.route_publish(0, T, rlog, ids_, w_, hn_, cs)) {
        if (rlog != nullptr) k::router_top10(rlog, T, (int) E, (int) K, ids_, w_, cs, rnorm, rscale, ced_nk, ced_th);
        win_.doorbell(0, T, hn_, ids_, w_, cs);
    }
    win_.expert_input(0, T, hn_, cs, false, true);
}

// The ring's experts into win_.parts() (a segmented window's graph ends first, where the host answers the ring)
bool PlainModel::moe_experts(int64_t ml, int T, uint32_t ring, std::vector<strata::gpu::Graph*>& segs,
                             strata::gpu::Stream cs, std::string& err) {
    if (eager_kv_split_ || tp_degree_ > 1) {
        if (!res_rec_) {
            if (!strata::gpu::stream_sync(cs)) {
                err = std::string("plain model: eager MoE sync: ") + strata::gpu::last_error();
                return false;
            }
            if (!win_.answer(ring, 0, 1, 0, T, ml, &PlainModel::pool_fn, this, err)) return false;
            if (!win_.sync_copies()) {
                err = std::string("plain model: eager MoE copy sync: ") + strata::gpu::last_error();
                return false;
            }
        }
        MoeExpertsMode mode;
        mode.resident = res_rec_;
        mode.direct_combine = res_rec_;
        return win_.experts(ml, ring, 0, 1, 0, T, cs, err, mode);
    }
    if (win_.segmented() && !res_rec_) {
        strata::gpu::Graph* g = nullptr;
        if (!strata::gpu::end_capture(cs, &g)) {
            err = std::string("plain model: segment capture: ") + strata::gpu::last_error();
            return false;
        }
        segs.push_back(g);
        if (!strata::gpu::begin_capture(cs)) { err = "plain model: begin capture failed"; return false; }
    }
    MoeExpertsMode mode;
    mode.resident = res_rec_;
    mode.direct_combine = res_rec_;
    return win_.experts(ml, ring, 0, 1, 0, T, cs, err, mode);
}

// the DFlash2 tap of a block: its completed output (the plain residual has one hc stream), the window's rows
void PlainModel::tap_block(const Block& b, int T, strata::gpu::Stream cs) {
    const int64_t l = &b >= blocks_.data() && &b < blocks_.data() + blocks_.size() ? &b - blocks_.data() : -1;
    tap_rows(l, x_, 1, T, 0, true, cs);
}

// A tapped layer's completed output (R: [T][hc][n_embd], the mean of the hc streams: GLM-5.3-Flash's four, as sglang's
// DFlash2 capture contracts them) into the window's taps, or the prompt's rows at or after ptap_first_ into its staging
void PlainModel::tap_rows(int64_t l, const float* R, int hc, int64_t T, int64_t p0, bool window, strata::gpu::Stream cs) {
    if (!taps_on_ || l < 0 || l >= (int64_t) tap_slot_.size() || tap_slot_[(size_t) l] < 0) return;
    const int64_t N = spec_.n_embd, nt = (int64_t) tap_local_.size();
    if (window) {
        if (tap_dev_ != nullptr)
            strata::kernels::df2_tap_rows(R, tap_dev_ + (size_t) tap_slot_[(size_t) l] * N, nt * N, N, hc, (int) T, cs);
        return;
    }
    if (ptap_dev_ == nullptr) return;
    const int64_t t0 = std::clamp<int64_t>(ptap_first_ - p0, 0, T), rows = T - t0;
    if (rows <= 0 || rows > ptap_cap_) return;
    strata::kernels::df2_tap_rows(R + (size_t) (t0 * hc * N), ptap_dev_ + (size_t) tap_slot_[(size_t) l] * N, nt * N, N,
                                  hc, (int) rows, cs);
}

bool PlainModel::prompt_taps_deliver(const float* staging, int64_t T, int64_t p0, strata::gpu::Stream cs,
                                     std::string& err) {
    if (!taps_on_ || !prompt_taps_ || staging == nullptr || tap_local_.empty()) return true;
    const int64_t t0 = std::clamp<int64_t>(ptap_first_ - p0, 0, T), rows = T - t0;
    if (rows <= 0) return true;
    if (staging == ptap_dev_ && rows > ptap_cap_) {
        err = "plain model: the DFlash2 prompt taps' staging is smaller than the chunk's tapped rows";
        return false;
    }
    if (!strata::gpu::stream_sync(cs)) { err = std::string("plain model: ") + strata::gpu::last_error(); return false; }
    // a window's taps hold all of its rows: from the first tapped one
    const float* from = staging == ptap_dev_ ? staging : staging + (size_t) (t0 * (int64_t) tap_local_.size() * spec_.n_embd);
    return prompt_taps_(from, rows, p0 + t0, err);
}

bool PlainModel::set_prompt_taps(int64_t first_pos, int64_t cap_rows,
                                 std::function<bool(const float*, int64_t, int64_t, std::string&)> on,
                                 std::string& err) {
    PlainModel& t = tail();
    if (&t != this) return t.set_prompt_taps(first_pos, cap_rows, std::move(on), err);
    ptap_first_ = first_pos;
    if (cap_rows <= 0 || !on || tap_local_.empty()) {
        if (cs_ != nullptr) strata::gpu::stream_sync(cs_);
        strata::gpu::free(ptap_dev_);
        ptap_dev_ = nullptr;
        ptap_cap_ = 0;
        prompt_taps_ = nullptr;
        return true;
    }
    // Windowed prefill (prompt_chunk <= 0) delivers taps directly through tap_dev_ and needs no ptap_dev_; chunked
    // prefill delivers at most opt_.prompt_chunk rows per chunk.
    const int64_t want_cap = opt_.prompt_chunk > 0 ? std::min<int64_t>(cap_rows, opt_.prompt_chunk) : 0;
    if (want_cap <= 0) {
        if (ptap_dev_ != nullptr) {
            if (cs_ != nullptr) strata::gpu::stream_sync(cs_);
            strata::gpu::free(ptap_dev_);
            ptap_dev_ = nullptr;
            ptap_cap_ = 0;
        }
        prompt_taps_ = std::move(on);
        return true;
    }
    if (ptap_dev_ == nullptr || ptap_cap_ != want_cap) {
        if (cs_ != nullptr) strata::gpu::stream_sync(cs_);
        strata::gpu::free(ptap_dev_);
        ptap_dev_ = nullptr;
        ptap_cap_ = 0;
        if (!strata::gpu::alloc_device(&ptap_dev_, (size_t) want_cap * tap_local_.size() * (size_t) spec_.n_embd * 4)) {
            err = "plain model: the DFlash2 prompt taps' staging does not fit";
            return false;
        }
        ptap_cap_ = want_cap;
    }
    prompt_taps_ = std::move(on);
    return true;
}

void PlainModel::taps_off() {
    PlainModel& t = tail();
    if (&t != this) { t.taps_off(); return; }
    std::string e;
    set_prompt_taps(0, 0, nullptr, e);
    if (taps_on_ && !tap_local_.empty()) {
        taps_on_ = false;
        drop_window_graphs();   // captured with the tap kernels
    }
    taps_on_ = false;
}

void PlainModel::drop_window_graphs() {
    if (cs_ != nullptr) strata::gpu::stream_sync(cs_);
    for (auto* m : {&exec_, &sexec_})
        for (auto& g : *m)
            if (g) { strata::gpu::graph_destroy(g); g = nullptr; }
    for (auto* m : {&segs_, &ssegs_})
        for (auto& v : *m) {
            for (auto* g : v) strata::gpu::graph_destroy(g);
            v.clear();
        }
    for (auto& g : rexec_)
        if (g) { strata::gpu::graph_destroy(g); g = nullptr; }
    std::fill(exec_tw_.begin(), exec_tw_.end(), int8_t{-1});
    std::fill(rexec_tw_.begin(), rexec_tw_.end(), int8_t{-1});
    std::fill(sexec_qsa_mode_.begin(), sexec_qsa_mode_.end(), int8_t{-1});
}

uint64_t PlainModel::gdn_rec_bytes() const {
    if (n_gdn_local_ <= 0) return 0;
    return (uint64_t) n_gdn_local_ *
           ((uint64_t) gdn_qkv_stride_ + (uint64_t) gdn_h_stride_ + 2 * (uint64_t) gdn_gb_stride_) * 4;
}

bool PlainModel::alloc_gdn_rec(std::string& err) {
    if (n_gdn_local_ <= 0 || gdn_rec_qkv_ != nullptr) return true;
    const size_t qb = (size_t) n_gdn_local_ * (size_t) gdn_qkv_stride_ * 4;
    const size_t hb = (size_t) n_gdn_local_ * (size_t) gdn_h_stride_ * 4;
    const size_t gb = (size_t) n_gdn_local_ * (size_t) gdn_gb_stride_ * 4;
    if (!strata::gpu::alloc_device(&gdn_rec_qkv_, qb) || !strata::gpu::alloc_device(&gdn_rec_h_, hb) ||
        !strata::gpu::alloc_device(&gdn_rec_gate_, gb) || !strata::gpu::alloc_device(&gdn_rec_beta_, gb)) {
        free_gdn_rec();
        err = "plain model: no VRAM for the recurrent verify buffers (--spec)";
        return false;
    }
    return true;
}

void PlainModel::free_gdn_rec() {
    for (float** p : {&gdn_rec_qkv_, &gdn_rec_h_, &gdn_rec_gate_, &gdn_rec_beta_}) {
        strata::gpu::free(*p);
        *p = nullptr;
    }
}

bool PlainModel::commit_gdn_stage(int n_keep, int T, std::string& err) {
    if (gdn_rec_qkv_ == nullptr || n_gdn_local_ <= 0 || T <= 1) return true;
    const ModelSpec& s = spec_;
    const int64_t HK = s.ssm_n_group, HV = s.ssm_dt_rank, S = s.ssm_d_state, ZV = s.ssm_d_inner;
    const int64_t C = 2 * HK * S + ZV;
    try {
        if (gdn_slab_ != nullptr &&
            k::gdn_commit_layers(gdn_slab_, gdn_slab_stride_, gdn_conv_off_, gdn_rec_qkv_, gdn_qkv_stride_,
                                 gdn_rec_h_, gdn_h_stride_, gdn_rec_gate_, gdn_rec_beta_, gdn_gb_stride_,
                                 (int) C, (int) HK, (int) HV, T, n_gdn_local_, counts_ + n_keep, cs_)) {
            return true;
        }
        for (size_t g = 0; g < gdn_state_.size(); ++g) {
            const int64_t idx = gdn_local_idx_[g];
            if (idx < 0 || gdn_state_[g] == nullptr) continue;
            k::gdn_conv_commit(gdn_conv_[g], gdn_rec_qkv_ + idx * gdn_qkv_stride_, (int) C, counts_ + n_keep, cs_);
            k::gdn_step_norm_multi(gdn_state_[g], gdn_rec_h_ + idx * gdn_h_stride_, (int) C,
                                   gdn_rec_gate_ + idx * gdn_gb_stride_, gdn_rec_beta_ + idx * gdn_gb_stride_,
                                   z_, gdn_norm_[g], (float) s.rms_eps, y_, (int) HK, (int) HV, T,
                                   counts_ + n_keep, cs_, T);
        }
    } catch (const std::exception& e) {
        err = std::string("plain model: committing the recurrent states: ") + e.what();
        return false;
    }
    return true;
}

bool PlainModel::commit_gdn(int n_keep, int T, std::string& err) {
    if (T <= 1) return true;
    for (PlainModel* st : (tp_degree_ > 1 ? tp_all_ranks() : chain())) {
        if (st->gdn_rec_qkv_ == nullptr) continue;
        const OnDevice on(st->dev_);
        if (!st->commit_gdn_stage(n_keep, T, err)) return false;
    }
    return true;
}

uint64_t PlainModel::window_drafts_bytes(int drafts) const {
    if (!next_.empty()) return 0;
    drafts = std::max(drafts, n_snap_load_ < 0 ? n_snap_ : n_snap_load_);   // set_window_drafts' bounds
    drafts = std::min(drafts, std::min(opt_.max_t, k::kVerifyMaxT + 1) - 1);
    if (glm_) drafts = std::min(drafts, k::kGlm5MaxSnaps);
    if (drafts <= n_snap_) return 0;
    if (!glm_ && !pl_ready_ && n_gdn_local_ > 0) return gdn_rec_qkv_ != nullptr ? 0 : gdn_rec_bytes();
    const int64_t states = std::count_if(gdn_state_.begin(), gdn_state_.end(), [](const float* p) { return p != nullptr; });
    return (uint64_t) states * (uint64_t) (drafts - n_snap_) * (state_bytes_ + conv_bytes_);
}

bool PlainModel::set_window_drafts(int drafts, std::string& err) {
    if (!next_.empty()) { err = "plain model: more window drafts on a layer split"; return false; }
    if (n_snap_load_ < 0) n_snap_load_ = n_snap_;
    drafts = std::max(drafts, n_snap_load_);   // never fewer than the MTP layer's and the lookup's (the load's own)
    drafts = std::min(drafts, std::min(opt_.max_t, k::kVerifyMaxT + 1) - 1);
    if (glm_) drafts = std::min(drafts, k::kGlm5MaxSnaps);
    if (drafts == n_snap_) return true;
    if (cs_ != nullptr) strata::gpu::stream_sync(cs_);
    if (!glm_ && !pl_ready_ && n_gdn_local_ > 0) {
        if (drafts > 0 && gdn_rec_qkv_ == nullptr && !alloc_gdn_rec(err)) return false;
        if (drafts == 0 && gdn_rec_qkv_ != nullptr) free_gdn_rec();
        n_snap_ = drafts;
        if (cpu_tail_ != nullptr) cpu_tail_->set_snap_rows(drafts);
        drop_window_graphs();
        return true;
    }
    if (drafts > n_snap_) {
        std::vector<void*> made;
        for (size_t g = 0; g < gdn_state_.size(); ++g) {
            if (gdn_state_[g] == nullptr) continue;
            if (gdn_snap_.size() <= g) { gdn_snap_.resize(gdn_state_.size()); conv_snap_.resize(gdn_state_.size()); }
            while ((int) gdn_snap_[g].size() < drafts) {
                float *st = nullptr, *cv = nullptr;
                if (!strata::gpu::alloc_device(&st, state_bytes_) || !strata::gpu::alloc_device(&cv, conv_bytes_)) {
                    strata::gpu::free(st);
                    for (size_t h = 0; h < gdn_state_.size() && h < gdn_snap_.size(); ++h)
                        while ((int) gdn_snap_[h].size() > n_snap_) {   // back to what there was
                            strata::gpu::free(gdn_snap_[h].back());
                            strata::gpu::free(conv_snap_[h].back());
                            gdn_snap_[h].pop_back();
                            conv_snap_[h].pop_back();
                        }
                    err = "plain model: no VRAM for the recurrent states' copies of the longer windows";
                    return false;
                }
                gdn_snap_[g].push_back(st);
                conv_snap_[g].push_back(cv);
            }
        }
    } else {
        for (size_t g = 0; g < gdn_snap_.size(); ++g)
            while ((int) gdn_snap_[g].size() > drafts) {
                strata::gpu::free(gdn_snap_[g].back());
                strata::gpu::free(conv_snap_[g].back());
                gdn_snap_[g].pop_back();
                conv_snap_[g].pop_back();
            }
    }
    n_snap_ = drafts;
    if (cpu_tail_ != nullptr) cpu_tail_->set_snap_rows(drafts);
    drop_window_graphs();   // a window's graph took the copies of its rows
    return true;
}

uint64_t PlainModel::release_mtp(bool keep_head) {
    PlainModel& t = tail();
    if (&t != this) return t.release_mtp(keep_head);
    if (!has_mtp_) return 0;
    if (cs_ != nullptr) strata::gpu::stream_sync(cs_);
    for (auto& g : mexec_)
        if (g) { strata::gpu::graph_destroy(g); g = nullptr; }
    for (auto& v : msegs_) {
        for (auto* g : v) strata::gpu::graph_destroy(g);
        v.clear();
    }
    for (auto& g : mrexec_)
        if (g) { strata::gpu::graph_destroy(g); g = nullptr; }
    size_t fb0 = 0, fb1 = 0, tb = 0;
    strata::gpu::mem_info(&fb0, &tb);
    // the layer's own weights: the allocations its load made (the K/V pool stays: a saved state carries it)
    for (size_t i = mtp_allocs_[0]; i < mtp_allocs_[1] && i < allocs_.size(); ++i) {
        void* p = allocs_[i];
        if (p != nullptr) {
            for (size_t j = 0; j < weight_at_.size();) {
                if (weight_at_[j] == p) {
                    weight_at_.erase(weight_at_.begin() + (ptrdiff_t) j);
                    weight_bytes_.erase(weight_bytes_.begin() + (ptrdiff_t) j);
                } else {
                    ++j;
                }
            }
            strata::gpu::free(p);
            allocs_[i] = nullptr;
        }
    }
    shortlist_.reset();
    int2_.reset();
    if (!keep_head) {   // the drafts' subset (DFlash2 reads it when it stays)
        subset_.reset();
        dhead_ = nullptr;
        dvocab_.clear();
        n_dvocab_ = 0;
    }
    has_mtp_ = false;
    mtp_dense_ = false;
    mtp_eh_ = W{};
    mtp_enorm_ = nullptr;
    mtp_hnorm_ = nullptr;
    mtp_head_norm_ = nullptr;
    mtp_head_ = W{};
    mtp_head_name_.clear();
    n_mtp_ = 0;
    drafts_.clear();
    dprob_.clear();
    draft_dists_.clear();
    ext_draft_dists_.clear();
    strata::gpu::mem_info(&fb1, &tb);
    return fb1 > fb0 ? (uint64_t) (fb1 - fb0) : 0;
}

// the DFlash2 drafter's taps (set_taps): this stage's share of the layers, below the last; every model's load.
// When a looped adapter repeats physical core layers across visits, map each requested physical layer index to its
// final visit so the drafter sees the post-loop hidden state at the exact physical depths it was trained on.
bool PlainModel::setup_taps(std::string& err) {
    const ModelSpec& s = spec_;
    tap_local_.clear();
    tap_slot_.assign((size_t) s.n_layer, -1);
    for (int l : tap_req_) {
        int v = l;
        if (loop_ad_.active) {
            v = -1;
            for (int i = (int) loop_ad_.visit_phys.size() - 1; i >= 0; --i) {
                if (loop_ad_.visit_phys[(size_t) i] == l) {
                    v = i;
                    break;
                }
            }
        }
        if (v >= lb_ && v < le_ && v < s.n_layer - 1) {
            tap_slot_[(size_t) v] = (int) tap_local_.size();
            tap_local_.push_back(v);
        }
    }
    if (!tap_local_.empty() && tap_dev_ == nullptr &&
        !strata::gpu::alloc_device(&tap_dev_, (size_t) opt_.max_t * tap_local_.size() * s.n_embd * 4)) {
        err = "plain model: the DFlash2 tap staging does not fit";
        return false;
    }
    return true;
}


const strata::kernels::YsknDev* PlainModel::yskn_draft_head() const {
    return tail().head_.yk;
}

const strata::kernels::iqr::VheadDev* PlainModel::rad_vhead() const {
    return tail().rad_vhead_.get();
}

const int32_t* PlainModel::rad_vhead_vrow() const {
    return tail().rad_vrow_;
}

const strata::kernels::iqr::WeightDev* PlainModel::rad_i8_head() const {
    const PlainModel& t = tail();
    return (t.head_.iq != nullptr && t.head_.iq->form.kind == strata::kernels::iqr::Kind::SignedI8 &&
            !t.head_.iq->form.rotated)
               ? t.head_.iq
               : nullptr;
}

PlainModel::HeadView PlainModel::draft_head_view() const {
    const PlainModel& t = tail();
    HeadView v;
    v.type = t.head_.type;
    v.n_in = t.head_.n_in;
    v.full_rows = t.head_.n_out;
    if (t.dhead_ != nullptr && t.subset_) {
        v.rows = t.dhead_;
        v.n_rows = t.n_dvocab_;
        v.vocab_dev = t.subset_->ids_device();
    } else if (t.subset_ && t.subset_->zero_copy() && t.subset_->size() > 0) {
        v.rows = t.head_.data;
        v.n_rows = t.n_dvocab_;
        v.vocab_dev = t.subset_->ids_device();
        v.zero_copy = true;
    } else {
        v.rows = t.head_.data;
        v.n_rows = t.head_.n_out;
    }
    return v;
}

void PlainModel::steer(const Block& b, int64_t T, float* x, strata::gpu::Stream cs) const {
    const int64_t l = &b >= blocks_.data() && &b < blocks_.data() + blocks_.size() ? &b - blocks_.data() : -1;
    const int64_t cl = l >= 0 ? phys_layer_of(l) : -1;
    if (cl >= 0 && k::cvec().covers(cl)) k::cvec_apply(x, cl, T, spec_.n_embd, nullptr, 0, nullptr, 0, false, cs);
    if (l >= 0 && block_hook_ != nullptr && enc_out_ != nullptr) block_hook_->after(l, x, enc_row0_, T, cs);
}

void PlainModel::steer_block_out(const Block& b, int64_t T, float* bo, strata::gpu::Stream cs, int subblock) const {
    const int64_t l = &b >= blocks_.data() && &b < blocks_.data() + blocks_.size() ? &b - blocks_.data() : -1;
    if (l < 0) return;
    const int64_t cl = phys_layer_of(l);
    if (k::cvec().covers_block_out(cl, subblock)) k::cvec_apply_block_out(bo, cl, T, spec_.n_embd, cs, subblock);
}

bool PlainModel::replicate_cvec(std::string& err) {
    if (cpu_ != nullptr) return true;
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!k::cvec_replicate(err)) return false;
    }
    return true;
}

bool PlainModel::record_window(int T, strata::gpu::Stream cs, std::string& err,
                               std::vector<strata::gpu::Graph*>* segs) {
    if (glm_) return record_window_glm5(T, cs, err);
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head;
    const float eps = (float) s.rms_eps;
    const int64_t NKV = attn_shapes().n_head_kv;
    const bool loop = s.arch == ModelArch::SenseNovaLoop;
    const bool prof = qsa_scan_prof_ && !qsa_short_;
    if (prof) {
        if (qsa_scan_prof_events_) strata::gpu::event_record(qsa_prof_win_ev_[0], cs);
        else k::gpu_stamp(qsa_prof_dev_, 0, cs);
    }
    if (loop && !first()) {
        k::copy_from_mapped(g_hs_, m_in_, (int64_t) T * 2 * N, cs);
        if (!s.mhc_active_before(lb_)) k::glm5_hc_mean(g_hs_, x_, N, T, cs, 2);
    } else {
        k::copy_from_mapped(x_, first() ? m_emb_ : m_in_, (int64_t) T * N, cs);
    }
    k::copy_i32_from_mapped(step_, m_step_, (int64_t) T * k::kStepCount, cs);
    if (qsa_below_bound_ && qsa_ids_ != nullptr) k::qsa_fill_exact_sel(step_, T, 2052, qsa_ids_, cs);
    k::copy_i32_from_mapped(pos_, m_pos_, (int64_t) opt_.max_t * (NH + NKV), cs);
    uint32_t ring = 0;
    const int core_len = loop_ad_.active ? (loop_ad_.core_end - loop_ad_.core_start) : 0;
    const size_t row_bytes = (size_t) T * (size_t) N * sizeof(float);
    for (int64_t l = lb_; l < le_; ++l) {
        if (loop_ad_.active && loop_ad_.visit_pass[(size_t) l] >= 1) {
            const int p = loop_ad_.visit_pass[(size_t) l];
            const int step = loop_ad_.visit_core_step[(size_t) l];
            if (step == 0) {
                if (!strata::gpu::copy_async(loop_ad_.m_penult, loop_ad_.m_prev, row_bytes, cs)) {
                    err = "plain model: copying looped m_penult"; return false;
                }
                const auto& we = loop_ad_.workspace_entries[(size_t) (p - 1)];
                k::loop_workspace_entry(loop_ad_.anchor, loop_ad_.m_prev, we.norm_a, we.norm_s, we.gs_eff, we.gm_eff,
                                        we.entry_a, we.entry_b, x_, qfull_, loop_ad_.rank_buf, hn_, T, (int) N,
                                        we.rank, 1e-5f, 1e-6f, cs);
            }
            const auto& mx = loop_ad_.cross_pass_mixers[(size_t) (p - 1)][(size_t) step];
            k::loop_cross_pass_mix(loop_ad_.m_prev, mx.norm_w, mx.mix_a, mx.mix_b, mx.g_eff, mx.dk_eff, x_, hn_,
                                   loop_ad_.rank_buf, mix_, T, (int) N, mx.rank, 1e-5f, cs);
        }
        if (!record_block(blocks_[(size_t) l], s.moe_index(l), T, ring, segs != nullptr ? *segs : segs_[(size_t) T], cs,
                          err))
            return false;
        if (loop_ad_.active) {
            const int p = loop_ad_.visit_pass[(size_t) l];
            const int step = loop_ad_.visit_core_step[(size_t) l];
            if (l == loop_ad_.core_start - 1) {
                if (!strata::gpu::copy_async(loop_ad_.anchor, x_, row_bytes, cs)) {
                    err = "plain model: copying looped anchor"; return false;
                }
            } else if (p == 0 && step == core_len - 1) {
                if (!strata::gpu::copy_async(loop_ad_.m0, x_, row_bytes, cs) ||
                    !strata::gpu::copy_async(loop_ad_.m_prev, x_, row_bytes, cs) ||
                    !strata::gpu::copy_async(loop_ad_.m_penult, x_, row_bytes, cs)) {
                    err = "plain model: copying looped m0"; return false;
                }
            } else if (p >= 1 && step == core_len - 1) {
                if (!strata::gpu::copy_async(loop_ad_.m_prev, x_, row_bytes, cs)) {
                    err = "plain model: copying looped m_prev"; return false;
                }
                if (p == loop_ad_.num_passes - 1 && loop_ad_.cd_omega != 0.0f) {
                    const float* m_ref = loop_ad_.cd_ref_first ? loop_ad_.m0 : loop_ad_.m_penult;
                    k::loop_cd_hidden(x_, m_ref, loop_ad_.cd_omega, loop_ad_.cd_rms_match, loop_ad_.cd_outlier_thresh,
                                      1e-6f, T, (int) N, cs);
                }
            }
        }
    }
    if (!last()) {   // the rows to the next stage
        if (loop) {
            if (!s.mhc_active_before(le_)) k::glm5_hc_init(x_, g_hs_, N, T, cs, 2);
            k::copy_from_mapped(m_hand_, g_hs_, (int64_t) T * 2 * N, cs);
        } else {
            k::copy_from_mapped(m_hand_, x_, (int64_t) T * N, cs);
        }
        if (prof) {
            if (qsa_scan_prof_events_) strata::gpu::event_record(qsa_prof_win_ev_[1], cs);
            else k::gpu_stamp(qsa_prof_dev_, 1, cs);
        }
        return true;
    }
    k::native_qsa_rms_norm_weighted(x_, out_norm_, hn_, (int) N, T, eps, cs);
    head_logits(hn_, T, cs);   // the tokens are picked after the graph (forward), with the run's sampler
    if (prof) {
        if (qsa_scan_prof_events_) strata::gpu::event_record(qsa_prof_win_ev_[1], cs);
        else k::gpu_stamp(qsa_prof_dev_, 1, cs);
    }
    return true;
}

bool PlainModel::enable_logit_guard(std::string& err) {
    PlainModel& st = tail();
    if (st.cpu_ || st.h_nonfinite_) return true;
    const OnDevice on(st.dev_);
    if (!mapped(sizeof(uint32_t), (void**) &st.h_nonfinite_, (void**) &st.d_nonfinite_)) {
        err = "cannot allocate the non-finite logit guard";
        return false;
    }
    *st.h_nonfinite_ = 0;
    return true;
}

void PlainModel::guard_logits(const float* logits, int rows, int vocab, strata::gpu::Stream stream) const {
    if (d_nonfinite_) k::logits_nonfinite_rows(logits, rows, vocab, d_nonfinite_, stream, true);
}

bool PlainModel::nonfinite_logits() const {
    if (suzume_) return suzume_nonfinite();
    const PlainModel& st = tail();
    return st.cpu_nonfinite_ || (st.h_nonfinite_ && *st.h_nonfinite_ != 0);
}

bool PlainModel::repair_nonfinite(std::string& err) {
    if (!spec_end(err)) return false;
    cancel_frozen_states();
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (st->cpu_) { st->cpu_nonfinite_ = false; continue; }
        if (!strata::gpu::device_sync()) { err = strata::gpu::last_error(); return false; }
        if (!st->settle_swaps(true, err)) return false;
        if (st->h_nonfinite_) *st->h_nonfinite_ = 0;
        if (!st->cache_.valid() || !st->src_ || !st->fill_tmp_) continue;
        for (size_t i = 0; i < st->res_.size(); ++i) {
            const int32_t slot = st->res_[i];
            if (slot < 0) continue;
            const int64_t l = (int64_t) i / st->spec_.n_expert, e = (int64_t) i % st->spec_.n_expert;
            if (!st->src_->copy_blob(l, e, st->fill_tmp_)) {
                err = "could not reload a resident expert";
                return false;
            }
            if (!st->cache_.fill_slot_blocking(slot, st->fill_tmp_, err,
                    (int64_t) k::cpu::expert_layout().blob_bytes(l, e))) return false;
        }
        st->res_shadow_.clear();   // the whole table again, and the shadow with it: later windows send only changes
        if (st->res_d_ && !k::refresh_verify_residency(st->res_d_, st->res_, st->res_shadow_, err)) return false;
    }
    return reset(err);
}

void PlainModel::head_logits(const float* x, int T, strata::gpu::Stream cs) {
    project_head(x, T, cs);
    guard_logits(logits_, T, (int) head_.n_out, cs);
    if (rad_vhead_ == nullptr && head_.iq == nullptr && head_.yk == nullptr && spec_.final_logit_softcap > 0.0)
        k::logit_softcap(logits_, (int64_t) T * head_.n_out, (float) spec_.final_logit_softcap, cs);
}

void PlainModel::project_head(const float* x, int T, strata::gpu::Stream cs) {
    if (rad_vhead_ != nullptr) {
        k::iqr::logits_vocab(*rad_vhead_, x, head_.n_in, T, logits_, head_.n_out, rad_vhead_scratch_, cs);
        return;
    }
    if (head_.iq != nullptr) {
        if (head_.iq->form.kind == k::iqr::Kind::SignedI8 && !head_.iq->form.rotated) {
            k::iqr::logits_i8(*head_.iq, x, head_.n_in, T, logits_, head_.n_out, cs);
        } else {
            const auto iqr_mode = iqr_act_mode_ == 1 ? k::iqr::ActScaleMode::Group256 : k::iqr::ActScaleMode::Group128;
            k::iqr::had_quant_act_i8(x, head_.n_in, T, head_.n_in, iqr_xq_, iqr_xs_, iqr_mode, cs);
            k::iqr::gemm(*head_.iq, iqr_xq_, iqr_xs_, T, logits_, head_.n_out, cs);
        }
        return;
    }
    if (head_.yk != nullptr) {
        k::yskn_proj(*head_.yk, x, head_.n_in, T, logits_, head_.n_out, yskn_scratch_, cs);
        return;
    }
    if (head_.hdmd_block > 0) {
        k::hadamard_rows(x, hdmd_buf_, T, head_.n_in, head_.hdmd_block, head_.hdmd_signs, cs);
        x = hdmd_buf_;
    }
    if (head_.type == kBF16) {
        k::bf16_gemv_fp32_mmvf_multi(x, head_.n_in, static_cast<const uint16_t*>(head_.data), logits_, head_.n_out,
                                     head_.n_in, head_.n_out, T, cs);
    } else if (head_.type == kF32) {
        k::f32_gemv_fp32_mmvf_multi(x, head_.n_in, static_cast<const float*>(head_.data), logits_, head_.n_out,
                                    head_.n_in, head_.n_out, T, cs);
    } else {
        k::quantize_q8_1(x, xq_, head_.n_in, T, k::Q81Rule::Decode, cs);
        k::native_mmvq(head_.type, head_.data, xq_, logits_, head_.n_in, head_.n_out, T, cs);
    }
}

bool PlainModel::record_mtp(int T, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head;
    const float eps = (float) s.rms_eps;
    const int64_t NKV = attn_shapes().n_head_kv;
    k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
    k::copy_i32_from_mapped(step_, m_step_, (int64_t) T * k::kStepCount, cs);
    k::copy_i32_from_mapped(pos_, m_pos_, (int64_t) opt_.max_t * (NH + NKV), cs);
    // llama.cpp's graph_mtp: the block's input is eh_proj([rms_norm(e) enorm | rms_norm(h) hnorm])
    k::native_qsa_rms_norm_weighted(x_, mtp_enorm_, hn_, (int) N, T, eps, cs);
    k::native_qsa_rms_norm_weighted(mtp_h_, mtp_hnorm_, mix_, (int) N, T, eps, cs);
    k::concat_rows(qfull_, hn_, mix_, N, T, cs);
    if (mtp_eh_.type == kBF16) {
        k::bf16_gemv_fp32_mmvf_multi(qfull_, 2 * N, static_cast<const uint16_t*>(mtp_eh_.data), x_, N, 2 * N, N, T, cs);
    } else if (mtp_eh_.type == kF32) {
        k::f32_gemv_fp32_mmvf_multi(qfull_, 2 * N, static_cast<const float*>(mtp_eh_.data), x_, N, 2 * N, N, T, cs);
    } else {
        k::quantize_q8_1(qfull_, xq_, (int) (2 * N), T, k::Q81Rule::Decode, cs);
        k::native_mmvq(mtp_eh_.type, mtp_eh_.data, xq_, x_, (int) (2 * N), (int) N, T, cs);
    }
    uint32_t ring = 0;
    if (!record_block(mtp_, n_moe_ - 1, T, ring, msegs_[(size_t) T], cs, err, mtp_tail_only_ok(T))) return false;
    // the last row only: its norm is the next step's trunk row, and its logits pick the draft
    k::native_qsa_rms_norm_weighted(x_ + (size_t) (T - 1) * N, mtp_head_norm_, hn_, (int) N, 1, eps, cs);
    k::copy_from_mapped(mtp_h_, hn_, N, cs);
    draft_logits(pos_ + (size_t) (T - 1) * NH, cs);
    return true;
}

// record_mtp over the batch slots' rows (row_slot_): the block reads and writes each row's slot's cells, and each
// slot's last row, normed, goes through the whole head (logits_ row j the j-th slot's); no chain after it
bool PlainModel::record_mtp_slots(int T, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head;
    const float eps = (float) s.rms_eps;
    const int64_t NKV = attn_shapes().n_head_kv;
    k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
    k::copy_i32_from_mapped(step_, m_step_, (int64_t) T * k::kStepCount, cs);
    k::copy_i32_from_mapped(pos_, m_pos_, (int64_t) opt_.max_t * (NH + NKV), cs);
    k::native_qsa_rms_norm_weighted(x_, mtp_enorm_, hn_, (int) N, T, eps, cs);
    k::native_qsa_rms_norm_weighted(mtp_h_, mtp_hnorm_, mix_, (int) N, T, eps, cs);
    k::concat_rows(qfull_, hn_, mix_, N, T, cs);
    if (mtp_eh_.type == kBF16) {
        k::bf16_gemv_fp32_mmvf_multi(qfull_, 2 * N, static_cast<const uint16_t*>(mtp_eh_.data), x_, N, 2 * N, N, T, cs);
    } else if (mtp_eh_.type == kF32) {
        k::f32_gemv_fp32_mmvf_multi(qfull_, 2 * N, static_cast<const float*>(mtp_eh_.data), x_, N, 2 * N, N, T, cs);
    } else {
        k::quantize_q8_1(qfull_, xq_, (int) (2 * N), T, k::Q81Rule::Decode, cs);
        k::native_mmvq(mtp_eh_.type, mtp_eh_.data, xq_, x_, (int) (2 * N), (int) N, T, cs);
    }
    uint32_t ring = 0;
    const uint64_t key = slots_key(row_slot_.data(), T) | (uint64_t{1} << 63);
    if (!record_block(mtp_, n_moe_ - 1, T, ring, mbsegs_[key], cs, err)) return false;
    int j = 0;
    for (int t = 0; t < T; ++t)
        if (!first_of_two(t))
            k::native_qsa_rms_norm_weighted(x_ + (size_t) t * N, mtp_head_norm_, hn_ + (size_t) (j++) * N, (int) N, 1,
                                            eps, cs);
    head_logits(hn_, j, cs);
    return true;
}

bool PlainModel::mtp_tail_only_ok(int T) const {
    static const bool on = [] {
        const char* v = strata::env_get("MTP_KV_CATCHUP");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    if (!on || T <= 1 || !row_slot_.empty() || tree_cur_ != nullptr) return false;
    if (glm_) return !gmtp_.kda && !gmtp_.gdn;
    return !mtp_.recurrent && mtp_.attn >= 0 && mtp_.hc_attn_fn.data == nullptr && !sparse_qsa_ &&
           mtp_.qkv_all.data == nullptr;
}

void PlainModel::draft_logits_exact(strata::gpu::Stream cs) {
    if (mtp_head_.data == nullptr && (rad_vhead_ != nullptr || head_.iq != nullptr || head_.yk != nullptr)) {
        head_logits(hn_, 1, cs);
        return;
    }
    const W& hw = mtp_head_.data != nullptr ? mtp_head_ : head_;
    const int n_in = hw.n_in;
    const bool use_zc = dhead_ == nullptr && subset_ != nullptr && subset_->zero_copy() && subset_->size() > 0;
    const void* rows = dhead_ != nullptr ? dhead_ : hw.data;
    const int n = (int) (has_draft_subset() ? n_dvocab_ : hw.n_out);
    if (use_zc) {
        if (hw.type == kBF16) {
            k::bf16_gemv_fp32_indexed(hn_, n_in, static_cast<const uint16_t*>(hw.data), subset_->ids_device(), n,
                                      logits_, n, n_in, hw.n_out, 1, cs);
        } else if (hw.type == kF32) {
            k::f32_gemv_fp32_indexed(hn_, n_in, static_cast<const float*>(hw.data), subset_->ids_device(), n,
                                     logits_, n, n_in, hw.n_out, 1, cs);
        } else {
            if (q8_in(hw)) k::quantize_q8_1(hn_, xq_, n_in, 1, k::Q81Rule::Decode, cs);
            k::native_mmvq_indexed(hw.type, hw.data, xq_, logits_, n_in, n, subset_->ids_device(), nullptr, cs, 1);
        }
    } else {
        if (q8_in(hw)) k::quantize_q8_1(hn_, xq_, n_in, 1, k::Q81Rule::Decode, cs);
        if (hw.type == kBF16) {
            k::bf16_gemv_fp32_mmvf_multi(hn_, n_in, static_cast<const uint16_t*>(rows), logits_, n, n_in, n, 1, cs);
        } else if (hw.type == kF32) {
            k::f32_gemv_fp32_mmvf_multi(hn_, n_in, static_cast<const float*>(rows), logits_, n, n_in, n, 1, cs);
        } else {
            k::native_mmvq(hw.type, rows, xq_, logits_, n_in, n, 1, cs);
        }
    }
    if (spec_.final_logit_softcap > 0.0)
        k::logit_softcap(logits_, n, (float) spec_.final_logit_softcap, cs);
}

void PlainModel::draft_logits(const int32_t* pos, strata::gpu::Stream cs) {
    if (mtp_head_.data == nullptr && (rad_vhead_ != nullptr || head_.iq != nullptr || head_.yk != nullptr)) {
        head_logits(hn_, 1, cs);
        return;
    }
    const W& hw = mtp_head_.data != nullptr ? mtp_head_ : head_;
    const int n_in = hw.n_in;
    const bool use_zc = dhead_ == nullptr && subset_ != nullptr && subset_->zero_copy() && subset_->size() > 0;
    if (use_zc) {
        draft_logits_exact(cs);
        return;
    }
    // the head's own product of n rows in its form (the subset's, the shortlist's, the whole head's, or int2_'s)
    auto exact = [this, &hw, n_in](const void* rows, int n, float* y, void* s) {
        if (hw.type == kBF16) {
            k::bf16_gemv_fp32_mmvf_multi(hn_, n_in, static_cast<const uint16_t*>(rows), y, n, n_in, n, 1, s);
        } else if (hw.type == kF32) {
            k::f32_gemv_fp32_mmvf_multi(hn_, n_in, static_cast<const float*>(rows), y, n, n_in, n, 1, s);
        } else {
            k::native_mmvq(hw.type, rows, xq_, y, n_in, n, 1, s);
        }
    };
    const bool use_shortlist = shortlist_ != nullptr && shortlist_->active();
    const void* rows = use_shortlist ? (const void*) shortlist_->rows() : (dhead_ != nullptr ? dhead_ : hw.data);
    const int n = (int) (use_shortlist ? shortlist_->count() : (dhead_ != nullptr ? n_dvocab_ : hw.n_out));
    if (q8_in(hw)) k::quantize_q8_1(hn_, xq_, n_in, 1, k::Q81Rule::Decode, cs);
    if (int2_ != nullptr && !use_shortlist)
        int2_->logits(hn_, static_cast<const uint8_t*>(rows),
                      [&](const uint8_t* r, int m, float* y, void* s) { exact(r, m, y, s); }, logits_, cs, pos);
    else
        exact(rows, n, logits_, cs);
    if (spec_.final_logit_softcap > 0.0)
        k::logit_softcap(logits_, n, (float) spec_.final_logit_softcap, cs);
}

void PlainModel::seed_draft_shortlist(const int32_t* tokens, int64_t n) {
    PlainModel& t = tail();
    if (tokens == nullptr || n <= 0) return;
    const bool do_sl = t.shortlist_ && t.shortlist_->active();
    const bool do_zc = t.subset_ && t.subset_->zero_copy();
    if (!do_sl && !do_zc) return;
    const OnDevice on(t.dev_);
    if (do_sl) {
        const W& hw = t.mtp_head_.data != nullptr ? t.mtp_head_ : t.head_;
        t.shortlist_->seed_tokens(tokens, n, hw.data, t.cs_);
    }
    if (do_zc) {
        std::vector<int32_t> dirty;
        if (t.subset_->seed_tokens(tokens, n, t.cs_, &dirty) && !dirty.empty()) {
            t.dvocab_ = t.subset_->ids();
            if (t.draft_subset_sync_) t.draft_subset_sync_(dirty, t.dvocab_.data());
        }
    }
}

void PlainModel::observe_draft_shortlist(const int32_t* tokens, int64_t n) {
    PlainModel& t = tail();
    if (tokens == nullptr || n <= 0) return;
    const bool do_sl = t.shortlist_ && t.shortlist_->active();
    const bool do_zc = t.subset_ && t.subset_->zero_copy();
    if (!do_sl && !do_zc) return;
    const OnDevice on(t.dev_);
    if (do_sl) {
        const W& hw = t.mtp_head_.data != nullptr ? t.mtp_head_ : t.head_;
        t.shortlist_->observe_tokens(tokens, n, hw.data, t.cs_);
    }
    if (do_zc) {
        std::vector<int32_t> dirty;
        if (t.subset_->observe_tokens(tokens, n, t.cs_, &dirty) && !dirty.empty()) {
            t.dvocab_ = t.subset_->ids();
            if (t.draft_subset_sync_) t.draft_subset_sync_(dirty, t.dvocab_.data());
        }
    }
}

bool PlainModel::setup_shortlist() {
    const W& hw = mtp_head_.data != nullptr ? mtp_head_ : head_;
    if (!has_mtp_ || n_mtp_ < 1 || has_draft_subset() || opt_.coupled_draft || hw.data == nullptr || hw.yk != nullptr ||
        hw.hdmd_block > 0)
        return false;
    const int gguf = hw.type == k::kNativeQ8Rows ? kQ80 : hw.type == k::kNativeQ6KRows ? kQ6K : hw.type;
    const size_t row = gguf == kBF16 ? (size_t) hw.n_in * 2
                       : gguf == kF32 ? (size_t) hw.n_in * 4
                                      : k::cpu::native_row_bytes(gguf, hw.n_in);
    if (row == 0) return false;
    strata::gpu::Stream s = strata::gpu::stream_create();
    if (s == nullptr) return false;
    auto sl = std::make_unique<DraftShortlist>();
    std::string e;
    bool on = false;
    if (sl->init(hw.n_out, hw.data, row, s, "xestrata plain", e)) {
        const int n_in = hw.n_in;
        auto proj = [this, &hw, n_in](const void* r, int m, float* out, void* st) {
            if (hw.type == kBF16)
                k::bf16_gemv_fp32_mmvf_multi(hn_, n_in, static_cast<const uint16_t*>(r), out, m, n_in, m, 1, st);
            else if (hw.type == kF32)
                k::f32_gemv_fp32_mmvf_multi(hn_, n_in, static_cast<const float*>(r), out, m, n_in, m, 1, st);
            else
                k::native_mmvq(hw.type, r, xq_, out, n_in, m, 1, st);
        };
        if (strata::gpu::memset(hn_, 0, (size_t) n_in * 4)) {
            if (q8_in(hw)) k::quantize_q8_1(hn_, xq_, n_in, 1, k::Q81Rule::Decode, s);
            on = sl->choose([&](float* out, void* st) { proj(sl->rows(), (int) sl->count(), out, st); },
                            [&](float* out, void* st) { proj(hw.data, (int) hw.n_out, out, st); },
                            logits_, s, "xestrata plain");
        }
    }
    strata::gpu::stream_destroy(s);
    if (on) {
        shortlist_ = std::move(sl);
        return true;
    }
    return false;
}

void PlainModel::setup_int2() {
    if (st_dir_ != nullptr || model_ == nullptr) return;
    if (subset_ != nullptr && subset_->zero_copy()) return;
    if (DraftShortlist::env_cap() > 0 && setup_shortlist()) return;
    const char* v = strata::env_get("DRAFT_INT2");
    const W& hw = mtp_head_.data != nullptr ? mtp_head_ : head_;
    if (!has_mtp_ || n_mtp_ < 1 || hw.n_in % k::kInt2Group != 0 ||
        (v != nullptr && v[0] != 0 && std::strtol(v, nullptr, 10) == 0)) {
        (void) setup_shortlist();
        return;
    }
    size_t at = 0;
    const char* hname = !mtp_head_name_.empty() ? mtp_head_name_.c_str() : head_name();
    const TensorInfo* t = model_->find(hname, &at);
    if (t == nullptr) {
        (void) setup_shortlist();
        return;
    }
    const auto* src = static_cast<const uint8_t*>(model_->shard(at).tensor_data(*t));
    const int type = (int) t->type;
    const size_t file_row = type == kBF16 ? (size_t) hw.n_in * 2 : k::cpu::native_row_bytes(type, hw.n_in);
    // the head's rows on the GPU keep their GGUF size in the engine's layouts (upload)
    const size_t row = hw.type == kBF16 ? (size_t) hw.n_in * 2
                       : hw.type == kF32 ? (size_t) hw.n_in * 4 : file_row;
    const int64_t n = dhead_ != nullptr ? n_dvocab_ : hw.n_out;
    auto h = std::make_unique<DraftHeadInt2>();
    std::string e;
    if (file_row == 0 || !h->build(type, n, hw.n_in, [&](int64_t i) {
            return src + (size_t) (dhead_ != nullptr ? dvocab_[(size_t) i] : i) * file_row;
        }, row, e)) {
        std::fprintf(stderr, "xestrata plain: the drafts' head stays as it is (%s)\n", e.c_str());
        (void) setup_shortlist();
        return;
    }
    const void* rows = dhead_ != nullptr ? dhead_ : hw.data;
    const int n_in = hw.n_in;
    auto exact = [this, &hw, n_in](const uint8_t* r, int m, float* y, void* s) {
        if (hw.type == kBF16) k::bf16_gemv_fp32_mmvf_multi(hn_, n_in, reinterpret_cast<const uint16_t*>(r), y, m, n_in, m, 1, s);
        else if (hw.type == kF32) k::f32_gemv_fp32_mmvf_multi(hn_, n_in, reinterpret_cast<const float*>(r), y, m, n_in, m, 1, s);
        else k::native_mmvq(hw.type, r, xq_, y, n_in, m, 1, s);
    };
    // the timing reads hn_ before any window has written it: cleared, so the coarse logits are numbers (left as they
    // were, NaNs made every top-k slot empty, and an RTX 4070 start faulted 7 times in 10, 2026-11-08)
    strata::gpu::Stream s = strata::gpu::stream_create();
    bool on = false;
    if (s != nullptr && strata::gpu::memset(hn_, 0, (size_t) n_in * 4) && (!q8_in(hw) || xq_ != nullptr)) {
        if (q8_in(hw)) k::quantize_q8_1(hn_, xq_, n_in, 1, k::Q81Rule::Decode, s);
        on = h->choose(hn_, static_cast<const uint8_t*>(rows), exact,
                       [&](float* out, void* st) { exact(static_cast<const uint8_t*>(rows), (int) n, out, st); },
                       logits_, s, "xestrata plain");
    }
    if (s != nullptr) strata::gpu::stream_destroy(s);
    if (on) int2_ = std::move(h);
    else (void) setup_shortlist();
}

// The graph of a window of T rows, the trunk's or (`mtp`) the MTP layer's, recorded once.
bool PlainModel::record(int T, bool mtp, std::string& err) {
    if (step_form_.form() == 1) return true;   // run by run_window each time
    const bool use_short_slot = qsa_short_ || qsa_below_bound_;
    return capture(T, mtp, (mtp ? mexec_ : use_short_slot ? sexec_ : exec_)[(size_t) T],
                   (mtp ? msegs_ : use_short_slot ? ssegs_ : segs_)[(size_t) T], err);
}

bool PlainModel::evict_window_graph(int keep_t, bool mtp, bool& evicted, std::string& err) {
    evicted = false;
    const int top = std::min<int>(opt_.max_t, strata::kernels::kWindowMaxT);
    if (keep_t < 1 || top < 1) return true;
    bool have[strata::kernels::kWindowMaxT + 1] = {};
    for (int t = 1; t <= top; ++t) {
        const size_t i = (size_t) t;
        if (mtp) {
            have[t] = (i < mexec_.size() && mexec_[i] != nullptr) || (i < msegs_.size() && !msegs_[i].empty()) ||
                      (i < mrexec_.size() && mrexec_[i] != nullptr);
        } else {
            have[t] = (i < exec_.size() && exec_[i] != nullptr) || (i < segs_.size() && !segs_[i].empty()) ||
                      (i < sexec_.size() && sexec_[i] != nullptr) || (i < ssegs_.size() && !ssegs_[i].empty()) ||
                      (i < rexec_.size() && rexec_[i] != nullptr);
        }
    }
    const int victim = strata::core::pick_window_victim(have, top, keep_t, 0);
    if (victim == 0) return true;
    if (cs_ != nullptr && !strata::gpu::stream_sync(cs_)) {
        err = "plain model: synchronizing before window graph eviction failed";
        return false;
    }
    const size_t v = (size_t) victim;
    auto drop = [](std::vector<strata::gpu::Graph*>& vec, size_t idx) {
        if (idx < vec.size() && vec[idx] != nullptr) {
            strata::gpu::graph_destroy(vec[idx]);
            vec[idx] = nullptr;
        }
    };
    auto drop_segs = [](std::vector<std::vector<strata::gpu::Graph*>>& vec, size_t idx) {
        if (idx < vec.size()) {
            for (auto* g : vec[idx]) strata::gpu::graph_destroy(g);
            vec[idx].clear();
        }
    };
    if (mtp) {
        drop(mexec_, v);
        drop_segs(msegs_, v);
        drop(mrexec_, v);
    } else {
        drop(exec_, v);
        drop_segs(segs_, v);
        drop(sexec_, v);
        drop_segs(ssegs_, v);
        drop(rexec_, v);
        if (v < exec_tw_.size()) exec_tw_[v] = -1;
        if (v < rexec_tw_.size()) rexec_tw_[v] = -1;
        if (v < sexec_qsa_mode_.size()) sexec_qsa_mode_[v] = -1;
    }
    evicted = true;
    return true;
}

void PlainModel::drop_short_prefill_graphs() {
    short_prefill_graphs_.clear(cs_);
    if (loop_ != nullptr) loop_drop_short_prefill_graphs();
}

bool PlainModel::ensure_short_prefill_meta(std::string& err) {
    if (d_short_meta_ == nullptr) {
        if (!strata::gpu::alloc_device(&d_short_meta_, sizeof(ShortPrefillMeta))) {
            err = std::string("plain model: short-prefill device meta: ") + strata::gpu::last_error();
            return false;
        }
    }
    if (h_short_meta_ == nullptr) {
        if (!strata::gpu::alloc_host(&h_short_meta_, sizeof(ShortPrefillMeta))) {
            err = std::string("plain model: short-prefill host meta: ") + strata::gpu::last_error();
            return false;
        }
    }
    return true;
}

uint64_t PlainModel::short_prefill_buf_fingerprint() const noexcept {
    uint64_t h = fnv1a64_init();
    h = fnv1a64_mix(h, static_cast<uint64_t>(pb_.T));
    h = fnv1a64_ptr(h, pb_.x);
    h = fnv1a64_ptr(h, pb_.x16);
    h = fnv1a64_ptr(h, pb_.hn);
    h = fnv1a64_ptr(h, pb_.mix);
    h = fnv1a64_ptr(h, pb_.steps);
    h = fnv1a64_ptr(h, pb_.pos_q);
    h = fnv1a64_ptr(h, pb_.pos_k);
    h = fnv1a64_ptr(h, pb_.dense_bounds);
    h = fnv1a64_ptr(h, pb_.gemm_scratch);
    h = fnv1a64_mix(h, static_cast<uint64_t>(pb_.gemm_elems));
    h = fnv1a64_ptr(h, d_short_meta_);
    h = fnv1a64_ptr(h, attn_scratch_);
    h = fnv1a64_mix(h, static_cast<uint64_t>(attn_scratch_floats_));
    h = fnv1a64_ptr(h, gdn_slab_);
    h = fnv1a64_mix(h, static_cast<uint64_t>(gdn_slab_stride_));
    if (!gdn_state_.empty()) h = fnv1a64_ptr(h, gdn_state_[0]);
    if (!gdn_conv_.empty()) h = fnv1a64_ptr(h, gdn_conv_[0]);
    h = fnv1a64_ptr(h, page_table_);
    h = fnv1a64_ptr(h, swa_table_);
    h = fnv1a64_ptr(h, kv_stream_table_);
    h = fnv1a64_mix(h, static_cast<uint64_t>(ring_pages_));
    if (!k_pool_.empty()) {
        const KvPtrs kp = kv_ptrs(0, -1);
        h = fnv1a64_ptr(h, kp.k_pool);
        h = fnv1a64_ptr(h, kp.v_pool);
        h = fnv1a64_ptr(h, kp.k_q);
        h = fnv1a64_ptr(h, kp.v_q);
        h = fnv1a64_ptr(h, kp.k_q4);
        h = fnv1a64_ptr(h, kp.v_q4);
        h = fnv1a64_ptr(h, kp.k_tc);
        h = fnv1a64_ptr(h, kp.v_tc);
        h = fnv1a64_ptr(h, kp.k_i4r);
        h = fnv1a64_ptr(h, kp.v_i4r);
        h = fnv1a64_ptr(h, kp.k_sink);
        h = fnv1a64_ptr(h, kp.v_sink);
    }
    return h;
}

void PlainModel::drop_all_window_graphs() {
    drop_short_prefill_graphs();
    auto drop_vec = [](std::vector<strata::gpu::Graph*>& vec) {
        for (auto*& g : vec) {
            if (g != nullptr) { strata::gpu::graph_destroy(g); g = nullptr; }
        }
    };
    auto drop_segs_vec = [](std::vector<std::vector<strata::gpu::Graph*>>& vec) {
        for (auto& s : vec) {
            for (auto* g : s) strata::gpu::graph_destroy(g);
            s.clear();
        }
    };
    drop_vec(exec_);
    drop_segs_vec(segs_);
    drop_vec(sexec_);
    drop_segs_vec(ssegs_);
    drop_vec(mexec_);
    drop_segs_vec(msegs_);
    drop_vec(rexec_);
    drop_vec(mrexec_);
    std::fill(exec_tw_.begin(), exec_tw_.end(), int8_t{-1});
    std::fill(rexec_tw_.begin(), rexec_tw_.end(), int8_t{-1});
    std::fill(sexec_qsa_mode_.begin(), sexec_qsa_mode_.end(), int8_t{-1});
}

bool PlainModel::ensure_batch_scratch(int batch_t, std::string& err) {
    const int want_t = std::clamp(batch_t, 1, opt_.max_t);
    bool moved_xq = false;
    if (dyn_scratch_ && xq_max_in_ > 0 && xq_dyn_.batch_cap() < want_t) {
        if (cs_ != nullptr && !strata::gpu::stream_sync(cs_)) {
            err = std::string("plain model: sync before dynamic MMVQ scratch resize: ") + strata::gpu::last_error();
            return false;
        }
        const size_t need = k::native_q8_1_bytes(xq_max_in_, want_t);
        if (!xq_dyn_.ensure(need, err, &moved_xq)) {
            err = "plain model dynamic MMVQ scratch: " + err;
            return false;
        }
        xq_ = xq_dyn_.data();
        xq_dyn_.set_batch_cap(want_t);
    }
    bool moved_win = false;
    if (!dense_ && !win_.ensure_batch_scratch(want_t, err, &moved_win)) return false;
    if (moved_xq || moved_win) drop_all_window_graphs();
    return true;
}

void PlainModel::flush_pcie_auto() {
    for (PlainModel* st : chain()) st->pcie_auto_.flush();
}

bool PlainModel::vram_pressure_tick(bool at_start, std::string& err) {
    if (!vpr_.active() || !cache_.elastic()) return true;
    size_t fb = 0, tb = 0;
    if (!strata::gpu::mem_info(&fb, &tb)) return true;
    const bool has_shrunk = cache_.mapped_bytes() < cache_.full_bytes();
    const VramPressureMonitor::Action act = vpr_.tick(fb, has_shrunk, at_start);
    if (act == VramPressureMonitor::Action::None) return true;
    const int64_t base_reserve = opt_.reserve_mib >= 0
                                     ? opt_.reserve_mib
                                     : static_cast<int64_t>(core::vram_room(total_b_, 1, kTierRoomLeast) >> 20);
    std::string answer;
    if (act == VramPressureMonitor::Action::Shrink) {
        drop_short_prefill_graphs();
        if (freeze_pool_) freeze_pool_->release_idle_vram();
        (void) PrefillVramBudget::for_device(dev_).reclaim_optional(
            static_cast<uint64_t>(vpr_.step_mib()) << 20, cs_);
        const int64_t target_free = static_cast<int64_t>(fb >> 20) + vpr_.step_mib();
        if (!vram(std::max(base_reserve, target_free), answer, err)) return false;
        vpr_.note_shrink();
    } else if (act == VramPressureMonitor::Action::Grow) {
        if (!vram(base_reserve, answer, err)) return false;
        vpr_.note_grow();
    }
    return true;
}

bool PlainModel::capture(int T, bool mtp, strata::gpu::Graph*& exec, std::vector<strata::gpu::Graph*>& segs,
                         std::string& err) {
    if (!ensure_batch_scratch(T, err)) return false;
    if (exec != nullptr || !segs.empty()) return true;
    int freed_sizes = 0;
    for (;;) {
        if (!strata::gpu::begin_capture(cs_)) {
            err = std::string("plain model: begin capture: ") + strata::gpu::last_error();
            return false;
        }
        bool ok = false;
        try {
            ok = mtp ? (glm_ ? record_mtp_glm5(T, cs_, err) : !row_slot_.empty() ? record_mtp_slots(T, cs_, err) : record_mtp(T, cs_, err))
                     : record_window(T, cs_, err, &segs);
        } catch (const std::exception& e) {
            err = std::string("plain model: recording the window: ") + e.what();
        }
        if (!ok) {
            strata::gpu::abandon_capture(cs_);
            for (auto* g : segs) strata::gpu::graph_destroy(g);
            segs.clear();
            return false;
        }
        strata::gpu::Graph* g = nullptr;
        if (strata::gpu::end_capture(cs_, &g)) {
            if (freed_sizes > 0)
                std::fprintf(stderr, "xestrata plain: no VRAM for the %d-token window graph: freed the graphs of %d "
                                     "other window sizes (they are captured again when used)\n", T, freed_sizes);
            if (win_.segmented() && !res_rec_ && !(mtp && mtp_dense_)) segs.push_back(g);
            else exec = g;
            return true;
        }
        for (auto* sg : segs) strata::gpu::graph_destroy(sg);
        segs.clear();
        const std::string cap_err = std::string("plain model: end capture: ") + strata::gpu::last_error();
        bool evicted = false;
        std::string eerr;
        if (!evict_window_graph(T, mtp, evicted, eerr)) { err = eerr; return false; }
        if (!evicted) { err = cap_err; return false; }
        ++freed_sizes;
    }
}

// STRATA_PLAIN_EAGER's window: what record() would have put in the graph, onto the stream as it is
bool PlainModel::run_window(int T, bool mtp, std::string& err) {
    if (!ensure_batch_scratch(T, err)) return false;
    try {
        return mtp ? (glm_ ? record_mtp_glm5(T, cs_, err) : !row_slot_.empty() ? record_mtp_slots(T, cs_, err)
                                                                              : record_mtp(T, cs_, err))
                   : record_window(T, cs_, err);
    } catch (const std::exception& e) {
        err = std::string("plain model: the window: ") + e.what();
        return false;
    }
}

// The window's inputs in the mapped staging: the tokens' embedding rows, their step records and rotary positions.
bool PlainModel::stage(const int32_t* tokens, int T, int64_t pos, std::string& err, bool emb, const int64_t* rows_pos,
                       bool mtp) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head;
    const k::QsaShapes qs = attn_shapes();
    for (int t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= n_vocab_) { err = "plain model: a token is out of the vocabulary"; return false; }
        const int64_t p = rows_pos != nullptr ? rows_pos[t] : pos + t;
        if (emb && !embed(tokens[t], p, h_emb_ + (size_t) t * N, mtp)) {
            err = "plain model: the embedding row could not be dequantized";
            return false;
        }
        k::qsa_step_fill(h_step_ + (size_t) t * k::kStepCount, p, qs);
        for (int64_t h = 0; h < NH; ++h) h_pos_[(size_t) (t * NH + h)] = (int32_t) p;
        int32_t* pk = h_pos_ + (size_t) opt_.max_t * NH;
        for (int64_t h = 0; h < qs.n_head_kv; ++h) pk[(size_t) (t * qs.n_head_kv + h)] = (int32_t) p;
    }
    return true;
}

// Every routed expert of `rings` MoE layers layers[0 ..] in VRAM: the device's residency table brought up to the host's
// first (a fill, a swap or an eviction since the last window changes it; the table is small, the compare a few us)
bool PlainModel::all_resident(int64_t rings, const int64_t* layers, std::string& err) {
    if (res_d_ == nullptr) return false;
    if (res_shadow_ != res_) {
        if (!k::refresh_verify_residency(res_d_, res_, res_shadow_, err)) {
            err = "plain model: the residency table: " + err;
            return false;
        }
    }
    const int64_t E = spec_.n_expert;
    for (int64_t r = 0; r < rings; ++r)
        for (int64_t e = 0; e < E; ++e)
            if (res_[(size_t) (layers[r] * E + e)] < 0) return false;
    return true;
}

bool PlainModel::capture_res(int T, bool mtp, strata::gpu::Graph*& exec, std::string& err) {
    if (exec != nullptr) return true;
    std::vector<strata::gpu::Graph*> none;   // the resident graph is never cut into segments
    res_rec_ = true;
    const bool ok = capture(T, mtp, exec, none, err);
    res_rec_ = false;
    return ok;
}

// What the pool would have counted for the window that ran without it (pool_fn's counts, expert_pool_count)
void PlainModel::res_count() {
    if (res_rings_.empty()) return;
    const int64_t E = spec_.n_expert, K = moe_k();
    const bool track = !tier_whole_ || opt_.vram_elastic || route_dump_ != nullptr || !disp_.usage.empty();
    for (size_t r = 0; r < res_rings_.size(); ++r) {
        const int64_t layer = res_rings_[r];
        if (track) {
            const int32_t* ids = h_rroute_ + r * (size_t) (opt_.max_t * K);
            for (int64_t i = 0; i < (int64_t) res_t_ * K; ++i)
                if (ids[i] >= 0 && ids[i] < E) heat_[(size_t) (layer * E + ids[i])] += 1.0;
            dump_routes(layer, ids, res_t_, K);
            disp_.layers = layer;
            expert_pool_count(disp_, ids, res_t_, K);
        }
        disp_.cache_hits += (int64_t) res_t_ * K;   // every routed entry a VRAM hit, as the pool's plan counts them
    }
    res_rings_.clear();
}

// Whether this window runs its graph without the host: every routed expert of its MoE layers in VRAM (as
// Qwen3.8-Flash-Next's verify window; STRATA_VERIFY_RESIDENT_GRAPH=0: never).  Asked before the window's graph is
// recorded, so a window records only the form it runs: recording both cost the short decodes more than the graph
// without the host saved (B70, 32 tokens after a 4K prompt: Qwen3.6-35B-A3B 120 -> 114 tok/s with both recorded,
// 123 with one; 2026-11-12).
bool PlainModel::res_window(int64_t rings, const int64_t* layers, std::string& err) {
    return !dense_ && MoeWindow::resident_graph_on() && all_resident(rings, layers, err);
}

bool PlainModel::launch_res(int T, bool mtp, strata::gpu::Graph*& exec, int64_t rings, const int64_t* layers,
                            std::string& err, int res_t) {
    if (!capture_res(T, mtp, exec, err)) return false;
    if (!strata::gpu::graph_launch(exec, cs_)) {
        err = std::string("plain model: launch: ") + strata::gpu::last_error();
        return false;
    }
    res_rings_.assign(layers, layers + rings);
    res_t_ = res_t > 0 ? res_t : T;
    return true;
}

bool PlainModel::launch_serve(strata::gpu::Graph* g, std::vector<strata::gpu::Graph*>& segs, int64_t rings,
                              const int64_t* layers, int T, std::string& err) {
    if (dense_ || rings == 0) {   // no rings to answer: the window's graph alone
        if (strata::gpu::graph_launch(g, cs_)) return true;
        err = std::string("plain model: launch: ") + strata::gpu::last_error();
        return false;
    }
    const bool seg = win_.segmented();
    const bool redo_safe = window_redo_on() && (n_gdn_local_ == 0 || (T > 1 && gdn_rec_qkv_ != nullptr));
    const int max_redos = redo_safe ? window_redo_max() : 0;
    std::vector<int> grps((size_t) rings, 0), tbs((size_t) rings, 0), ns((size_t) rings, T);
    for (int attempt = 0;; ++attempt) {
        const int64_t misses0 = disp_.multi_misses;
        const int64_t pcie0 = disp_.pcie_experts;
        win_.reset();
        if (!strata::gpu::graph_launch(seg ? segs[0] : g, cs_, win_.wait_event())) {
            err = std::string("plain model: launch: ") + strata::gpu::last_error();
            return false;
        }
        win_.mark_launched();
        (void) strata::gpu::stream_idle(cs_);
        if (seg) win_.set_segments(&segs);
        if (win_.serve(rings, layers, grps.data(), 1, tbs.data(), ns.data(), &PlainModel::pool_fn, this, cs_, err)) {
            if (!pcie_req_ && pcie_probe_ < 0 && pcie_auto_.active()) {
                pcie_auto_.observe_window(win_.last_answer_ms(), win_.last_wait_ms(), disp_.multi_misses - misses0,
                                          disp_.pcie_experts - pcie0, disp_);
            }
            return true;
        }
        if (!win_.was_released() || attempt >= max_redos) return false;
        std::fprintf(stderr, "xestrata plain: WINDOW_REDO attempt %d/%d after stalled window (%s)\n", attempt + 1,
                     max_redos, err.c_str());
        std::string rec_err;
        if (!win_.recover_after_release(cs_, rec_err)) {
            err = rec_err;
            return false;
        }
        if (!vram_pressure_tick(true, rec_err)) {
            err = rec_err;
            return false;
        }
        err.clear();
    }
}

bool PlainModel::forward(const int32_t* tokens, int T, int64_t pos, int32_t* out, float* logits, std::string& err,
                         bool defer) {
    if (ernie_) return ernie_forward(tokens, T, pos, out, logits, err);
    if (suzume_) return suzume_forward(tokens, T, pos, out, logits, err);
    if (loop_) return loop_forward(tokens, T, pos, out, logits, err, defer);
    if (T < 1 || T > opt_.max_t || pos < 0 || pos + T > opt_.max_cells) {
        err = "plain model: the window is out of range";
        return false;
    }
    if (cpu_ != nullptr) return cpu_run(tokens, T, pos, T, out, logits, err);
    const float* hand = nullptr;   // each stage's rows to the next
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->stage_forward(tokens, T, pos, hand, err, defer)) return false;
        hand = st->h_hand_;
    }
    PlainModel& t = tail();
    const OnDevice on(t.dev_);
    for (int i = 0; i < T; ++i) out[i] = ((volatile int32_t*) t.h_out_)[i];
    if (logits != nullptr && !strata::gpu::copy(logits, t.logits_, (size_t) T * (size_t) n_vocab_ * 4)) {
        err = "plain model: reading the logits failed";
        return false;
    }
    t.last_T_ = T;
    t.mtp_h_set_ = false;
    return true;
}

bool PlainModel::forward_run(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                             std::string& err, const std::function<void(int64_t)>& progress) {
    if (cpu_ != nullptr) {   // one run; out and logits the last window's rows
        if (n < 1) { err = "plain model: no tokens to run"; return false; }
        const int last = (int) ((n - 1) % opt_.max_t) + 1;
        if (!cpu_run(tokens, n, pos, last, out, logits, err)) return false;
        if (progress) progress(n);
        return true;
    }
    const std::vector<PlainModel*> st = chain();
    const size_t S = st.size();
    struct Win { int64_t at; int T; std::vector<float> hand; };
    std::vector<Win> wins;
    for (int64_t p = 0; p < n;) {
        const int T = (int) std::min<int64_t>(opt_.max_t, n - p);
        wins.push_back({p, T, {}});
        p += T;
    }
    if (wins.empty()) { err = "plain model: no tokens to read"; return false; }
    if (S < 2 || opt_.pipeline_windows == 0 || wins.size() < 2) {
        for (const Win& w : wins) {
            if (!forward(tokens + w.at, w.T, pos + w.at, out, &w == &wins.back() ? logits : nullptr, err)) return false;
            // DFlash2's prompt taps: the window's own (set_prompt_taps)
            PlainModel& t = tail();
            if (t.prompt_taps_ && !t.prompt_taps_deliver(t.tap_dev_, w.T, pos + w.at, t.cs_, err)) return false;
            if (progress) progress(w.at + w.T);
        }
        seed_draft_shortlist(tokens, n);
        return true;
    }
    if (pos < 0 || pos + n > opt_.max_cells) { err = "plain model: the window is out of range"; return false; }
    const size_t J = wins.size();
    std::vector<std::string> errs(S);
    std::vector<char> failed(S, 0);
    auto run = [&](size_t s, size_t j) {
        PlainModel* m = st[s];
        Win& w = wins[j];
        const OnDevice on(m->dev_);
        if (!m->stage_forward(tokens + w.at, w.T, pos + w.at, s == 0 ? nullptr : wins[j].hand.data(), errs[s], false)) {
            failed[s] = 1;
            return;
        }
        if (s + 1 < S) w.hand.assign(m->h_hand_, m->h_hand_ + (size_t) w.T * (size_t) m->hand_w_);
    };
    for (size_t tick = 0; tick < J + S - 1; ++tick) {
        piping_ = true;
        {
            std::vector<std::thread> others;
            for (size_t s = 1; s < S; ++s)
                if (tick >= s && tick - s < J) others.emplace_back(run, s, tick - s);
            if (tick < J) run(0, tick);
            for (auto& t : others) t.join();
        }
        piping_ = false;
        for (size_t s = 0; s < S; ++s)
            if (failed[s]) {
                err = errs[s];
                return false;
            }
        if (tick >= S - 1) {
            const Win& w = wins[tick - (S - 1)];
            if (progress) progress(w.at + w.T);
            if (!w.hand.empty()) std::vector<float>().swap(wins[tick - (S - 1)].hand);
        }
    }
    PlainModel& t = tail();
    const OnDevice on(t.dev_);
    const int T = wins.back().T;
    for (int i = 0; i < T; ++i) out[i] = ((volatile int32_t*) t.h_out_)[i];
    if (logits != nullptr && !strata::gpu::copy(logits, t.logits_, (size_t) T * (size_t) n_vocab_ * 4)) {
        err = "plain model: reading the logits failed";
        return false;
    }
    t.last_T_ = T;
    t.mtp_h_set_ = false;
    return true;
}

bool PlainModel::tp_stage_forward(const int32_t* tokens, int T, int64_t pos, std::string& err, bool defer) {
    if (!tp_group_ || !tp_group_->initialized() || (int) tp_peers_.size() + 1 != tp_degree_) {
        err = "plain model TP: CollectiveGroup or peer ranks not initialized";
        return false;
    }
    if (tp_group_->aborted()) {
        err = "plain model TP: CollectiveGroup aborted (" + tp_group_->abort_reason() + ")";
        return false;
    }
    const auto ranks = tp_all_ranks();
    const int world = tp_degree_;
    const int64_t N_embd = spec_.n_embd;
    const int64_t E = spec_.n_expert;
    const int64_t K = moe_k();
    const float eps = (float) spec_.rms_eps;
    const bool rnorm = softmax_router_norm();
    const float rscale = (float) spec_.routed_scaling_factor;
    const int ced_nk = (int) moe_ced_native_k_eff();
    const float ced_th = opt_.moe_ced_theta;

    struct TpQsaReset {
        std::vector<PlainModel*> rs;
        ~TpQsaReset() {
            for (PlainModel* m : rs) {
                m->qsa_short_ = false;
                m->qsa_below_bound_ = false;
                m->qsa_use_tw_ = false;
            }
        }
    } qsa_reset{ranks};

    // 1. Ensure batch scratch (dynamic Q8_1 xq_ & MoE buffers) and stage tokens/positions on all ranks (B14).
    for (int r = 0; r < world; ++r) {
        PlainModel* m = ranks[(size_t) r];
        const OnDevice on(m->dev_);
        if (!m->ensure_batch_scratch(T, err)) return false;
        if (!m->settle_window(err) || !m->stage(tokens, T, pos, err, r == 0)) return false;
        if (r > 0) {
            std::memcpy(m->h_emb_, h_emb_, static_cast<size_t>(T) * static_cast<size_t>(N_embd) * sizeof(float));
        }
        m->ring_advance(pos, T);
        if (!m->dense_) m->win_.reset();
        const k::QsaShapes qs = m->attn_shapes();
        const bool dense_override = m->sparse_qsa_ && !m->qsa_runtime_on_;
        const bool has_tw = m->sparse_qsa_ && m->qsa_runtime_on_ && m->twindex_ && m->twindex_->ready();
        const bool want_tw = has_tw && m->twindex_->should_select(pos + T, T, qs.idx_top_k);
        const bool below_bound = m->sparse_qsa_ && m->qsa_runtime_on_ && !want_tw && !m->any_qsa_kv_streamed() &&
                                 k::qsa_below_exact_bound(pos + T, qs);
        m->qsa_short_ = dense_override;
        m->qsa_below_bound_ = below_bound;
        m->qsa_use_tw_ = want_tw;
        const int64_t NH = m->spec_.n_head;
        const int64_t NKV = qs.n_head_kv;
        k::copy_from_mapped(m->x_, m->m_emb_, (int64_t) T * N_embd, m->cs_);
        k::copy_i32_from_mapped(m->step_, m->m_step_, (int64_t) T * k::kStepCount, m->cs_);
        if (m->qsa_below_bound_ && m->qsa_ids_ != nullptr) {
            k::qsa_fill_exact_sel(m->step_, T, 2052, m->qsa_ids_, m->cs_);
        }
        k::copy_i32_from_mapped(m->pos_, m->m_pos_, (int64_t) m->opt_.max_t * (NH + NKV), m->cs_);
    }

    const uint64_t win_id = ++tp_win_seq_;
    std::array<gpu::Stream, CollectiveGroup::kMaxRanks> streams{};
    std::array<const void*, CollectiveGroup::kMaxRanks> mix_srcs{};
    std::array<void*, CollectiveGroup::kMaxRanks> mix_dsts{};
    std::array<const void*, CollectiveGroup::kMaxRanks> moe_srcs{};
    std::array<void*, CollectiveGroup::kMaxRanks> moe_dsts{};
    std::array<uint32_t, CollectiveGroup::kMaxRanks> rank_ring{};
    for (int r = 0; r < world; ++r) {
        streams[(size_t) r] = ranks[(size_t) r]->cs_;
        mix_srcs[(size_t) r] = ranks[(size_t) r]->mix_;
        mix_dsts[(size_t) r] = ranks[(size_t) r]->mix_;
        moe_srcs[(size_t) r] = ranks[(size_t) r]->moe_out_;
        moe_dsts[(size_t) r] = ranks[(size_t) r]->moe_out_;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> route_root_pkt;
    std::array<std::vector<uint8_t>, CollectiveGroup::kMaxRanks> route_rx_pkts;
    std::array<void*, CollectiveGroup::kMaxRanks> route_rx_ptrs{};

    for (int64_t l = 0; l < spec_.n_layer; ++l) {
        // Phase 1: Attention / GDN local partial output -> mix_
        for (int r = 0; r < world; ++r) {
            PlainModel* m = ranks[(size_t) r];
            const OnDevice on(m->dev_);
            if (!m->record_block(m->blocks_[(size_t) l], m->spec_.moe_index(l), T, rank_ring[(size_t) r],
                                 m->segs_[(size_t) T], m->cs_, err, false, TpBlockPhase::AttnOnly)) {
                tp_group_->abort(err);
                return false;
            }
        }
        // AllReduce #1 across mix_ (v2 §4.3, B09, B14)
        uint64_t seq1 = 0;
        if (!tp_group_->next_seq(seq1, err)) return false;
        OpKey key1{};
        key1.epoch = tp_group_->epoch();
        key1.request = tp_req_id_;
        key1.window = win_id;
        key1.visit = static_cast<uint64_t>(l);
        key1.phase = 1;
        key1.seq = seq1;
        key1.rows = T;
        key1.cols = N_embd;
        key1.dtype = tp_group_->codec();
        key1.kind = CollectiveOpKind::AllReduceSum;
        if (!tp_group_->allreduce_sum_lockstep(key1, mix_srcs.data(), mix_dsts.data(), streams.data(), err)) {
            return false;
        }

        // Phase 2: MoE Router Broadcast (Rank 0 authoritative) or Dense FFN
        const bool is_moe_blk = !dense_ && !blocks_[(size_t) l].dense_ffn;
        if (is_moe_blk) {
            const int64_t ml = spec_.moe_index(l);
            const size_t n_entries = static_cast<size_t>(T) * static_cast<size_t>(K);
            const size_t ids_bytes = n_entries * sizeof(int32_t);
            const size_t w_bytes = n_entries * sizeof(float);
            const size_t pkt_bytes = sizeof(uint64_t) + ids_bytes + w_bytes;
            route_root_pkt.resize(pkt_bytes);
            for (int r = 0; r < world; ++r) {
                route_rx_pkts[(size_t) r].resize(pkt_bytes);
                route_rx_ptrs[(size_t) r] = route_rx_pkts[(size_t) r].data();
            }
            for (int r = 0; r < world; ++r) {
                PlainModel* m = ranks[(size_t) r];
                const OnDevice on(m->dev_);
                const Block& b = m->blocks_[(size_t) l];
                const bool sh_q8 = m->has_shared_ && q8_in(b.sh_gate) && q8_in(b.sh_up) && q8_in(b.sh_down);
                m->steer_block_out(b, T, m->mix_, m->cs_, 0);
                k::native_qsa_add_rms_norm_weighted(m->x_, m->mix_, b.post_norm, m->hn_, (int) N_embd, T, eps, m->cs_,
                                                    sh_q8 ? m->xq_ : nullptr);
                if (r == 0) {
                    k::f32_gemv_fp32_mmvf_multi(m->hn_, N_embd, b.router, m->rlog_, E, N_embd, E, T, m->cs_);
                    k::router_top10(m->rlog_, T, (int) E, (int) K, m->ids_, m->w_, m->cs_, rnorm, rscale, ced_nk,
                                    ced_th);
                    if (!strata::gpu::stream_sync(m->cs_)) {
                        err = std::string("plain model TP: router sync: ") + strata::gpu::last_error();
                        tp_group_->abort(err);
                        return false;
                    }
                    const uint64_t ep = tp_group_->epoch();
                    std::memcpy(route_root_pkt.data(), &ep, sizeof(ep));
                    if (!strata::gpu::copy(route_root_pkt.data() + sizeof(ep), m->ids_, ids_bytes) ||
                        !strata::gpu::copy(route_root_pkt.data() + sizeof(ep) + ids_bytes, m->w_, w_bytes)) {
                        err = "plain model TP: router D2H failed";
                        tp_group_->abort(err);
                        return false;
                    }
                }
            }
            uint64_t seq_b = 0;
            if (!tp_group_->next_seq(seq_b, err)) return false;
            OpKey key_b = key1;
            key_b.phase = 2;
            key_b.seq = seq_b;
            key_b.rows = T;
            key_b.cols = K;
            key_b.kind = CollectiveOpKind::Broadcast;
            key_b.root_rank = 0;
            if (!tp_group_->broadcast_bytes_lockstep(key_b, route_root_pkt.data(), false, route_rx_ptrs.data(), false,
                                                     pkt_bytes, streams.data(), err)) {
                return false;
            }
            // Validate broadcast packet & mask non-owned experts on each rank (B15).
            for (int r = 0; r < world; ++r) {
                PlainModel* m = ranks[(size_t) r];
                uint64_t rx_ep = 0;
                std::memcpy(&rx_ep, route_rx_pkts[(size_t) r].data(), sizeof(rx_ep));
                if (rx_ep != tp_group_->epoch()) {
                    err = "plain model TP: router broadcast epoch mismatch on rank " + std::to_string(r);
                    tp_group_->abort(err);
                    return false;
                }
                m->tp_route_ids_host_.resize(n_entries);
                m->tp_route_w_host_.resize(n_entries);
                std::memcpy(m->tp_route_ids_host_.data(), route_rx_pkts[(size_t) r].data() + sizeof(rx_ep), ids_bytes);
                std::memcpy(m->tp_route_w_host_.data(), route_rx_pkts[(size_t) r].data() + sizeof(rx_ep) + ids_bytes,
                            w_bytes);
                for (int t = 0; t < T; ++t) {
                    for (int64_t k0 = 0; k0 < K; ++k0) {
                        const size_t idx = (size_t) t * (size_t) K + (size_t) k0;
                        const int32_t eid = m->tp_route_ids_host_[idx];
                        const float wt = m->tp_route_w_host_[idx];
                        if (eid < 0 || eid >= E || !std::isfinite(wt)) {
                            err = "plain model TP: invalid routed expert/weight on rank " + std::to_string(r);
                            tp_group_->abort(err);
                            return false;
                        }
                        for (int64_t k1 = k0 + 1; k1 < K; ++k1) {
                            if (m->tp_route_ids_host_[(size_t) t * (size_t) K + (size_t) k1] == eid) {
                                err = "plain model TP: duplicate routed expert in row on rank " + std::to_string(r);
                                tp_group_->abort(err);
                                return false;
                            }
                        }
                    }
                }
                for (size_t idx = 0; idx < n_entries; ++idx) {
                    if (!tp_manifest_.moe.is_owned(ml, m->tp_route_ids_host_[idx], r)) {
                        m->tp_route_ids_host_[idx] = -1;
                        m->tp_route_w_host_[idx] = 0.0f;
                    }
                }
                const OnDevice on(m->dev_);
                if (!strata::gpu::copy_async(m->ids_, m->tp_route_ids_host_.data(), ids_bytes, m->cs_) ||
                    !strata::gpu::copy_async(m->w_, m->tp_route_w_host_.data(), w_bytes, m->cs_)) {
                    err = "plain model TP: uploading filtered routes failed on rank " + std::to_string(r);
                    tp_group_->abort(err);
                    return false;
                }
                m->tp_pre_routed_ = true;
            }
        }

        for (int r = 0; r < world; ++r) {
            PlainModel* m = ranks[(size_t) r];
            const OnDevice on(m->dev_);
            const bool ok = m->record_block(m->blocks_[(size_t) l], m->spec_.moe_index(l), T, rank_ring[(size_t) r],
                                            m->segs_[(size_t) T], m->cs_, err, false, TpBlockPhase::FfnOnly);
            m->tp_pre_routed_ = false;
            if (!ok) {
                tp_group_->abort(err);
                return false;
            }
        }

        // AllReduce #2 across moe_out_ (v2 §4.3–§4.4, B09, B14, B15)
        uint64_t seq2 = 0;
        if (!tp_group_->next_seq(seq2, err)) return false;
        OpKey key2 = key1;
        key2.phase = 3;
        key2.seq = seq2;
        if (!tp_group_->allreduce_sum_lockstep(key2, moe_srcs.data(), moe_dsts.data(), streams.data(), err)) {
            return false;
        }

        // Phase 3: Post-FFN residual add & steer on all ranks
        for (int r = 0; r < world; ++r) {
            PlainModel* m = ranks[(size_t) r];
            const OnDevice on(m->dev_);
            if (!m->record_block(m->blocks_[(size_t) l], m->spec_.moe_index(l), T, rank_ring[(size_t) r],
                                 m->segs_[(size_t) T], m->cs_, err, false, TpBlockPhase::PostFfnOnly)) {
                tp_group_->abort(err);
                return false;
            }
        }
    }

    // Rank 0 exclusively executes final norm, LM head, and token pick (v2 §4.4, B15).
    {
        const OnDevice on0(dev_);
        k::native_qsa_rms_norm_weighted(x_, out_norm_, hn_, (int) N_embd, T, eps, cs_);
        head_logits(hn_, T, cs_);
        pick(logits_, T, pos, m_out_, cs_);
    }

    // Synchronize every rank & perform lockstep commit vote before publishing tokens (B15, B16).
    bool rank_ok[CollectiveGroup::kMaxRanks] = {};
    for (int r = 0; r < world; ++r) {
        PlainModel* m = ranks[(size_t) r];
        const OnDevice on(m->dev_);
        rank_ok[r] = strata::gpu::stream_sync(m->cs_) && !m->disp_.failed;
        if (!rank_ok[r] && err.empty()) {
            err = m->disp_.failed ? (std::string("plain model TP: CPU experts failed: ") + (m->disp_.fail ? m->disp_.fail : ""))
                                  : (std::string("plain model TP: stream sync failed on rank ") + std::to_string(r) +
                                     ": " + strata::gpu::last_error());
        }
    }
    uint64_t seq_v = 0;
    if (!tp_group_->next_seq(seq_v, err)) return false;
    OpKey vote_key{};
    vote_key.epoch = tp_group_->epoch();
    vote_key.request = tp_req_id_;
    vote_key.window = win_id;
    vote_key.visit = static_cast<uint64_t>(spec_.n_layer);
    vote_key.phase = 4;
    vote_key.seq = seq_v;
    vote_key.rows = T;
    vote_key.cols = 1;
    vote_key.kind = CollectiveOpKind::CommitVote;
    bool all_ok = false;
    if (!tp_group_->commit_vote_lockstep(vote_key, rank_ok, all_ok, err) || !all_ok) {
        if (err.empty()) err = "plain model TP: commit vote failed across ranks";
        return false;
    }

    if (T > 1 && !defer) {
        for (int r = 0; r < world; ++r) {
            PlainModel* m = ranks[(size_t) r];
            if (m->gdn_rec_qkv_ == nullptr) continue;
            const OnDevice on(m->dev_);
            if (!m->commit_gdn_stage(T, T, err)) return false;
        }
    }
    const double win_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    win_ms_ += win_ms;
    ++windows_;
    progress_beat();
    progress_tick();
    if (!defer) {
        for (int r = 0; r < world; ++r) {
            PlainModel* m = ranks[(size_t) r];
            const OnDevice on(m->dev_);
            if (!m->after_rows(T, pos, err)) return false;
        }
    }
    return true;
}

bool PlainModel::stage_forward(const int32_t* tokens, int T, int64_t pos, const float* hand_in, std::string& err,
                               bool defer) {
    if (tp_degree_ > 1 && tp_rank_ == 0) {
        return tp_stage_forward(tokens, T, pos, err, defer);
    }
    if (T < 1 || (size_t) T >= exec_.size() || (size_t) T >= segs_.size() || (size_t) T >= sexec_.size() ||
        (size_t) T >= ssegs_.size() || (size_t) T >= rexec_.size() || (size_t) T >= exec_tw_.size() ||
        (size_t) T >= rexec_tw_.size() || (size_t) T >= sexec_qsa_mode_.size()) {
        err = "plain model: window graph slots are not initialized for T=" + std::to_string(T);
        return false;
    }
    if (!settle_window(err) || !stage(tokens, T, pos, err, first())) return false;
    if (boost_slots_ > 0 && !decode_boost_active_) activate_decode_kv_boost(pos);
    if (hand_in != nullptr) std::memcpy(h_in_, hand_in, (size_t) T * (size_t) hand_w_ * 4);
    ring_advance(pos, T);
    pcie_probe_before();
    const double pool0 = disp_.ms_plan + disp_.ms_actq + disp_.ms_jobs + disp_.ms_run;
    // while the form is timed, the one-row windows take the two in turns (the same tokens either way)
    const bool kv_cpu_split = kv_split_active(pos, T);
    const int kv_format = opt_.kv_int8 | (opt_.kv_q4 << 1) | (opt_.kv_tcq << 3) | (opt_.kv_i4r << 6);
    if (T == 1 && !kv_cpu_split)
        step_form_.init_probe(cs_, "plain", dense_, le_ - lb_, spec_.n_embd, kv_format);
    const bool timing = !kv_cpu_split && step_form_.form() == -1 && T == 1;
    bool eager = kv_cpu_split || step_form_.form() == 1 || (timing && step_form_.straight());
    const bool res = !eager && res_window(moe_trunk_, moe_local_.data(), err);
    const k::QsaShapes qs = attn_shapes();
    // Runtime QSA disabled (!qsa_runtime_on_, e.g. multimodal dense policy): keep indexer keys current and attend
    // densely. Below the exactness bound (pos + T <= 2051, non-streamed, non-Twindex, !XESTRATA_QSA_EAGER): fill
    // qsa_ids_ once per window and reuse across every QSA layer with the exact same qsa_decode_attn_batch kernel.
    const bool dense_override = sparse_qsa_ && !qsa_runtime_on_;
    const bool has_tw = sparse_qsa_ && qsa_runtime_on_ && twindex_ && twindex_->ready();
    const bool want_tw = has_tw && twindex_->should_select(pos + T, T, qs.idx_top_k);
    const bool below_bound = sparse_qsa_ && qsa_runtime_on_ && !want_tw && !any_qsa_kv_streamed() &&
                             k::qsa_below_exact_bound(pos + T, qs);
    const bool use_short_slot = dense_override || below_bound;
    const int8_t target =
        dense_override ? int8_t{3} : (below_bound ? int8_t{2} : (want_tw ? int8_t{1} : int8_t{0}));
    qsa_short_ = dense_override;
    qsa_below_bound_ = below_bound;
    qsa_use_tw_ = want_tw;
    struct QsaReset {
        bool &sh, &bb, &tw;
        ~QsaReset() { sh = false; bb = false; tw = false; }
    } qsa_reset{qsa_short_, qsa_below_bound_, qsa_use_tw_};
    if (!eager && sparse_qsa_) {
        if (res) {
            if (rexec_[(size_t) T] != nullptr && rexec_tw_[(size_t) T] != target) {
                if (!strata::gpu::stream_sync(cs_)) {
                    err = std::string("plain model: QSA mode switch sync: ") + strata::gpu::last_error();
                    return false;
                }
                strata::gpu::graph_destroy(rexec_[(size_t) T]);
                rexec_[(size_t) T] = nullptr;
                rexec_tw_[(size_t) T] = -1;
                if (want_tw)
                    std::fprintf(stderr,
                                 "xestrata plain: twindex switched on for %d-token resident window at pos %lld "
                                 "(%lld blocks >= %lld)\n",
                                 T, (long long) pos, (long long) ((pos + T) / 4),
                                 (long long) twindex_->runtime_threshold(T));
            }
        } else if (use_short_slot) {
            if ((sexec_[(size_t) T] != nullptr || !ssegs_[(size_t) T].empty()) &&
                sexec_qsa_mode_[(size_t) T] != target) {
                if (!strata::gpu::stream_sync(cs_)) {
                    err = std::string("plain model: QSA mode switch sync: ") + strata::gpu::last_error();
                    return false;
                }
                if (sexec_[(size_t) T] != nullptr) {
                    strata::gpu::graph_destroy(sexec_[(size_t) T]);
                    sexec_[(size_t) T] = nullptr;
                }
                for (auto* g : ssegs_[(size_t) T]) strata::gpu::graph_destroy(g);
                ssegs_[(size_t) T].clear();
                sexec_qsa_mode_[(size_t) T] = -1;
            }
        } else if ((exec_[(size_t) T] != nullptr || !segs_[(size_t) T].empty()) && exec_tw_[(size_t) T] != target) {
            if (!strata::gpu::stream_sync(cs_)) {
                err = std::string("plain model: QSA mode switch sync: ") + strata::gpu::last_error();
                return false;
            }
            if (exec_[(size_t) T] != nullptr) {
                strata::gpu::graph_destroy(exec_[(size_t) T]);
                exec_[(size_t) T] = nullptr;
            }
            for (auto* g : segs_[(size_t) T]) strata::gpu::graph_destroy(g);
            segs_[(size_t) T].clear();
            exec_tw_[(size_t) T] = -1;
            if (want_tw)
                std::fprintf(stderr,
                             "xestrata plain: twindex switched on for %d-token window at pos %lld "
                             "(%lld blocks >= %lld)\n",
                             T, (long long) pos, (long long) ((pos + T) / 4),
                             (long long) twindex_->runtime_threshold(T));
        }
    }
    auto& ex = use_short_slot ? sexec_ : exec_;
    auto& sg = use_short_slot ? ssegs_ : segs_;
    if (!err.empty()) return false;
    if (!eager && !res && !record(T, false, err)) {
        if (!dense_ || !strata::gpu::device_sync()) return false;
        std::fprintf(stderr, "xestrata plain: decode graph recording failed (%s); using direct submission\n", err.c_str());
        step_form_.select(1);
        eager = true;
        err.clear();
    }
    if (!eager && !res) {
        if (use_short_slot) sexec_qsa_mode_[(size_t) T] = target;
        else exec_tw_[(size_t) T] = target;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    if (eager) {
        eager_kv_split_ = kv_cpu_split;
        if (kv_cpu_split && !dense_) win_.reset();
        ok = run_window(T, false, err);
        eager_kv_split_ = false;
    } else if (res) {
        ok = launch_res(T, false, rexec_[(size_t) T], moe_trunk_, moe_local_.data(), err);
    } else {
        ok = launch_serve(ex[(size_t) T], sg[(size_t) T], moe_trunk_, moe_local_.data(), T, err);
    }
    if (ok && !eager && res) rexec_tw_[(size_t) T] = target;
    qsa_short_ = false;   // (the batch windows and the MTP layer record the full form)
    qsa_below_bound_ = false;
    qsa_use_tw_ = false;
    if (!ok) return false;
    if (T > 1 && !defer && gdn_rec_qkv_ != nullptr && !commit_gdn_stage(T, T, err)) return false;
    if (cpu_tail_ != nullptr && !tail_and_head(T, pos, err)) return false;
    if (last()) pick(logits_, T, pos, m_out_, cs_);
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain model: the window: ") + strata::gpu::last_error();
        return false;
    }
    res_count();
    if (vpr_.active() && !vram_pressure_tick(false, err)) return false;
    const double win_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (qsa_scan_prof_ && !dense_override) {
        if (qsa_scan_prof_events_) {
            float wms = 0.0f;
            if (strata::gpu::event_elapsed_ms(&wms, qsa_prof_win_ev_[0], qsa_prof_win_ev_[1])) {
                double sc = 0.0, tk = 0.0, at = 0.0;
                for (size_t a = 0; a < qsa_weights_.size(); ++a) {
                    if (!qsa_weights_[a].q.data) continue;
                    float ms0 = 0.0f, ms1 = 0.0f, ms2 = 0.0f;
                    if (strata::gpu::event_elapsed_ms(&ms0, qsa_prof_layer_ev_[a][0], qsa_prof_layer_ev_[a][1])) sc += ms0;
                    if (strata::gpu::event_elapsed_ms(&ms1, qsa_prof_layer_ev_[a][1], qsa_prof_layer_ev_[a][2])) tk += ms1;
                    if (strata::gpu::event_elapsed_ms(&ms2, qsa_prof_layer_ev_[a][2], qsa_prof_layer_ev_[a][3])) at += ms2;
                }
                qsa_prof_scores_ += sc;
                qsa_prof_topk_ += tk;
                qsa_prof_attn_ += at;
                qsa_prof_win_ += (double) wms;
                qsa_prof_wall_ms_ += win_ms;
                ++qsa_prof_wins_;
                qsa_prof_toks_ += T;
            }
        } else if (qsa_prof_dev_ != nullptr &&
                   strata::gpu::copy(qsa_prof_host_.data(), qsa_prof_dev_,
                                     qsa_prof_host_.size() * sizeof(unsigned long long))) {
            const auto diff = [](unsigned long long b, unsigned long long a) {
                return (a != 0 && b >= a) ? (double) (b - a) : 0.0;
            };
            const double w = diff(qsa_prof_host_[1], qsa_prof_host_[0]);
            if (w > 0.0) {
                double sc = 0.0, tk = 0.0, at = 0.0;
                for (size_t a = 0; a < qsa_weights_.size(); ++a) {
                    if (!qsa_weights_[a].q.data) continue;
                    const size_t base = 2 + a * 4;
                    sc += diff(qsa_prof_host_[base + 1], qsa_prof_host_[base + 0]);
                    tk += diff(qsa_prof_host_[base + 2], qsa_prof_host_[base + 1]);
                    at += diff(qsa_prof_host_[base + 3], qsa_prof_host_[base + 2]);
                }
                qsa_prof_scores_ += sc;
                qsa_prof_topk_ += tk;
                qsa_prof_attn_ += at;
                qsa_prof_win_ += w;
                qsa_prof_wall_ms_ += win_ms;
                ++qsa_prof_wins_;
                qsa_prof_toks_ += T;
            }
        }
    }
    if (timing) step_form_.timed(win_ms, "xestrata plain", "the decode windows");
    pcie_probe_after(win_ms, T);
    if (disp_.failed) {
        err = std::string("plain model: the CPU experts: ") + (disp_.fail ? disp_.fail : "failed");
        return false;
    }
    pool_ms_ += disp_.ms_plan + disp_.ms_actq + disp_.ms_jobs + disp_.ms_run - pool0;
    win_ms_ += win_ms;
    ++windows_;
    if (root_->fs_swap_) root_->fs_swap_->completed.fetch_add(1, std::memory_order_release);
    progress_beat();   // the serve watchdog: a window (decode or prompt) is still moving
    progress_tick();   // plain's windows run as one graph launch: the tick counts windows, not their layers
    return defer || after_rows(T, pos, err);
}

bool PlainModel::forward_slots(const int32_t* tokens, const int* slot, const int64_t* pos,
                               const k::SamplerParams* sp, int T, int32_t* out, std::string& err) {
    if (loop_) return loop_forward_slots(tokens, slot, pos, sp, T, out, err);
    const int n = batch_slot_count();
    if (T < 1 || T > opt_.max_t) { err = "plain model: the batch window is out of range"; return false; }
    for (int t = 0; t < T; ++t) {
        // a slot's second row (--batch-mtp): its draft, at the position after its token
        const bool second = t > 0 && slot[t] == slot[t - 1];
        if (slot[t] < 0 || slot[t] >= n || (t > 0 && slot[t] < slot[t - 1]) || pos[t] < 0 || pos[t] >= opt_.max_cells ||
            (second && (!batch_drafts() || pos[t] != pos[t - 1] + 1 || (t > 1 && slot[t - 2] == slot[t])))) {
            err = "plain model: a batch row's slot or position is out of range";
            return false;
        }
    }
    const float* hand = nullptr;
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->stage_slots(tokens, slot, pos, sp, T, hand, err)) return false;
        hand = st->h_hand_;
    }
    PlainModel& t = tail();
    const OnDevice on(t.dev_);
    for (int i = 0; i < T; ++i) out[i] = ((volatile int32_t*) t.h_out_)[i];
    for (PlainModel* st : chain()) {   // the live session's drafting starts again at its next request
        st->cur_ = -1;
        st->drafts_.clear();
        st->draft_dists_.clear();
        st->mtp_h_set_ = false;
    }
    return true;
}

bool PlainModel::pipe_empty() const {
    return std::all_of(pipe_.begin(), pipe_.end(), [](const GroupWindow* w) { return w == nullptr; });
}

bool PlainModel::pipe_tick(GroupWindow* enter, GroupWindow*& done, std::string& err) {
    const std::vector<PlainModel*> st = chain();
    const size_t S = st.size();
    if (pipe_.size() != S) pipe_.assign(S, nullptr);
    done = nullptr;
    if (enter != nullptr) {   // a group's rows: its slots ascending, each once
        const int T = (int) enter->tokens.size();
        bool ok = T >= 1 && T <= opt_.max_t && enter->slot.size() == (size_t) T && enter->pos.size() == (size_t) T &&
                  enter->sp.size() == (size_t) T;
        for (int t = 0; ok && t < T; ++t)
            ok = enter->slot[(size_t) t] >= 0 && enter->slot[(size_t) t] < batch_slot_count() &&
                 (t == 0 || enter->slot[(size_t) t] > enter->slot[(size_t) t - 1]) && enter->pos[(size_t) t] >= 0 &&
                 enter->pos[(size_t) t] < opt_.max_cells;
        if (!ok) { err = "plain model: a group's batch window is out of range"; return false; }
    }
    for (size_t s = S; s-- > 1;) pipe_[s] = pipe_[s - 1];
    pipe_[0] = enter;
    std::vector<std::string> errs(S);
    std::vector<char> failed(S, 0);
    auto run = [&](size_t s) {
        GroupWindow* w = pipe_[s];
        if (w == nullptr) return;
        PlainModel* m = st[s];
        const OnDevice on(m->dev_);
        const int T = (int) w->tokens.size();
        if (!m->stage_slots(w->tokens.data(), w->slot.data(), w->pos.data(), w->sp.data(), T,
                            s == 0 ? nullptr : w->hand.data(), errs[s])) {
            failed[s] = 1;
            return;
        }
        if (s + 1 < S) {
            w->hand.assign(m->h_hand_, m->h_hand_ + (size_t) T * (size_t) m->hand_w_);
        } else {
            w->out.resize((size_t) T);
            for (int t = 0; t < T; ++t) w->out[(size_t) t] = ((volatile int32_t*) m->h_out_)[t];
        }
    };
    piping_ = true;
    {
        std::vector<std::thread> others;
        for (size_t s = 1; s < S; ++s)
            if (pipe_[s] != nullptr) others.emplace_back(run, s);
        run(0);
        for (auto& t : others) t.join();
    }
    piping_ = false;
    for (size_t s = 0; s < S; ++s)
        if (failed[s]) {
            err = errs[s];
            pipe_.assign(S, nullptr);
            return false;
        }
    done = pipe_[S - 1];
    pipe_[S - 1] = nullptr;
    for (PlainModel* m : st) {   // the live session's drafting starts again at its next request, as forward_slots'
        m->cur_ = -1;
        m->drafts_.clear();
        m->draft_dists_.clear();
        m->mtp_h_set_ = false;
    }
    return true;
}

uint64_t PlainModel::slots_key(const int* slot, int T) {
    uint64_t set = 0;
    for (int t = 0; t < T; ++t) {
        set |= uint64_t{1} << slot[t];
        if (t > 0 && slot[t] == slot[t - 1]) set |= uint64_t{1} << (32 + slot[t]);
    }
    return set;
}

bool PlainModel::batch_drafts() const {
    const PlainModel& t = tail();
    if (!opt_.batch_mtp || !t.has_mtp_ || t.n_mtp_ < 1 || t.glm_ || batch_slot_count() < 1) return false;
    if (!root_->bslot_snaps_) return false;
    for (const auto& st : root_->next_)
        if (!st->bslot_snaps_) return false;
    return true;
}

bool PlainModel::slot_rollback(int b, std::string& err) {
    if (b < 0 || b >= batch_slot_count()) { err = "plain model: no such batch slot"; return false; }
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        const SlotSession& ss = st->bslots_[(size_t) b];
        for (size_t g = 0; g < ss.gdn_snap.size(); ++g)
            if (ss.gdn_state[g] != nullptr &&
                (!strata::gpu::copy_async(ss.gdn_state[g], ss.gdn_snap[g], st->state_bytes_, st->cs_) ||
                 !strata::gpu::copy_async(ss.gdn_conv[g], ss.conv_snap[g], st->conv_bytes_, st->cs_))) {
                err = std::string("plain model: restoring a slot's recurrent states: ") + strata::gpu::last_error();
                return false;
            }
    }
    return true;
}

bool PlainModel::mtp_slots(const int* slot, const int* rows, const int32_t* tokens, const int64_t* pos,
                           const k::SamplerParams* sp, int T, int32_t* drafts, std::string& err) {
    if (!next_.empty()) {   // the MTP layer is the last stage's, as the trunk rows it reads
        const OnDevice on(tail().dev_);
        return tail().mtp_slots(slot, rows, tokens, pos, sp, T, drafts, err);
    }
    if (T < 1 || T > opt_.max_t || !batch_drafts()) { err = "plain model: the slots' drafts are out of range"; return false; }
    const int64_t N = spec_.n_embd;
    for (int i = 0; i < T; ++i)   // each row's trunk row, normed, from the batch window just run
        if (rows[i] < 0 || rows[i] >= opt_.max_t ||
            !strata::gpu::copy_async(mtp_h_ + (size_t) i * (size_t) N, hn_ + (size_t) rows[i] * (size_t) N,
                                     (size_t) N * 4, cs_)) {
            err = std::string("plain model: the MTP layer's input: ") + strata::gpu::last_error();
            return false;
        }
    const uint64_t key = slots_key(slot, T) | (uint64_t{1} << 63);   // (a key apart from a pattern of two rows a slot)
    row_slot_.assign(slot, slot + T);
    qsa_use_tw_ = sparse_qsa_ && twindex_ && twindex_->ready();
    struct Clear {
        std::vector<int>& v;
        bool& tw;
        ~Clear() {
            v.clear();
            tw = false;
        }
    } clear{row_slot_, qsa_use_tw_};
    const bool eager = step_form_.form() == 1;
    if ((!eager && !capture(T, true, mbexec_[key], mbsegs_[key], err)) || !stage(tokens, T, 0, err, true, pos))
        return false;
    const int64_t ml = n_moe_ - 1;
    if (!(eager ? run_window(T, true, err) : launch_serve(mbexec_[key], mbsegs_[key], 1, &ml, T, err))) return false;
    // each slot's draft from its last row's logits (record_mtp_slots: row j of logits_ is the j-th slot's)
    int j = 0;
    for (int i = 0; i < T; ++i) {
        if (i + 1 < T && slot[i + 1] == slot[i]) continue;
        k::SamplerParams p;
        p.greedy = true;
        p.temperature = 0.0f;
        if (opt_.coupled_draft && !sp[j].greedy) {   // as mtp_run's: the window row at this position checks it
            p = sp[j];
            p.counter = (uint64_t) pos[i];
            p.logit_bias = nullptr;
            p.allowed = nullptr;
        }
        k::sample_tokens(logits_ + (size_t) j * (size_t) n_vocab_, 1, (int) n_vocab_, nullptr, 0, p, m_out_ + j, cs_);
        ++j;
    }
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain model: the slots' drafts: ") + strata::gpu::last_error();
        return false;
    }
    if (disp_.failed) {
        err = std::string("plain model: the CPU experts: ") + (disp_.fail ? disp_.fail : "failed");
        return false;
    }
    for (int i = 0; i < j; ++i) drafts[i] = ((volatile int32_t*) h_out_)[i];
    mtp_h_set_ = false;
    return true;
}

// A batch window is recorded once for each set of slots in it (their state's pointers are in the graph), the rows'
// tokens and positions staged as a window's
bool PlainModel::stage_slots(const int32_t* tokens, const int* slot, const int64_t* pos, const k::SamplerParams* sp,
                             int T, const float* hand_in, std::string& err) {
    const uint64_t set = slots_key(slot, T);
    row_slot_.assign(slot, slot + T);
    qsa_use_tw_ = sparse_qsa_ && twindex_ && twindex_->ready();
    struct Clear {
        std::vector<int>& v;
        bool& tw;
        ~Clear() {
            v.clear();
            tw = false;
        }
    } clear{row_slot_, qsa_use_tw_};
    const bool eager = step_form_.form() == 1;
    if ((!eager && !capture(T, false, bexec_[set], bsegs_[set], err)) || !settle_window(err) ||
        !stage(tokens, T, 0, err, first(), pos))
        return false;
    if (hand_in != nullptr) std::memcpy(h_in_, hand_in, (size_t) T * (size_t) hand_w_ * 4);
    pcie_probe_before();
    const double pool0 = disp_.ms_plan + disp_.ms_actq + disp_.ms_jobs + disp_.ms_run;
    const auto t0 = std::chrono::steady_clock::now();
    if (!(eager ? run_window(T, false, err)
                : launch_serve(bexec_[set], bsegs_[set], moe_trunk_, moe_local_.data(), T, err)))
        return false;
    if (last()) {
        // Each row with its request's sampling, its draw counted from its position; a penalised slot's row with its
        // reply tail and this window's tokens of it (`slot_penalty_rows`: what a solo request's row holds), and a
        // slot's own logit bias (set_slot_logit_bias).  A plain greedy row without them keeps the window's pick.
        const auto penalised = [](const k::SamplerParams& p) {
            return p.penalty_last_n > 0 &&
                   (p.penalty_repeat != 1.0f || p.penalty_freq != 0.0f || p.penalty_present != 0.0f);
        };
        int h = 0;
        for (int t = 0; t < T; ++t)
            if (penalised(sp[t])) h = std::max(h, std::min(sp[t].penalty_last_n, k::kPenaltyWindowCap));
        std::vector<int32_t> hrows;
        if (h > 0) {
            std::vector<const int32_t*> tails((size_t) batch_slot_count(), nullptr);
            std::vector<int64_t> n_tails((size_t) batch_slot_count(), 0);
            for (int b = 0; b < batch_slot_count() && b < (int) slot_tail_.size(); ++b) {
                tails[(size_t) b] = slot_tail_[(size_t) b].data();
                n_tails[(size_t) b] = (int64_t) slot_tail_[(size_t) b].size();
            }
            hrows.assign((size_t) T * (size_t) h, -1);
            k::slot_penalty_rows(slot, tokens, T, tails.data(), n_tails.data(), h, hrows.data());
            const size_t need = (size_t) T * (size_t) h;
            if (slot_hist_cap_ < need) {   // its own buffer: the solo window's history keeps its own
                int32_t* d = nullptr;
                if (!strata::gpu::alloc_device(&d, need * 4)) {
                    err = std::string("plain model: the slots' penalty history: ") + strata::gpu::last_error();
                    return false;
                }
                allocs_.push_back(d);
                slot_hist_dev_ = d;
                slot_hist_cap_ = need;
            }
            if (!strata::gpu::copy(slot_hist_dev_, hrows.data(), need * 4)) {
                err = std::string("plain model: the slots' penalty history: ") + strata::gpu::last_error();
                return false;
            }
        }
        std::vector<k::SamplerParams> params(sp, sp + T);
        for (int t = 0; t < T; ++t) {
            auto& p = params[(size_t) t];
            p.counter = (uint64_t) pos[t];
            const int b = slot[t];
            const bool pen = h > 0 && penalised(p);
            const bool bias = b >= 0 && b < (int) slot_bias_on_.size() && slot_bias_on_[(size_t) b] != 0;
            if (bias) p.logit_bias = slot_bias_dev_[(size_t) b];
            if (!pen) p.penalty_last_n = 0;
        }
        if (slot_params_cap_ < (size_t) T) {
            k::SamplerParams* d = nullptr;
            if (!strata::gpu::alloc_device(&d, (size_t) T * sizeof(params[0]))) {
                err = std::string("plain model: the slots' sampler parameters: ") + strata::gpu::last_error();
                return false;
            }
            allocs_.push_back(d);
            slot_params_dev_ = d;
            slot_params_cap_ = (size_t) T;
        }
        if (!strata::gpu::copy(slot_params_dev_, params.data(), (size_t) T * sizeof(params[0]))) {
            err = std::string("plain model: the slots' sampler parameters: ") + strata::gpu::last_error();
            return false;
        }
        k::sample_token_rows(logits_, T, (int) n_vocab_, h ? slot_hist_dev_ : nullptr, h, slot_params_dev_, m_out_, cs_);
    }
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain model: the batch window: ") + strata::gpu::last_error();
        return false;
    }
    const double win_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pcie_probe_after(win_ms, T);
    if (disp_.failed) {
        err = std::string("plain model: the CPU experts: ") + (disp_.fail ? disp_.fail : "failed");
        return false;
    }
    pool_ms_ += disp_.ms_plan + disp_.ms_actq + disp_.ms_jobs + disp_.ms_run - pool0;
    win_ms_ += win_ms;
    ++windows_;
    batch_rows_ += T;
    return after_rows(T, batch_rows_ - T, err);   // the adaptive rounds by the batch rows read
}

bool PlainModel::after_rows(int rows, int64_t pos0, std::string& err) {
    if (root_->frozen_) return true;   // the start's measurement (set_frozen)
    tokens_since_adapt_ += rows;
    if (disp_.usage.empty()) return true;
    add_route_rows(disp_.usage, disp_.route_rec, trunk_layers_, spec_.n_expert, opt_.max_t, moe_k(), rows);
    // --batch-groups: the routing is counted, and no round starts beside the other stages' windows (as
    // Qwen3.8-Flash-Next's pipelined groups); the tier moves again once the slots are back to the serial windows
    if (root_->piping_) return true;
    if (this == root_ && adapt_auto_) adapt_rows_ += rows;
    if (this == root_ && adapt_auto_ && adapt_rows_ >= kAdaptDecideAt) {   // the whole chain's windows
        adapt_auto_ = false;
        double pool = 0, win = 0;
        int64_t cpu_misses = 0, pcie_misses = 0;
        for (PlainModel* st : chain()) {
            pool += st->pool_ms_;
            win += st->win_ms_;
            cpu_misses += st->disp_.multi_misses;
            pcie_misses += st->disp_.pcie_experts;
        }
        // the experts the GPU does not hold are read from the files, some or all (no RAM copy, or one that does not
        // hold them all): a swap's blob is a file read too, and the period stays.  llm-jp-4.1 Q4_K_M at 20 GB of RAM
        // and 8 GB of VRAM on the B70 (2026-10-26, the pool's share 0.81): every 16 tokens 23.8 tok/s, every 4 20.1.
        int64_t pairs = 0, on_gpu = 0;
        for (PlainModel* st : chain()) {
            pairs += (int64_t) st->res_.size();
            on_gpu += (int64_t) std::count_if(st->res_.begin(), st->res_.end(), [](int32_t r) { return r >= 0; });
        }
        const bool from_files = !in_ram_ && (complement_ == nullptr || !complement_->complement_ready() ||
                                             complement_->resident_count() < pairs - on_gpu);
        // llm-jp-4.1 (qwen3moe) keeps every 16 tokens: after its 16K prompt on the B70 (8 GiB, the profile, 3 runs
        // each, 2026-10-26) every 4 tokens decoded 31.7 / 31.9 / 40.7 tok/s against 42.5 / 42.7 / 42.5 at 16 (the
        // engine before these rounds: 43.3 / 43.2 / 42.9); the counts the prompt seeded decay away 4 times as fast
        // a token, and scaling the decay to the period gave 36.3-37.9
        const double share = adapt_miss_share(win > 0.0 ? pool / win : 0.0, cpu_misses, pcie_misses);
        if (spec_.arch == ModelArch::Qwen3Moe)
            std::fprintf(stderr, "xestrata plain: adaptive tier every %lld tokens: the CPU pool took %.0f%% of the verify "
                                 "windows, and this model keeps the period (--adapt-every sets it)\n",
                         (long long) adapt_period_, 100.0 * share);
        else
            set_adapt_period(auto_adapt_period(share, adapt_period_, from_files, "xestrata plain"));
    }
    // a round at fixed positions of the text (window-invariant swaps, #152), a layer split's stages in turn
    // (adapt_phase_), so that one's copies land before the next's
    const int64_t period = root_->adapt_period_;
    const bool do_adapt = period > 0 && (pos0 + rows + adapt_phase_) / period != (pos0 + adapt_phase_) / period;
    if (do_adapt && !adapt(err)) return false;
    if (!do_adapt && complement_ != nullptr && complement_->complement_ready() && borrow_first_ < 0 &&
        !disp_.usage.empty() && n_moe_ > 0) {
        complement_->stage_cold_backups(disp_.usage.data(), res_.data(), n_moe_, spec_.n_expert, 6,
                                        [this](int32_t) { return FileExpertSource::ColdHome{&cache_, dev_}; });
    }
    ram_adapt();
    return true;
}

void PlainModel::set_adapt_period(int64_t period) {
    adapt_period_ = period;
    for (size_t i = 0; i < next_.size(); ++i)
        next_[i]->adapt_phase_ = (int64_t) (i + 1) * std::max<int64_t>(period, 1) / (int64_t) (next_.size() + 1);
}

// STRATA_RAM_ADAPT, as generate.cpp: the RAM copy is chosen once, at load, so an expert it does not hold is read from
// the file every time the conversation routes to it.  With this, between windows and while no adaptive round's copies
// are in flight (they read the RAM copy), experts the windows keep routing to (decayed count 2 or more) take the places
// of experts of their layer that are not routed to (below 0.5), up to 4 pairs per layer, the largest difference first;
// out of a stage buffer when the incoming one is still there, else up to n of them with one blob read each, on this
// thread (ram_adapt_round).  One GPU only: a layer split's stages share the copy.
void PlainModel::ram_adapt() {
    static const int n = [] {
        const char* e = strata::env_get("RAM_ADAPT");
        return e != nullptr ? std::max(0, (int) std::strtol(e, nullptr, 10)) : 0;
    }();
    if (n <= 0 || complement_ == nullptr || !complement_->complement_ready() || disp_.usage.empty() ||
        !next_.empty() || root_ != this || !pending_.empty() || windows_ < 2)
        return;
    if (ram_adapt2_.on)
        ram_adapt2_round(ram_adapt2_, disp_.usage.data(), res_.data(), n_moe_, spec_.n_expert, *complement_, n);
    else
        ram_adapt_round(disp_.usage.data(), res_.data(), n_moe_, spec_.n_expert, *complement_, n);
}

int PlainModel::idle_arena_swap(const std::function<bool()>& should_yield) {
    if (dense_ || !next_.empty() || complement_ == nullptr || !complement_->complement_ready() ||
        disp_.usage.empty() || res_.empty() || !pending_.empty()) {
        return 0;
    }
    return conv_arena_.run_idle_gap(disp_.usage.data(), res_.data(), n_moe_, spec_.n_expert, *complement_,
                                    should_yield);
}

// The decode's PCIe share, measured: whether the GPU reading a share of the missed experts over PCIe beats the CPU
// computing them all depends on more than the start's times (pcie_split_m): with llm-jp-4.1 Q4_K_M's 4.6 MB experts at
// 6 GB on the B70 decode went 35.8 -> 32.9 tok/s with it, with GLM-5.3-Flash UD-IQ3_XXS's 8.5 MB ones 9.16 -> 9.46
// (2026-10-19).  So the first windows take it on and off in blocks of kBlock, kRounds times each, and the faster time a
// token stays.
namespace {
constexpr int kPcieBlock = 8, kPcieRounds = 3;
}

void PlainModel::set_pcie_frac(double f) {
    if (ernie_) { ernie_set_pcie_frac(f); return; }
    for (PlainModel* st : chain()) {
        if (f >= 0.0) {
            if (!st->pcie_req_) {   // (the decode's first windows' choice waits for the next request)
                st->pcie_split_own_ = st->disp_.pcie_split;
                st->pcie_num_own_ = st->disp_.pcie_num;
                st->pcie_probe_own_ = st->pcie_probe_;
                st->pcie_probe_ = -1;
                st->pcie_req_ = true;
            }
            st->disp_.pcie_split = nullptr;
            st->disp_.pcie_num = (int) std::lround(std::clamp(f, 0.0, 1.0) * 256.0);
        } else if (st->pcie_req_) {
            st->disp_.pcie_split = st->pcie_split_own_;
            st->disp_.pcie_num = st->pcie_num_own_;
            st->pcie_probe_ = st->pcie_probe_own_;
            st->pcie_req_ = false;
        }
    }
}

void PlainModel::pcie_probe_before() {
    if (pcie_probe_ < 0) return;
    disp_.pcie_num = (pcie_probe_ / kPcieBlock) % 2 == 0 ? 256 : 0;
}

void PlainModel::pcie_probe_after(double ms, int T) {
    if (pcie_probe_ < 0) return;
    const int on = (pcie_probe_ / kPcieBlock) % 2 == 0 ? 1 : 0;
    pcie_probe_ms_[on] += ms;
    pcie_probe_tok_[on] += T;
    if (++pcie_probe_ < 2 * kPcieBlock * kPcieRounds) return;
    const double a = pcie_probe_ms_[1] / (double) std::max<int64_t>(pcie_probe_tok_[1], 1);
    const double b = pcie_probe_ms_[0] / (double) std::max<int64_t>(pcie_probe_tok_[0], 1);
    disp_.pcie_num = a <= b ? 256 : 0;
    pcie_probe_ = -1;
    pcie_auto_.record_decode_pcie(a <= b);
    pcie_auto_.flush();
    std::fprintf(stderr, "xestrata plain: the decode's PCIe share: %.2f ms a token with it, %.2f without: %s\n", a, b,
                 a <= b ? "on" : "off");
}

bool PlainModel::mtp_run(int T, const int32_t* tokens, int64_t pos, int32_t* draft, std::string& err) {
    if (T < 1 || (size_t) T >= mexec_.size() || (size_t) T >= msegs_.size() || (size_t) T >= mrexec_.size()) {
        err = "plain model: MTP window graph slots are not initialized for T=" + std::to_string(T);
        return false;
    }
    if (!stage(tokens, T, pos, err, true, nullptr, true)) return false;   // the swaps: settle_window
    const int64_t rings = mtp_dense_ ? 0 : 1;
    const int64_t ml = mtp_dense_ ? 0 : n_moe_ - 1;
    const int moe_t = mtp_tail_only_ok(T) ? 1 : T;
    const bool eager = step_form_.form() == 1;
    const bool res = !eager && !mtp_dense_ && res_window(1, &ml, err);
    if (!err.empty() || (!res && !record(T, true, err))) return false;
    if (!(eager ? run_window(T, true, err)
                : res ? launch_res(T, true, mrexec_[(size_t) T], 1, &ml, err, moe_t)
                      : launch_serve(mexec_[(size_t) T], msegs_[(size_t) T], rings, &ml, moe_t, err)))
        return false;
    // the drafts are greedy; --coupled-draft samples them as the window will (row t at position p + t draws with
    // counter p + t): under an active grammar, neural drafters stay greedy so target verify rows apply exact
    // per-row grammar masks with serial RNG parity.
    k::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    const bool coupled = !phase_grammar_ && opt_.coupled_draft && !sampler_.greedy && sampler_.temperature > 0.0f;
    const bool trav_draft = coupled && strata::core::draft_verify_traversal_active();
    if (coupled) {
        sp = sampler_;
        sp.counter = (uint64_t) (pos + T - 1);
        sp.logit_bias = nullptr;
        sp.allowed = nullptr;
    }
    const bool use_shortlist = shortlist_ != nullptr && shortlist_->active();
    const bool use_sub = has_draft_subset();
    const float fallback_p = use_shortlist && !coupled ? DraftShortlist::fallback_prob_threshold() : 0.0f;
    const int nv = (int) (use_shortlist ? shortlist_->count() : (use_sub ? n_dvocab_ : n_vocab_));
    if (trav_draft) {
        if (!ensure_cand_buf(err)) return false;
        k::sample_candidates(logits_, 1, nv, nullptr, 0, sp, m_cand_, nullptr, cs_);
        if (!strata::gpu::stream_sync(cs_)) {
            err = std::string("plain model: the MTP layer: ") + strata::gpu::last_error();
            return false;
        }
        res_count();
        if (disp_.failed) {
            err = std::string("plain model: the CPU experts: ") + (disp_.fail ? disp_.fail : "failed");
            return false;
        }
        const int cnt = std::clamp((int) h_cand_[0].count, 0, k::SampleCandidates::kMaxCand);
        int32_t mapped_ids[k::SampleCandidates::kMaxCand] = {};
        for (int i = 0; i < cnt; ++i) {
            int32_t id = h_cand_[0].ids[i];
            if (use_shortlist) id = shortlist_->map_id(id);
            else if (use_sub) id = (id >= 0 && id < n_dvocab_) ? dvocab_[(size_t) id] : -1;
            mapped_ids[i] = id;
        }
        strata::spec::DraftDist dist;
        float prob = 1.0f;
        const int round = (int) drafts_.size() + 1;
        const uint64_t verify_pos = (uint64_t) (pos + T - 1);
        const uint64_t base_pos = (uint64_t) cur_pos_;
        if (strata::spec::draft_dist_sample_chain(mapped_ids, h_cand_[0].val, cnt, n_vocab_, sampler_.seed, base_pos,
                                                  verify_pos, round, &dist, &prob)) {
            *draft = dist.x;
            if (mtp_kv_snap_enabled()) prob = (float) *std::max_element(dist.q, dist.q + dist.count);
        } else {
            dist.status = -1;
            *draft = cnt > 0 && mapped_ids[0] >= 0 ? mapped_ids[0] : 0;
        }
        draft_dists_.push_back(dist);
        if (h_prob_ != nullptr) dprob_.push_back(prob);
        return true;
    }
    k::sample_tokens(logits_, 1, nv, nullptr, 0, sp, m_out_, cs_);
    // the draft's probability, for the window rule, --pipeline-windows 2's estimate, and shortlist exact fallback
    const bool probs = opt_.spec_window != "all" || pipelined_spec() || fallback_p > 0.0f;
    if (probs) k::row_top_prob(logits_, 1, nv, m_out_, m_prob_, cs_);
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain model: the MTP layer: ") + strata::gpu::last_error();
        return false;
    }
    res_count();
    if (disp_.failed) {
        err = std::string("plain model: the CPU experts: ") + (disp_.fail ? disp_.fail : "failed");
        return false;
    }
    int32_t pick = ((volatile int32_t*) h_out_)[0];
    float prob = (probs && h_prob_ != nullptr) ? ((volatile float*) h_prob_)[0] : 1.0f;
    if (use_shortlist) {
        if (fallback_p > 0.0f && prob < fallback_p) {
            // Low-confidence shortlist prediction: project exact full head on hn_ and promote exact token.
            draft_logits_exact(cs_);
            const int full_nv = (int) (use_sub ? n_dvocab_ : n_vocab_);
            k::sample_tokens(logits_, 1, full_nv, nullptr, 0, sp, m_out_, cs_);
            if (opt_.spec_window != "all" || pipelined_spec())
                k::row_top_prob(logits_, 1, full_nv, m_out_, m_prob_, cs_);
            if (!strata::gpu::stream_sync(cs_)) {
                err = std::string("plain model: the MTP layer exact fallback: ") + strata::gpu::last_error();
                return false;
            }
            pick = ((volatile int32_t*) h_out_)[0];
            if (use_sub) pick = pick >= 0 && pick < n_dvocab_ ? dvocab_[(size_t) pick] : -1;
            if ((opt_.spec_window != "all" || pipelined_spec()) && h_prob_ != nullptr)
                prob = ((volatile float*) h_prob_)[0];
            if (pick >= 0 && pick < n_vocab_) observe_draft_shortlist(&pick, 1);
        } else {
            pick = shortlist_->map_id(pick);
        }
    } else if (use_sub) {
        pick = pick >= 0 && pick < n_dvocab_ ? dvocab_[(size_t) pick] : -1;
    }
    *draft = pick;
    if (h_prob_ != nullptr) dprob_.push_back(prob);
    return true;
}

bool PlainModel::draft_more(int n) const {
    if (n < 1 || n > (int) dprob_.size()) return true;
    if (req_spec_min_p_ >= 0.0) return dprob_[(size_t) n - 1] >= (float) req_spec_min_p_;   // the request's floor
    if (opt_.spec_window == "auto") return policy_.mtp_extend(dprob_.data(), n, n_mtp_ + 1);
    if (opt_.spec_window == "min-p") return dprob_[(size_t) n - 1] >= (float) opt_.spec_min_p;
    return true;
}

bool PlainModel::mtp_chain(int want, int64_t pos, std::string& err, bool all) {
    // each step reads the draft before it at the next position, and the previous step's normed row (mtp_h_)
    while ((int) drafts_.size() < want && (all || draft_more((int) drafts_.size()))) {
        int32_t d = -1;
        const int64_t p = pos + (int64_t) drafts_.size() - 1;
        if (p >= opt_.max_cells) return true;
        if (!mtp_run(1, &drafts_.back(), p, &d, err)) return false;
        drafts_.push_back(d);
    }
    return true;
}

bool PlainModel::spec_start(int32_t first, int64_t pos, std::string& err, bool no_mtp) {
    if (ernie_) return ernie_spec_start(first, pos, err, no_mtp);
    if (loop_) return loop_spec_start(first, pos, err, no_mtp);
    if (!next_.empty()) {   // the MTP layer is the last stage's
        const OnDevice on(tail().dev_);
        return tail().spec_start(first, pos, err, no_mtp);
    }
    if (!spec_end(err)) return false;
    drafts_.clear();
    dprob_.clear();
    draft_dists_.clear();
    ext_draft_dists_.clear();
    cur_ = first;
    cur_pos_ = pos;
    if (!has_mtp_ || n_mtp_ < 1 || no_mtp) return true;
    // the trunk's row before `first`: prompt() leaves it in mtp_h_, a window in hn_
    if (!mtp_h_set_ &&
        !strata::gpu::copy(mtp_h_, hn_ + (size_t) (last_T_ - 1) * (size_t) spec_.n_embd, (size_t) spec_.n_embd * 4)) {
        err = "plain model: the MTP layer's input";
        return false;
    }
    if (pos >= opt_.max_cells) return true;
    observe_draft_shortlist(&first, 1);
    int32_t d = -1;
    if (!mtp_run(1, &first, pos, &d, err)) return false;
    drafts_.push_back(d);
    // --pipeline-windows 2: the chain reads on past a window's drafts to the next window's guess
    return pipelined_spec() ? pl_chain(pos + 1, err) : mtp_chain(n_mtp_, pos + 1, err);
}

bool PlainModel::write_window_hash(int64_t index, int64_t pos, int T, const int32_t* argmax, std::string& err) {
    if (opt_.window_hashes.empty()) return true;
    if (hash_file_ == nullptr) {
        hash_file_ = std::fopen(opt_.window_hashes.c_str(), "w");
        if (hash_file_ == nullptr) {
            err = "plain model: --window-hashes: cannot write " + opt_.window_hashes;
            return false;
        }
    }
    PlainModel& t = tail();
    const OnDevice on(t.dev_);   // the window's final normed rows (the head's input), after forward's stream sync
    const size_t n_floats = (size_t) T * (size_t) spec_.n_embd;
    std::vector<float> rows(n_floats);
    if (!strata::gpu::copy(rows.data(), t.hn_, n_floats * sizeof(float))) {
        err = std::string("plain model: --window-hashes: ") + strata::gpu::last_error();
        return false;
    }
    const uint64_t h = strata::spec::window_hash_fnv1a(rows.data(), n_floats * sizeof(float));
    strata::spec::window_hash_line(hash_file_, index, pos, T, h, argmax, T);
    return true;
}

void PlainModel::set_ext_draft_dists(const strata::spec::DraftDist* dists, int n) {
    if (!next_.empty()) {
        tail().set_ext_draft_dists(dists, n);
        return;
    }
    if (dists != nullptr && n > 0) {
        const int take = std::min(n, (int) k::kVerifyMaxT);
        ext_draft_dists_.assign(dists, dists + take);
    } else {
        ext_draft_dists_.clear();
    }
}

bool PlainModel::spec_step(const std::vector<int32_t>& stop, int64_t limit, int32_t* emitted, int& n_emit, float* logits,
                           std::string& err, const int32_t* follow, const int32_t* ext, int n_ext, int match,
                           bool ext_only) {
    if (ernie_) return ernie_spec_step(stop, limit, emitted, n_emit, logits, err, follow, ext, n_ext, ext_only);
    if (loop_) return loop_spec_step(stop, limit, emitted, n_emit, logits, err, follow, ext, n_ext, match, ext_only);
    if (!next_.empty()) {   // the drafts are the last stage's; its window goes through every stage (root_->forward)
        const OnDevice on(tail().dev_);
        return tail().spec_step(stop, limit, emitted, n_emit, logits, err, follow, ext, n_ext, match, ext_only);
    }
    struct ExtDistGuard {
        std::vector<strata::spec::DraftDist>& v;
        ~ExtDistGuard() { v.clear(); }
    } ext_dist_guard{ext_draft_dists_};
    if (pipelined_spec()) {   // --pipeline-windows 2: a window's MTP drafts alone pipeline; else a pending guess goes
        if (!phase_sampling_.active() && ext == nullptr && follow == nullptr && logits == nullptr && !ext_only)   // (no window masks: none left from before)
            return (!window_masks_ || set_allowed_rows(nullptr, 0, err)) &&
                   spec_step_pl(stop, limit, emitted, n_emit, err);
        if (!spec_end(err)) return false;
    }
    n_emit = 0;
    if (cur_ < 0) { err = "plain model: spec_step before spec_start"; return false; }
    // the window: the pending token and the drafts that fit the context and the limit
    int nd = ext_only ? 0 : (int) std::min<int64_t>({(int64_t) drafts_.size(), limit - 1, opt_.max_cells - cur_pos_ - 1});
    nd = std::max(nd, 0);
    // the window rule (--spec-window) over the drafts' probabilities
    float probs[strata::spec::DraftPolicy::kMaxT + 1] = {};
    for (int j = 0; j < nd && j < (int) dprob_.size() && j < strata::spec::DraftPolicy::kMaxT; ++j) probs[j] = dprob_[(size_t) j];
    policy_.set_context(cur_pos_);   // STRATA_SPEC_COST: the round costs of this context length
    if (ext_only) {
    } else if (opt_.spec_window == "auto") {
        nd = std::min(nd, policy_.mtp_window(probs, n_mtp_ + 1) - 1);
    } else if (opt_.spec_window == "min-p") {
        int keep = 0;
        while (keep < nd && probs[keep] >= (float) opt_.spec_min_p) ++keep;
        nd = keep;
    }
    int32_t win[k::kVerifyMaxT];
    int32_t out[k::kVerifyMaxT];
    win[0] = cur_;
    for (int i = 0; i < nd; ++i) win[i + 1] = drafts_[(size_t) i];
    // --suffix-draft / --lookup-chain: the lookup's drafts where they are more and agree with the MTP's first
    const int cap = (int) std::min<int64_t>({(int64_t) n_ext, (int64_t) window_drafts(), limit - 1,
                                             opt_.max_cells - cur_pos_ - 1, (int64_t) k::kVerifyMaxT - 1});
    bool from_ext = ext != nullptr && cap > nd && (nd == 0 || drafts_.empty() || ext[0] == drafts_[0]);
    if (ext_only) {   // an outside drafter's window (its own rule chose its length)
        nd = std::max(0, cap);
        for (int i = 0; i < nd; ++i) win[i + 1] = ext[i];
        from_ext = false;
    } else if (from_ext) {
        if (opt_.ngram_chain > 0 && match > 0) {
            // Explicit --ngram-chain extension directly appends matched n-gram tokens onto MTP proposals.
            nd = cap;
            for (int i = 0; i < nd; ++i) win[i + 1] = ext[i];
        } else {
            const strata::spec::DraftPolicy::Pick pk = policy_.choose(nd + 1, cap, match);
            from_ext = pk.lookup && pk.t - 1 > nd;
            if (from_ext) {
                nd = std::min(cap, pk.t - 1);
                for (int i = 0; i < nd; ++i) win[i + 1] = ext[i];
            }
        }
    }
    if (mtp_kv_snap_enabled() && !ext_only) nd = strata::spec::verify_stop_cutoff(win, nd + 1, stop) - 1;
    int T = nd + 1;
    const auto pcut = strata::program::cut_window_at_phase(phase_sampling_, cur_phase_, win, T);
    if (pcut.T < T) {
        T = pcut.T;
        nd = T - 1;
    }
    if (pcut.split_bonus) {
        const auto bsp = strata::program::resolve_phase_sampling(base_sampler_, phase_sampling_, pcut.bonus_phase,
                                                                 phase_grammar_, phase_hist_n_);
        if (!strata::program::same_phase_sampling(sampler_, bsp)) root_->set_bonus_sampler(&bsp);
        else root_->set_bonus_sampler(nullptr);
    } else {
        root_->set_bonus_sampler(nullptr);
    }
    if (window_masks_ && !window_masks_(win, T, err)) {
        root_->set_bonus_sampler(nullptr);
        return false;
    }
    const strata::spec::DraftDist* active_dists = nullptr;
    int active_dists_n = 0;
    if (ext_only) {
        if (!ext_draft_dists_.empty()) {
            active_dists = ext_draft_dists_.data();
            active_dists_n = (int) ext_draft_dists_.size();
        }
    } else if (!from_ext && !draft_dists_.empty()) {
        active_dists = draft_dists_.data();
        active_dists_n = (int) draft_dists_.size();
    }
    const bool sampled = !sampler_.greedy && sampler_.temperature > 0.0f;
    int valid_trav_nd = 0;
    if (sampled && !phase_grammar_ && opt_.coupled_draft && strata::core::draft_verify_traversal_active() &&
        follow == nullptr && nd > 0 && active_dists != nullptr && active_dists_n > 0) {
        const int cap_d = std::min(nd, active_dists_n);
        while (valid_trav_nd < cap_d &&
               strata::spec::draft_dist_binds(active_dists[valid_trav_nd], sampler_.seed,
                                              (uint64_t) (cur_pos_ + valid_trav_nd), win[valid_trav_nd + 1],
                                              n_vocab_)) {
            ++valid_trav_nd;
        }
        if (valid_trav_nd > 0 && !ensure_cand_buf(err)) return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    {
        struct CandGuard {
            bool& flag;
            PlainModel* r;
            ~CandGuard() {
                flag = false;
                if (r != nullptr) r->set_bonus_sampler(nullptr);
            }
        } guard{capture_cands_, root_};
        capture_cands_ = (valid_trav_nd > 0);
        if (!root_->forward(win, T, cur_pos_, out, logits, err, true)) return false;
    }
    if (valid_trav_nd > 0 && h_cand_ != nullptr) {
        strata::spec::TargetRowView rows[k::kVerifyMaxT];
        for (int t = 0; t < T; ++t) {
            rows[t].ids = h_cand_[t].ids;
            rows[t].val = h_cand_[t].val;
            rows[t].n = h_cand_[t].count;
        }
        (void) strata::spec::trav_verify_chain(win, T, active_dists, valid_trav_nd, rows, n_vocab_,
                                               sampler_.seed, (uint64_t) cur_pos_, out);
    }
    const auto t1 = std::chrono::steady_clock::now();
    spec_ms_check_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    // --window-hashes: the window's own picks (before --spec-follow stands in for them), as generate.cpp writes them
    if (!write_window_hash(spec_windows_, cur_pos_, T, out, err)) return false;
    if (follow != nullptr)   // --spec-follow: the continuation in place of the window's picks
        for (int j = 0; j < T; ++j) out[j] = follow[j];
    // accepted: the drafts the window's own picks agree with, up to the first stop token among the emitted
    int n = 0;
    while (n < nd && out[n] == win[n + 1]) ++n;
    for (int j = 0; j < n; ++j)
        if (std::find(stop.begin(), stop.end(), out[j]) != stop.end()) { n = j; break; }
    ++spec_windows_;
    spec_drafted_ += nd;
    spec_accepted_ += n;
    for (PlainModel* st : root_->chain()) {   // the rows the window keeps: the accepted drafts and the token after them
        const OnDevice on(st->dev_);
        if (!st->after_rows(n + 1, cur_pos_, err)) return false;
    }
    if (opt_.spec_window == "auto" && !from_ext && !ext_only) policy_.observe_mtp_drafts(probs, T, n);
    for (int j = 0; j <= n; ++j) emitted[j] = out[j];
    n_emit = n + 1;
    root_->advance_phase(emitted, n_emit);
    // commit deferred GDN states to the n + 1 accepted rows; roll back snapshots where present
    if (T > 1 && !root_->commit_gdn(n + 1, T, err)) return false;
    if (n < T - 1 && !root_->rollback(n, err)) return false;
    // the MTP layer catches up over the accepted rows (row t: the window's trunk row t and the token after it), whose
    // last row drafts the token after the new pending one; then the chain
    const int64_t pos = cur_pos_;
    cur_ = out[n];
    cur_pos_ = pos + n + 1;
    drafts_.clear();
    dprob_.clear();
    draft_dists_.clear();
    ext_draft_dists_.clear();
    // the round's time (the window, the rollback, the drafts) for the window rule's costs, once the drafts are made
    // (the lookup's rounds too: the rule needs their costs and their acceptance by match length)
    auto observe = [&](int d_steps) {
        if (opt_.spec_window == "auto" || from_ext || ext != nullptr)
            policy_.observe(from_ext, T, n, from_ext ? match : 0,
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                            d_steps);
    };
    if (ext_only) return true;   // the outside drafter drafts next (from the window's taps)
    if (cur_pos_ >= opt_.max_cells || !has_mtp_ || n_mtp_ < 1) { observe(0); return true; }   // (no MTP layer)
    if (!strata::gpu::copy_async(mtp_h_, hn_, (size_t) (n + 1) * (size_t) spec_.n_embd * 4, cs_)) {
        err = std::string("plain model: the MTP layer's input: ") + strata::gpu::last_error();
        return false;
    }
    observe_draft_shortlist(out, n + 1);
    int32_t d = -1;
    if (!mtp_run(n + 1, out, pos + 1, &d, err)) return false;
    drafts_.push_back(d);
    const bool ok = mtp_chain(n_mtp_, cur_pos_ + 1, err);
    spec_ms_draft_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    observe((int) drafts_.size());
    return ok;
}

bool PlainModel::tree_verify_supported() const {
    if (ernie_ || loop_ || glm_ || !next_.empty() || cpu_ != nullptr || cpu_tail_ != nullptr ||
        opt_.kv_tcq != 0 || sparse_qsa_ || opt_.max_t < 2 || loop_ad_.active) {
        return false;
    }
    if (!kv_host_.empty()) {
        for (size_t a = 0; a < kv_host_.size(); ++a)
            if (kv_streamed(a)) return false;
    }
    if (!dense_) {
        // MoE tree verify runs eagerly on cs_ when all routed experts of local MoE layers are VRAM-resident.
        if (res_d_ == nullptr) return false;
        const int64_t E = spec_.n_expert;
        for (int64_t r = 0; r < moe_trunk_; ++r)
            for (int64_t e = 0; e < E; ++e)
                if (res_[(size_t) (moe_local_[(size_t) r] * E + e)] < 0) return false;
    }
    return true;
}

bool PlainModel::ensure_tree_bufs(std::string& err) {
    if (tree_mask_dev_ == nullptr) {
        if (!strata::gpu::alloc_device(&tree_mask_dev_, (size_t) k::kWindowMaxT * sizeof(uint32_t))) {
            err = std::string("plain model: tree mask allocation failed: ") + strata::gpu::last_error();
            return false;
        }
        allocs_.push_back(tree_mask_dev_);
    }
    if (!gdn_state_.empty()) {
        if (gdn_rec_qkv_ == nullptr && !alloc_gdn_rec(err)) return false;
        if (tree_gdn_tmp_.empty()) {
            tree_gdn_tmp_.assign((size_t) k::kWindowMaxT, nullptr);
            tree_conv_tmp_.assign((size_t) k::kWindowMaxT, nullptr);
            for (int i = 0; i < k::kWindowMaxT; ++i) {
                if (!strata::gpu::alloc_device(&tree_gdn_tmp_[(size_t) i], state_bytes_) ||
                    !strata::gpu::alloc_device(&tree_conv_tmp_[(size_t) i], conv_bytes_)) {
                    err = std::string("plain model: tree GDN scratch allocation failed: ") + strata::gpu::last_error();
                    return false;
                }
                allocs_.push_back(tree_gdn_tmp_[(size_t) i]);
                allocs_.push_back(tree_conv_tmp_[(size_t) i]);
            }
        }
    }
    return true;
}

bool PlainModel::promote_kv_cell(size_t a, int64_t src_cell, int64_t dst_cell, std::string& err) {
    if (src_cell == dst_cell) return true;
    const k::QsaShapes qs = attn_shapes();
    const int64_t ps = qs.page_size;
    const int64_t nkv = qs.n_head_kv;
    const int64_t hd = qs.head_dim;
    const int64_t src_blk = src_cell / ps, dst_blk = dst_cell / ps;
    const int64_t src_in = src_cell % ps, dst_in = dst_cell % ps;
    const int64_t src_pg = ringed(a) ? (src_blk % ring_pages_) : src_blk;
    const int64_t dst_pg = ringed(a) ? (dst_blk % ring_pages_) : dst_blk;
    auto copy_plane = [&](void* base, size_t cell_bytes) -> bool {
        if (base == nullptr) return true;
        auto* p = static_cast<uint8_t*>(base);
        for (int64_t h = 0; h < nkv; ++h) {
            const size_t src_off = (size_t) ((src_pg * nkv + h) * ps + src_in) * cell_bytes;
            const size_t dst_off = (size_t) ((dst_pg * nkv + h) * ps + dst_in) * cell_bytes;
            if (!strata::gpu::copy_async(p + dst_off, p + src_off, cell_bytes, cs_)) {
                err = std::string("plain model: promoting tree KV cell: ") + strata::gpu::last_error();
                return false;
            }
        }
        return true;
    };
    const KvPtrs kp = kv_ptrs(a, -1);
    const size_t fp16_b = (size_t) hd * 2;
    const size_t q8_b = (size_t) hd;
    const size_t sc_b = (size_t) (hd / k::KV_Q8_GROUP) * 2;
    const size_t q4_b = (size_t) k::kv_q4_bytes_per_head((int) hd);
    const size_t i4_kb =
        opt_.kv_i4r != 0 ? (size_t) k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, false) : 0;
    const size_t i4_vb =
        opt_.kv_i4r != 0 ? (size_t) k::kv_i4r_plane_bytes_per_head((int) hd, opt_.kv_i4r, true) : 0;
    return copy_plane(kp.k_pool, fp16_b) && copy_plane(kp.v_pool, fp16_b) &&
           copy_plane(kp.k_q, q8_b) && copy_plane(kp.v_q, q8_b) &&
           copy_plane(kp.k_scale, sc_b) && copy_plane(kp.v_scale, sc_b) &&
           copy_plane(kp.k_q4, q4_b) && copy_plane(kp.v_q4, q4_b) &&
           copy_plane(kp.k_i4r, i4_kb) && copy_plane(kp.v_i4r, i4_vb);
}

bool PlainModel::forward_tree(const strata::spec::SpecTree& tree, int64_t pos0, int32_t* out, std::string& err) {
    const int M = tree.n_nodes;
    if (M < 1 || M > opt_.max_t || pos0 < 0 || pos0 + M > opt_.max_cells) {
        err = "plain model: tree verify window out of range";
        return false;
    }
    const OnDevice on(dev_);
    if (!ensure_batch_scratch(M, err) || !ensure_tree_bufs(err) || !settle_window(err)) return false;
    if (!dense_ && !all_resident(moe_trunk_, moe_local_.data(), err)) {
        err = "plain model: tree verify requires resident MoE experts";
        return false;
    }
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head;
    const k::QsaShapes qs = attn_shapes();
    for (int t = 0; t < M; ++t) {
        if (tree.token[t] < 0 || tree.token[t] >= n_vocab_) {
            err = "plain model: a tree token is out of the vocabulary";
            return false;
        }
        const int64_t rope_p = pos0 + tree.depth[t];
        if (!embed(tree.token[t], rope_p, h_emb_ + (size_t) t * N, false)) {
            err = "plain model: tree embedding row could not be dequantized";
            return false;
        }
        // KV cell is stored at logical slot pos0 + t; n_kv = pos0 + t + 1 covers all ancestors (parent[t] < t).
        k::qsa_step_fill(h_step_ + (size_t) t * k::kStepCount, pos0 + t, qs);
        for (int64_t h = 0; h < NH; ++h) h_pos_[(size_t) (t * NH + h)] = (int32_t) rope_p;
        int32_t* pk = h_pos_ + (size_t) opt_.max_t * NH;
        for (int64_t h = 0; h < qs.n_head_kv; ++h) pk[(size_t) (t * qs.n_head_kv + h)] = (int32_t) rope_p;
    }
    if (!strata::gpu::copy_async(tree_mask_dev_, tree.ancestor_mask, (size_t) M * sizeof(uint32_t), cs_)) {
        err = std::string("plain model: uploading tree ancestor masks: ") + strata::gpu::last_error();
        return false;
    }
    ring_advance(pos0, M);
    tree_cur_ = &tree;
    tree_pos0_ = (int32_t) pos0;
    const bool prev_res_rec = res_rec_;
    const bool prev_short = qsa_short_;
    const bool prev_below = qsa_below_bound_;
    const bool prev_tw = qsa_use_tw_;
    const bool dense_override = sparse_qsa_ && !qsa_runtime_on_;
    const bool has_tw = sparse_qsa_ && qsa_runtime_on_ && twindex_ && twindex_->ready();
    const bool want_tw = has_tw && twindex_->should_select(pos0 + M, M, qs.idx_top_k);
    qsa_short_ = dense_override;
    qsa_use_tw_ = want_tw;
    qsa_below_bound_ = sparse_qsa_ && qsa_runtime_on_ && !want_tw && !any_qsa_kv_streamed() &&
                       k::qsa_below_exact_bound(pos0 + M, qs);
    if (!dense_) res_rec_ = true;
    struct TreeGuard {
        PlainModel& m;
        bool prev_res, prev_short, prev_below, prev_tw;
        ~TreeGuard() {
            m.tree_cur_ = nullptr;
            m.res_rec_ = prev_res;
            m.qsa_short_ = prev_short;
            m.qsa_below_bound_ = prev_below;
            m.qsa_use_tw_ = prev_tw;
        }
    } guard{*this, prev_res_rec, prev_short, prev_below, prev_tw};
    if (!run_window(M, false, err)) return false;
    pick(logits_, M, pos0, m_out_, cs_);
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain model: tree verify sync: ") + strata::gpu::last_error();
        return false;
    }
    for (int i = 0; i < M; ++i) out[i] = ((volatile int32_t*) h_out_)[i];
    last_T_ = M;
    mtp_h_set_ = false;
    return true;
}

bool PlainModel::commit_tree(const strata::spec::SpecTree::WalkResult& walk, int64_t pos0, std::string& err) {
    const OnDevice on(dev_);
    const ModelSpec& s = spec_;
    const int64_t HK = s.ssm_n_group, HV = s.ssm_dt_rank, S = s.ssm_d_state, ZV = s.ssm_d_inner;
    const int64_t C = 2 * HK * S + ZV;
    // 1. Commit winning tree path into GDN recurrent state & conv history.
    if (gdn_rec_qkv_ != nullptr && n_gdn_local_ > 0) {
        try {
            for (size_t g = 0; g < gdn_state_.size(); ++g) {
                const int64_t idx = gdn_local_idx_[g];
                if (idx < 0 || gdn_state_[g] == nullptr) continue;
                for (int d = 0; d < walk.n_rows; ++d) {
                    const int r = walk.accepted_rows[d];
                    k::gdn_conv_commit(gdn_conv_[g],
                                       gdn_rec_qkv_ + idx * gdn_qkv_stride_ + (size_t) r * C,
                                       (int) C, counts_ + 1, cs_);
                    k::gdn_step_norm_multi(gdn_state_[g],
                                           gdn_rec_h_ + idx * gdn_h_stride_ + (size_t) r * C, (int) C,
                                           gdn_rec_gate_ + idx * gdn_gb_stride_ + (size_t) r * HV,
                                           gdn_rec_beta_ + idx * gdn_gb_stride_ + (size_t) r * HV,
                                           z_, gdn_norm_[g], (float) s.rms_eps, y_, (int) HK, (int) HV, 1,
                                           counts_ + 1, cs_, 0);
                }
            }
        } catch (const std::exception& e) {
            err = std::string("plain model: committing tree GDN state: ") + e.what();
            return false;
        }
    }
    // 2. Promote accepted off-trunk KV cells to contiguous positions [pos0, pos0 + n_rows).
    // Ascending d guarantees src_cell > dst_cell, so in-place compaction never overwrites an unread source cell.
    if (walk.off_trunk) {
        const size_t n_attn = std::max({k_pool_.size(), k_q_.size(), k_q4_.size()});
        for (int d = 1; d < walk.n_rows; ++d) {
            if (walk.accepted_rows[d] == d) continue;
            for (size_t a = 0; a < n_attn; ++a) {
                if (!promote_kv_cell(a, pos0 + walk.accepted_rows[d], pos0 + d, err)) return false;
            }
        }
        // Compact final normed hidden states hn_ and tap_dev_ rows along the accepted path for MTP / DFlash2 / Bdraft2.
        const size_t h_bytes = (size_t) s.n_embd * sizeof(float);
        for (int d = 1; d < walk.n_rows; ++d) {
            if (walk.accepted_rows[d] == d) continue;
            if (!strata::gpu::copy_async(hn_ + (size_t) d * s.n_embd,
                                         hn_ + (size_t) walk.accepted_rows[d] * s.n_embd, h_bytes, cs_)) {
                err = std::string("plain model: compacting tree hidden rows: ") + strata::gpu::last_error();
                return false;
            }
            if (tap_dev_ != nullptr && !tap_req_.empty()) {
                const size_t t_bytes = tap_req_.size() * (size_t) s.n_embd * sizeof(float);
                if (!strata::gpu::copy_async(tap_dev_ + (size_t) d * tap_req_.size() * (size_t) s.n_embd,
                                             tap_dev_ + (size_t) walk.accepted_rows[d] * tap_req_.size() *
                                                            (size_t) s.n_embd,
                                             t_bytes, cs_)) {
                    err = std::string("plain model: compacting tree tap rows: ") + strata::gpu::last_error();
                    return false;
                }
            }
        }
    }
    return true;
}

bool PlainModel::spec_step_tree(const strata::spec::SpecTree& tree, const std::vector<int32_t>& stop, int64_t limit,
                                int32_t* emitted, int& n_emit, strata::spec::SpecTree::WalkResult& walk_out,
                                std::string& err, bool ext_only, const strata::spec::DraftDist* node_states) {
    n_emit = 0;
    walk_out = strata::spec::SpecTree::WalkResult{};
    // The linear fallback goes through spec_step, which checks cur_ on the stage that holds it (a split's tail).
    if (!tree.has_branches() || !tree_verify_supported() || window_masks_ || phase_sampling_.active()) {
        // Fall back to standard linear spec_step over the trunk when there are no branches or tree verify is unsupported.
        const int nd = std::max(0, tree.trunk_len - 1);
        int32_t trunk_drafts[k::kVerifyMaxT] = {};
        for (int i = 0; i < nd; ++i) trunk_drafts[i] = tree.token[i + 1];
        if (!spec_step(stop, limit, emitted, n_emit, nullptr, err, nullptr,
                       nd > 0 ? trunk_drafts : nullptr, nd, 0, ext_only || nd > 0)) {
            return false;
        }
        walk_out.n_rows = n_emit;
        walk_out.n_emit = n_emit;
        walk_out.trunk_matched = std::max(0, n_emit - 1);
        for (int i = 0; i < n_emit; ++i) {
            walk_out.accepted_rows[i] = i;
            walk_out.emitted[i] = emitted[i];
        }
        return true;
    }
    if (cur_ < 0) { err = "plain model: spec_step_tree before spec_start"; return false; }

    const bool use_trav = !sampler_.greedy && sampler_.temperature > 0.0f && node_states != nullptr &&
                          strata::core::draft_verify_traversal_active();
    if (use_trav && !ensure_cand_buf(err)) return false;
    int32_t out[k::kVerifyMaxT] = {};
    const auto t0 = std::chrono::steady_clock::now();
    {
        struct CandGuard {
            bool& flag;
            ~CandGuard() { flag = false; }
        } guard{capture_cands_};
        capture_cands_ = use_trav;
        if (!forward_tree(tree, cur_pos_, out, err)) return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    spec_ms_check_ += std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (use_trav && h_cand_ != nullptr) {
        strata::spec::TargetRowView rows[k::kVerifyMaxT];
        for (int t = 0; t < tree.n_nodes; ++t) {
            rows[t].ids = h_cand_[t].ids;
            rows[t].val = h_cand_[t].val;
            rows[t].n = h_cand_[t].count;
        }
        walk_out = tree.walk_traversal(rows, node_states, n_vocab_, sampler_.seed, (uint64_t) cur_pos_, stop, limit,
                                       out);
        if (walk_out.n_emit <= 0) walk_out = tree.walk_greedy(out, stop, limit);
    } else {
        walk_out = tree.walk_greedy(out, stop, limit);
    }
    if (walk_out.n_emit <= 0 || walk_out.n_emit > strata::spec::SpecTree::kMaxNodes) {
        err = "plain model: invalid tree walk output";
        return false;
    }
    const int n_keep = walk_out.n_rows;
    const int accepted = std::max(0, n_keep - 1);
    ++spec_windows_;
    spec_drafted_ += tree.n_nodes - 1;
    spec_accepted_ += accepted;
    if (!after_rows(n_keep, cur_pos_, err)) return false;
    if (!commit_tree(walk_out, cur_pos_, err)) return false;

    for (int i = 0; i < walk_out.n_emit; ++i) emitted[i] = walk_out.emitted[i];
    n_emit = walk_out.n_emit;
    const int64_t pos = cur_pos_;
    cur_ = walk_out.emitted[walk_out.n_emit - 1];
    cur_pos_ = pos + n_keep;
    drafts_.clear();
    dprob_.clear();
    draft_dists_.clear();
    ext_draft_dists_.clear();
    if (ext_only || cur_pos_ >= opt_.max_cells || !has_mtp_ || n_mtp_ < 1) return true;
    if (!strata::gpu::copy_async(mtp_h_, hn_, (size_t) n_keep * (size_t) spec_.n_embd * 4, cs_)) {
        err = std::string("plain model: the MTP layer's tree input: ") + strata::gpu::last_error();
        return false;
    }
    int32_t d = -1;
    if (!mtp_run(n_keep, walk_out.emitted, pos + 1, &d, err)) return false;
    drafts_.push_back(d);
    const bool ok = mtp_chain(n_mtp_, cur_pos_ + 1, err);
    spec_ms_draft_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    return ok;
}

bool PlainModel::spec_step_wide(const int32_t* ext, int n_ext, const std::vector<int32_t>& stop, int64_t limit,
                                int32_t* emitted, int& n_emit, std::string& err, bool ext_only) {
    n_emit = 0;
    if (ernie_ || loop_) {
        return spec_step(stop, limit, emitted, n_emit, nullptr, err, nullptr, ext, n_ext, 8, ext_only);
    }
    if (!next_.empty()) {   // a split: spec_start set the last stage's cur_, not this one's (as spec_step, #100)
        const OnDevice on(tail().dev_);
        return tail().spec_step_wide(ext, n_ext, stop, limit, emitted, n_emit, err, ext_only);
    }
    if (cur_ < 0) { err = "plain model: spec_step_wide before spec_start"; return false; }
    if (n_ext <= window_drafts()) {
        return spec_step(stop, limit, emitted, n_emit, nullptr, err, nullptr, ext, n_ext, 8, ext_only);
    }
    const int sub_drafts = std::max(1, window_drafts());
    int offset = 0;
    while (offset < n_ext && (int64_t) n_emit < limit && cur_pos_ < opt_.max_cells) {
        const int64_t rem_limit = limit - (int64_t) n_emit;
        const int64_t rem_ctx = opt_.max_cells - cur_pos_ - 1;
        const int take = (int) std::min<int64_t>({(int64_t) (n_ext - offset), (int64_t) sub_drafts,
                                                  rem_limit - 1, rem_ctx});
        if (take <= 0) {
            if (n_emit == 0) return spec_step(stop, limit, emitted, n_emit, nullptr, err, nullptr, nullptr, 0, 0, ext_only);
            break;
        }
        const bool is_last_sub = (offset + take + 1 >= n_ext) || ((int64_t) n_emit + take + 1 >= limit);
        int sub_emit = 0;
        const auto prev_phase = cur_phase_;
        // Intermediate sub-windows skip MTP drafting (`ext_only = true`); only the final sub-window catches up MTP.
        if (!spec_step(stop, rem_limit, emitted + n_emit, sub_emit, nullptr, err, nullptr,
                       ext + offset, take, 8, ext_only || !is_last_sub)) {
            return false;
        }
        n_emit += sub_emit;
        const bool hit_stop = sub_emit > 0 &&
            std::find(stop.begin(), stop.end(), emitted[n_emit - 1]) != stop.end();
        const bool full_sub = (sub_emit == take + 1);
        const bool bonus_matches_next = (cur_phase_ == prev_phase) && full_sub && (offset + take < n_ext) &&
                                        (cur_ == ext[offset + take]);
        offset += take + 1;
        if (!bonus_matches_next || hit_stop || offset >= n_ext) {
            // Early exit on first mismatch or EOS; run MTP catch-up once if skipped on this sub-window.
            if (!ext_only && !is_last_sub && !hit_stop && (int64_t) n_emit < limit &&
                cur_pos_ < opt_.max_cells && has_mtp_ && n_mtp_ >= 1) {
                const int64_t sub_pos0 = cur_pos_ - sub_emit;
                if (!strata::gpu::copy_async(mtp_h_, hn_, (size_t) sub_emit * (size_t) spec_.n_embd * 4, cs_)) {
                    err = std::string("plain model: wide MTP catch-up: ") + strata::gpu::last_error();
                    return false;
                }
                int32_t d = -1;
                if (!mtp_run(sub_emit, emitted + n_emit - sub_emit, sub_pos0 + 1, &d, err)) return false;
                drafts_.push_back(d);
                if (!mtp_chain(n_mtp_, cur_pos_ + 1, err)) return false;
            }
            break;
        }
    }
    return true;
}

strata::spec::WideCalibResult PlainModel::calibrate_wide_copy(std::string& err, uint64_t cvec_digest) {
    if (ernie_ || loop_ || cpu_ != nullptr || opt_.max_t < 4 || opt_.max_cells < strata::spec::kWideCopyMaxTokens + 8) {
        return {};
    }
    auto run_chunk = [&](const int32_t* toks, int n, int64_t pos0, int32_t* out, std::string& e) -> bool {
        return forward(toks, n, pos0, out, nullptr, e, false);
    };
    auto do_reset = [&](std::string& e) -> bool { return reset(e); };
    std::string key;
    if (next_.empty() && !cpu_tail_ && strata::spec::wide_calib_enabled() && strata::env_auto("TUNE_CACHE") != 0) {
        std::vector<SessionModelFile> files;
        for (auto& path : strata::gguf_split_paths(opt_.gguf)) files.push_back({"weights", std::move(path)});
        uint64_t fp = 0;
        std::string fp_err;
        if (session_model_fingerprint(files, fp, fp_err)) {
            const std::string kv = tune_fields({opt_.kv_int8, opt_.kv_q4, opt_.kv_tcq, opt_.kv_i4r,
                                                attn_shapes().page_size, opt_.kv_ram});
            key = wide_probe_key(fp, opt_.max_t, kv, strata::kernels::cvec_enabled() ? cvec_digest : 0);
        }
    }
    const OnDevice on(dev_);
    auto& queue = Runtime::get().stream(cs_);
    strata::spec::WideCalibResult result;
    if (load_wide_probe(queue, key, opt_.max_t, result)) return result;
    result = strata::spec::calibrate_wide_copy(opt_.max_t, opt_.max_cells, (int32_t) n_vocab_, run_chunk, do_reset, err);
    if (err.empty()) save_wide_probe(queue, key, result);
    return result;
}

bool PlainModel::pipelined_spec() const {
    return !root_->sparse_qsa_ && opt_.pipeline_windows >= 2 && root_ != this && root_->next_.size() == 1 &&
           has_mtp_ && n_mtp_ >= 1 && !glm_ &&
           root_->pl_ready_;
}

// --pipeline-windows 2: until the windows' costs are measured (pl_gate_), a guessed window starts only when the chain's
// estimate that the window before is taken whole, with the guess its next token, is at least this
// (STRATA_PIPELINE_THETA with STRATA_PIPELINE_DEBUG=1, as Qwen3.8-Flash-Next's, whose default is 0.2).  Qwen3.6-35B-A3B
// on a B70 + RTX 4070 split at layer 20, the experts' places fixed, serial 187.9 tok/s for a copy reply and 133.9 for
// a story at temperature 0.8: 240.4 and 124.5 at 0.2, 245.6 and 129.8 at 0.5 (2026-11-01; the same text each time).
// Measured on that pair only.
float PlainModel::pl_theta() {
    static const float t = [] {
        const char* dbg = strata::env_get("PIPELINE_DEBUG");
        const char* v = dbg != nullptr && std::strcmp(dbg, "1") == 0 ? strata::env_get("PIPELINE_THETA") : nullptr;
        return v != nullptr ? (float) std::strtod(v, nullptr) : 0.5f;
    }();
    return t;
}

bool PlainModel::pl_chain(int64_t pos1, std::string& err) {
    if (!mtp_chain(n_mtp_, pos1, err, true)) return false;
    float pa = 1.0f;
    for (size_t i = 0; i < (size_t) n_mtp_ && i < dprob_.size(); ++i) pa *= dprob_[i];
    if (!pl_gate_.extend(pa)) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = mtp_chain(2 * n_mtp_ + 1, pos1, err, true);
    pl_gate_.observe_extend(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}

bool PlainModel::pl_save(std::string& err) {
    for (size_t g = 0; g < gdn_state_.size(); ++g) {
        if (gdn_state_[g] == nullptr) continue;
        bool ok = strata::gpu::copy_async(pl_pre_state_[g], gdn_state_[g], state_bytes_, cs_) &&
                  strata::gpu::copy_async(pl_pre_conv_[g], gdn_conv_[g], conv_bytes_, cs_);
        for (int t = 0; t < n_snap_ && ok; ++t)
            ok = strata::gpu::copy_async(pl_bak_state_[g][(size_t) t], gdn_snap_[g][(size_t) t], state_bytes_, cs_) &&
                 strata::gpu::copy_async(pl_bak_conv_[g][(size_t) t], conv_snap_[g][(size_t) t], conv_bytes_, cs_);
        if (!ok) {
            err = std::string("plain model: keeping the recurrent states for a guess: ") + strata::gpu::last_error();
            return false;
        }
    }
    pl_bak_valid_ = true;
    return true;
}

bool PlainModel::pl_restore(int n, int T, std::string& err) {
    for (size_t g = 0; g < gdn_state_.size(); ++g) {
        if (gdn_state_[g] == nullptr) continue;
        // row n: from the copies when a guess ran over the window's own; the whole window: the state it left
        const float* st = n >= T - 1 ? (pl_bak_valid_ ? pl_pre_state_[g] : nullptr)
                                     : pl_bak_valid_ ? pl_bak_state_[g][(size_t) n] : gdn_snap_[g][(size_t) n];
        const float* cv = n >= T - 1 ? (pl_bak_valid_ ? pl_pre_conv_[g] : nullptr)
                                     : pl_bak_valid_ ? pl_bak_conv_[g][(size_t) n] : conv_snap_[g][(size_t) n];
        if (st == nullptr) continue;   // the whole window, no guess after it: the state is that window's already
        if (!strata::gpu::copy_async(gdn_state_[g], st, state_bytes_, cs_) ||
            !strata::gpu::copy_async(gdn_conv_[g], cv, conv_bytes_, cs_)) {
            err = std::string("plain model: restoring the recurrent states: ") + strata::gpu::last_error();
            return false;
        }
    }
    pl_bak_valid_ = false;
    return true;
}

bool PlainModel::spec_end(std::string& err) {
    if (!next_.empty()) {
        const OnDevice on(tail().dev_);
        return tail().spec_end(err);
    }
    if (pl_g_.empty() || root_ == this) return true;
    // the first stage is a guessed window ahead of the accepted tokens: back to the state the window before it left
    PlainModel& s0 = *root_;
    const OnDevice on(s0.dev_);
    for (size_t g = 0; g < s0.gdn_state_.size(); ++g)
        if (s0.gdn_state_[g] != nullptr &&
            (!strata::gpu::copy_async(s0.gdn_state_[g], s0.pl_pre_state_[g], s0.state_bytes_, s0.cs_) ||
             !strata::gpu::copy_async(s0.gdn_conv_[g], s0.pl_pre_conv_[g], s0.conv_bytes_, s0.cs_))) {
            err = std::string("plain model: giving a guessed window back: ") + strata::gpu::last_error();
            return false;
        }
    s0.pl_bak_valid_ = false;
    pl_g_.clear();
    pl_hand_.clear();
    pl_pos_ = -1;
    return strata::gpu::stream_sync(s0.cs_) || (err = strata::gpu::last_error(), false);
}

// --pipeline-windows 2 over two stages (the last's side; root_ is the first).  The MTP chain reads on past this
// window's drafts: when the window holds whole and the token after it is the chain's next one, the next window is
// that token and the chain's drafts after it - a guess, which the first stage computes while the last checks this
// window.  The guess held: the next window's first stage is done (and the drafter goes on from the chain's end, as
// Qwen3.8-Flash-Next's draft layer runs on through the window in flight).  It did not: the first stage goes back to
// the accepted rows (the copies pl_save kept), and the drafter catches up over them as spec_step's.  The tokens are
// the windows' own picks, as spec_step's.
bool PlainModel::spec_step_pl(const std::vector<int32_t>& stop, int64_t limit, int32_t* emitted, int& n_emit,
                              std::string& err) {
    PlainModel& s0 = *root_;
    n_emit = 0;
    if (cur_ < 0) { err = "plain model: spec_step before spec_start"; return false; }
    const int K = n_mtp_;
    // the window rule (--spec-window, a request's spec_min_p) over drafts' probabilities: how many of `avail` to check
    auto rule = [&](const float* p, int avail) {
        int keep = avail;
        if (req_spec_min_p_ >= 0.0 || opt_.spec_window == "min-p") {
            const double floor = req_spec_min_p_ >= 0.0 ? req_spec_min_p_ : opt_.spec_min_p;
            keep = 0;
            while (keep < avail && p[keep] >= (float) floor) ++keep;
        } else if (opt_.spec_window == "auto") {
            keep = std::min(avail, policy_.mtp_window(p, K + 1) - 1);
        }
        return std::max(keep, 0);
    };
    auto prob = [&](size_t i) { return i < dprob_.size() ? dprob_[i] : 1.0f; };
    const bool from_guess = !pl_g_.empty() && pl_pos_ == cur_pos_ && pl_g_[0] == cur_;
    if (!pl_g_.empty() && !from_guess && !spec_end(err)) return false;
    policy_.set_context(cur_pos_);
    int nd = 0;
    float probs[strata::spec::DraftPolicy::kMaxT + 1] = {};
    if (from_guess) {
        nd = (int) pl_g_.size() - 1;
    } else {
        nd = (int) std::min<int64_t>({(int64_t) drafts_.size(), (int64_t) K, limit - 1, opt_.max_cells - cur_pos_ - 1});
        nd = std::max(nd, 0);
        for (int j = 0; j < nd && j < strata::spec::DraftPolicy::kMaxT; ++j) probs[j] = prob((size_t) j);
        nd = rule(probs, nd);
    }
    for (int j = 0; j < nd && j < strata::spec::DraftPolicy::kMaxT; ++j) probs[j] = prob((size_t) j);
    const int T = nd + 1;
    int32_t win[k::kVerifyMaxT];
    win[0] = cur_;
    for (int i = 0; i < nd; ++i) win[i + 1] = drafts_[(size_t) i];
    // the next window's guess: this one whole, then the chain's next token and its drafts after it
    std::vector<int32_t> guess;
    float p_on = 0.0f;
    if ((int) drafts_.size() > nd && limit - T >= 1 && cur_pos_ + T < opt_.max_cells - 1) {
        int kg = (int) std::min<int64_t>({(int64_t) drafts_.size() - nd - 1, (int64_t) K, limit - T - 1,
                                          opt_.max_cells - (cur_pos_ + T) - 1});
        kg = std::max(kg, 0);
        float gp[strata::spec::DraftPolicy::kMaxT + 1] = {};
        for (int j = 0; j < kg && j < strata::spec::DraftPolicy::kMaxT; ++j) gp[j] = prob((size_t) nd + 1 + (size_t) j);
        kg = rule(gp, kg);
        // the estimate that this window is taken whole and the guess's first token is its next one
        p_on = prob((size_t) nd);
        for (int j = 0; j < nd; ++j) p_on *= probs[j];
        if (pl_gate_.start(p_on)) guess.assign(drafts_.begin() + nd, drafts_.begin() + nd + 1 + kg);
    }
    const auto t0 = std::chrono::steady_clock::now();
    // the first stage's part of this window (done already when it was the guess)
    std::vector<float> hand;
    if (from_guess) {
        hand.swap(pl_hand_);
    } else {
        const OnDevice on(s0.dev_);
        if (!s0.stage_forward(win, T, cur_pos_, nullptr, err, true)) return false;
        hand.assign(s0.h_hand_, s0.h_hand_ + (size_t) T * (size_t) s0.hand_w_);
        s0.pl_bak_valid_ = false;
        pl_gate_.observe_front(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    pl_g_.clear();
    // the guess on the first stage beside this window on the last
    std::string gerr;
    bool gfail = false;
    const auto tb = std::chrono::steady_clock::now();
    s0.piping_ = true;
    std::thread front;
    if (!guess.empty())
        front = std::thread([&] {
            const OnDevice on(s0.dev_);
            pl_rec_w_ = s0.disp_.route_rec;   // this window's routing, before the guess's takes its place
            if (!s0.pl_save(gerr) || !s0.stage_forward(guess.data(), (int) guess.size(), cur_pos_ + T, nullptr, gerr, true)) {
                gfail = true;
                return;
            }
            pl_hand_.assign(s0.h_hand_, s0.h_hand_ + guess.size() * (size_t) s0.hand_w_);
        });
    int32_t out[k::kVerifyMaxT];
    bool ok = true;
    {
        const OnDevice on(dev_);
        ok = stage_forward(win, T, cur_pos_, hand.data(), err, true);
        if (ok)
            for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    }
    if (front.joinable()) front.join();
    s0.piping_ = false;
    if (!ok) return false;
    if (gfail) { err = gerr; return false; }
    const auto t1 = std::chrono::steady_clock::now();
    pl_gate_.observe_back(std::chrono::duration<double, std::milli>(t1 - tb).count(), !guess.empty());
    spec_ms_check_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    // accepted: the drafts the window's own picks agree with, up to the first stop token among the emitted
    int n = 0;
    while (n < nd && out[n] == win[n + 1]) ++n;
    for (int j = 0; j < n; ++j)
        if (std::find(stop.begin(), stop.end(), out[j]) != stop.end()) { n = j; break; }
    ++spec_windows_;
    spec_drafted_ += nd;
    spec_accepted_ += n;
    // the rows the window keeps: the accepted drafts and the token after them (the first stage's from this window's
    // routing records, which the guess's took the place of; the guess's back for when it is a window)
    if (!guess.empty()) {
        pl_rec_g_.swap(s0.disp_.route_rec);
        s0.disp_.route_rec.swap(pl_rec_w_);
    }
    for (PlainModel* st : root_->chain()) {
        const OnDevice on(st->dev_);
        if (!st->after_rows(n + 1, cur_pos_, err)) return false;
    }
    if (!guess.empty()) s0.disp_.route_rec.swap(pl_rec_g_);
    if (opt_.spec_window == "auto") policy_.observe_mtp_drafts(probs, T, n);
    for (int j = 0; j <= n; ++j) emitted[j] = out[j];
    n_emit = n + 1;
    // the last stage back to the last accepted row's states; the first to them, unless the guess holds
    if (n < T - 1)
        for (size_t g = 0; g < gdn_state_.size(); ++g)
            if (gdn_state_[g] != nullptr &&
                (!strata::gpu::copy_async(gdn_state_[g], gdn_snap_[g][(size_t) n], state_bytes_, cs_) ||
                 !strata::gpu::copy_async(gdn_conv_[g], conv_snap_[g][(size_t) n], conv_bytes_, cs_))) {
                err = std::string("plain model: restoring the recurrent states: ") + strata::gpu::last_error();
                return false;
            }
    const bool held = !guess.empty() && n == T - 1 && out[n] == guess[0];
    if (!guess.empty()) pl_gate_.observe_guess(p_on, held);
    {
        const OnDevice on(s0.dev_);
        if (held) s0.pl_bak_valid_ = false;   // its last window is the guess now (its rows' copies in its snapshots)
        else if (!s0.pl_restore(n, T, err)) return false;
    }
    const int64_t pos = cur_pos_;
    cur_ = out[n];
    cur_pos_ = pos + n + 1;
    auto observe = [&] {
        if (opt_.spec_window == "auto")
            policy_.observe(false, T, n, 0,
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    };
    if (held) {
        pl_g_ = guess;
        pl_pos_ = cur_pos_;
        const size_t drop = (size_t) nd + 1;
        drafts_.erase(drafts_.begin(), drafts_.begin() + (std::ptrdiff_t) drop);
        dprob_.erase(dprob_.begin(), dprob_.begin() + (std::ptrdiff_t) std::min(drop, dprob_.size()));
        if (cur_pos_ >= opt_.max_cells) { observe(); return true; }
        if (drafts_.empty()) {   // the chain ended at the guess's first token: it reads that one next
            int32_t d = -1;
            if (!mtp_run(1, &cur_, cur_pos_, &d, err)) return false;
            drafts_.push_back(d);
        }
        const bool okc = pl_chain(cur_pos_ + 1, err);
        spec_ms_draft_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        observe();
        return okc;
    }
    // as spec_step: the drafter catches up over the accepted rows (row t: the window's trunk row t and the token after
    // it), and drafts on past the next window to its guess
    drafts_.clear();
    dprob_.clear();
    draft_dists_.clear();
    ext_draft_dists_.clear();
    if (cur_pos_ >= opt_.max_cells) { observe(); return true; }
    if (!strata::gpu::copy_async(mtp_h_, hn_, (size_t) (n + 1) * (size_t) spec_.n_embd * 4, cs_)) {
        err = std::string("plain model: the MTP layer's input: ") + strata::gpu::last_error();
        return false;
    }
    observe_draft_shortlist(out, n + 1);
    int32_t d = -1;
    if (!mtp_run(n + 1, out, pos + 1, &d, err)) return false;
    drafts_.push_back(d);
    const bool okc = pl_chain(cur_pos_ + 1, err);
    spec_ms_draft_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    observe();
    return okc;
}

bool PlainModel::rollback(int n, std::string& err) {
    const auto targets = tp_degree_ > 1 ? tp_all_ranks() : chain();
    for (PlainModel* st : targets) {
        if (st->gdn_rec_qkv_ != nullptr) continue;   // committed directly to n + 1 rows by commit_gdn
        const OnDevice on(st->dev_);
        for (size_t g = 0; g < st->gdn_state_.size(); ++g)
            if (st->gdn_state_[g] != nullptr &&
                (!strata::gpu::copy_async(st->gdn_state_[g], st->gdn_snap_[g][(size_t) n], st->state_bytes_, st->cs_) ||
                 !strata::gpu::copy_async(st->gdn_conv_[g], st->conv_snap_[g][(size_t) n], st->conv_bytes_, st->cs_))) {
                err = std::string("plain model: restoring the recurrent states: ") + strata::gpu::last_error();
                return false;
            }
    }
    for (PlainModel* st : targets) {
        const OnDevice on(st->dev_);
        for (size_t a = 0; a < st->qsa_index_.size(); ++a) {
            if (!st->qsa_index_[a].tail) continue;
            if (n < 0 || (size_t) n >= st->qsa_tail_snap_[a].size() ||
                !strata::gpu::copy_async(st->qsa_index_[a].tail, st->qsa_tail_snap_[a][(size_t) n], size_t(3) * 128 * 4,
                                         st->cs_)) {
                err = "plain model: restoring the QSA tail"; return false;
            }
        }
    }
    // the CPU tail's recurrent layers ran the window's rows too: their copies go back as the GPU stages' do
    if (cpu_tail_ != nullptr && cpu_tail_->recurrent() && !cpu_tail_->rollback(n, err)) return false;
    return true;
}

// One of `layer`'s free slots takes `expert`, read from the expert source (blocking: between windows, or at load).
bool PlainModel::fill_slot(int64_t layer, int32_t expert, std::string& err) {
    auto& f = free_[(size_t) layer];
    if (f.empty()) { err = "plain model: no free slot in the layer"; return false; }
    const int32_t slot = f.back();
    if (!src_->copy_blob(layer, expert, fill_tmp_) ||
        !cache_.fill_slot_blocking(slot, fill_tmp_, err, (int64_t) k::cpu::expert_layout().blob_bytes(layer))) {
        if (err.empty()) err = "plain model: an expert could not be read for the VRAM tier";
        return false;
    }
    f.pop_back();
    res_[(size_t) (layer * spec_.n_expert + expert)] = slot;
    return true;
}

bool PlainModel::save_profile(const std::string& path, std::string& err) const {
    if (dense_) { err = "plain model: a dense model has no experts to profile"; return false; }
    const int64_t L = n_moe_, E = spec_.n_expert;
    std::vector<uint8_t> resident((size_t) (L * E), 0);
    std::vector<double> heat = heat_;
    for (size_t i = 0; i < res_.size(); ++i) resident[i] = res_[i] >= 0;
    for (const auto& st : next_)   // every stage's tier and counts (each counts its own layers)
        for (size_t i = 0; i < resident.size(); ++i) {
            resident[i] = resident[i] || st->res_[i] >= 0;
            heat[i] += st->heat_[i];
        }
    return write_expert_profile(path, L, E, rank_learned_profile(L, E, resident, heat, prior_), err, &heat);
}

// XeStrata's adaptive tier (generate.cpp's `adapt`): per MoE layer, a missing expert routed at least twice (decayed
// counts) replaces the least-routed resident one when it leads by 1.5, or takes a free slot; at most adapt_swaps a
// round, the largest gains first; then the counts decay.  Runs between windows, so no window reads a slot it changes.
bool PlainModel::adapt(std::string& err, int64_t max_swaps, int64_t max_evict) {
    const int64_t L = n_moe_, E = spec_.n_expert;
    // with a layer split the stages share the RAM copy's exchange buffers, and a commit takes every staged exchange:
    // the other stages' copies land first (their rounds come a few windows apart, so they have as a rule)
    for (PlainModel* st : root_->chain())
        if (st != this && !st->pending_.empty()) {
            const OnDevice on(st->dev_);
            if (!st->settle_swaps(true, err)) return false;
        }
    if (!settle_swaps(max_swaps > 0, err)) return false;
    if (!pending_.empty()) return true;   // the last round's copies are still landing: no new round yet
    using Swap = TierSwap;   // out < 0: a free slot
    const bool use_lecar = expert_evict_lecar();
    if (use_lecar) {
        if (lecar_.n_layers != L || lecar_.n_expert != E) lecar_.init(L, E);
        ++lecar_step_;
        lecar_.observe_usage(disp_.usage.data(), res_.data(), lecar_step_);
    }
    auto skip_non_owned = [&](int64_t l, int32_t e) {
        return tp_degree_ > 1 && tp_manifest_.has_moe && !tp_manifest_.moe.is_owned(l, e, tp_rank_);
    };
    std::vector<Swap> swaps =
        use_lecar
            ? choose_swaps_lecar(
                  disp_.usage.data(), res_.data(), lecar_, L, E, opt_.adapt_min_gain,
                  [&](int64_t l) { return (int64_t) free_[(size_t) l].size(); }, skip_non_owned)
            : choose_swaps(
                  disp_.usage.data(), res_.data(), L, E, opt_.adapt_min_gain,
                  [&](int64_t l) { return (int64_t) free_[(size_t) l].size(); }, skip_non_owned);
    // with the RAM copy of what VRAM does not hold (complement_), an expert evicted for one the RAM has goes back into
    // the RAM in its place through an exchange buffer; past the buffers it would be read from the files from then on
    // while the one that came in is held twice, so such a swap waits for a round with room.  The round after a prompt
    // (up to 2,048 swaps against 96 buffers) sent most of GLM-5.3-Flash's profiled tier to the drive: decode 9.5 tok/s
    // against 13.4 without that round (B70, UD-IQ3_XXS, 2026-10-20); all the experts in RAM, nothing is lost.
    if (complement_ != nullptr) {
        int64_t room = complement_->exchange_capacity();
        swaps.erase(std::remove_if(swaps.begin(), swaps.end(), [&](const Swap& w) {
                        if (w.out < 0 || !complement_->has_resident(w.layer, w.in) ||
                            complement_->has_resident(w.layer, w.out))
                            return false;
                        return room-- <= 0;
                    }),
                    swaps.end());
    }
    // and at most adapt_mib_per_token of copies for each token the windows read since the last round
    const int64_t cap = max_swaps > 0 ? max_swaps
                                      : adapt_swap_budget(opt_.adapt_swaps, opt_.adapt_mib_per_token, tokens_since_adapt_);
    tokens_since_adapt_ = 0;
    if (max_evict >= 0) {
        int64_t evict = max_evict;
        swaps.erase(std::remove_if(swaps.begin(), swaps.end(), [&](const Swap& w) { return w.out >= 0 && evict-- <= 0; }),
                    swaps.end());
    }
    if ((int64_t) swaps.size() > cap) swaps.resize((size_t) cap);
    // the RAM tier of what VRAM does not hold: an evicted expert goes back into the RAM copy, in the place of the one
    // that comes in (FileExpertSource's exchanges), read back from its slot before the slot is written; the copy
    // keeps it from the exchange buffer until the new one has landed (settle_swaps commits them)
    if (complement_ != nullptr &&
        !resident_stage_swaps(*complement_, res_, E, swaps, [&](int32_t) { return SwapHome{&cache_, swap_cs_, dev_}; })) {
        err = std::string("plain model: the adaptive tier's copy back: ") + strata::gpu::last_error();
        return false;
    }
    for (const Swap& w : swaps) {
        if (w.out < 0) {
            if (free_[(size_t) w.layer].empty()) continue;
        } else {   // the evicted expert's slot becomes the layer's free one, which the fill takes
            if (use_lecar) lecar_.record_eviction(w.layer, w.out, w.by_lru, lecar_step_);
            const int32_t slot = res_[(size_t) (w.layer * E + w.out)];
            res_[(size_t) (w.layer * E + w.out)] = -1;
            free_[(size_t) w.layer].push_back(slot);
        }
        // from the pinned RAM copy on the copy stream, beside the next windows: the evicted expert is out of the plan
        // already, and the new one goes in once the copy is done (settle_swaps); else read into a slot and wait
        const uint8_t* hb = src_->transient(w.layer, w.in) ? nullptr : src_->blob(w.layer, w.in);
        if (hb != nullptr && (strata::gpu::is_host_usm(hb) || (dev_ >= 0 && src_->registered_on(dev_)))) {
            auto& f = free_[(size_t) w.layer];
            const int32_t slot = f.back();
            if (!strata::gpu::copy_async(cache_.device_slot(slot), hb, k::cpu::expert_layout().blob_bytes(w.layer),
                                         swap_cs_)) {
                err = std::string("plain model: the adaptive tier's copy: ") + strata::gpu::last_error();
                return false;
            }
            f.pop_back();
            pending_.push_back({w.layer, w.in, slot});
        } else if (!fill_slot(w.layer, w.in, err)) {
            return false;
        }
        ++swaps_total_;
    }
    pending_age_ = 0;
    if (!pending_.empty() && !strata::gpu::event_record(swap_ev_, swap_cs_)) {
        err = std::string("plain model: the adaptive tier's copies: ") + strata::gpu::last_error();
        return false;
    }
    for (float& v : disp_.usage) v *= opt_.adapt_decay;
    return opt_.adapt_async || settle_swaps(true, err);
}

// 3 windows, not Qwen3.8-Flash-Next's 2: a draft's MTP run and the drafts' head between two verify windows are short
// here, and at 2 the window waited for the copies.  RTX 4070, Ornith-1.5 Q6_K (256 tokens, 2026-10-26): 2 windows
// 84.9-86.8 tok/s, 3 90.2-91.3, the copies taken as soon as they landed (before C7, not reproducible) 90.3; Qwen3.6
// UD-Q4_K_XL in 8 GB of the B70 and llm-jp-4.1 equal at 3 with the prompt's round below (92.9 and 37.5 tok/s).
constexpr int kPlainAdaptLag = 3;

bool PlainModel::settle_window(std::string& err) {
    if (pending_.empty()) return settle_swaps(false, err);   // a round of blocking fills: its exchanges commit
    const int lag = adapt_lag(kPlainAdaptLag);
    if (++pending_age_ < lag) return true;
    // XESTRATA_ADAPT_LAG=auto: what the round's lag cost, the wait the window took for the copies or the swapped
    // experts' CPU work over the windows they waited (auto_pick.hpp)
    const size_t n_swaps = pending_.size();
    const auto lag0 = std::chrono::steady_clock::now();
    const bool ok = settle_swaps(true, err);
    const double wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lag0).count();
    const double per = root_ != nullptr && root_->split_.c > 0.0
                           ? std::max(0.0, root_->split_.c - root_->split_.q) : 0.04;
    if ((root_ == nullptr || root_ == this) && !serve_)   // not under --serve: a prompt reads the table again
        strata::core::adapt_lag_window(wait_ms + (lag > 1 ? (double) (lag - 1) * (double) n_swaps * per : 0.0));
    return ok;
}

bool PlainModel::settle_swaps(bool wait, std::string& err) {
    if (pending_.empty()) {   // a round of blocking fills: their copies have landed
        if (complement_ != nullptr) complement_->commit_exchanges();
        return true;
    }
    if (wait ? !strata::gpu::event_sync(swap_ev_) : !strata::gpu::event_query(swap_ev_)) {
        if (!wait) return true;
        err = std::string("plain model: the adaptive tier's copies: ") + strata::gpu::last_error();
        return false;
    }
    for (const PendingSwap& p : pending_) res_[(size_t) (p.layer * spec_.n_expert + p.expert)] = p.slot;
    pending_.clear();
    if (complement_ != nullptr) complement_->commit_exchanges();
    return true;
}

bool PlainModel::prepare_loop_adapter(std::string& err) {
    loop_ad_ = LoopAdapterState{};
    if (opt_.loop_ckpt.empty()) {
        if (opt_.loop_passes > 1) {
            err = "plain model: --loop-passes " + std::to_string(opt_.loop_passes) + " requires --loop-ckpt";
            return false;
        }
        return true;
    }
    const int T = opt_.loop_passes > 0 ? opt_.loop_passes : 3;
    if (T <= 1) {
        std::fprintf(stderr, "xestrata plain: --loop-passes 1: exact T=1 identity (loop adapter bypassed)\n");
        return true;
    }
    if (spec_.arch != ModelArch::Qwen35) {
        err = "plain model: --loop-ckpt is only supported on qwen35 models (got " + spec_.arch_name + ")";
        return false;
    }
    if (opt_.cpu || opt_.encoder || opt_.stream_blocks || opt_.batch_slots > 0 || !opt_.split_at.empty() ||
        opt_.split_auto) {
        err = "plain model: --loop-ckpt requires single-GPU resident dense inference (no --device cpu, --batch, "
              "--layer-split or encoder mode)";
        return false;
    }
    if (!std::filesystem::is_regular_file(opt_.loop_ckpt)) {
        err = "plain model: --loop-ckpt file not found: " + opt_.loop_ckpt;
        return false;
    }
    loop_ad_.num_passes = T;
    loop_ad_.cd_omega = T >= 3 ? 0.15f : 0.0f;
    // Read sibling .json metadata if present (matching jasontitus/loopedqwen resolve_loop_config)
    std::filesystem::path jp(opt_.loop_ckpt);
    jp.replace_extension(".json");
    if (std::filesystem::is_regular_file(jp)) {
        std::ifstream jf(jp);
        const std::string text((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
        json_get_int(text, "core_start", loop_ad_.core_start);
        json_get_int(text, "core_end", loop_ad_.core_end);
        json_get_int(text, "mixer_rank", loop_ad_.mixer_rank);
        loop_ad_.entry_rank = loop_ad_.mixer_rank;
        json_get_int(text, "entry_rank", loop_ad_.entry_rank);
        json_get_int(text, "lora_rank", loop_ad_.lora_rank);
        json_get_float(text, "lora_alpha", loop_ad_.lora_alpha);
        json_get_int(text, "coda_lora_layers", loop_ad_.coda_lora_layers);
        json_get_bool(text, "per_pass_conditioning", loop_ad_.per_pass_conditioning);
        int t_max = 0;
        if ((json_get_int(text, "T_max", t_max) || json_get_int(text, "t_max", t_max)) && t_max >= 2)
            loop_ad_.max_slot = std::max(0, t_max - 2);
        int clamp_idx = -1;
        if (json_get_int(text, "clamp_pass_idx", clamp_idx) && clamp_idx >= 0)
            loop_ad_.max_slot = loop_ad_.max_slot < 0 ? clamp_idx : std::min(loop_ad_.max_slot, clamp_idx);
        json_get_float(text, "loop_cd_omega", loop_ad_.cd_omega);
        std::string cd_ref;
        if (json_get_string(text, "loop_cd_ref", cd_ref)) loop_ad_.cd_ref_first = (cd_ref == "first");
        json_get_bool(text, "loop_cd_rms_match", loop_ad_.cd_rms_match);
        json_get_float(text, "loop_cd_outlier_thresh", loop_ad_.cd_outlier_thresh);
    }
    const int64_t phys = spec_.n_layer;
    if (loop_ad_.core_start < 0 || loop_ad_.core_end <= loop_ad_.core_start || loop_ad_.core_end > phys) {
        err = "plain model: invalid loop core [" + std::to_string(loop_ad_.core_start) + ", " +
              std::to_string(loop_ad_.core_end) + ") for " + std::to_string(phys) + " physical layers";
        return false;
    }
    const int64_t core_len = loop_ad_.core_end - loop_ad_.core_start;
    const int64_t n_visits = phys + (int64_t) (T - 1) * core_len;
    loop_ad_.phys_layers = phys;
    loop_ad_.visit_phys.reserve((size_t) n_visits);
    loop_ad_.visit_pass.reserve((size_t) n_visits);
    loop_ad_.visit_core_step.reserve((size_t) n_visits);
    for (int64_t i = 0; i < loop_ad_.core_start; ++i) {
        loop_ad_.visit_phys.push_back(i);
        loop_ad_.visit_pass.push_back(-1);
        loop_ad_.visit_core_step.push_back(-1);
    }
    for (int p = 0; p < T; ++p) {
        for (int64_t i = 0; i < core_len; ++i) {
            loop_ad_.visit_phys.push_back(loop_ad_.core_start + i);
            loop_ad_.visit_pass.push_back(p);
            loop_ad_.visit_core_step.push_back((int) i);
        }
    }
    for (int64_t i = loop_ad_.core_end; i < phys; ++i) {
        loop_ad_.visit_phys.push_back(i);
        loop_ad_.visit_pass.push_back(-1);
        loop_ad_.visit_core_step.push_back(-1);
    }
    // Expand per-layer spec vectors from physical layers to visits, preserving trailing MTP entries
    std::vector<bool> v_rec((size_t) (n_visits + spec_.n_nextn), false);
    std::vector<int64_t> v_kv((size_t) (n_visits + spec_.n_nextn), 0);
    std::vector<bool> v_swa((size_t) (n_visits + spec_.n_nextn), false);
    for (int64_t v = 0; v < n_visits; ++v) {
        const size_t pl = (size_t) loop_ad_.visit_phys[(size_t) v];
        if (pl < spec_.recurrent.size()) v_rec[(size_t) v] = spec_.recurrent[pl];
        if (pl < spec_.n_head_kv.size()) v_kv[(size_t) v] = spec_.n_head_kv[pl];
        if (pl < spec_.swa.size()) v_swa[(size_t) v] = spec_.swa[pl];
    }
    for (int64_t k = 0; k < spec_.n_nextn; ++k) {
        const size_t src = (size_t) (phys + k);
        const size_t dst = (size_t) (n_visits + k);
        if (src < spec_.recurrent.size()) v_rec[dst] = spec_.recurrent[src];
        if (src < spec_.n_head_kv.size()) v_kv[dst] = spec_.n_head_kv[src];
        if (src < spec_.swa.size()) v_swa[dst] = spec_.swa[src];
    }
    spec_.n_layer = n_visits;
    spec_.recurrent = std::move(v_rec);
    spec_.n_head_kv = std::move(v_kv);
    spec_.swa = std::move(v_swa);
    loop_ad_.max_rank = std::max({loop_ad_.entry_rank, loop_ad_.mixer_rank, loop_ad_.lora_rank, 16});
    loop_ad_.active = true;
    return true;
}

bool PlainModel::load_qsa_indexers(const GgufModel* mp, int64_t n_attn, std::string& err) {
    const ModelSpec& s = spec_;
    sparse_qsa_ = false;
    qsa_runtime_on_ = false;
    qsa_bf16_table_ = false;
    qsa_weights_.clear();

    // Parse XESTRATA_QSA_MODE=all|pre_loop|off (default: all)
    qsa_mode_ = QsaMode::All;
    if (const char* mv = strata::env_get("QSA_MODE"); mv != nullptr && mv[0] != '\0') {
        const std::string ms(mv);
        if (ms == "all") qsa_mode_ = QsaMode::All;
        else if (ms == "pre_loop") qsa_mode_ = QsaMode::PreLoop;
        else if (ms == "off") qsa_mode_ = QsaMode::Off;
        else {
            err = "plain model: XESTRATA_QSA_MODE takes all, pre_loop or off (got \"" + ms + "\")";
            return false;
        }
    }
    if (s.arch == ModelArch::SenseNovaLoop) {
        const char* dense = strata::env_get("SENSENOVA_QSA_DENSE");
        if (dense && std::strtol(dense, nullptr, 10) != 0) qsa_mode_ = QsaMode::Off;
    }
    if (qsa_mode_ == QsaMode::Off) return true;

    const int64_t pre_loop_cut = loop_ad_.active ? loop_ad_.core_start : 24;

    if (s.arch == ModelArch::SenseNovaLoop) {
        if (mp == nullptr) return true;
        const GgufModel& m = *mp;
        const char* const names[] = {"q_proj.weight", "k_proj.weight", "q_norm.weight", "k_norm.weight",
                                     "k_block_norm.weight"};
        bool any_indexer = m.meta().get("sensenova_loop.qsa.head_count") != nullptr;
        for (int64_t l = 0; l < s.n_layer; ++l) {
            if (s.recurrent[(size_t) l]) continue;
            const std::string p = "blk." + std::to_string(l) + ".indexer.";
            for (const char* name : names) any_indexer = any_indexer || m.find(p + name) != nullptr;
        }
        if (!any_indexer) return true;
        for (int64_t l = 0; l < s.n_layer; ++l) {
            if (s.recurrent[(size_t) l]) continue;
            const std::string p = "blk." + std::to_string(l) + ".indexer.";
            for (const char* name : names)
                if (!m.find(p + name)) { err = "plain model: missing QSA tensor " + p + name; return false; }
        }
        const struct { const char* key; uint64_t value; } fields[] = {
            {"head_count", 4}, {"key_length", 128}, {"rope_length", 64}, {"block_size", 4}, {"budget", 2048}};
        for (const auto& field : fields) {
            const auto* v = m.meta().get(std::string("sensenova_loop.qsa.") + field.key);
            if (!v || v->type != MetaType::U32 || v->u != field.value) {
                err = std::string("plain model: invalid QSA metadata ") + field.key; return false;
            }
        }
        const auto* dtype = m.meta().get("sensenova_loop.qsa.rope_table_dtype");
        if (!dtype || dtype->type != MetaType::STRING || dtype->s != "bf16") {
            err = "plain model: unsupported QSA rotary table dtype"; return false;
        }
        const auto* hash = m.meta().get("sensenova_loop.qsa.indexer_sha256");
        if (!hash || hash->type != MetaType::STRING || hash->s.size() != 64 ||
            hash->s.find_first_not_of("0123456789abcdef") != std::string::npos) {
            err = "plain model: invalid QSA indexer SHA-256"; return false;
        }
        if (opt_.batch_slots > 0) { err = "plain model: QSA does not yet support --batch"; return false; }
        if (nkv_ != 4) { err = "plain model: QSA requires 4 KV heads (got " + std::to_string(nkv_) + ")"; return false; }
        sparse_qsa_ = true;
        qsa_bf16_table_ = true;
        qsa_runtime_on_ = opt_.qsa_default_set ? opt_.qsa_default : true;
        twindex_indexer_hash_ = twindex_indexer_sha256_gguf(m);
        if (const auto* tw_h = m.meta().get("sensenova_loop.qsa.indexer_sha256");
            tw_h && tw_h->type == MetaType::STRING)
            twindex_extra_hash_ = tw_h->s;
        qsa_weights_.resize((size_t) n_attn);
        for (int64_t l = lb_; l < le_; ++l) {
            const Block& b = blocks_[(size_t) l];
            if (b.recurrent) continue;
            QsaWeights& w = qsa_weights_[(size_t) b.attn];
            const std::string p = "blk." + std::to_string(l) + ".indexer.";
            if (!upload(m, p + "q_proj.weight", w.q, err, true) ||
                !upload(m, p + "k_proj.weight", w.k, err, true) ||
                !upload_f32(m, p + "q_norm.weight", 128, w.q_norm, err) ||
                !upload_f32(m, p + "k_norm.weight", 128, w.k_norm, err) ||
                !upload_f32(m, p + "k_block_norm.weight", 128, w.block_norm, err))
                return false;
            if (w.q.type != kF32 || w.k.type != kF32 || w.q.n_in != s.n_embd || w.k.n_in != s.n_embd ||
                w.q.n_out != 512 || w.k.n_out != 128) {
                err = "plain model: invalid QSA indexer at visit " + std::to_string(l);
                return false;
            }
        }
        return true;
    }

    if (s.arch != ModelArch::Qwen35) return true;

    // Qwen35: prefer external sidecar --qsa-indexer (.safetensors), else check embedded GGUF blk.*.indexer.*
    const bool use_sidecar = !opt_.qsa_indexer.empty();
    bool has_gguf_idx = false;
    if (!use_sidecar && mp != nullptr) {
        for (int64_t l = lb_; l < le_ && !has_gguf_idx; ++l) {
            if (blocks_[(size_t) l].recurrent) continue;
            const std::string p = "blk." + std::to_string(phys_layer_of(l)) + ".indexer.q_proj.weight";
            has_gguf_idx = mp->find(p) != nullptr;
        }
    }
    if (!use_sidecar && !has_gguf_idx) return true;
    if (opt_.batch_slots > 0) { err = "plain model: QSA does not yet support --batch"; return false; }
    if (nkv_ != 4) { err = "plain model: QSA requires 4 KV heads (got " + std::to_string(nkv_) + ")"; return false; }

    auto upload_vec_f32 = [&](const std::vector<float>& v, const float*& out, const std::string& label) -> bool {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, v.size() * sizeof(float))) {
            err = "plain model: no VRAM for " + label;
            return false;
        }
        allocs_.push_back(d);
        if (!strata::gpu::copy(d, v.data(), v.size() * sizeof(float))) {
            err = "plain model: uploading " + label + " failed";
            return false;
        }
        out = static_cast<const float*>(d);
        return true;
    };

    qsa_weights_.resize((size_t) n_attn);
    std::map<int64_t, QsaWeights> by_phys;
    int active_visits = 0;

    if (use_sidecar) {
        try {
            strata::image::SafeTensors st(opt_.qsa_indexer);
            // Collect all unique physical attention layers in ascending order so sidecar SHA-256 matches
            // twindex_indexer_sha256_gguf(m) bit-for-bit across T=1, Looped (T=2/3), pre_loop, and split loads.
            std::vector<int64_t> all_phys;
            for (int64_t l = 0; l < s.n_layer; ++l) {
                if (s.recurrent[(size_t) l]) continue;
                const int64_t pl = phys_layer_of(l);
                if (std::find(all_phys.begin(), all_phys.end(), pl) == all_phys.end()) all_phys.push_back(pl);
            }
            std::sort(all_phys.begin(), all_phys.end());
            auto needs_upload = [&](int64_t pl) {
                if (qsa_mode_ == QsaMode::PreLoop && pl >= pre_loop_cut) return false;
                for (int64_t l = lb_; l < le_; ++l)
                    if (!s.recurrent[(size_t) l] && phys_layer_of(l) == pl) return true;
                return false;
            };
            strata::artifact::manifest_detail::Sha256 hasher;
            for (int64_t pl : all_phys) {
                std::string pfx = "model.language_model.layers." + std::to_string(pl) + ".self_attn._qsa_indexer.";
                if (st.find(pfx + "q_proj.weight") == nullptr)
                    pfx = "model.layers." + std::to_string(pl) + ".self_attn._qsa_indexer.";
                if (st.find(pfx + "q_proj.weight") == nullptr) {
                    err = "plain model: QSA sidecar missing layer " + std::to_string(pl) + " (" + pfx + "q_proj.weight)";
                    return false;
                }
                std::vector<float> qp = st.f32(pfx + "q_proj.weight");
                std::vector<float> kp = st.f32(pfx + "k_proj.weight");
                std::vector<float> qn = st.f32(pfx + "q_norm");
                std::vector<float> kn = st.f32(pfx + "k_norm");
                std::vector<float> kbn = st.f32(pfx + "k_block_norm");
                if ((int64_t) qp.size() != 512 * s.n_embd || (int64_t) kp.size() != 128 * s.n_embd ||
                    qn.size() != 128 || kn.size() != 128 || kbn.size() != 128) {
                    err = "plain model: invalid QSA sidecar tensor shape at layer " + std::to_string(pl);
                    return false;
                }
                // higa2515 safetensors stores zero-centered RMSNorm weights (1 + weight at run time)
                for (float& v : qn) v += 1.0f;
                for (float& v : kn) v += 1.0f;
                for (float& v : kbn) v += 1.0f;
                // Hash in exact GGUF alphabetical suffix order:
                // k_norm.pre_weight, k_norm.weight (=k_block_norm), k_proj.weight, q_norm.weight, q_proj.weight
                hasher.update(reinterpret_cast<const uint8_t*>(kn.data()), kn.size() * sizeof(float));
                hasher.update(reinterpret_cast<const uint8_t*>(kbn.data()), kbn.size() * sizeof(float));
                hasher.update(reinterpret_cast<const uint8_t*>(kp.data()), kp.size() * sizeof(float));
                hasher.update(reinterpret_cast<const uint8_t*>(qn.data()), qn.size() * sizeof(float));
                hasher.update(reinterpret_cast<const uint8_t*>(qp.data()), qp.size() * sizeof(float));
                if (!needs_upload(pl)) continue;
                QsaWeights w;
                const float *qd = nullptr, *kd = nullptr;
                if (!upload_vec_f32(qp, qd, pfx + "q_proj.weight") ||
                    !upload_vec_f32(kp, kd, pfx + "k_proj.weight") ||
                    !upload_vec_f32(qn, w.q_norm, pfx + "q_norm") ||
                    !upload_vec_f32(kn, w.k_norm, pfx + "k_norm") ||
                    !upload_vec_f32(kbn, w.block_norm, pfx + "k_block_norm"))
                    return false;
                w.q = {qd, kF32, (int) s.n_embd, 512};
                w.k = {kd, kF32, (int) s.n_embd, 128};
                by_phys[pl] = w;
            }
            const auto dig = hasher.finish();
            static const char kHex[] = "0123456789abcdef";
            twindex_indexer_hash_.assign(64, '0');
            for (size_t i = 0; i < 32; ++i) {
                twindex_indexer_hash_[2 * i] = kHex[dig[i] >> 4];
                twindex_indexer_hash_[2 * i + 1] = kHex[dig[i] & 0x0fu];
            }
            for (int64_t l = lb_; l < le_; ++l) {
                const Block& b = blocks_[(size_t) l];
                if (b.recurrent) continue;
                const int64_t pl = phys_layer_of(l);
                if (qsa_mode_ == QsaMode::PreLoop && pl >= pre_loop_cut) continue;
                qsa_weights_[(size_t) b.attn] = by_phys.at(pl);
                ++active_visits;
            }
        } catch (const std::exception& e) {
            err = std::string("plain model: loading --qsa-indexer: ") + e.what();
            return false;
        }
    } else {
        // Embedded GGUF indexers (higa2515 Qwen3.8-27B-QSA-GGUF)
        const GgufModel& m = *mp;
        twindex_indexer_hash_ = twindex_indexer_sha256_gguf(m);
        const struct { const char* key; uint64_t value; } opt_fields[] = {
            {"head_count", 4}, {"key_length", 128}, {"top_k", 2048}};
        for (const auto& f : opt_fields) {
            if (const auto* v = m.meta().get(std::string("qwen35.attention.indexer.") + f.key);
                v && v->type == MetaType::U32 && v->u != f.value) {
                err = std::string("plain model: unsupported qwen35 QSA metadata ") + f.key;
                return false;
            }
        }
        for (int64_t l = lb_; l < le_; ++l) {
            const Block& b = blocks_[(size_t) l];
            if (b.recurrent) continue;
            const int64_t pl = phys_layer_of(l);
            if (qsa_mode_ == QsaMode::PreLoop && pl >= pre_loop_cut) continue;
            if (auto it = by_phys.find(pl); it != by_phys.end()) {
                qsa_weights_[(size_t) b.attn] = it->second;
                ++active_visits;
                continue;
            }
            const std::string p = "blk." + std::to_string(pl) + ".indexer.";
            if (m.find(p + "q_proj.weight") == nullptr) {
                err = "plain model: missing embedded QSA tensor " + p + "q_proj.weight";
                return false;
            }
            QsaWeights w;
            // higa2515 GGUF names pre-pooling k_norm as k_norm.pre_weight and post-pooling block norm as k_norm.weight
            const bool higa_names = m.find(p + "k_norm.pre_weight") != nullptr;
            const std::string kn_name = higa_names ? (p + "k_norm.pre_weight") : (p + "k_norm.weight");
            const std::string kbn_name = higa_names ? (p + "k_norm.weight") : (p + "k_block_norm.weight");
            if (!upload(m, p + "q_proj.weight", w.q, err, true) ||
                !upload(m, p + "k_proj.weight", w.k, err, true) ||
                !upload_f32(m, p + "q_norm.weight", 128, w.q_norm, err) ||
                !upload_f32(m, kn_name, 128, w.k_norm, err) ||
                !upload_f32(m, kbn_name, 128, w.block_norm, err))
                return false;
            if (w.q.type != kF32 || w.k.type != kF32 || w.q.n_in != s.n_embd || w.k.n_in != s.n_embd ||
                w.q.n_out != 512 || w.k.n_out != 128) {
                err = "plain model: invalid embedded QSA indexer at layer " + std::to_string(pl);
                return false;
            }
            by_phys[pl] = w;
            qsa_weights_[(size_t) b.attn] = w;
            ++active_visits;
        }
    }

    if (active_visits > 0) {
        sparse_qsa_ = true;
        qsa_bf16_table_ = false;
        qsa_runtime_on_ = opt_.qsa_default_set ? opt_.qsa_default : true;
        std::fprintf(stderr, "xestrata plain: QSA enabled (%s, mode=%s, %d/%lld attention visits, %zu unique layers, "
                             "FP32 RoPE, default=%s, sha256=%.12s)\n",
                     use_sidecar ? "sidecar safetensors" : "embedded GGUF",
                     qsa_mode_ == QsaMode::PreLoop ? "pre_loop" : "all", active_visits, (long long) n_attn,
                     by_phys.size(), qsa_runtime_on_ ? "on" : "off", twindex_indexer_hash_.c_str());
    }
    return true;
}

bool PlainModel::load_loop_adapter(std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HD = s.key_length, NKV = nkv_;
    const int64_t HV = s.ssm_dt_rank, HK = s.ssm_n_group, ZV = s.ssm_d_inner;
    const int64_t C = 2 * HK * s.ssm_d_state + ZV, FS = s.n_ff;
    const int64_t qw = (has_gate_ ? 2 : 1) * NH * HD;
    const int T = loop_ad_.num_passes;
    const int core_len = loop_ad_.core_end - loop_ad_.core_start;

    auto upload_vec = [&](const std::vector<float>& v, const float*& out, const std::string& label) -> bool {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, v.size() * sizeof(float))) {
            err = "plain model: no VRAM for loop adapter tensor " + label;
            return false;
        }
        allocs_.push_back(d);
        if (!strata::gpu::copy(d, v.data(), v.size() * sizeof(float))) {
            err = "plain model: uploading loop adapter tensor " + label + " failed";
            return false;
        }
        out = static_cast<const float*>(d);
        return true;
    };

    try {
        strata::image::SafeTensors st(opt_.loop_ckpt);
        // 1. WorkspaceEntry shared tensors + per-pass pre-folded gs_eff / gm_eff
        const float *we_na = nullptr, *we_ns = nullptr, *we_a = nullptr, *we_b = nullptr;
        const auto* st_ea = st.find("workspace_entry.entry_a");
        if (!st_ea || st_ea->shape.size() != 2 || st_ea->shape[1] != 2 * N) {
            err = "plain model: loop ckpt workspace_entry.entry_a shape mismatch";
            return false;
        }
        const int entry_rank = (int) st_ea->shape[0];
        loop_ad_.entry_rank = entry_rank;
        loop_ad_.max_rank = std::max(loop_ad_.max_rank, entry_rank);
        const std::vector<float> v_na = st.f32("workspace_entry.norm_a.weight");
        const std::vector<float> v_ns = st.f32("workspace_entry.norm_s.weight");
        const std::vector<float> v_ea = st.f32("workspace_entry.entry_a");
        const std::vector<float> v_eb = st.f32("workspace_entry.entry_b");
        if ((int64_t) v_na.size() != N || (int64_t) v_ns.size() != N ||
            (int64_t) v_eb.size() != N * entry_rank) {
            err = "plain model: loop ckpt workspace_entry tensor size mismatch";
            return false;
        }
        if (!upload_vec(v_na, we_na, "workspace_entry.norm_a.weight") ||
            !upload_vec(v_ns, we_ns, "workspace_entry.norm_s.weight") ||
            !upload_vec(v_ea, we_a, "workspace_entry.entry_a") ||
            !upload_vec(v_eb, we_b, "workspace_entry.entry_b"))
            return false;

        const std::vector<float> gs_base = st.f32("workspace_entry.g_state_base");
        const std::vector<float> gm_base = st.f32("workspace_entry.g_mix_base");
        const bool has_we_pass = loop_ad_.per_pass_conditioning && st.find("workspace_entry.g_state_pass") != nullptr;
        std::vector<float> gs_pass, gs_rem, gm_pass, gm_rem;
        int we_nslots = 0;
        if (has_we_pass) {
            we_nslots = (int) st.find("workspace_entry.g_state_pass")->shape[0];
            gs_pass = st.f32("workspace_entry.g_state_pass");
            gs_rem = st.f32("workspace_entry.g_state_rem");
            gm_pass = st.f32("workspace_entry.g_mix_pass");
            gm_rem = st.f32("workspace_entry.g_mix_rem");
        }
        loop_ad_.workspace_entries.resize((size_t) (T - 1));
        for (int p = 1; p < T; ++p) {
            const int p_idx = p - 1, rem_idx = T - 1 - p;
            std::vector<float> gs = gs_base, gm = gm_base;
            if (has_we_pass) {
                const int pi = clamp_loop_slot(p_idx, we_nslots, loop_ad_.max_slot);
                const int ri = clamp_loop_slot(rem_idx, we_nslots, loop_ad_.max_slot);
                for (int64_t d = 0; d < N; ++d) {
                    gs[(size_t) d] += gs_pass[(size_t) pi * (size_t) N + (size_t) d] +
                                      gs_rem[(size_t) ri * (size_t) N + (size_t) d];
                    gm[(size_t) d] += gm_pass[(size_t) pi * (size_t) N + (size_t) d] +
                                      gm_rem[(size_t) ri * (size_t) N + (size_t) d];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            LoopWorkspaceEntryW& we = loop_ad_.workspace_entries[(size_t) (p - 1)];
            we.norm_a = we_na;
            we.norm_s = we_ns;
            we.entry_a = we_a;
            we.entry_b = we_b;
            we.rank = entry_rank;
            if (!upload_vec(gs, we.gs_eff, "workspace_entry.gs_eff") ||
                !upload_vec(gm, we.gm_eff, "workspace_entry.gm_eff"))
                return false;
        }

        // 2. CrossPassMixers: shared (norm, mix_a, mix_b) per step + pre-folded (g_eff, dk_eff) per pass
        loop_ad_.cross_pass_mixers.assign((size_t) (T - 1), std::vector<LoopCrossPassMixerW>((size_t) core_len));
        for (int i = 0; i < core_len; ++i) {
            const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
            const auto* st_ma = st.find(pfx + "mix_a");
            if (!st_ma || st_ma->shape.size() != 2 || st_ma->shape[1] != N) {
                err = "plain model: loop ckpt " + pfx + "mix_a shape mismatch";
                return false;
            }
            const int mrank = (int) st_ma->shape[0];
            loop_ad_.max_rank = std::max(loop_ad_.max_rank, mrank);
            const float *mw_n = nullptr, *mw_a = nullptr, *mw_b = nullptr;
            if (!upload_vec(st.f32(pfx + "norm.weight"), mw_n, pfx + "norm.weight") ||
                !upload_vec(st.f32(pfx + "mix_a"), mw_a, pfx + "mix_a") ||
                !upload_vec(st.f32(pfx + "mix_b"), mw_b, pfx + "mix_b"))
                return false;
            const std::vector<float> g_base = st.f32(pfx + "gamma");
            const std::vector<float> dk_base = st.f32(pfx + "delta_kappa");
            const bool has_mp = loop_ad_.per_pass_conditioning && st.find(pfx + "gamma_pass") != nullptr;
            std::vector<float> g_pass, g_rem, dk_pass, dk_rem;
            int ns = 0;
            if (has_mp) {
                ns = (int) st.find(pfx + "gamma_pass")->shape[0];
                g_pass = st.f32(pfx + "gamma_pass");
                g_rem = st.f32(pfx + "gamma_rem");
                dk_pass = st.f32(pfx + "dkappa_pass");
                dk_rem = st.f32(pfx + "dkappa_rem");
            }
            for (int p = 1; p < T; ++p) {
                const int p_idx = p - 1, rem_idx = T - 1 - p;
                std::vector<float> g = g_base, dk = dk_base;
                if (has_mp) {
                    const int pi = clamp_loop_slot(p_idx, ns, loop_ad_.max_slot);
                    const int ri = clamp_loop_slot(rem_idx, ns, loop_ad_.max_slot);
                    for (int64_t d = 0; d < N; ++d) {
                        g[(size_t) d] += g_pass[(size_t) pi * (size_t) N + (size_t) d] +
                                         g_rem[(size_t) ri * (size_t) N + (size_t) d];
                        dk[(size_t) d] += dk_pass[(size_t) pi * (size_t) N + (size_t) d] +
                                          dk_rem[(size_t) ri * (size_t) N + (size_t) d];
                    }
                }
                LoopCrossPassMixerW& mx = loop_ad_.cross_pass_mixers[(size_t) (p - 1)][(size_t) i];
                mx.norm_w = mw_n;
                mx.mix_a = mw_a;
                mx.mix_b = mw_b;
                mx.rank = mrank;
                if (!upload_vec(g, mx.g_eff, pfx + "g_eff") || !upload_vec(dk, mx.dk_eff, pfx + "dk_eff"))
                    return false;
            }
        }

        // 3. Pre-folded LoRAs for extra core passes (p >= 1) and coda layers (core_end .. core_end + coda_lora_layers - 1)
        std::map<std::string, std::pair<const float*, int>> cached_a;
        int total_loras = 0;
        auto load_lora = [&](const std::string& pfx, int p_idx, int rem_idx, bool per_pass, int64_t expect_in,
                             int64_t expect_out, LoopLoraPair& out) -> bool {
            const std::string ka = pfx + ".lora_a", kb = pfx + ".lora_b";
            const auto* ta = st.find(ka);
            const auto* tb = st.find(kb);
            if (!ta || !tb) return true;
            if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[1] != expect_in ||
                tb->shape[0] != expect_out || ta->shape[0] != tb->shape[1]) {
                err = "plain model: loop LoRA shape mismatch for " + pfx;
                return false;
            }
            const int r = (int) ta->shape[0];
            loop_ad_.max_rank = std::max(loop_ad_.max_rank, r);
            const float* dev_a = nullptr;
            if (auto it = cached_a.find(ka); it != cached_a.end()) {
                dev_a = it->second.first;
            } else {
                if (!upload_vec(st.f32(ka), dev_a, ka)) return false;
                cached_a[ka] = {dev_a, r};
            }
            const float scale = (r > 0 && loop_ad_.lora_alpha > 0.0f) ? (loop_ad_.lora_alpha / (float) r) : 1.0f;
            std::vector<float> gate((size_t) r, 1.0f);
            if (per_pass && p_idx >= 0 && rem_idx >= 0) {
                const std::string kp = pfx + ".pass_delta", kr = pfx + ".rem_delta";
                const auto* tp = st.find(kp);
                const auto* tr = st.find(kr);
                if (tp && tr && tp->shape.size() == 2 && tr->shape.size() == 2 && tp->shape[1] == r &&
                    tr->shape[1] == r) {
                    const int ns = (int) tp->shape[0];
                    const int pi = clamp_loop_slot(p_idx, ns, loop_ad_.max_slot);
                    const int ri = clamp_loop_slot(rem_idx, ns, loop_ad_.max_slot);
                    const std::vector<float> vp = st.f32(kp), vr = st.f32(kr);
                    for (int k = 0; k < r; ++k)
                        gate[(size_t) k] += vp[(size_t) pi * (size_t) r + (size_t) k] +
                                            vr[(size_t) ri * (size_t) r + (size_t) k];
                }
            }
            std::vector<float> b_eff = st.f32(kb);   // [expect_out, r]
            for (int64_t o = 0; o < expect_out; ++o)
                for (int k = 0; k < r; ++k)
                    b_eff[(size_t) o * (size_t) r + (size_t) k] *= gate[(size_t) k] * scale;
            const float* dev_b = nullptr;
            if (!upload_vec(b_eff, dev_b, kb)) return false;
            out = {dev_a, dev_b, r};
            ++total_loras;
            return true;
        };

        loop_ad_.visit_loras.resize((size_t) s.n_layer);
        for (int64_t l = lb_; l < le_; ++l) {
            const int p = loop_ad_.visit_pass[(size_t) l];
            const int step = loop_ad_.visit_core_step[(size_t) l];
            const int64_t pl = loop_ad_.visit_phys[(size_t) l];
            std::string pfx;
            int p_idx = -1, rem_idx = -1;
            bool per_pass = false;
            if (p >= 1 && step >= 0) {
                pfx = "core_steps." + std::to_string(step) + ".layer";
                p_idx = p - 1;
                rem_idx = T - 1 - p;
                per_pass = loop_ad_.per_pass_conditioning;
            } else if (p < 0 && pl >= loop_ad_.core_end && pl < loop_ad_.core_end + loop_ad_.coda_lora_layers) {
                pfx = "coda." + std::to_string(pl - loop_ad_.core_end);
            } else {
                continue;
            }
            BlockLoopLoras& bl = loop_ad_.visit_loras[(size_t) l];
            if (blocks_[(size_t) l].recurrent) {
                if (!load_lora(pfx + ".linear_attn.in_proj_qkv", p_idx, rem_idx, per_pass, N, C, bl.gdn_qkv) ||
                    !load_lora(pfx + ".linear_attn.in_proj_a", p_idx, rem_idx, per_pass, N, HV, bl.gdn_a) ||
                    !load_lora(pfx + ".linear_attn.in_proj_b", p_idx, rem_idx, per_pass, N, HV, bl.gdn_b) ||
                    !load_lora(pfx + ".linear_attn.out_proj", p_idx, rem_idx, per_pass, ZV, N, bl.gdn_out))
                    return false;
            } else {
                if (!load_lora(pfx + ".self_attn.q_proj", p_idx, rem_idx, per_pass, N, qw, bl.attn_q) ||
                    !load_lora(pfx + ".self_attn.k_proj", p_idx, rem_idx, per_pass, N, NKV * HD, bl.attn_k) ||
                    !load_lora(pfx + ".self_attn.v_proj", p_idx, rem_idx, per_pass, N, NKV * HD, bl.attn_v) ||
                    !load_lora(pfx + ".self_attn.o_proj", p_idx, rem_idx, per_pass, NH * HD, N, bl.attn_o))
                    return false;
            }
            if (!load_lora(pfx + ".mlp.up_proj", p_idx, rem_idx, per_pass, N, FS, bl.mlp_up) ||
                !load_lora(pfx + ".mlp.down_proj", p_idx, rem_idx, per_pass, FS, N, bl.mlp_down))
                return false;
        }
        std::fprintf(stderr, "xestrata plain: loaded Looped Qwen3.8 adapter %s (T=%d, core=[%d,%d), visits=%lld, "
                             "%d pre-folded LoRAs, max_slot=%d, cd_omega=%.3f, cd_ref=%s, cd_rms=%d)\n",
                     opt_.loop_ckpt.c_str(), T, loop_ad_.core_start, loop_ad_.core_end, (long long) s.n_layer,
                     total_loras, loop_ad_.max_slot, (double) loop_ad_.cd_omega,
                     loop_ad_.cd_ref_first ? "first" : "prev", loop_ad_.cd_rms_match ? 1 : 0);
    } catch (const std::exception& e) {
        err = std::string("plain model: loading --loop-ckpt: ") + e.what();
        return false;
    }
    return true;
}

bool PlainModel::load_mtp_safetensors(std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HD = s.key_length, NKV = nkv_, FS = s.n_ff;
    const int64_t qw = (has_gate_ ? 2 : 1) * NH * HD;
    try {
        strata::image::SafeTensors st(opt_.mtp_safetensors);
        auto upload_bf16 = [&](const std::string& name, int64_t expect_in, int64_t expect_out, W& w) -> bool {
            const auto* t = st.find(name);
            if (!t || t->dtype != "BF16" || t->shape.size() != 2 || t->shape[0] != expect_out ||
                t->shape[1] != expect_in) {
                err = "plain model: --mtp-safetensors " + name + " missing, not BF16, or shape mismatch";
                return false;
            }
            const std::vector<uint8_t> raw = st.raw_bytes(name);
            void* d = nullptr;
            if (!strata::gpu::alloc_device(&d, raw.size())) {
                err = "plain model: no VRAM for MTP tensor " + name;
                return false;
            }
            allocs_.push_back(d);
            if (!strata::gpu::copy(d, raw.data(), raw.size())) {
                err = "plain model: uploading MTP tensor " + name + " failed";
                return false;
            }
            w = {d, kBF16, (int) expect_in, (int) expect_out};
            weight_at_.push_back(d);
            weight_bytes_.push_back(raw.size());
            return true;
        };
        int folded_norms = 0;
        auto upload_norm = [&](const std::string& name, int64_t expect_n, const float*& out) -> bool {
            std::vector<float> v = st.f32(name);
            if ((int64_t) v.size() != expect_n) {
                err = "plain model: --mtp-safetensors " + name + " size mismatch";
                return false;
            }
            // Per-tensor zero-centered RMSNorm detection (sliderforthewin/Looped-Qwen3.8-27B model-mtp.safetensors
            // stores q_norm, k_norm, and mtp.norm zero-centered while layernorms/pre_fc_norms are 1-centered).
            const float min_v = *std::min_element(v.begin(), v.end());
            if (min_v < 0.0f) {
                for (float& x : v) x += 1.0f;
                ++folded_norms;
            }
            void* d = nullptr;
            if (!strata::gpu::alloc_device(&d, v.size() * sizeof(float))) {
                err = "plain model: no VRAM for MTP norm " + name;
                return false;
            }
            allocs_.push_back(d);
            if (!strata::gpu::copy(d, v.data(), v.size() * sizeof(float))) {
                err = "plain model: uploading MTP norm " + name + " failed";
                return false;
            }
            out = static_cast<const float*>(d);
            return true;
        };

        mtp_.recurrent = false;
        mtp_.swa = false;
        if (!upload_bf16("mtp.fc.weight", 2 * N, N, mtp_eh_) ||
            !upload_norm("mtp.pre_fc_norm_embedding.weight", N, mtp_enorm_) ||
            !upload_norm("mtp.pre_fc_norm_hidden.weight", N, mtp_hnorm_) ||
            !upload_norm("mtp.norm.weight", N, mtp_head_norm_) ||
            !upload_norm("mtp.layers.0.input_layernorm.weight", N, mtp_.attn_norm) ||
            !upload_norm("mtp.layers.0.post_attention_layernorm.weight", N, mtp_.post_norm) ||
            !upload_bf16("mtp.layers.0.self_attn.q_proj.weight", N, qw, mtp_.q) ||
            !upload_bf16("mtp.layers.0.self_attn.k_proj.weight", N, NKV * HD, mtp_.k) ||
            !upload_bf16("mtp.layers.0.self_attn.v_proj.weight", N, NKV * HD, mtp_.v) ||
            !upload_bf16("mtp.layers.0.self_attn.o_proj.weight", NH * HD, N, mtp_.o) ||
            !upload_norm("mtp.layers.0.self_attn.q_norm.weight", HD, mtp_.q_norm) ||
            !upload_norm("mtp.layers.0.self_attn.k_norm.weight", HD, mtp_.k_norm) ||
            !upload_bf16("mtp.layers.0.mlp.gate_proj.weight", N, FS, mtp_.sh_gate) ||
            !upload_bf16("mtp.layers.0.mlp.up_proj.weight", N, FS, mtp_.sh_up) ||
            !upload_bf16("mtp.layers.0.mlp.down_proj.weight", FS, N, mtp_.sh_down))
            return false;
        std::fprintf(stderr, "xestrata plain: loaded external BF16 MTP %s (%d/7 norms +1-folded)\n",
                     opt_.mtp_safetensors.c_str(), folded_norms);
    } catch (const std::exception& e) {
        err = std::string("plain model: loading --mtp-safetensors: ") + e.what();
        return false;
    }
    return true;
}

std::string PlainModel::qsa_scan_profile_report() const {
    if (!qsa_scan_prof_ || qsa_prof_wins_ <= 0 || qsa_prof_win_ <= 0.0) return std::string();
    const double n = (double) qsa_prof_wins_;
    const double sc = qsa_prof_scores_ / n;
    const double tk = qsa_prof_topk_ / n;
    const double scan = sc + tk;
    const double at = qsa_prof_attn_ / n;
    const double win = qsa_prof_win_ / n;
    const double wall = qsa_prof_wall_ms_ / n;
    const double scan_pct = 100.0 * scan / win;
    const double attn_pct = 100.0 * at / win;
    char buf[320];
    if (qsa_scan_prof_events_) {
        std::snprintf(buf, sizeof buf,
                      "qsa scan profile (events): scores %.3f + topk %.3f = scan %.3f ms (%.2f%%), "
                      "attn %.3f ms (%.2f%%) of %.3f ms/win GPU (%.3f ms wall) over %lld windows",
                      sc, tk, scan, scan_pct, at, attn_pct, win, wall, (long long) qsa_prof_wins_);
    } else {
        std::snprintf(buf, sizeof buf,
                      "qsa scan profile (stamps): scores %.2f + topk %.2f = scan %.2f (%.2f%%), "
                      "attn %.2f (%.2f%%) of %.2f M ticks/win (%.3f ms wall) over %lld windows",
                      sc / 1e6, tk / 1e6, scan / 1e6, scan_pct, at / 1e6, attn_pct, win / 1e6, wall,
                      (long long) qsa_prof_wins_);
    }
    return buf;
}

}  // namespace strata::core
