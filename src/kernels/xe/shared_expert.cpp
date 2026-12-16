// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/shared_expert.cpp - the Xe port of Strata's src/kernels/cuda/shared_expert.cu: the shared expert
// (h = silu(x W_gate) * (x W_up), then W_down, scaled by the per-token scalar gate sigmoid(x . w)) and the MoE
// block's final combination.  See the CUDA source for the reference and the readings it pins.
//
// The native paths' SwiGLU and sigmoid were CUDA fast-math intrinsics (__fdividef, __expf); here they are the
// precise division and exp.  The scalar gate's warp sums are xor butterflies whose lane 0 adds in the order of
// CUDA's shuffle-down tree and is then broadcast, as CUDA broadcast lane 0.
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/flash_loop_adapter.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/runtime.hpp"
#include "device_caps.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_shared_expert
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <climits>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {


sycl::queue& queue_for(void* stream) {
    auto& queue = core::Runtime::get().stream(stream);
    return queue;
}

size_t round_up(size_t n, size_t b) { return (n + b - 1) / b * b; }

// ggml unary op_silu then the gated multiply, in FP32
void native_swiglu(sycl::queue& q, const float* gate, const float* up, float* out, int n) {
    q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        out[i] = gate[i] / (1.0f + sycl::exp(-gate[i])) * up[i];
    });
}

// the native gate's sigmoid and the row scale in one launch: each work-item takes its row's sigmoid of the raw gate
// and scales four columns where the rows are 16-byte aligned (upstream 822251be)
void sigmoid_scale_rows(sycl::queue& q, float* out, const float* g, int n, int n_tok) {
    if (n % 4 == 0 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
        const int n4 = n / 4;
        auto* out4 = reinterpret_cast<sycl::float4*>(out);
        q.parallel_for(sycl::range<2>((size_t) n_tok, (size_t) n4), [=](sycl::id<2> id) {
            const float gt = 1.0f / (1.0f + sycl::exp(-g[id[0]]));
            out4[id[0] * n4 + id[1]] *= gt;
        });
        return;
    }
    q.parallel_for(sycl::range<2>((size_t) n_tok, (size_t) n), [=](sycl::id<2> id) {
        const float gt = 1.0f / (1.0f + sycl::exp(-g[id[0]]));
        out[id[0] * n + id[1]] *= gt;
    });
}

}  // namespace


bool shared_expert_multi(int n_tok, const float* x, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, bool gate_later, bool g_ready, const void* x_q8_1, int loop_pass,
                         int64_t loop_layer) {
    const bool iqr_all = nw.iqr_gate && nw.iqr_up && nw.iqr_down;
    if (n_tok < 1 || n_tok > kWindowMaxT || !stream ||
        (!iqr_all && (!nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data)) ||
        (iqr_all && (!nw.iqr_xq || !nw.iqr_xs)))
        throw std::invalid_argument("shared_expert_multi: needs 1..16 tokens, native/iqr weights, scratch and a stream");
    namespace fl = strata::kernels::flash_loop;
    const bool has_sh_lora = loop_pass >= 0 && loop_layer >= 0 && fl::adapter().has_sh_lora(loop_pass, loop_layer);
    const bool has_down_lora = has_sh_lora && fl::adapter().has_lora(loop_pass, loop_layer, fl::Target::ShDown);
    auto& q = queue_for(stream);
    if (iqr_all) {
        auto act_mode = [](const iqr::WeightDev& w) {
            return w.form.has_256_group() ? iqr::ActScaleMode::Group256 : iqr::ActScaleMode::Group128;
        };
        const bool have_pre = nw.iqr_in_xq != nullptr && nw.iqr_in_xs != nullptr;
        auto pre_matches = [&](const iqr::WeightDev& w) noexcept -> bool {
            if (!have_pre) return false;
            if (w.form.is_mix_v2() != nw.iqr_in_is_v2) return false;
            if (w.form.is_mix_v2()) {
                return w.form.fwht_block == nw.iqr_in_fwht_block && w.form.xform_id == nw.iqr_in_xform_id;
            }
            return w.form.rotated && w.form.has_256_group() == nw.iqr_in_g256;
        };
        bool scratch_ready = false;
        bool scratch_g256 = false;
        bool scratch_v2 = false;
        int scratch_fwht = 0;
        uint64_t scratch_xform = 0;
        const auto run_iqr_proj = [&](const iqr::WeightDev& w, const float* in_x, int64_t nin, float* y,
                                      int64_t nout, bool allow_pre) {
            if (w.form.is_mix_v2()) {
                if (allow_pre && pre_matches(w)) {
                    iqr::gemm(w, nw.iqr_in_xq, nw.iqr_in_xs, n_tok, y, nout, stream, false, nw.iqr_in_rows_cap);
                    return;
                }
                if (!allow_pre || !scratch_ready || !scratch_v2 || scratch_fwht != w.form.fwht_block ||
                    scratch_xform != w.form.xform_id) {
                    iqr::had_quant_act_v2_i8(in_x, nin, n_tok, (int) nin, w.form.fwht_block, w.xform_smooth_inv,
                                             w.xform_sign, nw.iqr_xq, nw.iqr_xs, stream);
                    scratch_ready = allow_pre;
                    scratch_v2 = true;
                    scratch_fwht = w.form.fwht_block;
                    scratch_xform = w.form.xform_id;
                }
                iqr::gemm(w, nw.iqr_xq, nw.iqr_xs, n_tok, y, nout, stream, false, nw.iqr_xq_rows_cap);
            } else if (w.form.rotated) {
                const bool g256 = w.form.has_256_group();
                if (allow_pre && pre_matches(w)) {
                    iqr::gemm(w, nw.iqr_in_xq, nw.iqr_in_xs, n_tok, y, nout, stream, false, nw.iqr_in_rows_cap);
                    return;
                }
                if (!allow_pre || !scratch_ready || scratch_v2 || scratch_g256 != g256) {
                    iqr::had_quant_act_i8(in_x, nin, n_tok, (int) nin, nw.iqr_xq, nw.iqr_xs, act_mode(w), stream);
                    scratch_ready = allow_pre;
                    scratch_v2 = false;
                    scratch_g256 = g256;
                }
                iqr::gemm(w, nw.iqr_xq, nw.iqr_xs, n_tok, y, nout, stream, false, nw.iqr_xq_rows_cap);
            } else {
                iqr::logits_i8(w, in_x, nin, n_tok, y, nout, stream);
            }
        };
        static const bool pair_on = [] {
            const char* v = strata::env_get("LFUSE_PAIR");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        const bool can_pair_gu = pair_on && nw.iqr_gate->cols == nw.iqr_up->cols &&
                                 nw.iqr_gate->form.same_act_contract(nw.iqr_up->form) &&
                                 (nw.iqr_gate->form.is_mix_v2() || nw.iqr_gate->form.rotated);
        if (can_pair_gu) {
            const int8_t* xq_use = nullptr;
            const float* xs_use = nullptr;
            int rows_cap_use = 0;
            if (pre_matches(*nw.iqr_gate)) {
                xq_use = nw.iqr_in_xq;
                xs_use = nw.iqr_in_xs;
                rows_cap_use = nw.iqr_in_rows_cap;
            } else {
                if (nw.iqr_gate->form.is_mix_v2()) {
                    iqr::had_quant_act_v2_i8(x, n_embd, n_tok, (int) n_embd, nw.iqr_gate->form.fwht_block,
                                             nw.iqr_gate->xform_smooth_inv, nw.iqr_gate->xform_sign, nw.iqr_xq,
                                             nw.iqr_xs, stream);
                } else {
                    iqr::had_quant_act_i8(x, n_embd, n_tok, (int) n_embd, nw.iqr_xq, nw.iqr_xs,
                                          act_mode(*nw.iqr_gate), stream);
                }
                xq_use = nw.iqr_xq;
                xs_use = nw.iqr_xs;
                rows_cap_use = nw.iqr_xq_rows_cap;
            }
            if ((nw.iqr_gate->rows % 128) != 0 && (nw.iqr_up->rows % 128) == 0) {
                iqr::gemm_pair_ex(*nw.iqr_up, *nw.iqr_gate, xq_use, xs_use, n_tok, up, n_ff, 0, gate, n_ff, 0, stream,
                                  rows_cap_use);
            } else {
                iqr::gemm_pair_ex(*nw.iqr_gate, *nw.iqr_up, xq_use, xs_use, n_tok, gate, n_ff, 0, up, n_ff, 0, stream,
                                  rows_cap_use);
            }
        } else {
            run_iqr_proj(*nw.iqr_gate, x, n_embd, gate, n_ff, true);
            run_iqr_proj(*nw.iqr_up, x, n_embd, up, n_ff, true);
        }
        if (has_sh_lora) {
            fl::lora_add(x, (int) n_embd, gate, (int) n_ff, loop_pass, loop_layer, fl::Target::ShGate, n_tok, stream);
            fl::lora_add(x, (int) n_embd, up, (int) n_ff, loop_pass, loop_layer, fl::Target::ShUp, n_tok, stream);
        }
        if (nw.iqr_down->form.is_mix_v2() && !has_down_lora) {
            if (!iqr::gemm_from_gated_had_quant_v2(*nw.iqr_down, gate, up, n_tok, iqr::ActMode::SiLU,
                                                    nw.iqr_down->form.fwht_block, nw.iqr_down->xform_smooth_inv,
                                                    nw.iqr_down->xform_sign, out, n_embd, stream)) {
                iqr::gated_had_quant_v2_i8(gate, up, n_tok, (int) n_ff, iqr::ActMode::SiLU,
                                           nw.iqr_down->form.fwht_block, nw.iqr_down->xform_smooth_inv,
                                           nw.iqr_down->xform_sign, nw.iqr_xq, nw.iqr_xs, nullptr, stream);
                iqr::gemm(*nw.iqr_down, nw.iqr_xq, nw.iqr_xs, n_tok, out, n_embd, stream, false, nw.iqr_xq_rows_cap);
            }
        } else if (!nw.iqr_down->form.is_mix_v2() && nw.iqr_down->form.rotated && !has_down_lora) {
            iqr::gated_had_quant_i8(gate, up, n_tok, (int) n_ff, iqr::ActMode::SiLU, nw.iqr_xq, nw.iqr_xs, nullptr,
                                    act_mode(*nw.iqr_down), stream);
            iqr::gemm(*nw.iqr_down, nw.iqr_xq, nw.iqr_xs, n_tok, out, n_embd, stream, false, nw.iqr_xq_rows_cap);
        } else {
            native_swiglu(q, gate, up, gate, (int) (n_ff * n_tok));
            run_iqr_proj(*nw.iqr_down, gate, n_ff, out, n_embd, false);
            if (has_down_lora)
                fl::lora_add(gate, (int) n_ff, out, (int) n_embd, loop_pass, loop_layer, fl::Target::ShDown, n_tok,
                             stream);
        }
    } else {
        const void* xq = x_q8_1;
        if (xq == nullptr) {
            quantize_q8_1(x, nw.q8_1, (int) n_embd, n_tok, Q81Rule::Decode, stream);
            xq = nw.q8_1;
        }
        // gate and up in one launch where the layout allows (upstream b08cf3e1; STRATA_LFUSE_PAIR=0: two)
        static const bool pair_on = [] {
            const char* v = strata::env_get("LFUSE_PAIR");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        if (!(pair_on && nw.gate_type == nw.up_type &&
              native_mmvq_pair(nw.gate_type, nw.gate_data, nw.up_data, xq, gate, up, (int) n_embd, (int) n_ff, n_tok,
                               stream))) {
            native_mmvq(nw.gate_type, nw.gate_data, xq, gate, (int) n_embd, (int) n_ff, n_tok, stream);
            native_mmvq(nw.up_type, nw.up_data, xq, up, (int) n_embd, (int) n_ff, n_tok, stream);
        }
        if (has_sh_lora) {
            fl::lora_add(x, (int) n_embd, gate, (int) n_ff, loop_pass, loop_layer, fl::Target::ShGate, n_tok, stream);
            fl::lora_add(x, (int) n_embd, up, (int) n_ff, loop_pass, loop_layer, fl::Target::ShUp, n_tok, stream);
        }
        // the SwiGLU and its q8_1 image in one launch (upstream be7889ed); STRATA_VERIFY_QDEDUP=0: two.
        // The down LoRA reads the SwiGLU output in FP32, so its presence keeps the two-launch form.
        static const bool fused_q8 = [] {
            const char* v = strata::env_get("VERIFY_QDEDUP");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        if (fused_q8 && !has_down_lora) {
            native_swiglu_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
        } else {
            native_swiglu(q, gate, up, gate, (int) (n_ff * n_tok));
            quantize_q8_1(gate, nw.q8_1, (int) n_ff, n_tok, Q81Rule::Decode, stream);
        }
        native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
        if (has_down_lora)   // gate holds the SwiGLU output (h) in FP32; the delta is scaled by the scalar gate below
            fl::lora_add(gate, (int) n_ff, out, (int) n_embd, loop_pass, loop_layer, fl::Target::ShDown, n_tok, stream);
    }
    static const bool batch = [] { const char* v = strata::env_get("DEC_BATCH"); return v == nullptr || std::strtol(v, nullptr, 10) != 0; }();
    if (g_ready) {
        // the router's launch computed the raw gates
    } else if (batch && n_tok > 1) {   // one gemv for all rows (outputs identical), the sigmoid in the scale
        bf16_gemv_fp32_mmvf_multi(x, n_embd, gate_inp_bf16, g, 1, n_embd, 1, n_tok, stream);
    } else {
        for (int t = 0; t < n_tok; ++t) bf16_gemv_fp32_mmvf(x + (size_t) t * n_embd, gate_inp_bf16, g + t, n_embd, 1, stream);
    }
    if (gate_later) return true;                             // the combine scales the rows
    sigmoid_scale_rows(q, out, g, (int) n_embd, n_tok);      // g holds the raw gates
    return false;
}

uint64_t shared_expert_scratch_bytes(int64_t n_ff) {
    // gate (n_ff f32) | up (n_ff f32) | q8_0 (n_ff/32*34) | q8k (n_ff/256*292) | g (1 f32), 16-byte aligned
    const uint64_t a = round_up((uint64_t) n_ff * 4, 16);
    const uint64_t q0 = round_up((uint64_t) (n_ff / 32) * 34, 16);
    const uint64_t qk = round_up((uint64_t) (n_ff / 256) * 292, 16);
    return a * 2 + q0 + qk + 32;
}

void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32,
                   const NativeSharedWeights* native) {
    if (n_embd <= 0 || n_ff <= 0) return;
    const bool iqr_gate = native && native->iqr_gate != nullptr;
    const bool iqr_up = native && native->iqr_up != nullptr;
    const bool iqr_down = native && native->iqr_down != nullptr;
    const bool native_gate = !iqr_gate && native && native->gate_data && native_mmvq_supported(native->gate_type);
    const bool native_up = !iqr_up && native && native->up_data && native_mmvq_supported(native->up_type);
    const bool native_down = !iqr_down && native && native->down_data && native_mmvq_supported(native->down_type);
    const bool native_projection = native_gate || native_up || native_down;
    if (!x_f32) throw std::invalid_argument("shared_expert requires the unrounded x_f32 (its scalar gate reads it)");
    if ((iqr_gate || iqr_up || iqr_down) && (!native->iqr_xq || !native->iqr_xs))
        throw std::invalid_argument("shared_expert IQR projections require activation scratch");
    if (native_projection) {
        if (!native->q8_1 || !stream || n_embd > INT_MAX || n_ff > INT_MAX)
            throw std::invalid_argument("shared_expert native projections require scratch, stream and int32 dimensions");
        // Validate every active shape before any kernel is enqueued.
        if (native_gate) native_mmvq_weight_bytes(native->gate_type, (int) n_embd, (int) n_ff);
        if (native_up) native_mmvq_weight_bytes(native->up_type, (int) n_embd, (int) n_ff);
        if (native_down) native_mmvq_weight_bytes(native->down_type, (int) n_ff, (int) n_embd);
    }
    if (scratch == nullptr)
        throw core::DeviceError("shared_expert: scratch is null; the caller owns it (see shared_expert_scratch_bytes)");
    if (!native_down && !iqr_down && down_form.act_kind == 1 && n_ff % 256 != 0)
        throw core::DeviceError("shared_expert: the down weight wants Q8_K but n_ff " + std::to_string(n_ff) +
                                " is not a multiple of 256; Q8_K is structurally impossible here");
    auto& q = queue_for(stream);
    // Every step below is enqueued on the caller's queue without waiting; a null stream waits once at the end.
    void* s = &q;

    uint8_t* p = reinterpret_cast<uint8_t*>(scratch);
    const uint64_t a = round_up((uint64_t) n_ff * 4, 16);
    const uint64_t q0 = round_up((uint64_t) (n_ff / 32) * 34, 16);
    const uint64_t qk = round_up((uint64_t) (n_ff / 256) * 292, 16);
    float* gate = reinterpret_cast<float*>(p);
    float* up = reinterpret_cast<float*>(p + a);
    uint8_t* h_q8_0 = (uint8_t*) (p + a * 2);
    uint8_t* h_q8k = (uint8_t*) (p + a * 2 + q0);
    float* g = reinterpret_cast<float*>(p + a * 2 + q0 + qk);

    // which activation this projection wants, read from its own form (SForm::act_kind)
    auto gemv = [&](const SForm& f, const uint8_t* codes, const float* scales, const float* off,
                    const uint8_t* act80, const uint8_t* actq8k, float* y, int64_t nin, int64_t nout) {
        if (f.code_bits == 2) s2_gemv_q8(act80, codes, scales, y, nin, nout, tpr, s);
        else if (f.act_kind == 1) s_gemv_q8k_split(actq8k, codes, scales, off, y, nin, nout, f, s);
        else s_gemv_q8_0_split(act80, codes, scales, off, y, nin, nout, f, s);
    };

    if (native_gate || native_up) quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, Q81Rule::Decode, s);
    auto act_mode = [](const iqr::WeightDev& w) {
        return w.form.has_256_group() ? iqr::ActScaleMode::Group256 : iqr::ActScaleMode::Group128;
    };
    const bool have_pre = native && native->iqr_in_xq != nullptr && native->iqr_in_xs != nullptr;
    auto pre_matches = [&](const iqr::WeightDev& w) noexcept -> bool {
        if (!have_pre) return false;
        if (w.form.is_mix_v2() != native->iqr_in_is_v2) return false;
        if (w.form.is_mix_v2()) {
            return w.form.fwht_block == native->iqr_in_fwht_block && w.form.xform_id == native->iqr_in_xform_id;
        }
        return w.form.rotated && w.form.has_256_group() == native->iqr_in_g256;
    };
    bool iqr_rot_ready = false;
    bool iqr_rot_g256 = false;
    bool iqr_rot_v2 = false;
    int iqr_rot_fwht = 0;
    uint64_t iqr_rot_xform = 0;
    if (iqr_gate) {
        if (native->iqr_gate->form.is_mix_v2()) {
            if (pre_matches(*native->iqr_gate)) {
                iqr::gemm(*native->iqr_gate, native->iqr_in_xq, native->iqr_in_xs, 1, gate, n_ff, s);
            } else {
                iqr::had_quant_act_v2_i8(x_f32, n_embd, 1, (int) n_embd, native->iqr_gate->form.fwht_block,
                                         native->iqr_gate->xform_smooth_inv, native->iqr_gate->xform_sign,
                                         native->iqr_xq, native->iqr_xs, s);
                iqr_rot_ready = true;
                iqr_rot_v2 = true;
                iqr_rot_fwht = native->iqr_gate->form.fwht_block;
                iqr_rot_xform = native->iqr_gate->form.xform_id;
                iqr::gemm(*native->iqr_gate, native->iqr_xq, native->iqr_xs, 1, gate, n_ff, s);
            }
        } else if (native->iqr_gate->form.rotated) {
            const bool g256 = native->iqr_gate->form.has_256_group();
            if (pre_matches(*native->iqr_gate)) {
                iqr::gemm(*native->iqr_gate, native->iqr_in_xq, native->iqr_in_xs, 1, gate, n_ff, s);
            } else {
                iqr::had_quant_act_i8(x_f32, n_embd, 1, (int) n_embd, native->iqr_xq, native->iqr_xs,
                                      act_mode(*native->iqr_gate), s);
                iqr_rot_ready = true;
                iqr_rot_v2 = false;
                iqr_rot_g256 = g256;
                iqr::gemm(*native->iqr_gate, native->iqr_xq, native->iqr_xs, 1, gate, n_ff, s);
            }
        } else {
            iqr::logits_i8(*native->iqr_gate, x_f32, n_embd, 1, gate, n_ff, s);
        }
    } else if (native_gate) {
        native_mmvq(native->gate_type, native->gate_data, native->q8_1, gate, (int) n_embd, (int) n_ff, 1, s);
    } else {
        gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
    }
    if (iqr_up) {
        if (native->iqr_up->form.is_mix_v2()) {
            if (pre_matches(*native->iqr_up)) {
                iqr::gemm(*native->iqr_up, native->iqr_in_xq, native->iqr_in_xs, 1, up, n_ff, s);
            } else {
                if (!iqr_rot_ready || !iqr_rot_v2 || iqr_rot_fwht != native->iqr_up->form.fwht_block ||
                    iqr_rot_xform != native->iqr_up->form.xform_id) {
                    iqr::had_quant_act_v2_i8(x_f32, n_embd, 1, (int) n_embd, native->iqr_up->form.fwht_block,
                                             native->iqr_up->xform_smooth_inv, native->iqr_up->xform_sign,
                                             native->iqr_xq, native->iqr_xs, s);
                }
                iqr::gemm(*native->iqr_up, native->iqr_xq, native->iqr_xs, 1, up, n_ff, s);
            }
        } else if (native->iqr_up->form.rotated) {
            const bool g256 = native->iqr_up->form.has_256_group();
            if (pre_matches(*native->iqr_up)) {
                iqr::gemm(*native->iqr_up, native->iqr_in_xq, native->iqr_in_xs, 1, up, n_ff, s);
            } else {
                if (!iqr_rot_ready || iqr_rot_v2 || iqr_rot_g256 != g256) {
                    iqr::had_quant_act_i8(x_f32, n_embd, 1, (int) n_embd, native->iqr_xq, native->iqr_xs,
                                          act_mode(*native->iqr_up), s);
                }
                iqr::gemm(*native->iqr_up, native->iqr_xq, native->iqr_xs, 1, up, n_ff, s);
            }
        } else {
            iqr::logits_i8(*native->iqr_up, x_f32, n_embd, 1, up, n_ff, s);
        }
    } else if (native_up) {
        native_mmvq(native->up_type, native->up_data, native->q8_1, up, (int) n_embd, (int) n_ff, 1, s);
    } else {
        gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
    }
    if (iqr_down && native->iqr_down->form.is_mix_v2()) {
        iqr::gated_had_quant_v2_i8(gate, up, 1, (int) n_ff, iqr::ActMode::SiLU, native->iqr_down->form.fwht_block,
                                   native->iqr_down->xform_smooth_inv, native->iqr_down->xform_sign, native->iqr_xq,
                                   native->iqr_xs, nullptr, s);
        iqr::gemm(*native->iqr_down, native->iqr_xq, native->iqr_xs, 1, out, n_embd, s);
    } else if (iqr_down && !native->iqr_down->form.is_mix_v2() && native->iqr_down->form.rotated) {
        iqr::gated_had_quant_i8(gate, up, 1, (int) n_ff, iqr::ActMode::SiLU, native->iqr_xq, native->iqr_xs, nullptr,
                                act_mode(*native->iqr_down), s);
        iqr::gemm(*native->iqr_down, native->iqr_xq, native->iqr_xs, 1, out, n_embd, s);
    } else {
        native_swiglu(q, gate, up, gate, (int) n_ff);

        // down, with the intermediate quantized to the down weight's own activation contract
        if (iqr_down) {
            if (native->iqr_down->form.is_mix_v2()) {
                iqr::had_quant_act_v2_i8(gate, n_ff, 1, (int) n_ff, native->iqr_down->form.fwht_block,
                                         native->iqr_down->xform_smooth_inv, native->iqr_down->xform_sign,
                                         native->iqr_xq, native->iqr_xs, s);
                iqr::gemm(*native->iqr_down, native->iqr_xq, native->iqr_xs, 1, out, n_embd, s);
            } else {
                iqr::logits_i8(*native->iqr_down, gate, n_ff, 1, out, n_embd, s);
            }
        } else if (native_down) {
            quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, Q81Rule::Decode, s);
            native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, s);
        } else if (down_form.act_kind == 1) {
            quantize_q8_K(gate, h_q8k, n_ff, s);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, s);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        }
    }

    // the per-token scalar gate, from the ORIGINAL hidden state, then the multiply
    bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, g, n_embd, 1, s);
    sigmoid_scale_rows(q, out, g, (int) n_embd, 1);
    if (!stream) core::Runtime::get().finish(q);
}

}  // namespace strata::kernels
