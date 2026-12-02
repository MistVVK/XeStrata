// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/mamba2.cpp - Mamba-2 and ReLU^2 shared-expert SYCL kernels (mamba2.hpp).
#include "strata/kernels/mamba2.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/q8_act.hpp"
#include "strata/core/runtime.hpp"
#include "../../prefill/mamba2_chunk.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_mamba2
#include "strata/kernels/device_arch_tag.hpp"

#include <stdexcept>

namespace strata::kernels {
namespace {

sycl::queue& queue_for(void* stream) {
    return core::Runtime::get().stream(stream);
}

struct Relu2Src {
    [[maybe_unused]] static constexpr bool kRows = false;
    const float* in;
    float operator()(int64_t, int64_t c, int j) const { return relu2(in[c * q8act::kBlock + j]); }
};

}  // namespace

size_t mamba2_ssd_scratch_bytes(const Mamba2Params& p) noexcept {
    return prefill::mamba2::ssd_scratch_bytes(p);
}

void mamba2_step(const Mamba2Params& p, const float* proj, const float* conv_w, const float* conv_bias,
                 const float* dt_bias, const float* ssm_a, const float* ssm_d, const float* ssm_norm,
                 float* conv_state, float* ssm_state, float* xbc_buf, float* y_ssm_buf, float* ssd_scratch,
                 float* y_out, uint16_t* y16_out, int64_t T, void* stream) {
    if (T <= 0) return;
    if (p.d_inner <= 0 || p.n_heads <= 0 || p.head_dim <= 0 || p.d_inner != p.n_heads * p.head_dim ||
        p.d_state <= 0 || p.d_state % 32 != 0 || p.d_state > 256 || p.n_groups <= 0 ||
        p.n_heads % p.n_groups != 0 || p.d_inner % p.n_groups != 0 || p.d_conv < 2 || p.d_conv > 16) {
        throw core::DeviceError("mamba2_step: unsupported Mamba-2 geometry");
    }
    auto& q = queue_for(stream);
    prefill::mamba2::launch_conv_silu(q, p, proj, conv_w, conv_bias, conv_state, xbc_buf, T);
    if (T <= prefill::mamba2::kScanThreshold || ssd_scratch == nullptr) {
        prefill::mamba2::launch_scan_seq(q, p, proj, xbc_buf, dt_bias, ssm_a, ssm_d, ssm_state, y_ssm_buf, T);
    } else {
        prefill::mamba2::launch_scan_ssd(q, p, proj, xbc_buf, dt_bias, ssm_a, ssm_d, ssm_state, y_ssm_buf,
                                         ssd_scratch, T);
    }
    const sycl::event e = prefill::mamba2::launch_gated_group_rmsnorm(q, p, proj, y_ssm_buf, ssm_norm, y_out, y16_out, T);
    if (!stream) core::Runtime::get().wait(e, "mamba2_step");
}

void relu2_f32(const float* in, float* out, int64_t n, void* stream) {
    if (n <= 0) return;
    auto& q = queue_for(stream);
    const sycl::event e = q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        out[i] = relu2(in[i]);
    });
    if (!stream) core::Runtime::get().wait(e, "relu2_f32");
}

void relu2_q8_1(const float* in, void* out_q8_1, int64_t n_in, int64_t rows, void* stream) {
    if (rows <= 0 || n_in <= 0) return;
    if (n_in % 32 != 0) throw std::invalid_argument("relu2_q8_1 requires n_in divisible by 32");
    auto& q = queue_for(stream);
    const sycl::event e = q8act::quantize<1, q8act::Ggml>(q, (n_in * rows) / 32, 0, Relu2Src{in},
                                                          q8act::Q8_1{static_cast<uint8_t*>(out_q8_1)});
    if (!stream) core::Runtime::get().wait(e, "relu2_q8_1");
}

}  // namespace strata::kernels
