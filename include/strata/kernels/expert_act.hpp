// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/expert_act.hpp - the routed experts' activations of gate and up besides SwiGLU, for the
// shared products' last step (iq_mmq_grouped_swiglu) and the prompt's SwiGLU step (prefill::mmq::swiglu).
//
// SiTU (Inkling-2-Mini's experts): beta tanh(g / beta) sigmoid(g) times lb tanh(u / lb), beta 4 and lb 25, the
// tanh arguments held to +-15 (inkling2's situ_act, ink_sy_common.h).
#pragma once

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#else
#include <algorithm>
#include <cmath>
#endif

namespace strata::kernels {

enum ExpertAct : int { kActSwiglu = 0, kActSitu = 1, kActRelu2 = 2 };

inline float relu2(float u) {
    const float v = u > 0.0f ? u : 0.0f;
    return v * v;
}

inline float situ(float g, float u, float beta, float linear_beta) {
#if defined(SYCL_LANGUAGE_VERSION)
    const float sig = 1.0f / (1.0f + sycl::exp(-g));
    const float ga = beta * sycl::tanh(sycl::clamp(g / beta, -15.0f, 15.0f)) * sig;
    const float ua = linear_beta * sycl::tanh(sycl::clamp(u / linear_beta, -15.0f, 15.0f));
#else
    const float sig = 1.0f / (1.0f + std::exp(-g));
    const float ga = beta * std::tanh(std::clamp(g / beta, -15.0f, 15.0f)) * sig;
    const float ua = linear_beta * std::tanh(std::clamp(u / linear_beta, -15.0f, 15.0f));
#endif
    return ga * ua;
}

inline float situ(float g, float u) { return situ(g, u, 4.0f, 25.0f); }

}  // namespace strata::kernels
