// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the sums in YASAKANI's lnord.cu into shared CPU and GPU functions.
// include/strata/kernels/yskn_sum.hpp - the .yskn products' fixed-point integer sum across 512-groups, in one place
// so the CPU reference (src/artifact/yskn.cpp) and the GPU kernels (src/kernels/xe/yskn.cpp, yskn_mma.cpp) compute
// the same bits: YASAKANI's lnord.cu (each group's activation scale alpha[g] as round(alpha[g] / max(alpha) * 2^24),
// the group's int32 dot times that added in int64, then times max(alpha) * 2^-24 and tau).  Order-invariant across
// workers and row counts, so greedy decode does not vary with window width.
#pragma once

#include "strata/kernels/canon_math.hpp"

#include <cstdint>

namespace strata::kernels::yskn {

constexpr float kFixedScale = 16777216.0f;         // 2^24
constexpr float kInvFixedScale = 5.9604644775390625e-8f;   // 2^-24

/// The factor multiplying each group's alpha[g] into [0, 2^24]; 0 when every alpha is 0
inline float fixed_factor(float alpha_max) { return alpha_max > 0.0f ? kFixedScale / alpha_max : 0.0f; }

/// One group's fixed-point scale (non-negative, at most 2^24): ties to even (canon_math.hpp's round_even)
inline int64_t fixed_scale(float alpha, float factor) {
    const float v = alpha * factor;
    return v > 0.0f ? canon::round_even(v) : 0;
}

/// One group's term added into the int64 accumulator
inline int64_t group_term(int32_t dot, int64_t scale) { return (int64_t) dot * scale; }

/// The output float of a row from its summed int64 accumulator, the activation row's max alpha and the weight row's tau
inline float finish(int64_t acc, float alpha_max, float tau) {
    return (float) acc * (alpha_max * kInvFixedScale) * tau;
}

}  // namespace strata::kernels::yskn
