// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/qsa_decode_attn_part3.cpp - qsa_decode_attn.cpp's run_shape for part 3's (HD, GS) pairs
// (STRATA_QSA_SHAPES_3: qsa_decode_attn_parts.hpp), a source of their own so that their compile for every target
// runs beside the other parts'.
#include "qsa_decode_attn_parts.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_qsa_decode_attn_part3
#include "strata/kernels/device_arch_tag.hpp"

namespace strata::kernels::qsa_xe {
#define STRATA_QSA_DEFINE(HD, GS) \
    template <>                                                                                                    \
    void shape<HD, GS>(STRATA_QSA_SHAPE_PARAMS) {                                                                  \
        run_shape<HD, GS>(q, pools, ids, steps, cap, s, scratch, attn, n_q, stride, stream, window, nc, split,       \
                          min_chunk, row_pools, out_m, out_l, q_full, xq);                                           \
    }
STRATA_QSA_SHAPES_3(STRATA_QSA_DEFINE)
#undef STRATA_QSA_DEFINE
}  // namespace strata::kernels::qsa_xe
