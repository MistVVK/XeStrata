// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/cuda/i8_gemm_cutlass.hpp - what the SYCL side (i8_gemm.cpp) and CUTLASS's kernel (i8_gemm_cutlass.cu,
// compiled as CUDA) share: the product asked for, and the launch the host side of the CUDA compile works out for it.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cutlass_i8 {

struct Problem {
    const int8_t *x, *w;
    const float *sx, *sw, *bias;
    uint16_t* y;
    int64_t T, N, K, ldy;
    int sm_count = 0;   // runtime CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT (0: conservative fallback)
};

/// Smallest row count accepted by the CUTLASS kernels (`Tiny` 64x128x64 tile covers 64..1023 rows without falling
/// back to cuBLAS int32 + separate scale kernel).
constexpr int64_t kMinRows = 64;
/// Required alignments for K (`kAlignA/B = 16`) and N / ldy (`kAlignC = 8` BF16 elements = 16 bytes).
constexpr int64_t kAlignK = 16;
constexpr int64_t kAlignN = 8;
/// The kernels: strata_i8_gemm_bf16_<k> for k below this (0: Large 128x256, 1: Small 128x128, 2: Tiny 64x128), and
/// strata_i8_gemm_sizes, which writes each one's local memory and parameters' sizes as the device compile has them.
constexpr int kKernels = 3;

struct Launch {
    int kernel;                        // which of the kernels
    unsigned grid[3], threads, smem;   // smem: the dynamic local memory, bytes
    size_t bytes;                      // of params
    alignas(16) unsigned char params[1024];
};

/// The launch for `p` (Y = (X . W^T) * sx[t] * sw[n] + bias[n], BF16): chooses among loaded kernels (`avail_mask`,
/// bit k = kernel k available) using `p.sm_count`; false where no loaded kernel takes the shape.
bool params(const Problem& p, Launch& out, unsigned avail_mask = (1u << kKernels) - 1u);
/// What strata_i8_gemm_sizes writes, as the host compile has it.
void sizes(unsigned* out);

/// The kernel's code for each NVIDIA architecture it was built for (CMake's embedding): sm[i] the architecture
/// (89 for sm_89), image[i] its code (a cubin, or with ptx[i] PTX for that architecture and newer, NUL-ended),
/// size[i] its bytes; count of them.
extern const int count;
extern const int sm[];
extern const bool ptx[];
extern const unsigned char* const image[];
extern const size_t size[];

}  // namespace strata::kernels::cutlass_i8
