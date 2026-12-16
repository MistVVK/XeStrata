// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/kernel_spill.hpp - 3-vendor runtime register spill inspection and budget check (--spill-scan).
//
// Empirical RDNA4 (gfx1200/gfx1201) VGPR occupancy bounds (47104 effective dwords/SIMD, allocation granule 24:
// <=96->16w, 97-120->12w, 121-144->10w) derived from kusuriya-labs/shelf
// (0a70273cc1c2a86bfe54079f9fde51d755da6916, docs/developer/kernel_optimization_and_fusion.md, MIT).
//
// Queries real compiled kernel spill/local-memory usage from the installed GPU driver at runtime across Intel Level
// Zero (zeKernelGetProperties::spillMemSize), NVIDIA CUDA (CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES via SYCL UR), and AMD
// HIP (HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES via SYCL UR).  Zero vendor SDK headers or non-free link dependencies are
// required in free builds.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::core {

struct KernelSpillInfo {
    std::string name;              ///< demangled SYCL kernel name (or raw symbol name)
    std::string backend;           ///< "Level Zero", "CUDA", "HIP", or "other"
    int64_t spill_bytes = -1;      ///< driver-reported spill/local stack bytes (-1: unsupported/unavailable)
    int64_t private_bytes = -1;    ///< per-work-item private memory bytes (-1: unavailable)
    int64_t local_mem_bytes = -1;  ///< work-group local/shared memory bytes (-1: unavailable)
    int32_t num_regs = -1;            ///< registers per work-item/thread (-1: unavailable)
    int32_t est_waves_per_simd = -1;  ///< estimated waves/SIMD from arch VGPR model (-1: N/A)
    uint64_t max_wg_size = 0;         ///< max work-group size on this device
    bool skipped = false;             ///< true when the backend cannot report spill bytes
};

struct SpillScanSummary {
    std::string device_name;
    std::string backend;
    std::string arch;
    std::string driver_version;
    int scanned = 0;               ///< kernels built and queried on this device
    int skipped = 0;               ///< kernels not applicable to this device or unsupported query
    int spilling = 0;              ///< kernels reporting spill_bytes > 0
    int over_budget = 0;           ///< kernels exceeding budget_bytes (when budget_bytes >= 0)
    int near_vgpr_cliff = 0;       ///< kernels within 8 VGPRs above an RDNA4 occupancy boundary
    int64_t max_spill_bytes = 0;
    int64_t budget_bytes = -1;     ///< -1: report only (no pass/fail threshold)
    std::vector<KernelSpillInfo> entries;  ///< sorted by spill_bytes desc, private_bytes desc, name asc
};

/// Empirical RDNA4 (gfx1200/gfx1201) VGPR occupancy constants from kusuriya-labs/shelf.
inline constexpr int32_t kRdna4EffectiveVgprDwordsPerSimd = 47104;
inline constexpr int32_t kRdna4VgprGranule = 24;
inline constexpr int32_t kRdna4MaxWavesPerSimd = 16;
inline constexpr int32_t kRdna4Vgpr16WaveMax = 96;
inline constexpr int32_t kRdna4Vgpr12WaveMax = 120;
inline constexpr int32_t kRdna4Vgpr10WaveMax = 144;

inline constexpr int32_t rdna4_vgpr_waves_per_simd(int32_t num_regs) noexcept {
    if (num_regs <= 0) return -1;
    if (num_regs <= kRdna4Vgpr16WaveMax) return kRdna4MaxWavesPerSimd;
    if (num_regs <= kRdna4Vgpr12WaveMax) return 12;
    if (num_regs <= kRdna4Vgpr10WaveMax) return 10;
    const int32_t alloc = ((num_regs + kRdna4VgprGranule - 1) / kRdna4VgprGranule) * kRdna4VgprGranule;
    return std::max<int32_t>(1, kRdna4EffectiveVgprDwordsPerSimd / (alloc * 32));
}

inline constexpr int32_t rdna4_vgpr_cliff_trim(int32_t num_regs) noexcept {
    if (num_regs <= kRdna4Vgpr16WaveMax) return 0;
    constexpr int32_t kBounds[] = {240, 216, 192, 168, 144, 120, 96};
    for (int32_t b : kBounds) {
        if (num_regs > b) return num_regs - b;
    }
    return 0;
}

/// Query a compiled SYCL kernel on `dev` for its real driver-reported register spill bytes.
/// Unsupported backends safely return spill_bytes == -1 and skipped == true.
KernelSpillInfo query_kernel_spill(const sycl::kernel& kern, const sycl::device& dev,
                                   const std::string& display_name = {});

/// Query a raw native function handle directly (for modules loaded outside SYCL kernel bundles).
/// Safe no-op (spill_bytes == -1, skipped == true) in free builds for CUDA or when the driver loader is absent.
KernelSpillInfo query_cuda_function_spill(void* cu_func, const char* name);
KernelSpillInfo query_hip_function_spill(void* hip_func, const char* name);

/// Scan all SYCL kernel IDs linked into this executable on engine device `ordinal` (-1: current device).
/// `budget_bytes`: >= 0 checks each kernel against this byte budget; -1 is report-only.
/// `filter`: optional case-sensitive substring filter on demangled kernel name.
SpillScanSummary scan_all_kernels_spill(int ordinal = -1, int64_t budget_bytes = -1,
                                        const std::string& filter = {});

/// Print a descending spill report table to `out`. When `all_entries` is false, prints all spilling kernels plus
/// the top summary lines; when true, prints every queried kernel.
void print_spill_scan_report(const SpillScanSummary& summary, std::FILE* out = stdout, bool all_entries = false);

/// Environment helpers (via strata::env_get):
///   XESTRATA_SPILL_SCAN=1      enable startup spill scan
///   XESTRATA_SPILL_BUDGET=N    fail if any kernel exceeds N bytes of spill (>= 0; -1 when unset)
///   XESTRATA_SPILL_WARN=1      emit one-line warning on stderr for each spilling kernel at startup
bool spill_scan_env_enabled();
bool spill_warn_env_enabled();
int64_t spill_budget_from_env();

/// Run spill scan on engine device `ordinal` (-1: current device), print the report, and return 0 when within budget
/// (or budget_bytes < 0), or 1 when any kernel exceeds budget_bytes.
int run_spill_scan(int ordinal = -1, int64_t budget_bytes = -1, const std::string& filter = {},
                   bool all_entries = false);

}  // namespace strata::core
