// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/kernel_spill.cpp - see include/strata/core/kernel_spill.hpp.
#include "strata/core/kernel_spill.hpp"
#include "strata/core/device.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"

#include <sycl/detail/backend_traits_level_zero.hpp>

#if defined(__has_include)
#if __has_include(<level_zero/ze_api.h>)
#include <level_zero/ze_api.h>
#define STRATA_SPILL_HAVE_ZE_HEADER 1
#endif
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cxxabi.h>
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <set>
#include <string>
#include <vector>

namespace strata::core {
namespace {

bool is_rdna4_arch(const std::string& arch) noexcept { return arch.rfind("gfx120", 0) == 0; }

std::string backend_name(sycl::backend b) {
    switch (b) {
        case sycl::backend::ext_oneapi_level_zero: return "Level Zero";
        case sycl::backend::ext_oneapi_cuda: return "CUDA";
        case sycl::backend::ext_oneapi_hip: return "HIP";
        default: return "other";
    }
}

std::string demangle_kernel_name(const std::string& raw) {
    if (raw.empty()) return "<unnamed>";
#if !defined(_WIN32)
    // SYCL kernel_id::get_name() emits Itanium typeinfo-name symbols starting with "_ZTS".
    // abi::__cxa_demangle expects the encoded type name without the "_ZTS" prefix.
    const std::string target = raw.rfind("_ZTS", 0) == 0 ? raw.substr(4) : raw;
    int status = -1;
    char* demangled = abi::__cxa_demangle(target.c_str(), nullptr, nullptr, &status);
    if (status == 0 && demangled != nullptr) {
        std::string out(demangled);
        std::free(demangled);
        return out;
    }
    std::free(demangled);
#endif
    return raw;
}

void* open_loaded_lib(const char* name, bool allow_load) {
#if defined(_WIN32)
    HMODULE lib = GetModuleHandleA(name);
    if (lib == nullptr && allow_load) lib = LoadLibraryA(name);
    return reinterpret_cast<void*>(lib);
#else
    void* lib = dlopen(name, RTLD_NOW | RTLD_NOLOAD);
    if (lib == nullptr && allow_load) lib = dlopen(name, RTLD_NOW);
    return lib;
#endif
}

void* find_lib_sym(void* lib, const char* sym) {
#if defined(_WIN32)
    return lib != nullptr ? reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), sym)) : nullptr;
#else
    return lib != nullptr ? dlsym(lib, sym) : nullptr;
#endif
}

// ABI-compatible mirror of ze_kernel_properties_t (Level Zero 1.0+), avoiding a build-time dependency on
// <level_zero/ze_api.h> on platforms where the loader headers are not installed (e.g. Windows cross-builds).
struct ZeKernelPropertiesAbi {
    uint32_t stype;
    void* pNext;
    uint32_t numKernelArgs;
    uint32_t requiredGroupSizeX;
    uint32_t requiredGroupSizeY;
    uint32_t requiredGroupSizeZ;
    uint32_t requiredNumSubGroups;
    uint32_t requiredSubgroupSize;
    uint32_t maxSubgroupSize;
    uint32_t maxNumSubgroups;
    uint32_t localMemSize;
    uint32_t privateMemSize;
    uint32_t spillMemSize;
    uint8_t uuid_kid[16];
    uint8_t uuid_mid[16];
};

constexpr uint32_t kZeStypeKernelProperties = 0x1eu;

#if defined(STRATA_SPILL_HAVE_ZE_HEADER)
static_assert(sizeof(ZeKernelPropertiesAbi) == sizeof(ze_kernel_properties_t),
              "ZeKernelPropertiesAbi size mismatch with ze_kernel_properties_t");
static_assert(offsetof(ZeKernelPropertiesAbi, spillMemSize) == offsetof(ze_kernel_properties_t, spillMemSize),
              "ZeKernelPropertiesAbi::spillMemSize offset mismatch");
static_assert(offsetof(ZeKernelPropertiesAbi, privateMemSize) == offsetof(ze_kernel_properties_t, privateMemSize),
              "ZeKernelPropertiesAbi::privateMemSize offset mismatch");
static_assert(offsetof(ZeKernelPropertiesAbi, localMemSize) == offsetof(ze_kernel_properties_t, localMemSize),
              "ZeKernelPropertiesAbi::localMemSize offset mismatch");
#endif

using ZeKernelGetPropertiesFn = int32_t (*)(ze_kernel_handle_t, ZeKernelPropertiesAbi*);

ZeKernelGetPropertiesFn resolve_ze_kernel_get_properties() {
    static const ZeKernelGetPropertiesFn fn = []() -> ZeKernelGetPropertiesFn {
#if defined(_WIN32)
        void* lib = open_loaded_lib("ze_loader.dll", true);
#else
        void* lib = open_loaded_lib("libze_loader.so.1", true);
#endif
        return reinterpret_cast<ZeKernelGetPropertiesFn>(find_lib_sym(lib, "zeKernelGetProperties"));
    }();
    return fn;
}

bool env_val_on(const char* v) {
    if (v == nullptr || *v == '\0') return false;
    std::string s(v);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

}  // namespace

KernelSpillInfo query_kernel_spill(const sycl::kernel& kern, const sycl::device& dev,
                                   const std::string& display_name) {
    KernelSpillInfo info;
    const sycl::backend b = dev.get_backend();
    info.backend = backend_name(b);

    if (!display_name.empty()) {
        info.name = demangle_kernel_name(display_name);
    } else {
        try {
            info.name = demangle_kernel_name(kern.get_info<sycl::info::kernel::function_name>());
        } catch (const std::exception&) {
            info.name = "<unnamed>";
        }
    }

    try {
        info.max_wg_size = kern.get_info<sycl::info::kernel_device_specific::work_group_size>(dev);
    } catch (const std::exception&) {
        info.max_wg_size = 0;
    }

    if (b == sycl::backend::ext_oneapi_level_zero) {
        const auto get_props = resolve_ze_kernel_get_properties();
        if (get_props == nullptr) {
            info.skipped = true;
            return info;
        }
        try {
            const ze_kernel_handle_t zh = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(kern);
            if (zh == nullptr) {
                info.skipped = true;
                return info;
            }
            ZeKernelPropertiesAbi props{};
            props.stype = kZeStypeKernelProperties;
            if (get_props(zh, &props) != 0) {
                info.skipped = true;
                return info;
            }
            info.spill_bytes = static_cast<int64_t>(props.spillMemSize);
            info.private_bytes = static_cast<int64_t>(props.privateMemSize);
            info.local_mem_bytes = static_cast<int64_t>(props.localMemSize);
            // Level Zero v2 UR adapter aliases UR_KERNEL_INFO_NUM_REGS to numKernelArgs, so leave num_regs unknown.
            info.num_regs = -1;
            info.skipped = false;
            return info;
        } catch (const std::exception&) {
            info.skipped = true;
            return info;
        }
    }

    if (b == sycl::backend::ext_oneapi_cuda || b == sycl::backend::ext_oneapi_hip) {
        // In intel/llvm's Unified Runtime adapters:
        // - CUDA maps UR_KERNEL_GROUP_INFO_PRIVATE_MEM_SIZE -> CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        //   and UR_KERNEL_INFO_NUM_REGS -> CU_FUNC_ATTRIBUTE_NUM_REGS.
        // - HIP maps UR_KERNEL_GROUP_INFO_PRIVATE_MEM_SIZE -> HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        //   and UR_KERNEL_INFO_NUM_REGS -> HIP_FUNC_ATTRIBUTE_NUM_REGS.
        bool got_private = false;
        try {
            const size_t priv = kern.get_info<sycl::info::kernel_device_specific::private_mem_size>(dev);
            info.spill_bytes = static_cast<int64_t>(priv);
            info.private_bytes = static_cast<int64_t>(priv);
            got_private = true;
        } catch (const std::exception&) {
            info.spill_bytes = -1;
            info.private_bytes = -1;
        }
        try {
            const uint32_t regs = kern.get_info<sycl::info::kernel_device_specific::ext_codeplay_num_regs>(dev);
            info.num_regs = static_cast<int32_t>(regs);
        } catch (const std::exception&) {
            info.num_regs = -1;
        }
        info.skipped = !got_private;
        return info;
    }

    info.skipped = true;
    return info;
}

KernelSpillInfo query_cuda_function_spill(void* cu_func, const char* name) {
    KernelSpillInfo info;
    info.name = name != nullptr ? demangle_kernel_name(name) : "<unnamed>";
    info.backend = "CUDA";
#if defined(STRATA_CUDA_MEMOP)
    if (cu_func == nullptr) {
        info.skipped = true;
        return info;
    }
    using CuFuncGetAttrFn = int (*)(int*, int, void*);
    static const CuFuncGetAttrFn fn = []() -> CuFuncGetAttrFn {
#if defined(_WIN32)
        void* lib = open_loaded_lib("nvcuda.dll", false);
#else
        void* lib = open_loaded_lib("libcuda.so.1", false);
#endif
        return reinterpret_cast<CuFuncGetAttrFn>(find_lib_sym(lib, "cuFuncGetAttribute"));
    }();
    if (fn == nullptr) {
        info.skipped = true;
        return info;
    }
    // CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1, LOCAL_SIZE_BYTES = 3, NUM_REGS = 4.
    int local_bytes = 0;
    if (fn(&local_bytes, 3, cu_func) != 0) {
        info.skipped = true;
        return info;
    }
    info.spill_bytes = local_bytes;
    info.private_bytes = local_bytes;
    int shared_bytes = 0;
    if (fn(&shared_bytes, 1, cu_func) == 0) info.local_mem_bytes = shared_bytes;
    int regs = 0;
    if (fn(&regs, 4, cu_func) == 0) info.num_regs = regs;
    info.skipped = false;
#else
    (void) cu_func;
    info.skipped = true;
#endif
    return info;
}

KernelSpillInfo query_hip_function_spill(void* hip_func, const char* name) {
    KernelSpillInfo info;
    info.name = name != nullptr ? demangle_kernel_name(name) : "<unnamed>";
    info.backend = "HIP";
    if (hip_func == nullptr) {
        info.skipped = true;
        return info;
    }
    using HipFuncGetAttrFn = int (*)(int*, int, void*);
    static const HipFuncGetAttrFn fn = []() -> HipFuncGetAttrFn {
#if defined(_WIN32)
        void* lib = open_loaded_lib("amdhip64.dll", false);
#else
        void* lib = open_loaded_lib("libamdhip64.so", false);
        if (lib == nullptr) lib = open_loaded_lib("libamdhip64.so.6", false);
        if (lib == nullptr) lib = open_loaded_lib("libamdhip64.so.7", false);
#endif
        return reinterpret_cast<HipFuncGetAttrFn>(find_lib_sym(lib, "hipFuncGetAttribute"));
    }();
    if (fn == nullptr) {
        info.skipped = true;
        return info;
    }
    // HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1, LOCAL_SIZE_BYTES = 3, NUM_REGS = 4.
    int local_bytes = 0;
    if (fn(&local_bytes, 3, hip_func) != 0) {
        info.skipped = true;
        return info;
    }
    info.spill_bytes = local_bytes;
    info.private_bytes = local_bytes;
    int shared_bytes = 0;
    if (fn(&shared_bytes, 1, hip_func) == 0) info.local_mem_bytes = shared_bytes;
    int regs = 0;
    if (fn(&regs, 4, hip_func) == 0) info.num_regs = regs;
    info.skipped = false;
    return info;
}

SpillScanSummary scan_all_kernels_spill(int ordinal, int64_t budget_bytes, const std::string& filter) {
    const int dev_ord = ordinal < 0 ? current_device() : ordinal;
    Runtime& rt = Runtime::at(dev_ord);
    const DeviceInfo dinfo = device_info(dev_ord);

    SpillScanSummary out;
    out.device_name = dinfo.name;
    out.backend = dinfo.backend;
    out.arch = dinfo.arch;
    out.driver_version = dinfo.driver_version;
    out.budget_bytes = budget_bytes;

    const sycl::context& ctx = rt.context();
    const sycl::device& dev = rt.device();

    std::set<std::string> seen_names;
    const std::vector<sycl::kernel_id> ids = sycl::get_kernel_ids();
    out.entries.reserve(ids.size());

    for (const sycl::kernel_id& id : ids) {
        const std::string raw = id.get_name() != nullptr ? std::string(id.get_name()) : std::string();
        const std::string demangled = demangle_kernel_name(raw);
        if (!filter.empty() && demangled.find(filter) == std::string::npos && raw.find(filter) == std::string::npos)
            continue;
        if (!seen_names.insert(raw).second) continue;

        try {
            auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(ctx, {dev}, {id});
            if (!bundle.has_kernel(id, dev)) {
                ++out.skipped;
                continue;
            }
            const sycl::kernel kern = bundle.get_kernel(id);
            KernelSpillInfo info = query_kernel_spill(kern, dev, raw);
            if (info.skipped || info.spill_bytes < 0) {
                ++out.skipped;
                continue;
            }
            ++out.scanned;
            if (info.spill_bytes > 0) ++out.spilling;
            if (info.spill_bytes > out.max_spill_bytes) out.max_spill_bytes = info.spill_bytes;
            if (budget_bytes >= 0 && info.spill_bytes > budget_bytes) ++out.over_budget;
            if (is_rdna4_arch(out.arch) && info.num_regs > 0) {
                info.est_waves_per_simd = rdna4_vgpr_waves_per_simd(info.num_regs);
                const int32_t trim = rdna4_vgpr_cliff_trim(info.num_regs);
                if (trim >= 1 && trim <= 8) ++out.near_vgpr_cliff;
            }
            out.entries.push_back(std::move(info));
        } catch (const std::exception&) {
            // Kernel compiled for another target or unsupported device feature (e.g. XMX/ESIMD on non-Intel).
            ++out.skipped;
        }
    }

    std::sort(out.entries.begin(), out.entries.end(), [](const KernelSpillInfo& a, const KernelSpillInfo& b) {
        if (a.spill_bytes != b.spill_bytes) return a.spill_bytes > b.spill_bytes;
        if (a.private_bytes != b.private_bytes) return a.private_bytes > b.private_bytes;
        if (a.num_regs != b.num_regs) return a.num_regs > b.num_regs;
        return a.name < b.name;
    });
    return out;
}

void print_spill_scan_report(const SpillScanSummary& s, std::FILE* out, bool all_entries) {
    if (out == nullptr) out = stdout;
    std::fprintf(out, "xestrata spill-scan: device=\"%s\" backend=%s%s driver=\"%s\"\n",
                 s.device_name.c_str(), s.backend.c_str(),
                 s.arch.empty() ? "" : (std::string(" arch=") + s.arch).c_str(),
                 s.driver_version.c_str());
    std::fprintf(out, "xestrata spill-scan: scanned=%d skipped=%d spilling=%d max_spill=%lld B",
                 s.scanned, s.skipped, s.spilling, static_cast<long long>(s.max_spill_bytes));
    if (s.budget_bytes >= 0) {
        std::fprintf(out, " budget=%lld B over_budget=%d status=%s\n",
                     static_cast<long long>(s.budget_bytes), s.over_budget,
                     s.over_budget == 0 ? "PASS" : "FAIL");
    } else {
        std::fprintf(out, "\n");
    }
    const bool rdna4 = is_rdna4_arch(s.arch);
    if (rdna4) {
        std::fprintf(out,
                     "xestrata spill-scan: rdna4 vgpr audit (47104 dw/SIMD, granule 24: <=96->16w, 97-120->12w, "
                     "121-144->10w): near_cliff(<=8 VGPR)=%d\n",
                     s.near_vgpr_cliff);
    }

    const size_t limit = all_entries ? s.entries.size()
                                     : std::min<size_t>(s.entries.size(),
                                                        s.spilling > 0 ? static_cast<size_t>(s.spilling) + 5 : 15);
    if (limit == 0) {
        std::fprintf(out, "  (no kernels queried on this device)\n");
        std::fflush(out);
        return;
    }
    std::fprintf(out, "  %-10s %-10s %-8s %-6s %-6s %s\n", "spill_B", "priv_B", "slm_B", "regs", "wg", "kernel");
    for (size_t i = 0; i < limit; ++i) {
        const KernelSpillInfo& e = s.entries[i];
        char slm[16];
        char regs[16];
        char extra[64] = "";
        if (e.local_mem_bytes >= 0) std::snprintf(slm, sizeof slm, "%lld", static_cast<long long>(e.local_mem_bytes));
        else std::snprintf(slm, sizeof slm, "-");
        if (e.num_regs >= 0) std::snprintf(regs, sizeof regs, "%d", e.num_regs);
        else std::snprintf(regs, sizeof regs, "-");
        if (rdna4 && e.est_waves_per_simd > 0) {
            const int32_t trim = rdna4_vgpr_cliff_trim(e.num_regs);
            const int32_t target_w = trim >= 1 ? rdna4_vgpr_waves_per_simd(e.num_regs - trim) : e.est_waves_per_simd;
            if (trim >= 1 && trim <= 8 && target_w > e.est_waves_per_simd) {
                std::snprintf(extra, sizeof extra, " [w/SIMD=%d] [trim %d->%dw]", e.est_waves_per_simd, trim, target_w);
            } else {
                std::snprintf(extra, sizeof extra, " [w/SIMD=%d]", e.est_waves_per_simd);
            }
        }
        const char* mark = (s.budget_bytes >= 0 && e.spill_bytes > s.budget_bytes) ? " [OVER]" : "";
        std::fprintf(out, "  %-10lld %-10lld %-8s %-6s %-6llu %s%s%s\n",
                     static_cast<long long>(e.spill_bytes), static_cast<long long>(e.private_bytes),
                     slm, regs, static_cast<unsigned long long>(e.max_wg_size),
                     e.name.c_str(), mark, extra);
    }
    if (limit < s.entries.size()) {
        std::fprintf(out, "  ... (%zu more zero-spill kernels omitted)\n", s.entries.size() - limit);
    }
    std::fflush(out);
}

bool spill_scan_env_enabled() { return env_val_on(strata::env_get("SPILL_SCAN")); }

bool spill_warn_env_enabled() { return env_val_on(strata::env_get("SPILL_WARN")); }

int64_t spill_budget_from_env() {
    const char* v = strata::env_get("SPILL_BUDGET");
    if (v == nullptr || *v == '\0') return -1;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || n < 0) return -1;
    return static_cast<int64_t>(n);
}

int run_spill_scan(int ordinal, int64_t budget_bytes, const std::string& filter, bool all_entries) {
    const int64_t eff_budget = budget_bytes >= 0 ? budget_bytes : spill_budget_from_env();
    const SpillScanSummary summary = scan_all_kernels_spill(ordinal, eff_budget, filter);
    print_spill_scan_report(summary, stdout, all_entries);
    return (eff_budget >= 0 && summary.over_budget > 0) ? 1 : 0;
}

}  // namespace strata::core
