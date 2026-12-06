<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Developer Tools

English | [日本語](DEVTOOLS.ja.md)

Setup and usage for lints, building `intel/llvm` from source, Ninja / ccache, Podman and OBS packaging environments,
Windows cross builds, Intel SDE (AVX-512 verification), the IGC 2.27-2.30 workaround, the Ubuntu 7.0.0-40+ SVM notice,
and GPU profilers. Tools not packaged by the distribution go under `.lint/` or `.tools/` (gitignored).

> **Contents:** [Lints](#lints) · [intel/llvm from source](#intelllvm-from-source) ·
> [Faster builds (Ninja and ccache)](#faster-builds-ninja-and-ccache) ·
> [Building the packages (Podman and OBS)](#building-the-packages-podman-and-obs) ·
> [Windows cross build](#windows-cross-build) · [Intel SDE (the AVX-512 paths)](#intel-sde-the-avx-512-paths) ·
> [Intel Graphics Compiler (IGC): the GEP simplification of 2.27 to 2.30](#intel-graphics-compiler-igc-the-gep-simplification-of-227-to-230) ·
> [Ubuntu 7.0.0-40+ kernel and xe driver SVM](#ubuntu-700-40-kernel-and-xe-driver-svm) ·
> [GPU profiling](#gpu-profiling)

## Lints

Run `tools/lint/run.sh` from the repository root before committing (no arguments checks files differing from `HEAD`).
Tool configurations live under `tools/lint/`:

| Files | Tools |
| --- | --- |
| C++ / SYCL | Compiler warnings (`strata_warnings`; `-DSTRATA_WERROR=ON` turns them into errors), `clang-tidy` (reads `compile_commands.json` from `build/free` or `XESTRATA_LINT_BUILD`), `cppcheck` |
| Python | `flake8`, `ruff`, `mypy` |
| Shell / CMake | `shellcheck`, `cmake-lint` |
| Markdown | `mdl`, `lychee --offline` |
| Web (CSS / JS / HTML) | `stylelint`, `eslint`, `tidy` |
| All files / licenses / names | `codespell`, `gitleaks`, `tools/license_class.py`, `tools/lint/upstream_name.py`, `reuse lint` |
| `third_party/*/*/patches/` | `tools/lint/patches.py` (applies patches to pinned upstream source and checks changed lines) |

- Third-party trees under `third_party/<area>/<project>/` (excluding XeStrata's `patches/`), community records in
  `bench/XeStrataBenchResults/`, and license texts in `LICENSES/` are kept as received and checked only with `gitleaks`
  and `reuse lint`.
- `tools/lint/patches.py` applies each project's patches in order to its pinned upstream source (default `.tools/`,
  override with `--source PROJECT=PATH`) and checks XeStrata's changed lines. An `upstream commit: <full hash>` line
  marks an unchanged upstream backport (applied, not linted).
- For memory and undefined-behavior bugs, build in a dedicated directory with `-DSTRATA_SANITIZE=address,undefined` and
  run CTest there (host code only; not under Intel SDE).

## intel/llvm from source

`tools/intel_llvm_build.py` builds the pinned `intel/llvm` release (v7.2.1) with `third_party/main/intel-llvm/patches/`
into `.tools/intel-llvm/install/` (Intel oneAPI `icpx` is refused):

```bash
python3 tools/intel_llvm_build.py                   # Linux (HIP / CUDA targets auto-detected)
python3 tools/intel_llvm_build.py --windows         # Windows cross-build SYCL runtime tree
```

- Typical prerequisites (Ubuntu): `git cmake ninja-build g++ lld pkg-config libhwloc-dev libzstd-dev python3` (plus
  `hipcc` and ROCm headers for AMD HIP targets).
- `pkg-config` is required so the Level Zero adapter checks loader versions accurately.

## Faster builds (Ninja and ccache)

Use `-G Ninja` with CMake and enable `ccache`:

- **Single shared cache:** all environments and builds (main tree, worktrees, Windows cross builds, Podman packaging
  containers, shared build containers) share one `ccache` directory (default `~/.cache/ccache`). Do not split separate
  caches for Windows cross builds or individual workers.
- Set `base_dir = $HOME`, `hash_dir = false`, `compiler_check = content`, and `max_size = 40G` in
  `~/.config/ccache/ccache.conf`.
- In Podman packaging builds, mount the host's `~/.cache/ccache` via `XESTRATA_PKG_CCACHE_DIR` directly and pass `-e CCACHE_BASEDIR=/src -e CCACHE_NOHASHDIR=1`. The per-distribution reuse cache (`intel/llvm`, `devlink`, `apt`/`dnf`, `xwin`, `nuget`) can also be unified in one shared directory via `XESTRATA_PKG_CACHE_DIR` (default: `build/pkg-cache`).

## Building the packages (Podman and OBS)

- **Podman (GitHub Releases / Windows 7z):** `tools/package/build.sh` builds in rootless Podman containers (requires
  `podman` and configured `/etc/subuid` / `/etc/subgid`; no GPU passthrough needed; leave `XESTRATA_JOBS` unset).
- **OBS (`home:MistVVKs:xestrata`):** uses `osc` and `python3 tools/package/obs/prepare.py`
  ([BUILD.md](BUILD.md#obs-packages-toolspackageobs)). Keep all `osc` checkouts and staged archives under `build/obs/`.

## Windows cross build

Cross-compile and link `x86_64-pc-windows-msvc` binaries on Linux with `intel/llvm` `clang++` + `lld-link`
(`cmake/toolchain-windows-msvc.cmake`):

1. **lld-link:** `sudo apt install lld-21` (LLVM `lld`)
1. **MSVC CRT and Windows SDK:** fetch into `.tools/xwin` with [xwin](https://github.com/Jake-Shadle/xwin)
   (`--accept-license`; never committed)
1. **Windows intel/llvm tree:** `python3 tools/intel_llvm_build.py --windows`

```bash
cmake -B build/windows -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-windows-msvc.cmake -DSTRATA_LICENSE=contrib
cmake --build build/windows
```

## Intel SDE (the AVX-512 paths)

On development machines without AVX-512, test changes to AVX-512 paths both natively (AVX2) and under **Intel SDE**
emulating Ice Lake (`-icx`, the ISA set `cpu_avx512_ok` requires; local install path in `LOCAL.md`):

- **AVX-512 files (`STRATA_AVX512_FLAGS`):** `src/kernels/cpu/expert.cpp`, `iq_avx512.cpp`, `tq_avx512.cpp`.
- **AVX-512 files (AVX-512F over AVX2):** `bf16_gemm_avx512.cpp`, `vision_cpu_avx512.cpp`.
- **AVX-512 files (function `target` attributes):** `i8_gemm_avx512.cpp` (`avx512f,avx512vnni`), `resize_rows_avx2.cpp`
  (`avx512f,avx512vl,avx512vnni`), `latent_rows.cpp` (`avx512f,avx512bw,avx512vl,avx512vnni`, with scalar fallback on
  non-AVX2 CPUs).
- **Dispatch:** `cpu_avx512_ok` and `cpu_avx512vnni_ok` (`expert_layout.cpp`, from CPUID and XCR0) plus per-component
  selectors (`tq_isa()`, `bf16_gemm_isa()`, `i8_gemm_isa()`, `resize_rows_isa()`, `vision_cpu.cpp`).
  `XESTRATA_FORCE_AVX2=1` forces the AVX2 fallback on AVX-512 hosts.
- **Tests:** `sde64 -icx -- ./build/free/<test>` (`expert_multi_test`, `expert_parity --selftest`,
  `pool_test --selftest`, `cpu_i8_gemm_parity`, `bf16_gemm_parity`, `tq_cpu_parity`, `img_crop_test`, and
  `xestrata-vision` compared against native AVX2). `isa_guard_check` (CTest) inspects the linked kernel library;
  `-DSTRATA_SDE=<sde>` adds `sde_hsw_*`, `sde_adl_*`, and `sde_icx_cpu_i8_gemm_parity` to CTest.
- **Cycle estimates (`llvm-mca`):** SDE checks correctness only. For inner-loop cycle and port-pressure estimates on
  CPUs absent locally, emit assembly with `clang++ -S` using the real build flags and run the distribution's `llvm-mca`
  (`-mcpu=icelake-server`, `sapphirerapids`, `znver4`, `znver5`); this models L1-resident in-core execution only and does
  not replace SDE.

## Intel Graphics Compiler (IGC): the GEP simplification of 2.27 to 2.30

IGC 2.27-2.30 (e.g., Ubuntu 26.04's 2.28.4) can miscompile Xe2 / Xe3 GPU kernels that index one pointer at `xt[N]` and
`xt[k * N]` (`k >= 2`).

- **Kernel rule:** write kernels that compile correctly either way — step a pointer by `N` from the previous read (as in
  `glm5_hc_mean`), or index through one product (`x[(t * HC + s) * N + n]`).
- **Automatic workaround:** on Linux, when IGC 2.27-2.30 meets an Xe2+ GPU, XeStrata automatically sets
  `IGC_EnableGEPSimplification=0` (5-10% slower 1K decode, unchanged at 32K), logs `IGC's GEP simplification is off`,
  reports `igc_workaround` in `/v1/status`, and `xestrata --setup` directs users to Fedora 44 / 45, Podman, or Ubuntu
  HWE kernel + Intel graphics PPA.
- An explicit `IGC_EnableGEPSimplification=1` in the user's environment takes precedence.

## Ubuntu 7.0.0-40+ kernel and xe driver SVM

Ubuntu 26.04 kernel `7.0.0-40` and later backported the writer of `drm/pagemap`'s `moved` flag without its masked
readers, causing refcount warnings, kernel oopses, or silent corruption when the `xe` driver's SVM frees migrated pages.

- **No in-engine workaround:** engine-side mitigations cannot cover every host allocation a GPU faults on (verified and
  abandoned 2026-11-19). Do not add workarounds in XeStrata.
- **Notice only:** on Linux, when `svm_broken_kernel` (`src/core/device.cpp`) and an `xe`-driver GPU are detected, keep
  the startup warning, engine INFO `svm_workaround=<release>`, web UI notice / About text, and `xestrata --setup`
  (`check_svm_kernel` in `setup.py`) recommending `linux-hwe-7.3` (`7.3.0-10.10~26.04.1`+), Fedora 44 / 45
  (`7.2.15` / `7.3.3`+), or Ubuntu `7.0.0-38` and earlier. Containers (Podman / incus) share the host kernel and do not
  avoid the bug.

## GPU profiling

- **Intel GPU:** `intel_gpu_top`, `ze_tracer`, `UR_LOG_LEVEL`
- **AMD GPU:** `rocm-smi`, `rocprofv3`
- **NVIDIA GPU:** `nvidia-smi`, `nsys`, `ncu`
- Keep all measurement records under `<data>/records/`, never in git.
