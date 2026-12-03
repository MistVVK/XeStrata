<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Developer Tools

English | [日本語](DEVTOOLS.ja.md)

Setup and usage for lints, building `intel/llvm` from source, Ninja / ccache, Podman and OBS packaging environments,
Windows cross builds, Intel SDE (AVX-512 verification), the IGC 2.27-2.30 workaround, and GPU profilers.
Tools not packaged by the distribution go under `.lint/` or `.tools/` (gitignored).

> **Contents:** [Lints](#lints) · [intel/llvm from source](#intelllvm-from-source) ·
> [Faster builds (Ninja and ccache)](#faster-builds-ninja-and-ccache) ·
> [Building the packages (Podman and OBS)](#building-the-packages-podman-and-obs) ·
> [Windows cross build](#windows-cross-build) · [Intel SDE (the AVX-512 paths)](#intel-sde-the-avx-512-paths) ·
> [Intel Graphics Compiler (IGC): the GEP simplification of 2.27 to 2.30](#intel-graphics-compiler-igc-the-gep-simplification-of-227-to-230) ·
> [GPU profiling](#gpu-profiling)

## Lints

Run `tools/lint/run.sh` from the repository root before committing (no arguments checks files differing from `HEAD`):

| Files | Tools |
| --- | --- |
| C++ / SYCL | Compiler warnings (`-DSTRATA_WERROR=ON`), `clang-tidy`, `cppcheck` |
| Python | `flake8`, `ruff`, `mypy` |
| Shell / CMake | `shellcheck`, `cmake-lint` |
| Markdown | `mdl`, `lychee --offline` |
| Web (CSS / JS / HTML) | `stylelint`, `eslint`, `tidy` |
| All files / licenses / names | `codespell`, `gitleaks`, `tools/license_class.py`, `tools/lint/upstream_name.py`, `reuse lint` |
| `third_party/*/*/patches/` | `tools/lint/patches.py` (applies patches to pinned upstream source and checks changed lines) |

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

Use `-G Ninja` with CMake and enable `ccache`. To share one cache across worktrees, set `base_dir = $HOME`,
`hash_dir = false`, `compiler_check = content`, and `max_size = 40G` in `~/.config/ccache/ccache.conf`.

## Building the packages (Podman and OBS)

- **Podman (GitHub Releases / Windows 7z):** `tools/package/build.sh` builds in rootless Podman containers (requires
  `podman` and configured `/etc/subuid` / `/etc/subgid`; no GPU passthrough needed).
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

On development machines without AVX-512, test changes to AVX-512 paths (`expert.cpp`, `iq_avx512.cpp`, `tq_avx512.cpp`,
`bf16_gemm_avx512.cpp`, `vision_cpu_avx512.cpp`, `i8_gemm_avx512.cpp`, `resize_rows_avx2.cpp`, `latent_rows.cpp`) both
natively (AVX2) and under **Intel SDE** emulating Ice Lake (`-icx`, installed under `.tools/sde/`):

```bash
.tools/sde/sde64 -icx -- ./build/free/bin/<test-binary>
```

- SDE checks correctness only; use `llvm-mca` for inner-loop cycle and port-pressure estimates.

## Intel Graphics Compiler (IGC): the GEP simplification of 2.27 to 2.30

IGC 2.27-2.30 (e.g., Ubuntu 26.04's 2.28.4) can miscompile Xe2 / Xe3 GPU kernels that index one pointer at `xt[N]` and
`xt[k * N]` (`k >= 2`).

- **Automatic workaround:** on Linux, when IGC 2.27-2.30 meets an Xe2+ GPU, XeStrata automatically sets
  `IGC_EnableGEPSimplification=0` (5-10% slower 1K decode, unchanged at 32K), logs `IGC's GEP simplification is off`,
  reports `igc_workaround` in `/v1/status`, and `xestrata --setup` directs users to Fedora 44 / 45, Podman, or Ubuntu
  HWE kernel + Intel graphics PPA.
- An explicit `IGC_EnableGEPSimplification=1` in the user's environment takes precedence.

## GPU profiling

- **Intel GPU:** `intel_gpu_top`, `ze_tracer`, `UR_LOG_LEVEL`
- **AMD GPU:** `rocm-smi`, `rocprofv3`
- **NVIDIA GPU:** `nvidia-smi`, `nsys`, `ncu`
- Keep all measurement records under `<data>/records/`, never in git.
