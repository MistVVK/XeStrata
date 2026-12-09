<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Building and Packaging XeStrata

English | [日本語](BUILD.ja.md)

Source installation (`./setup.sh`), the two build modes (`free` and `contrib-llvm`), OS package dependencies,
`tools/package/build.sh`, OBS (`tools/package/obs/`), and the Podman container.
For end-user installation instructions, see [INSTALL.md](INSTALL.md).

> **Contents:** [Installing from the source](#installing-from-the-source) ·
> [Build modes (free / contrib-llvm)](#build-modes-free--contrib-llvm) · [Packages](#packages) ·
> [The deb and rpm packages](#the-deb-and-rpm-packages) · [Podman](#podman)

## Installing from the source

1. `git clone https://github.com/MistVVK/XeStrata && cd XeStrata`
1. Install the OS packages listed under [Packages](#packages) below (`setup.sh` does not install OS packages).
1. Run **`./setup.sh`** in a terminal. It checks your GPU, RAM, and CPU, builds the engine with `dpclang++` 7+
   (offering to build `intel/llvm` if missing), and walks through the same interactive prompts as
   [INSTALL.md](INSTALL.md#running-xestrata---setup).

## Build modes (free / contrib-llvm)

The CMake option `STRATA_LICENSE` chooses between two modes named after Debian archive areas (Intel oneAPI `icpx` is
refused in both):

| Mode | `STRATA_LICENSE` | Intel Arc | AMD Radeon | NVIDIA |
| --- | --- | --- | --- | --- |
| **free** (Debian main compatible; free software only) | `free` | XeStrata own kernels | rocBLAS (oneMath) | — |
| **contrib-llvm** (default) | `contrib` | oneMKL (when installed) / own kernels | rocBLAS (oneMath) | cuBLAS (oneMath) |

```bash
# free build
cmake -B build/free -G Ninja -DSTRATA_LICENSE=free -DCMAKE_CXX_COMPILER=.tools/intel-llvm/install/bin/clang++
cmake --build build/free
ctest --test-dir build/free -j$(nproc) -LE slow

# contrib-llvm build
cmake -B build/contrib-llvm -G Ninja -DSTRATA_LICENSE=contrib -DCMAKE_CXX_COMPILER=.tools/intel-llvm/install/bin/clang++
cmake --build build/contrib-llvm
```

- **Key CMake options:** `STRATA_CUDA_ARCHS`, `STRATA_HIP_ARCHS`, `STRATA_ONEMKL`, `STRATA_WERROR=ON`,
  `STRATA_SANITIZE=address,undefined`, and `STRATA_PORTABLE=ON`.
- **Offline builds:** supports offline dependency paths for OBS (`tools/package/obs/`) with no network access.

## Packages

System packages for source builds and GPU runtimes (on Ubuntu 24.04 / 26.04 needing a newer Intel compute-runtime /
IGC, use the HWE kernel with Intel's graphics PPA; `xestrata --setup` prints the exact commands when anything is
missing):

| Role | Ubuntu / Debian | Fedora | openSUSE | Arch Linux |
| --- | --- | --- | --- | --- |
| Build toolchain | `git cmake ninja-build g++ lld pkg-config libhwloc-dev libzstd-dev libblosc2-dev python3-venv` | `git cmake ninja-build gcc-c++ lld pkgconf hwloc-devel libzstd-devel blosc2-devel python3` | `git cmake ninja gcc-c++ lld pkgconf hwloc-devel libzstd-devel blosc2-devel python3` | `git cmake ninja base-devel lld pkgconf hwloc zstd c-blosc2 python` |
| Intel GPU | `intel-opencl-icd` / `libze-intel-gpu1` / `libze1` | `intel-compute-runtime` / `oneapi-level-zero` | `intel-compute-runtime` / `level-zero` | `intel-compute-runtime` / `level-zero-loader` |
| AMD GPU | `rocm-hip-runtime` / `librocblas5` / `libhipblaslt1` (or `/opt/rocm`) | `rocm-hip` / `rocblas` / `hipblaslt` | `rocm-hip` / `rocblas` / `hipblaslt` | `hip-runtime-amd` / `rocblas` / `hipblaslt` |
| NVIDIA GPU (contrib) | NVIDIA driver + `cuda-toolkit` / `libcublas` / `libcudnn` | same | same | same |
| Intel oneMKL (optional, contrib) | `intel-oneapi-mkl-sycl-blas` from Intel oneAPI repo | same | same | same |
| JPEG XL (optional) | `libjxl-tools` | `libjxl-utils` | `libjxl-tools` | `libjxl` |

## The deb and rpm packages

GitHub Releases `contrib-llvm` packages (deb / rpm), the Windows 7z, and `xestrata-gui` are built inside rootless
Podman containers with `tools/package/build.sh` (set `XESTRATA_PKG_CCACHE_DIR` to a persistent host ccache directory,
and leave `XESTRATA_JOBS` unset):

```bash
export XESTRATA_PKG_CCACHE_DIR="$HOME/.cache/ccache"
tools/package/build.sh ubuntu26.04 cuda13.1   # xestrata-contrib-cuda13.1 (.deb)
tools/package/build.sh ubuntu26.04 cuda12.4   # xestrata-contrib-cuda12.4 (.deb)
tools/package/build.sh fedora44 cuda13.4      # xestrata-contrib-cuda13.4 (.rpm)
tools/package/build.sh fedora45 cuda13.5      # xestrata-contrib-cuda13.5 (.rpm)
tools/package/build.sh ubuntu26.04 gui        # xestrata-gui (.deb)
tools/package/build.sh fedora45 gui           # xestrata-gui (.rpm)
tools/package/build.sh windows cuda12.4       # XeStrata-<version>-windows-x64.7z
```

### What the packages hold

Package versions follow `<upstream>-<revision>` (e.g., `0.2.23-1`, tag `xe0.2.23-1`):

| Contents | Location |
| --- | --- |
| `xestrata` (`setup.py`), server, web UI, tools, data, systemd user unit | `/usr/share/xestrata`, `/usr/bin/xestrata`, `/usr/lib/systemd/user/xestrata.service` |
| `xestrata-engine`, `xestrata-image`, `xestrata-vision`, `xestrata-device`, `libsycl.so.9`, UR adapters, oneMath, AOTriton | `<libdir>/xestrata/engine` |
| `xestrata-gui` (optional separate package depending on distro `dotnet-runtime-10.0`) | `/usr/lib/xestrata/launcher/`, `/usr/share/doc/xestrata-gui/` |

- Each main variant provides versioned `xestrata-engine` and conflicts with others so one is installed at a time. Main
  packages only suggest `xestrata-gui` and never depend on .NET.
- Vendor GPU drivers and non-free libraries (oneMKL, cuBLAS, NVIDIA drivers) are never bundled; `xestrata --setup`
  checks `BUILD.json`'s `runtime` entries and shows what to install.
- Model weights, refusal-removal `cvec`, and Twindex `.twx` files are never bundled; setup fetches them from Hugging
  Face with pinned revisions and SHA-256 verification.

### OBS packages (`tools/package/obs/`)

The free-software package **`xestrata-free`** (10 distributions) and **`xestrata-gui`** (6 distributions with official
.NET 10 packages) are built and published on openSUSE Build Service (`home:MistVVKs:xestrata`; installation:
[INSTALL.md](INSTALL.md#1-linux-without-an-nvidia-gpu-obs)).

- **Targets (10, `x86_64`):** Debian 13, Ubuntu 24.04 / 26.04 / 26.10, Fedora 44 / 45, openSUSE Leap 16.1 / Slowroll /
  Tumbleweed, and Arch Linux.
- **Four-package split:** because OBS workers build offline, `xestrata-rocm7-stubs` (ROCm 7.2 stubs for Debian 13 and
  Ubuntu 24.04, unpublished) is build-only, while `xestrata-intel-llvm` (`intel/llvm` for all 10 targets),
  `xestrata-free`, and `xestrata-gui` are published.
- **Staging sources:** `python3 tools/package/obs/prepare.py --ref <git-ref>` stages pinned upstream archives, the MIT
  AOTriton shared library, offline NuGet caches, and `.spec` / `debian.*` / `PKGBUILD` recipes under `build/obs/`.

## Podman

`container/` builds a rootless Fedora 45 image from the release rpm (default `contrib-cuda13.5`) with vendor GPU
libraries (ROCm 10.1 from AMD's RHEL 10 repo for AMD GPUs; usage: [INSTALL.md](INSTALL.md#podman)).

| Variable | Default | Meaning |
| --- | --- | --- |
| `XESTRATA_VERSION` | `latest` | Release tag (e.g., `xe0.2.23-1`) |
| `XESTRATA_VARIANT` | `contrib-cuda13.5` | RPM variant to install |
| `XESTRATA_NONFREE` | `1` | `0` omits oneMKL, cuBLAS, and cuDNN |
| `XESTRATA_ROCM` | `10.1` | AMD ROCm version (`fedora` uses Fedora 7.2) |

- **GPU passthrough:** Intel uses `/dev/dri` (`userns_mode: keep-id`, `group_add: keep-groups`); AMD adds `/dev/kfd`
  via `compose.amd.yaml`; NVIDIA uses CDI via `compose.nvidia.yaml`
  (`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`).
- **seccomp (`io_uring`):** `container/compose.yaml` applies `third_party/main/containers-common/seccomp-io_uring.json`
  so Intel GPU expert arenas can pin buffers with `io_uring`.
- **Local RPM and shared data:** drop an rpm in `container/rpm/` to install it instead of fetching from Releases.
  Configs, logs, and models share host paths; mount custom `--data-dir` paths in `container/compose.override.yaml`.
