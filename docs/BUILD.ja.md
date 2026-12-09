<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# XeStrata のビルドとパッケージ

[English](BUILD.md) | 日本語

ソースからの導入（`./setup.sh`）、2 つのビルド方式（`free` / `contrib-llvm`）、OS 依存パッケージ、
`tools/package/build.sh`・OBS（`tools/package/obs/`）・Podman コンテナの仕組みをまとめています。
完成済みパッケージの導入手順は [INSTALL.ja.md](INSTALL.ja.md) を参照してください。

> **目次:** [ソースから入れる](#ソースから入れる) · [ビルド方式（free / contrib-llvm）](#ビルド方式free--contrib-llvm) ·
> [パッケージ](#パッケージ) · [deb と rpm のパッケージ](#deb-と-rpm-のパッケージ) · [Podman](#podman)

## ソースから入れる

1. `git clone https://github.com/MistVVK/XeStrata && cd XeStrata`
1. 下の [パッケージ](#パッケージ) の表に従って必要な OS パッケージを入れます（`setup.sh` は OS パッケージを入れません）。
1. 端末で **`./setup.sh`** を実行します。GPU・RAM・CPU を確認し、SYCL コンパイラ（`dpclang++` 7 以降、未導入なら自動ビルド確認）でエンジンをビルドし、対話設定へ進みます（質問内容は [INSTALL.ja.md](INSTALL.ja.md#xestrata---setup-の流れ) と同じです）。

## ビルド方式（free / contrib-llvm）

CMake オプション `STRATA_LICENSE` で Debian のアーカイブ区分にならった 2 方式を選びます（Intel oneAPI `icpx` は両方式で拒否します）。

| 方式 | `STRATA_LICENSE` | Intel Arc | AMD Radeon | NVIDIA |
| --- | --- | --- | --- | --- |
| **free**（Debian main 相当・自由ソフトウェアのみ） | `free` | XeStrata 独自カーネル | rocBLAS（oneMath） | 対象外 |
| **contrib-llvm**（既定） | `contrib` | oneMKL（導入時） / 独自カーネル | rocBLAS（oneMath） | cuBLAS（oneMath） |

```bash
# free ビルドの例
cmake -B build/free -G Ninja -DSTRATA_LICENSE=free -DCMAKE_CXX_COMPILER=.tools/intel-llvm/install/bin/clang++
cmake --build build/free
ctest --test-dir build/free -j$(nproc) -LE slow

# contrib-llvm ビルドの例
cmake -B build/contrib-llvm -G Ninja -DSTRATA_LICENSE=contrib -DCMAKE_CXX_COMPILER=.tools/intel-llvm/install/bin/clang++
cmake --build build/contrib-llvm
```

- **主な CMake オプション**: `STRATA_CUDA_ARCHS`、`STRATA_HIP_ARCHS`、`STRATA_ONEMKL`、`STRATA_WERROR=ON`、`STRATA_SANITIZE=address,undefined`、`STRATA_PORTABLE=ON`。
- **オフラインビルド対応**: `tools/package/obs/` などのネットワークなし環境向けに、あらかじめ展開したローカルソースディレクトリを指定して外部取得なしでビルドできます。

## パッケージ

ソースビルドや GPU 実行に必要な OS パッケージの概要です（Intel の新しい compute-runtime / IGC が必要な Ubuntu 24.04 / 26.04 では HWE カーネル＋Intel graphics PPA を使用します。`xestrata --setup` が不足パッケージとコマンドを自動案内します）。

| 用途 | Ubuntu / Debian | Fedora | openSUSE | Arch Linux |
| --- | --- | --- | --- | --- |
| ビルド基盤 | `git cmake ninja-build g++ lld pkg-config libhwloc-dev libzstd-dev libblosc2-dev python3-venv` | `git cmake ninja-build gcc-c++ lld pkgconf hwloc-devel libzstd-devel blosc2-devel python3` | `git cmake ninja gcc-c++ lld pkgconf hwloc-devel libzstd-devel blosc2-devel python3` | `git cmake ninja base-devel lld pkgconf hwloc zstd c-blosc2 python` |
| Intel GPU | `intel-opencl-icd` / `libze-intel-gpu1` / `libze1` | `intel-compute-runtime` / `oneapi-level-zero` | `intel-compute-runtime` / `level-zero` | `intel-compute-runtime` / `level-zero-loader` |
| AMD GPU | `rocm-hip-runtime` / `librocblas5` / `libhipblaslt1`（または `/opt/rocm`） | `rocm-hip` / `rocblas` / `hipblaslt` | `rocm-hip` / `rocblas` / `hipblaslt` | `hip-runtime-amd` / `rocblas` / `hipblaslt` |
| NVIDIA GPU（contrib） | NVIDIA ドライバー + `cuda-toolkit` / `libcublas` / `libcudnn` | 同左 | 同左 | 同左 |
| Intel oneMKL（任意・contrib） | Intel oneAPI リポジトリの `intel-oneapi-mkl-sycl-blas` | 同左 | 同左 | 同左 |
| JPEG XL（任意） | `libjxl-tools` | `libjxl-utils` | `libjxl-tools` | `libjxl` |

## deb と rpm のパッケージ

GitHub Releases 向けの `contrib-llvm`（deb / rpm）・Windows 7z・`xestrata-gui` は `tools/package/build.sh` で rootless Podman コンテナ内にビルドします（ホストの永続 ccache フォルダを `XESTRATA_PKG_CCACHE_DIR` に指定し、`XESTRATA_JOBS` は未設定のままにします）。

```bash
export XESTRATA_PKG_CCACHE_DIR="$HOME/.cache/ccache"
tools/package/build.sh ubuntu26.04 cuda13.1   # xestrata-contrib-cuda13.1 (.deb)
tools/package/build.sh ubuntu26.04 cuda12.4   # xestrata-contrib-cuda12.4 (.deb)
tools/package/build.sh fedora44 cuda13.4      # xestrata-contrib-cuda13.4 (.rpm)
tools/package/build.sh fedora45 cuda13.5      # xestrata-contrib-cuda13.5 (.rpm)
tools/package/build.sh ubuntu26.04 gui        # xestrata-gui (.deb)
tools/package/build.sh fedora45 gui           # xestrata-gui (.rpm)
tools/package/build.sh windows cuda12.4       # XeStrata-<版>-windows-x64.7z
```

### パッケージの中身

パッケージ版は Debian 規約に従い `<upstream版>-<XeStrataリビジョン>`（例: `0.2.23-1`、タグ `xe0.2.23-1`）です。

| 内容 | 配置先 |
| --- | --- |
| `xestrata`（`setup.py`）、サーバー、Web UI、ツール、データ、systemd user unit | `/usr/share/xestrata`、`/usr/bin/xestrata`、`/usr/lib/systemd/user/xestrata.service` |
| `xestrata-engine`、`xestrata-image`、`xestrata-vision`、`xestrata-device`、`libsycl.so.9`・UR アダプター・oneMath・AOTriton | `<libdir>/xestrata/engine` |
| `xestrata-gui`（任意・別パッケージ、ディストリビューションの `dotnet-runtime-10.0` に依存） | `/usr/lib/xestrata/launcher/`、`/usr/share/doc/xestrata-gui/` |

- 本体各版は `xestrata-engine` を版付き提供して相互衝突するため、同時に 1 つだけ入ります。`xestrata-gui` は提案（Suggests）のみで、本体は .NET に依存しません。
- GPU ベンダーのドライバーや非自由ライブラリ（oneMKL・cuBLAS・NVIDIA ドライバー）は同梱せず、`BUILD.json` の `runtime` 記録をもとに `xestrata --setup` が不足分を案内します。
- モデル重み・拒否除去 `cvec`・Twindex `.twx` は同梱せず、`setup` が Hugging Face からリビジョン固定・SHA-256 検証付きで取得します。

### OBS のパッケージ（`tools/package/obs/`）

自由ソフトウェア版 **`xestrata-free`**（10 ディストリビューション）と **`xestrata-gui`**（公式 .NET 10 パッケージを持つ 6 ディストリビューション）は、openSUSE Build Service（`home:MistVVKs:xestrata`）でビルド・公開しています（入れ方: [INSTALL.ja.md](INSTALL.ja.md#1-linuxnvidia-gpu-なしobs)）。

- **対象（10 系統・`x86_64`）**: Debian 13、Ubuntu 24.04 / 26.04 / 26.10、Fedora 44 / 45、openSUSE Leap 16.1 / Slowroll / Tumbleweed、Arch Linux。
- **4 パッケージ分割**: オフラインの OBS ワーカーでビルドするため、`xestrata-rocm7-stubs`（Debian 13 / Ubuntu 24.04 向け ROCm 7.2 スタブ、非公開）をビルド専用とし、`xestrata-intel-llvm`（全 10 系統向け `intel/llvm`）・`xestrata-free`・`xestrata-gui` を公開します。
- **ソース準備**: `python3 tools/package/obs/prepare.py --ref <git-ref>` が上流アーカイブ・MIT 版 AOTriton 共有ライブラリ・オフライン NuGet キャッシュ・各形式レシピ（`.spec` / `debian.*` / `PKGBUILD`）を `build/obs/` へ生成します。

## Podman

`container/` の Containerfile と compose ファイルは、Fedora 45 ベースのイメージに Releases の rpm（既定 `contrib-cuda13.5`）と GPU ライブラリ（AMD は RHEL 10 向け ROCm 10.1）を入れて rootless Podman で動かします（利用手順: [INSTALL.ja.md](INSTALL.ja.md#podman)）。

| 環境変数 | 既定 | 意味 |
| --- | --- | --- |
| `XESTRATA_VERSION` | `latest` | リリースタグ（例: `xe0.2.23-1`） |
| `XESTRATA_VARIANT` | `contrib-cuda13.5` | 導入する rpm のバリアント |
| `XESTRATA_NONFREE` | `1` | `0` で oneMKL・cuBLAS・cuDNN を除外 |
| `XESTRATA_ROCM` | `10.1` | AMD 用 ROCm 版（`fedora` で Fedora 7.2） |

- **GPU パススルー**: Intel は `/dev/dri`（`userns_mode: keep-id` + `group_add: keep-groups`）、AMD は `compose.amd.yaml` で `/dev/kfd` を追加、NVIDIA は `compose.nvidia.yaml` で CDI（`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`）を使用します。
- **seccomp（io_uring）**: `container/compose.yaml` は `third_party/main/containers-common/seccomp-io_uring.json` を適用し、Intel GPU 用の io_uring 固定バッファを許可します。
- **手元 rpm・データ共有**: `container/rpm/` に rpm を置くと Releases の代わりにそれを導入します。設定・ログ・モデルはホストと同一パスで共有し、`--data-dir` を使う場合は `container/compose.override.yaml` で同じパスをマウントします。
