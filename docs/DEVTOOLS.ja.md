<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# 開発に使う道具

[English](DEVTOOLS.md) | 日本語

XeStrata の開発で使うリント、`intel/llvm` のソースビルド、Ninja / ccache、Podman・OBS パッケージ環境、
Windows クロスビルド、Intel SDE（AVX-512 検証）、IGC 2.27〜2.30 ワークアラウンド、GPU プロファイラをまとめています。
ディストリビューションに無い道具は `.lint/` または `.tools/`（git 管理外）に配置します。

> **目次:** [リント](#リント) · [intel/llvm をソースからビルドする](#intelllvm-をソースからビルドする) ·
> [ビルドを速くする（Ninja と ccache）](#ビルドを速くするninja-と-ccache) · [パッケージのビルド（Podman と OBS）](#パッケージのビルドpodman-と-obs) ·
> [Windows 向けのクロスビルド](#windows-向けのクロスビルド) · [AVX-512 の経路を確かめる Intel SDE](#avx-512-の経路を確かめる-intel-sde) ·
> [Intel Graphics Compiler（IGC）の GEP の簡約（2.27〜2.30）](#intel-graphics-compilerigcの-gep-の簡約227230) · [GPU の測定](#gpu-の測定)

## リント

コミット前にリポジトリ直下から `tools/lint/run.sh`（引数なしで `HEAD` との差分を対象）を実行します。

| 対象 | ツール |
| --- | --- |
| C++ / SYCL | コンパイラ警告（`-DSTRATA_WERROR=ON`）、`clang-tidy`、`cppcheck` |
| Python | `flake8`、`ruff`、`mypy` |
| Shell / CMake | `shellcheck`、`cmake-lint` |
| Markdown | `mdl`、`lychee --offline` |
| Web（CSS / JS / HTML） | `stylelint`、`eslint`、`tidy` |
| 全体・ライセンス・命名 | `codespell`、`gitleaks`、`tools/license_class.py`、`tools/lint/upstream_name.py`、`reuse lint` |
| `third_party/*/*/patches/` | `tools/lint/patches.py`（上流ソースへ適用して変更行のみ検査） |

## intel/llvm をソースからビルドする

`tools/intel_llvm_build.py` が XeStrata 固定版（v7.2.1）に `third_party/main/intel-llvm/patches/` を当てて `.tools/intel-llvm/install/` へビルドします（Intel oneAPI `icpx` は使用しません）。

```bash
python3 tools/intel_llvm_build.py                   # Linux（free / HIP / CUDA 対応は環境に合わせて自動選択）
python3 tools/intel_llvm_build.py --windows         # Windows クロスビルド用の SYCL ランタイム木
```

- 必要パッケージ例（Ubuntu）: `git cmake ninja-build g++ lld pkg-config libhwloc-dev libzstd-dev python3`（AMD HIP ターゲットには `hipcc`・ROCm ヘッダーも必要）。
- `pkg-config` が無いと Level Zero ローダーの版判定に失敗するため必ず入れてください。

## ビルドを速くする（Ninja と ccache）

CMake には `-G Ninja` を指定し、`ccache` を有効にします。複数 worktree でキャッシュを共有するため、`~/.config/ccache/ccache.conf` に `base_dir = $HOME`、`hash_dir = false`、`compiler_check = content`、`max_size = 40G` を設定します。

## パッケージのビルド（Podman と OBS）

- **Podman（GitHub Releases / Windows 7z）**: `tools/package/build.sh` は rootless Podman コンテナ内でビルドします（`sudo apt install podman`、`/etc/subuid`・`/etc/subgid` が設定済みであること。GPU パススルー不要）。
- **OBS（`home:MistVVKs:xestrata`）**: `osc`（`sudo apt install osc` 等）と `python3 tools/package/obs/prepare.py` を使用します（[BUILD.ja.md](BUILD.ja.md#obs-のパッケージtoolspackageobs)）。`osc` のチェックアウトと生成物はすべて `build/obs/` 以下に置きます。

## Windows 向けのクロスビルド

Linux 上から `intel/llvm` の `clang++` + `lld-link` で `x86_64-pc-windows-msvc` をリンクまでビルドします（`cmake/toolchain-windows-msvc.cmake`）。

1. **lld-link**: `sudo apt install lld-21`（LLVM `lld`）
1. **MSVC CRT / Windows SDK**: [xwin](https://github.com/Jake-Shadle/xwin) で `.tools/xwin` へ展開（`--accept-license`、リポジトリには入れない）
1. **Windows 用 intel/llvm 木**: `python3 tools/intel_llvm_build.py --windows`

```bash
cmake -B build/windows -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-windows-msvc.cmake -DSTRATA_LICENSE=contrib
cmake --build build/windows
```

## AVX-512 の経路を確かめる Intel SDE

開発機が AVX-512 を持たない場合、AVX-512 経路（`expert.cpp`・`iq_avx512.cpp`・`tq_avx512.cpp`・`bf16_gemm_avx512.cpp`・`vision_cpu_avx512.cpp`・`i8_gemm_avx512.cpp`・`resize_rows_avx2.cpp`・`latent_rows.cpp`）の変更は **Intel SDE** の Ice Lake エミュレーション（`-icx`）とネイティブ（AVX2）の両方でテストします（`.tools/sde/` に展開）。

```bash
.tools/sde/sde64 -icx -- ./build/free/bin/<テスト実行ファイル>
```

- SDE は正しさのみ検証します。内部ループのサイクル・ポート圧の見積もりには `llvm-mca` を併用します。

## Intel Graphics Compiler（IGC）の GEP の簡約（2.27〜2.30）

IGC 2.27〜2.30（Ubuntu 26.04 の 2.28.4 等）は、Xe2 / Xe3 GPU 向けに同一ポインタの `xt[N]` と `xt[k * N]`（定数 `k >= 2`）を読むカーネルを誤コンパイルすることがあります。

- **自動回避**: Linux の実行時は IGC 2.27〜2.30 かつ Xe2 以降 GPU を検知すると `IGC_EnableGEPSimplification=0` を自動設定します（1K decode が 5〜10% 低下、32K は変化なし）。起動ログに `IGC's GEP simplification is off`、`/v1/status` に `igc_workaround` を出力し、`xestrata --setup` が Fedora 44 / 45・Podman・または Ubuntu HWE カーネル + Intel graphics PPA を案内します。
- 明示的に `IGC_EnableGEPSimplification=1` を環境変数で設定した場合はそちらが優先されます。

## GPU の測定

- **Intel GPU**: `intel_gpu_top`・`ze_tracer`・`SYCL_PI_TRACE` / `UR_LOG_LEVEL`
- **AMD GPU**: `rocm-smi`・`rocprofv3`
- **NVIDIA GPU**: `nvidia-smi`・`nsys` / `ncu`
- 計測記録はすべてデータフォルダの `records/` に保存し、git には含めません。
