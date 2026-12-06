<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# 開発に使う道具

[English](DEVTOOLS.md) | 日本語

XeStrata の開発で使うリント、`intel/llvm` のソースビルド、Ninja / ccache、Podman・OBS パッケージ環境、
Windows クロスビルド、Intel SDE（AVX-512 検証）、IGC 2.27〜2.30 ワークアラウンド、Ubuntu 7.0.0-40 以降の SVM 通知、GPU プロファイラをまとめています。
ディストリビューションに無い道具は `.lint/` または `.tools/`（git 管理外）に配置します。

> **目次:** [リント](#リント) · [intel/llvm をソースからビルドする](#intelllvm-をソースからビルドする) ·
> [ビルドを速くする（Ninja と ccache）](#ビルドを速くするninja-と-ccache) · [パッケージのビルド（Podman と OBS）](#パッケージのビルドpodman-と-obs) ·
> [Windows 向けのクロスビルド](#windows-向けのクロスビルド) · [AVX-512 の経路を確かめる Intel SDE](#avx-512-の経路を確かめる-intel-sde) ·
> [Intel Graphics Compiler（IGC）の GEP の簡約（2.27〜2.30）](#intel-graphics-compilerigcの-gep-の簡約227230) ·
> [Ubuntu 7.0.0-40 以降カーネルと xe ドライバの SVM](#ubuntu-700-40-以降カーネルと-xe-ドライバの-svm) · [GPU の測定](#gpu-の測定)

## リント

コミット前にリポジトリ直下から `tools/lint/run.sh`（引数なしで `HEAD` との差分を対象）を実行します。設定は `tools/lint/` にあります。

| 対象 | ツール |
| --- | --- |
| C++ / SYCL | コンパイラ警告（`strata_warnings`、`-DSTRATA_WERROR=ON` でエラー化）、`clang-tidy`（`build/free` または `XESTRATA_LINT_BUILD` の `compile_commands.json` を参照）、`cppcheck` |
| Python | `flake8`、`ruff`、`mypy` |
| Shell / CMake | `shellcheck`、`cmake-lint` |
| Markdown | `mdl`、`lychee --offline` |
| Web（CSS / JS / HTML） | `stylelint`、`eslint`、`tidy` |
| 全体・ライセンス・命名 | `codespell`、`gitleaks`、`tools/license_class.py`、`tools/lint/upstream_name.py`、`reuse lint` |
| `third_party/*/*/patches/` | `tools/lint/patches.py`（上流ソースへ適用して変更行のみ検査） |

- `third_party/<area>/<project>/`（XeStrata の `patches/` を除く）、`bench/XeStrataBenchResults/`、`LICENSES/` は受け取ったまま保持し、`gitleaks` と `reuse lint` のみ掛けます。
- `tools/lint/patches.py` は各プロジェクトの固定版上流ソース（既定 `.tools/`、`--source PROJECT=PATH` で指定可）へパッチを順に適用して XeStrata の変更行を検査します。`upstream commit: <full hash>` のある無改変バックポートは適用のみで検査対象外です。
- メモリ・未定義動作の調査は専用ビルド木で `-DSTRATA_SANITIZE=address,undefined` を付けて CTest を実行します（ホストコードのみ、Intel SDE 下では実行しない）。

## intel/llvm をソースからビルドする

`tools/intel_llvm_build.py` が XeStrata 固定版（v7.2.1）に `third_party/main/intel-llvm/patches/` を当てて `.tools/intel-llvm/install/` へビルドします（Intel oneAPI `icpx` は使用しません）。

```bash
python3 tools/intel_llvm_build.py                   # Linux（free / HIP / CUDA 対応は環境に合わせて自動選択）
python3 tools/intel_llvm_build.py --windows         # Windows クロスビルド用の SYCL ランタイム木
```

- 必要パッケージ例（Ubuntu）: `git cmake ninja-build g++ lld pkg-config libhwloc-dev libzstd-dev python3`（AMD HIP ターゲットには `hipcc`・ROCm ヘッダーも必要）。
- `pkg-config` が無いと Level Zero ローダーの版判定に失敗するため必ず入れてください。

## ビルドを速くする（Ninja と ccache）

CMake には `-G Ninja` を指定し、`ccache` を有効にします。

- **単一キャッシュ統一**: すべての環境・ビルド（本線、worktree、Windows クロス、パッケージ用 Podman コンテナ、共有コンテナ）で 1 つの `ccache` ディレクトリ（既定 `~/.cache/ccache`）を共有します。Windows クロスやワーカー別にキャッシュを分離しません。
- `~/.config/ccache/ccache.conf` に `base_dir = $HOME`、`hash_dir = false`、`compiler_check = content`、`max_size = 40G` を設定します。
- Podman のパッケージビルドではホストの `~/.cache/ccache` を `XESTRATA_PKG_CCACHE_DIR` 経由で直接マウントし、`-e CCACHE_BASEDIR=/src -e CCACHE_NOHASHDIR=1` を渡します。ディストリ別の再利用キャッシュ（`intel/llvm`・`devlink`・`apt`/`dnf`・`xwin`・`nuget`）も `XESTRATA_PKG_CACHE_DIR`（既定 `build/pkg-cache`）で 1 箇所に共有できます。

## パッケージのビルド（Podman と OBS）

- **Podman（GitHub Releases / Windows 7z）**: `tools/package/build.sh` は rootless Podman コンテナ内でビルドします（`sudo apt install podman`、`/etc/subuid`・`/etc/subgid` が設定済みであること。GPU パススルー不要、`XESTRATA_JOBS` は未設定のまま）。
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

開発機が AVX-512 を持たない場合、AVX-512 経路の変更は **Intel SDE** の Ice Lake エミュレーション（`-icx`、`cpu_avx512_ok` が要求する命令群）とネイティブ（AVX2）の両方でテストします（`.tools/sde/` 等に展開、配置は `LOCAL.md`）。

- **対象ファイル（`STRATA_AVX512_FLAGS` 全体）**: `src/kernels/cpu/expert.cpp`、`iq_avx512.cpp`、`tq_avx512.cpp`
- **対象ファイル（AVX2 上の AVX-512F）**: `bf16_gemm_avx512.cpp`、`vision_cpu_avx512.cpp`
- **対象ファイル（関数属性）**: `i8_gemm_avx512.cpp`（`avx512f,avx512vnni`）、`resize_rows_avx2.cpp`（`avx512f,avx512vl,avx512vnni`）、`latent_rows.cpp`（`avx512f,avx512bw,avx512vl,avx512vnni`、非 AVX2 ではスカラーへフォールバック）
- **判定と切り替え**: `cpu_avx512_ok` / `cpu_avx512vnni_ok`（`expert_layout.cpp`、CPUID と XCR0 から判定）および各部品のセレクタ（`tq_isa()`、`bf16_gemm_isa()`、`i8_gemm_isa()`、`resize_rows_isa()`、`vision_cpu.cpp`）。`XESTRATA_FORCE_AVX2=1` で AVX-512 機でも AVX2 へ落とせます。
- **主なテスト**: `sde64 -icx -- ./build/free/<test>`（`expert_multi_test`、`expert_parity --selftest`、`pool_test --selftest`、`cpu_i8_gemm_parity`、`bf16_gemm_parity`、`tq_cpu_parity`、`img_crop_test`、および `xestrata-vision` の AVX2 出力比較）。`isa_guard_check`（CTest）はリンク済みライブラリを検査し、`-DSTRATA_SDE=<sde>` を渡すと CTest に `sde_hsw_*`・`sde_adl_*`・`sde_icx_cpu_i8_gemm_parity` が追加されます。
- **サイクル見積もり（`llvm-mca`）**: SDE は正しさのみ検証します。実機の無い CPU での内部ループのサイクル・ポート圧の見積もりには、ビルドコンパイラの `clang++ -S`（実フラグ付き）出力をディストリビューションの `llvm-mca`（`-mcpu=icelake-server` / `sapphirerapids` / `znver4` / `znver5`）へ渡します（L1 ヒット前提のコア内推定であり、SDE の代替にはなりません）。

## Intel Graphics Compiler（IGC）の GEP の簡約（2.27〜2.30）

IGC 2.27〜2.30（Ubuntu 26.04 の 2.28.4 等）は、Xe2 / Xe3 GPU 向けに同一ポインタの `xt[N]` と `xt[k * N]`（定数 `k >= 2`）を読むカーネルを誤コンパイルすることがあります。

- **カーネルの書き方**: ポインタを前回の読み出しから `N` ずつ進める（`glm5_hc_mean` のように）か、単一の積 `x[(t * HC + s) * N + n]` で添字付けし、どちらのパスでも正しくコンパイルされるようにします。
- **自動回避**: Linux の実行時は IGC 2.27〜2.30 かつ Xe2 以降 GPU を検知すると `IGC_EnableGEPSimplification=0` を自動設定します（1K decode が 5〜10% 低下、32K は変化なし）。起動ログに `IGC's GEP simplification is off`、`/v1/status` に `igc_workaround` を出力し、`xestrata --setup` が Fedora 44 / 45・Podman・または Ubuntu HWE カーネル + Intel graphics PPA を案内します。
- 明示的に `IGC_EnableGEPSimplification=1` を環境変数で設定した場合はそちらが優先されます。

## Ubuntu 7.0.0-40 以降カーネルと xe ドライバの SVM

Ubuntu 26.04 のカーネル `7.0.0-40` 以降では `drm/pagemap` の `moved` フラグ書き込み側のみが取り込まれ、マスク付き読み出し側が欠落しているため、`xe` ドライバの SVM が移動したページの解放時に参照カウント警告・カーネル oops・サイレント破壊が発生します。

- **エンジン側で回避策を入れない**: エンジン内の緩和策では GPU がフォールトする全ホスト確保を覆えないため（2026-11-19 に検証・撤回）、回避コードは追加しません。
- **通知のみ維持**: Linux で対象カーネル（`src/core/device.cpp` の `svm_broken_kernel`）かつ `xe` ドライバ GPU を検知した場合、起動ログ・エンジン INFO（`svm_workaround=<release>`）・Web UI の通知 / About・`xestrata --setup`（`setup.py` の `check_svm_kernel`）で、修正済みカーネル（Ubuntu 26.04 の `linux-hwe-7.3`（`7.3.0-10.10~26.04.1` 以降）、Fedora 44 / 45（7.2.15 / 7.3.3+）、または Ubuntu `7.0.0-38` 以前）への変更を案内します。コンテナ（Podman / incus）もホストカーネル上で動くため回避になりません。

## GPU の測定

- **Intel GPU**: `intel_gpu_top`・`ze_tracer`・`SYCL_PI_TRACE` / `UR_LOG_LEVEL`
- **AMD GPU**: `rocm-smi`・`rocprofv3`
- **NVIDIA GPU**: `nvidia-smi`・`nsys` / `ncu`
- 計測記録はすべてデータフォルダの `records/` に保存し、git には含めません。
