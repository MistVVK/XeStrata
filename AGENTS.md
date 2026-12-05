<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Notes for coding agents

The concise rules every change follows. Setup and tool reference live in [docs/DEVTOOLS.md](docs/DEVTOOLS.md); machine-local facts live in `LOCAL.md`.

## LOCAL.md: this machine's facts (read it first, keep it current)

`LOCAL.md` in the repository root (gitignored) holds fixed facts about this machine and its peers, and nothing else holds them.

- Read it before running any build, test, measurement, container, or remote command (including acquiring the measuring lock).
- Put host names, users, IP addresses, containers, paths (`<data>`, models, toolchains, venvs), PCI addresses, missing tools, and machine quirks in `LOCAL.md` only (naming GPU/CPU models is fine everywhere). Other files point there (`<data>: LOCAL.md`); scripts take values from env/args.
- Write in Japanese, current facts only; update in the same turn when a fact changes. Do not record transient state (disk/tmp usage, model inventories, temporary processes, work logs); put session records in `<data>/records/`.

## Verification gates: dev vs milestone

Do not over-check ordinary `dev` commits, and do not re-run identical greedy benchmarks already recorded. Mark anything not run `unverified`.

| Change scope | Ordinary `dev` landing (required minimum) | Milestone / pre-release (`/release` step 1) |
| --- | --- | --- |
| C++ / SYCL | Build & test **affected targets/CTest** (`ctest -R <pat>` or `-LE slow`) in `contrib-llvm` and `free` (offload `free` to `xestrata-ROCm10` when convenient); compile **touched `.obj` only** in Windows cross build (`build/win`, 0 new warnings); run on NVIDIA GPU if NVIDIA device code changed | Full 3-mode links (`free`, `contrib-llvm`, Windows cross, `-DSTRATA_WERROR=ON`), full `ctest -j$(nproc)` (`slow` included), 3-maker GPUs (B70, RTX 4070, RX 9060 XT), iGPU smoke test, Windows runtime check |
| Memory / XMX / plain-engine speed path | Add targeted check **once** on small config (`XESTRATA_VRAM_LIMIT_MIB=8192 XESTRATA_MAX_ALLOC_MIB=4096 XESTRATA_NO_XMX=1`, fewer CPU threads) and/or a plain model (`Qwen3.6-35B-A3B` / `Ornith-1.5`) when those paths changed | Covered above |
| AVX-512 paths | Run affected tests natively (AVX2) and under Intel SDE `-icx` ([docs/DEVTOOLS.md](docs/DEVTOOLS.md#intel-sde-the-avx-512-paths)) | Covered above |
| Python / Launcher / Docs only | Skip C++ builds & CTest; run `python -m unittest` (`<data>/venv`) for Python, `dotnet test launcher/Tests` + `python tools/launcher_i18n.py` for launcher | Full Python + launcher test suites |
| Every commit | `tools/lint/run.sh` (diff from `HEAD`, 0 new findings) + `reuse lint` | Full `reuse lint` |

## One computing engine for every model (the most important rule)

All models (image DiTs/VAEs/text encoders/upscalers, Qwen3.8/Qwen4 engine, and `PlainModel`) share one compute stack (`flash_attn`, `prefill::Gemm`, `iq_mmq`, `i8_gemm`, `dit_rows.hpp`, `rms_norm_rows`, `qk_norm_rope.hpp`, KV appends, activation quantization, tiles, VRAM budget, warm-up).

- Put speed-ups in shared parts, on by default on every capable device (not opt-in, not model-private copies).
- Dispatch from device capabilities, never model name or family.
- Build new models on shared parts; add missing roles there. Keep a separate implementation only if measured slower on the shared one (record numbers in a comment).
- Opt-in env vars (off by default) are only for paths that alter outputs beyond model checks or are not faster across the three GPU makers; state which in a comment.
- Verify shared-part changes on affected model families (images: byte match or visual; LLMs: KL/parity; speed across available GPUs).

### Two engines, one set of capabilities

`src/program/generate.cpp` (Qwen3.8/Qwen4 & Gyro packs) and the plain engine (`src/program/plain_generate.cpp`, `src/core/plain_model.cpp`) share the same capabilities.

- Implement features, fixes, speed paths, and engine options once in shared modules (`src/core/`, `src/kernels/`, `src/prefill/`, `serve/`) and wire both engines in the same work (including upstream ports).
- Keep only architecture-specific features in `kQwen38Only` (`src/program/option_scope.cpp`: PLE, QSA, separate MTP pack); any new option in `generate.cpp` goes into the plain engine or that list.

## Hardware independence (the first rule)

XeStrata runs on any Intel Arc GPU (with or without XMX), any AVX2 x86-64 CPU, AMD GPUs (ROCm), and NVIDIA GPUs (`contrib-llvm`).

- Select paths from runtime hardware reports only: CPUID bits (`cpu_avx512_ok`), device matrix combinations, sub-group sizes, GRF modes, local memory, VRAM size, and max allocation. Never branch on vendor string, model number, device ID, or product name.
- Derive sizes and thresholds (tiles, chunks, ring slots, caches, threads, reserves, spin bounds) from those reports at runtime. Empirical constants must be measured across Intel/NVIDIA/AMD GPUs with a smaller-device fallback and a comment stating where measured and what they depend on.
- Check optional device features (XMX, large GRF, SYCL extensions) before use, with a working fallback.

## Operating systems: Linux (main) and Windows

Linux is primary; Windows (`x86_64-pc-windows-msvc`) is cross-compiled with `intel/llvm` `clang++` + `lld-link` ([docs/DEVTOOLS.md](docs/DEVTOOLS.md#windows-cross-build)).

- Keep OS-specific host code in `src/platform/` or paired `#if defined(_WIN32)` branches.

### setup and its entries: the same features

`setup.py` (with `chat.py` and `tools/image/install.py`) owns all setup logic; `setup.sh`, packaged `xestrata`, Windows `xestrata-cli.exe`, and the GUI launcher (`launcher/`: `xestrata.exe` / `xestrata-gui`) are thin entry points only.

- Feature parity across all entries on Linux and Windows is mandatory: never add a feature to one entry or to `setup.py` without exposing it through every entry. CLI entries forward `setup.py` arguments and subcommands (`chat`, `images`, `gui`) verbatim.
- Define user options once in `OPTIONS` in `setup.py` (single source for CLI, prompts, `--describe`, defaults, and `launcher/Gui/Fields.fs`); add translations to launcher catalogs (`setup.<name>.*`, verified by `tools/launcher_i18n.py`). Changes to non-`OPTIONS` prompts update `launcher/` in the same commit.
- On Linux, `xestrata-gui` is an optional separate package (the only one depending on the distro's .NET 10 runtime, never bundled; no `xestrata-cli` on Linux; `xestrata gui` prints install instructions if absent).

## Free and non-free builds (Debian main)

`STRATA_LICENSE` selects `free` (DFSG-free only, Debian `main`, built with `intel/llvm` DPC++ 7+ / `libsycl 9`) or `contrib-llvm` (default; `STRATA_LICENSE=contrib`, adds CUDA target / cuBLAS / oneMKL). Call them `free` and `contrib-llvm` in prose/commits (`build/free`, `build/contrib-llvm`). Intel oneAPI `icpx` is refused in both modes.

| Mode | Dense GEMM (`src/prefill/gemm.cpp`): Intel Arc | AMD | NVIDIA |
| --- | --- | --- | --- |
| `free` | XeStrata's own kernels | rocBLAS | — |
| `contrib-llvm` | oneMKL | rocBLAS | cuBLAS |

- `free` must always build, run, and pass tests without non-free libraries or `third_party/nonfree/` (slower is fine, broken is not). Nothing outside NVIDIA paths may require `contrib-llvm`.
- Only changes built and tested with `intel/llvm` in both `free` and `contrib-llvm` modes and complying with hardware independence go in; non-compliant code is treated as reference only and rewritten.

## Licenses

XeStrata's code and the combined work are `LGPL-3.0-or-later` (`COPYING.LESSER`, `COPYING`); `NOTICE` carries the GPLv3 section 7 additional permission for vendor math/runtime libraries. Full table and contribution terms: [CONTRIBUTING.md](CONTRIBUTING.md#licenses).

- Every file starts with its [REUSE](https://reuse.software) SPDX header (or is covered in `REUSE.toml`), checked by `tools/license_class.py` (`--fix` rewrites) and `reuse lint`:
- **XeStrata own**: `LGPL-3.0-or-later`, XeStrata copyright only.
- **Mixed** (changed upstream Strata or transcribed ggml/llama.cpp): keep original copyright + add XeStrata copyright, `LGPL-3.0-or-later AND MIT`.
- **Unchanged upstream** (at `STRATA_UPSTREAM_VERSION`): original copyright and `MIT` only.
- **Exceptions**: forks/patches to oneMath (`MistVVK/oneMath`, branch `xestrata`, `Apache-2.0`), intel/llvm (`third_party/main/intel-llvm/patches/`, `Apache-2.0 WITH LLVM-exception`), and oneDNN (`third_party/main/oneDNN/patches/`, `Apache-2.0`) keep upstream licenses.
- External material lives in `third_party/main/<project>/` (free) or `third_party/nonfree/<project>/` (non-free, optional), listed in that folder's `README.md`.

<!-- REUSE-IgnoreStart: examples, not this file's own header -->

```cpp
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT

// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
```

<!-- REUSE-IgnoreEnd -->

## Model-artifact scripts and Hugging Face distribution

- Weight/artifact creation, conversion, calibration, and extraction scripts live in the 0BSD repo [MistVVK/llm-weight-tools](https://github.com/MistVVK/llm-weight-tools) (path in `LOCAL.md`), never under `tools/`.
- Never bundle model-derived artifacts (augmented GGUFs, control vectors, Twindex `.twx`) in git, `data/`, or Debian `main`. Publish per model family/license on Hugging Face (matching `MistVVK/SenseNova-Loop-9B-QSA-GGUF`: reproducible 2-run byte match, exact byte sizes & SHA-256, verified engine checks, base license, attribution); `setup.py` fetches them with pinned revisions and SHA-256 checks into `<data>/models/`.

## Names

<!-- upstream-name: off -->

- **User-visible text says `xestrata` / `XeStrata`** (logs, usage, env vars, binaries, XeStrata API fields, docs, web UI, setup). Internal/upstream-compatible identifiers keep `strata` (namespace `strata`, `include/strata/`, filenames, `-DSTRATA_*`, shared API fields like `strata_mcp`, `/health`'s `service: "strata"`). Checked by `tools/lint/upstream_name.py`.
- **Environment variables**: new ones are `XESTRATA_<NAME>` only, read via `strata::env_get("<NAME>")` (C++), `envvars.get("<NAME>")` (Python), `launcher/Core/Platform.fs` (F#), or `$XESTRATA_<NAME>` (shell). Never call `std::getenv` or `os.environ` directly; `STRATA_<NAME>` fallback is only for pre-rename variables.
- **Model names**: spell out in full (`HunyuanImage 3.0`, `hunyuanimage3`), never abbreviate (`hy3`). Pre-existing prefixes (`qi_*`, `mf_*`) and external data paths stay as-is.

<!-- upstream-name: on -->

## Documents, records, GitHub, and packaging

- **README & docs**: `README.ja.md` and `docs/<NAME>.ja.md` are originals; update Japanese first and English in the same commit with matching sections/headings. Never write `unverified` / 未検証 in docs (reports and commit messages only). Use `prefill` and `decode` in both languages (not プロンプト/出力/デコード).
- **Measurement records**: keep XeStrata's own benchmarks, probes, and sync/release logs in `<data>/records/`, never in git (`bench/XeStrataBenchResults/` is for community submissions only). Cite numbers directly in commits/docs, not record paths. Copy binaries together with `libxestrata_dev_*` (`xestrata_dev_*.dll` on Windows) for A/B runs.
- **GitHub**: use `git`, not `gh`, except `gh release`, `gh issue list/view/close/reopen`, and `gh pr list/view/diff/checks/merge/close/reopen`. Never create, comment on, or edit issues/PRs via `gh`. PRs state build modes, GPUs/CPUs tested, and `unverified` items.
- **No agent self-attribution**: never mention an agent or model ("Generated by", `Co-Authored-By`, etc.) in commits, comments, docs, release notes, GitHub text, or records.
- **Packages and versions**: build deb/rpm via `tools/package/build.sh` ([docs/BUILD.md](docs/BUILD.md#the-deb-and-rpm-packages)) with `XESTRATA_JOBS` unset. Direct users to `xestrata --setup` for driver/runtime dependencies rather than listing packages in docs/release notes. Version format: `<STRATA_UPSTREAM_VERSION>-<XESTRATA_REVISION>` (tag `xe<upstream>-<revision>`; reset revision to `1` on a new upstream version).

## Lints

Run `tools/lint/run.sh` (diff from `HEAD`) before committing; touched files must have 0 new findings. Full tool table, `third_party/*/*/patches/` checking (`tools/lint/patches.py`), and ASan/UBSan instructions: [docs/DEVTOOLS.md](docs/DEVTOOLS.md#lints).

- Do not reformat code with `clang-format` or similar (hand-formatted to ease upstream syncs); match surrounding style.

## Platform and compiler specifics

- **AVX-512**: this machine lacks AVX-512; test AVX-512 path changes natively (AVX2) and under Intel SDE `-icx` (details, file list, `llvm-mca`: [docs/DEVTOOLS.md](docs/DEVTOOLS.md#intel-sde-the-avx-512-paths)).
- **Intel Graphics Compiler (IGC) 2.27-2.30 GEP bug**: avoid reading one pointer at `xt[N]` and `xt[k * N]` (`k >= 2`) in Xe2/Xe3 kernels — step the pointer or index via one product (`x[(t * HC + s) * N + n]`). Workaround details: [docs/DEVTOOLS.md](docs/DEVTOOLS.md#intel-graphics-compiler-igc-the-gep-simplification-of-227-to-230).
- **Ubuntu 7.0.0-40+ kernel & `xe` SVM**: do not add engine-side workarounds; keep the user-facing notice directing users to `linux-hwe-7.3` or Fedora 44/45 ([docs/DEVTOOLS.md](docs/DEVTOOLS.md#ubuntu-700-40-kernel-and-xe-driver-svm)).
