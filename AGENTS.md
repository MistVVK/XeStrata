<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Notes for coding agents

- Read `LOCAL.md` (gitignored) before builds, tests or containers. Respect measurement locks and GPU restrictions.
  Keep logs in `<data>/records/`.
- Share one compute stack across both text engines and image models. Dispatch on runtime capabilities, support smaller
  devices and keep `free` independent of non-free libraries.
- Keep `setup.py` and all CLI/GUI entries in parity. Keep weight-creation scripts in `MistVVK/llm-weight-tools` and
  fetch pinned SHA-256 model artifacts from Hugging Face.

## Fast loop

- Profile first. Pick one hotspot, one metric and one change. Reuse the build tree and rebuild only the target under
  test, e.g. `cmake --build build/free --target strata -j 8` for the text engine.
- When permitted, warm up one GPU and run a short A/B with the same model, input, seed and settings. Check output as
  well as speed. Undo only your experiment if it regresses or the gain does not repeat beyond noise.
- Skip lint, CTest, other builds and commits during exploration.

## Local commit

- Run only `tools/lint/run.sh` (changes since HEAD plus new files). Pass explicit paths to isolate unrelated work.
  Keep the A/B result with the change report; do not repeat the benchmark just to commit.

## Before a PR or merge

- Run `tools/lint/run.sh --full --base dev` (replace `dev` with the target branch) to include committed changes,
  clang-tidy, cppcheck and mypy. For sources skipped by the default build, rerun with `XESTRATA_LINT_BUILD` set to
  a build that compiles them. Set `XESTRATA_LINT_JOBS` to override clang-tidy parallelism (default `min(nproc, 8)`).
- Build all targets in `free` and `contrib-llvm`, run CTest in both and check affected Windows `.obj` files and
  Python/launcher tests. Verify quality and performance on all supported GPUs, including 256k context for text.
- Report the configurations tested and mark any missing checks `unverified`. A local commit is not a merge pass.
