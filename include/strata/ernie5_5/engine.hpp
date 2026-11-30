// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/ernie5_5/engine.hpp - ERNIE 5.5 Flash Preview's engine inside xestrata-engine (src/ernie5_5/).
#pragma once

#include <string>

namespace strata::ernie5_5 {

/// Whether `dir` is an ERNIE 5.5 Flash Preview checkpoint folder (config.json's model_type `ernie5_5_moe`).
bool is_ernie5_5_dir(const std::string& dir);

/// Runs the engine when --native names an ERNIE 5.5 checkpoint folder (config.json's model_type `ernie5_5_moe`, the
/// safetensors shards beside it) and returns its exit code; -1, nothing done, for any other model.
int ernie5_5_main(int argc, char** argv);

}  // namespace strata::ernie5_5
