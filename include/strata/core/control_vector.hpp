// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/control_vector.hpp - the control vectors' one loader, which the two engines had a copy of
// each: llama.cpp's common_control_vector_load (every file's direction.<l> times its scale, summed; layer 0 has
// none) and llama_adapter_cvec::apply with the projection-mode patch (project: the unit direction and its norm as
// the scale), into the tables kernels::cvec_upload takes, and uploaded.  The caller keeps its own session digest
// (the two engines' differ) and its own log line.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

struct ControlVectorLoad {
    std::vector<float> dir, scale;   // [layers * subblocks * rank][n_embd] and [layers * subblocks * rank]
    int first = 1, last = 0, single = -1, steered = 0;
    int rank = 1, subblocks = 1;
    std::string summary;             // what INFO reports: mode:first-last[:singleL][:rK][:split]
};

/// `files`: (path, scale) pairs.  `hint_expected`: the architecture the files should name (a mismatch is a warning,
/// not an error); `who`: the engine's name in that warning; `hint_named`: the warning also names the expected
/// architecture (generate's form).  `hc`: cvec_upload's head-count argument.  `mode`: 0 project, 1 add, 2 block-project
/// (allows layer 0 / `direction.0` and `single:0`).
bool load_control_vectors(const std::vector<std::pair<std::string, float>>& files, int64_t L, int64_t N, int64_t hc,
                          int first, int last, int mode, int single, const std::string& hint_expected,
                          const std::string& who, bool hint_named, ControlVectorLoad& out, std::string& err);

/// Input-safety check against double-applying refusal-removal control vectors to weights that are already uncensored /
/// abliterated (which otherwise over-projects in `project` / `block-project` modes and degrades output).
/// Inspects GGUF metadata (`general.name`, `general.basename`, `general.finetune`, `general.tags`,
/// `general.description`) from `gguf_path` (if readable as GGUF) and filename/parent-directory tokens from
/// `model_paths`.  Returns true and populates `reason` when control vectors should be skipped (automatically yielding
/// `cvec=0`).  Set `XESTRATA_CVEC_ALLOW_DOUBLE=1` to bypass this guard explicitly.
bool should_skip_cvec_for_uncensored_model(const std::vector<std::string>& model_paths, const std::string& gguf_path,
                                           std::string& reason);

}  // namespace strata::core
