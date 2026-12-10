// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// The script guard for --serve (serve/script_guard.py): the characters of other languages kept out of an answer.  The
// server writes one table per tokenizer and language and names it on the GEN line: script_table= the path's bytes in
// hex (a path can hold spaces), script_allow= the code points the conversation already holds (hex), script_pending=
// the bytes of a character the reply has begun (hex).  The table's banned tokens join the request's logit_bias at
// -inf; and a character spelt in byte tokens, which no token's bias stops, is stopped here: the engine follows the
// bytes of the character the reply is in the middle of, and a verify row after such bytes may not take a token that
// would complete a banned character there (a mask row as a grammar's, src/core/grammar.cpp).
//
// The table, text, one entry a line:
//   xestrata-script-table 1|2|3 <n_vocab>
//   k <id> <cp>[,<cp>...]          a token that holds banned characters (hex code points)
//   t <id> <hex bytes>             a token that starts with a UTF-8 continuation byte, or ends in an incomplete
//                                  character
//   b <hex prefix> <cp> <id>[,<id>...]   after the begun character's bytes <prefix>, these tokens complete banned <cp>
//   s <bias> <id>[,<id>...]        (v2+) soft logit bias applied outside fenced code blocks (``` ... ```)
//   q <id> <hex bytes>             (v2+) a token whose bytes contain '`' (for fenced code block tracking)
//   a <delta> <id>[,<id>...]       (v3) additional soft logit bias delta applied after a context-trigger token
//   c <id>[,<id>...]               (v3) sorted token ids whose text ends in a context trigger (e.g. hiragana / full-width punct)

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

struct ScriptTable;

class ScriptGuard {
public:
    /// One request's guard from the GEN line's values; false (with `err`) when the table cannot be read.  The table is
    /// read once per path and file (its size and time) and kept.
    bool start(const std::string& path, const std::string& allow, const std::string& pending, int n_vocab,
               std::string& err, bool in_code = false, bool in_alt = false);
    bool active() const { return table_ != nullptr; }
    bool has_soft_bias() const;
    bool has_alt_soft_bias() const;
    bool in_code() const { return in_code_; }
    /// True once after commit() crosses a fenced code block (```) boundary while soft biases are present.
    bool consume_code_toggle();
    void stop() { table_ = nullptr; in_code_ = false; in_alt_ = false; code_toggled_ = false; tick_run_ = 0; }
    /// The request's bias (empty, or n_vocab entries) with the table's soft biases (outside fenced code blocks) and
    /// banned tokens at -inf, but those whose banned characters the conversation holds (script_allow).  When `alt_bias`
    /// is non-null, fills it with `bias` + the v3 context-triggered soft deltas (or clears it when inactive / in code).
    void apply_bans(std::vector<float>& bias, int n_vocab, std::vector<float>* alt_bias = nullptr) const;
    /// Per-row bitmask selecting `alt_bias` for `window[0..T)` (row 0 follows the already-committed state; row t > 0
    /// follows `window[t]`).  Zero when v3 alt bias is absent or the row sits inside a fenced code block.
    uint64_t alt_mask(const int32_t* window, int T) const;
    /// Single-row bitmask for the next pick after the already-committed reply state (prefill / first pick).
    uint64_t alt_mask_single() const;
    /// The words of one mask row.
    int words() const { return words_; }
    /// A window's mask rows, as Grammar::fill: window[0] the token already taken, row t after window[1..t].
    /// `and_into`: `rows` already hold masks (a grammar's) and only lose bits; else a row is all ones but the bans.
    /// False when no row bans anything (then `rows` are left as they were and no mask is needed).
    bool fill(const int32_t* window, int T, uint32_t* rows, bool and_into) const;
    /// The tokens the reply took (kept[0..n)).
    void commit(const int32_t* kept, int n);

private:
    // the bytes of the character begun, after `token` follows `pending` (empty: none begun)
    std::string step(const std::string& pending, int32_t token) const;
    const ScriptTable* table_ = nullptr;
    std::vector<uint32_t> allow_;   // sorted code points the conversation holds
    std::string pending_;           // the bytes of the character the reply has begun
    int words_ = 0;
    bool in_code_ = false;          // inside a Markdown fenced code block (``` ... ```)
    bool in_alt_ = false;           // last committed token ended in a v3 context trigger
    bool code_toggled_ = false;     // commit() crossed a fence while soft biases are present
    int tick_run_ = 0;              // consecutive '`' bytes seen across committed tokens
};

}  // namespace strata::core
