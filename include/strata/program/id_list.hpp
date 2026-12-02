// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/program/id_list.hpp - the token ids' one reader: the two text engines and the image
// engine had a copy each.  The forms keep each one's contract:
//   Text     (plain): commas or whitespace apart, strtol, [0, 2147483647], false on a bad or empty list
//   TextErr  (generate): the same, from_chars (a leading '+' is not taken), the error wording generate.cpp used
//   Image    (the image engine): commas alone, stol (a token's leading integer, its trailing garbage ignored),
//            its exceptions on a bad id, an empty list allowed
#pragma once

#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program {

enum class IdListForm { Text, TextErr, Image };

inline bool id_separator(char c) {
    return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

template<class Id>
bool parse_text_ids(std::string_view text, std::vector<Id>& out) {
    out.clear();
    if (text.empty()) return true;
    const char* p = text.data();
    const char* end = p + text.size();
    while (p != end) {
        if (id_separator(*p)) { ++p; continue; }
        int32_t id = 0;
        const auto parsed = std::from_chars(p, end, id);
        if (parsed.ec != std::errc{} || id < 0 || (parsed.ptr != end && !id_separator(*parsed.ptr))) {
            out.clear();
            return false;
        }
        out.push_back(id);
        p = parsed.ptr;
    }
    return true;
}

template<class Id>
bool parse_id_list(std::string_view text, std::vector<Id>& out, IdListForm form, std::string* err = nullptr) {
    if (form == IdListForm::Image) {
        out.clear();
        std::istringstream ss{std::string(text)};
        for (std::string tok; std::getline(ss, tok, ',');)
            if (!tok.empty()) out.push_back((int32_t) std::stol(tok));
        return true;
    }
    const bool valid = parse_text_ids(text, out);
    if (form == IdListForm::TextErr) {
        if ((!valid || out.empty()) && err != nullptr)
            *err = valid ? "token list was empty" : "invalid token id: expected an integer in [0, 2147483647]";
        return valid && !out.empty();
    }
    if (valid) return !out.empty();
    const std::string legacy(text);
    // Text: commas or whitespace apart, a whole token an integer in [0, 2147483647]
    const char* p = legacy.c_str();
    while (*p != '\0') {
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(p, &end, 10);
        if (end == p || errno == ERANGE || v < 0 || v > 0x7fffffff) { out.clear(); return false; }
        out.push_back((int32_t) v);
        p = end;
    }
    return !out.empty();
}

}  // namespace strata::program
