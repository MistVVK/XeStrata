<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# SudachiDict core (v20261015)

Extracted from [WorksApplications/SudachiDict](https://github.com/WorksApplications/SudachiDict) release `v20261015`:

- `http://sudachi.s3-website-ap-northeast-1.amazonaws.com/sudachidict-raw/20261015/small_lex.zip`
  (SHA-256 `e14eb78decd7b059218735738a626c618388da3f1faedb62e5509a1ca1657041`)
- `http://sudachi.s3-website-ap-northeast-1.amazonaws.com/sudachidict-raw/20261015/core_lex.zip`
  (SHA-256 `32c1dc51db66218fdd68975ec3ecbd806628bc1f027ba4834baabd548fae2bae`)
- `LICENSE-2.0.txt` and `LEGAL` from tag `v20261015` (unmodified).

## Extraction rule (`ja_kanji_words.txt.gz`)

From every CSV in `small_lex.zip` and `core_lex.zip`, keep unique headwords (`row[0]`) with length `>= 2` whose
characters all fall in `serve/script_guard.py`'s `HAN` blocks (`U+3400..U+4DBF`, `U+4E00..U+9FFF`, `U+F900..U+FAFF`),
excluding proper nouns (`row[6] == "固有名詞"`) except place names from `small_lex.zip` (`row[7] == "地名"`).
Sort lexicographically, join with `\n` (trailing `\n`), and compress with Python `gzip.compress(..., compresslevel=9, mtime=0)`.
Result: 115,624 words.

| File | SHA-256 |
| --- | --- |
| `LICENSE-2.0.txt` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `LEGAL` | `725a8776b38e058b185e905594bc9a2437dbf3787df022fffeefedb9a84e4665` |
| `ja_kanji_words.txt.gz` | `7d390d98c0300202d57d5eb4e0ad019e73cea64f9cc38a2df9be81e24c5da66f` |

XeStrata modified SudachiDict core v20261015 data for `ja_kanji_words.txt.gz`:
it selected Han headwords, removed duplicates, sorted the list and compressed it.
