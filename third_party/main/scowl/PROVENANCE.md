<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# SCOWL (2020.12.07)

Extracted from [SCOWL (Spell Checker Oriented Word Lists)](http://wordlist.aspell.net/) release `2020.12.07`:

- `https://downloads.sourceforge.net/project/wordlist/SCOWL/2020.12.07/scowl-2020.12.07.tar.gz`
  (SHA-256 `5587667caa20c4891390c2d42dbb4d5c4c3f41bee77af1457ece3ba23fb859cc`)
- `Copyright` from `scowl-2020.12.07/Copyright` (unmodified).

## Extraction rule (`en_basic_words.txt.gz`)

From `final/english-words.10`, `final/english-words.20`, `final/american-words.10`, `final/american-words.20`,
`final/british-words.10`, `final/british-words.20`, and `final/english-contractions.10` (frequency levels 10 and 20,
which draw only from Public Domain Moby Words II and Brian Kelk's UK English Wordlist frequency classes 7-16 under
Kevin Atkinson's collective MIT-CMU license, excluding proper names and abbreviations): keep unique lowercase ASCII
words of length `>= 2` whose characters are all letters or `'`, excluding `'s` possessives.
Sort lexicographically, join with `\n` (trailing `\n`), and compress with Python `gzip.compress(..., compresslevel=9, mtime=0)`.
Result: 11,121 words.

| File | SHA-256 |
| --- | --- |
| `Copyright` | `283326a422e29c510e2ba6805518c418ce3c35ed1fadc3eec83d2da4f6c5a055` |
| `en_basic_words.txt.gz` | `00a0277f8f4d32b8b3014a83a47bbe4d23670b4284d25632f55b5087a88d91aa` |
