<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# ERNIE 5.5's chat protocol

From [baidu/ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) at revision
`ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, unchanged:

| File | SHA-256 |
| --- | --- |
| `encoding_ernie.py` | `0b353d1eb330574cab7704c7a09323fefb0b1b0b594db151f96b67848e3d1912` |
| `decoding_ernie.py` | `0ff13c80fcc8c10237c259d8bcd04e7b854ee940605bd84421c9eb89e7092b97` |
| `LICENSE` | the repository's `LICENSE` (Apache-2.0) |

`serve/ernie5_5_dialect.py` renders prompts with `encoding_ernie.py` and reads replies with its own streaming parser,
which `serve/test_ernie5_5_dialect.py` holds against `decoding_ernie.py`.
