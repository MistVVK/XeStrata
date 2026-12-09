# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Choices shared by setup, the server and the image installer."""

GUARD_LANGS = ("ja", "en", "ko", "zh-cn", "zh-tw")
GUARD_AUTO = "auto"
GUARD_OFF = "off"
GUARD_SOFT_LANGS = ("ja", "ko", "zh-cn", "zh-tw")
GUARD_SOFT_JA_MODES = ("strong-strict-dic", "strong-dic", "strong-strict")
GUARD_SOFT_COMMON_MODES = ("strong", "mild", "off")
GUARD_SOFT_MODES = (*GUARD_SOFT_JA_MODES, *GUARD_SOFT_COMMON_MODES)
GUARD_SOFT_DEFAULT = "strong"
GUARD_SOFT_DEFAULTS = {"ja": "strong-dic"}
COMPRESS_OFF = "off"
COMPRESS_AUTO = "auto"
COMPRESS_LOSSLESS = "lossless"
COMPRESS_TOOL = "tool"
COMPRESS_MODES = (COMPRESS_AUTO, COMPRESS_LOSSLESS, COMPRESS_TOOL)
SAMPLING_AUTO, SAMPLING_CARD, SAMPLING_GREEDY = "auto", "card", "greedy"
SAMPLING_MODES = (SAMPLING_AUTO, SAMPLING_CARD, SAMPLING_GREEDY)
SEARCH_SEARXNG, SEARCH_DEEPSEEK, SEARCH_TINYFISH = "searxng", "deepseek", "tinyfish"
SEARCH_ENGINES = (SEARCH_SEARXNG, SEARCH_DEEPSEEK, SEARCH_TINYFISH)
SEARCH_OFF = "no"
GPU_AUTO, GPU_KEEP, GPU_SHRINK, GPU_UNLOAD = "auto", "keep", "shrink", "unload"
GPU_POLICIES = (GPU_AUTO, GPU_KEEP, GPU_SHRINK, GPU_UNLOAD)
