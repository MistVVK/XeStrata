# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Choices shared by setup, the server and the image installer."""

GUARD_LANGS = ("ja", "en", "ko", "zh-cn", "zh-tw")
GUARD_OFF = "off"
GUARD_SOFT_LANGS = ("ja", "ko", "zh-cn", "zh-tw")
GUARD_SOFT_MODES = ("strong", "mild", "off")
GUARD_SOFT_DEFAULT = "strong"
COMPRESS_OFF = "off"
COMPRESS_MODES = ("lossless", "tool")
SEARCH_SEARXNG, SEARCH_DEEPSEEK, SEARCH_TINYFISH = "searxng", "deepseek", "tinyfish"
SEARCH_ENGINES = (SEARCH_SEARXNG, SEARCH_DEEPSEEK, SEARCH_TINYFISH)
SEARCH_OFF = "no"
GPU_AUTO, GPU_KEEP, GPU_SHRINK, GPU_UNLOAD = "auto", "keep", "shrink", "unload"
GPU_POLICIES = (GPU_AUTO, GPU_KEEP, GPU_SHRINK, GPU_UNLOAD)
