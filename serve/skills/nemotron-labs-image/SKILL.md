---
name: nemotron-labs-image
description: "Nemotron-Labs-Image-30B-A3B autoregressive text-to-image generation (English prompts only, text-to-image only, NVIDIA non-commercial license)."
metadata:
  kind: model
  for: nemotron-labs-image
---

- Write prompts in English only. If the user writes in another language, translate and refine the visual description into clear English before calling `generate_image`.
- Text-to-image only: `edit_image` is not supported by Nemotron-Labs-Image-30B-A3B. Switch to an edit-capable model (such as Qwen-Image-2.1, Mage-Flow, MOSS-Image, or P-H3-Image) when the user asks to edit an image.
- Excels at coherent text rendering, posters, infographics, diagrams, and detailed scene composition; quote exact text to appear in the image in double quotes.
- Licensed under the NVIDIA License (non-commercial research and evaluation only).
