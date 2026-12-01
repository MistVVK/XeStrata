---
name: p-h3-image
description: "P-H3-Image generation and multi-reference editing (Mode C prompt upsampler on by default, up to 8 references, up to 2912x2912)."
metadata:
  kind: model
  for: p-h3-image
---

- Mode C (dedicated Qwen3.5-9B prompt upsampler) is on by default: pass concise, clear user intent rather than bloated tag lists; the upsampler expands the prompt to match the requested aspect ratio.
- Runs in 8 steps without guidance or a negative prompt; supports high resolutions up to 2912x2912.
- Multi-reference editing (`edit_image`, up to 8 reference images): refer to each input image as `<Picture 1>`, `<Picture 2>`, ..., `<Picture N>` in order (for example, `Edit <Picture 1>. Place the person from <Picture 2> on the left.`).
- When preserving multiple subjects or exact layouts in an edit, structured `subject_definitions:` descriptions are supported verbatim.
