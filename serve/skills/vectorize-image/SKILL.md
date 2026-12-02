---
name: vectorize-image
description: "Convert a raster image (logo, icon, diagram, illustration, photo) into an editable SVG vector file: image, temperature, max_tokens."
metadata:
  kind: tool
  tool: vectorize_image
---

- `temperature`: `0` (default, greedy) for logos, icons, UI graphics, charts, and diagrams where exact shapes and crisp geometry matter; `0.5` to `0.8` for photos or rich illustrations where natural path variation helps.
- Transparent images (RGBA PNGs, stickers, cut-outs) are automatically flattened onto a white background before encoding, so transparent pixels do not turn black.
- `max_tokens`: defaults to `30000` to cover complex 10,000+ token SVGs; keep the default unless the user asks for a simpler, shorter vector.
- Chaining with generated or edited images: pass the `/v1/images/files/...` link returned by `generate_image`, `edit_image`, or `remove_background` directly as `image` (or `attached:1` for a user attachment).
- Returns a `/v1/images/files/<id>.svg` link to the validated XML SVG document (served sandboxed).
