---
name: glyph-vector-v9
description: Vectorize dark-on-light raster glyph images (Latin, Vietnamese, CJK, Arabic/Persian, Calligraphy) into clean Adobe Illustrator-ready Bézier SVG and real-scale PDF outlines using GlyphBoundaryNet-v9 Dual-Head. Use when converting raster text/typography scans, logos, or cropped lettering into compact vector curves, inspecting corner quality (sharp vertices vs small rounded fillets), or calling the glyph-vector MCP server.
---

# Glyph Vector V9 Skill

Convert raster glyph/text images into clean closed Bézier outlines (`SVG` and Illustrator-ready `PDF`) using `GlyphBoundaryNetV9` Dual-Head (`v9_multi/`).

## 1. Choose Execution Path

- **If the `glyph-vector` MCP server is connected**, prefer calling its tools directly (model stays cached in memory):
  1. `inspect_glyph_image(image_path)` — check resolution, DPI metadata, ink density, and detected line regions.
  2. `vectorize_image(image_path, output_svg=...)` — produces `.svg`, `_page.svg`, `_page.pdf`, `.png`, `.json` and returns `iou`, `mean_boundary_distance_px`, `anchor_points`, and `legacy_fallback_regions`.
- **Otherwise (CLI workflow)**, invoke `v9_multi/infer_v9.py` from the repository root:
  ```bash
  python v9_multi/infer_v9.py "<input_image>" --output "<output_dir>/<name>.svg"
  ```

## 2. Environment & Windows Prerequisites

- Inference dependencies: `torch`, `numpy`, `scipy`, `pillow`, `scikit-image`, `cairosvg`.
- **Windows Cairo DLL:** `cairosvg` needs `libcairo-2.dll`. `v9_multi/infer_v9.py` and `mcp_server/glyph_vector_mcp.py` automatically register `C:\Program Files\Inkscape\bin` if installed. If `OSError: no library called "cairo-2" was found` occurs, install Inkscape or add Cairo DLLs to `PATH`.
- **Multiple Python installs:** Run `infer_v9.py` with the Python interpreter that has both `torch` and `cairosvg` installed (`infer_v9.py` is standalone and does not require `uharfbuzz`).

## 3. Illustrator Size & Quality Verification (Mandatory Before Handover)

After generating outputs, ALWAYS verify:
1. Read `<name>.json` and check:
   - `regions_processed >= 1`
   - `anchor_points`, `cubic_segments`, `line_segments`, and `legacy_fallback_regions`
   - Real physical dimensions: if the input lacked DPI metadata (common for `.jpg`), `_page.pdf` uses `1 px = 1 pt` (`72 DPI`); inform the user clearly.
2. Compute or inspect **IoU** and **mean boundary distance** between `<name>.png` (or rasterized `_page.svg`) and the input image, and visually inspect a zoomed crop of sharp tips vs small rounded corners (`uroko`, teardrops) so no regressions go unnoticed.
3. Recommend opening `<name>_page.pdf` in Adobe Illustrator when preserving page coordinates/DPI scale.

## 4. Tuning Without Retraining

- V9 corner gating lives in `v9_multi/compact_curves_v9.py` (`detect_corners_neural_guided`):
  - `prob < 0.08`: rejected as smooth curved arc / small fillet.
  - `prob >= 0.40` (turn angle `>= 40°`): preserved unconditionally as crisp corner vertex.
  - `0.08 <= prob < 0.40`: verified by geometric two-ray straightness check.
- Only modify `v9_multi/compact_curves_v9.py` or `v6_multi/run_v6/export_config.json` when explicitly asked to trade anchor sparsity vs corner sharpness, and re-run `infer_v9.py` + `evaluate_v9.py` afterward.
