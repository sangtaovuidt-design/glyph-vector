# Glyph Vector (V4 -> V9)

Neural SDF-based raster-to-vector glyph outline recovery (`GlyphBoundaryNetV6` / V7 / V8 `406,833` parameters; **V9 Dual-Head** `432,058` parameters with frozen V8 SDF backbone + isolated 24-channel `corner_head`) supporting:
- **Latin & Vietnamese** diacritics, italic shear, touching glyphs, multi-glyph strips (`V5`, `V6`)
- **CJK ideographs** (multi-scale crops, sparse to 20–30+ stroke density, horizontal & vertical) (`V7`)
- **Arabic & Persian RTL** (HarfBuzz `uharfbuzz` OpenType contextual shaping, ligatures, `harakat`, `nuqta` dots) (`V7`)
- **Calligraphy** (Latin/Vietnamese script, Chinese brush/running/grass script, Arabic Ruqaa/Nastaliq) (`V7`)
- **Micro-fillet & small rounded vs sharp corners** (`V8`, **V9 Dual-Head + Neural-Guided `compact_curves_v9.py`** preserving sharp peaks while fitting smooth G1 curves on small rounded terminals like CJK `uroko` tips and teardrops)

## Quick Start (Inference on Fresh Machine)

Trained weights (`best.pt`) and export configs are included directly in this repository:
- Latest Dual-Head model (**V9**): `v9_multi/run_v9/best.pt` (`1.67 MB`)
- Previous SDF-only model (`V8`): `v8_multi/run_v8/best.pt` (`1.57 MB`)
- Multilingual baseline (`V7`): `v7_multi/run_v7/best.pt` (`1.57 MB`)
- Latin/Vietnamese model (`V6`): `v6_multi/run_v6/best.pt` (`1.57 MB`)

```powershell
python v9_multi/infer_v9.py path/to/input.tif --output output/result.svg
```
Outputs `.svg`, real-size `_page.pdf`, `_page.svg`, `.png`, and `.json` metadata (preserving DPI metadata when present).

## Regenerating Fonts & Training Caches (Excluded via `.gitignore`)

Multi-gigabyte `.npy` training caches (`data_cache/`), evaluation image dumps (`**/predictions/`), and downloaded font packs (`v7_fonts/**/*.ttf`, `v8_fonts/**/*.ttf`) are excluded to keep the repository lightweight. To rebuild V9 on a fresh machine or Google Colab:

```powershell
pip install uharfbuzz fontTools shapely cairosvg scipy pillow numpy torch pymupdf
python v7_multi/fetch_v7_fonts.py
python v7_multi/prepare_fonts_static.py
python v8_multi/fetch_v8_fonts.py
python v7_multi/prepare_v7_data.py
python v8_multi/prepare_v8_data.py
python v9_multi/prepare_v9_data.py
python v9_multi/qc_v9_data.py
python v9_multi/train_v9_gpu.py --epochs 12 --lr 0.0015
python v9_multi/evaluate_v9.py
```
