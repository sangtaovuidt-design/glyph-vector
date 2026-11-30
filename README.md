# Glyph Vector (V4 -> V7)

Neural SDF-based raster-to-vector glyph outline recovery (`GlyphBoundaryNetV6` / V7, `406,833` parameters) supporting:
- **Latin & Vietnamese** diacritics, italic shear, touching glyphs, multi-glyph strips (`V5`, `V6`)
- **CJK ideographs** (multi-scale crops, sparse to 20–30+ stroke density, horizontal & vertical) (`V7`)
- **Arabic & Persian RTL** (HarfBuzz `uharfbuzz` OpenType contextual shaping, ligatures, `harakat`, `nuqta` dots) (`V7`)
- **Calligraphy** (Latin/Vietnamese script, Chinese brush/running/grass script, Arabic Ruqaa/Nastaliq) (`V7`)

## Quick Start (Inference on Fresh Machine)

Trained weights (`best.pt`) and export configs are included directly in this repository:
- Latest multilingual model (`V7`): `v7_multi/run_v7/best.pt` (`1.57 MB`)
- Previous Latin/Vietnamese model (`V6`): `v6_multi/run_v6/best.pt` (`1.57 MB`)

```powershell
python v7_multi/infer_v7.py path/to/input.tif --output output/result.svg
```
Outputs both `.svg` and real-size `_page.pdf` (preserving DPI metadata when present).

## Regenerating Fonts & Training Caches (Excluded via `.gitignore`)

Multi-gigabyte `.npy` training caches (`data_cache/`) and downloaded font packs (`v7_fonts/**/*.ttf`) are excluded to keep the repository lightweight. To rebuild them on a fresh machine:

```powershell
pip install uharfbuzz fontTools shapely cairosvg scipy pillow numpy torch
python v7_multi/fetch_v7_fonts.py
python v7_multi/prepare_fonts_static.py
python v7_multi/prepare_v7_data.py
python v7_multi/qc_v7_data.py
python v7_multi/train_v7_gpu.py --epochs 12 --lr 0.0005
python v7_multi/evaluate_v7.py
```
