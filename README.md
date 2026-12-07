# Glyph Vector (V4 → V13 GeoPrim)

Neural SDF + Sharp-Corner probability (`GlyphBoundaryNetV10`, `432,058` parameters) raster-to-vector glyph outline recovery system, designed to produce clean Adobe Illustrator-ready Bézier curves (`SVG` & `PDF`) from crisp or soft/AI-upscaled/JPEG raster typography.

## Latest: V13 GeoPrim (2026-12-05)

The current V13 CLI runs monochrome input cleanup, compact ellipse fitting, acute-tip/corner preservation, straight-span cleanup, and micro-topology rescue on top of the default checkpoint described below. The trained checkpoints are included.

```bash
python v13_multi/infer_v13.py path/to/input.tif --output out/result.svg
```

- **Default checkpoint since the evening of 2026-12-07:** `v14_multi/run_v14_tron/moc_v14b8_a50.pt` (SHA-256 `f79c74f5…`), a 50/50 average of the weights of the v12 baseline (`v12_multi/run_v12/best.pt`) and the V14 retrain at epoch 8, which was fine-tuned from that baseline (WiSE-FT style). It passes the 12-set no-regression gate that V14 alone failed; on 50 labels × 8 validation sets its SVG output is not worse than the baseline on any set and better on 5. Compared with GeoPrim it no longer loses on blurred input (SVG IoU −0.0003 vs −0.013 against the baseline) and has fewer small tangent breaks on a real script-lettering page (54 vs 65), and about the same on two real print-quality pages. The two known "F" defects of failure case CA-001 remain with every checkpoint; they come from curve construction, not the model. Details: [proposal and blend results](hoc_huan_luyen/bao_cao/de_xuat_cai_tien_2026-12-07.md). The previous default, GeoPrim, is still available with `--checkpoint v13_multi/run_v13_geoprim/best.pt`; the logo example below was produced with GeoPrim.

The CLI writes a crop SVG, full-page `_page.svg`, PNG preview, and JSON report. The CLI itself does not write a PDF. The [latest logo example](outputs/logo_v13/) also includes a vector PDF exported at the source image's 300 DPI, plus zoomed comparisons for corner and curve inspection.

- Example: `logo.tif`, 5600 × 3325 px; **809 anchors**, **0 fallback regions**, IoU **0.99500**. Source and rendered vector have the same component/hole counts (21 / 3). This example is not a general benchmark or a claim that every corner is correct.
- Join smoothing (on by default since 2026-12-07; default `--config` is `v13_multi/export_config_noi_tron.json`): curve-to-curve and line-to-curve joins that are not detected corners and break by less than 30° are made tangent-continuous. Anchors are kept and the outline moves by a bounded amount. On three real locked cases this removed 39–67% of the small tangent breaks, including the kinks in the "R" of failure case CA-001. Measured on the same checkpoint across 8 validation sets, IoU changes by at most −0.0009. Small genuine notches of about 25° in script lettering may get rounded. For the previous behaviour, pass `--config v6_multi/run_v6/export_config.json`. Details: [report](hoc_huan_luyen/bao_cao/noi_tron_2026-12-07.md).
- Geometry checks: `python v13_multi/test_v13_geometry.py` and `python -m pytest v13_multi/test_noi_tron_v13.py`.
- Since 2026-12-07 the MCP server (`mcp_server/glyph_vector_mcp.py`) runs the same V13 pipeline as this CLI: the same default checkpoint, V13 post-processing and join smoothing. The previous V10 pipeline is still available as `python v10_multi/infer_v10.py`.
- Training and evaluation discipline: [glyph-huan-luyen-hoc skill](.agents/skills/glyph-huan-luyen-hoc/SKILL.md), [lessons ledger](hoc_huan_luyen/so_bai_hoc.jsonl), and [locked failure cases](hoc_huan_luyen/ca_lam_sai.jsonl).
- The audit records font overlap across training stages and regression on some older data. Interpret historical validation/test results below together with those audit reports. High IoU and zero handle violations do not certify that sharp and rounded corners match the source.
- `v13_research/` contains experimental diagnostics and a rejected corner-head pilot; those pilot checkpoints are not the V13 GeoPrim model.

---

Supports:
- **Latin & Vietnamese** (diacritics, italic shear, touching glyphs, multi-glyph strips) (`V5`, `V6`)
- **CJK ideographs & Arabic/Persian RTL** (`uharfbuzz` contextual shaping, `uroko` tips, teardrops, `harakat`, `nuqta`) (`V7`, `V8`, `V9`)
- **Small rounded fillets vs sharp corners (`V9` → `V10`)**: Normal Cosine + Eikonal SDF refinement, `Peak Loss` corner sharpening, `3×3 Peak NMS`, and Poisson-weighted Dual Contouring (`lam = 2.5`).
- **Blur / AI Soft-Upscale / JPEG / Technical Labels (`V11`)**: Thin-stroke focal SDF loss, adaptive input profiling (`CrispPrint` vs `SoftJpeg`), and Foundry Bezier Cleanup (`split_extrema`, H/V snapping, inflections, magic-triangle handle clamping).
- **Minimal Anchors on Straight Lines & Barcodes (`V12`)**: Straight-Edge Tangential Curvature Loss + Orthogonal TLS straight-run collapse (`2` anchors per straight edge `'L'`) + corner bevel stub collapse + `cKDTree` spatial acceleration on long cursive contours, while keeping smooth `'C'` curves and sharp corners intact.
- **Geometric Cyrillic (Russian) + Mixed RU/EN Packaging (`V12-CyrPack`)**: Fine-tuned on synthetic multi-line geometric sans-serif packaging blocks (`Montserrat`, `Artifakt Element`, `Century Gothic`, `Swis721`, `Segoe UI`, `Arial`, `Futura BT`, etc.).
- **Connecting Calligraphy Scripts, High-Contrast Serifs & Slab Display (`V12-Embassy`)**: Continual-learned from `V12-CyrPack` on `Embassy BT`, `Edwardian`, `Scriptina`, `French Vanilla`, `Kaufmann BT`, `Segoe Script`, `Bodoni`, `Clarendon`, `GeoSlab703`, and `Rockwell` (`handle_triangle_violations` reduced `190 → 0` on `SDASDASCX.tif` and `-19.0%` on unseen `embassy_callig` tests).

> Full V12 / V12-CyrPack / V12-Embassy architecture, training pipeline, and loss documentation: [`v12_multi/README.md`](v12_multi/README.md).

---

## 1. Benchmark Summary

### A. Latest V12, V12-CyrPack & V12-Embassy Verified SVG Evaluation (`v12_multi/evaluate_v12.py`)
| Checkpoint | Test Suite | Images | Mean IoU | Boundary Dist | Mean Anchors | Line / Cubic | Fallback | Redundant Collinear `L` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`V12-Embassy`** (`v12_multi/run_v12_embassy/best.pt`, ep 5) | `test_embassy` (unseen script/serif/slab) | 520 | **`0.93868`** | **`0.1721 px`** | `126.31` | `39.07 L / 87.24 C` | 199 | `0` (`2,002` handle_v; `callig`: `999→809`) |
| **`V12`** (`v12_multi/run_v12/best.pt`, ep 6) | `test_embassy` | 520 | `0.93648` | `0.1772 px` | `125.37` | `38.50 L / 86.87 C` | 192 | `0` (`2,138` handle_v) |
| **`V12-CyrPack`** (`v12_multi/run_v12_cyrpack/best.pt`, ep 3) | `test_cyrpack` (held-out fonts/layouts) | 492 | **`0.90686`** | **`0.1726 px`** | `323.51` | `100.64 L / 222.86 C` | 348 | `2` |
| **`V12`** (`v12_multi/run_v12/best.pt`, ep 6) | `test_cyrpack` | 492 | `0.90302` | `0.1806 px` | `324.19` | `97.33 L / 226.87 C` | 354 | `1` |
| **`V12-CyrPack`** (`v12_multi/run_v12_cyrpack/best.pt`, ep 3) | `test_v12` (barcodes/arcs/corners/fonts) | 898 | **`0.96110`** | **`0.1339 px`** | `85.24` | `34.44 L / 50.81 C` | **192** | **`2`** |
| **`V12`** (`v12_multi/run_v12/best.pt`, ep 6) | `test_v12` | 898 | `0.96059` | `0.1348 px` | `84.89` | `33.70 L / 51.19 C` | 199 | `5` |
| **`V12`** (`v12_multi/run_v12/best.pt`, ep 6) | `test_v11_blur` (blur/JPEG/tech) | 1,040 | `0.91426` | `0.5036 px` | **`124.43`** | `42.98 L / 81.45 C` | **361** | **`4`** |
| *V11 Blur Specialist* (`v11_multi/run_v11_blur/blur_specialist.pt`) | `test_v11_blur` | 1,040 | `0.91481` | `0.5014 px` | `140.14` | — | 378 | `361` |
| **`V12`** (`v12_multi/run_v12/best.pt`, ep 6) | `test_v9` (sharp/fillet/multi-script) | 740 | `0.98217` | `0.1170 px` | **`44.09`** | `18.19 L / 25.90 C` | **78** | **`1`** |

*(Highlight on `v11_tech_barcode_bars` subset: `V12` reduced mean anchors from `172.64` → **`100.72` (`-41.7%`)**, reduced fallbacks `28/50` → **`11/50`**, and increased IoU `0.94564` → **`0.94681`**.)*

### B. V10 Baseline Verified SVG Evaluation (`v10_multi/evaluate_v10.py`)

Evaluated via `v10_multi/evaluate_v10.py` (`v10_multi/run_v10/all_eval_summary.json`, checkpoint `v10_multi/run_v10/best.pt` epoch 6):

| Test Suite | Images | Mean IoU | Boundary Dist | Mean Anchors | Fallback | Topology Match |
|---|---:|---:|---:|---:|---:|---:|
| `test_v9` (micro-fillets, sharp contrast, rounded serif/Arab/CJK) | 740 | `0.98480` | `0.0963 px` | `42.37` | 160 | `677 / 740` |
| `test_v8` (micro-fillets + V8 multi-script replay) | 1,160 | `0.98140` | `0.1004 px` | `53.39` | 340 | `1,004 / 1,160` |
| `test_v7` (CJK, Arabic, Calligraphy, Latin/VI) | 1,310 | `0.97697` | `0.1148 px` | `75.93` | 535 | `1,064 / 1,310` |
| `v6_test_multi` (Latin/Vietnamese multi-glyph) | 620 | `0.97570` | `0.1089 px` | `54.93` | 152 | `546 / 620` |
| `v5_test_single` (single-glyph Latin/VI) | 1,176 | `0.98942` | `0.1018 px` | `27.92` | 2 | `1,162 / 1,176` |

---

## 2. Installation (Windows / Linux / Google Colab)

### A. Inference & MCP Server only (lightweight)
Trained checkpoints (`best.pt`, `1.57–1.67 MB`) are already included in this repository—you do **not** need to download fonts or retrain to vectorize images.

```bash
git clone https://github.com/sangtaovuidt-design/glyph-vector.git
cd glyph-vector
pip install -r requirements.txt
```

**Windows note (`cairosvg` / `libcairo-2.dll`):**
- `cairosvg` requires the native Cairo library on Windows.
- Easiest fix: install **Inkscape** (`C:\Program Files\Inkscape\bin`) — `v10_multi/infer_v10.py`, `v9_multi/infer_v9.py`, and `mcp_server/glyph_vector_mcp.py` automatically register `C:\Program Files\Inkscape\bin` via `os.add_dll_directory` on Windows.
- Alternatively, add a folder containing `libcairo-2.dll` to your system `PATH`.

**GPU acceleration (optional for inference, recommended for training):**
- Inference works out of the box on **CPU** (takes a few seconds per page) or **NVIDIA CUDA GPU** (`torch` with CUDA installed, e.g. `cu118`/`cu121`).

### B. Full Training & Evaluation Environment
To regenerate datasets (`fetch_*_fonts.py`, `prepare_v9_data.py`), train (`train_v10_gpu.py`), or run full SVG evaluation (`evaluate_v10.py`):

```bash
pip install -r requirements-train.txt
```

*(On Google Colab: clone the repo, `pip install -r requirements-train.txt`, run the font/data scripts in Section 6, and run `train_v10_gpu.py` on T4/L4/A100 GPU.)*

---

## 3. Usage (CLI & Adobe Illustrator Workflow)

### Basic inference (V12 / V12-CyrPack or V10)
```bash
# V12 Minimal-Anchor (barcodes, straight stems, soft/AI-upscaled inputs + clean curves/corners)
python v12_multi/infer_v12.py path/to/input.tif --output output/result.svg

# V12-CyrPack (recommended when image contains dense Russian Cyrillic + Latin packaging text)
python v12_multi/infer_v12.py path/to/input.png --checkpoint v12_multi/run_v12_cyrpack/best.pt --output output/result.svg

# V12-Embassy (recommended for connecting Embassy BT / calligraphy script + Bodoni/Clarendon display)
python v12_multi/infer_v12.py path/to/input.tif --checkpoint v12_multi/run_v12_embassy/best.pt --output output/result.svg

# Legacy V10 Dual-Head (pure crisp 300/600 DPI prints)
python v10_multi/infer_v10.py path/to/input.tif --output output/result.svg
```

### CLI Arguments (`v10_multi/infer_v10.py`)
| Flag | Default | Description |
|---|---|---|
| `image` | *(required)* | Input raster image (`.tif`, `.png`, `.jpg`, `.bmp`) with dark text on light background |
| `--output` | `v10_prediction.svg` | Output path for the `.svg` crop; sibling files are written in the same folder |
| `--checkpoint` | `v10_multi/run_v10/best.pt` | Path to `.pt` checkpoint |
| `--config` | `v6_multi/run_v6/export_config.json` | Vectorizer config (`tolerance=0.25`, `smoothing=0.8`, `corner_angle=55`) |
| `--already-framed` | `False` | Skip auto line segmentation when input is already a `256×256` normalized tile |

### Generated Output Files
Running `--output out/sample.svg` produces 5 files:
1. **`out/sample_page.pdf`** — **Best for Adobe Illustrator**: full original page dimensions with DPI physical size preserved when DPI metadata exists in the input image.
2. **`out/sample_page.svg`** — Full-page SVG aligned to the input page coordinates.
3. **`out/sample.svg`** — Normalized crop SVG (identical to `_page.svg` when multiple regions are detected).
4. **`out/sample.png`** — White-background raster preview of `sample.svg`.
5. **`out/sample.json`** — Inspection report (`anchor_points`, `cubic_segments`, `line_segments`, `closed_contours`, `legacy_fallback_regions`, `checkpoint_sha256`).

### Tips for Best Illustrator Results
- Prefer **`.tif` or `.png` with explicit DPI metadata (e.g. 300 DPI or 600 DPI)** on clean white background. `.jpg` without DPI metadata exports at `1 px = 1 pt` (`72 DPI` pixel size) and JPEG ringing around strokes can slightly increase node count.
- **Adjusting corner strictness without retraining:** `v10_multi/compact_curves_v10.py` uses `3×3` Peak-NMS gating (`CornerProb < 0.08` rejects smooth fillets, `3×3 NMS >= 0.36` or `prob >= 0.40` preserves crisp vertices, `0.08–0.36` verifies Poisson-weighted tangent rays with `lam = 2.5`).

---

## 4. Connecting the AI Agent Skill

Prebuilt Skill definitions are included in both standard locations:
- Canonical skill: [`.agents/skills/glyph-vector-v10/SKILL.md`](.agents/skills/glyph-vector-v10/SKILL.md)
- Claude Code mirror: [`.claude/skills/glyph-vector-v10/SKILL.md`](.claude/skills/glyph-vector-v10/SKILL.md)

Compatible agents (**Antigravity**, **Claude Code**, **Codex**, **Cursor**) automatically discover `.agents/skills/` or `.claude/skills/` when opened inside the cloned repository. To install globally for Antigravity/Codex/Claude, copy the `glyph-vector-v10` folder into `~/.agents/skills/` or `~/.claude/skills/`.

---

## 5. Connecting the MCP Server (`glyph_vector_mcp.py`)

A lightweight stdio **Model Context Protocol (MCP)** server is included at [`mcp_server/glyph_vector_mcp.py`](mcp_server/glyph_vector_mcp.py) (see [`mcp_server/README.md`](mcp_server/README.md) for client-specific examples).

### Available MCP Tools
1. **`vectorize_image(image_path, output_svg="", checkpoint="", config="", already_framed=False)`**
   Runs the cached V13 pipeline (same as `v13_multi/infer_v13.py`: default checkpoint, V13 post-processing, join smoothing) on a raster glyph image, generates `_v13.svg` / `_page.svg` / `_page.pdf` / `.png` / `.json`, and automatically computes **IoU** and **mean boundary distance (px)** against the input raster. Pass `config="D:/glyph_vector/v6_multi/run_v6/export_config.json"` to turn join smoothing off.
2. **`inspect_glyph_image(image_path)`**
   Inspects image resolution, DPI metadata, input profile, ink coverage, estimated stroke width, and the line regions the V13 pipeline will vectorize.
3. **`get_model_info()`**
   Reports the pipeline (`v13`), loaded checkpoint path (default `v14_multi/run_v14_tron/moc_v14b8_a50.pt` since 2026-12-07; GeoPrim before that), SHA-256, active device (`cuda`/`cpu`), parameter count (`432,058`), and export config.

### Example MCP Client Config (`mcp_config.json` / `claude_desktop_config.json` / `.cursor/mcp.json`)
Replace `/path/to/python` and `/path/to/glyph-vector` with your actual paths (on Windows, use forward slashes or escaped backslashes):

```json
{
  "mcpServers": {
    "glyph-vector": {
      "command": "C:/Users/Admin/Anaconda3/python.exe",
      "args": [
        "D:/glyph_vector/mcp_server/glyph_vector_mcp.py"
      ]
    }
  }
}
```

### Quick Test (CLI smoke check)
```bash
python mcp_server/glyph_vector_mcp.py --self-test
```

---

## 6. Training Methodology, Datasets & Reproduction (V11 → V12 → V12-CyrPack → V12-Embassy)

> Full V12/CyrPack/Embassy data pipeline & training details are also documented in [`v12_multi/README.md`](v12_multi/README.md).

### How New Training Data Is Generated (No Manual Raster Tracing Needed)
1. **Vector Ground-Truth Generation (`uharfbuzz` + `fontTools` + Shapely):**
   - **Typography:** Rather than saving tens of thousands of loose `.svg`/`.png` pairs to disk, Python reads exact vector glyphs directly from static `.ttf`/`.otf` font files (`UltraFineGlyphPen` + `rings_to_nonzero_geom`), shapes multi-line packaging layouts (`uharfbuzz`), and constructs clean vector geometry **in memory**.
   - **Parametric Geometry:** Synthetic straight barcodes (`v12_straight_primitives.py`), straight+arc hybrids, sharp vs micro-filleted corners (`v9_hard_primitives.py`), and technical icons (`technical_label_primitives.py`).
2. **Exact Label Extraction (`union_sdf_and_corners_v9`):**
   - Computes continuous signed distance fields (`SDF`) and Gaussian sharp-corner heatmaps (`corner_map`) directly from the **clean undegraded vector polygons**, giving subpixel boundary and vertex truth.
3. **Realistic Input Degradation (`degrade_v11_blur` / `degrade_v12`):**
   - Renders clean SVGs via `cairosvg.svg2png`, then generates paired degraded raster inputs (`clean_256`, `ai_soft_upscale` via downscale→Lanczos→GaussianBlur+JPEG, `jpeg_small_upscale` via downscale→low-Q JPEG→bicubic/Lanczos, and `soft_scan`) plus alternating `apply_dehalo` normalization, stored as `.npy` shards (`data_cache/`, `data_cache_cyrpack/`).
4. **Loss & Continual Learning Strategy (Zero Catastrophic Forgetting):**
   - **V11 (`v11_multi/train_v11_blur_gpu.py`):** Warm-started from V10 with thin-stroke/narrow-gap focal weighting (`thin_gap_zone`), L2-SP regularization (`250.0`), and Experience Replay from V9/V8.
   - **V12 (`v12_multi/train_v12_gpu.py`, `23,524` samples/epoch, 6 epochs):** Warm-started from `v11_multi/run_v11_blur/blur_specialist.pt` (`L2-SP = 150.0`), mixing V12 (`10,924`) + V11 (`3,600`) + V9 (`5,200`) + V8 (`3,800`). Adds **Straight-Edge Tangential Curvature Loss** (`curv_t` 2nd derivative along smoothed `7×7` straight boundary normals) + straight-normal alignment while preserving curved normal cosine and corner Peak Loss.
   - **V12-CyrPack (`v12_multi/train_v12_cyrpack_gpu.py`, `16,410` samples/epoch, 5 epochs):** Warm-started from `v12_multi/run_v12/best.pt` (`L2-SP = 120.0`), mixing `data_cache_cyrpack` (`4,910` samples from 18 Windows Cyrillic/Latin geometric sans font pairs such as `Montserrat`, `Artifakt Element`, `Century Gothic`, `Swis721`, `Segoe UI`, `Arial`, `Futura BT`; held-out weights for val/test) with V12 (`5,500`) + V11 (`2,500`) + V9 (`3,500`) replay, guarded by a **Non-Regression Gate** across all validation splits.
   - **V12-Embassy (`v12_multi/train_v12_embassy_gpu.py`, `15,200` samples/epoch, 5 epochs):** Warm-started from `v12_multi/run_v12_cyrpack/best.pt` (`L2-SP = 120.0`), mixing `data_cache_embassy` (`4,800` samples built from `22` Windows fonts across connecting calligraphy like `Embassy BT`, `Edwardian`, `Scriptina`, `French Vanilla`, `Kaufmann BT`, `Segoe Script`, plus `Bodoni` serifs and `Clarendon`/`Rockwell`/`GeoSlab703` slabs; `6` disjoint val and `6` disjoint test fonts) with V12 (`4,800`) + V12-CyrPack (`2,400`) + V9 (`3,200`) experience replay and non-regression gating (`val_embassy`, `val_v12`, `val_v9`).

### Rebuild & Retrain Commands
Multi-gigabyte `.npy` training caches (`data_cache/`, `data_cache_cyrpack/`, `data_cache_embassy/`), evaluation PNG dumps (`**/predictions/`), and downloaded `.ttf`/`.otf`/`.ttc` font packs (`v7_fonts/`, `v8_fonts/`) are excluded via `.gitignore`.

```bash
pip install -r requirements-train.txt

# 1. Optional V10 from scratch
python v7_multi/fetch_v7_fonts.py
python v7_multi/prepare_fonts_static.py
python v8_multi/fetch_v8_fonts.py
python v7_multi/prepare_v7_data.py
python v8_multi/prepare_v8_data.py
python v9_multi/prepare_v9_data.py
python v9_multi/train_v9_gpu.py --epochs 12 --lr 0.0015
python v10_multi/train_v10_gpu.py --epochs 6 --sdf-lr 5e-5 --corner-lr 7e-4

# 2. V11 -> V12 -> V12-CyrPack Continual Training
python v11_multi/prepare_v11_blur_data.py --workers 12
python v11_multi/train_v11_blur_gpu.py --epochs 6 --l2sp 250.0
python v12_multi/prepare_v12_data.py --workers 12
python v12_multi/train_v12_gpu.py --epochs 6 --batch-size 32 --l2sp 150.0
python v12_multi/prepare_cyrpack_data.py --workers 12
python v12_multi/train_v12_cyrpack_gpu.py --epochs 5 --batch-size 32 --l2sp 120.0
python v12_multi/prepare_embassy_script_data.py --workers 12
python v12_multi/train_v12_embassy_gpu.py --epochs 5 --batch-size 32 --l2sp 120.0
python v12_multi/evaluate_v12.py --checkpoint v12_multi/run_v12_embassy/best.pt --splits test_embassy test_cyrpack test_v12
```

## Available Model Checkpoints
- **V12-Embassy Dual-Head (Latest Calligraphy Script + Bodoni/Slab + V12/CyrPack):** `v12_multi/run_v12_embassy/best.pt` (`1.67 MB`)
- **V12-CyrPack Dual-Head (Cyrillic/Packaging + Straightness):** `v12_multi/run_v12_cyrpack/best.pt` (`1.67 MB`)
- **V12 Dual-Head (Minimal-Anchor Barcodes/General):** `v12_multi/run_v12/best.pt` (`1.67 MB`)
- **V11 Blur/JPEG Specialist:** `v11_multi/run_v11_blur/blur_specialist.pt` (`1.67 MB`)
- **V10 Dual-Head (Crisp Print Specialist):** `v10_multi/run_v10/best.pt` (`1.67 MB`, Normal/Eikonal SDF + Peak-NMS CornerProb)
- **V9 Dual-Head:** `v9_multi/run_v9/best.pt` (`1.67 MB`, frozen V8 SDF + trained `corner_head`)
- **V8 SDF-only:** `v8_multi/run_v8/best.pt` (`1.57 MB`)
- **V7 Multilingual Baseline:** `v7_multi/run_v7/best.pt` (`1.57 MB`)
- **V6 Latin/Vietnamese:** `v6_multi/run_v6/best.pt` (`1.57 MB`)
