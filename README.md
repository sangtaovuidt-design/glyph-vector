# Glyph Vector (V4 → V10 Dual-Head)

Neural SDF + Sharp-Corner probability (`GlyphBoundaryNetV10`, `432,058` parameters) raster-to-vector glyph outline recovery system, designed to produce clean Adobe Illustrator-ready Bézier curves (`SVG` & `PDF`) from black-on-white raster typography.

Supports:
- **Latin & Vietnamese** (diacritics, italic shear, touching glyphs, multi-glyph strips) (`V5`, `V6`)
- **CJK ideographs** (sparse to dense strokes, serif `uroko` tips, teardrops) (`V7`, `V8`, `V9`, `V10`)
- **Arabic & Persian RTL** (HarfBuzz `uharfbuzz` OpenType contextual shaping, ligatures, `harakat`, `nuqta` dots) (`V7`)
- **Calligraphy** (Latin script, Chinese brush/running/grass script, Arabic Nastaliq/Ruqaa) (`V7`)
- **Small rounded fillets vs sharp corners (`V9` → `V10`)**: V10 upgrades V9 with ICCV 2023-inspired **Normal Cosine + Eikonal SDF refinement**, **`Peak Loss` corner sharpening**, **`3×3 Peak NMS`** corner localization, and **Poisson-weighted Dual Contouring** (`lam = 2.5`).

---

## 1. Benchmark Summary (V10 Verified SVG Evaluation)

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

### Basic inference (V10 Dual-Head — Recommended)
```bash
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
   Runs cached V10 Dual-Head inference on a raster glyph image, generates `.svg` / `_page.svg` / `_page.pdf` / `.png` / `.json`, and automatically computes **IoU** and **mean boundary distance (px)** against the input raster.
2. **`inspect_glyph_image(image_path)`**
   Inspects image resolution, DPI metadata, ink coverage, estimated stroke width, and line-segmentation bounding boxes before vectorizing.
3. **`get_model_info()`**
   Reports loaded V10 checkpoint path, SHA-256, active device (`cuda`/`cpu`), parameter count (`432,058`), and export config.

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

## 6. Regenerating Fonts & Training Caches (Optional)

Multi-gigabyte `.npy` training caches (`data_cache/`), evaluation PNG dumps (`**/predictions/`), and downloaded `.ttf`/`.otf`/`.ttc` font packs (`v7_fonts/`, `v8_fonts/`) are excluded via `.gitignore`. To rebuild V10 from scratch:

```bash
pip install -r requirements-train.txt
python v7_multi/fetch_v7_fonts.py
python v7_multi/prepare_fonts_static.py
python v8_multi/fetch_v8_fonts.py
python v7_multi/prepare_v7_data.py
python v8_multi/prepare_v8_data.py
python v9_multi/prepare_v9_data.py
python v9_multi/train_v9_gpu.py --epochs 12 --lr 0.0015
python v10_multi/train_v10_gpu.py --epochs 6 --sdf-lr 5e-5 --corner-lr 7e-4
python v10_multi/evaluate_v10.py
```

## Available Model Checkpoints
- **V10 Dual-Head (Recommended):** `v10_multi/run_v10/best.pt` (`1.67 MB`, Normal/Eikonal SDF + Peak-NMS CornerProb)
- **V9 Dual-Head:** `v9_multi/run_v9/best.pt` (`1.67 MB`, frozen V8 SDF + trained `corner_head`)
- **V8 SDF-only:** `v8_multi/run_v8/best.pt` (`1.57 MB`)
- **V7 Multilingual Baseline:** `v7_multi/run_v7/best.pt` (`1.57 MB`)
- **V6 Latin/Vietnamese:** `v6_multi/run_v6/best.pt` (`1.57 MB`)
