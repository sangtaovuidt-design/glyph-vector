# Glyph Vector (V4 → V9 Dual-Head)

Neural SDF + Sharp-Corner probability (`GlyphBoundaryNetV9`, `432,058` parameters) raster-to-vector glyph outline recovery system, designed to produce clean Adobe Illustrator-ready Bézier curves (`SVG` & `PDF`) from black-on-white raster typography.

Supports:
- **Latin & Vietnamese** (diacritics, italic shear, touching glyphs, multi-glyph strips) (`V5`, `V6`)
- **CJK ideographs** (sparse to dense strokes, serif `uroko` tips, teardrops) (`V7`, `V8`, `V9`)
- **Arabic & Persian RTL** (HarfBuzz `uharfbuzz` OpenType contextual shaping, ligatures, `harakat`, `nuqta` dots) (`V7`)
- **Calligraphy** (Latin script, Chinese brush/running/grass script, Arabic Nastaliq/Ruqaa) (`V7`)
- **Small rounded fillets vs sharp corners** (**V9 Dual-Head** freezes V8 SDF and trains a dedicated 24-channel `corner_head`, keeping sharp vertices crisp while fitting smooth `G1` curves on `R ≈ 1.2–6.0 px` fillets)

---

## 1. Benchmark Summary (V9 Verified SVG Evaluation)

Evaluated via `v9_multi/evaluate_v9.py` (`v9_multi/run_v9/all_eval_summary.json`, checkpoint `v9_multi/run_v9/best.pt` epoch 8):

| Test Suite | Images | Mean IoU | Boundary Dist | Mean Anchors | Topology Match |
|---|---:|---:|---:|---:|---:|
| `test_v9` (micro-fillets, sharp contrast, rounded serif/Arab/CJK) | 740 | `0.98502` | `0.0962 px` | `41.77` | `677 / 740` |
| `test_v8` (micro-fillets + V8 multi-script replay) | 1,160 | `0.98157` | `0.1002 px` | `52.95` | `1,008 / 1,160` |
| `test_v7` (CJK, Arabic, Calligraphy, Latin/VI) | 1,310 | `0.97707` | `0.1145 px` | `74.79` | `1,072 / 1,310` |
| `v6_test_multi` (Latin/Vietnamese multi-glyph) | 620 | `0.97559` | `0.1095 px` | `54.63` | `545 / 620` |
| `v5_test_single` (single-glyph Latin/VI) | 1,176 | `0.98942` | `0.1017 px` | `27.79` | `1,168 / 1,176` |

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
- Easiest fix: install **Inkscape** (`C:\Program Files\Inkscape\bin`) — `v9_multi/infer_v9.py` and `mcp_server/glyph_vector_mcp.py` automatically register `C:\Program Files\Inkscape\bin` via `os.add_dll_directory` on Windows.
- Alternatively, add a folder containing `libcairo-2.dll` to your system `PATH`.

**GPU acceleration (optional for inference, recommended for training):**
- Inference works out of the box on **CPU** (takes a few seconds per page) or **NVIDIA CUDA GPU** (`torch` with CUDA installed, e.g. `cu118`/`cu121`).

### B. Full Training & Evaluation Environment
To regenerate datasets (`fetch_*_fonts.py`, `prepare_v9_data.py`), train (`train_v9_gpu.py`), or run full SVG evaluation (`evaluate_v9.py`):

```bash
pip install -r requirements-train.txt
```

*(On Google Colab: clone the repo, `pip install -r requirements-train.txt`, run the font/data scripts in Section 6, and run `train_v9_gpu.py` on T4/L4/A100 GPU.)*

---

## 3. Usage (CLI & Adobe Illustrator Workflow)

### Basic inference (V9 Dual-Head — Recommended)
```bash
python v9_multi/infer_v9.py path/to/input.tif --output output/result.svg
```

### CLI Arguments (`v9_multi/infer_v9.py`)
| Flag | Default | Description |
|---|---|---|
| `image` | *(required)* | Input raster image (`.tif`, `.png`, `.jpg`, `.bmp`) with dark text on light background |
| `--output` | `v9_prediction.svg` | Output path for the `.svg` crop; sibling files are written in the same folder |
| `--checkpoint` | `v9_multi/run_v9/best.pt` | Path to `.pt` checkpoint |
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
- **Adjusting corner strictness without retraining:** `v9_multi/compact_curves_v9.py` uses two-layer gating (`CornerProb < 0.08` rejects smooth fillets, `>= 0.40` preserves crisp vertices, `0.08–0.40` verifies geometric straight rays).

---

## 4. Connecting the AI Agent Skill

Prebuilt Skill definitions are included in both standard locations:
- Canonical skill: [`.agents/skills/glyph-vector-v9/SKILL.md`](.agents/skills/glyph-vector-v9/SKILL.md)
- Claude Code mirror: [`.claude/skills/glyph-vector-v9/SKILL.md`](.claude/skills/glyph-vector-v9/SKILL.md)

Compatible agents (**Antigravity**, **Claude Code**, **Codex**, **Cursor**) automatically discover `.agents/skills/` or `.claude/skills/` when opened inside the cloned repository. To install globally for Antigravity/Codex/Claude, copy the `glyph-vector-v9` folder into `~/.agents/skills/` or `~/.claude/skills/`.

---

## 5. Connecting the MCP Server (`glyph_vector_mcp.py`)

A lightweight stdio **Model Context Protocol (MCP)** server is included at [`mcp_server/glyph_vector_mcp.py`](mcp_server/glyph_vector_mcp.py) (see [`mcp_server/README.md`](mcp_server/README.md) for client-specific examples).

### Available MCP Tools
1. **`vectorize_image(image_path, output_svg="", checkpoint="", config="", already_framed=False)`**
   Runs cached V9 Dual-Head inference on a raster glyph image, generates `.svg` / `_page.svg` / `_page.pdf` / `.png` / `.json`, and automatically computes **IoU** and **mean boundary distance (px)** against the input raster.
2. **`inspect_glyph_image(image_path)`**
   Inspects image resolution, DPI metadata, ink coverage, estimated stroke width, and line-segmentation bounding boxes before vectorizing.
3. **`get_model_info()`**
   Reports loaded V9 checkpoint path, SHA-256, active device (`cuda`/`cpu`), parameter count (`432,058`), and export config.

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

Multi-gigabyte `.npy` training caches (`data_cache/`), evaluation PNG dumps (`**/predictions/`), and downloaded `.ttf`/`.otf`/`.ttc` font packs (`v7_fonts/`, `v8_fonts/`) are excluded via `.gitignore`. To rebuild V9 from scratch:

```bash
pip install -r requirements-train.txt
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

## Available Model Checkpoints
- **V9 Dual-Head (Recommended):** `v9_multi/run_v9/best.pt` (`1.67 MB`, frozen V8 SDF + trained `corner_head`)
- **V8 SDF-only:** `v8_multi/run_v8/best.pt` (`1.57 MB`)
- **V7 Multilingual Baseline:** `v7_multi/run_v7/best.pt` (`1.57 MB`)
- **V6 Latin/Vietnamese:** `v6_multi/run_v6/best.pt` (`1.57 MB`)
