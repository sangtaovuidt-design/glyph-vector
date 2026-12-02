# Glyph Vector V12, V12-CyrPack & V12-Embassy (Minimal-Anchor + Straightness Loss + Specialization)

V12 builds directly on V10/V11 (`GlyphBoundaryNetV10`, `432,058` params, dual head: SDF + Sharp-Corner probability) with three goals:
1. **Minimize redundant anchor points on straight edges** (barcodes, straight glyph stems, rectilinear technical labels → `2` anchors per straight edge `'L'`) while preserving smooth circular/oval curves (`O, D, B, S`) and crisp sharp corners.
2. **Specialize on geometric Cyrillic + mixed RU/EN packaging typography (`V12-CyrPack`)** (`Montserrat`, `Artifakt Element`, `Century Gothic`, `Swis721`, `Segoe UI`, `Arial`, `Futura BT`, etc.) with dense bold uppercase headers + small regular multi-line text blocks.
3. **Specialize on connecting calligraphy scripts, high-contrast Bodoni serifs, and heavy slab serifs (`V12-Embassy`)** (`Embassy BT`, `Edwardian`, `Scriptina`, `French Vanilla`, `Kaufmann BT`, `Segoe Script`, `Bodoni`, `Clarendon`, `Rockwell`, `GeoSlab703`, etc.) while keeping full V12/V12-CyrPack capabilities via continual learning.

---

## 1. Training Methodology (Phương pháp dữ liệu & Huấn luyện)

### A. Synthetic Vector-to-Raster Ground Truth Pipeline (không dùng ảnh trace thô làm nhãn)
Instead of tracing raster scans by hand to produce noisy training targets, all training pairs `(x, yw)` are generated **directly from exact vector geometry**:

1. **Vector Source (`uharfbuzz` + `fontTools` + Shapely):**
   - **Typography:** Static `.ttf`/`.otf` fonts shaped via HarfBuzz (`v7_shaping.shape_text_runs`), outlined cleanly with `UltraFineGlyphPen(step=0.18)` and resolved with `rings_to_nonzero_geom` into exact vector polygons.
     - `prepare_v12_data.py`: multi-script packaging Latin, Cyrillic, Vietnamese, CJK, Arabic + straight/arc/corner hybrids.
     - `prepare_cyrpack_data.py`: `18` train font weight pairs / `4` val pairs / `6` test pairs across **disjoint font weights/families** (`CyrPack` layouts: `cyrpack_mixed_block`, `cyrpack_bold_header`, `cyrpack_body_dense`, `cyrpack_word_closeup`).
     - `prepare_embassy_script_data.py`: `22` Windows train fonts (`10` connecting calligraphy fonts incl. `Embassy BT`, `UTM EdwardianKT`, `UTM Scriptina KT`, `UTM French Vanilla`, `Kaufmann BT`, `segoesc`, `MTCORSVA`, `hlscriptibk2`, `VnCommercial-Script-Italic`, `AnkeCalligraphthuphap`; `5` high-contrast serifs incl. `Bodoni Bd/Bk BT`, `Century751`, `UTM Centur`; `7` heavy slabs incl. `Clarendon BT/Blk`, `GeoSlab703`, `UTM Rockwell`, `AlfaSlabOne`, `UTM CopperplateB`, `RobotoSlab-Black`) with **6 disjoint val** and **6 disjoint test** fonts → `4,800` train images (`2,400` targets: `3,000` `embassy_callig`, `750` `embassy_modern_serif`, `1,050` `embassy_slab_display`), `600` val, `520` held-out test images.
   - **Parametric Geometry Primitives:** `v12_straight_primitives.py` (`multi_width_barcode`, `straight_plus_arc`, `angled_polygon_bars`), `v9_hard_primitives.py` (sharp vs micro-fillet contrast pairs), `technical_label_primitives.py`.
2. **Ground-Truth Target (`yw`, `[2, 256, 256]` float16):**
   - Computed directly from the **clean, undegraded vector polygons** via `union_sdf_and_corners_v9`:
     - Channel 0: Continuous Signed Distance Field (`SDF`, `DISTANCE_SCALE = 12.0`).
     - Channel 1: Sharp-corner Gaussian heatmap (`corner_map`, vertices turning `>= 38°`).
3. **Realistic Input Degradation (`degrade_v12` → `x`, `[2, 256, 256]` float16):**
   - Clean SVG is rasterized via `cairosvg.svg2png` into 2 input views per target using 4 profiles (with alternating `apply_dehalo`):
     - `clean_256`: Crisp native 256×256 print raster.
     - `ai_soft_upscale`: Downsampled `0.45–0.78×` → `LANCZOS` upscale → `GaussianBlur(0.35–0.85)` + optional JPEG (`Q=76–94`), simulating AI soft-upscaled packaging edges.
     - `jpeg_small_upscale`: Downsampled `0.28–0.46×` → JPEG (`Q=60–88`) → `LANCZOS`/`BICUBIC` upscale, simulating low-res compressed text.
     - `soft_scan`: `GaussianBlur(0.45–1.15)` + optional JPEG (`Q=72–92`).
   - Stored as zero-copy memory-mapped `.npy` arrays (`*_x.npy`, `*_yw.npy`, `*_indices.npy`, `*_cats.json`) for fast GPU streaming.

### B. Training Objectives (`loss_fn_v12` in `train_v12_gpu.py`)
1. **Thin-Gap Weighted SDF Loss (`SmoothL1`, `beta=0.04`):** Boundary weighting `(1 + 6 * exp(-6|y|))` boosted by `1.2×` inside narrow gaps/thin stems (`|y| < 0.22` and `5×5 max|y| <= 0.26`).
2. **Straight-Edge Flatness & Normal Alignment (V12 Key Addition):**
   - Straight boundary pixels are detected automatically from GT SDF where `|y| < 0.28`, `corner_map < 0.14`, and local `7×7` normal alignment `min_align7 >= 0.9975` (`<= ~4°` bend).
   - Penalizes both **normal drift** against smoothed GT normal (`avg7`) and **tangential second derivative** `curv_t = tx²·sdf_xx + 2·tx·ty·sdf_xy + ty²·sdf_yy` (`0.065 * l_straight_norm + 0.10 * l_straight_curv`), suppressing edge wobble on barcode bars & straight stems without blunting corners or flattening circular curves.
3. **Curve Normal Cosine & Eikonal Regularizer:** Standard normal cosine (`0.035`) on non-straight smooth arcs (`curve_band`) + gradient magnitude constraint (`0.015 * |12·||∇sdf|| - 1|`).
4. **Sharp-Corner Supervision:** Weighted BCE + `3.5 * Peak Loss` + `0.25 * Dice` on `corner_map`.
5. **Continual Learning Regularization:** **L2-SP Anchoring** (`150.0` in V12 from V11 Blur Specialist; `120.0` in V12-CyrPack from V12 `best.pt`) to prevent catastrophic forgetting.

### C. Experience Replay & Non-Regression Gate
- **Stage 1 — `V12` (`train_v12_gpu.py`, 6 epochs, `23,524` samples/epoch):**
  - Warm-start: `v11_multi/run_v11_blur/blur_specialist.pt`
  - Mix: `10,924` (`v12_multi`) + `3,600` (`v11_multi`) + `5,200` (`v9_multi`) + `3,800` (`v8_multi`)
  - Checkpoint: `run_v12/best.pt` (Epoch 6; all 6 epochs passed `gate=True` across `val_v11`, `val_v9`, `val_v8`).
- **Stage 2 — `V12-CyrPack` (`train_v12_cyrpack_gpu.py`, 5 epochs, `16,410` samples/epoch):**
  - Warm-start: `v12_multi/run_v12/best.pt`
  - Mix: `4,910` (`data_cache_cyrpack`) + `5,500` (`v12_multi`) + `2,500` (`v11_multi`) + `3,500` (`v9_multi`)
  - Checkpoint: `run_v12_cyrpack/best.pt` (Epoch 3; all 5 epochs passed `gate=True` across `val_v12`, `val_v11`, `val_v9`).
- **Stage 3 — `V12-Embassy` (`train_v12_embassy_gpu.py`, 5 epochs, `15,200` samples/epoch):**
  - Warm-start: `v12_multi/run_v12_cyrpack/best.pt` (`L2-SP = 120.0`)
  - Mix: `4,800` (`data_cache_embassy`) + `4,800` (`v12_multi`) + `2,400` (`data_cache_cyrpack`) + `3,200` (`v9_multi`)
  - Non-regression Gate: `val_v12` (`mask_iou` `0.96753`, `corner_peak_nms_f1` `0.75337`), `val_v9` (`mask_iou` `0.98842`, `corner_peak_nms_f1` `0.75398`), `val_embassy` (`mask_iou` `0.95824`, `thin_gap_iou` `0.91731`, `corner_peak_nms_f1` `0.75096` vs baseline `0.7189`).
  - Checkpoint: `run_v12_embassy/best.pt` (Epoch 5; `1,259.6 s` on CUDA GPU; all 5 epochs passed `gate=True`).

---

## 2. Minimal-Anchor Vectorizer Pipeline (`bezier_cleanup_v12.py`, `compact_curves_v12.py`, `exporter_v12.py`)
1. `consolidate_straights`: Fast batch local check for near-flat `C -> L` (with `_is_flat_bow` protecting real optical bows), short-stub collinear pair merging (`< 5 px`), and `O(M)` `consolidate_straight_runs` merging long straight sequences via **Orthogonal Total Least Squares (`_fit_tls_line_endpoints`)**.
2. `collapse_corner_bevel_stubs`: Collapses tiny corner bevel/stair steps (`<= 2.4 px` flanked by straight `'L'` rays) to their exact ray intersection vertex.
3. **Foundry Curve Passes Preserved + Spatial KD-Tree Acceleration:** Extrema `X/Y` De Casteljau split (`split_extrema`), axial H/V handle snapping, S-curve inflection nodes (`split_inflections`), redundant smooth cubic merging, handle evening (`even_handles`), and mandatory magic-triangle clamping (`cap_handles`). In `_points_to_segments_max_dist`, large contours (`N × M > 12,000`, e.g., connected `Embassy BT` cursive runs) use `scipy.spatial.cKDTree` (`k=24`) with chunked `'L'` polyline sampling (`<= 6 px`) and cached reference polylines, cutting full-page inference on long cursive words from `> 360 s` to `~40–57 s`.
4. **Exporter Quality & Fallback Guard:** Exact point-to-polyline deviation checking (`segments_max_deviation`), perimeter-aware `min_iou` tolerance for thin long barcode bars, and `_clean_fallback_svg` cleanup on rare fallback components.
5. Verified by `test_bezier_cleanup_v12.py` (`ALL BEZIER CLEANUP V12 TESTS PASSED`).

---

## 3. Verified Evaluation Results

| Split / Target | Baseline / Prior | `V12` (`run_v12/best.pt`) | `V12-CyrPack` (`run_v12_cyrpack/best.pt`) |
|---|---:|---:|---:|
| **`test_embassy`** (520 unseen script/serif/slab) | — | `IoU 0.93648`, `dist 0.1772 px`, `2,138` handle_v | **`IoU 0.93868` (`V12-Embassy`)**, **`dist 0.1721 px`**, `256` topo, **`2,002` handle_v** (`callig`: `999 → 809`) |
| **`test_cyrpack`** (492 unseen held-out fonts) | — | `IoU 0.90302`, `dist 0.1806 px`, `324.19` anchors (`97.33 L / 226.87 C`) | **`IoU 0.90686`** (`CyrPack`), **`dist 0.1726 px`**, **`323.51` anchors** (`100.64 L / 222.86 C`) |
| **`test_v12`** (898 barcodes/arcs/corners/fonts) | — | `IoU 0.96059`, `dist 0.1348 px`, `84.89` anchors, `199` fallback | **`IoU 0.96110`**, **`dist 0.1339 px`**, `85.24` anchors, **`192` fallback**, `2` col_l |
| **`test_v11_blur`** (1,040 blur/JPEG/tech) | V11: `IoU 0.91481`, `140.14` anchors, `361` col_l | `IoU 0.91426`, **`124.43` anchors (`-11.2%`)**, **`4` col_l** | — |
| └ `v11_tech_barcode_bars` (50 tiles) | V11: `IoU 0.94564`, `172.64` anchors, `28` fb | **`IoU 0.94681`**, **`100.72` anchors (`-41.7%`)**, **`11` fb** | — |
| **`test_v9`** (740 sharp/fillet/multi-script) | V11/V10: `IoU 0.98406`, `47.89` anchors, `49` col_l | `IoU 0.98217`, **`44.09` anchors (`-7.9%`)**, **`1` col_l** | — |

Real packaging & typography demos in `v12_multi/test_outputs/`:
- `qg7caj` (`media_1796145195997_8d6d5527.tif`): `7,741 -> 7,221` anchors (`-520` anchors; `28/39` barcode bars collapsed cleanly to `4 L` rectangles, `IoU = 0.98751`, `mean_boundary_distance = 0.071 px`).
- Russian/English geometric packaging PNG (`media_1796176854351_0fb7ce03.png`): `IoU = 0.97178`, `mean_boundary_distance = 0.04802 px` (`3,630 L` / `5,132 C`).
- `SDASDASCX` (`sdasdascx_before_v12_page.svg` → `sdasdascx_after_embassy_page.svg`, `2480×3508` 300 DPI Bodoni + connected **Embassy BT** + Slab Serif): handle-triangle violations **`190 → 0`**, anchors `1,595 → 1,462` (`1,300 C / 295 L → 1,069 C / 393 L`), SVG size `104,317 B → 89,887 B` (`-13.8%`), `IoU = 0.98976` (`dist = 0.1047 px`); connected Embassy BT word `path[8]` recovered from 100% legacy fallback (`M=12, L=0, C=635`) to clean neural vector **`M=11, L=86, C=402`** (`-23.1%` segments, `0` handle errors).

---

## 4. Usage & Reproduction

### Inference
```bash
# General V12 (minimal-anchor barcodes + curves + sharp corners)
python v12_multi/infer_v12.py path/to/input.tif --checkpoint v12_multi/run_v12/best.pt --output out/result.svg

# V12-CyrPack (recommended for Russian Cyrillic + Latin geometric packaging text)
python v12_multi/infer_v12.py path/to/input.png --checkpoint v12_multi/run_v12_cyrpack/best.pt --output out/result.svg

# V12-Embassy (recommended for Embassy BT / calligraphy script + Bodoni/Clarendon display + V12/CyrPack replay)
python v12_multi/infer_v12.py path/to/input.tif --checkpoint v12_multi/run_v12_embassy/best.pt --output out/result.svg
```

### Rebuilding Datasets & Retraining
```bash
python v12_multi/test_bezier_cleanup_v12.py
python v12_multi/prepare_v12_data.py --workers 12
python v12_multi/train_v12_gpu.py --epochs 6 --batch-size 32 --l2sp 150.0
python v12_multi/prepare_cyrpack_data.py --workers 12
python v12_multi/train_v12_cyrpack_gpu.py --epochs 5 --batch-size 32 --l2sp 120.0
python v12_multi/prepare_embassy_script_data.py --workers 12
python v12_multi/train_v12_embassy_gpu.py --epochs 5 --batch-size 32 --l2sp 120.0
python v12_multi/evaluate_v12.py --checkpoint v12_multi/run_v12_embassy/best.pt --splits test_embassy test_cyrpack test_v12
```
