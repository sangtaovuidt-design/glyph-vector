"""Unit and geometry regression tests for V13 Phase 1 (4-C Ellipse Fit, Acute Tip Sharpening, Micro-Island Rescue)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bezier_cleanup_v13 import (  # noqa: E402
    audit_contour_structure,
    cleanup_contour_v13,
    collapse_wavy_straight_spans_v13,
    flatten_and_merge_straights_v13,
    sharpen_acute_corner_bevels_v13,
    snap_hv_straight_lines_v13,
)
from compact_curves_v13 import contour_segments_v13, field_to_svg_v13, try_fit_ellipse_4c  # noqa: E402
from exporter_v13 import export_v13  # noqa: E402
from input_clean_v13 import clean_monochrome_array_v13, preprocess_crop_v13  # noqa: E402


def test_exact_4c_ellipse_and_tilted_oval():
    # 1. Axis-aligned giant oval (600x400 ellipse)
    th = np.linspace(0, 2 * math.pi, 600, endpoint=False)
    pts = np.column_stack((300.0 + 250.0 * np.cos(th), 200.0 + 160.0 * np.sin(th)))
    segs = try_fit_ellipse_4c(pts, tolerance=0.25)
    assert segs is not None and len(segs) == 4 and all(op == 'C' for op, _ in segs), f'Expected 4 C, got {len(segs) if segs else None}'
    au = audit_contour_structure(segs)
    assert au['handle_triangle_violations'] == 0
    assert au['extrema_hv_aligned'] == 4, f'Expected 4 H/V aligned extrema, got {au}'

    # 2. Tilted ellipse (28 deg)
    ang = math.radians(28.0)
    ca, sa = math.cos(ang), math.sin(ang)
    lx, ly = 120.0 * np.cos(th), 55.0 * np.sin(th)
    tilted = np.column_stack((150.0 + ca * lx - sa * ly, 120.0 + sa * lx + ca * ly))
    segs_t = contour_segments_v13(tilted, tolerance=0.25, smoothing=0.8)
    assert len(segs_t) == 4 and all(op == 'C' for op, _ in segs_t), f'Expected 4 C for tilted ellipse, got {len(segs_t)}'
    assert audit_contour_structure(segs_t)['handle_triangle_violations'] == 0


def test_acute_tip_preserved_on_sharp_triangle():
    # Build crisp ~24-deg acute needle triangle SDF on 128x128 grid
    H, W = 128, 128
    yy, xx = np.mgrid[:H, :W]
    # Triangle with base at x=20 (y=36..92) and acute tip at (x=114, y=64) -> interior tip angle ~31 deg
    px, py = xx + 0.5, yy + 0.5
    slope = (64.0 - 36.0) / (114.0 - 20.0)
    upper = (py - 64.0) >= -slope * (114.0 - px)
    lower = (py - 64.0) <= slope * (114.0 - px)
    inside = (px >= 20.0) & upper & lower
    sdf = (distance_transform_edt(inside) - distance_transform_edt(~inside)) / 12.0
    svg, info = field_to_svg_v13(sdf, width=W, height=H, tolerance=0.25)
    assert info['handle_triangle_violations'] == 0
    assert info['line_segments'] >= 3, f'Expected crisp straight lines on triangle, got {info}'
    # Check reconstructed SVG reaches x >= 111.5 at acute tip
    import re
    coords = [float(v) for v in re.findall(r'[-+]?\d*\.\d+', svg.split('d="')[1])]
    xs = coords[0::2]
    assert max(xs) >= 111.5, f'Acute tip got blunted! max_x={max(xs):.2f}'


def test_sharpen_mixed_bevel_stub():
    # Acute 30 deg bevel stub flanked by two straight rays
    segs = [
        ('L', np.array([[0.0, 0.0], [20.0, 4.0]])),
        ('L', np.array([[20.0, 4.0], [20.0, 5.2]])),  # blunt bevel stub 1.2px
        ('L', np.array([[20.0, 5.2], [0.0, 10.0]])),
        ('L', np.array([[0.0, 10.0], [0.0, 0.0]])),
    ]
    out = sharpen_acute_corner_bevels_v13(segs)
    assert len(out) == 3, f'Expected blunt stub collapsed to sharp 3-edge triangle, got {len(out)}'
    # Apex x should extend cleanly beyond 20.0!
    assert out[0][1][-1, 0] > 21.0, f'Expected crisp vertex extension > 21, got {out[0][1][-1]}'


def test_micro_counter_island_no_false_fallback():
    # Small 14x14 rounded black island (area ~45px) should NOT fall back in exporter_v13
    H, W = 32, 32
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot((xx + 0.5) - 16.0, (yy + 0.5) - 16.0)
    sdf = (3.8 - r) / 12.0  # area ~45 px
    cfg = json.loads(Path(r'D:\glyph_vector\v6_multi\run_v6\export_config.json').read_text(encoding='utf-8'))
    svg, info = export_v13(sdf, cfg, width=W, height=H)
    assert not info['legacy_fallback'], f'Small counter dot falsely fell back: {info}'
    assert info['ellipses_fitted_4c'] == 1, f'Expected 4-C ellipse on circle dot, got {info}'


def test_flat_wobble_cubics_and_hv_straight_lines():
    # Slightly tilted (~0.3 deg) horizontal/vertical rectangle with a 0.16px bow cubic on top edge
    segs = [
        ('C', np.array([[0.0, 0.1], [15.0, 0.29], [35.0, 0.28], [50.0, 0.3]])),   # nearly flat top (sag ~0.18px, dy=0.2px)
        ('L', np.array([[50.0, 0.3], [49.85, 40.0]])),                              # nearly vertical right edge (dx=0.15px)
        ('L', np.array([[49.85, 40.0], [0.05, 40.2]])),                             # nearly horizontal bottom (dy=0.2px)
        ('L', np.array([[0.05, 40.2], [0.0, 0.1]])),                                # nearly vertical left
    ]
    out = cleanup_contour_v13(segs, tolerance=0.25, max_deviation=0.24, full=True)
    assert len(out) == 4 and all(op == 'L' for op, _ in out), f'Expected 4 dead-straight L edges, got {out}'
    for op, q in out:
        dx, dy = abs(q[1, 0] - q[0, 0]), abs(q[1, 1] - q[0, 1])
        assert min(dx, dy) < 1e-6, f'Expected dead-level H/V edge, got dx={dx}, dy={dy}'


def test_clean_monochrome_prefilter_and_wavy_span_collapse():
    # 1. Synthetic noisy monochrome square with 7/250 haze, oscillating H-edge row, and 1-px speck
    img = np.full((64, 64), 7, dtype=np.uint8)
    img[16:48, 12:52] = 250
    img[24, 30] = 20  # isolated 1-px dark speck inside white square
    img[16, 16:48] = np.where((np.arange(32) % 2) == 0, 62, 82)
    cleaned = clean_monochrome_array_v13(img)
    assert cleaned[4, 4] == 0 and cleaned[30, 20] == 255, f'Expected 0/255 levels, got {cleaned[4, 4]}/{cleaned[30, 20]}'
    assert cleaned[24, 30] == 255, f'Expected 1-px speck cleaned to 255, got {cleaned[24, 30]}'
    mid_std_before = float(np.std(img[16, 20:44].astype(np.float32)))
    mid_std_after = float(np.std(cleaned[16, 20:44].astype(np.float32)))
    assert mid_std_after < mid_std_before * 0.5, f'Expected damped H-edge oscillation: {mid_std_before} -> {mid_std_after}'
    # Corner region must stay sharp (white inside [17,12], black outside [15,11])
    assert cleaned[17, 12] == 255 and cleaned[15, 11] == 0
    up = preprocess_crop_v13(img, scale=2.0, profile_name='CrispPrint')
    assert up.shape == (128, 128) and up[8, 8] == 0 and up[60, 60] == 255

    # 2. Multi-segment +/-0.35 px wavy horizontal span (>=25px) collapses into one dead-straight L
    wavy = [
        ('C', np.array([[0.0, 100.0], [15.0, 99.65], [30.0, 99.65], [45.0, 100.05]])),
        ('C', np.array([[45.0, 100.05], [60.0, 100.38], [75.0, 100.35], [90.0, 100.0]])),
        ('L', np.array([[90.0, 100.0], [90.0, 140.0]])),
        ('L', np.array([[90.0, 140.0], [0.0, 140.0]])),
        ('L', np.array([[0.0, 140.0], [0.0, 100.0]])),
    ]
    collapsed = collapse_wavy_straight_spans_v13(wavy, max_deviation=0.25)
    assert len(collapsed) == 4, f'Expected 4 segments after collapsing wavy top span, got {len(collapsed)}'
    snapped = cleanup_contour_v13(wavy, tolerance=0.25, max_deviation=0.24, full=True)
    assert len(snapped) == 4 and all(op == 'L' for op, _ in snapped), f'Expected 4 dead-straight L, got {snapped}'

    # 3. Upscaled (2.75x) ~4.8-deg slanted trapezoid wall with raster staircase ripple (+/-0.85 scaled px) -> single slanted L
    steps = []
    # Top edge
    steps.append(('L', np.array([[0.0, 0.0], [100.0, 0.0]])))
    # Right slanted wall (slope dx/dy = -1/12 over 480 scaled px) with 10 staircase zig-zags (~0.80 scaled px)
    pts_s = []
    for k in range(13):
        y = k * 40.0
        x = 100.0 - y / 12.0 + (0.75 if (k % 2 == 1 and 0 < k < 12) else (-0.70 if (0 < k < 12) else 0.0))
        pts_s.append([x, y])
    for k in range(len(pts_s) - 1):
        steps.append(('L', np.array([pts_s[k], pts_s[k + 1]])))
    # Bottom & left slanted wall
    steps.append(('L', np.array([pts_s[-1], [20.0, 480.0]])))
    steps.append(('L', np.array([[20.0, 480.0], [0.0, 0.0]])))
    out_slanted = cleanup_contour_v13(steps, tolerance=0.45, max_deviation=0.33, full=True, scale_hint=2.75)
    assert len(out_slanted) == 4 and all(op == 'L' for op, _ in out_slanted), f'Expected 4 L trapezoid edges, got {len(out_slanted)}: {out_slanted}'


if __name__ == '__main__':
    test_exact_4c_ellipse_and_tilted_oval()
    test_acute_tip_preserved_on_sharp_triangle()
    test_sharpen_mixed_bevel_stub()
    test_micro_counter_island_no_false_fallback()
    test_flat_wobble_cubics_and_hv_straight_lines()
    test_clean_monochrome_prefilter_and_wavy_span_collapse()
    print('ALL V13 GEOMETRY TESTS PASSED!')
