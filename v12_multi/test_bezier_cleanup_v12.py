"""Unit tests for V12 minimal-anchor + foundry-grade Bezier cleanup passes."""
import math
import numpy as np

from bezier_cleanup_v12 import (
    audit_contour_structure,
    cap_handles,
    cleanup_contour,
    collapse_corner_bevel_stubs,
    consolidate_straight_runs,
    consolidate_straights,
    eval_cubic,
    even_handles,
    fidelity_constrain,
    snap_hv_handles,
    split_extrema,
    split_inflections,
)
from exporter_v12 import export as export_v12


def _circle_two_piece_contour(cx=100.0, cy=100.0, r=40.0):
    """Build a circle from 4 oblique quarter arcs rotated by 25 deg (no extrema nodes yet)."""
    pts = []
    angles = np.radians([25, 115, 205, 295])
    k = r * 4.0 / 3.0 * math.tan(math.pi / 8.0)
    segs = []
    for i in range(4):
        a0, a1 = angles[i], angles[(i + 1) % 4]
        p0 = np.array([cx + r * math.cos(a0), cy + r * math.sin(a0)])
        p3 = np.array([cx + r * math.cos(a1), cy + r * math.sin(a1)])
        t0 = np.array([-math.sin(a0), math.cos(a0)])
        t1 = np.array([-math.sin(a1), math.cos(a1)])
        q = np.array([p0, p0 + k * t0, p3 - k * t1, p3])
        segs.append(('C', q))
    return segs


def test_extrema_and_hv_alignment():
    segs = _circle_two_piece_contour()
    cleaned = cleanup_contour(segs, tolerance=0.25, max_deviation=0.24)
    audit = audit_contour_structure(cleaned)
    assert audit['extrema_total'] >= 4, f'Expected 4 extrema nodes, got {audit}'
    assert audit['extrema_hv_aligned'] == audit['extrema_total'], f'Extrema not H/V aligned: {audit}'
    assert audit['handle_triangle_violations'] == 0

    # Mixed L + C contour must never crash split_extrema
    mixed = [
        ('L', np.array([[0.0, 0.0], [0.0, 40.0]])),
        ('C', np.array([[0.0, 40.0], [30.0, 40.0], [30.0, 0.0], [0.0, 0.0]])),
    ]
    cleaned_mixed = cleanup_contour(mixed, tolerance=0.25, max_deviation=0.24)
    assert audit_contour_structure(cleaned_mixed)['handle_triangle_violations'] == 0


def test_collinear_line_consolidation_and_optical_bow_protection():
    # Straight rectangle with extra collinear intermediate points on vertical & horizontal edges
    poly = [
        ('L', np.array([[10.0, 10.0], [30.0, 10.0]])),
        ('L', np.array([[30.0, 10.0], [50.0, 10.0]])),
        ('L', np.array([[50.0, 10.0], [50.0, 40.0]])),
        ('L', np.array([[50.0, 40.0], [50.0, 80.0]])),
        ('L', np.array([[50.0, 80.0], [10.0, 80.0]])),
        ('L', np.array([[10.0, 80.0], [10.0, 10.0]])),
    ]
    merged = consolidate_straights(poly, tolerance=0.25)
    assert len(merged) == 4, f'Expected 4 sides after merge, got {len(merged)}'

    # Gentle optical bow (0.13 px outward over 40 px span) must NOT be flattened to L
    bow = [
        ('C', np.array([[0.0, 0.0], [13.0, 0.22], [27.0, 0.22], [40.0, 0.0]])),
        ('L', np.array([[40.0, 0.0], [40.0, -20.0]])),
        ('L', np.array([[40.0, -20.0], [0.0, -20.0]])),
        ('L', np.array([[0.0, -20.0], [0.0, 0.0]])),
    ]
    kept = consolidate_straights(bow, tolerance=0.25)
    assert kept[0][0] == 'C', 'Gentle optical bow should stay cubic C, not flattened to L'


def test_magic_triangle_cap_and_even_handles():
    # Oversized handles outside the magic triangle + lopsided pair
    overshoot = [
        ('C', np.array([[0.0, 0.0], [0.0, 60.0], [40.0, 60.0], [40.0, 0.0]])),
        ('L', np.array([[40.0, 0.0], [0.0, 0.0]])),
    ]
    # Use asymmetric intersecting tangents that exceed triangle
    asym = [
        ('C', np.array([[0.0, 0.0], [40.0, 40.0], [-10.0, 40.0], [40.0, 0.0]])),
        ('L', np.array([[40.0, 0.0], [0.0, 0.0]])),
    ]
    capped = cap_handles(asym)
    audit = audit_contour_structure(capped)
    assert audit['handle_triangle_violations'] == 0, f'Expected 0 triangle violations, got {audit}'

    # Test handle evening within budget
    lopsided = [
        ('C', np.array([[0.0, 0.0], [2.0, 8.0], [24.0, 12.0], [30.0, 0.0]])),
        ('L', np.array([[30.0, 0.0], [0.0, 0.0]])),
    ]
    evened = even_handles(lopsided)
    h1 = np.linalg.norm(evened[0][1][1] - evened[0][1][0])
    h2 = np.linalg.norm(evened[0][1][2] - evened[0][1][3])
    assert min(h1, h2) > 2.0, f'Expected small handle to grow slightly toward balance: h1={h1}, h2={h2}'


def test_inflection_split_and_diagonal_protection():
    # Strong S-curve sweeping >= 50 deg per lobe
    s_curve = [
        ('C', np.array([[0.0, 0.0], [30.0, 0.0], [10.0, 40.0], [40.0, 40.0]])),
        ('L', np.array([[40.0, 40.0], [0.0, 40.0]])),
        ('L', np.array([[0.0, 40.0], [0.0, 0.0]])),
    ]
    split = split_inflections(s_curve)
    assert len(split) == 4, f'Expected strong S-curve to split into 2 cubics (+ 2 lines = 4), got {len(split)}'
    # After snapping H/V, diagonal inflection handles at the split node must remain diagonal (not forced H/V)
    snapped = snap_hv_handles(split, smooth_deg=12.0, corner_deg=5.0)
    join_h = snapped[1][1][1] - snapped[1][1][0]
    assert abs(join_h[0]) > 0.5 and abs(join_h[1]) > 0.5, f'Inflection diagonal handle was flattened: {join_h}'


def test_fidelity_constrain_prevents_cumulative_drift():
    orig = [
        ('C', np.array([[0.0, 0.0], [0.0, 20.0], [40.0, 20.0], [40.0, 0.0]])),
        ('L', np.array([[40.0, 0.0], [0.0, 0.0]])),
    ]
    step1 = [(op, q + np.array([0.15, 0.0])) for op, q in orig]
    step2 = [(op, q + np.array([0.32, 0.0])) for op, q in orig]
    kept1 = fidelity_constrain(orig, orig, step1, max_deviation=0.24)
    assert np.allclose(kept1[0][1], step1[0][1])
    kept2 = fidelity_constrain(orig, kept1, step2, max_deviation=0.24)
    assert np.allclose(kept2[0][1], kept1[0][1]), 'Cumulative drift beyond reference budget must be rejected'


def test_straight_run_and_bevel_collapse():
    # Noisy barcode rectangle: multiple slightly wavy cubics/lines along vertical sides + 0.5 px bevel stubs
    noisy_bar = [
        ('L', np.array([[10.0, 10.0], [22.0, 10.0]])),
        ('L', np.array([[22.0, 10.0], [22.4, 10.4]])),  # tiny 0.56 px bevel stub at top-right
        ('L', np.array([[22.4, 10.4], [22.45, 50.0]])),
        ('C', np.array([[22.45, 50.0], [22.40, 70.0], [22.48, 90.0], [22.42, 110.0]])),
        ('L', np.array([[22.42, 110.0], [22.4, 150.0]])),
        ('L', np.array([[22.4, 150.0], [10.0, 150.0]])),
        ('L', np.array([[10.0, 150.0], [10.05, 80.0]])),
        ('L', np.array([[10.05, 80.0], [10.0, 10.0]])),
    ]
    cleaned = cleanup_contour(noisy_bar, tolerance=0.25, max_deviation=0.24)
    assert len(cleaned) == 4, f'Expected exact 4-node rectangle, got {len(cleaned)}: {cleaned}'
    assert all(op == 'L' for op, _ in cleaned), f'Expected all L edges, got {[op for op, _ in cleaned]}'
    assert audit_contour_structure(cleaned)['handle_triangle_violations'] == 0

    # Long 388 px Bar-4-like edge with 0.36 px local micro-bumps + 2.0 px corner end stub must become 4 L
    long_noisy_bar = [
        ('L', np.array([[532.36, 2246.20], [532.10, 2241.30]])),
        ('L', np.array([[532.10, 2241.30], [532.00, 2215.12]])),
        ('L', np.array([[532.00, 2215.12], [532.36, 2213.36]])),
        ('C', np.array([[532.36, 2213.36], [532.20, 2120.0], [532.55, 2000.0], [532.30, 1900.0]])),
        ('L', np.array([[532.30, 1900.00], [532.55, 1857.95]])),
        ('L', np.array([[532.55, 1857.95], [539.06, 1857.94]])),
        ('L', np.array([[539.06, 1857.94], [539.02, 2246.32]])),
        ('L', np.array([[539.02, 2246.32], [534.36, 2246.15]])),
        ('L', np.array([[534.36, 2246.15], [532.36, 2246.20]])),
    ]
    cleaned_long = cleanup_contour(long_noisy_bar, tolerance=0.25, max_deviation=0.16)
    assert len(cleaned_long) == 4, f'Expected 4-node rect on 388 px noisy bar, got {len(cleaned_long)}: {cleaned_long}'
    assert all(op == 'L' for op, _ in cleaned_long)

    # Large smooth circle (R=200) must NOT have its quarter arcs flattened into lines
    giant_circle = _circle_two_piece_contour(cx=300.0, cy=300.0, r=200.0)
    cleaned_giant = cleanup_contour(giant_circle, tolerance=0.25, max_deviation=0.24)
    assert all(op == 'C' for op, _ in cleaned_giant), f'Giant R=200 circle must stay all cubics C, got {[op for op,_ in cleaned_giant]}'


def test_straight_plus_curved_arc_and_sharp_corners():
    # D-shape: 1 straight vertical stem split into 3 collinear pieces + semicircular arc (must NOT flatten arc!)
    r = 36.0
    k = r * 4.0 / 3.0 * math.tan(math.pi / 8.0)
    d_shape = [
        ('L', np.array([[10.0, 10.0], [10.0, 35.0]])),
        ('L', np.array([[10.0, 35.0], [10.04, 60.0]])),
        ('L', np.array([[10.04, 60.0], [10.0, 82.0]])),
        ('L', np.array([[10.0, 82.0], [30.0, 82.0]])),
        ('C', np.array([[30.0, 82.0], [30.0 + k, 82.0], [30.0 + r, 46.0 + k], [30.0 + r, 46.0]])),
        ('C', np.array([[30.0 + r, 46.0], [30.0 + r, 46.0 - k], [30.0 + k, 10.0], [30.0, 10.0]])),
        ('L', np.array([[30.0, 10.0], [10.0, 10.0]])),
    ]
    cleaned = cleanup_contour(d_shape, tolerance=0.25, max_deviation=0.24)
    ops = [op for op, _ in cleaned]
    assert ops.count('L') == 3, f'Expected 3 straight segments (vertical stem + top/bot), got {ops}'
    assert ops.count('C') >= 2, f'Curved D bowl must remain cubics C, got {ops}'

    # Large barcode-like SDF box (pixel-centered like training SDF) through exporter_v12 must come out as 4-node L rectangle
    yy, xx = np.mgrid[0:120, 0:60]
    cx, cy = xx + 0.5, yy + 0.5
    sdf = np.minimum(np.minimum(cx - 20.0, 36.0 - cx), np.minimum(cy - 10.0, 110.0 - cy)) / 12.0
    svg, info = export_v12(sdf, {'tolerance': 0.25, 'smoothing': 0.8, 'corner_angle': 55.0})
    assert info['anchor_points'] == 4, f'Expected 4-node box export, got {info}'
    assert info['line_segments'] == 4 and info['cubic_segments'] == 0, f'Expected 4 L edges, got {info}'
    assert info['handle_triangle_violations'] == 0

    # Also verify fallback SVG cleaner turns multi-cubic raw fallback into 4-line rect with 0 violations
    from exporter_v12 import _clean_fallback_svg, _sdf_reference_image
    from metrics import topology
    sdf_ref = _sdf_reference_image(sdf, 60, 120)
    raw_fb = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="60" height="120" viewBox="0 0 60 120">'
        '<path fill="black" d="M 20 10 C 25 10 31 10 36 10 C 36 40 36 80 36 110 '
        'C 31 110 25 110 20 110 C 20 80 20 40 20 10 Z"/></svg>'
    )
    cleaned_fb = _clean_fallback_svg(raw_fb, 60, 120, sdf_ref, topology(sdf_ref), 0.92, 0.25)
    assert cleaned_fb is not None, 'Fallback cleaner should accept exact cleaned 4-line box'
    assert cleaned_fb[1]['anchor_points'] == 4 and cleaned_fb[1]['line_segments'] == 4
    assert cleaned_fb[1]['handle_triangle_violations'] == 0


if __name__ == '__main__':
    test_extrema_and_hv_alignment()
    test_collinear_line_consolidation_and_optical_bow_protection()
    test_magic_triangle_cap_and_even_handles()
    test_inflection_split_and_diagonal_protection()
    test_fidelity_constrain_prevents_cumulative_drift()
    test_straight_run_and_bevel_collapse()
    test_straight_plus_curved_arc_and_sharp_corners()
    print('ALL BEZIER CLEANUP V12 TESTS PASSED')
