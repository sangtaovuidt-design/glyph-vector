"""Unit tests for V11 foundry-grade Bezier cleanup passes."""
import math
import numpy as np

from bezier_cleanup_v11 import (
    audit_contour_structure,
    cap_handles,
    cleanup_contour,
    consolidate_straights,
    eval_cubic,
    even_handles,
    fidelity_constrain,
    snap_hv_handles,
    split_extrema,
    split_inflections,
)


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


if __name__ == '__main__':
    test_extrema_and_hv_alignment()
    test_collinear_line_consolidation_and_optical_bow_protection()
    test_magic_triangle_cap_and_even_handles()
    test_inflection_split_and_diagonal_protection()
    test_fidelity_constrain_prevents_cumulative_drift()
    print('ALL BEZIER CLEANUP V11 TESTS PASSED')
