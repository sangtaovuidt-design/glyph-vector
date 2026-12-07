"""V13 Vectorizer: Halir-Flusser 4-Extrema Circle/Ellipse Fit + Acute-Tip & Sharp-Corner Reconstruction + Minimal-Anchor Cleanup."""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import find_peaks
from skimage.measure import find_contours

V12_DIR = str(Path(__file__).resolve().parent.parent / 'v12_multi')
if V12_DIR not in sys.path:
    sys.path.insert(0, V12_DIR)

from bezier_cleanup_v13 import audit_contour_structure, cleanup_contour_v13  # noqa: E402
from compact_curves_v12 import (  # noqa: E402
    _sample_prob_and_nms,
    evaluate,
    fit,
    fit_poisson_ray,
    merge_adjacent_segments,
    split_straight_and_fit,
    turning_angles,
    unit,
)
from smooth_join_fit_v6 import smooth_refit  # noqa: E402
from noi_tron_v13 import lam_tron_noi  # noqa: E402


KAPPA_CIRCLE = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0  # 0.5522847498307936


def _fit_halir_flusser_ellipse(pts):
    """Direct algebraic least-squares ellipse fit (Halir & Flusser 1998). Returns (cx, cy, a, b, theta) or None."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 12:
        return None
    mean = pts.mean(axis=0)
    centered = pts - mean
    scale = float(max(1.0, np.max(np.abs(centered))))
    x = centered[:, 0] / scale
    y = centered[:, 1] / scale

    D1 = np.column_stack((x * x, x * y, y * y))
    D2 = np.column_stack((x, y, np.ones_like(x)))
    S1 = D1.T @ D1
    S2 = D1.T @ D2
    S3 = D2.T @ D2
    try:
        inv_S3 = np.linalg.inv(S3)
    except np.linalg.LinAlgError:
        return None
    T = -inv_S3 @ S2.T
    M = S1 + S2 @ T
    C1_inv_M = np.array([
        M[2, :] * 0.5,
        -M[1, :],
        M[0, :] * 0.5,
    ])
    eigvals, eigvecs = np.linalg.eig(C1_inv_M)
    eigvals = eigvals.real
    eigvecs = eigvecs.real
    cond = 4.0 * eigvecs[0, :] * eigvecs[2, :] - eigvecs[1, :] ** 2
    valid = np.where(cond > 1e-10)[0]
    if len(valid) == 0:
        return None
    idx = valid[int(np.argmin(np.abs(eigvals[valid])))] if np.any(cond > 1e-10) else valid[0]
    a1 = eigvecs[:, idx]
    a2 = T @ a1
    A, B, C, D, E, F = a1[0], a1[1], a1[2], a2[0], a2[1], a2[2]
    det = B * B - 4.0 * A * C
    if det >= -1e-12:
        return None

    # Center in normalized coordinates
    xc = (2.0 * C * D - B * E) / det
    yc = (2.0 * A * E - B * D) / det
    # Shift to center
    num = 2.0 * (A * xc * xc + B * xc * yc + C * yc * yc + D * xc + E * yc + F)
    disc = math.sqrt((A - C) ** 2 + B * B)
    # Note standard sign: F_c = A*xc^2 + B*xc*yc + C*yc^2 + ... = 0.5*num
    fc = A * xc * xc + B * xc * yc + C * yc * yc + D * xc + E * yc + F
    if abs(A + C) <= 1e-12:
        return None
    # Ensure quadratic form matrix Q has positive eigenvalues
    q_sum = -(A + C) if fc > 0 else (A + C)
    if fc > 0:
        A, B, C, fc = -A, -B, -C, -fc
    val1 = 0.5 * ((A + C) + disc)
    val2 = 0.5 * ((A + C) - disc)
    if val1 <= 1e-10 or val2 <= 1e-10 or fc >= -1e-10:
        return None

    r1 = math.sqrt(-fc / val1) * scale
    r2 = math.sqrt(-fc / val2) * scale
    if abs(B) <= 1e-12:
        theta = 0.0 if A <= C else math.pi * 0.5
    else:
        theta = 0.5 * math.atan2(B, A - C)
        # Note eigenvector ordering: align theta to semi-axis r2 vs r1
        # Check which axis corresponds to r1 (larger curvature -> smaller radius)
        # Let's compute explicitly via eigen-decomposition of 2x2 [[A, B/2],[B/2, C]]
    Q2 = np.array([[A, 0.5 * B], [0.5 * B, C]], dtype=float)
    evals, evecs = np.linalg.eigh(Q2)
    if evals[0] <= 1e-10 or evals[1] <= 1e-10:
        return None
    rx = math.sqrt(-fc / evals[0]) * scale
    ry = math.sqrt(-fc / evals[1]) * scale
    theta = math.atan2(evecs[1, 0], evecs[0, 0])
    cx = mean[0] + xc * scale
    cy = mean[1] + yc * scale
    if min(rx, ry) < 2.0 or max(rx, ry) / max(1e-6, min(rx, ry)) > 8.0:
        return None
    return cx, cy, rx, ry, theta


def _ellipse_4c_segments(cx, cy, rx, ry, theta, ccw=True):
    """Build exact 4-extrema cubic Bézier closed contour for an ellipse."""
    # Snap near-axis-aligned angles (< 1.5 deg) cleanly to horizontal/vertical axes
    ang_deg = math.degrees(theta) % 180.0
    if min(ang_deg, abs(180.0 - ang_deg)) <= 1.5:
        theta = 0.0
    elif abs(ang_deg - 90.0) <= 1.5:
        theta = math.pi * 0.5
        rx, ry = ry, rx

    ct, st = math.cos(theta), math.sin(theta)
    rot = np.array([[ct, -st], [st, ct]], dtype=float)
    center = np.array([cx, cy], dtype=float)
    kx, ky = rx * KAPPA_CIRCLE, ry * KAPPA_CIRCLE

    # Canonical unit quadrant extrema (clockwise/counter-clockwise)
    if ccw:
        pts_u = [
            (np.array([rx, 0.0]), np.array([rx, ky]), np.array([kx, ry]), np.array([0.0, ry])),
            (np.array([0.0, ry]), np.array([-kx, ry]), np.array([-rx, ky]), np.array([-rx, 0.0])),
            (np.array([-rx, 0.0]), np.array([-rx, -ky]), np.array([-kx, -ry]), np.array([0.0, -ry])),
            (np.array([0.0, -ry]), np.array([kx, -ry]), np.array([rx, -ky]), np.array([rx, 0.0])),
        ]
    else:
        pts_u = [
            (np.array([rx, 0.0]), np.array([rx, -ky]), np.array([kx, -ry]), np.array([0.0, -ry])),
            (np.array([0.0, -ry]), np.array([-kx, -ry]), np.array([-rx, -ky]), np.array([-rx, 0.0])),
            (np.array([-rx, 0.0]), np.array([-rx, ky]), np.array([-kx, ry]), np.array([0.0, ry])),
            (np.array([0.0, ry]), np.array([kx, ry]), np.array([rx, ky]), np.array([rx, 0.0])),
        ]

    segs = []
    for p0, c1, c2, p3 in pts_u:
        q = np.vstack((p0, c1, c2, p3)) @ rot.T + center
        segs.append(('C', q))
    return segs


def try_fit_ellipse_4c(ring, tolerance=0.25):
    """Attempt exact 4-extrema cubic fit on smooth closed curves (circles/ovals/rotated ellipses)."""
    if len(ring) < 24:
        return None
    fit_res = _fit_halir_flusser_ellipse(ring)
    if fit_res is None:
        return None
    cx, cy, rx, ry, theta = fit_res
    # If very small (< 8 px radius), require stricter error threshold
    r_min = min(rx, ry)
    max_tol = min(0.20, tolerance * 0.85) if r_min >= 10.0 else min(0.14, tolerance * 0.65)

    # Check angular coverage across all 4 quadrants around fitted center
    ct, st = math.cos(theta), math.sin(theta)
    rel = ring - np.array([cx, cy])
    u = rel[:, 0] * ct + rel[:, 1] * st
    v = -rel[:, 0] * st + rel[:, 1] * ct
    ang = np.arctan2(v / max(1e-6, ry), u / max(1e-6, rx))
    q_counts = [
        np.count_nonzero((ang >= -math.pi) & (ang < -math.pi * 0.5)),
        np.count_nonzero((ang >= -math.pi * 0.5) & (ang < 0.0)),
        np.count_nonzero((ang >= 0.0) & (ang < math.pi * 0.5)),
        np.count_nonzero((ang >= math.pi * 0.5) & (ang <= math.pi)),
    ]
    if min(q_counts) < 3:
        return None

    # Fast vectorized continuous point-to-ellipse orthogonal distance (Newton projection onto first quadrant)
    ux = np.abs(u)
    vy = np.abs(v)
    t_ang = np.arctan2(vy * rx, ux * ry)
    for _ in range(4):
        ct_a, st_a = np.cos(t_ang), np.sin(t_ang)
        ex, ey = rx * ct_a, ry * st_a
        dx_a, dy_a = -rx * st_a, ry * ct_a
        ddx_a, ddy_a = -ex, -ey
        diff_x, diff_y = ex - ux, ey - vy
        f1 = diff_x * dx_a + diff_y * dy_a
        f2 = dx_a * dx_a + dy_a * dy_a + diff_x * ddx_a + diff_y * ddy_a
        step = np.divide(f1, f2, out=np.zeros_like(f1), where=np.abs(f2) > 1e-12)
        t_ang = np.clip(t_ang - step, 0.0, math.pi * 0.5)
    dists = np.hypot(rx * np.cos(t_ang) - ux, ry * np.sin(t_ang) - vy)
    max_d = float(np.max(dists))
    p95_d = float(np.percentile(dists, 95))
    bezier_sag = 0.000273 * max(rx, ry)
    if max_d <= max_tol and p95_d <= max_tol * 0.68 and bezier_sag <= max(0.35, tolerance * 1.45):
        signed_area = 0.5 * float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]))
        return _ellipse_4c_segments(cx, cy, rx, ry, theta, ccw=(signed_area >= 0.0))
    return None


def detect_corners_v13(ring, delta, corner_angle, corner_prob=None, nms_map=None, out_w=None, out_h=None):
    """Detect corners + razor-sharp acute tips (<38 deg interior) + tight notch corners cleanly."""
    count = len(ring)
    k_fine = max(2, int(round(1.4 / delta)))
    k_med = max(k_fine + 1, int(round(2.4 / delta)))
    k_coarse = max(k_med + 1, int(round(3.6 / delta)))
    ang_fine = turning_angles(ring, k_fine)
    ang_med = turning_angles(ring, k_med)
    ang_coarse = turning_angles(ring, k_coarse)

    def _peaks(ang_arr, height, dist_px):
        tiled = np.r_[ang_arr, ang_arr, ang_arr]
        pk, _ = find_peaks(tiled, height=height, distance=max(2, int(round(dist_px / delta))))
        return np.unique(pk[(pk >= count) & (pk < 2 * count)] - count)

    fine_peaks = _peaks(ang_fine, min(corner_angle, 35.0), 2.2)
    med_peaks = _peaks(ang_med, min(corner_angle, 37.0), 3.0)
    coarse_peaks = _peaks(ang_coarse, min(corner_angle, 40.0), 4.0)

    candidates = list(fine_peaks)
    min_sep = max(3, int(round(3.0 / delta)))
    for pk_list in (med_peaks, coarse_peaks):
        for cp in pk_list:
            if all(min((cp - fp) % count, (fp - cp) % count) > min_sep for fp in candidates):
                candidates.append(int(cp))
    candidates = np.sort(np.unique(candidates))
    if len(candidates) == 0:
        return candidates

    kept = []
    m = max(2, int(round(1.0 / delta)))
    w = max(3, int(round(3.2 / delta)))
    tiny_ring = (count * delta) < 26.0
    for c in candidates:
        prob, nms_p = _sample_prob_and_nms(corner_prob, nms_map, ring[c, 0], ring[c, 1], out_w, out_h, radius=2)
        ang_max = float(max(ang_fine[c], ang_med[c], ang_coarse[c]))
        is_acute_tip = ang_max >= 105.0  # sharp interior tip <= 75 deg (e.g. arrowheads, V/A/serif spikes)

        # Veto ultra-low probability unless geometrically unmistakable sharp acute needle tip
        min_prob = 0.03 if is_acute_tip else 0.07
        if prob is not None and prob < min_prob:
            continue
        if tiny_ring and ang_max < 48.0 and (prob is None or prob < 0.30):
            continue

        # Direct neural-sharp accept (slightly improved recall on small serifs & sharp inner corners)
        if prob is not None and (nms_p >= 0.30 or prob >= 0.34) and ang_max >= 38.0:
            kept.append(int(c))
            continue

        if count > 2 * (m + w + 2):
            pts_in = ring[[(c - m - j) % count for j in range(w)]]
            pts_out = ring[[(c + m + j) % count for j in range(w)]]
            o_in, t_in_rev, err_in = fit_poisson_ray(pts_in, lam=2.5)
            o_out, t_out_fwd, err_out = fit_poisson_ray(pts_out, lam=2.5)
            t_in, t_out = -t_in_rev, -t_out_fwd
            det = t_in[0] * (-t_out[1]) - t_in[1] * (-t_out[0])
            min_det = 0.14 if is_acute_tip else 0.21
            err_lim = 0.26 if (is_acute_tip or (prob is not None and prob >= 0.18)) else 0.18
            if abs(det) >= min_det and err_in <= err_lim and err_out <= err_lim:
                a, b = np.linalg.solve(np.column_stack((t_in, -t_out)), o_out - o_in)
                p_star = o_in + a * t_in
                shift = float(np.linalg.norm(p_star - ring[c]))
                if is_acute_tip:
                    max_allow = min(5.2, 2.2 / max(0.18, abs(det)))
                else:
                    max_allow = 2.9 if (prob is not None and prob >= 0.18) else 1.9
                if a > -0.45 and b > -0.45 and shift <= max_allow:
                    kept.append(int(c))
        elif prob is None or prob >= 0.22 or is_acute_tip:
            kept.append(int(c))
    return np.array(kept, dtype=int)


def _solve_poisson_corner_v13(pts_in, pts_out, anchor_pt):
    o_in, t_in_rev, err_in = fit_poisson_ray(pts_in, lam=2.5)
    o_out, t_out_fwd, err_out = fit_poisson_ray(pts_out, lam=2.5)
    t_in, t_out = -t_in_rev, -t_out_fwd
    det = t_in[0] * (-t_out[1]) - t_in[1] * (-t_out[0])
    is_acute = float(np.dot(t_in, t_out)) < -0.25  # exterior turn > 104 deg => sharp interior tip < 76 deg
    min_det = 0.14 if is_acute else 0.22
    err_lim = 0.20 if is_acute else 0.26
    if abs(det) < min_det or err_in > err_lim or err_out > err_lim:
        return None
    a, b = np.linalg.solve(np.column_stack((t_in, -t_out)), o_out - o_in)
    p_star = o_in + a * t_in
    max_shift = min(5.0, 2.2 / max(0.18, abs(det))) if is_acute else min(3.2, 1.8 / max(0.35, abs(det)))
    max_arm = 7.5 if is_acute else 5.5
    if a > -0.4 and b > -0.4 and np.linalg.norm(p_star - anchor_pt) <= max_shift and a <= max_arm and b <= max_arm:
        return p_star
    return None


def unround_corner_points_poisson_v13(ring, corners, delta):
    count, n_c = len(ring), len(corners)
    if n_c == 1:
        c = corners[0]
        m = max(2, int(round(1.0 / delta)))
        w = max(3, int(round(3.2 / delta)))
        if count > 2 * (m + w + 2):
            pts_in = ring[[(c - m - j) % count for j in range(w)]]
            pts_out = ring[[(c + m + j) % count for j in range(w)]]
            p_star = _solve_poisson_corner_v13(pts_in, pts_out, ring[c])
            if p_star is not None:
                indices = [(c + m + j) % count for j in range(count - 2 * m + 1)]
                pts = [p_star] + [ring[i] for i in indices if np.linalg.norm(ring[i] - p_star) > 0.15] + [p_star]
                return [np.array(pts)]
        return [np.vstack((ring[c:], ring[:c], ring[c:c + 1]))]

    m_in_list, m_out_list, new_pts = [], [], []
    base_trim, base_win = max(2, int(round(1.0 / delta))), max(3, int(round(3.2 / delta)))

    for idx, c in enumerate(corners):
        prev_c, next_c = corners[(idx - 1) % n_c], corners[(idx + 1) % n_c]
        prev_gap = (c - prev_c) % count or count
        next_gap = (next_c - c) % count or count
        m_in = min(base_trim, max(1, (prev_gap - 3) // 4)) if prev_gap >= 8 else (1 if prev_gap >= 4 else 0)
        w_in = min(base_win, max(2, prev_gap - m_in - 2)) if prev_gap >= 8 else (max(2, prev_gap - 2) if prev_gap >= 4 else 0)
        m_out = min(base_trim, max(1, (next_gap - 3) // 4)) if next_gap >= 8 else (1 if next_gap >= 4 else 0)
        w_out = min(base_win, max(2, next_gap - m_out - 2)) if next_gap >= 8 else (max(2, next_gap - 2) if next_gap >= 4 else 0)

        if m_in == 0 or m_out == 0 or w_in < 3 or w_out < 3:
            m_in_list.append(0)
            m_out_list.append(0)
            new_pts.append(ring[c].copy())
            continue

        pts_in = ring[[(c - m_in - j) % count for j in range(w_in)]]
        pts_out = ring[[(c + m_out + j) % count for j in range(w_out)]]
        p_star = _solve_poisson_corner_v13(pts_in, pts_out, ring[c])
        if p_star is not None:
            m_in_list.append(m_in)
            m_out_list.append(m_out)
            new_pts.append(p_star)
        else:
            m_in_list.append(0)
            m_out_list.append(0)
            new_pts.append(ring[c].copy())

    pieces = []
    for idx, c in enumerate(corners):
        next_idx = (idx + 1) % n_c
        start_pt, end_pt = new_pts[idx], new_pts[next_idx]
        raw_start, raw_end = (c + m_out_list[idx]) % count, (corners[next_idx] - m_in_list[next_idx]) % count
        span = (raw_end - raw_start) % count
        interior = (
            ring[raw_start:raw_start + 1]
            if (span == 0 and (m_out_list[idx] > 0 or m_in_list[next_idx] > 0))
            else ring[[(raw_start + j) % count for j in range(span + 1)]]
        )
        pts = [start_pt] + [pt for pt in interior if np.linalg.norm(pt - start_pt) > 0.15 and np.linalg.norm(pt - end_pt) > 0.15]
        clean_pts = [pts[0]]
        for pt in pts[1:]:
            if np.linalg.norm(pt - clean_pts[-1]) > 0.15:
                clean_pts.append(pt)
        if np.linalg.norm(clean_pts[-1] - end_pt) > 0.15:
            clean_pts.append(end_pt)
        else:
            clean_pts[-1] = end_pt
        pieces.append(np.array(clean_pts))
    return pieces


def contour_segments_v13(
    points,
    tolerance=0.25,
    smoothing=0.8,
    corner_angle=55,
    corner_prob=None,
    nms_map=None,
    out_w=None,
    out_h=None,
    cleanup_mode='full',
    cleanup_max_dev=0.24,
    scale_hint=1.0,
    noi_tron=False,
    noi_tron_gay_toi_da=30.0,
    noi_tron_lech_he_so=1.0,
    thong_ke=None,
):
    """noi_tron: bật bước làm trơn điểm nối không phải góc (noi_tron_v13.lam_tron_noi), mặc định tắt."""
    segs, diem_goc, is_ellipse = _contour_segments_v13_goc(
        points, tolerance, smoothing, corner_angle, corner_prob, nms_map, out_w, out_h, cleanup_mode, cleanup_max_dev,
        scale_hint,
    )
    if not noi_tron or is_ellipse or not segs or len(segs) < 2:
        return segs
    lech = max(float(tolerance), float(cleanup_max_dev or 0.24)) * float(noi_tron_lech_he_so)
    xs_tai = None
    if corner_prob is not None:
        def xs_tai(x, y):
            return _sample_prob_and_nms(corner_prob, nms_map, x, y, out_w, out_h, radius=2)[0]
    segs, tk = lam_tron_noi(segs, diem_goc, lech_toi_da=lech, gay_toi_da=noi_tron_gay_toi_da, xs_tai=xs_tai)
    if thong_ke is not None:
        for k, v in tk.items():
            thong_ke[k] = thong_ke.get(k, 0) + v
    return segs


def _contour_segments_v13_goc(
    points, tolerance, smoothing, corner_angle, corner_prob, nms_map, out_w, out_h, cleanup_mode, cleanup_max_dev,
    scale_hint,
):
    """Thân cũ của contour_segments_v13 (không đổi gì). Trả (segments, điểm góc đã đặt, is_ellipse)."""
    if np.linalg.norm(points[0] - points[-1]) > 1e-9:
        points = np.vstack((points, points[0]))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    total = length[-1]
    count = max(12, int(np.ceil(total / 0.5)))
    arclength = np.linspace(0, total, count, endpoint=False)
    ring = np.column_stack([np.interp(arclength, length, points[:, j]) for j in (0, 1)])
    delta = total / count

    corners = detect_corners_v13(ring, delta, corner_angle, corner_prob=corner_prob, nms_map=nms_map, out_w=out_w, out_h=out_h)
    is_ellipse = False
    diem_goc = []
    if len(corners) > 0:
        pieces_pts = unround_corner_points_poisson_v13(ring, corners, delta)
        diem_goc = [np.asarray(p[0], dtype=float) for p in pieces_pts if len(p)]
        raw_segs = []
        for piece in pieces_pts:
            raw_segs.extend(split_straight_and_fit(piece, tolerance, smoothing, is_corner_bounded=True))
    else:
        ellipse_segs = try_fit_ellipse_4c(ring, tolerance=tolerance)
        if ellipse_segs is not None:
            raw_segs = ellipse_segs
            is_ellipse = True
        else:
            from scipy.signal import savgol_filter
            if total >= 300.0 and smoothing > 0:
                eff_smooth = max(smoothing, min(4.5, total / 350.0))
            else:
                eff_smooth = max(smoothing, 1.0) if (total < 28.0 and smoothing > 0) else smoothing
            if eff_smooth > 0 and count >= 11 and total >= 10.0:
                window = min(count - (1 - count % 2), max(5, 2 * int(round(eff_smooth / delta)) + 1))
                ring = savgol_filter(ring, window, 2, axis=0, mode='wrap')
            extrema = np.unique([ring[:, 0].argmin(), ring[:, 0].argmax(), ring[:, 1].argmin(), ring[:, 1].argmax()])
            if len(extrema) < 2:
                extrema = np.unique(np.r_[extrema, (extrema[0] + count // 2) % count])
            extrema = np.sort(extrema)
            extended = np.vstack((ring, ring))
            result = []
            for i, start in enumerate(extrema):
                stop = extrema[(i + 1) % len(extrema)]
                if stop <= start:
                    stop += count
                piece = extended[start:stop + 1]
                step = min(4, max(1, (len(piece) - 1) // 3))
                sub = fit(piece, unit(piece[step] - piece[0]), unit(piece[-1 - step] - piece[-1]), tolerance)
                sub = merge_adjacent_segments(sub, piece, tolerance)
                result.extend(sub)
            start = extrema[0]
            ordered = np.vstack((ring[start:], ring[:start], ring[start:start + 1]))
            raw_segs = smooth_refit(result, ordered, closed=True)

    if cleanup_mode == 'off' or not raw_segs:
        return raw_segs, diem_goc, is_ellipse
    return cleanup_contour_v13(
        raw_segs,
        tolerance=tolerance,
        max_deviation=cleanup_max_dev,
        full=(cleanup_mode == 'full'),
        preserve_ellipse=is_ellipse,
        scale_hint=scale_hint,
    ), diem_goc, is_ellipse


def field_to_svg_v13(
    field,
    width=None,
    height=None,
    tolerance=0.25,
    smoothing=0.8,
    corner_angle=55,
    corner_prob=None,
    cleanup_mode='full',
    cleanup_max_dev=0.24,
    scale_hint=1.0,
    noi_tron=False,
    noi_tron_gay_toi_da=30.0,
    noi_tron_lech_he_so=1.0,
):
    field = np.asarray(field, dtype=float).squeeze()
    if field.ndim != 2 or not np.isfinite(field).all():
        raise ValueError('Invalid distance field')
    fh, fw = field.shape
    out_w = int(fw if width is None else width)
    out_h = int(fh if height is None else height)

    nms_map = None
    if corner_prob is not None:
        cp = np.asarray(corner_prob, dtype=float)
        local_max = maximum_filter(cp, size=3, mode='nearest')
        nms_map = np.where(cp >= local_max - 1e-6, cp, 0.0)

    contours = find_contours(np.pad(field, 1, constant_values=-1), 0, fully_connected='high')
    commands = []
    cubic, lines, anchors, closed, ellipses_fitted = 0, 0, 0, 0, 0
    tri_violations, extrema_total, extrema_hv, redundant_lines = 0, 0, 0, 0
    thong_ke_noi = {} if noi_tron else None

    for contour in contours:
        if len(contour) < 4:
            continue
        points = np.column_stack(((contour[:, 1] - 0.5) * out_w / fw, (contour[:, 0] - 0.5) * out_h / fh))
        area = abs(np.sum(points[:-1, 0] * points[1:, 1] - points[1:, 0] * points[:-1, 1])) / 2
        if area < 0.15:
            continue
        segments = contour_segments_v13(
            points,
            tolerance,
            smoothing,
            corner_angle,
            corner_prob=corner_prob,
            nms_map=nms_map,
            out_w=out_w,
            out_h=out_h,
            cleanup_mode=cleanup_mode,
            cleanup_max_dev=cleanup_max_dev,
            scale_hint=scale_hint,
            noi_tron=noi_tron,
            noi_tron_gay_toi_da=noi_tron_gay_toi_da,
            noi_tron_lech_he_so=noi_tron_lech_he_so,
            thong_ke=thong_ke_noi,
        )
        if not segments:
            continue
        if len(segments) == 4 and all(op == 'C' for op, _ in segments):
            ellipses_fitted += 1
        audit = audit_contour_structure(segments)
        tri_violations += audit['handle_triangle_violations']
        extrema_total += audit['extrema_total']
        extrema_hv += audit['extrema_hv_aligned']
        redundant_lines += audit['redundant_collinear_lines']

        start = segments[0][1][0]
        commands.append(f'M {start[0]:.6f} {start[1]:.6f}')
        for op, curve in segments:
            if not np.isfinite(curve).all():
                raise ValueError('Non-finite control point')
            if op == 'L':
                commands.append(f'L {curve[-1, 0]:.6f} {curve[-1, 1]:.6f}')
                lines += 1
            else:
                commands.append('C ' + ' '.join(f'{v:.6f}' for v in curve[1:].reshape(-1)))
                cubic += 1
            anchors += 1
        commands.append('Z')
        closed += 1

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_w}" height="{out_h}" viewBox="0 0 {out_w} {out_h}">\n'
        f'<rect width="{out_w}" height="{out_h}" fill="white"/>\n'
        '<path fill="black" fill-rule="evenodd" d="' + ' '.join(commands) + '"/>\n</svg>\n'
    )
    return svg, {
        'closed_contours': closed,
        'anchor_points': anchors,
        'cubic_segments': cubic,
        'line_segments': lines,
        'ellipses_fitted_4c': ellipses_fitted,
        'handle_triangle_violations': tri_violations,
        'extrema_total': extrema_total,
        'extrema_hv_aligned': extrema_hv,
        'redundant_collinear_lines': redundant_lines,
        'fit_tolerance_svg_pixels': tolerance,
        'smoothing_arc_pixels': smoothing,
        'corner_angle_degrees': corner_angle,
        'optimizer': f'v13 ellipse-4c + acute-tip poisson + straight-run cleanup ({cleanup_mode})',
        'noi_tron': thong_ke_noi,
    }
