from scipy.spatial import cKDTree

"""V12 Foundry-Grade Minimal-Anchor Bezier Cleanup: Corner Bevel Collapse + Straight-Run Fit + Extrema + H/V Handles + Inflections + Magic-Triangle Cap."""
import math
import numpy as np


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros(2, dtype=float)


def _cross2(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def eval_cubic(q, t):
    """Evaluate cubic Bezier q[4,2] at parameter array t."""
    t = np.asarray(t, dtype=float)[:, None]
    s = 1.0 - t
    return (s**3) * q[0] + (3.0 * s * s * t) * q[1] + (3.0 * s * t * t) * q[2] + (t**3) * q[3]


def subdivide_cubic(q, t):
    """Exact De Casteljau split of cubic q[4,2] at parameter t in (0, 1)."""
    p0, p1, p2, p3 = q[0], q[1], q[2], q[3]
    p01 = (1.0 - t) * p0 + t * p1
    p12 = (1.0 - t) * p1 + t * p2
    p23 = (1.0 - t) * p2 + t * p3
    p012 = (1.0 - t) * p01 + t * p12
    p123 = (1.0 - t) * p12 + t * p23
    mid = (1.0 - t) * p012 + t * p123
    return np.array([p0, p01, p012, mid], dtype=float), np.array([mid, p123, p23, p3], dtype=float)


def sample_segments(segments, samples_per_seg=18):
    """Uniformly sample points along all segments for fast curve-to-curve distance checks."""
    if not segments:
        return np.zeros((0, 2), dtype=float)
    t = np.linspace(0.0, 1.0, samples_per_seg, dtype=float)
    chunks = []
    for op, q in segments:
        if op == 'L':
            chunks.append((1.0 - t[:, None]) * q[0] + t[:, None] * q[-1])
        else:
            chunks.append(eval_cubic(q, t))
    return np.vstack(chunks)


def _segments_to_polylines(segments, samples_per_cubic=16):
    """Convert segments to bounded-length polyline pieces (p0, p1) for fast exact point-to-segment queries."""
    starts, ends, sample_pts = [], [], []
    t = np.linspace(0.0, 1.0, samples_per_cubic, dtype=float)
    for op, q in segments:
        if op == 'L':
            p0, p1 = q[0], q[-1]
            seg_len = float(np.linalg.norm(p1 - p0))
            n_sub = max(2, min(120, int(math.ceil(seg_len / 6.0)) + 1))
            ts = np.linspace(0.0, 1.0, n_sub, dtype=float)[:, None]
            pts = (1.0 - ts) * p0 + ts * p1
            starts.append(pts[:-1])
            ends.append(pts[1:])
            sample_pts.append(pts)
        else:
            pts = eval_cubic(q, t)
            starts.append(pts[:-1])
            ends.append(pts[1:])
            sample_pts.append(pts)
    if not sample_pts:
        return np.zeros((0, 2), dtype=float), np.zeros((0, 2), dtype=float), np.zeros((0, 2), dtype=float)
    return np.vstack(starts), np.vstack(ends), np.vstack(sample_pts)


def _points_to_segments_max_dist(pts, seg_a, seg_b):
    """Exact max Euclidean distance from each point in pts[N,2] to polyline segments (seg_a, seg_b)[M,2]."""
    m = len(seg_a)
    if len(pts) == 0 or m == 0:
        return 0.0
    v = seg_b - seg_a
    v2 = np.sum(v * v, axis=1)
    # Fast path via spatial cKDTree for large contours (turns O(N*M) into O(N log M))
    if len(pts) * m > 12000 and m > 24:
        mids = 0.5 * (seg_a + seg_b)
        k = min(24, m)
        _, idx = cKDTree(mids).query(pts, k=k, workers=1)
        if idx.ndim == 1:
            idx = idx[:, None]
        sa = seg_a[idx]          # [N, k, 2]
        sv = v[idx]              # [N, k, 2]
        sv2 = v2[idx]            # [N, k]
        diff = pts[:, None, :] - sa
        dot = np.sum(diff * sv, axis=2)
        t = np.clip(np.divide(dot, sv2, out=np.zeros_like(dot), where=sv2 > 1e-12), 0.0, 1.0)
        proj = diff - t[:, :, None] * sv
        d2 = np.min(np.sum(proj * proj, axis=2), axis=1)
        return math.sqrt(float(np.max(d2)))

    max_d2 = 0.0
    for i in range(0, len(pts), 256):
        chunk = pts[i:i + 256]
        diff = chunk[:, None, :] - seg_a[None, :, :]
        dot = np.sum(diff * v[None, :, :], axis=2)
        t = np.clip(np.divide(dot, v2[None, :], out=np.zeros_like(dot), where=v2[None, :] > 1e-12), 0.0, 1.0)
        proj = diff - t[:, :, None] * v[None, :, :]
        d2 = np.min(np.sum(proj * proj, axis=2), axis=1)
        max_d2 = max(max_d2, float(np.max(d2)))
    return math.sqrt(max_d2)


def segments_max_deviation(segs_a, segs_b, samples_per_seg=18):
    """Bidirectional max Euclidean distance between two segment lists with exact point-to-segment projection."""
    if not segs_a or not segs_b:
        return float('inf')
    a0, a1, pts_a = _segments_to_polylines(segs_a, samples_per_cubic=samples_per_seg)
    b0, b1, pts_b = _segments_to_polylines(segs_b, samples_per_cubic=samples_per_seg)
    if len(pts_a) == 0 or len(pts_b) == 0:
        return float('inf')
    if not (np.isfinite(pts_a).all() and np.isfinite(pts_b).all()):
        return float('inf')
    return max(
        _points_to_segments_max_dist(pts_a, b0, b1),
        _points_to_segments_max_dist(pts_b, a0, a1),
    )


def _segments_valid(segments):
    if not segments:
        return False
    n = len(segments)
    for i, (op, q) in enumerate(segments):
        if not np.isfinite(q).all():
            return False
        nxt_q = segments[(i + 1) % n][1]
        if np.linalg.norm(q[-1] - nxt_q[0]) > 1e-3:
            return False
    return True


def fidelity_constrain(reference, previous, candidate, max_deviation):
    """Accept candidate only if valid and within max_deviation of the initial reference outline."""
    if not _segments_valid(candidate):
        return previous
    if max_deviation is None:
        return candidate
    if len(candidate) == len(previous) and all(
        op_a == op_b and np.allclose(qa, qb, atol=1e-9)
        for (op_a, qa), (op_b, qb) in zip(candidate, previous)
    ):
        return candidate
    if segments_max_deviation(reference, candidate) <= max_deviation + 1e-6:
        return candidate
    return previous


def signed_contour_area(segments):
    """Shoelace signed area over on-curve points."""
    if not segments:
        return 0.0
    pts = np.array([q[0] for _, q in segments], dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ensure_closed_endpoints(segments):
    """Snap tiny numerical gaps (< 1e-3) between consecutive segment endpoints."""
    if not segments:
        return segments
    out = [(op, q.copy()) for op, q in segments]
    n = len(out)
    for i in range(n):
        nxt = (i + 1) % n
        out[nxt][1][0] = out[i][1][-1].copy()
    return out


def handle_triangle(a, u0, b, u1):
    """Max legal handle lengths (t, s) inside the tangent triangle; None if rays diverge."""
    denom = _cross2(u0, u1)
    if abs(denom) < 1e-9:
        return None
    d = b - a
    t = _cross2(d, u1) / denom
    s = _cross2(d, u0) / denom
    if t > 0.0 and s > 0.0:
        return float(t), float(s)
    return None


def handle_spans(a, u0, b, u1, span_min_frac=0.15):
    """Chord projection extents along both handle directions."""
    d = b - a
    chord = float(np.linalg.norm(d))
    if chord < 1e-9:
        return None
    s0 = abs(float(np.dot(d, u0)))
    s1 = abs(float(np.dot(d, u1)))
    if s0 > chord * span_min_frac and s1 > chord * span_min_frac:
        return s0, s1
    return None


def _is_point_in_list(pt, pts_list, tol=0.25):
    return any(np.linalg.norm(pt - p) <= tol for p in pts_list)


def _node_join_directions(segments, idx):
    """Return (incoming_tangent_at_node, outgoing_tangent_at_node) for node index idx (start of seg[idx])."""
    n = len(segments)
    op_p, qp = segments[(idx - 1) % n]
    op_n, qn = segments[idx]
    v_in = qp[-1] - (qp[-2] if op_p == 'C' and np.linalg.norm(qp[-1] - qp[-2]) > 1e-7 else qp[0])
    v_out = (qn[1] if op_n == 'C' and np.linalg.norm(qn[1] - qn[0]) > 1e-7 else qn[-1]) - qn[0]
    return _unit(v_in), _unit(v_out)


def _corner_and_inflection_nodes(segments, corner_break_deg=25.0):
    """Identify corner anchor points and smooth inflection join points on closed contour."""
    n = len(segments)
    if n < 2:
        return [], []
    cos_thresh = math.cos(math.radians(corner_break_deg))
    corners, inflections = [], []
    for i in range(n):
        p = segments[i][1][0]
        vin, vout = _node_join_directions(segments, i)
        if np.linalg.norm(vin) < 1e-9 or np.linalg.norm(vout) < 1e-9:
            continue
        cos_ang = float(np.dot(vin, vout))
        if cos_ang < cos_thresh:
            corners.append(p.copy())
            continue
        op_p, qp = segments[(i - 1) % n]
        op_n, qn = segments[i]
        if op_p == 'C' and op_n == 'C' and cos_ang > 0.94:
            # Smooth inflection: previous node and next node straddle the tangent line through p.
            tangent = _unit(vin + vout)
            d_prev = _cross2(tangent, qp[0] - p)
            d_next = _cross2(tangent, qn[-1] - p)
            if d_prev * d_next < -1e-4:
                inflections.append(p.copy())
    return corners, inflections


def _is_flat_bow(q, tolerance):
    """Return True if cubic has genuine same-side optical bowing (preserve as C, do not flatten to L)."""
    chord = q[3] - q[0]
    clen = float(np.linalg.norm(chord))
    if clen < 3.5:
        return False
    u = chord / clen
    pts = eval_cubic(q, np.linspace(0.0, 1.0, 17))
    signed_d = np.array([_cross2(u, pt - q[0]) for pt in pts], dtype=float)
    max_abs = float(np.max(np.abs(signed_d)))
    eff_flat_tol = min(0.20, tolerance * 0.72) if clen < 60.0 else min(0.45, max(tolerance * 0.72, 0.003 * clen))
    if max_abs > eff_flat_tol:
        return True
    # Protect medium optical curves (e.g. D/B bowls) bowing clearly to one side relative to chord length
    interior = signed_d[2:-2]
    if 14.0 <= clen <= 120.0 and len(interior) > 0 and max_abs > max(0.11, tolerance * 0.45, 0.003 * clen):
        if np.all(interior > 0.04) or np.all(interior < -0.04):
            return True
    return False


def _merge_collinear_pair(qa, qb, tolerance):
    la = float(np.linalg.norm(qa[-1] - qa[0]))
    lb = float(np.linalg.norm(qb[-1] - qb[0]))
    if la < 1e-8 or lb < 1e-8:
        return None
    d1, d2 = (qa[-1] - qa[0]) / la, (qb[-1] - qb[0]) / lb
    chord = qb[-1] - qa[0]
    clen = float(np.linalg.norm(chord))
    # Short subpixel end-stubs (< 5 px) have larger angle ratio per 0.15 px step; allow up to 10 deg if perp dev is tiny
    cos_min = 0.984 if min(la, lb) <= 5.0 else 0.996
    if np.dot(d1, d2) > cos_min and clen > 1e-8:
        dev = abs(_cross2(qa[-1] - qa[0], chord)) / clen
        eff = min(0.24, max(tolerance * 0.85, 0.20)) if clen < 45.0 else min(0.40, max(tolerance * 0.85, 0.0032 * clen))
        if dev <= eff:
            return ('L', np.array([qa[0].copy(), qb[-1].copy()], dtype=float))
    return None


def _fit_tls_line_endpoints(run_segs):
    """Fit orthogonal least-squares line through sampled run points and return projected endpoints (p0_tls, p1_tls)."""
    t = np.linspace(0.0, 1.0, 10, dtype=float)
    chunks = []
    for op, q in run_segs:
        if op == 'L':
            seg_len = float(np.linalg.norm(q[-1] - q[0]))
            n_pts = max(4, min(60, int(math.ceil(seg_len / 2.0)) + 1))
            ts = np.linspace(0.0, 1.0, n_pts, dtype=float)[:-1, None]
            chunks.append((1.0 - ts) * q[0] + ts * q[-1])
        else:
            chunks.append(eval_cubic(q, t[:-1]))
    chunks.append(run_segs[-1][1][-1][None, :])
    pts = np.vstack(chunks)
    if len(pts) < 3:
        return None
    mean_pt = pts.mean(axis=0)
    centered = pts - mean_pt
    cov = centered.T @ centered
    _, vecs = np.linalg.eigh(cov)
    d = vecs[:, -1]
    p0_orig, p1_orig = run_segs[0][1][0], run_segs[-1][1][-1]
    if float(np.dot(d, p1_orig - p0_orig)) < 0:
        d = -d
    d = _unit(d)
    p0_proj = mean_pt + float(np.dot(p0_orig - mean_pt, d)) * d
    p1_proj = mean_pt + float(np.dot(p1_orig - mean_pt, d)) * d
    if float(np.linalg.norm(p0_proj - p0_orig)) > 0.65 or float(np.linalg.norm(p1_proj - p1_orig)) > 0.65:
        return None
    return p0_proj, p1_proj


def _is_straight_run_candidate(segments, indices, tolerance, allow_flat_cubics=True):
    """True if contiguous contour indices form a dead-straight line (2 endpoints), never a smooth curve/bow."""
    n = len(segments)
    run_segs = [segments[k % n] for k in indices]
    p0 = run_segs[0][1][0]
    p1 = run_segs[-1][1][-1]
    chord = p1 - p0
    clen = float(np.linalg.norm(chord))
    if clen < 2.5:
        return False
    u = chord / clen

    # Protect true macro corners (>= 4 px arms turning > 16 deg) and strongly bowed cubics
    macro_dirs = []
    for op, q in run_segs:
        seg_v = q[-1] - q[0]
        seg_len = float(np.linalg.norm(seg_v))
        if op == 'C':
            if not allow_flat_cubics:
                return False
            if seg_len > 2.5 and _is_flat_bow(q, tolerance * 0.90):
                return False
            h1 = float(np.linalg.norm(q[1] - q[0]))
            h2 = float(np.linalg.norm(q[2] - q[3]))
            if seg_len > 1e-6 and (h1 + h2) > seg_len * 1.45:
                return False
        if seg_len >= 4.0:
            du = seg_v / seg_len
            if float(np.dot(du, u)) < 0.985:  # > 10 deg macro drift from chord
                return False
            macro_dirs.append(du)
    if len(macro_dirs) >= 2:
        for a_i in range(len(macro_dirs) - 1):
            if float(np.dot(macro_dirs[a_i], macro_dirs[a_i + 1])) < 0.961:  # > 16 deg interior corner
                return False

    # Sample arc-weighted points along the run so short 2 px end-stubs don't dominate tangent direction
    t = np.linspace(0.0, 1.0, 10, dtype=float)
    chunks = []
    for op, q in run_segs:
        if op == 'L':
            seg_len = float(np.linalg.norm(q[-1] - q[0]))
            n_pts = max(3, min(40, int(math.ceil(seg_len / 2.0)) + 1))
            ts = np.linspace(0.0, 1.0, n_pts, dtype=float)[:-1, None]
            chunks.append((1.0 - ts) * q[0] + ts * q[-1])
        else:
            chunks.append(eval_cubic(q, t[:-1]))
    chunks.append(p1[None, :])
    pts = np.vstack(chunks)

    # Check start-slice vs end-slice macro direction (ignore tiny <= 3 px tip step on long >= 20 px runs)
    if clen >= 12.0 and len(pts) >= 12:
        q_idx = max(3, len(pts) // 5)
        v_start = _unit(pts[q_idx] - pts[0])
        v_end = _unit(pts[-1] - pts[-1 - q_idx])
        if np.linalg.norm(v_start) > 0.5 and np.linalg.norm(v_end) > 0.5:
            min_slice_cos = 0.9969 if clen < 25.0 else 0.9950  # <= 5.7 deg total bend across run
            if float(np.dot(v_start, v_end)) < min_slice_cos:
                return False

    # Measure perpendicular residuals to orthogonal least-squares line cleanly in vectorized numpy
    mean_pt = pts.mean(axis=0)
    centered = pts - mean_pt
    _, vecs = np.linalg.eigh(centered.T @ centered)
    d_tls = _unit(vecs[:, -1])
    if float(np.dot(d_tls, u)) < 0:
        d_tls = -d_tls
    signed_d = centered[:, 0] * d_tls[1] - centered[:, 1] * d_tls[0]
    abs_d = np.abs(signed_d)
    max_perp = float(np.max(abs_d))
    rms_perp = float(np.sqrt(np.mean(signed_d * signed_d)))
    eff_max = min(0.24, tolerance * 0.90) if clen < 25.0 else min(0.65, max(tolerance * 1.10, 0.0032 * clen))
    eff_rms = min(0.28, max(tolerance * 0.85, 0.0012 * clen))
    if max_perp > eff_max or rms_perp > eff_rms:
        return False

    # Protect genuine large shallow bows curving consistently to one side
    interior = signed_d[2:-2]
    if 12.0 <= clen <= 220.0 and len(interior) >= 6:
        if max_perp > max(0.15, tolerance * 0.55, 0.0025 * clen):
            pos_frac = float(np.mean(interior > 0.04))
            neg_frac = float(np.mean(interior < -0.04))
            if pos_frac > 0.85 or neg_frac > 0.85:
                return False
    return True


def consolidate_straight_runs(segments, tolerance=0.25, reference=None, max_deviation=0.16):
    """Collapse maximal contiguous straight/flat-cubic runs into optimal 2-anchor L segments in O(M)."""
    n = len(segments)
    if n < 3:
        return segments
    work = [(op, q.copy()) for op, q in segments]
    ref_poly = _segments_to_polylines(reference) if (reference is not None and max_deviation is not None) else None
    changed = True
    while changed and len(work) >= 3:
        changed = False
        m = len(work)
        start_anchor = 0
        for k in range(m):
            op_a, qa = work[(k - 1) % m]
            op_b, qb = work[k]
            va = _unit(qa[-1] - qa[0])
            vb = _unit(qb[-1] - qb[0])
            if float(np.dot(va, vb)) < 0.961:  # real corner > 16 deg
                start_anchor = k
                break
        rotated = work[start_anchor:] + work[:start_anchor]
        i = 0
        new_list = []
        while i < len(rotated):
            best_j = i
            misses = 0
            max_j = min(len(rotated) - 1, i + m - 2)
            base_v = rotated[i][1][-1] - rotated[i][1][0]
            base_len = float(np.linalg.norm(base_v))
            u_base = (base_v / base_len) if base_len >= 3.0 else None
            for j in range(i + 1, max_j + 1):
                sj_v = rotated[j][1][-1] - rotated[j][1][0]
                sj_len = float(np.linalg.norm(sj_v))
                if u_base is not None and sj_len >= 4.0 and float(np.dot(sj_v / sj_len, u_base)) < 0.961:
                    break
                if _is_straight_run_candidate(rotated, list(range(i, j + 1)), tolerance):
                    best_j = j
                    misses = 0
                    if u_base is None:
                        cv = rotated[j][1][-1] - rotated[i][1][0]
                        cl = float(np.linalg.norm(cv))
                        if cl >= 3.0:
                            u_base = cv / cl
                else:
                    misses += 1
                    if misses == 1 and sj_len < 3.5 and j + 1 <= max_j:
                        continue
                    break
            if best_j > i:
                run_segs = rotated[i:best_j + 1]
                p0 = run_segs[0][1][0].copy()
                p1 = run_segs[-1][1][-1].copy()
                run_len = float(np.linalg.norm(p1 - p0))
                if run_len >= 20.0:
                    tls_pts = _fit_tls_line_endpoints(run_segs)
                    if tls_pts is not None:
                        p0, p1 = tls_pts
                merged = ('L', np.array([p0, p1], dtype=float))
                straight_budget = max(max_deviation or 0.24, min(0.55, 0.18 + 0.002 * run_len))
                ok_dev = (ref_poly is None) or (segments_max_deviation(run_segs, [merged]) <= straight_budget + 0.12)
                cand = [(op, q.copy()) for op, q in new_list] + [merged] + [(op, q.copy()) for op, q in rotated[best_j + 1:]]
                cand = _ensure_closed_endpoints(cand)
                if ok_dev and len(cand) >= 3:
                    if ref_poly is not None:
                        ra0, ra1, rpts = ref_poly
                        ca0, ca1, cpts = _segments_to_polylines(cand)
                        dev = max(_points_to_segments_max_dist(rpts, ca0, ca1), _points_to_segments_max_dist(cpts, ra0, ra1))
                        ok_dev = dev <= straight_budget + 1e-6
                    if ok_dev:
                        if new_list:
                            new_list[-1][1][-1] = p0.copy()
                        else:
                            rotated[-1][1][-1] = p0.copy()
                        if best_j + 1 < len(rotated):
                            rotated[best_j + 1][1][0] = p1.copy()
                        elif new_list:
                            new_list[0][1][0] = p1.copy()
                        new_list.append(merged)
                        i = best_j + 1
                        changed = True
                        continue
            new_list.append(rotated[i])
            i += 1
        work = new_list
    return _ensure_closed_endpoints(work)


def collapse_corner_bevel_stubs(segments, max_stub_len=2.4, min_arm_len=3.5, max_shift=0.85, min_corner_deg=22.0):
    """Replace tiny corner chamfer/stair stubs flanked by two long straight L rays with their exact intersection vertex."""
    work = [(op, q.copy()) for op, q in segments]
    if len(work) < 4:
        return work
    sin_corner = math.sin(math.radians(min_corner_deg))
    changed = True
    while changed and len(work) >= 4:
        changed = False
        n = len(work)
        for idx in range(n):
            prev_i = (idx - 1) % n
            next_i = (idx + 1) % n
            op_p, qp = work[prev_i]
            op_s, qs = work[idx]
            op_n, qn = work[next_i]
            if op_p != 'L' or op_n != 'L':
                continue
            stub_chord = float(np.linalg.norm(qs[-1] - qs[0]))
            if stub_chord > max_stub_len:
                continue
            if op_s == 'C':
                ctrl_len = (
                    float(np.linalg.norm(qs[1] - qs[0]))
                    + float(np.linalg.norm(qs[2] - qs[1]))
                    + float(np.linalg.norm(qs[3] - qs[2]))
                )
                if ctrl_len > max_stub_len * 1.35:
                    continue
            len_p = float(np.linalg.norm(qp[-1] - qp[0]))
            len_n = float(np.linalg.norm(qn[-1] - qn[0]))
            if len_p < min_arm_len or len_n < min_arm_len:
                continue
            u_in = (qp[-1] - qp[0]) / len_p
            u_out = (qn[-1] - qn[0]) / len_n
            denom = _cross2(u_in, u_out)
            if abs(denom) < sin_corner:
                continue
            # Solve qp[0] + t * u_in = qn[-1] - s * u_out  <=>  t * u_in + s * u_out = d
            d = qn[-1] - qp[0]
            t = _cross2(d, u_out) / denom
            s = _cross2(u_in, d) / denom
            if t < len_p - 0.65 or s < len_n - 0.65:
                continue
            p_star = qp[0] + t * u_in
            stub_mid = 0.5 * (qs[0] + qs[-1])
            if float(np.linalg.norm(p_star - stub_mid)) > max_shift:
                continue
            work[prev_i] = ('L', np.array([qp[0].copy(), p_star.copy()], dtype=float))
            work[next_i] = ('L', np.array([p_star.copy(), qn[-1].copy()], dtype=float))
            work.pop(idx)
            changed = True
            break
    return _ensure_closed_endpoints(work)


def consolidate_straights(segments, tolerance=0.25, reference=None, max_deviation=0.16):
    """Pass 2: convert nearly-straight cubics (guarding optical bowing), collapse straight runs, and merge collinear lines."""
    if len(segments) < 2:
        return segments

    work = [(op, q.copy()) for op, q in segments]
    # Batch-check straight C->L candidates locally in O(1) first, then validate globally against reference once
    ref_poly = _segments_to_polylines(reference) if (reference is not None and max_deviation is not None) else None
    batch_cand = list(work)
    flat_indices = []
    local_lim = max_deviation if max_deviation is not None else tolerance
    for idx, (op, q) in enumerate(work):
        if op == 'C':
            chord = float(np.linalg.norm(q[3] - q[0]))
            h1 = float(np.linalg.norm(q[1] - q[0]))
            h2 = float(np.linalg.norm(q[2] - q[3]))
            if chord >= 1.5 and (h1 + h2) <= chord * 1.4 and not _is_flat_bow(q, tolerance):
                l_seg = ('L', np.array([q[0].copy(), q[3].copy()], dtype=float))
                if max_deviation is None or segments_max_deviation([('C', q)], [l_seg]) <= local_lim + 1e-6:
                    batch_cand[idx] = l_seg
                    flat_indices.append(idx)
    if flat_indices:
        if ref_poly is None:
            work = batch_cand
        else:
            ra0, ra1, rpts = ref_poly
            ca0, ca1, cpts = _segments_to_polylines(batch_cand)
            if max(_points_to_segments_max_dist(rpts, ca0, ca1), _points_to_segments_max_dist(cpts, ra0, ra1)) <= max_deviation + 1e-6:
                work = batch_cand
            else:
                for idx in flat_indices:
                    cand = list(work)
                    cand[idx] = batch_cand[idx]
                    ca0, ca1, cpts = _segments_to_polylines(cand)
                    if max(_points_to_segments_max_dist(rpts, ca0, ca1), _points_to_segments_max_dist(cpts, ra0, ra1)) <= max_deviation + 1e-6:
                        work = cand

    changed = True
    while changed and len(work) >= 3:
        changed = False
        i = 0
        while i < len(work):
            if len(work) < 3:
                break
            nxt = (i + 1) % len(work)
            op_a, qa = work[i]
            op_b, qb = work[nxt]
            if op_a == 'L' and op_b == 'L':
                merged_seg = _merge_collinear_pair(qa, qb, tolerance)
                if merged_seg is not None:
                    if nxt == 0:
                        work[0] = merged_seg
                        work.pop()
                    else:
                        work[i] = merged_seg
                        work.pop(nxt)
                    changed = True
                    continue
            i += 1

    work = consolidate_straight_runs(work, tolerance=tolerance, reference=reference, max_deviation=max_deviation)
    return _ensure_closed_endpoints(work)


def _cubic_axis_extrema_t(p0, p1, p2, p3, axis):
    """Return sorted t in (0, 1) where dB_axis/dt == 0."""
    v0 = p1[axis] - p0[axis]
    v1 = p2[axis] - p1[axis]
    v2 = p3[axis] - p2[axis]
    a = v0 - 2.0 * v1 + v2
    b = 2.0 * (v1 - v0)
    c = v0
    roots = []
    if abs(a) < 1e-10:
        if abs(b) > 1e-10:
            t = -c / b
            if 0.0 < t < 1.0:
                roots.append(t)
    else:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sq = math.sqrt(disc)
            for t in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)):
                if 0.0 < t < 1.0:
                    roots.append(t)
    return sorted(roots)


def split_extrema(segments, min_chord=8.0, min_dist_from_end=3.5):
    """Pass 3: exact De Casteljau split at internal X/Y extrema so nodes sit cleanly on axis peaks."""
    out = []
    for op, q in segments:
        if op != 'C':
            out.append((op, q.copy()))
            continue
        chord = float(np.linalg.norm(q[3] - q[0]))
        if chord < min_chord:
            out.append((op, q.copy()))
            continue
        # Do not insert axis extrema on nearly-flat segments (e.g. subpixel wiggle on long stems/bars)
        u_ch = (q[3] - q[0]) / chord
        sagitta = max(abs(_cross2(u_ch, q[1] - q[0])), abs(_cross2(u_ch, q[2] - q[0])))
        if sagitta / chord < 0.012:
            out.append((op, q.copy()))
            continue
        min_d = max(min_dist_from_end, 0.08 * chord)
        candidates = []
        for axis in (0, 1):
            for t in _cubic_axis_extrema_t(q[0], q[1], q[2], q[3], axis):
                if 0.08 <= t <= 0.92:
                    pt = eval_cubic(q, [t])[0]
                    if (
                        float(np.linalg.norm(pt - q[0])) >= min_d
                        and float(np.linalg.norm(pt - q[3])) >= min_d
                    ):
                        candidates.append(t)
        candidates.sort()
        # Filter roots that are nearly identical in parameter or Euclidean space
        filtered = []
        for t in candidates:
            pt = eval_cubic(q, [t])[0]
            if not filtered or (t - filtered[-1][0] > 0.10 and float(np.linalg.norm(pt - filtered[-1][1])) >= min_d):
                filtered.append((t, pt))
        if not filtered:
            out.append((op, q.copy()))
            continue
        cur_q = q.copy()
        prev_t = 0.0
        for t, _ in filtered:
            rel_t = (t - prev_t) / max(1e-9, 1.0 - prev_t)
            if 0.04 < rel_t < 0.96:
                left_q, right_q = subdivide_cubic(cur_q, rel_t)
                out.append(('C', left_q))
                cur_q = right_q
                prev_t = t
        out.append(('C', cur_q))
    return _ensure_closed_endpoints(out)


def _snap_vec_to_hv(vec, sin_thresh):
    length = float(np.linalg.norm(vec))
    if length < 1e-8:
        return None, None
    u = vec / length
    if abs(u[1]) <= sin_thresh:
        return 0, np.array([math.copysign(length, u[0]) if abs(u[0]) > 1e-9 else length, 0.0], dtype=float)
    if abs(u[0]) <= sin_thresh:
        return 1, np.array([0.0, math.copysign(length, u[1]) if abs(u[1]) > 1e-9 else length], dtype=float)
    return None, None


def snap_hv_handles(segments, smooth_deg=12.0, corner_deg=5.0):
    """Pass 4: snap near-axial handles to exact H/V while protecting corners and smooth inflections."""
    n = len(segments)
    if n < 2:
        return segments
    corners, inflections = _corner_and_inflection_nodes(segments, corner_break_deg=25.0)
    out = [(op, q.copy()) for op, q in segments]
    sin_smooth = math.sin(math.radians(smooth_deg))
    sin_corner = math.sin(math.radians(corner_deg))

    for i in range(n):
        prev_i = (i - 1) % n
        op_p, qp = out[prev_i]
        op_n, qn = out[i]
        anchor = qn[0]
        if _is_point_in_list(anchor, inflections, tol=0.25):
            continue
        is_corner = _is_point_in_list(anchor, corners, tol=0.25)
        sin_lim = sin_corner if is_corner else sin_smooth

        if op_p == 'C' and op_n == 'C':
            v_in = anchor - qp[2]
            v_out = qn[1] - anchor
            if is_corner:
                ax_in, sv_in = _snap_vec_to_hv(v_in, sin_lim)
                ax_out, sv_out = _snap_vec_to_hv(v_out, sin_lim)
                if ax_in is not None:
                    qp[2] = anchor - sv_in
                if ax_out is not None:
                    qn[1] = anchor + sv_out
            else:
                ax_in, sv_in = _snap_vec_to_hv(v_in, sin_lim)
                ax_out, sv_out = _snap_vec_to_hv(v_out, sin_lim)
                if ax_in is not None and ax_in == ax_out and np.dot(_unit(sv_in), _unit(sv_out)) > 0.5:
                    if ax_in == 0:
                        qp[2][1] = anchor[1]
                        qn[1][1] = anchor[1]
                    else:
                        qp[2][0] = anchor[0]
                        qn[1][0] = anchor[0]
        elif op_p == 'L' and op_n == 'C' and not is_corner:
            line_dir = qp[1] - qp[0]
            ax_l, _ = _snap_vec_to_hv(line_dir, math.sin(math.radians(2.0)))
            v_out = qn[1] - anchor
            ax_out, _ = _snap_vec_to_hv(v_out, sin_smooth)
            if ax_l is not None and ax_l == ax_out:
                if ax_l == 0:
                    qn[1][1] = anchor[1]
                else:
                    qn[1][0] = anchor[0]
        elif op_p == 'C' and op_n == 'L' and not is_corner:
            line_dir = qn[1] - qn[0]
            ax_l, _ = _snap_vec_to_hv(line_dir, math.sin(math.radians(2.0)))
            v_in = anchor - qp[2]
            ax_in, _ = _snap_vec_to_hv(v_in, sin_smooth)
            if ax_l is not None and ax_l == ax_in:
                if ax_l == 0:
                    qp[2][1] = anchor[1]
                else:
                    qp[2][0] = anchor[0]

    return _ensure_closed_endpoints(out)


def _inflection_param(q, min_chord=14.0, min_dist=5.0, t_margin=0.18, min_lobe_turn_deg=50.0):
    """Find strongest genuine interior inflection parameter t in (0, 1) if present."""
    if float(np.linalg.norm(q[3] - q[0])) < min_chord:
        return None
    # B'(t) x B''(t) reduces to quadratic A t^2 + B t + C = 0
    d1 = q[1] - q[0]
    d2 = q[2] - 2.0 * q[1] + q[0]
    d3 = q[3] - 3.0 * q[2] + 3.0 * q[1] - q[0]
    a = 6.0 * _cross2(d2, d3)
    b = 6.0 * _cross2(d1, d3)
    c = 6.0 * _cross2(d1, d2)

    roots = []
    if abs(a) < 1e-10:
        if abs(b) > 1e-10:
            t = -c / b
            if t_margin <= t <= 1.0 - t_margin:
                roots.append(t)
    else:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sq = math.sqrt(disc)
            for t in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)):
                if t_margin <= t <= 1.0 - t_margin:
                    roots.append(t)

    for t in sorted(roots):
        pt = eval_cubic(q, [t])[0]
        if float(np.linalg.norm(pt - q[0])) < min_dist or float(np.linalg.norm(pt - q[3])) < min_dist:
            continue
        left_q, right_q = subdivide_cubic(q, t)
        for seg in (left_q, right_q):
            pass
        l_in = _unit(left_q[1] - left_q[0])
        l_out = _unit(left_q[3] - left_q[2])
        r_in = _unit(right_q[1] - right_q[0])
        r_out = _unit(right_q[3] - right_q[2])
        turn_l = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(l_in, l_out))))))
        turn_r = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(r_in, r_out))))))
        if turn_l >= min_lobe_turn_deg and turn_r >= min_lobe_turn_deg:
            return t
    return None


def split_inflections(segments):
    """Pass 5: place an on-curve node at genuine strong S-curve inflections."""
    out = []
    for op, q in segments:
        if op == 'C':
            t = _inflection_param(q)
            if t is not None:
                left_q, right_q = subdivide_cubic(q, t)
                out.append(('C', left_q))
                out.append(('C', right_q))
                continue
        out.append((op, q.copy()))
    return _ensure_closed_endpoints(out)


def _clamp_cubic(q, reach_max=0.90):
    nq = q.copy()
    p0, p3 = nq[0], nq[3]
    h1, h2 = nq[1] - p0, nq[2] - p3
    l1, l2 = float(np.linalg.norm(h1)), float(np.linalg.norm(h2))
    chord_v = p3 - p0
    chord = float(np.linalg.norm(chord_v))
    if l1 > 1e-8 and l2 > 1e-8 and chord > 1e-8:
        u1, u2 = h1 / l1, h2 / l2
        tri = handle_triangle(p0, u1, p3, u2)
        if tri is not None:
            t_max, s_max = tri
            if l1 > t_max:
                h1 = h1 * (t_max / l1)
                l1 = t_max
            if l2 > s_max:
                h2 = h2 * (s_max / l2)
                l2 = s_max
        e = chord_v / chord
        reach = float(np.dot(h1, e) - np.dot(h2, e))
        limit = chord * reach_max
        if reach > limit > 0.0:
            k = limit / reach
            h1 = h1 * k
            h2 = h2 * k
        nq[1] = p0 + h1
        nq[2] = p3 + h2
    t_test = np.linspace(0.0, 1.0, 9, dtype=float)
    shift = float(np.max(np.linalg.norm(eval_cubic(q, t_test) - eval_cubic(nq, t_test), axis=1)))
    return nq, shift


def cap_handles(segments, reach_max=0.90):
    """Pass 6a: clamp handles inside the magic triangle; split once first if trimming shifts shape > 0.12 px."""
    out = []
    for op, q in segments:
        if op != 'C':
            out.append((op, q.copy()))
            continue
        nq, shift = _clamp_cubic(q, reach_max=reach_max)
        if shift > 0.12 and float(np.linalg.norm(q[3] - q[0])) >= 6.0:
            lq, rq = subdivide_cubic(q, 0.5)
            lq_c, s1 = _clamp_cubic(lq, reach_max=reach_max)
            rq_c, s2 = _clamp_cubic(rq, reach_max=reach_max)
            if max(s1, s2) < shift * 0.6:
                out.append(('C', lq_c))
                out.append(('C', rq_c))
                continue
        out.append(('C', nq))
    return _ensure_closed_endpoints(out)


def even_handles(segments, ratio_trigger=1.35, min_chord=6.0, min_handle=1.2, max_dev_abs=0.22, max_dev_frac=0.012):
    """Pass 6b: rebalance lopsided handle lengths along existing tangents within tight deviation budget."""
    t_grid = np.linspace(0.0, 1.0, 17, dtype=float)
    s_grid = 1.0 - t_grid
    b0 = (s_grid**3)[:, None]
    b1 = (3.0 * s_grid * s_grid * t_grid)[:, None]
    b2 = (3.0 * s_grid * t_grid * t_grid)[:, None]
    b3 = (t_grid**3)[:, None]

    out = []
    for op, q in segments:
        if op != 'C':
            out.append((op, q.copy()))
            continue
        p0, c1, c2, p3 = q
        chord_v = p3 - p0
        chord = float(np.linalg.norm(chord_v))
        h1, h2 = c1 - p0, c2 - p3
        l1, l2 = float(np.linalg.norm(h1)), float(np.linalg.norm(h2))
        if chord < min_chord or (l1 < min_handle and l2 < min_handle) or l1 < 1e-8 or l2 < 1e-8:
            out.append(('C', q.copy()))
            continue
        u1, u2 = h1 / l1, h2 / l2
        spans = handle_spans(p0, u1, p3, u2)

        def _norm_ratio(la, lb):
            na, nb = (la / spans[0], lb / spans[1]) if spans else (la, lb)
            return max(na, nb) / max(1e-9, min(na, nb))

        cur_ratio = _norm_ratio(l1, l2)
        if cur_ratio < ratio_trigger:
            out.append(('C', q.copy()))
            continue

        orig_pts = b0 * p0 + b1 * c1 + b2 * c2 + b3 * p3
        budget = max(max_dev_abs, chord * max_dev_frac)
        e = chord_v / chord
        reach_limit = chord * 0.90
        tri = handle_triangle(p0, u1, p3, u2)
        lo = max(min_handle, min(l1, l2) * 0.5)
        hi = max(l1, l2) * 1.25
        if hi <= lo:
            out.append(('C', q.copy()))
            continue

        grid_vals = np.linspace(lo, hi, 15, dtype=float)
        la_g, lb_g = np.meshgrid(grid_vals, grid_vals, indexing='ij')
        la_f, lb_f = la_g.ravel(), lb_g.ravel()
        valid = (la_f * float(np.dot(u1, e)) - lb_f * float(np.dot(u2, e))) <= reach_limit
        if tri is not None:
            valid &= (la_f <= tri[0]) & (lb_f <= tri[1])
        if not np.any(valid):
            out.append(('C', q.copy()))
            continue

        la_v, lb_v = la_f[valid], lb_f[valid]
        c1_cand = p0[None, :] + la_v[:, None] * u1[None, :]
        c2_cand = p3[None, :] + lb_v[:, None] * u2[None, :]
        base = b0 * p0 + b3 * p3
        cand_pts = base[None, :, :] + b1[None, :, :] * c1_cand[:, None, :] + b2[None, :, :] * c2_cand[:, None, :]
        devs = np.max(np.linalg.norm(cand_pts - orig_pts[None, :, :], axis=2), axis=1)
        ok = devs <= budget
        if not np.any(ok):
            out.append(('C', q.copy()))
            continue

        la_ok, lb_ok, dev_ok = la_v[ok], lb_v[ok], devs[ok]
        na_ok, nb_ok = (la_ok / spans[0], lb_ok / spans[1]) if spans else (la_ok, lb_ok)
        ratios = np.maximum(na_ok, nb_ok) / np.maximum(1e-9, np.minimum(na_ok, nb_ok))
        best_idx = int(np.lexsort((dev_ok, np.round(ratios, 5)))[0])
        if ratios[best_idx] < cur_ratio - 1e-4:
            nq = q.copy()
            nq[1] = p0 + u1 * la_ok[best_idx]
            nq[2] = p3 + u2 * lb_ok[best_idx]
            out.append(('C', nq))
        else:
            out.append(('C', q.copy()))
    return _ensure_closed_endpoints(out)


def _fit_constrained_cubic(pts, u_left, u_right):
    """Fit a single cubic interpolating pts[0] and pts[-1] along fixed outer unit tangents."""
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if lengths[-1] < 1e-9:
        return None
    u = (lengths / lengths[-1])[:, None]
    s = 1.0 - u
    a1 = 3.0 * s * s * u * u_left[None, :]
    a2 = 3.0 * s * u * u * u_right[None, :]
    res = pts - (s**3 + 3.0 * s * s * u) * pts[0] - (3.0 * s * u * u + u**3) * pts[-1]
    c = np.array([[np.sum(a1 * a1), np.sum(a1 * a2)], [np.sum(a1 * a2), np.sum(a2 * a2)]], dtype=float)
    rhs = np.array([np.sum(a1 * res), np.sum(a2 * res)], dtype=float)
    if abs(np.linalg.det(c)) < 1e-10:
        return None
    alpha = np.linalg.solve(c, rhs)
    chord = float(np.linalg.norm(pts[-1] - pts[0]))
    if min(alpha) < chord * 0.05 or max(alpha) > chord * 1.5:
        return None
    return np.array([pts[0], pts[0] + u_left * alpha[0], pts[-1] + u_right * alpha[1], pts[-1]], dtype=float)


def merge_redundant_smooth_cubics(segments, tolerance=0.25, reference=None, max_deviation=0.24):
    """Pass 7: merge adjacent smooth non-extremum non-inflection cubics when one cubic fits tightly."""
    work = [(op, q.copy()) for op, q in segments]
    if len(work) < 4:
        return work
    ref_poly = _segments_to_polylines(reference) if (reference is not None and max_deviation is not None) else None
    t_sub = np.linspace(0.0, 1.0, 13, dtype=float)
    changed = True
    while changed and len(work) >= 4:
        changed = False
        xs = np.array([q[0][0] for _, q in work], dtype=float)
        ys = np.array([q[0][1] for _, q in work], dtype=float)
        x_min, x_max, y_min, y_max = xs.min(), xs.max(), ys.min(), ys.max()
        i = 0
        while i < len(work) and len(work) >= 4:
            nxt = (i + 1) % len(work)
            op_a, qa = work[i]
            op_b, qb = work[nxt]
            if op_a == 'C' and op_b == 'C':
                join = qb[0]
                vin, vout = _node_join_directions(work, nxt)
                is_smooth = float(np.dot(vin, vout)) > 0.96
                tiny_pair = (
                    float(np.linalg.norm(qa[3] - qa[0])) < 4.5
                    and float(np.linalg.norm(qb[3] - qb[0])) < 4.5
                )
                if tiny_pair and float(np.dot(vin, vout)) > 0.92:
                    is_smooth = True
                is_ext = (
                    abs(join[0] - x_min) < 0.8 or abs(join[0] - x_max) < 0.8
                    or abs(join[1] - y_min) < 0.8 or abs(join[1] - y_max) < 0.8
                )
                tan = _unit(vin + vout)
                is_inflect = _cross2(tan, qa[0] - join) * _cross2(tan, qb[3] - join) < -1e-4
                if is_smooth and (not is_ext or (tiny_pair and len(work) >= 7)) and not is_inflect:
                    u_l = _unit(qa[1] - qa[0])
                    u_r = _unit(qb[2] - qb[3])
                    pts = np.vstack((eval_cubic(qa, t_sub)[:-1], eval_cubic(qb, t_sub)))
                    cand_q = _fit_constrained_cubic(pts, u_l, u_r)
                    if cand_q is not None and np.all(np.isfinite(cand_q)):
                        cand_pair = [('C', cand_q)]
                        pair_tol = tolerance * (0.98 if tiny_pair else 0.85)
                        if segments_max_deviation([('C', qa), ('C', qb)], cand_pair) <= pair_tol:
                            cand_list = list(work)
                            if nxt == 0:
                                cand_list[0] = ('C', cand_q)
                                cand_list.pop()
                            else:
                                cand_list[i] = ('C', cand_q)
                                cand_list.pop(nxt)
                            if ref_poly is None:
                                work = cand_list
                                changed = True
                                continue
                            ra0, ra1, rpts = ref_poly
                            ca0, ca1, cpts = _segments_to_polylines(cand_list)
                            if max(_points_to_segments_max_dist(rpts, ca0, ca1), _points_to_segments_max_dist(cpts, ra0, ra1)) <= max_deviation + 1e-6:
                                work = cand_list
                                changed = True
                                continue
            i += 1
    return _ensure_closed_endpoints(work)


def cleanup_contour(segments, tolerance=0.25, max_deviation=0.24, full=True):
    """Run ordered V12 minimal-anchor Bezier cleanup passes guarded against cumulative drift."""
    if len(segments) < 2:
        return segments
    ref = [(op, q.copy()) for op, q in _ensure_closed_endpoints(segments)]
    cur = [(op, q.copy()) for op, q in ref]

    def apply_guarded(fn):
        nonlocal cur
        cand = fn(cur)
        cur = fidelity_constrain(ref, cur, cand, max_deviation)

    cur = consolidate_straights(cur, tolerance=tolerance, reference=ref, max_deviation=max_deviation)
    bevel_budget = max(0.55, (max_deviation or 0.24) * 2.2)
    cand_bevel = collapse_corner_bevel_stubs(cur)
    cur = fidelity_constrain(ref, cur, cand_bevel, bevel_budget)
    cur = consolidate_straights(cur, tolerance=tolerance, reference=ref, max_deviation=max_deviation)
    cur = split_extrema(cur)  # exact De Casteljau split preserves shape
    apply_guarded(lambda s: snap_hv_handles(s, smooth_deg=12.0, corner_deg=5.0))
    if full:
        cur = split_inflections(cur)  # exact De Casteljau split
        cur = merge_redundant_smooth_cubics(cur, tolerance=tolerance, reference=ref, max_deviation=max_deviation)
        apply_guarded(lambda s: even_handles(s))
    # Final collinear line / straight-run cleanup & mandatory magic-triangle clamp (0 triangle violations guaranteed)
    cur = consolidate_straights(cur, tolerance=max(tolerance, 0.22), reference=ref, max_deviation=max_deviation)
    cur = cap_handles(cur)
    return _ensure_closed_endpoints(cur)


def audit_contour_structure(segments):
    """Measure structural cleanliness metrics for testing and evaluation."""
    n = len(segments)
    tri_violations = 0
    extrema_total = 0
    extrema_hv = 0
    redundant_collinear_lines = 0
    sin_hv_tol = math.sin(math.radians(0.25))

    for i, (op, q) in enumerate(segments):
        if op == 'C':
            p0, p3 = q[0], q[3]
            h1, h2 = q[1] - p0, q[2] - p3
            l1, l2 = float(np.linalg.norm(h1)), float(np.linalg.norm(h2))
            chord_v = p3 - p0
            chord = float(np.linalg.norm(chord_v))
            if l1 > 1e-6 and l2 > 1e-6 and chord > 1e-6:
                u1, u2 = h1 / l1, h2 / l2
                tri = handle_triangle(p0, u1, p3, u2)
                if tri is not None and (l1 > tri[0] + 1e-3 or l2 > tri[1] + 1e-3):
                    tri_violations += 1
                elif float(np.dot(h1, chord_v / chord) - np.dot(h2, chord_v / chord)) > chord * 0.905:
                    tri_violations += 1
        elif op == 'L':
            op_n, qn = segments[(i + 1) % n]
            if op_n == 'L':
                d1, d2 = _unit(q[1] - q[0]), _unit(qn[1] - qn[0])
                chord = qn[1] - q[0]
                clen = float(np.linalg.norm(chord))
                if np.dot(d1, d2) > 0.996 and clen > 1e-8:
                    dev = abs(_cross2(q[1] - q[0], chord)) / clen
                    if dev <= 0.18:
                        redundant_collinear_lines += 1

    # Check H/V handle alignment at axis extrema on smooth C-C joins
    if n >= 2:
        xs = np.array([q[0][0] for _, q in segments], dtype=float)
        ys = np.array([q[0][1] for _, q in segments], dtype=float)
        x_min, x_max, y_min, y_max = xs.min(), xs.max(), ys.min(), ys.max()
        for i in range(n):
            op_p, qp = segments[(i - 1) % n]
            op_n, qn = segments[i]
            if op_p != 'C' or op_n != 'C':
                continue
            p = qn[0]
            vin, vout = _node_join_directions(segments, i)
            if float(np.dot(vin, vout)) < 0.94:
                continue
            is_x_ext = abs(p[0] - x_min) < 1e-2 or abs(p[0] - x_max) < 1e-2
            is_y_ext = abs(p[1] - y_min) < 1e-2 or abs(p[1] - y_max) < 1e-2
            if is_x_ext or is_y_ext:
                extrema_total += 1
                u_in = _unit(p - qp[2])
                u_out = _unit(qn[1] - p)
                if is_y_ext and abs(u_in[1]) <= sin_hv_tol and abs(u_out[1]) <= sin_hv_tol:
                    extrema_hv += 1
                elif is_x_ext and abs(u_in[0]) <= sin_hv_tol and abs(u_out[0]) <= sin_hv_tol:
                    extrema_hv += 1

    return {
        'handle_triangle_violations': tri_violations,
        'redundant_collinear_lines': redundant_collinear_lines,
        'extrema_total': extrema_total,
        'extrema_hv_aligned': extrema_hv,
    }
