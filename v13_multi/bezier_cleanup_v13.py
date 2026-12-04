"""V13 Bezier cleanup: V12 minimal-anchor straightness & handle rules + sharp acute-tip & mixed L/C bevel sharpening."""
import math
import sys
from pathlib import Path

import numpy as np

V12_DIR = str(Path(__file__).resolve().parent.parent / 'v12_multi')
if V12_DIR not in sys.path:
    sys.path.insert(0, V12_DIR)

from bezier_cleanup_v12 import (  # noqa: E402
    _cross2,
    _ensure_closed_endpoints,
    _fit_tls_line_endpoints,
    _unit,
    audit_contour_structure,
    cap_handles,
    collapse_corner_bevel_stubs,
    consolidate_straight_runs,
    consolidate_straights,
    eval_cubic,
    even_handles,
    fidelity_constrain,
    merge_redundant_smooth_cubics,
    segments_max_deviation,
    snap_hv_handles,
    split_extrema,
    split_inflections,
)


def sharpen_acute_corner_bevels_v13(segments, max_stub_len=3.2, min_arm_len=3.0, min_turn_deg=24.0):
    """Snap blunt/chamfered acute tips and corners flanked by straight/smooth arms back to their crisp apex."""
    work = [(op, q.copy()) for op, q in segments]
    if len(work) < 4:
        return work

    # Pass A: standard L -> stub -> L with higher shift tolerance specifically for sharp acute turns (>= 95 deg turn)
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
            stub_chord = float(np.linalg.norm(qs[-1] - qs[0]))
            if stub_chord > max_stub_len:
                continue
            if op_s == 'C':
                ctrl_len = (
                    float(np.linalg.norm(qs[1] - qs[0]))
                    + float(np.linalg.norm(qs[2] - qs[1]))
                    + float(np.linalg.norm(qs[3] - qs[2]))
                )
                if ctrl_len > max_stub_len * 1.45:
                    continue

            # Tangents at incoming & outgoing arms toward stub
            if op_p == 'L':
                len_p = float(np.linalg.norm(qp[-1] - qp[0]))
                if len_p < min_arm_len:
                    continue
                u_in = (qp[-1] - qp[0]) / len_p
            else:
                v_in = qp[-1] - qp[-2]
                ln_v = float(np.linalg.norm(v_in))
                len_p = float(np.linalg.norm(qp[-1] - qp[0]))
                if ln_v < 0.8 or len_p < min_arm_len + 1.0:
                    continue
                u_in = v_in / ln_v

            if op_n == 'L':
                len_n = float(np.linalg.norm(qn[-1] - qn[0]))
                if len_n < min_arm_len:
                    continue
                u_out = (qn[-1] - qn[0]) / len_n
            else:
                v_out = qn[1] - qn[0]
                ln_v = float(np.linalg.norm(v_out))
                len_n = float(np.linalg.norm(qn[-1] - qn[0]))
                if ln_v < 0.8 or len_n < min_arm_len + 1.0:
                    continue
                u_out = v_out / ln_v

            # Skip mixed C-C stubs unless strongly angular; focus on L-L or at least one L arm
            if op_p == 'C' and op_n == 'C':
                continue

            dot = float(np.clip(np.dot(u_in, u_out), -1.0, 1.0))
            turn_deg = math.degrees(math.acos(dot))
            if turn_deg < min_turn_deg:
                continue
            denom = _cross2(u_in, u_out)
            min_det = math.sin(math.radians(min(min_turn_deg, 180.0 - min_turn_deg)))
            if abs(denom) < max(0.14, min_det * 0.75):
                continue

            # Intersection along ray from incoming end (qp[-1] + t*u_in = qn[0] - s*u_out)
            d = qn[0] - qp[-1]
            t = _cross2(d, u_out) / denom
            s = _cross2(u_in, d) / denom
            # Must extend forward past stub endpoints (within small tolerance)
            if t < -0.25 or s < -0.25:
                continue
            p_star = qp[-1] + t * u_in
            stub_mid = 0.5 * (qs[0] + qs[-1])
            is_acute = turn_deg >= 95.0
            theoretical_ext = 0.5 * stub_chord * max(0.0, 1.0 - dot) / max(0.14, abs(denom))
            allow_shift = min(4.2, max(0.95, 1.35 * theoretical_ext)) if is_acute else 0.90
            if float(np.linalg.norm(p_star - stub_mid)) > allow_shift:
                continue

            if op_p == 'L':
                work[prev_i] = ('L', np.array([qp[0].copy(), p_star.copy()], dtype=float))
            else:
                new_qp = qp.copy()
                delta_p = p_star - qp[-1]
                new_qp[3] = p_star.copy()
                new_qp[2] = qp[2] + 0.5 * delta_p
                work[prev_i] = ('C', new_qp)

            if op_n == 'L':
                work[next_i] = ('L', np.array([p_star.copy(), qn[-1].copy()], dtype=float))
            else:
                new_qn = qn.copy()
                delta_n = p_star - qn[0]
                new_qn[0] = p_star.copy()
                new_qn[1] = qn[1] + 0.5 * delta_n
                work[next_i] = ('C', new_qn)

            work.pop(idx)
            changed = True
            break
    return _ensure_closed_endpoints(work)


def flatten_and_merge_straights_v13(segments, tolerance=0.25, reference=None, max_deviation=0.24):
    """Flatten residual low-sag straight cubics and merge slightly broken collinear L chains cleanly."""
    if len(segments) < 2:
        return segments
    work = [(op, q.copy()) for op, q in segments]
    dev_lim = max(0.24, max_deviation or 0.24)

    # 1. Per-segment flattening of residual low-sag straight cubics (protecting true optical bowls >= 0.25px)
    changed_c = False
    for idx, (op, q) in enumerate(work):
        if op == 'C':
            chord = q[3] - q[0]
            clen = float(np.linalg.norm(chord))
            if clen < 5.0:
                continue
            h1 = float(np.linalg.norm(q[1] - q[0]))
            h2 = float(np.linalg.norm(q[2] - q[3]))
            if (h1 + h2) > clen * 1.38:
                continue
            pts = eval_cubic(q, np.linspace(0.0, 1.0, 17))
            u = chord / clen
            max_bow = float(np.max(np.abs(np.array([_cross2(u, pt - q[0]) for pt in pts], dtype=float))))
            bow_lim = min(0.25, max(0.18, 0.005 * clen))
            if max_bow <= bow_lim:
                l_seg = ('L', np.array([q[0].copy(), q[3].copy()], dtype=float))
                if reference is None:
                    work[idx] = l_seg
                    changed_c = True
                else:
                    cand = list(work)
                    cand[idx] = l_seg
                    if segments_max_deviation(reference, cand) <= dev_lim + 0.04:
                        work = cand
                        changed_c = True

    # 2. Merge L+L pairs broken by small raster/bevel kinks (up to <= 6 deg when tail <= 9px, keeping deviation tight)
    changed = True
    while changed and len(work) >= 3:
        changed = False
        n = len(work)
        for i in range(n):
            nxt = (i + 1) % n
            op_a, qa = work[i]
            op_b, qb = work[nxt]
            if op_a != 'L' or op_b != 'L':
                continue
            la = float(np.linalg.norm(qa[1] - qa[0]))
            lb = float(np.linalg.norm(qb[1] - qb[0]))
            if la < 1e-8 or lb < 1e-8:
                continue
            d1, d2 = (qa[1] - qa[0]) / la, (qb[1] - qb[0]) / lb
            dot = float(np.clip(np.dot(d1, d2), -1.0, 1.0))
            cos_lim = 0.9945 if min(la, lb) <= 9.0 else 0.9978  # ~6.0 deg on short stub, ~3.8 deg on long arms
            if dot <= cos_lim:
                continue
            chord = qb[1] - qa[0]
            clen = float(np.linalg.norm(chord))
            if clen < 1e-8:
                continue
            dev = abs(_cross2(qa[1] - qa[0], chord)) / clen
            pair_lim = min(0.32, max(0.22, 0.0038 * clen))
            if dev <= pair_lim:
                merged = ('L', np.array([qa[0].copy(), qb[1].copy()], dtype=float))
                cand_m = [(op, q.copy()) for op, q in work]
                if nxt == 0:
                    cand_m[0] = merged
                    cand_m.pop()
                else:
                    cand_m[i] = merged
                    cand_m.pop(nxt)
                if reference is None or segments_max_deviation(reference, cand_m) <= max(dev_lim + 0.06, pair_lim + 0.08):
                    work = cand_m
                    changed = True
                    break
    return _ensure_closed_endpoints(work)


def snap_hv_straight_lines_v13(segments, max_angle_deg=0.75, max_perp_px=0.55, min_len=8.0):
    """Snap nearly-horizontal and nearly-vertical L segments dead flat without introducing gaps."""
    if len(segments) < 3:
        return segments
    work = [(op, q.copy()) for op, q in segments]
    n = len(work)
    sin_lim = math.sin(math.radians(max_angle_deg))

    targets = {}
    for i, (op, q) in enumerate(work):
        if op != 'L':
            continue
        dx = float(q[1, 0] - q[0, 0])
        dy = float(q[1, 1] - q[0, 1])
        clen = math.hypot(dx, dy)
        if clen < min_len:
            continue
        if abs(dy) <= max_perp_px and abs(dy) / clen <= sin_lim:
            targets[i] = ('H', 0.5 * float(q[0, 1] + q[1, 1]))
        elif abs(dx) <= max_perp_px and abs(dx) / clen <= sin_lim:
            targets[i] = ('V', 0.5 * float(q[0, 0] + q[1, 0]))

    if not targets:
        return work

    for i in range(n):
        prev_i = (i - 1) % n
        t_prev = targets.get(prev_i)
        t_curr = targets.get(i)
        if t_prev is None and t_curr is None:
            continue

        old_pt = work[i][1][0].copy()
        new_pt = old_pt.copy()
        for t_info in (t_prev, t_curr):
            if t_info is None:
                continue
            axis, val = t_info
            if axis == 'H':
                new_pt[1] = val
            else:
                new_pt[0] = val

        delta = new_pt - old_pt
        if float(np.linalg.norm(delta)) > 0.42:
            continue

        op_p, qp = work[prev_i]
        qp[-1] = new_pt.copy()
        if op_p == 'C' and t_prev is None:
            qp[-2] = qp[-2] + 0.5 * delta

        op_n, qn = work[i]
        qn[0] = new_pt.copy()
        if op_n == 'C' and t_curr is None:
            qn[1] = qn[1] + 0.5 * delta

    return _ensure_closed_endpoints(work)


def collapse_wavy_straight_spans_v13(segments, reference=None, max_deviation=0.24, scale_hint=1.0):
    """Collapse wavy/staircase multi-segment straight runs (at any angle, including upscaled crops) into one TLS L."""
    work = [(op, q.copy()) for op, q in segments]
    if len(work) < 4:
        return work
    scale_eff = min(2.8, max(1.0, float(scale_hint)))
    abs_cap = max(0.48, 0.42 * scale_eff)
    t_sub = np.linspace(0.0, 1.0, 11, dtype=float)
    changed = True
    while changed and len(work) >= 4:
        changed = False
        n = len(work)
        # Start iteration at a real corner so a straight run isn't split across wrap-around
        start_anchor = 0
        for k in range(n):
            _, qa = work[(k - 1) % n]
            _, qb = work[k]
            va = _unit(qa[-1] - qa[0])
            vb = _unit(qb[-1] - qb[0])
            if float(np.dot(va, vb)) < 0.961:
                start_anchor = k
                break
        rotated = work[start_anchor:] + work[:start_anchor]
        out = []
        i = 0
        while i < len(rotated):
            best_j = i
            best_endpoints = None
            for j in range(i + 1, min(len(rotated) - 1, i + n - 2) + 1):
                # Must stay smoothly/collinearly aligned from i..j
                _, qj = rotated[j]
                _, qp = rotated[j - 1]
                vj = _unit(qj[-1] - qj[0])
                vp = _unit(qp[-1] - qp[0])
                if float(np.dot(vp, vj)) < 0.97:
                    break
                span = rotated[i:j + 1]
                p0 = span[0][1][0]
                p1 = span[-1][1][-1]
                clen = float(np.linalg.norm(p1 - p0))
                if clen < 25.0:
                    continue

                # Arc-length-balanced samples for unbiased TLS best-fit line + dense boundary points for max error
                fit_pts = []
                bound_pts = [p0]
                for op_s, qs in span:
                    seg_len = float(np.linalg.norm(qs[-1] - qs[0]))
                    n_fit = max(3, min(40, int(math.ceil(seg_len / 4.0)) + 1))
                    tf = np.linspace(0.0, 1.0, n_fit, dtype=float)
                    if op_s == 'L':
                        f_chunk = (1.0 - tf[:-1, None]) * qs[0] + tf[:-1, None] * qs[1]
                        fit_pts.append(f_chunk)
                        bound_pts.append(qs[1])
                    else:
                        f_chunk = eval_cubic(qs, tf[:-1])
                        fit_pts.append(f_chunk)
                        bound_pts.extend(eval_cubic(qs, t_sub)[1:])
                fit_pts.append(p1[None, :])
                fit_arr = np.vstack(fit_pts)
                bound_arr = np.asarray(bound_pts, dtype=float)

                mean_pt = fit_arr.mean(axis=0)
                centered = fit_arr - mean_pt
                _, vecs = np.linalg.eigh(centered.T @ centered)
                u_tls = _unit(vecs[:, -1])
                if float(np.dot(u_tls, p1 - p0)) < 0.0:
                    u_tls = -u_tls

                # Every sub-segment along span and both end tangents must closely match u_tls (blocks corners/curves)
                if not all(float(np.dot(_unit(qs[-1] - qs[0]), u_tls)) >= 0.985 for _, qs in span):
                    continue
                op_s0, qs0 = span[0]
                op_s1, qs1 = span[-1]
                t0 = _unit((qs0[1] - qs0[0]) if op_s0 == 'C' else (qs0[-1] - qs0[0]))
                t1 = _unit((qs1[-1] - qs1[-2]) if op_s1 == 'C' else (qs1[-1] - qs1[0]))
                if float(np.dot(t0, u_tls)) < 0.980 or float(np.dot(t1, u_tls)) < 0.980:
                    continue

                max_perp = float(np.max(np.abs(np.array([_cross2(u_tls, pt - mean_pt) for pt in bound_arr], dtype=float))))
                rel_cap = max(0.38, 0.0028 * clen)
                wave_lim = min(abs_cap, rel_cap)
                if max_perp <= wave_lim:
                    p0_proj = mean_pt + float(np.dot(p0 - mean_pt, u_tls)) * u_tls
                    p1_proj = mean_pt + float(np.dot(p1 - mean_pt, u_tls)) * u_tls
                    if float(np.linalg.norm(p0_proj - p0)) <= abs_cap * 1.15 and float(np.linalg.norm(p1_proj - p1)) <= abs_cap * 1.15:
                        best_j = j
                        best_endpoints = (p0_proj, p1_proj)
            if best_j > i and best_endpoints is not None:
                p0_new, p1_new = best_endpoints
                clen = float(np.linalg.norm(p1_new - p0_new))
                merged = ('L', np.array([p0_new.copy(), p1_new.copy()], dtype=float))
                cand = [(op, q.copy()) for op, q in out] + [merged] + [(op, q.copy()) for op, q in rotated[best_j + 1:]]
                cand = _ensure_closed_endpoints(cand)
                budget = max(max_deviation or 0.24, min(abs_cap * 1.20, 0.30 + 0.0028 * clen))
                if len(cand) >= 3 and (reference is None or segments_max_deviation(reference, cand) <= budget):
                    if out:
                        out[-1][1][-1] = p0_new.copy()
                    else:
                        rotated[-1][1][-1] = p0_new.copy()
                    if best_j + 1 < len(rotated):
                        rotated[best_j + 1][1][0] = p1_new.copy()
                    elif out:
                        out[0][1][0] = p1_new.copy()
                    out.append(merged)
                    i = best_j + 1
                    changed = True
                    continue
            out.append(rotated[i])
            i += 1
        work = out
    return _ensure_closed_endpoints(work)


def cleanup_contour_v13(segments, tolerance=0.25, max_deviation=0.24, full=True, preserve_ellipse=False, scale_hint=1.0):
    """Run V13 minimal-anchor Bezier cleanup while preserving exact 4-C ellipses, sharp tips, and dead-straight edges."""
    if len(segments) < 2:
        return segments
    if preserve_ellipse and len(segments) == 4 and all(op == 'C' for op, _ in segments):
        return _ensure_closed_endpoints(cap_handles([(op, q.copy()) for op, q in segments]))

    ref = [(op, q.copy()) for op, q in _ensure_closed_endpoints(segments)]
    cur = [(op, q.copy()) for op, q in ref]

    def apply_guarded(fn, budget=max_deviation):
        nonlocal cur
        cand = fn(cur)
        cur = fidelity_constrain(ref, cur, cand, budget)

    cur = consolidate_straights(cur, tolerance=tolerance, reference=ref, max_deviation=max_deviation)
    cur = flatten_and_merge_straights_v13(cur, tolerance=tolerance, reference=ref, max_deviation=max_deviation)
    bevel_budget = max(0.65, (max_deviation or 0.24) * 2.5)
    cand_bevel = collapse_corner_bevel_stubs(cur)
    cur = fidelity_constrain(ref, cur, cand_bevel, bevel_budget)
    cand_sharp = sharpen_acute_corner_bevels_v13(cur)
    cur = fidelity_constrain(ref, cur, cand_sharp, bevel_budget)
    cur = consolidate_straights(cur, tolerance=tolerance, reference=ref, max_deviation=max_deviation)
    cur = split_extrema(cur)
    apply_guarded(lambda s: snap_hv_handles(s, smooth_deg=12.0, corner_deg=5.0))
    if full:
        cur = split_inflections(cur)
        cur = merge_redundant_smooth_cubics(cur, tolerance=tolerance, reference=ref, max_deviation=max_deviation)
        apply_guarded(lambda s: even_handles(s))
    final_dev = max(max_deviation or 0.24, 0.24)
    cur = consolidate_straights(cur, tolerance=max(tolerance, 0.22), reference=ref, max_deviation=final_dev)
    cur = flatten_and_merge_straights_v13(cur, tolerance=max(tolerance, 0.22), reference=ref, max_deviation=final_dev)
    cur = collapse_wavy_straight_spans_v13(cur, reference=ref, max_deviation=final_dev, scale_hint=scale_hint)
    hv_budget = (final_dev + 0.16) if max_deviation is not None else None
    apply_guarded(lambda s: snap_hv_straight_lines_v13(s, max_angle_deg=0.75, max_perp_px=0.55, min_len=8.0), budget=hv_budget)
    cur = consolidate_straight_runs(cur, tolerance=max(tolerance, 0.22), reference=ref, max_deviation=final_dev)
    cur = cap_handles(cur)
    return _ensure_closed_endpoints(cur)
