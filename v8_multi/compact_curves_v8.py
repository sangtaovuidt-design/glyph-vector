"""V8 corner-unrounding + micro-fillet preserving cubic/line vectorizer."""
import numpy as np
from scipy.signal import savgol_filter, find_peaks
from skimage.measure import find_contours
from smooth_join_fit_v6 import smooth_refit, _find_segment_stop


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v)


def evaluate(q, t):
    t = np.asarray(t)[:, None]
    s = 1 - t
    return s**3 * q[0] + 3 * s * s * t * q[1] + 3 * s * t * t * q[2] + t**3 * q[3]


def generate(points, u, left, right):
    t = u[:, None]
    s = 1 - t
    basis = np.column_stack(((3 * s * s * t).ravel(), (3 * s * t * t).ravel()))
    residual_free = points - s**3 * points[0] - t**3 * points[-1]
    gram = basis.T @ basis
    if abs(np.linalg.det(gram)) > 1e-12 and len(points) > 3:
        controls = np.linalg.solve(gram, basis.T @ residual_free)
        polygon = np.vstack((points[0], controls, points[-1]))
        if np.linalg.norm(np.diff(polygon, axis=0), axis=1).sum() < 3 * np.linalg.norm(np.diff(points, axis=0), axis=1).sum():
            return polygon
    a1 = 3 * s * s * t * left
    a2 = 3 * s * t * t * right
    residual = points - (s**3 + 3 * s * s * t) * points[0] - (3 * s * t * t + t**3) * points[-1]
    c = np.array([[np.sum(a1 * a1), np.sum(a1 * a2)], [np.sum(a1 * a2), np.sum(a2 * a2)]])
    rhs = np.array([np.sum(a1 * residual), np.sum(a2 * residual)])
    length = np.linalg.norm(points[-1] - points[0])
    alpha = np.linalg.solve(c, rhs) if abs(np.linalg.det(c)) > 1e-12 else np.array([-1.0, -1.0])
    if min(alpha) < length * 1e-6 or max(alpha) > np.linalg.norm(np.diff(points, axis=0), axis=1).sum() * 3:
        alpha = np.array([length / 3, length / 3])
    return np.array([points[0], points[0] + left * alpha[0], points[-1] + right * alpha[1], points[-1]])


def parameters(q, points, u):
    t = u[:, None]
    s = 1 - t
    value = evaluate(q, u)
    d = 3 * (q[1:] - q[:-1])
    dd = 2 * (d[1:] - d[:-1])
    first = s * s * d[0] + 2 * s * t * d[1] + t * t * d[2]
    second = s * dd[0] + t * dd[1]
    difference = value - points
    denominator = np.sum(first * first + difference * second, axis=1)
    numerator = np.sum(difference * first, axis=1)
    step = np.divide(numerator, denominator, out=np.zeros_like(u), where=np.abs(denominator) > 1e-12)
    step = np.clip(step, -0.1, 0.1)
    updated = np.clip(u - step, 0, 1)
    updated[0] = 0
    updated[-1] = 1
    if np.any(np.diff(updated) < 0):
        updated = (u + updated) / 2
        if np.any(np.diff(updated) < 0):
            updated = np.maximum.accumulate(updated)
    return updated


def is_straight(points, tolerance, min_length=8.0, max_turn_deg=3.5):
    if len(points) < 2:
        return False
    chord = points[-1] - points[0]
    length = np.linalg.norm(chord)
    if length < min_length or length <= 1e-10:
        return False
    t = np.clip((points - points[0]) @ chord / (length * length), 0, 1)
    line_error = np.linalg.norm(points - (points[0] + t[:, None] * chord), axis=1).max()
    if line_error > tolerance:
        return False
    if len(points) >= 5:
        quarter = max(1, len(points) // 4)
        begin = unit(points[quarter] - points[0])
        end = unit(points[-1] - points[-1 - quarter])
        turn = np.degrees(np.arccos(np.clip(begin @ end, -1, 1)))
        if turn > max_turn_deg:
            return False
    return True


def fit_cubic_single(points, left, right, tolerance):
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if distances[-1] < 1e-10:
        return None, 0.0, len(points) // 2
    u = distances / distances[-1]
    best = None
    best_error = float('inf')
    best_split = len(points) // 2
    for _ in range(9):
        q = generate(points, u, left, right)
        errors = np.sum((evaluate(q, u) - points) ** 2, axis=1)
        split = int(errors.argmax())
        error = float(errors[split])
        if error < best_error:
            best, best_error, best_split = q, error, split
        if error <= tolerance * tolerance:
            return q, error, split
        new_u = parameters(q, points, u)
        if np.max(np.abs(new_u - u)) < 1e-5:
            break
        u = new_u
    return best, best_error, best_split


def fit(points, left, right, tolerance, depth=0):
    if len(points) < 2:
        return []
    if is_straight(points, tolerance, min_length=8.0, max_turn_deg=3.5):
        return [('L', np.array([points[0], points[-1]]))]
    q, best_error, split = fit_cubic_single(points, left, right, tolerance)
    if q is not None and best_error <= tolerance * tolerance:
        return [('C', q)]
    if split <= 0 or split >= len(points) - 1:
        split = len(points) // 2
    if len(points) <= 3:
        distance = np.linalg.norm(points[-1] - points[0]) / 3
        return [('C', np.array([points[0], points[0] + left * distance, points[-1] + right * distance, points[-1]]))]
    if depth >= 24:
        return [('L', np.array([p, q_pt])) for p, q_pt in zip(points[:-1], points[1:])]
    k = min(4, split, len(points) - split - 1)
    tangent = unit(points[split - k] - points[split + k])
    if np.linalg.norm(tangent) < 1e-10:
        tangent = unit(points[split] - points[split + 1])
    return fit(points[:split + 1], left, tangent, tolerance, depth + 1) + fit(points[split:], -tangent, right, tolerance, depth + 1)


def align_join(first, second):
    op_a, a = first
    op_b, b = second
    outgoing = unit(a[-1] - a[-2])
    incoming = unit(b[1] - b[0])
    if outgoing @ incoming < 0.85:
        return
    if op_a == 'L' and op_b == 'C':
        b[1] = b[0] + outgoing * max(0.0, (b[1] - b[0]) @ outgoing)
    elif op_a == 'C' and op_b == 'L':
        a[-2] = a[-1] - incoming * max(0.0, (a[-1] - a[-2]) @ incoming)
    elif op_a == op_b == 'C':
        direction = unit(outgoing + incoming)
        a[-2] = a[-1] - direction * np.linalg.norm(a[-1] - a[-2])
        b[1] = b[0] + direction * np.linalg.norm(b[1] - b[0])


def merge_adjacent_segments(segments, work, tolerance):
    if len(segments) < 2 or len(work) < 3:
        return segments
    merged = [segments[0]]
    for op, q in segments[1:]:
        prev_op, prev_q = merged[-1]
        if prev_op == 'L' and op == 'L':
            d1 = unit(prev_q[-1] - prev_q[0])
            d2 = unit(q[-1] - q[0])
            if d1 @ d2 > 0.995:
                chord = q[-1] - prev_q[0]
                clen = np.linalg.norm(chord)
                if clen > 1e-10:
                    mid = prev_q[-1] - prev_q[0]
                    perp = abs(mid[0] * chord[1] - mid[1] * chord[0]) / clen
                    if perp <= tolerance * 0.75:
                        merged[-1] = ('L', np.array([prev_q[0], q[-1]]))
                        continue
        merged.append((op, q))

    if len(merged) < 2:
        return merged

    cursor = 0
    spans = []
    n_m = len(merged)
    for idx, (op, q) in enumerate(merged):
        if cursor >= len(work) - 1:
            spans.append((op, q, len(work) - 1, len(work) - 1))
            continue
        remaining = n_m - idx - 1
        chord_len = float(np.linalg.norm(q[-1] - q[0]))
        stop = _find_segment_stop(work, cursor, q[-1], chord_len, remaining)
        spans.append((op, q, cursor, stop))
        cursor = stop

    out = [spans[0]]
    for op, q, s0, s1 in spans[1:]:
        p_op, p_q, ps0, ps1 = out[-1]
        if p_op == 'C' and op == 'C':
            d_out = unit(p_q[-1] - p_q[-2])
            d_in = unit(q[1] - q[0])
            if d_out @ d_in > 0.85 and s1 - ps0 >= 4:
                sub = work[ps0:s1 + 1]
                left = unit(p_q[1] - p_q[0])
                right = unit(q[-2] - q[-1])
                cand, err, _ = fit_cubic_single(sub, left, right, tolerance)
                if cand is not None and err <= (tolerance * 1.15) ** 2:
                    out[-1] = ('C', cand, ps0, s1)
                    continue
        out.append((op, q, s0, s1))
    return [(op, q) for op, q, _, _ in out]


def fit_line_direction(pts):
    centered = pts - pts.mean(axis=0)
    cov = centered.T @ centered
    _, vecs = np.linalg.eigh(cov)
    d = vecs[:, -1]
    if d @ (pts[-1] - pts[0]) < 0:
        d = -d
    d = unit(d)
    perp = np.abs(centered[:, 0] * d[1] - centered[:, 1] * d[0]).max()
    return d, float(perp)


def turning_angles(ring, k):
    inc = ring - np.roll(ring, k, axis=0)
    out = np.roll(ring, -k, axis=0) - ring
    cos = np.sum(inc * out, axis=1) / np.maximum(1e-12, np.linalg.norm(inc, axis=1) * np.linalg.norm(out, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def detect_corners_multiscale(ring, delta, corner_angle):
    """Detect both wide corners and tightly spaced (2.0px) sharp vertices near micro-fillets."""
    count = len(ring)
    k_fine = max(2, int(round(1.35 / delta)))
    k_coarse = max(k_fine + 1, int(round(3.5 / delta)))

    ang_fine = turning_angles(ring, k_fine)
    ang_coarse = turning_angles(ring, k_coarse)

    fine_thresh = min(corner_angle, 36.0)
    coarse_thresh = min(corner_angle, 40.0)

    tiled_f = np.r_[ang_fine, ang_fine, ang_fine]
    pf, _ = find_peaks(tiled_f, height=fine_thresh, distance=max(2, int(round(2.0 / delta))))
    fine_peaks = np.unique(pf[(pf >= count) & (pf < 2 * count)] - count)

    tiled_c = np.r_[ang_coarse, ang_coarse, ang_coarse]
    pc, _ = find_peaks(tiled_c, height=coarse_thresh, distance=max(2, int(round(3.5 / delta))))
    coarse_peaks = np.unique(pc[(pc >= count) & (pc < 2 * count)] - count)

    merged = list(fine_peaks)
    min_sep = max(3, int(round(2.2 / delta)))
    for cp in coarse_peaks:
        if all(min((cp - fp) % count, (fp - cp) % count) > min_sep for fp in fine_peaks):
            merged.append(int(cp))
    return np.sort(np.unique(merged))


def unround_corner_points(ring, corners, delta):
    """Preserve exact sharp corners on long straight sides; keep short micro-fillet vertices un-distorted."""
    count = len(ring)
    n_c = len(corners)

    if n_c == 1:
        c = corners[0]
        m = max(2, int(round(1.25 / delta)))
        w = max(3, int(round(2.5 / delta)))
        if count > 2 * (m + w + 2):
            pts_in = ring[[(c - m - j) % count for j in range(w, -1, -1)]]
            pts_out = ring[[(c + m + j) % count for j in range(w + 1)]]
            t_in, err_in = fit_line_direction(pts_in)
            t_out_fwd, err_out = fit_line_direction(pts_out)
            t_out = -t_out_fwd
            det = t_in[0] * (-t_out[1]) - t_in[1] * (-t_out[0])
            if abs(det) >= 0.25 and err_in <= 0.22 and err_out <= 0.22:
                a, b = np.linalg.solve(np.column_stack((t_in, -t_out)), pts_out[0] - pts_in[-1])
                p_star = pts_in[-1] + a * t_in
                max_shift = min(3.2, 1.8 / max(0.35, abs(det)))
                if a > -0.35 and b > -0.35 and np.linalg.norm(p_star - ring[c]) <= max_shift and a <= 4.2 and b <= 4.2:
                    indices = [(c + m + j) % count for j in range(count - 2 * m + 1)]
                    pts = [p_star] + [ring[i] for i in indices if np.linalg.norm(ring[i] - p_star) > 0.15] + [p_star]
                    return [np.array(pts)]
        ordered = np.vstack((ring[c:], ring[:c], ring[c:c + 1]))
        return [ordered]

    m_in_list, m_out_list, new_pts = [], [], []
    base_trim = max(2, int(round(1.25 / delta)))
    base_win = max(3, int(round(2.5 / delta)))

    for idx, c in enumerate(corners):
        prev_c = corners[(idx - 1) % n_c]
        next_c = corners[(idx + 1) % n_c]
        prev_gap = (c - prev_c) % count or count
        next_gap = (next_c - c) % count or count

        if prev_gap >= 10:
            m_in = min(base_trim, max(1, (prev_gap - 3) // 4))
            w_in = min(base_win, max(2, prev_gap - m_in - 2))
        elif prev_gap >= 4:
            m_in = 1
            w_in = max(2, prev_gap - 2)
        else:
            m_in = 0
            w_in = 0

        if next_gap >= 10:
            m_out = min(base_trim, max(1, (next_gap - 3) // 4))
            w_out = min(base_win, max(2, next_gap - m_out - 2))
        elif next_gap >= 4:
            m_out = 1
            w_out = max(2, next_gap - 2)
        else:
            m_out = 0
            w_out = 0

        if m_in == 0 or m_out == 0 or w_in < 2 or w_out < 2:
            m_in_list.append(0)
            m_out_list.append(0)
            new_pts.append(ring[c].copy())
            continue

        in_idx = [(c - m_in - j) % count for j in range(w_in, -1, -1)]
        out_idx = [(c + m_out + j) % count for j in range(w_out + 1)]
        pts_in = ring[in_idx]
        pts_out = ring[out_idx]

        t_in, err_in = fit_line_direction(pts_in)
        t_out_fwd, err_out = fit_line_direction(pts_out)
        t_out = -t_out_fwd
        p_in = pts_in[-1]
        p_out = pts_out[0]

        det = t_in[0] * (-t_out[1]) - t_in[1] * (-t_out[0])
        if abs(det) < 0.25 or err_in > 0.22 or err_out > 0.22:
            m_in_list.append(0)
            m_out_list.append(0)
            new_pts.append(ring[c].copy())
            continue

        a, b = np.linalg.solve(np.column_stack((t_in, -t_out)), p_out - p_in)
        p_star = p_in + a * t_in

        shift = np.linalg.norm(p_star - ring[c])
        max_shift = min(3.2, 1.8 / max(0.35, abs(det)))
        if a > -0.35 and b > -0.35 and shift <= max_shift and a <= 4.2 and b <= 4.2:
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
        next_c = corners[next_idx]
        start_pt = new_pts[idx]
        end_pt = new_pts[next_idx]

        raw_start = (c + m_out_list[idx]) % count
        raw_end = (next_c - m_in_list[next_idx]) % count
        span = (raw_end - raw_start) % count
        if span == 0 and (m_out_list[idx] > 0 or m_in_list[next_idx] > 0):
            interior = ring[raw_start:raw_start + 1]
        else:
            indices = [(raw_start + j) % count for j in range(span + 1)]
            interior = ring[indices]

        pts = [start_pt]
        for pt in interior:
            if np.linalg.norm(pt - pts[-1]) > 0.15 and np.linalg.norm(pt - end_pt) > 0.15:
                pts.append(pt)
        pts.append(end_pt)
        pieces.append(np.array(pts))

    return pieces


def split_straight_and_fit(piece, tolerance, smoothing, is_corner_bounded):
    if len(piece) <= 2:
        return [('L', np.array([piece[0], piece[-1]]))]

    chord_len = np.linalg.norm(piece[-1] - piece[0])
    # Do NOT force short curved fillets (<6px) into straight lines prematurely
    min_straight = 5.0 if is_corner_bounded else 8.0
    if is_straight(piece, tolerance if (is_corner_bounded and chord_len < 12) else tolerance,
                   min_length=min_straight, max_turn_deg=4.5 if is_corner_bounded else 3.5):
        return [('L', np.array([piece[0], piece[-1]]))]

    work = piece.copy()
    # Preserve short micro-fillet arcs (<11 points or <9px arc) from savgol flattening
    lengths_pre = np.r_[0, np.cumsum(np.linalg.norm(np.diff(work, axis=0), axis=1))]
    if smoothing > 0 and len(work) >= 11 and lengths_pre[-1] >= 8.0:
        delta = max(0.25, lengths_pre[-1] / (len(work) - 1))
        window = min(len(work) - (1 - len(work) % 2), max(5, 2 * int(round(smoothing / delta)) + 1))
        if window >= 5 and window <= len(work):
            smoothed = savgol_filter(work, window, 2, axis=0, mode='interp')
            if is_corner_bounded:
                d_edge = np.minimum(lengths_pre, lengths_pre[-1] - lengths_pre)
                protection = np.clip((d_edge - 0.5) / 1.5, 0.0, 1.0)
            else:
                protection = np.ones(len(work))
            protection[0] = 0.0
            protection[-1] = 0.0
            work = work + (smoothed - work) * protection[:, None]

    if is_straight(work, tolerance, min_length=min_straight, max_turn_deg=3.8):
        return [('L', np.array([work[0], work[-1]]))]

    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(work, axis=0), axis=1))]
    if lengths[-1] >= 12.0 and len(work) >= 10:
        best_prefix = 0
        for end_i in range(len(work) - 3, 4, -1):
            if lengths[end_i] < 8.0:
                break
            if is_straight(work[:end_i + 1], tolerance * 0.75, min_length=8.0, max_turn_deg=2.5):
                best_prefix = end_i
                break
        if best_prefix > 0:
            line_seg = ('L', np.array([work[0], work[best_prefix]]))
            tail = work[best_prefix:]
            if lengths[-1] - lengths[best_prefix] < 2.5 and is_straight(tail, tolerance * 0.85, min_length=0.5, max_turn_deg=10.0):
                return [('L', np.array([work[0], work[-1]]))]
            left_dir = unit(work[best_prefix] - work[0])
            step = min(4, max(1, (len(tail) - 1) // 3))
            right_dir = unit(tail[-1 - step] - tail[-1])
            rest = fit(tail, left_dir, right_dir, tolerance)
            rest = merge_adjacent_segments(rest, tail, tolerance)
            if rest:
                align_join(line_seg, rest[0])
            return [line_seg] + rest

        best_suffix = 0
        for start_i in range(3, len(work) - 4):
            if lengths[-1] - lengths[start_i] < 8.0:
                break
            if is_straight(work[start_i:], tolerance * 0.75, min_length=8.0, max_turn_deg=2.5):
                best_suffix = start_i
                break
        if best_suffix > 0:
            head = work[:best_suffix + 1]
            line_seg = ('L', np.array([work[best_suffix], work[-1]]))
            step = min(4, max(1, (len(head) - 1) // 3))
            left_dir = unit(head[step] - head[0])
            right_dir = unit(work[best_suffix] - work[-1])
            first = fit(head, left_dir, right_dir, tolerance)
            first = merge_adjacent_segments(first, head, tolerance)
            if first:
                align_join(first[-1], line_seg)
            return first + [line_seg]

    step = min(4, max(1, (len(work) - 1) // 3))
    left_dir = unit(work[step] - work[0])
    right_dir = unit(work[-1 - step] - work[-1])
    pieces = fit(work, left_dir, right_dir, tolerance)
    pieces = merge_adjacent_segments(pieces, work, tolerance)
    if is_corner_bounded and len(pieces) >= 2 and lengths[-1] >= 8.0:
        pieces = smooth_refit(pieces, work)
    return pieces


def contour_segments(points, tolerance=0.25, smoothing=0.8, corner_angle=55):
    if np.linalg.norm(points[0] - points[-1]) > 1e-9:
        points = np.vstack((points, points[0]))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    total = length[-1]
    count = max(12, int(np.ceil(total / 0.5)))
    arclength = np.linspace(0, total, count, endpoint=False)
    ring = np.column_stack([np.interp(arclength, length, points[:, j]) for j in (0, 1)])
    delta = total / count

    corners = detect_corners_multiscale(ring, delta, corner_angle)
    if len(corners) > 0:
        pieces_pts = unround_corner_points(ring, corners, delta)
        result = []
        for piece in pieces_pts:
            result.extend(split_straight_and_fit(piece, tolerance, smoothing, is_corner_bounded=True))
        return result

    if smoothing > 0 and count >= 11 and total >= 16.0:
        window = min(count - (1 - count % 2), max(5, 2 * int(round(smoothing / delta)) + 1))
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
        left = unit(piece[step] - piece[0])
        right = unit(piece[-1 - step] - piece[-1])
        sub = fit(piece, left, right, tolerance)
        sub = merge_adjacent_segments(sub, piece, tolerance)
        result.extend(sub)
    start = extrema[0]
    ordered = np.vstack((ring[start:], ring[:start], ring[start:start + 1]))
    return smooth_refit(result, ordered, closed=True)


def field_to_svg(field, width=None, height=None, tolerance=0.25, smoothing=0.8, corner_angle=55):
    field = np.asarray(field, dtype=float).squeeze()
    if field.ndim != 2 or not np.isfinite(field).all():
        raise ValueError('Invalid distance field')
    fh, fw = field.shape
    out_w = int(fw if width is None else width)
    out_h = int(fh if height is None else height)
    contours = find_contours(np.pad(field, 1, constant_values=-1), 0, fully_connected='high')
    commands = []
    cubic, lines, anchors, closed = 0, 0, 0, 0
    for contour in contours:
        if len(contour) < 4:
            continue
        points = np.column_stack(((contour[:, 1] - 0.5) * out_w / fw, (contour[:, 0] - 0.5) * out_h / fh))
        area = abs(np.sum(points[:-1, 0] * points[1:, 1] - points[1:, 0] * points[:-1, 1])) / 2
        if area < 0.15:
            continue
        segments = contour_segments(points, tolerance, smoothing, corner_angle)
        if not segments:
            continue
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
        'fit_tolerance_svg_pixels': tolerance,
        'smoothing_arc_pixels': smoothing,
        'corner_angle_degrees': corner_angle,
        'optimizer': 'v8 sharp-corner + micro-fillet preserving',
    }
