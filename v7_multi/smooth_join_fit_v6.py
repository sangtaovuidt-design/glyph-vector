"""Jointly refit control handles while sharing tangents at smooth anchors (with neck-safe local cursor matching)."""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def unit(v):
    return v / max(1e-12, np.linalg.norm(v))


def values(q, u):
    t = u[:, None]
    s = 1 - t
    return s**3 * q[0] + 3 * s * s * t * q[1] + 3 * s * t * t * q[2] + t**3 * q[3]


def project(q, points, u):
    for _ in range(5):
        t = u[:, None]
        s = 1 - t
        q1 = 3 * np.diff(q, axis=0)
        q2 = 2 * np.diff(q1, axis=0)
        d1 = s * s * q1[0] + 2 * s * t * q1[1] + t * t * q1[2]
        d2 = s * q2[0] + t * q2[1]
        error = values(q, u) - points
        denominator = np.sum(d1 * d1 + error * d2, axis=1)
        step = np.divide(np.sum(error * d1, axis=1), denominator, out=np.zeros_like(u), where=np.abs(denominator) > 1e-10)
        candidate = np.clip(u - np.clip(step, -0.1, 0.1), 0, 1)
        candidate[0] = 0
        candidate[-1] = 1
        if np.any(np.diff(candidate) < 0):
            candidate = np.maximum.accumulate((candidate + u) / 2)
        u = candidate
    return u


def _find_segment_stop(points, cursor, target_pt, seg_chord_len, n_remaining):
    """Find next segment endpoint index monotonically along `points` without jumping across narrow necks."""
    max_idx = len(points) - n_remaining
    if max_idx <= cursor + 1:
        return min(len(points) - 1, cursor + 1)
    # Estimate expected arc advance in steps (~0.5px per point) and allow generous local window
    est_steps = max(4, int(round(seg_chord_len / 0.35)) + 16)
    win_end = min(max_idx, cursor + 1 + est_steps)
    sub = points[cursor + 1:win_end + 1]
    if len(sub) == 0:
        return min(len(points) - 1, cursor + 1)
    dists = np.linalg.norm(sub - target_pt, axis=1)
    best_local = int(np.argmin(dists))
    if dists[best_local] <= 2.5 or win_end == max_idx:
        return cursor + 1 + best_local
    # Fallback within valid suffix [cursor+1 .. max_idx]
    sub_all = points[cursor + 1:max_idx + 1]
    return cursor + 1 + int(np.argmin(np.linalg.norm(sub_all - target_pt, axis=1)))


def smooth_refit(segments, points, closed=False):
    if len(segments) < 2 or len(points) < 3:
        return segments
    n = len(segments)
    node_count = n if closed else n + 1
    theta = []
    fixed = {}
    for node in range(node_count):
        prev = (node - 1) % n if node > 0 or closed else None
        next_ = node % n if node < n or closed else None
        directions = []
        for index, incoming in ((prev, True), (next_, False)):
            if index is None:
                continue
            op, q = segments[index]
            d = unit(q[-1] - q[-2]) if incoming else unit(q[1] - q[0])
            directions.append(d)
            if op == 'L':
                fixed[node] = float(np.arctan2(d[1], d[0]))
        average = unit(np.sum(directions, axis=0))
        theta.append(float(np.arctan2(average[1], average[0])))

    x = []
    lower = []
    upper = []
    theta_var = {}
    for node in range(node_count):
        if node not in fixed:
            theta_var[node] = len(x)
            x.append(theta[node])
            lower.append(theta[node] - 0.7)
            upper.append(theta[node] + 0.7)

    items = []
    cursor = 0
    residual_count = 0
    for i, (op, q) in enumerate(segments):
        if cursor >= len(points) - 1:
            break
        remaining = n - i - 1
        chord_len = float(np.linalg.norm(q[-1] - q[0]))
        stop = _find_segment_stop(points, cursor, q[-1], chord_len, remaining)
        section = points[cursor:stop + 1]
        cursor = stop
        if op != 'C' or len(section) < 2:
            continue
        indices = np.unique(np.linspace(0, len(section) - 1, min(35, len(section))).round().astype(int))
        samples = section[indices]
        lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))]
        u = project(q, samples, lengths / max(lengths[-1], 1e-12))
        handles = [np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[-1] - q[-2])]
        handle_indices = []
        bound = max(1.0, np.linalg.norm(np.diff(section, axis=0), axis=1).sum() * 3.0)
        for h in handles:
            handle_indices.append(len(x))
            x.append(max(0.001, min(h, bound - 0.001)))
            lower.append(1e-6)
            upper.append(bound)
        items.append({
            'index': i, 'samples': samples, 'u': u,
            'start': i, 'end': (i + 1) % node_count,
            'handles': handle_indices, 'row': residual_count,
            'p0': q[0], 'p3': q[-1],
        })
        residual_count += len(samples) * 2

    if not items:
        return segments

    pattern = lil_matrix((residual_count, len(x)), dtype=np.int8)
    for item in items:
        columns = item['handles'] + [theta_var[node] for node in (item['start'], item['end']) if node in theta_var]
        for col in columns:
            pattern[item['row']:item['row'] + len(item['samples']) * 2, col] = 1
    pattern = pattern.tocsr()

    def curve(params, item):
        angles = [fixed[node] if node in fixed else params[theta_var[node]] for node in (item['start'], item['end'])]
        a, b = [np.array([np.cos(v), np.sin(v)]) for v in angles]
        h0, h1 = params[item['handles'][0]], params[item['handles'][1]]
        return np.array([item['p0'], item['p0'] + h0 * a, item['p3'] - h1 * b, item['p3']])

    def residual(params):
        return np.concatenate([(values(curve(params, item), item['u']) - item['samples']).ravel() for item in items])

    params = np.array(x)
    for _ in range(2):
        optimized = least_squares(
            residual, params, bounds=(lower, upper), jac_sparsity=pattern,
            method='trf', tr_solver='lsmr', max_nfev=14, ftol=1e-5, xtol=1e-5, gtol=1e-5,
        )
        params = optimized.x
        for item in items:
            item['u'] = project(curve(params, item), item['samples'], item['u'])

    output = [(op, q.copy()) for op, q in segments]
    for item in items:
        output[item['index']] = ('C', curve(params, item))
    return output
