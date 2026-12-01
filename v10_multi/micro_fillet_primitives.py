"""Exact 2D geometric generator for 7 classes of small rounded corners (R=1.0-7.0px) and sharp contrast pairs."""
import math
import random
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros_like(v)


def build_filleted_polygon(vertices, radii, arc_step=0.22):
    """Build both SVG path commands (with exact 'A' arcs) and dense Shapely Polygon from vertices & per-vertex radii."""
    pts = np.asarray(vertices, dtype=float)
    n = len(pts)
    if n < 3:
        return None, None

    ring_pts = []
    svg_parts = []
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        e_in = p_prev - p_curr
        e_out = p_next - p_curr
        l_in = float(np.linalg.norm(e_in))
        l_out = float(np.linalg.norm(e_out))
        u_in = _unit(e_in)
        u_out = _unit(e_out)
        dot = float(np.clip(np.dot(u_in, u_out), -0.9999, 0.9999))
        angle = math.acos(dot)
        half = 0.5 * angle
        r = float(radii[i])

        if r <= 0.05 or half < 0.08 or half > math.pi * 0.49 or min(l_in, l_out) < 1.0:
            ring_pts.append((float(p_curr[0]), float(p_curr[1])))
            if i == 0:
                svg_parts.append(f'M {p_curr[0]:.4f} {p_curr[1]:.4f}')
            else:
                svg_parts.append(f'L {p_curr[0]:.4f} {p_curr[1]:.4f}')
            continue

        tan_h = math.tan(half)
        sin_h = math.sin(half)
        max_d = 0.42 * min(l_in, l_out)
        d = min(max_d, r / max(1e-6, tan_h))
        r_eff = d * tan_h
        if r_eff < 0.35:
            ring_pts.append((float(p_curr[0]), float(p_curr[1])))
            svg_parts.append(('M' if i == 0 else 'L') + f' {p_curr[0]:.4f} {p_curr[1]:.4f}')
            continue

        t1 = p_curr + d * u_in
        t2 = p_curr + d * u_out
        bis = _unit(u_in + u_out)
        center = p_curr + bis * (r_eff / max(1e-6, sin_h))

        a1 = math.atan2(t1[1] - center[1], t1[0] - center[0])
        a2 = math.atan2(t2[1] - center[1], t2[0] - center[0])
        da = a2 - a1
        while da > math.pi:
            da -= 2.0 * math.pi
        while da < -math.pi:
            da += 2.0 * math.pi

        arc_len = abs(da) * r_eff
        steps = max(4, int(math.ceil(arc_len / arc_step)) + 1)
        thetas = np.linspace(a1, a1 + da, steps)
        for th in thetas:
            ring_pts.append((float(center[0] + r_eff * math.cos(th)), float(center[1] + r_eff * math.sin(th))))

        sweep = 1 if da > 0 else 0
        if i == 0:
            svg_parts.append(f'M {t1[0]:.4f} {t1[1]:.4f}')
        else:
            svg_parts.append(f'L {t1[0]:.4f} {t1[1]:.4f}')
        svg_parts.append(f'A {r_eff:.4f} {r_eff:.4f} 0 0 {sweep} {t2[0]:.4f} {t2[1]:.4f}')

    svg_parts.append('Z')
    poly = Polygon(ring_pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area < 4.0:
        return None, None
    return poly, ' '.join(svg_parts)


def _geom_to_svg_cmd(geom):
    """Serialize any Shapely Polygon/MultiPolygon into clean SVG path commands."""
    polys = list(geom.geoms) if hasattr(geom, 'geoms') else [geom]
    cmds = []
    for p in polys:
        if p.geom_type != 'Polygon' or p.area < 0.25:
            continue
        ext = np.asarray(p.exterior.coords, dtype=float)
        if len(ext) >= 4:
            cmds.append(f'M {ext[0, 0]:.4f} {ext[0, 1]:.4f}')
            for pt in ext[1:-1]:
                cmds.append(f'L {pt[0]:.4f} {pt[1]:.4f}')
            cmds.append('Z')
        for hole in p.interiors:
            hr = np.asarray(hole.coords, dtype=float)
            if len(hr) >= 4:
                # Reverse hole winding for clean nonzero/evenodd fill
                hr_rev = hr[::-1]
                cmds.append(f'M {hr_rev[0, 0]:.4f} {hr_rev[0, 1]:.4f}')
                for pt in hr_rev[1:-1]:
                    cmds.append(f'L {pt[0]:.4f} {pt[1]:.4f}')
                cmds.append('Z')
    return ' '.join(cmds)


def _rotate_translate(pts, angle_rad, tx, ty):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]], dtype=float)
    return (np.asarray(pts, dtype=float) @ rot.T) + np.array([tx, ty], dtype=float)


def sample_primitive_pair(kind: str, rng: random.Random, size: int = 256):
    """Return (sharp_or_alt_geom_and_svg, filleted_geom_and_svg) for micro-fillet contrast & 7-class coverage."""
    cx = size * 0.5 + rng.uniform(-16.0, 16.0)
    cy = size * 0.5 + rng.uniform(-16.0, 16.0)
    ang = rng.uniform(-math.pi / 6, math.pi / 6)

    if kind == 'uroko_serif_tip':
        # Mimics Songti/Serif horizontal bar + tilted triangular terminal with sharp peak & tiny rounded far tip
        bar_len = rng.uniform(95.0, 155.0)
        bar_h = rng.uniform(10.0, 18.0)
        tri_w = rng.uniform(22.0, 38.0)
        tri_h = rng.uniform(14.0, 26.0)
        nose_h = rng.uniform(4.5, 9.0)
        raw = [
            (-bar_len * 0.5, -bar_h * 0.5),
            (bar_len * 0.5 - tri_w, -bar_h * 0.5),
            (bar_len * 0.5 - tri_w * 0.45, -bar_h * 0.5 - tri_h),
            (bar_len * 0.5, -bar_h * 0.5 + nose_h * 0.15),
            (bar_len * 0.5 - 2.0, bar_h * 0.5),
            (-bar_len * 0.5 + 4.0, bar_h * 0.5),
        ]
        # Optionally attach crossing vertical stem
        pts = _rotate_translate(raw, ang, cx, cy)
        r_tip = rng.uniform(1.5, 4.8)
        r_nose = rng.uniform(1.2, 3.8)
        radii_fillet = [0.0, rng.uniform(1.0, 3.0), 0.0, r_tip, r_nose, 0.0]
        radii_sharp = [0.0] * len(raw)

        g_f, cmd_f = build_filleted_polygon(pts, radii_fillet)
        g_s, cmd_s = build_filleted_polygon(pts, radii_sharp)
        if rng.random() < 0.55 and g_f is not None and g_s is not None:
            stem_w = rng.uniform(20.0, 34.0)
            stem_h = rng.uniform(110.0, 165.0)
            sx0 = cx - rng.uniform(10.0, 28.0)
            stem_pts = _rotate_translate([
                (-stem_w * 0.5, -bar_h * 0.5),
                (stem_w * 0.5, -bar_h * 0.5),
                (stem_w * 0.5, stem_h * 0.55),
                (-stem_w * 0.5, stem_h * 0.55),
            ], ang, sx0, cy)
            stem_g, _ = build_filleted_polygon(stem_pts, [0.0, 0.0, rng.uniform(1.2, 3.5), 0.0])
            if stem_g is not None:
                g_f = unary_union([g_f, stem_g])
                g_s = unary_union([g_s, stem_g])
                cmd_f = _geom_to_svg_cmd(g_f)
                cmd_s = _geom_to_svg_cmd(g_s)
        return (g_s, cmd_s), (g_f, cmd_f)

    elif kind == 'outer_inner_fillet':
        # L, T, U, Z or notched polygon with mixed outer/inner fillets R in [1.2, 6.5]
        shape = rng.choice(['L', 'T', 'U', 'step'])
        t = rng.uniform(14.0, 28.0)
        w = rng.uniform(95.0, 155.0)
        h = rng.uniform(95.0, 155.0)
        if shape == 'L':
            raw = [(-w * 0.5, -h * 0.5), (-w * 0.5 + t, -h * 0.5), (-w * 0.5 + t, h * 0.5 - t), (w * 0.5, h * 0.5 - t), (w * 0.5, h * 0.5), (-w * 0.5, h * 0.5)]
        elif shape == 'T':
            raw = [(-w * 0.5, -h * 0.5), (w * 0.5, -h * 0.5), (w * 0.5, -h * 0.5 + t), (t * 0.5, -h * 0.5 + t), (t * 0.5, h * 0.5), (-t * 0.5, h * 0.5), (-t * 0.5, -h * 0.5 + t), (-w * 0.5, -h * 0.5 + t)]
        elif shape == 'U':
            raw = [(-w * 0.5, -h * 0.5), (-w * 0.5 + t, -h * 0.5), (-w * 0.5 + t, h * 0.5 - t), (w * 0.5 - t, h * 0.5 - t), (w * 0.5 - t, -h * 0.5), (w * 0.5, -h * 0.5), (w * 0.5, h * 0.5), (-w * 0.5, h * 0.5)]
        else:
            raw = [(-w * 0.5, -h * 0.4), (0.0, -h * 0.4), (0.0, -h * 0.1), (w * 0.5, -h * 0.1), (w * 0.5, h * 0.4), (-w * 0.15, h * 0.4), (-w * 0.15, h * 0.1), (-w * 0.5, h * 0.1)]
        pts = _rotate_translate(raw, ang, cx, cy)
        radii_f = [rng.uniform(1.2, 6.2) if rng.random() < 0.72 else 0.0 for _ in raw]
        if sum(r > 0 for r in radii_f) == 0:
            radii_f[0] = rng.uniform(1.8, 5.0)
        radii_s = [0.0] * len(raw)
        return build_filleted_polygon(pts, radii_s), build_filleted_polygon(pts, radii_f)

    elif kind == 'round_caps_and_dots':
        # Curved/straight thin strokes with small round endcaps R=1.8..6.0 + 1-3 satellite dots
        n_strokes = rng.randint(2, 4)
        geoms_f, geoms_s = [], []
        for _ in range(n_strokes):
            r_cap = rng.uniform(1.8, 6.0)
            p0 = np.array([cx + rng.uniform(-70, 70), cy + rng.uniform(-70, 70)])
            p1 = p0 + np.array([rng.uniform(-80, 80), rng.uniform(-80, 80)])
            mid = 0.5 * (p0 + p1) + np.array([rng.uniform(-28, 28), rng.uniform(-28, 28)])
            ts = np.linspace(0.0, 1.0, 24)[:, None]
            curve = (1 - ts) ** 2 * p0 + 2 * (1 - ts) * ts * mid + ts ** 2 * p1
            line = LineString(curve)
            geoms_f.append(line.buffer(r_cap, cap_style=1, join_style=1, resolution=24))
            geoms_s.append(line.buffer(r_cap, cap_style=2, join_style=2, resolution=16))
        for _ in range(rng.randint(1, 3)):
            dc = (cx + rng.uniform(-65, 65), cy + rng.uniform(-65, 65))
            dr = rng.uniform(1.8, 5.2)
            geoms_f.append(Point(dc).buffer(dr, resolution=24))
            geoms_s.append(Point(dc).buffer(dr, resolution=4))  # diamond/square tiny dot contrast
        gf = unary_union(geoms_f)
        gs = unary_union(geoms_s)
        return (gs, _geom_to_svg_cmd(gs)), (gf, _geom_to_svg_cmd(gf))

    elif kind == 'bracketed_serif_inktrap':
        # Vertical stem + top/bottom serif bars + rounded concave fillets or acute ink traps
        stem_w = rng.uniform(16.0, 30.0)
        stem_h = rng.uniform(100.0, 155.0)
        serif_w = rng.uniform(44.0, 82.0)
        serif_h = rng.uniform(6.0, 13.0)
        br = rng.uniform(3.0, 8.5)
        raw = [
            (-serif_w * 0.5, -stem_h * 0.5),
            (serif_w * 0.5, -stem_h * 0.5),
            (serif_w * 0.5, -stem_h * 0.5 + serif_h),
            (stem_w * 0.5 + br, -stem_h * 0.5 + serif_h),
            (stem_w * 0.5, -stem_h * 0.5 + serif_h + br),
            (stem_w * 0.5, stem_h * 0.5 - serif_h - br),
            (stem_w * 0.5 + br, stem_h * 0.5 - serif_h),
            (serif_w * 0.5, stem_h * 0.5 - serif_h),
            (serif_w * 0.5, stem_h * 0.5),
            (-serif_w * 0.5, stem_h * 0.5),
            (-serif_w * 0.5, stem_h * 0.5 - serif_h),
            (-stem_w * 0.5 - br, stem_h * 0.5 - serif_h),
            (-stem_w * 0.5, stem_h * 0.5 - serif_h - br),
            (-stem_w * 0.5, -stem_h * 0.5 + serif_h + br),
            (-stem_w * 0.5 - br, -stem_h * 0.5 + serif_h),
            (-serif_w * 0.5, -stem_h * 0.5 + serif_h),
        ]
        pts = _rotate_translate(raw, ang, cx, cy)
        r_fil = rng.uniform(1.6, 5.2)
        radii_f = [rng.uniform(1.0, 2.5) if idx in (0, 1, 2, 7, 8, 9, 10, 15) else r_fil for idx in range(len(raw))]
        radii_s = [0.0] * len(raw)
        return build_filleted_polygon(pts, radii_s), build_filleted_polygon(pts, radii_f)

    else:  # 'rounded_counters'
        # Outer frame + 1-3 small rounded rectangular / oval holes (R=1.5..5.5)
        ow = rng.uniform(100.0, 165.0)
        oh = rng.uniform(90.0, 155.0)
        outer_pts = _rotate_translate([(-ow * 0.5, -oh * 0.5), (ow * 0.5, -oh * 0.5), (ow * 0.5, oh * 0.5), (-ow * 0.5, oh * 0.5)], ang, cx, cy)
        r_out = [rng.uniform(1.5, 6.0) if rng.random() < 0.75 else 0.0 for _ in range(4)]
        g_out_f, _ = build_filleted_polygon(outer_pts, r_out)
        g_out_s, _ = build_filleted_polygon(outer_pts, [0.0] * 4)
        if g_out_f is None or g_out_s is None:
            return None, None
        holes_f, holes_s = [], []
        n_holes = rng.randint(1, 3)
        for hi in range(n_holes):
            hw = rng.uniform(18.0, min(42.0, ow * 0.45))
            hh = rng.uniform(14.0, min(38.0, oh * 0.42))
            ox = cx + (0.0 if n_holes == 1 else (hi - (n_holes - 1) * 0.5) * (hw + rng.uniform(12.0, 20.0)))
            oy = cy + rng.uniform(-12.0, 12.0)
            hpts = _rotate_translate([(-hw * 0.5, -hh * 0.5), (hw * 0.5, -hh * 0.5), (hw * 0.5, hh * 0.5), (-hw * 0.5, hh * 0.5)], ang, ox, oy)
            hf, _ = build_filleted_polygon(hpts, [rng.uniform(1.5, 5.5)] * 4)
            hs, _ = build_filleted_polygon(hpts, [0.0] * 4)
            if hf is not None:
                holes_f.append(hf)
            if hs is not None:
                holes_s.append(hs)
        if holes_f:
            g_out_f = g_out_f.difference(unary_union(holes_f))
        if holes_s:
            g_out_s = g_out_s.difference(unary_union(holes_s))
        return (g_out_s, _geom_to_svg_cmd(g_out_s)), (g_out_f, _geom_to_svg_cmd(g_out_f))
