"""Pure vector generator for V13 Geometric Primitives: multi-angle straight strokes, rects/trapezoids, circles/ellipses/arcs, acute polygons/arrows, and compound CAD/packaging icons (both positive & knockout)."""
import math
import random
import sys
from pathlib import Path

import numpy as np
from shapely.affinity import rotate as shp_rotate, scale as shp_scale, translate as shp_translate
from shapely.geometry import LineString, Point as ShpPoint, Polygon, box
from shapely.ops import unary_union

V12_DIR = str(Path(__file__).resolve().parent.parent / 'v12_multi')
if V12_DIR not in sys.path:
    sys.path.insert(0, V12_DIR)

from micro_fillet_primitives import _geom_to_svg_cmd, _rotate_translate, build_filleted_polygon  # noqa: E402


def _rounded_rect(x0, y0, x1, y1, r):
    b = box(x0, y0, x1, y1)
    if r <= 0.2:
        return b
    rc = min(r, 0.48 * min(x1 - x0, y1 - y0))
    return b.buffer(-rc, join_style=2).buffer(rc, resolution=24)


def _ellipse_geom(cx, cy, rx, ry, theta_deg=0.0, res=64):
    g = ShpPoint(0.0, 0.0).buffer(1.0, resolution=res)
    g = shp_scale(g, xfact=max(1.0, rx), yfact=max(1.0, ry), origin=(0.0, 0.0))
    if abs(theta_deg) > 1e-4:
        g = shp_rotate(g, theta_deg, origin=(0.0, 0.0), use_radians=False)
    return shp_translate(g, xoff=cx, yoff=cy)


def _rotated_bar(cx, cy, length, width, angle_deg, round_cap=False):
    hw, hh = length * 0.5, width * 0.5
    if round_cap:
        r = min(hw * 0.9, hh)
        g = _rounded_rect(-hw, -hh, hw, hh, r)
    else:
        g = box(-hw, -hh, hw, hh)
    if abs(angle_deg) > 1e-6:
        g = shp_rotate(g, angle_deg, origin=(0.0, 0.0), use_radians=False)
    return shp_translate(g, xoff=cx, yoff=cy)


def _pick_angle_deg(rng):
    band = rng.choices(['hv', 'shallow', 'mid', 'steep_diag'], weights=[0.22, 0.42, 0.24, 0.12], k=1)[0]
    if band == 'hv':
        return rng.choice([0.0, 90.0, -90.0, 180.0])
    if band == 'shallow':
        # Crucial shallow angles (1.5..14 deg off H or V) where raster staircase ripple peaks
        base = rng.choice([0.0, 90.0, -90.0])
        delta = float(rng.uniform(1.5, 14.0)) * rng.choice([-1.0, 1.0])
        return base + delta
    if band == 'mid':
        return rng.choice([0.0, 90.0]) + float(rng.uniform(14.0, 45.0)) * rng.choice([-1.0, 1.0])
    return float(rng.uniform(-89.0, 89.0))


def _sample_lines_angles(rng, size=256):
    cx, cy = size * 0.5 + rng.uniform(-12.0, 12.0), size * 0.5 + rng.uniform(-12.0, 12.0)
    variant = rng.choices(['single_bar', 'parallel_bars', 'junction_cross', 'stair_ladder'], weights=[0.32, 0.34, 0.22, 0.12], k=1)[0]
    ang = _pick_angle_deg(rng)
    round_cap = rng.random() < 0.25

    if variant == 'single_bar':
        ln = float(rng.uniform(110.0, 226.0))
        w = float(rng.uniform(4.5, 34.0))
        return _rotated_bar(cx, cy, ln, w, ang, round_cap=round_cap)

    if variant == 'parallel_bars':
        n_bars = rng.randint(2, 6)
        bw = float(rng.uniform(5.0, 22.0))
        gap = float(rng.uniform(5.0, 20.0))
        step = bw + gap
        tot_h = (n_bars - 1) * step + bw
        if tot_h > 195.0:
            scale_f = 195.0 / tot_h
            bw *= scale_f
            gap *= scale_f
            step = bw + gap
        parts = []
        y_start = -0.5 * (n_bars - 1) * step
        base_len = float(rng.uniform(120.0, 210.0))
        for i in range(n_bars):
            li = min(224.0, max(70.0, base_len + rng.uniform(-18.0, 18.0)))
            parts.append(_rotated_bar(0.0, y_start + i * step, li, bw, 0.0, round_cap=round_cap))
        g = unary_union(parts)
        return shp_translate(shp_rotate(g, ang, origin=(0.0, 0.0), use_radians=False), xoff=cx, yoff=cy)

    if variant == 'junction_cross':
        sub = rng.choice(['L_shape', 'T_shape', 'X_cross', 'Z_step'])
        sw = float(rng.uniform(8.0, 24.0))
        l1 = float(rng.uniform(90.0, 185.0))
        l2 = float(rng.uniform(80.0, 170.0))
        if sub == 'L_shape':
            parts = [box(-l1 * 0.5, -l2 * 0.5, l1 * 0.5, -l2 * 0.5 + sw), box(-l1 * 0.5, -l2 * 0.5, -l1 * 0.5 + sw, l2 * 0.5)]
        elif sub == 'T_shape':
            parts = [box(-l1 * 0.5, -l2 * 0.5, l1 * 0.5, -l2 * 0.5 + sw), box(-sw * 0.5, -l2 * 0.5, sw * 0.5, l2 * 0.5)]
        elif sub == 'X_cross':
            parts = [box(-l1 * 0.5, -sw * 0.5, l1 * 0.5, sw * 0.5), shp_rotate(box(-l2 * 0.5, -sw * 0.5, l2 * 0.5, sw * 0.5), float(rng.uniform(35.0, 90.0)), origin=(0.0, 0.0))]
        else:  # Z_step
            parts = [
                box(-l1 * 0.5, -l2 * 0.5, l1 * 0.15, -l2 * 0.5 + sw),
                box(-l1 * 0.15, l2 * 0.5 - sw, l1 * 0.5, l2 * 0.5),
                Polygon([(-l1 * 0.15, -l2 * 0.5), (l1 * 0.15, -l2 * 0.5), (l1 * 0.15, l2 * 0.5), (-l1 * 0.15 + sw, l2 * 0.5)]).buffer(0),
            ]
        g = unary_union(parts)
        return shp_translate(shp_rotate(g, ang, origin=(0.0, 0.0), use_radians=False), xoff=cx, yoff=cy)

    # stair_ladder: H-frame / ladder with straight slanted sides and inner rungs
    sw = float(rng.uniform(7.0, 16.0))
    w = float(rng.uniform(80.0, 150.0))
    h = float(rng.uniform(130.0, 200.0))
    parts = [box(-w * 0.5, -h * 0.5, -w * 0.5 + sw, h * 0.5), box(w * 0.5 - sw, -h * 0.5, w * 0.5, h * 0.5)]
    n_rungs = rng.randint(1, 3)
    for ry in np.linspace(-h * 0.30, h * 0.30, n_rungs):
        parts.append(box(-w * 0.5, ry - sw * 0.5, w * 0.5, ry + sw * 0.5))
    g = unary_union(parts)
    return shp_translate(shp_rotate(g, ang, origin=(0.0, 0.0), use_radians=False), xoff=cx, yoff=cy)


def _sample_rects_frames(rng, size=256):
    cx, cy = size * 0.5 + rng.uniform(-10.0, 10.0), size * 0.5 + rng.uniform(-10.0, 10.0)
    variant = rng.choices(['solid_rect', 'hollow_frame', 'trapezoid_bin', 'pill_frame'], weights=[0.22, 0.30, 0.28, 0.20], k=1)[0]
    ang = 0.0 if rng.random() < 0.45 else _pick_angle_deg(rng)

    if variant == 'solid_rect':
        w = float(rng.uniform(45.0, 195.0))
        h = float(rng.uniform(45.0, 195.0))
        r = 0.0 if rng.random() < 0.5 else float(rng.uniform(4.0, 28.0))
        g = _rounded_rect(-w * 0.5, -h * 0.5, w * 0.5, h * 0.5, r)
        return shp_translate(shp_rotate(g, ang, origin=(0.0, 0.0), use_radians=False), xoff=cx, yoff=cy)

    if variant == 'hollow_frame':
        w = float(rng.uniform(90.0, 210.0))
        h = float(rng.uniform(75.0, 205.0))
        sw = float(rng.uniform(6.0, 22.0))
        r_out = 0.0 if rng.random() < 0.45 else float(rng.uniform(6.0, 30.0))
        r_in = max(0.0, r_out - sw) if r_out > 0.0 else 0.0
        outer = _rounded_rect(-w * 0.5, -h * 0.5, w * 0.5, h * 0.5, r_out)
        inner = _rounded_rect(-w * 0.5 + sw, -h * 0.5 + sw, w * 0.5 - sw, h * 0.5 - sw, r_in)
        g = outer.difference(inner).buffer(0)
        return shp_translate(shp_rotate(g, ang, origin=(0.0, 0.0), use_radians=False), xoff=cx, yoff=cy)

    if variant == 'trapezoid_bin':
        # Trapezoid / funnel with shallow 2..16 deg slanted sides (solid or hollow frame, optional rounded bottom)
        top_hw = float(rng.uniform(55.0, 96.0))
        slope_deg = float(rng.uniform(2.5, 16.0))
        h = float(rng.uniform(110.0, 196.0))
        dx = h * math.tan(math.radians(slope_deg))
        bot_hw = max(24.0, top_hw - dx)
        verts = [(-top_hw, -h * 0.5), (top_hw, -h * 0.5), (bot_hw, h * 0.5), (-bot_hw, h * 0.5)]
        r_bot = 0.0 if rng.random() < 0.45 else float(rng.uniform(6.0, 22.0))
        poly, _ = build_filleted_polygon(verts, [0.0, 0.0, r_bot, r_bot])
        if poly is None or poly.is_empty:
            poly = Polygon(verts).buffer(0)
        if rng.random() < 0.72:
            sw = float(rng.uniform(7.0, 18.0))
            in_poly = poly.buffer(-sw, join_style=2, resolution=16)
            if in_poly is not None and not in_poly.is_empty and in_poly.area > 60.0:
                if rng.random() < 0.5:
                    # Open top U-bin frame (exact Info-Tri bin side & bottom shape)
                    cut_box = box(-top_hw - 10.0, -h * 0.5 - 10.0, top_hw + 10.0, -h * 0.5 + sw + 2.0)
                    poly = poly.difference(in_poly).difference(cut_box).buffer(0)
                else:
                    poly = poly.difference(in_poly).buffer(0)
        small_tilt = 0.0 if rng.random() < 0.7 else float(rng.uniform(-12.0, 12.0))
        return shp_translate(shp_rotate(poly, small_tilt, origin=(0.0, 0.0), use_radians=False), xoff=cx, yoff=cy)

    # pill_frame: horizontal or tilted stadium/capsule outline
    w = float(rng.uniform(110.0, 210.0))
    h = float(rng.uniform(44.0, 96.0))
    sw = float(rng.uniform(6.0, min(18.0, h * 0.34)))
    outer = _rounded_rect(-w * 0.5, -h * 0.5, w * 0.5, h * 0.5, h * 0.49)
    inner = _rounded_rect(-w * 0.5 + sw, -h * 0.5 + sw, w * 0.5 - sw, h * 0.5 - sw, max(1.0, h * 0.49 - sw))
    g = outer.difference(inner).buffer(0)
    return shp_translate(shp_rotate(g, ang, origin=(0.0, 0.0), use_radians=False), xoff=cx, yoff=cy)


def _sample_circles_ellipses(rng, size=256):
    cx, cy = size * 0.5 + rng.uniform(-10.0, 10.0), size * 0.5 + rng.uniform(-10.0, 10.0)
    variant = rng.choices(['circle_or_ring', 'ellipse_or_oval', 'open_arc', 'concentric_rings'], weights=[0.28, 0.36, 0.24, 0.12], k=1)[0]

    if variant == 'circle_or_ring':
        r_out = float(rng.uniform(35.0, 104.0))
        outer = _ellipse_geom(cx, cy, r_out, r_out, 0.0, res=64)
        if rng.random() < 0.65:
            sw = float(rng.uniform(5.0, min(32.0, r_out * 0.55)))
            inner = _ellipse_geom(cx, cy, max(4.0, r_out - sw), max(4.0, r_out - sw), 0.0, res=64)
            return outer.difference(inner).buffer(0)
        return outer

    if variant == 'ellipse_or_oval':
        rx = float(rng.uniform(46.0, 106.0))
        ry = float(rng.uniform(22.0, rx * 0.92))
        theta = 0.0 if rng.random() < 0.45 else float(rng.uniform(-75.0, 75.0))
        outer = _ellipse_geom(cx, cy, rx, ry, theta, res=72)
        if rng.random() < 0.68:
            sw = float(rng.uniform(5.0, min(22.0, ry * 0.5)))
            inner = _ellipse_geom(cx, cy, max(6.0, rx - sw), max(4.0, ry - sw), theta, res=72)
            return outer.difference(inner).buffer(0)
        return outer

    if variant == 'open_arc':
        r_mid = float(rng.uniform(45.0, 92.0))
        sw = float(rng.uniform(8.0, 24.0))
        a0 = float(rng.uniform(0.0, 360.0))
        span = float(rng.uniform(90.0, 295.0))
        thetas = np.radians(np.linspace(a0, a0 + span, 64))
        pts = [(cx + r_mid * math.cos(t), cy + r_mid * math.sin(t)) for t in thetas]
        cap = 1 if rng.random() < 0.35 else 2  # round vs flat cap
        return LineString(pts).buffer(sw * 0.5, cap_style=cap, resolution=24).buffer(0)

    # concentric_rings
    r1 = float(rng.uniform(76.0, 104.0))
    sw = float(rng.uniform(5.0, 14.0))
    gap = float(rng.uniform(7.0, 16.0))
    r2 = r1 - sw - gap
    ring1 = _ellipse_geom(cx, cy, r1, r1, 0.0, res=64).difference(_ellipse_geom(cx, cy, r1 - sw, r1 - sw, 0.0, res=64))
    parts = [ring1]
    if r2 > 14.0:
        ring2 = _ellipse_geom(cx, cy, r2, r2, 0.0, res=56).difference(_ellipse_geom(cx, cy, max(4.0, r2 - sw), max(4.0, r2 - sw), 0.0, res=56))
        parts.append(ring2)
    return unary_union(parts).buffer(0)


def _sample_polygons_arrows(rng, size=256):
    cx, cy = size * 0.5 + rng.uniform(-10.0, 10.0), size * 0.5 + rng.uniform(-10.0, 10.0)
    variant = rng.choices(['acute_tri', 'reg_poly_star', 'chevron_arrow', 'curved_arrow'], weights=[0.26, 0.24, 0.26, 0.24], k=1)[0]

    if variant == 'acute_tri':
        h = float(rng.uniform(110.0, 200.0))
        base_hw = float(rng.uniform(22.0, min(90.0, h * 0.55)))  # sharp tip ~ 18..55 deg
        pts = [(0.0, -h * 0.5), (base_hw, h * 0.5), (-base_hw, h * 0.5)]
        poly = Polygon(pts).buffer(0)
        if rng.random() < 0.45:
            sw = float(rng.uniform(7.0, min(16.0, base_hw * 0.45)))
            inner = poly.buffer(-sw, join_style=2)
            if inner is not None and not inner.is_empty and inner.area > 40.0:
                poly = poly.difference(inner).buffer(0)
        ang = float(rng.uniform(0.0, 360.0))
        return shp_translate(shp_rotate(poly, ang, origin=(0.0, 0.0), use_radians=False), xoff=cx, yoff=cy)

    if variant == 'reg_poly_star':
        ang = float(rng.uniform(0.0, 360.0))
        if rng.random() < 0.55:
            n_sides = rng.choice([4, 5, 6, 8])
            r = float(rng.uniform(55.0, 102.0))
            pts = [(r * math.cos(2 * math.pi * k / n_sides), r * math.sin(2 * math.pi * k / n_sides)) for k in range(n_sides)]
        else:
            n_pts = rng.choice([4, 5, 6])
            r_out = float(rng.uniform(68.0, 104.0))
            r_in = r_out * float(rng.uniform(0.32, 0.55))
            pts = []
            for k in range(2 * n_pts):
                r = r_out if k % 2 == 0 else r_in
                th = math.pi * k / n_pts
                pts.append((r * math.cos(th), r * math.sin(th)))
        poly = Polygon(pts).buffer(0)
        if rng.random() < 0.40:
            sw = float(rng.uniform(7.0, 16.0))
            inner = poly.buffer(-sw, join_style=2)
            if inner is not None and not inner.is_empty and inner.area > 60.0:
                poly = poly.difference(inner).buffer(0)
        return shp_translate(shp_rotate(poly, ang, origin=(0.0, 0.0), use_radians=False), xoff=cx, yoff=cy)

    if variant == 'chevron_arrow':
        ang = float(rng.uniform(-90.0, 90.0))
        ln = float(rng.uniform(110.0, 195.0))
        shaft_hw = float(rng.uniform(8.0, 20.0))
        head_w = shaft_hw * float(rng.uniform(2.1, 3.2))
        head_l = float(rng.uniform(36.0, 68.0))
        x_tip = ln * 0.5
        x_head = x_tip - head_l
        x_tail = -ln * 0.5
        if rng.random() < 0.65:
            pts = [
                (x_tail, -shaft_hw), (x_head, -shaft_hw), (x_head, -head_w),
                (x_tip, 0.0),
                (x_head, head_w), (x_head, shaft_hw), (x_tail, shaft_hw),
            ]
            poly = Polygon(pts).buffer(0)
        else:  # sharp double chevron
            th = float(rng.uniform(14.0, 24.0))
            p1 = Polygon([(-50, -70), (20, 0), (-50, 70), (-50 + th, 70), (20 + th, 0), (-50 + th, -70)]).buffer(0)
            p2 = shp_translate(p1, xoff=float(rng.uniform(30.0, 44.0)))
            poly = unary_union([p1, p2])
        return shp_translate(shp_rotate(poly, ang, origin=(0.0, 0.0), use_radians=False), xoff=cx, yoff=cy)

    # curved_arrow: Triman / recycle circular arc + razor sharp arrowhead
    r_mid = float(rng.uniform(52.0, 82.0))
    sw = float(rng.uniform(10.0, 22.0))
    a0 = float(rng.uniform(0.0, 360.0))
    span = float(rng.uniform(115.0, 255.0)) * rng.choice([-1.0, 1.0])
    a_end = a0 + span
    thetas = np.radians(np.linspace(a0, a_end, 56))
    pts = [(r_mid * math.cos(t), r_mid * math.sin(t)) for t in thetas]
    shaft = LineString(pts).buffer(sw * 0.5, cap_style=2, resolution=24)
    th_e = math.radians(a_end)
    tang = np.array([-math.sin(th_e), math.cos(th_e)]) * (1.0 if span > 0 else -1.0)
    nrm = np.array([-tang[1], tang[0]])
    p_base = np.array([r_mid * math.cos(th_e), r_mid * math.sin(th_e)])
    hw_h = sw * float(rng.uniform(1.05, 1.65))
    hl_h = sw * float(rng.uniform(1.4, 2.2))
    head = Polygon([p_base + nrm * hw_h, p_base + tang * hl_h, p_base - nrm * hw_h]).buffer(0)
    g = unary_union([shaft, head]).buffer(0)
    return shp_translate(g, xoff=cx, yoff=cy)


def _sample_icons_compound(rng, size=256):
    cx, cy = size * 0.5 + rng.uniform(-8.0, 8.0), size * 0.5 + rng.uniform(-8.0, 8.0)
    variant = rng.choices(['carton_wire', 'bin_silhouette', 'shield_badge', 'check_in_circle'], weights=[0.28, 0.30, 0.22, 0.20], k=1)[0]

    if variant == 'carton_wire':
        # Wireframe geometric flaps / isometric lines with razor-sharp junctions
        w = float(rng.uniform(95.0, 165.0))
        h = float(rng.uniform(80.0, 150.0))
        sw = float(rng.uniform(5.0, 11.0))
        top_y, mid_y, bot_y = -h * 0.42, -h * 0.08, h * 0.45
        p_t, p_m, p_b = (0.0, top_y), (0.0, mid_y), (0.0, bot_y)
        p_l, p_r = (-w * 0.46, mid_y - h * 0.14), (w * 0.46, mid_y - h * 0.14)
        p_bl, p_br = (-w * 0.38, bot_y - h * 0.16), (w * 0.38, bot_y - h * 0.16)
        segs = [
            LineString([p_m, p_b]),
            LineString([p_m, p_l]),
            LineString([p_m, p_r]),
            LineString([p_l, p_bl]),
            LineString([p_r, p_br]),
            LineString([p_bl, p_b]),
            LineString([p_br, p_b]),
            LineString([p_l, (-w * 0.26, top_y - 10.0)]),
            LineString([(-w * 0.26, top_y - 10.0), p_m]),
            LineString([p_r, (w * 0.26, top_y - 10.0)]),
            LineString([(w * 0.26, top_y - 10.0), p_m]),
        ]
        g = unary_union([s.buffer(sw * 0.5, cap_style=2, join_style=2) for s in segs]).buffer(0)
        return shp_translate(g, xoff=cx, yoff=cy)

    if variant == 'bin_silhouette':
        # Packaging trash-bin outline: trapezoid frame + wheels + curved lid + center recycle arc
        sw = float(rng.uniform(7.5, 12.5))
        top_hw = float(rng.uniform(52.0, 74.0))
        h = float(rng.uniform(125.0, 165.0))
        slope = float(rng.uniform(3.5, 9.5))
        bot_hw = top_hw - h * math.tan(math.radians(slope))
        outer = Polygon([(-top_hw, -h * 0.42), (top_hw, -h * 0.42), (bot_hw, h * 0.46), (-bot_hw, h * 0.46)]).buffer(0)
        in_p = outer.buffer(-sw, join_style=2, resolution=12)
        body = outer.difference(in_p).difference(box(-top_hw - 10, -h * 0.42 - 10, top_hw + 10, -h * 0.42 + sw)).buffer(0)
        # Wheels at lower left & right
        w_l = _rounded_rect(-bot_hw - sw * 0.65, h * 0.22, -bot_hw + sw * 0.75, h * 0.52, sw * 0.68)
        w_r = _rounded_rect(bot_hw - sw * 0.75, h * 0.22, bot_hw + sw * 0.65, h * 0.52, sw * 0.68)
        # Lid bar across top
        lid_w = top_hw * 1.15
        lid = _rounded_rect(-lid_w, -h * 0.56, lid_w, -h * 0.44, sw * 0.5)
        g = unary_union([body, w_l, w_r, lid]).buffer(0)
        return shp_translate(g, xoff=cx, yoff=cy)

    if variant == 'shield_badge':
        w = float(rng.uniform(95.0, 165.0))
        h = float(rng.uniform(115.0, 185.0))
        pts = [(-w * 0.5, -h * 0.48), (w * 0.5, -h * 0.48), (w * 0.45, h * 0.05), (0.0, h * 0.5), (-w * 0.45, h * 0.05)]
        poly = Polygon(pts).buffer(0)
        if rng.random() < 0.65:
            sw = float(rng.uniform(8.0, 18.0))
            inner = poly.buffer(-sw, join_style=2)
            if inner is not None and not inner.is_empty:
                poly = poly.difference(inner).buffer(0)
        return shp_translate(poly, xoff=cx, yoff=cy)

    # check_in_circle: thick circular frame + crisp bent checkmark
    r = float(rng.uniform(68.0, 102.0))
    sw = float(rng.uniform(9.0, 16.0))
    ring = _ellipse_geom(0.0, 0.0, r, r, 0.0, res=64).difference(_ellipse_geom(0.0, 0.0, r - sw, r - sw, 0.0, res=64))
    chk = LineString([(-r * 0.45, r * 0.02), (-r * 0.12, r * 0.36), (r * 0.48, -r * 0.32)]).buffer(sw * 0.55, cap_style=2, join_style=2)
    g = unary_union([ring, chk]).buffer(0)
    return shp_translate(g, xoff=cx, yoff=cy)


_CATEGORY_BUILDERS = {
    'geo_lines_angles': _sample_lines_angles,
    'geo_rects_frames': _sample_rects_frames,
    'geo_circles_ellipses': _sample_circles_ellipses,
    'geo_polygons_arrows': _sample_polygons_arrows,
    'geo_icons_compound': _sample_icons_compound,
}


def sample_geoprim_sample(category, rng, size=256):
    """Build pure geometric sample clipped cleanly inside [6, size-6], optionally inverted to white-on-black knockout."""
    fg = _CATEGORY_BUILDERS[category](rng, size=size)
    if fg is None or fg.is_empty:
        return None, None, False
    safe = box(6.0, 6.0, float(size - 6), float(size - 6))
    fg = fg.intersection(safe).buffer(0)
    if fg.is_empty or fg.area < 40.0:
        return None, None, False

    is_knockout = rng.random() < 0.55
    if is_knockout:
        x0, y0, x1, y1 = fg.bounds
        bg_style = rng.choices(['full_slab', 'padded_round', 'padded_sharp', 'padded_oval'], weights=[0.42, 0.28, 0.18, 0.12], k=1)[0]
        if bg_style == 'full_slab':
            bg = box(0.0, 0.0, float(size), float(size))
        elif bg_style == 'padded_oval':
            b_cx, b_cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            rx = min(size * 0.48, 0.5 * (x1 - x0) + float(rng.uniform(18.0, 36.0)))
            ry = min(size * 0.48, 0.5 * (y1 - y0) + float(rng.uniform(18.0, 36.0)))
            bg = _ellipse_geom(b_cx, b_cy, rx, ry, 0.0, res=56)
        else:
            pad = float(rng.uniform(12.0, 32.0))
            bx0, by0 = max(2.0, x0 - pad), max(2.0, y0 - pad)
            bx1, by1 = min(size - 2.0, x1 + pad), min(size - 2.0, y1 + pad)
            r = float(rng.uniform(8.0, 24.0)) if bg_style == 'padded_round' else 0.0
            bg = _rounded_rect(bx0, by0, bx1, by1, r)
        geom = bg.difference(fg).buffer(0)
    else:
        geom = fg

    if geom.is_empty:
        return None, None, is_knockout
    cmds = _geom_to_svg_cmd(geom)
    if not cmds:
        return None, None, is_knockout
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">\n'
        f'<rect width="{size}" height="{size}" fill="white"/>\n'
        f'<path fill="black" fill-rule="evenodd" d="{cmds}"/>\n</svg>\n'
    )
    return geom, svg, is_knockout
