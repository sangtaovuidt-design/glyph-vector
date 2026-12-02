"""Synthetic technical packaging primitives: thin rings, parallel bars, raindrops, arrows, and micro gaps."""
import math
import random
import numpy as np
from shapely.geometry import Point as ShpPoint, Polygon, box
from shapely.ops import unary_union

from micro_fillet_primitives import _geom_to_svg_cmd, _rotate_translate, build_filleted_polygon


def _ring_poly(cx, cy, r_outer, r_inner):
    outer = ShpPoint(cx, cy).buffer(r_outer, resolution=32)
    inner = ShpPoint(cx, cy).buffer(r_inner, resolution=32)
    g = outer.difference(inner)
    return g if not g.is_empty else None


def _sample_barcode_group(rng, size=256):
    geoms = []
    n_bars = rng.randint(10, 18)
    total_w = float(rng.uniform(140.0, 210.0))
    x_cur = (size - total_w) / 2.0 + rng.uniform(-8.0, 8.0)
    y0 = float(rng.uniform(28.0, 56.0))
    bar_h = float(rng.uniform(110.0, 170.0))
    step = total_w / n_bars
    for idx in range(n_bars):
        bw = step * float(rng.uniform(0.28, 0.65))
        bw = max(3.2, min(step - 2.6, bw))
        if idx in (0, 1, n_bars - 2, n_bars - 1):
            # Guard bars extend slightly lower like EAN-13
            h = bar_h + float(rng.uniform(10.0, 18.0))
        else:
            h = bar_h
        geoms.append(box(x_cur, y0, x_cur + bw, y0 + h))
        x_cur += step
    return unary_union(geoms)


def _sample_umbrella_and_rain(rng, size=256):
    geoms = []
    cx = size * 0.5 + rng.uniform(-12.0, 12.0)
    cy = size * 0.52 + rng.uniform(-8.0, 8.0)
    R = float(rng.uniform(52.0, 74.0))
    # Canopy dome (upper semicircle)
    n_arc = 36
    pts = [(cx + R * math.cos(th), cy - R * 0.72 * math.sin(th)) for th in np.linspace(0.0, math.pi, n_arc)]
    # Scalloped bottom edge with 3 arches
    xs_bot = np.linspace(cx - R, cx + R, 37)
    for x in xs_bot:
        u = ((x - (cx - R)) / (2.0 * R)) * 3.0
        local = abs((u % 1.0) - 0.5) * 2.0
        y_scallop = cy - 6.0 * (1.0 - local * local)
        pts.append((float(x), float(y_scallop)))
    canopy = Polygon(pts).buffer(0)
    if not canopy.is_empty:
        geoms.append(canopy)
    # Thin stem + hook handle
    stem_w = float(rng.uniform(4.2, 6.8))
    geoms.append(box(cx - stem_w / 2.0, cy - 6.0, cx + stem_w / 2.0, cy + R * 0.75))
    hook_r = float(rng.uniform(11.0, 16.0))
    hook = _ring_poly(cx + hook_r, cy + R * 0.75, hook_r + stem_w * 0.5, hook_r - stem_w * 0.5)
    if hook is not None:
        hook_clip = hook.intersection(box(cx - 2.0, cy + R * 0.75, cx + 2.5 * hook_r, cy + R * 0.75 + 2.0 * hook_r))
        if not hook_clip.is_empty:
            geoms.append(hook_clip)
    # Raindrops above canopy (thin sharp-tailed drops!)
    for k in range(rng.randint(5, 8)):
        rx = cx + rng.uniform(-R * 0.85, R * 0.85)
        ry = cy - R * 0.92 - rng.uniform(8.0, 42.0)
        drop_l = float(rng.uniform(10.0, 16.0))
        bulb_r = float(rng.uniform(2.8, 4.4))
        ang = float(rng.uniform(0.25, 0.55))
        d_pts = [(bulb_r * math.cos(th), bulb_r * math.sin(th) + drop_l * 0.25) for th in np.linspace(-0.3 * math.pi, 1.3 * math.pi, 18)]
        d_pts.append((0.0, -drop_l * 0.6))
        drop = Polygon(_rotate_translate(d_pts, ang, rx, ry)).buffer(0)
        if not drop.is_empty:
            geoms.append(drop)
    return unary_union(geoms)


def _sample_thin_ring_fork_icon(rng, size=256):
    geoms = []
    cx = size * 0.5 + rng.uniform(-10.0, 10.0)
    cy = size * 0.5 + rng.uniform(-10.0, 10.0)
    r_out = float(rng.uniform(76.0, 96.0))
    thick = float(rng.uniform(4.2, 7.2))
    ring = _ring_poly(cx, cy, r_out, r_out - thick)
    if ring is not None:
        geoms.append(ring)
    # Parallel thin prongs + stem on right (fork) and cup/bowl outline on left
    fx = cx + r_out * 0.30
    prong_w = float(rng.uniform(3.4, 5.2))
    gap = float(rng.uniform(3.8, 6.2))
    prong_top = cy - r_out * 0.52
    prong_mid = cy - r_out * 0.08
    for p_idx in (-1, 0, 1):
        px = fx + p_idx * (prong_w + gap)
        geoms.append(box(px - prong_w / 2.0, prong_top, px + prong_w / 2.0, prong_mid))
    geoms.append(box(fx - (prong_w + gap) - prong_w / 2.0, prong_mid - prong_w, fx + (prong_w + gap) + prong_w / 2.0, prong_mid))
    geoms.append(box(fx - prong_w * 0.65, prong_mid, fx + prong_w * 0.65, cy + r_out * 0.55))

    # Cup outline on left
    gx = cx - r_out * 0.30
    cup_w = float(rng.uniform(24.0, 34.0))
    cup_top = cy - r_out * 0.48
    cup_bot = cy + r_out * 0.06
    cup_outer = box(gx - cup_w, cup_top, gx + cup_w, cup_bot)
    cup_inner = box(gx - cup_w + thick, cup_top + thick, gx + cup_w - thick, cup_bot - thick)
    geoms.append(cup_outer.difference(cup_inner))
    geoms.append(box(gx - thick * 0.6, cup_bot, gx + thick * 0.6, cy + r_out * 0.50))
    geoms.append(box(gx - cup_w * 0.65, cy + r_out * 0.50, gx + cup_w * 0.65, cy + r_out * 0.50 + thick))
    return unary_union(geoms)


def _sample_recycle_triangle(rng, size=256):
    cx = size * 0.5 + rng.uniform(-10.0, 10.0)
    cy = size * 0.52 + rng.uniform(-10.0, 10.0)
    R = float(rng.uniform(68.0, 88.0))
    w = float(rng.uniform(8.0, 13.0))
    geoms = []
    # 3 bent rounded-corner chevron arms separated by clean small gaps
    for k in range(3):
        ang = math.radians(-90 + 120 * k)
        pts = [
            (-R * 0.48, R * 0.55),
            (-R * 0.14, R * 0.55),
            (R * 0.16, R * 0.55),
            (R * 0.28, R * 0.40),
            (R * 0.28, R * 0.34),
            (-R * 0.38, R * 0.34),
        ]
        poly = build_filleted_polygon(_rotate_translate(pts, ang, cx, cy), [4.0, 0.0, 8.0, 8.0, 0.0, 5.0])
        if poly is not None:
            geoms.append(poly)
        # Small arrow head near gap
        tri_pts = [(R * 0.08, R * 0.24), (R * 0.28, R * 0.45), (R * 0.08, R * 0.66)]
        arrow = Polygon(_rotate_translate(tri_pts, ang, cx, cy)).buffer(0)
        if not arrow.is_empty:
            geoms.append(arrow)
    # Small inner circle/box pair mimicking digits inside triangle
    inner = _ring_poly(cx, cy + 4.0, float(rng.uniform(12.0, 18.0)), float(rng.uniform(6.0, 10.0)))
    if inner is not None:
        geoms.append(inner)
    return unary_union(geoms)


def _sample_thin_frames_and_dots(rng, size=256):
    geoms = []
    cx = size * 0.5 + rng.uniform(-14.0, 14.0)
    cy = size * 0.5 + rng.uniform(-14.0, 14.0)
    w = float(rng.uniform(110.0, 170.0))
    h = float(rng.uniform(80.0, 140.0))
    stroke = float(rng.uniform(3.8, 7.0))
    gap = float(rng.uniform(5.0, 10.0))
    r_corner = float(rng.choice([0.0, 6.0, 14.0]))

    def rounded_rect(hw, hh, r):
        b = box(cx - hw, cy - hh, cx + hw, cy + hh)
        return b.buffer(-r).buffer(r) if r > 0 else b

    outer = rounded_rect(w / 2.0, h / 2.0, r_corner)
    inner = rounded_rect(w / 2.0 - stroke, h / 2.0 - stroke, max(0.0, r_corner - stroke))
    geoms.append(outer.difference(inner))

    outer2 = rounded_rect(w / 2.0 - stroke - gap, h / 2.0 - stroke - gap, max(0.0, r_corner - stroke - gap))
    inner2 = rounded_rect(w / 2.0 - 2 * stroke - gap, h / 2.0 - 2 * stroke - gap, 0.0)
    if outer2.area > inner2.area + 10.0:
        geoms.append(outer2.difference(inner2))

    # Small interior circles / sharp triangles inside inner box
    for dx in (-w * 0.16, 0.0, w * 0.16):
        c = ShpPoint(cx + dx, cy).buffer(float(rng.uniform(5.0, 9.0)), resolution=24)
        geoms.append(c)
    return unary_union(geoms)


def sample_technical_primitive(kind, rng, size=256):
    """Build (shapely_geom, svg_str) for packaging technical graphics & thin strokes."""
    builders = {
        'barcode_bars': _sample_barcode_group,
        'raindrop_umbrella': _sample_umbrella_and_rain,
        'thin_ring_fork_icon': _sample_thin_ring_fork_icon,
        'recycle_triangle': _sample_recycle_triangle,
        'thin_frames_dots': _sample_thin_frames_and_dots,
    }
    geom = builders[kind](rng, size=size)
    if geom is None or geom.is_empty:
        return None, None
    cmds = _geom_to_svg_cmd(geom)
    if not cmds:
        return None, None
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">\n'
        f'<rect width="{size}" height="{size}" fill="white"/>\n'
        f'<path fill="black" fill-rule="evenodd" d="{cmds}"/>\n</svg>\n'
    )
    return geom, svg
