"""Synthetic V12 primitives pairing dead-straight edges, crisp sharp corners, and smooth curves."""
import math
import random
import numpy as np
from shapely.geometry import Point as ShpPoint, Polygon, box
from shapely.ops import unary_union

from micro_fillet_primitives import _geom_to_svg_cmd, _rotate_translate, build_filleted_polygon


def _sample_multi_width_barcode(rng, size=256):
    """Long parallel straight rectangles at varied widths & thin gaps with slight optional global skew."""
    geoms = []
    n_bars = rng.randint(6, 14)
    total_w = float(rng.uniform(150.0, 224.0))
    x_cur = (size - total_w) / 2.0 + rng.uniform(-6.0, 6.0)
    y0 = float(rng.uniform(12.0, 28.0))
    y1 = size - float(rng.uniform(12.0, 28.0))
    step = total_w / n_bars
    for idx in range(n_bars):
        bw = max(3.5, min(step - 2.8, step * float(rng.uniform(0.26, 0.72))))
        extra = 12.0 if idx in (0, 1, n_bars - 1) and y1 + 12.0 < size - 4 else 0.0
        geoms.append(box(x_cur, y0, x_cur + bw, y1 + extra))
        x_cur += step
    return unary_union(geoms)


def _sample_straight_plus_arc_glyph(rng, size=256):
    """D / P / U / R / frame-like hybrid: exact straight stems joined smoothly or sharply to circular arcs."""
    cx, cy = size * 0.5 + rng.uniform(-10, 10), size * 0.5 + rng.uniform(-10, 10)
    h = float(rng.uniform(120.0, 185.0))
    w = float(rng.uniform(85.0, 145.0))
    stroke = float(rng.uniform(12.0, 28.0))

    kind = rng.choice(['D_shape', 'U_shape', 'stem_serpent', 'chamfer_box'])
    if kind == 'D_shape':
        # Straight vertical bar + right semicircle outer - inner D-hole
        x0 = cx - w * 0.48
        y0, y1 = cy - h * 0.5, cy + h * 0.5
        r_out = h * 0.5
        arc_cx = x0 + max(18.0, w * 0.35)
        outer_arc = ShpPoint(arc_cx, cy).buffer(r_out, resolution=48).intersection(
            box(arc_cx, y0 - 2.0, arc_cx + r_out + 2.0, y1 + 2.0)
        )
        outer_stem = box(x0, y0, arc_cx + 1.0, y1)
        outer = unary_union([outer_stem, outer_arc])
        r_in = max(8.0, r_out - stroke)
        in_x0 = x0 + stroke
        inner_arc = ShpPoint(arc_cx, cy).buffer(r_in, resolution=48).intersection(
            box(arc_cx, cy - r_in - 2.0, arc_cx + r_in + 2.0, cy + r_in + 2.0)
        )
        if arc_cx > in_x0 + 2.0:
            inner = unary_union([box(in_x0, cy - r_in, arc_cx + 1.0, cy + r_in), inner_arc])
        else:
            inner = inner_arc
        return outer.difference(inner)
    elif kind == 'U_shape':
        x0, x1 = cx - w * 0.45, cx + w * 0.45
        y_top = cy - h * 0.48
        r_out = w * 0.45
        y_arc = y_top + max(30.0, h - r_out)
        outer = unary_union([
            box(x0, y_top, x1, y_arc + 1.0),
            ShpPoint(cx, y_arc).buffer(r_out, resolution=48),
        ])
        r_in = max(8.0, r_out - stroke)
        inner = unary_union([
            box(x0 + stroke, y_top - 4.0, x1 - stroke, y_arc + 1.0),
            ShpPoint(cx, y_arc).buffer(r_in, resolution=48),
        ])
        return outer.difference(inner)
    elif kind == 'stem_serpent':
        # Straight diagonal + horizontal + vertical bars (K/E/H/Z-like sharp corners)
        ang = float(rng.uniform(-0.22, 0.22))
        hw, hh = w * 0.48, h * 0.48
        bar_top = box(-hw, -hh, hw, -hh + stroke)
        bar_bot = box(-hw, hh - stroke, hw, hh)
        bar_mid = box(-hw, -stroke * 0.5, hw * 0.65, stroke * 0.5)
        stem = box(-hw, -hh, -hw + stroke, hh)
        g = unary_union([bar_top, bar_bot, bar_mid, stem])
        pts_list = list(g.geoms) if hasattr(g, 'geoms') else [g]
        rot = []
        for p in pts_list:
            ext = _rotate_translate(list(p.exterior.coords), ang, cx, cy)
            holes = [_rotate_translate(list(ir.coords), ang, cx, cy) for ir in p.interiors]
            rot.append(Polygon(ext, holes).buffer(0))
        return unary_union(rot)
    else:
        # Chamfered/mixed rectangle: 2 sharp 90 corners + 2 smooth round corners
        hw, hh = w * 0.48, h * 0.48
        pts = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        radii = [0.0, float(rng.uniform(16.0, 34.0)), 0.0, float(rng.uniform(16.0, 34.0))]
        poly = build_filleted_polygon(_rotate_translate(pts, float(rng.uniform(-0.25, 0.25)), cx, cy), radii)
        if poly is None:
            return None
        inner_r = max(8.0, min(hw, hh) - stroke * 1.4)
        hole = ShpPoint(cx, cy).buffer(inner_r, resolution=36)
        return poly.difference(hole)


def _sample_angled_polygon_bars(rng, size=256):
    """Acute + right-angle straight polygons (E/A/C/M/N/X-like straight edges at 0, 90, 30-75 deg)."""
    cx, cy = size * 0.5, size * 0.5
    ang = float(rng.uniform(-0.45, 0.45))
    hw = float(rng.uniform(55.0, 88.0))
    hh = float(rng.uniform(62.0, 92.0))
    st = float(rng.uniform(10.0, 22.0))
    # M / A / V-like angled straight polygon
    pts = [
        (-hw, hh),
        (-hw + st, hh),
        (-hw + st, -hh + st * 1.6),
        (0.0, hh * 0.35),
        (hw - st, -hh + st * 1.6),
        (hw - st, hh),
        (hw, hh),
        (hw, -hh),
        (hw - st * 1.15, -hh),
        (0.0, hh * 0.35 - st * 1.45),
        (-hw + st * 1.15, -hh),
        (-hw, -hh),
    ]
    p = Polygon(_rotate_translate(pts, ang, cx, cy)).buffer(0)
    return p if not p.is_empty else None


def sample_v12_straight_primitive(kind, rng, size=256):
    builders = {
        'multi_width_barcode': _sample_multi_width_barcode,
        'straight_plus_arc': _sample_straight_plus_arc_glyph,
        'angled_polygon_bars': _sample_angled_polygon_bars,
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
