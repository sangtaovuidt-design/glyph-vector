"""Extra V9 geometric primitives: smooth teardrop drops, curved hooks with round bends, and mixed sharp+fillet pairs."""
import math
import random
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from micro_fillet_primitives import _geom_to_svg_cmd, _rotate_translate, build_filleted_polygon, sample_primitive_pair


def _make_teardrop(cx, cy, length, bulb_r, angle_rad, sharp_tail=True):
    """Build a smooth teardrop (1 optional sharp tip at top-left, completely smooth round bulb at bottom-right)."""
    pts = []
    # Smooth circular arc around bulb (+half circle)
    n_arc = 40
    a0, a1 = -0.32 * math.pi, 1.32 * math.pi
    for th in np.linspace(a0, a1, n_arc):
        pts.append((bulb_r * math.cos(th), bulb_r * math.sin(th) + length * 0.25))
    # Tail tip
    tail_y = -length * 0.65
    if sharp_tail:
        pts.append((0.0, tail_y))
    else:
        r_tip = max(1.2, bulb_r * 0.22)
        for th in np.linspace(1.15 * math.pi, 1.85 * math.pi, 10):
            pts.append((r_tip * math.cos(th), tail_y + r_tip * math.sin(th)))
    rot_pts = _rotate_translate(pts, angle_rad, cx, cy)
    p = Polygon(rot_pts)
    if not p.is_valid:
        p = p.buffer(0)
    return p


def _make_curved_hook(cx, cy, scale, angle_rad, sharp_horn=True, filleted_bend=True):
    """Build a CJK/serif curved hook ('机'/'有' style): vertical/curved stem turning into smooth rounded bottom bend + horn."""
    pts = [
        (-16.0 * scale, -60.0 * scale),
        (6.0 * scale, -60.0 * scale),
        (6.0 * scale, 22.0 * scale),
        (36.0 * scale, 22.0 * scale),
        (46.0 * scale, -18.0 * scale),
        (54.0 * scale, -18.0 * scale),
        (62.0 * scale, 18.0 * scale),
        (56.0 * scale, 48.0 * scale),
        (24.0 * scale, 54.0 * scale),
        (-16.0 * scale, 52.0 * scale),
    ]
    r_bend = rng_r = (7.5 * scale if filleted_bend else 0.0)
    r_outer = (10.0 * scale if filleted_bend else 0.0)
    radii = [
        0.0,
        0.0,
        r_bend,
        r_bend * 0.85,
        0.0 if sharp_horn else 2.2 * scale,
        0.0 if sharp_horn else 2.2 * scale,
        2.5 * scale if filleted_bend else 0.0,
        r_outer,
        r_outer,
        r_outer * 0.85,
    ]
    rpts = _rotate_translate(pts, angle_rad, cx, cy)
    g, cmd = build_filleted_polygon(rpts, radii, arc_step=0.18)
    return g, cmd


def sample_v9_primitive_pair(kind: str, rng: random.Random, size: int = 256):
    if kind == 'teardrop_cluster':
        # Cluster of 2-4 smooth teardrop dots (sharp tail vs blunt-round tail)
        n_drops = rng.randint(2, 4)
        geoms_s, geoms_f = [], []
        base_x = size * 0.5 + rng.uniform(-35, 35)
        base_y = size * 0.5 + rng.uniform(-25, 25)
        step = rng.uniform(34.0, 52.0)
        for i in range(n_drops):
            ox = base_x + (i - (n_drops - 1) * 0.5) * step
            oy = base_y + rng.uniform(-16, 16)
            L = rng.uniform(44.0, 76.0)
            br = rng.uniform(11.0, 19.0)
            ang = rng.uniform(-0.65, -0.15)
            gs = _make_teardrop(ox, oy, L, br, ang, sharp_tail=True)
            gf = _make_teardrop(ox, oy, L, br, ang, sharp_tail=False)
            if not gs.is_empty:
                geoms_s.append(gs)
            if not gf.is_empty:
                geoms_f.append(gf)
        us = unary_union(geoms_s)
        uf = unary_union(geoms_f)
        return (us, _geom_to_svg_cmd(us)), (uf, _geom_to_svg_cmd(uf))

    elif kind == 'curved_hook_pair':
        cx = size * 0.5 + rng.uniform(-18, 18)
        cy = size * 0.5 + rng.uniform(-14, 14)
        sc = rng.uniform(1.0, 1.55)
        ang = rng.uniform(-0.22, 0.22)
        gs, cs = _make_curved_hook(cx, cy, sc, ang, sharp_horn=True, filleted_bend=False)
        gf, cf = _make_curved_hook(cx, cy, sc, ang, sharp_horn=True, filleted_bend=True)
        return (gs, cs), (gf, cf)

    return sample_primitive_pair(kind, rng, size=size)
