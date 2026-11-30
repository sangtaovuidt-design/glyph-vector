"""HarfBuzz OpenType shaping + exact SVG nonzero polygon conversion for V7."""
import math
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import uharfbuzz as hb
from fontTools.pens.basePen import BasePen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from shapely.geometry import Polygon
from shapely.ops import polygonize, unary_union


class DualGlyphPen(BasePen):
    """Collect SVG path commands and dense sampled contour rings (~0.35px) in one pass."""

    def __init__(self, gs):
        super().__init__(gs)
        self.polys = []
        self.cur = []
        self.cmds = []

    def _moveTo(self, p):
        self.cur = [p]
        self.cmds.append(f'M {p[0]:.4f} {p[1]:.4f}')

    def _lineTo(self, p):
        if not self.cur or np.linalg.norm(np.array(p) - np.array(self.cur[-1])) > 1e-6:
            self.cur.append(p)
            self.cmds.append(f'L {p[0]:.4f} {p[1]:.4f}')

    def _qCurveToOne(self, p1, p2):
        p0 = np.array(self.cur[-1], dtype=float)
        a = np.array(p1, dtype=float)
        b = np.array(p2, dtype=float)
        n = max(3, int(math.ceil((np.linalg.norm(a - p0) + np.linalg.norm(b - a)) / 0.35)) + 1)
        t = np.linspace(0.0, 1.0, n)[1:, None]
        pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * a + t ** 2 * b
        self.cur.extend(map(tuple, pts))
        self.cmds.append(f'Q {p1[0]:.4f} {p1[1]:.4f} {p2[0]:.4f} {p2[1]:.4f}')

    def _curveToOne(self, p1, p2, p3):
        p0 = np.array(self.cur[-1], dtype=float)
        a = np.array(p1, dtype=float)
        b = np.array(p2, dtype=float)
        c = np.array(p3, dtype=float)
        n = max(4, int(math.ceil((np.linalg.norm(a - p0) + np.linalg.norm(b - a) + np.linalg.norm(c - b)) / 0.35)) + 1)
        t = np.linspace(0.0, 1.0, n)[1:, None]
        pts = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t ** 2 * b + t ** 3 * c
        self.cur.extend(map(tuple, pts))
        self.cmds.append(f'C {p1[0]:.4f} {p1[1]:.4f} {p2[0]:.4f} {p2[1]:.4f} {p3[0]:.4f} {p3[1]:.4f}')

    def _closePath(self):
        if len(self.cur) >= 3:
            self.polys.append(self.cur)
        self.cur = []
        self.cmds.append('Z')

    def _endPath(self):
        self.cur = []


def _signed_area(ring: List[Tuple[float, float]]) -> float:
    arr = np.asarray(ring, dtype=float)
    if len(arr) < 3:
        return 0.0
    x = arr[:, 0]
    y = arr[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def rings_to_nonzero_geom(rings: List[List[Tuple[float, float]]]):
    """Convert sampled glyph contour rings to exact SVG fill-rule='nonzero' Shapely geometry."""
    items = []
    for ring in rings:
        if len(ring) < 3:
            continue
        sa = _signed_area(ring)
        if abs(sa) < 1e-4:
            continue
        p = Polygon(ring)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area >= 0.05:
            items.append((p, 1 if sa > 0 else -1))

    if not items:
        return Polygon()
    if len(items) == 1:
        return items[0][0]

    # If all contours share the same winding sign (overlapping positive strokes with no holes)
    signs = {s for _, s in items}
    if len(signs) == 1:
        return unary_union([p for p, _ in items])

    # General exact nonzero planar arrangement via polygonize
    try:
        boundaries = unary_union([p.boundary for p, _ in items])
        faces = [f for f in polygonize(boundaries) if f.area >= 0.05]
        if not faces:
            return unary_union([p for p, _ in items])
        kept = []
        for f in faces:
            pt = f.representative_point()
            w = 0
            for p, s in items:
                if p.covers(pt):
                    w += s
            if w != 0:
                kept.append(f)
        return unary_union(kept) if kept else Polygon()
    except Exception:
        # Safe fallback: separate by dominant largest-ring winding sign
        fill_sign = max(items, key=lambda it: it[0].area)[1]
        fills = [p for p, s in items if s == fill_sign]
        holes = [p for p, s in items if s != fill_sign]
        solid = unary_union(fills) if fills else Polygon()
        if holes and not solid.is_empty:
            solid = solid.difference(unary_union(holes))
        return solid


@lru_cache(maxsize=64)
def get_font_bundle(font_path: str, font_number: int = 0):
    kwargs = {'fontNumber': font_number} if font_path.lower().endswith('.ttc') else {}
    tt = TTFont(font_path, **kwargs)
    gs = tt.getGlyphSet()
    glyph_order = tt.getGlyphOrder()
    upm = int(tt['head'].unitsPerEm)
    cmap = tt.getBestCmap() or {}
    hmtx = tt['hmtx']

    blob = hb.Blob.from_file_path(font_path)
    face = hb.Face(blob, font_number)
    hb_font = hb.Font(face)
    hb_font.scale = (upm, upm)
    return {
        'tt': tt,
        'gs': gs,
        'glyph_order': glyph_order,
        'upm': upm,
        'cmap': cmap,
        'hmtx': hmtx,
        'hb_font': hb_font,
    }


def shape_text_runs(
    font_path: str,
    font_number: int,
    text: str,
    target_height: float,
    tracking_units: float = 0.0,
    shear_deg: float = 0.0,
    vertical: bool = False,
) -> Tuple[List[Tuple[str, float, float, float, float]], Tuple[float, float, float, float]]:
    """Shape text via HarfBuzz (including RTL & Arabic contextual forms) and compute scaled bounding box.

    Returns:
      glyph_placements: list of (glyph_name, scale, k_shear, x_px, y_px)
      bounds: (xmin, ymin, xmax, ymax)
    """
    bundle = get_font_bundle(font_path, font_number)
    gs = bundle['gs']
    glyph_order = bundle['glyph_order']
    upm = bundle['upm']
    cmap = bundle['cmap']
    hmtx = bundle['hmtx']
    hb_font = bundle['hb_font']

    scale = target_height / upm
    k_shear = math.tan(math.radians(shear_deg))
    placements = []

    if vertical:
        y_cur = 0.0
        for ch in text:
            if ch.isspace():
                y_cur += 0.45 * upm * scale
                continue
            cp = ord(ch)
            if cp not in cmap:
                continue
            gn = cmap[cp]
            adv_w = hmtx[gn][0]
            x_px = -0.5 * adv_w * scale
            placements.append((gn, scale, k_shear, x_px, y_cur))
            y_cur += (upm * 1.08 + tracking_units) * scale
    else:
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(hb_font, buf)
        x_cur = 0.0
        y_cur = 0.0
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            gid = info.codepoint
            if gid >= len(glyph_order):
                continue
            gn = glyph_order[gid]
            gx = (x_cur + pos.x_offset) * scale
            gy = -(y_cur + pos.y_offset) * scale
            placements.append((gn, scale, k_shear, gx, gy))
            x_cur += pos.x_advance + tracking_units
            y_cur += pos.y_advance

    bounds_list = []
    valid_placements = []
    for gn, s, ks, gx, gy in placements:
        if gn not in gs:
            continue
        bp = BoundsPen(gs)
        gs[gn].draw(TransformPen(bp, (s, 0.0, s * ks, -s, gx, gy)))
        if bp.bounds is not None:
            bounds_list.append(bp.bounds)
            valid_placements.append((gn, s, ks, gx, gy))

    if not bounds_list:
        return [], (0.0, 0.0, 0.0, 0.0)

    xmin = min(b[0] for b in bounds_list)
    ymin = min(b[1] for b in bounds_list)
    xmax = max(b[2] for b in bounds_list)
    ymax = max(b[3] for b in bounds_list)
    return valid_placements, (xmin, ymin, xmax, ymax)


def draw_placements_svg_and_geoms(
    font_path: str,
    font_number: int,
    placements: List[Tuple[str, float, float, float, float]],
    fit_scale: float,
    tx: float,
    ty: float,
) -> Tuple[List, List[str]]:
    """Draw placed glyphs into exact SVG cmds and Shapely nonzero geometries."""
    bundle = get_font_bundle(font_path, font_number)
    gs = bundle['gs']
    geoms = []
    cmds = []

    for gn, s, ks, gx, gy in placements:
        pen = DualGlyphPen(gs)
        s_eff = s * fit_scale
        mat = (s_eff, 0.0, s_eff * ks, -s_eff, tx + gx * fit_scale, ty + gy * fit_scale)
        gs[gn].draw(TransformPen(pen, mat))
        if pen.polys:
            geom = rings_to_nonzero_geom(pen.polys)
            if not geom.is_empty:
                geoms.append(geom)
            cmds.extend(pen.cmds)

    return geoms, cmds
