"""Prepare V6 256x256 dataset: single glyphs, multi-scale off-center glyphs, touching pairs, and sliding-window strips."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import io
import json
import math
import random
import time
import unicodedata
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cairosvg
import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from matplotlib.path import Path as PolygonPath
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union

SIZE = 256
DISTANCE_SCALE = 12.0

TRAIN_FONTS = [
    ('dejavu_sans', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\DejaVuSans.ttf', 0.0),
    ('dejavu_serif', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\DejaVuSerif.ttf', 0.0),
    ('liberation_sans', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\LiberationSans-Regular.ttf', 0.0),
    ('liberation_serif', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\LiberationSerif-Regular.ttf', 0.0),
    ('noto_sans', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\NotoSans-Regular.ttf', 0.0),
    ('noto_mono', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\NotoMono-Regular.ttf', 0.0),
    ('latin_modern_roman', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\lmroman10-regular.otf', 0.0),
    ('latin_modern_sans', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\lmsans10-regular.otf', 0.0),
    ('times_italic', r'C:\Windows\Fonts\timesi.ttf', 0.0),
    ('times_bold_italic', r'C:\Windows\Fonts\timesbi.ttf', 0.0),
    ('palatino_italic', r'C:\Windows\Fonts\palai.ttf', 0.0),
    ('montserrat_italic', r'C:\Windows\Fonts\Montserrat-Italic.ttf', 0.0),
]

VAL_MULTI_FONTS = [
    ('liberation_mono', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\LiberationMono-Regular.ttf', 0.0),
    ('open_sans', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\OpenSans-Regular.ttf', 0.0),
    ('cambria_italic', r'C:\Windows\Fonts\cambriai.ttf', 0.0),
    ('merriweather_italic', r'C:\Windows\Fonts\Merriweather-Italic-VariableFont_opsz,wdth,wght.ttf', 0.0),
]

TEST_MULTI_FONTS = [
    ('noto_serif', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\NotoSerif-Regular.ttf', 0.0),
    ('latin_modern_mono', r'D:\glyph_vector\glyph_vector_dataset\sources\fonts\lmmono10-regular.otf', 0.0),
    ('georgia_italic', r'C:\Windows\Fonts\georgiai.ttf', 0.0),
]

TIGHT_CLUSTERS = [
    'fi', 'fl', 'ff', 'rn', 'nb', 'df', 'fp', 'oo', 'nn', 'tt', 'mm', 'll',
    'Tr', 'Va', 'Qu', 'Ty', 'AV', 'bnn', 'nnd', 'dfp', 'ati', 'ăn', 'ận',
    'tiế', 'bắn', 'đư', 'gà', 'hộp', 'khá', 'ngư', 'phố', 'rồi', 'sẽ', 'ừm',
    'xem', 'yêu', '08', '19', '47', 'Độ', 'Ắc', 'Ễn', 'Ởi', 'Ực',
]

SAMPLE_WORDS = [
    'bnnndfp', 'n', 'trapping', 'vector', 'font', 'tiếng', 'Việt', 'đẹp',
    'bắn', 'tiến', 'hộp', 'được', 'người', 'phông', 'chữ', 'nghiêng',
    'góc', 'cạnh', '1234', '567890', 'Quốc', 'Trường', 'ẢNH', 'Mẫu',
    'filament', 'affine', 'buffer', 'minimum', 'typography', 'italic',
]


def alphabet():
    chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    for base in 'aăâeêioôơuưyAĂÂEÊIOÔƠUƯY':
        for mark in ('', '\u0300', '\u0301', '\u0309', '\u0303', '\u0323'):
            chars += unicodedata.normalize('NFC', base + mark)
    return list(dict.fromkeys(chars + 'đĐ'))


def signed_distance_256(ink):
    ink = np.asarray(ink, dtype=np.float32)
    mask = ink >= 0.5
    distance = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
    distance = distance - np.sign(distance) * 0.5 + ink - mask.astype(np.float32)
    return np.clip(distance / DISTANCE_SCALE, -1.0, 1.0).astype(np.float32)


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
        if np.linalg.norm(np.array(p) - np.array(self.cur[-1])) > 1e-6:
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


def union_sdf_and_corners(geoms, width, height):
    """Compute exact geometric SDF and sharp-corner map via shapely boolean union."""
    u = unary_union([g for g in geoms if not g.is_empty])
    if u.is_empty:
        return np.full((2, height, width), -1.0, dtype=np.float16)

    polys = list(u.geoms) if hasattr(u, 'geoms') else [u]
    y, x = np.mgrid[:height, :width]
    queries = np.column_stack((x.ravel() + 0.5, y.ravel() + 0.5))

    inside_all = np.zeros(len(queries), dtype=bool)
    first, second = [], []
    corners = []

    for poly in polys:
        if poly.geom_type != 'Polygon' or poly.area < 0.2:
            continue
        ext = np.asarray(poly.exterior.coords, dtype=float)
        if len(ext) < 4:
            continue
        in_p = PolygonPath(ext, closed=True).contains_points(queries)
        rings = [ext]
        for hole in poly.interiors:
            hr = np.asarray(hole.coords, dtype=float)
            if len(hr) >= 4:
                in_p &= ~PolygonPath(hr, closed=True).contains_points(queries)
                rings.append(hr)
        inside_all |= in_p

        for ring in rings:
            a, b = ring[:-1], ring[1:]
            seg_v = b - a
            seg_len = np.linalg.norm(seg_v, axis=1)
            valid = seg_len > 1e-8
            a_v, b_v, d_v = a[valid], b[valid], seg_v[valid] / seg_len[valid, None]
            if len(a_v) < 3:
                continue
            first.extend(a_v)
            second.extend(b_v)
            # Detect sharp vertices & touching-letter intersection cusps along the union boundary
            prev_d = np.roll(d_v, 1, axis=0)
            dots = np.clip(np.sum(prev_d * d_v, axis=1), -1.0, 1.0)
            angs = np.degrees(np.arccos(dots))
            for idx in np.where(angs >= 26.0)[0]:
                corners.append((a_v[idx], min(1.5, float(angs[idx]) / 90.0)))

    if not first:
        return np.full((2, height, width), -1.0, dtype=np.float16)

    first_arr = np.asarray(first, dtype=float)
    second_arr = np.asarray(second, dtype=float)
    centers = (first_arr + second_arr) / 2.0
    tree = cKDTree(centers)
    _, indices = tree.query(queries, k=min(4, len(centers)), workers=1)
    if indices.ndim == 1:
        indices = indices[:, None]
    pa, pb = first_arr[indices], second_arr[indices]
    direction = pb - pa
    delta = queries[:, None] - pa
    denom = np.sum(direction * direction, axis=2)
    t = np.clip(np.divide(np.sum(delta * direction, axis=2), denom, out=np.zeros_like(denom), where=denom > 1e-12), 0.0, 1.0)
    distance = np.sqrt(np.min(np.sum((delta - t[:, :, None] * direction) ** 2, axis=2), axis=1))
    sign = np.where(inside_all, 1.0, -1.0)
    sdf = np.clip(distance * sign / DISTANCE_SCALE, -1.0, 1.0).reshape(height, width)

    if corners:
        c_pts = np.array([c[0] for c in corners])
        c_str = np.array([c[1] for c in corners])
        c_tree = cKDTree(c_pts)
        d_c, idx_c = c_tree.query(queries, workers=1)
        corner_map = (c_str[idx_c] * np.exp(-(d_c ** 2) / (2.0 * 3.0 ** 2))).reshape(height, width)
    else:
        corner_map = np.zeros((height, width), dtype=np.float32)

    return np.stack((sdf, corner_map)).astype(np.float16)


def render_degraded(svg, width, height, mode, rng):
    if mode == 'clean_256':
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=width, output_height=height)
        im = Image.open(io.BytesIO(png)).convert('L')
    elif mode in ('smooth_128', 'mid_96'):
        factor = 0.5 if mode == 'smooth_128' else 0.375
        nw, nh = max(16, round(width * factor)), max(16, round(height * factor))
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=nw, output_height=nh)
        im = Image.open(io.BytesIO(png)).convert('L').resize((width, height), Image.Resampling.BILINEAR)
    elif mode in ('pixelated_64', 'low_48'):
        factor = 0.25 if mode == 'pixelated_64' else 0.1875
        nw, nh = max(16, round(width * factor)), max(16, round(height * factor))
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=nw, output_height=nh)
        resample = Image.Resampling.NEAREST if mode == 'pixelated_64' else Image.Resampling.BILINEAR
        im = Image.open(io.BytesIO(png)).convert('L').resize((width, height), resample)
    else:  # soft_scan
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=width, output_height=height)
        im = Image.open(io.BytesIO(png)).convert('L').filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 0.7))))
        arr = np.asarray(im, dtype=np.float32)
        gain = float(rng.uniform(0.90, 1.0))
        arr = np.clip(255.0 - (255.0 - arr) * gain, 0.0, 255.0).astype(np.uint8)
        im = Image.fromarray(arr, mode='L')
    ink = 1.0 - np.asarray(im, dtype=np.float32) / 255.0
    return np.stack((ink, signed_distance_256(ink))).astype(np.float16)


def layout_string(font, text, target_height, tracking_units, shear_deg=0.0):
    gs = font.getGlyphSet()
    cmap = font.getBestCmap()
    hmtx = font['hmtx']
    upm = font['head'].unitsPerEm
    scale = target_height / upm
    k_shear = math.tan(math.radians(shear_deg))

    raw_cmds = []
    geoms = []
    x_cur = 0.0
    for ch in text:
        if ch == ' ':
            x_cur += 0.35 * upm * scale
            continue
        if ord(ch) not in cmap:
            continue
        gn = cmap[ord(ch)]
        pen = DualGlyphPen(gs)
        # Apply optional italic shear + y-flip in local font-scaled coordinates
        mat = (scale, 0.0, scale * k_shear, -scale, x_cur, 0.0)
        gs[gn].draw(TransformPen(pen, mat))
        if pen.polys:
            res = Polygon()
            for ring in pen.polys:
                p = Polygon(ring)
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty:
                    res = res.symmetric_difference(p)
            if not res.is_empty:
                geoms.append(res)
            raw_cmds.append(pen.cmds)
        x_cur += (hmtx[gn][0] + tracking_units) * scale
    return geoms, raw_cmds


def transform_svg_and_geoms(geoms, raw_cmds, sx, sy, dx, dy):
    from shapely.affinity import affine_transform
    new_geoms = [affine_transform(g, [sx, 0.0, 0.0, sy, dx, dy]) for g in geoms]
    # Re-render SVG paths from exact transformed coordinates by transforming DualPen matrices directly
    return new_geoms


def build_cluster_sample(font_path, text, target_height, tracking_units, shear_deg, canvas_w, canvas_h, off_x, off_y, modes, seed):
    rng = random.Random(seed)
    font = TTFont(font_path)
    gs = font.getGlyphSet()
    cmap = font.getBestCmap()
    hmtx = font['hmtx']
    upm = font['head'].unitsPerEm
    scale = target_height / upm
    k_shear = math.tan(math.radians(shear_deg))

    # First pass: find bounding box
    x_cur = 0.0
    all_bounds = []
    valid_chars = []
    for ch in text:
        if ch == ' ':
            x_cur += 0.35 * upm * scale
            valid_chars.append((None, x_cur))
            continue
        if ord(ch) not in cmap:
            continue
        gn = cmap[ord(ch)]
        bp = BoundsPen(gs)
        gs[gn].draw(TransformPen(bp, (scale, 0.0, scale * k_shear, -scale, x_cur, 0.0)))
        if bp.bounds is not None:
            all_bounds.append(bp.bounds)
            valid_chars.append((gn, x_cur))
        x_cur += (hmtx[gn][0] + tracking_units) * scale

    if not all_bounds:
        font.close()
        return None

    xmin = min(b[0] for b in all_bounds)
    ymin = min(b[1] for b in all_bounds)
    xmax = max(b[2] for b in all_bounds)
    ymax = max(b[3] for b in all_bounds)
    bw, bh = xmax - xmin, ymax - ymin
    if bw < 2.0 or bh < 2.0:
        font.close()
        return None

    # Fit inside target region if cluster exceeds canvas padding
    fit_scale = 1.0
    max_w = canvas_w - 20.0
    max_h = canvas_h - 20.0
    if bw > max_w or bh > max_h:
        fit_scale = min(max_w / bw, max_h / bh)
    s = scale * fit_scale
    tx_base = (canvas_w - bw * fit_scale) / 2.0 - xmin * fit_scale + off_x
    ty_base = (canvas_h - bh * fit_scale) / 2.0 - ymin * fit_scale + off_y

    geoms = []
    cmds = []
    for gn, xc in valid_chars:
        if gn is None:
            continue
        pen = DualGlyphPen(gs)
        mat = (s, 0.0, s * k_shear, -s, tx_base + xc * fit_scale, ty_base)
        gs[gn].draw(TransformPen(pen, mat))
        if pen.polys:
            res = Polygon()
            for ring in pen.polys:
                p = Polygon(ring)
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty:
                    res = res.symmetric_difference(p)
            if not res.is_empty:
                geoms.append(res)
            cmds.extend(pen.cmds)
    font.close()
    if not geoms:
        return None

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_w}" height="{canvas_h}" viewBox="0 0 {canvas_w} {canvas_h}">\n'
        f'<rect width="{canvas_w}" height="{canvas_h}" fill="white"/>\n'
        '<path fill="black" fill-rule="nonzero" d="' + ' '.join(cmds) + '"/>\n</svg>\n'
    )
    yw = union_sdf_and_corners(geoms, canvas_w, canvas_h)
    x_list = [render_degraded(svg, canvas_w, canvas_h, m, rng) for m in modes]
    return x_list, yw


def build_strip_crops(font_path, words, mixed_scale, shear_deg, modes, n_crops, seed):
    """Render a 1024x256 line strip (possibly mixed font sizes) and extract clean 256x256 tile crops."""
    rng = random.Random(seed)
    strip_w, strip_h = 1024, 256
    font = TTFont(font_path)
    gs = font.getGlyphSet()
    cmap = font.getBestCmap()
    hmtx = font['hmtx']
    upm = font['head'].unitsPerEm
    k_shear = math.tan(math.radians(shear_deg))

    base_h = float(rng.uniform(95.0, 175.0))
    baseline_y = float(rng.uniform(168.0, 200.0))
    x_cur = float(rng.uniform(12.0, 40.0))
    geoms = []
    cmds = []

    for wi, word in enumerate(words):
        if mixed_scale and wi % 2 == 1:
            h_cur = base_h * float(rng.uniform(0.55, 0.85))
        else:
            h_cur = base_h
        scale = h_cur / upm
        track = float(rng.uniform(-35.0, 25.0))
        for ch in word:
            if ord(ch) not in cmap:
                continue
            gn = cmap[ord(ch)]
            pen = DualGlyphPen(gs)
            mat = (scale, 0.0, scale * k_shear, -scale, x_cur, baseline_y)
            gs[gn].draw(TransformPen(pen, mat))
            if pen.polys:
                res = Polygon()
                for ring in pen.polys:
                    p = Polygon(ring)
                    if not p.is_valid:
                        p = p.buffer(0)
                    if not p.is_empty:
                        res = res.symmetric_difference(p)
                if not res.is_empty:
                    geoms.append(res)
                cmds.extend(pen.cmds)
            x_cur += (hmtx[gn][0] + track) * scale
            if x_cur > strip_w - 20:
                break
        x_cur += float(rng.uniform(0.28, 0.45)) * h_cur
        if x_cur > strip_w - 40:
            break
    font.close()

    if not geoms:
        return []

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{strip_w}" height="{strip_h}" viewBox="0 0 {strip_w} {strip_h}">\n'
        f'<rect width="{strip_w}" height="{strip_h}" fill="white"/>\n'
        '<path fill="black" fill-rule="nonzero" d="' + ' '.join(cmds) + '"/>\n</svg>\n'
    )
    yw_strip = union_sdf_and_corners(geoms, strip_w, strip_h)

    # Render strip across selected modes and take valid 256x256 crops
    crops = []
    used_x0 = []
    x_max_valid = min(strip_w - SIZE, max(0, int(x_cur) - 64))
    candidates_x0 = list(range(0, max(1, x_max_valid + 1), 64))
    rng.shuffle(candidates_x0)
    rendered_strips = {m: render_degraded(svg, strip_w, strip_h, m, rng) for m in set(modes)}

    for x0 in candidates_x0:
        if len(crops) >= n_crops:
            break
        yw_crop = yw_strip[:, :, x0:x0 + SIZE]
        ink_ratio = float(np.mean(yw_crop[0] > 0))
        if ink_ratio < 0.015 or ink_ratio > 0.72:
            continue
        m = modes[len(crops) % len(modes)]
        x_crop = rendered_strips[m][:, :, x0:x0 + SIZE]
        crops.append((x_crop, yw_crop))
        used_x0.append(x0)
    return crops


def _worker_job(job):
    kind = job[0]
    if kind == 'cluster':
        _, font_path, text, h, track, shear, off_x, off_y, modes, seed = job
        return build_cluster_sample(font_path, text, h, track, shear, SIZE, SIZE, off_x, off_y, modes, seed)
    elif kind == 'strip':
        _, font_path, words, mixed, shear, modes, n_crops, seed = job
        return build_strip_crops(font_path, words, mixed, shear, modes, n_crops, seed)
    raise ValueError(kind)


def generate_multi_jobs(fonts, n_single_ms, n_clusters, n_strips, crops_per_strip, seed, allow_unicode=True):
    rng = random.Random(seed)
    chars_all = alphabet()
    chars_ascii = [c for c in chars_all if ord(c) < 128]

    # Filter font coverage cleanly
    font_chars = {}
    for fid, fpath, _ in fonts:
        f = TTFont(fpath)
        cmap = f.getBestCmap()
        font_chars[fid] = [c for c in chars_all if ord(c) in cmap]
        f.close()

    jobs = []
    # Group B: multi-scale off-center single glyphs (3 modes each)
    mode_pool = ['clean_256', 'smooth_128', 'mid_96', 'pixelated_64', 'soft_scan']
    for i in range(n_single_ms):
        fid, fpath, _ = fonts[i % len(fonts)]
        avail = font_chars[fid]
        ch = rng.choice(avail)
        h = float(rng.uniform(62.0, 205.0))
        shear = float(rng.choice([0.0, 0.0, 14.0])) if 'italic' not in fid else 0.0
        off_x = float(rng.uniform(-42.0, 42.0))
        off_y = float(rng.uniform(-32.0, 32.0))
        modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(['mid_96', 'soft_scan']), 'pixelated_64']
        jobs.append(('cluster', fpath, ch, h, 0.0, shear, off_x, off_y, modes, seed * 10000 + i))

    # Group C: tight/touching 2-3 char clusters (3 modes each)
    for i in range(n_clusters):
        fid, fpath, _ = fonts[i % len(fonts)]
        avail_set = set(font_chars[fid])
        if i % 2 == 0:
            cand = [w for w in TIGHT_CLUSTERS if all(c in avail_set for c in w)]
            text = rng.choice(cand) if cand else ''.join(rng.choices(font_chars[fid], k=2))
        else:
            text = ''.join(rng.choices(font_chars[fid], k=rng.choice([2, 3])))
        h = float(rng.uniform(90.0, 175.0))
        track = float(rng.choice([-55.0, -35.0, -15.0, 0.0, 15.0]))
        shear = float(rng.choice([0.0, 0.0, 14.0])) if 'italic' not in fid else 0.0
        off_x = float(rng.uniform(-16.0, 16.0))
        off_y = float(rng.uniform(-14.0, 14.0))
        modes = [rng.choice(['clean_256', 'mid_96']), rng.choice(['smooth_128', 'soft_scan']), rng.choice(['pixelated_64', 'low_48'])]
        jobs.append(('cluster', fpath, text, h, track, shear, off_x, off_y, modes, seed * 10000 + 50000 + i))

    # Group D: 1024x256 sliding-window strip crops
    for i in range(n_strips):
        fid, fpath, _ = fonts[i % len(fonts)]
        avail_set = set(font_chars[fid])
        word_cands = [w for w in SAMPLE_WORDS if all(c in avail_set for c in w)]
        words = []
        for _ in range(6):
            if word_cands and rng.random() < 0.65:
                words.append(rng.choice(word_cands))
            else:
                words.append(''.join(rng.choices(font_chars[fid], k=rng.randint(2, 5))))
        mixed = (i % 3 == 0)
        shear = float(rng.choice([0.0, 0.0, 13.5])) if 'italic' not in fid else 0.0
        modes = [rng.choice(mode_pool) for _ in range(crops_per_strip)]
        jobs.append(('strip', fpath, words, mixed, shear, modes, crops_per_strip, seed * 10000 + 90000 + i))

    return jobs


def materialize_split(out_dir, split_name, jobs, workers=12, v5_include=False):
    t0 = time.monotonic()
    cluster_jobs = [j for j in jobs if j[0] == 'cluster']
    strip_jobs = [j for j in jobs if j[0] == 'strip']

    x_chunks = []
    yw_chunks = []
    idx_chunks = []
    yw_cursor = 0

    # Optional V5 base single glyphs for train
    if v5_include:
        v5_dir = Path(r'D:\glyph_vector\v5_gpu\data_cache')
        v5_x = np.load(v5_dir / 'train_x.npy', mmap_mode='r')
        v5_yw = np.load(v5_dir / 'train_yw.npy', mmap_mode='r')
        v5_idx = np.load(v5_dir / 'train_indices.npy')
        # Keep all 2,352 Windows italic + 1,200 shear14 + 1,200 regular = 4,752 samples
        rng = np.random.default_rng(43)
        sel_orig = rng.choice(np.arange(0, 4677), size=1200, replace=False)
        sel_shear = rng.choice(np.arange(4677, 4677 + 1568 * 3), size=1200, replace=False)
        sel_win = np.arange(4677 + 1568 * 3, len(v5_x))
        sel = np.concatenate([sel_orig, sel_shear, sel_win])
        used_groups, inv_idx = np.unique(v5_idx[sel], return_inverse=True)
        x_chunks.append(np.array(v5_x[sel], dtype=np.float16))
        yw_chunks.append(np.array(v5_yw[used_groups], dtype=np.float16))
        idx_chunks.append(inv_idx.astype(np.int64))
        yw_cursor += len(used_groups)
        print(f'Included V5 base single glyphs: {len(sel)} images, {len(used_groups)} targets', flush=True)

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        c_x, c_yw, c_idx = [], [], []
        for res in pool.map(_worker_job, cluster_jobs, chunksize=8):
            if res is None:
                continue
            xs, yw = res
            for xi in xs:
                c_x.append(xi)
                c_idx.append(yw_cursor)
            c_yw.append(yw)
            yw_cursor += 1
        if c_x:
            x_chunks.append(np.asarray(c_x, dtype=np.float16))
            yw_chunks.append(np.asarray(c_yw, dtype=np.float16))
            idx_chunks.append(np.asarray(c_idx, dtype=np.int64))
        print(f'{split_name} clusters/multiscale done: {len(c_x)} images', flush=True)

        s_x, s_yw, s_idx = [], [], []
        for crops in pool.map(_worker_job, strip_jobs, chunksize=4):
            for xc, ywc in crops:
                s_x.append(xc)
                s_yw.append(ywc)
                s_idx.append(yw_cursor)
                yw_cursor += 1
        if s_x:
            x_chunks.append(np.asarray(s_x, dtype=np.float16))
            yw_chunks.append(np.asarray(s_yw, dtype=np.float16))
            idx_chunks.append(np.asarray(s_idx, dtype=np.int64))
        print(f'{split_name} strips done: {len(s_x)} crop images', flush=True)

    all_x = np.concatenate(x_chunks, axis=0)
    all_yw = np.concatenate(yw_chunks, axis=0)
    all_idx = np.concatenate(idx_chunks, axis=0)
    np.save(out_dir / f'{split_name}_x.npy', all_x)
    np.save(out_dir / f'{split_name}_yw.npy', all_yw)
    np.save(out_dir / f'{split_name}_indices.npy', all_idx)
    info = {
        'split': split_name,
        'images': int(len(all_x)),
        'targets': int(len(all_yw)),
        'seconds': time.monotonic() - t0,
    }
    print('SAVED', json.dumps(info), flush=True)
    return info


def main():
    out_dir = Path(r'D:\glyph_vector\v6_multi\data_cache')
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = 12

    train_jobs = generate_multi_jobs(TRAIN_FONTS, n_single_ms=1000, n_clusters=1500, n_strips=780, crops_per_strip=6, seed=101)
    val_multi_jobs = generate_multi_jobs(VAL_MULTI_FONTS, n_single_ms=150, n_clusters=150, n_strips=60, crops_per_strip=5, seed=202)
    test_multi_jobs = generate_multi_jobs(TEST_MULTI_FONTS, n_single_ms=60, n_clusters=80, n_strips=40, crops_per_strip=5, seed=303)

    summary = {
        'train': materialize_split(out_dir, 'train', train_jobs, workers=workers, v5_include=True),
        'val_multi': materialize_split(out_dir, 'val_multi', val_multi_jobs, workers=workers, v5_include=False),
        'test_multi': materialize_split(out_dir, 'test_multi', test_multi_jobs, workers=workers, v5_include=False),
    }
    (out_dir / 'prep_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('ALL V6 DATA DONE:', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
