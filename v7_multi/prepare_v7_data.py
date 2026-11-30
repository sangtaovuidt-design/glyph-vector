"""Prepare V7 256x256 dataset: CJK ideographs, HarfBuzz RTL Arabic, Calligraphy (VI/CJK/Arab), plus V6 retention."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import io
import json
import math
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.ops import unary_union

from v7_corpora import (
    ARABIC_PHRASES,
    ARABIC_WORDS,
    CJK_DENSE,
    CJK_MEDIUM,
    CJK_PHRASES,
    CJK_SIMPLE,
    LATIN_CALLIG_WORDS,
    vietnamese_calligraphy_chars,
)
from v7_shaping import draw_placements_svg_and_geoms, get_font_bundle, shape_text_runs

SIZE = 256
DISTANCE_SCALE = 12.0


def signed_distance_256(ink):
    ink = np.asarray(ink, dtype=np.float32)
    mask = ink >= 0.5
    distance = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
    distance = distance - np.sign(distance) * 0.5 + ink - mask.astype(np.float32)
    return np.clip(distance / DISTANCE_SCALE, -1.0, 1.0).astype(np.float32)


def union_sdf_and_corners(geoms, width, height):
    """Compute exact geometric SDF and sharp-corner map via shapely boolean union."""
    valid_geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not valid_geoms:
        return np.full((2, height, width), -1.0, dtype=np.float16)
    u = unary_union(valid_geoms)
    if u.is_empty:
        return np.full((2, height, width), -1.0, dtype=np.float16)

    from matplotlib.path import Path as PolygonPath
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
    else:  # soft_scan / slight ink bleed & contrast variation
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=width, output_height=height)
        im = Image.open(io.BytesIO(png)).convert('L').filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.35, 0.75))))
        arr = np.asarray(im, dtype=np.float32)
        gain = float(rng.uniform(0.86, 1.0))
        arr = np.clip(255.0 - (255.0 - arr) * gain, 0.0, 255.0).astype(np.uint8)
        im = Image.fromarray(arr, mode='L')
    ink = 1.0 - np.asarray(im, dtype=np.float32) / 255.0
    return np.stack((ink, signed_distance_256(ink))).astype(np.float16)


def _render_clean_mask(svg, width, height):
    png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=width, output_height=height)
    arr = 1.0 - np.asarray(Image.open(io.BytesIO(png)).convert('L'), dtype=np.float32) / 255.0
    return arr >= 0.5


def build_fit_or_zoom_sample(
    font_path: str,
    font_number: int,
    text: str,
    target_height: float,
    tracking_units: float,
    shear_deg: float,
    vertical: bool,
    zoom_crop: bool,
    off_x: float,
    off_y: float,
    modes: list,
    category: str,
    seed: int,
):
    rng = random.Random(seed)
    placements, (xmin, ymin, xmax, ymax) = shape_text_runs(
        font_path, font_number, text, target_height, tracking_units, shear_deg, vertical=vertical
    )
    if not placements:
        return None
    bw, bh = xmax - xmin, ymax - ymin
    if bw < 3.0 or bh < 3.0:
        return None

    if zoom_crop:
        # Render on expanded canvas (512x512 or tight bbox) then crop a 256x256 ink-rich window
        pad = 24.0
        cw = max(SIZE, int(math.ceil(bw + 2 * pad)))
        ch = max(SIZE, int(math.ceil(bh + 2 * pad)))
        cw = min(cw, 768)
        ch = min(ch, 768)
        fit_scale = min(1.0, (cw - 20.0) / bw, (ch - 20.0) / bh)
        tx = (cw - bw * fit_scale) / 2.0 - xmin * fit_scale
        ty = (ch - bh * fit_scale) / 2.0 - ymin * fit_scale
        geoms, cmds = draw_placements_svg_and_geoms(font_path, font_number, placements, fit_scale, tx, ty)
        if not geoms:
            return None
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">\n'
            f'<rect width="{cw}" height="{ch}" fill="white"/>\n'
            '<path fill="black" fill-rule="nonzero" d="' + ' '.join(cmds) + '"/>\n</svg>\n'
        )
        clean_mask_big = _render_clean_mask(svg, cw, ch)
        # Choose a 256x256 crop window that contains strong ink (0.04 .. 0.65)
        ys_ink, xs_ink = np.where(clean_mask_big)
        if len(ys_ink) < 50:
            return None
        chosen_crop = None
        for _ in range(12):
            idx = rng.randrange(len(ys_ink))
            cy, cx = int(ys_ink[idx]), int(xs_ink[idx])
            x0 = max(0, min(cw - SIZE, cx - SIZE // 2 + rng.randint(-36, 36)))
            y0 = max(0, min(ch - SIZE, cy - SIZE // 2 + rng.randint(-36, 36)))
            sub_m = clean_mask_big[y0:y0 + SIZE, x0:x0 + SIZE]
            ir = float(sub_m.mean())
            if 0.035 <= ir <= 0.68:
                chosen_crop = (x0, y0, sub_m)
                break
        if chosen_crop is None:
            return None
        x0, y0, sub_clean_mask = chosen_crop
        from shapely.geometry import box
        clip_box = box(x0 - 2.0, y0 - 2.0, x0 + SIZE + 2.0, y0 + SIZE + 2.0)
        from shapely.affinity import translate
        sub_geoms = []
        for g in geoms:
            inter = g.intersection(clip_box)
            if not inter.is_empty:
                sub_geoms.append(translate(inter, xoff=-x0, yoff=-y0))
        if not sub_geoms:
            return None
        yw = union_sdf_and_corners(sub_geoms, SIZE, SIZE)
        gt_mask = yw[0] > 0
        inter_n = np.count_nonzero(sub_clean_mask & gt_mask)
        union_n = np.count_nonzero(sub_clean_mask | gt_mask)
        if union_n == 0 or (inter_n / union_n) < 0.88:
            return None
        x_list = [render_degraded(svg, cw, ch, m, rng)[:, y0:y0 + SIZE, x0:x0 + SIZE] for m in modes]
        return [(xi, yw, category) for xi in x_list]

    # Standard fit inside 256x256
    fit_scale = min(1.0, (SIZE - 22.0) / bw, (SIZE - 22.0) / bh)
    tx = (SIZE - bw * fit_scale) / 2.0 - xmin * fit_scale + off_x
    ty = (SIZE - bh * fit_scale) / 2.0 - ymin * fit_scale + off_y
    geoms, cmds = draw_placements_svg_and_geoms(font_path, font_number, placements, fit_scale, tx, ty)
    if not geoms:
        return None
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">\n'
        f'<rect width="{SIZE}" height="{SIZE}" fill="white"/>\n'
        '<path fill="black" fill-rule="nonzero" d="' + ' '.join(cmds) + '"/>\n</svg>\n'
    )
    yw = union_sdf_and_corners(geoms, SIZE, SIZE)
    ink_ratio = float(np.mean(yw[0] > 0))
    if ink_ratio < 0.004 or ink_ratio > 0.72:
        return None
    clean_mask = _render_clean_mask(svg, SIZE, SIZE)
    gt_mask = yw[0] > 0
    inter_n = np.count_nonzero(clean_mask & gt_mask)
    union_n = np.count_nonzero(clean_mask | gt_mask)
    if union_n == 0 or (inter_n / union_n) < 0.88:
        return None
    x_list = [render_degraded(svg, SIZE, SIZE, m, rng) for m in modes]
    return x_list, yw, category


def build_strip_crops(
    font_path: str,
    font_number: int,
    phrase: str,
    target_height: float,
    shear_deg: float,
    vertical: bool,
    modes: list,
    n_crops: int,
    category: str,
    seed: int,
):
    rng = random.Random(seed)
    placements, (xmin, ymin, xmax, ymax) = shape_text_runs(
        font_path, font_number, phrase, target_height, tracking_units=0.0, shear_deg=shear_deg, vertical=vertical
    )
    if not placements:
        return []
    bw, bh = xmax - xmin, ymax - ymin
    if bw < 8.0 or bh < 8.0:
        return []

    if vertical:
        cw = SIZE
        ch = min(1024, max(SIZE, int(math.ceil(bh + 36.0))))
        fit_scale = min(1.0, (cw - 24.0) / bw)
        tx = (cw - bw * fit_scale) / 2.0 - xmin * fit_scale
        ty = max(12.0, (ch - bh * fit_scale) / 2.0) - ymin * fit_scale
    else:
        ch = SIZE
        cw = min(1024, max(SIZE, int(math.ceil(bw + 36.0))))
        fit_scale = min(1.0, (ch - 24.0) / bh)
        tx = max(12.0, (cw - bw * fit_scale) / 2.0) - xmin * fit_scale
        ty = (ch - bh * fit_scale) / 2.0 - ymin * fit_scale

    geoms, cmds = draw_placements_svg_and_geoms(font_path, font_number, placements, fit_scale, tx, ty)
    if not geoms:
        return []
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">\n'
        f'<rect width="{cw}" height="{ch}" fill="white"/>\n'
        '<path fill="black" fill-rule="nonzero" d="' + ' '.join(cmds) + '"/>\n</svg>\n'
    )
    yw_strip = union_sdf_and_corners(geoms, cw, ch)
    clean_strip = _render_clean_mask(svg, cw, ch)
    gt_strip = yw_strip[0] > 0
    inter_s = np.count_nonzero(clean_strip & gt_strip)
    union_s = np.count_nonzero(clean_strip | gt_strip)
    if union_s == 0 or (inter_s / union_s) < 0.88:
        return []

    rendered = {m: render_degraded(svg, cw, ch, m, rng) for m in set(modes)}
    crops = []
    if vertical:
        candidates = list(range(0, max(1, ch - SIZE + 1), 64))
        if (ch - SIZE) not in candidates and ch >= SIZE:
            candidates.append(ch - SIZE)
        rng.shuffle(candidates)
        for y0 in candidates:
            if len(crops) >= n_crops:
                break
            yw_c = yw_strip[:, y0:y0 + SIZE, :SIZE]
            ir = float(np.mean(yw_c[0] > 0))
            if ir < 0.015 or ir > 0.72:
                continue
            m = modes[len(crops) % len(modes)]
            crops.append((rendered[m][:, y0:y0 + SIZE, :SIZE], yw_c, category))
    else:
        candidates = list(range(0, max(1, cw - SIZE + 1), 64))
        if (cw - SIZE) not in candidates and cw >= SIZE:
            candidates.append(cw - SIZE)
        rng.shuffle(candidates)
        for x0 in candidates:
            if len(crops) >= n_crops:
                break
            yw_c = yw_strip[:, :SIZE, x0:x0 + SIZE]
            ir = float(np.mean(yw_c[0] > 0))
            if ir < 0.015 or ir > 0.72:
                continue
            m = modes[len(crops) % len(modes)]
            crops.append((rendered[m][:, :SIZE, x0:x0 + SIZE], yw_c, category))
    return crops


def _worker_job(job):
    kind = job[0]
    try:
        if kind == 'fit':
            _, fpath, fnum, text, h, track, shear, vert, off_x, off_y, modes, cat, seed = job
            return ('fit', build_fit_or_zoom_sample(fpath, fnum, text, h, track, shear, vert, False, off_x, off_y, modes, cat, seed))
        elif kind == 'zoom':
            _, fpath, fnum, text, h, track, shear, vert, modes, cat, seed = job
            return ('crops', build_fit_or_zoom_sample(fpath, fnum, text, h, track, shear, vert, True, 0.0, 0.0, modes, cat, seed))
        elif kind == 'strip':
            _, fpath, fnum, phrase, h, shear, vert, modes, n_crops, cat, seed = job
            return ('crops', build_strip_crops(fpath, fnum, phrase, h, shear, vert, modes, n_crops, cat, seed))
    except Exception:
        return None
    return None


def _avail_chars(font_entry, candidates):
    b = get_font_bundle(font_entry['path'], font_entry.get('font_number', 0))
    cmap = b['cmap']
    return [c for c in candidates if ord(c) in cmap]


def _word_supported(font_entry, word):
    b = get_font_bundle(font_entry['path'], font_entry.get('font_number', 0))
    cmap = b['cmap']
    return all((ch.isspace() or ord(ch) in cmap) for ch in word)


def generate_split_jobs(manifest, split_name, counts, seed):
    """Build balanced jobs across cjk, arabic, and calligraphy for a given split."""
    rng = random.Random(seed)
    by_cat = {}
    for e in manifest:
        if e['split'] == split_name:
            by_cat.setdefault(e['category'], []).append(e)

    # Pre-compute character coverage safely
    vi_chars = vietnamese_calligraphy_chars()
    cjk_all_pool = CJK_SIMPLE + CJK_MEDIUM + CJK_DENSE
    cov = {}
    for e in manifest:
        if e['split'] != split_name:
            continue
        if e['category'] in ('cjk', 'cjk_callig'):
            cov[e['id']] = {
                'simple': _avail_chars(e, CJK_SIMPLE),
                'medium': _avail_chars(e, CJK_MEDIUM),
                'dense': _avail_chars(e, CJK_DENSE),
                'all': _avail_chars(e, cjk_all_pool),
                'phrases': [p for p in CJK_PHRASES if _word_supported(e, p)],
            }
        elif e['category'] in ('arabic', 'arabic_callig'):
            cov[e['id']] = {
                'words': [w for w in ARABIC_WORDS if _word_supported(e, w)],
                'phrases': [p for p in ARABIC_PHRASES if _word_supported(e, p)],
            }
        elif e['category'] == 'latin_callig':
            cov[e['id']] = {
                'chars': _avail_chars(e, vi_chars),
                'words': [w for w in LATIN_CALLIG_WORDS if _word_supported(e, w)],
            }

    jobs = []
    mode_cjk_dense = ['clean_256', 'smooth_128', 'mid_96', 'soft_scan']
    mode_std = ['clean_256', 'smooth_128', 'mid_96', 'pixelated_64', 'soft_scan']

    # 1. CJK Print & Display
    cjk_fonts = by_cat.get('cjk', [])
    if cjk_fonts:
        n_single, n_zoom, n_strip = counts['cjk']
        for i in range(n_single):
            fe = cjk_fonts[i % len(cjk_fonts)]
            c = cov[fe['id']]
            tier = i % 3
            pool = c['simple'] if tier == 0 else (c['medium'] if tier == 1 else c['dense'])
            if not pool:
                pool = c['all']
            if not pool:
                continue
            ch = rng.choice(pool)
            h = float(rng.uniform(110.0, 215.0))
            off_x = float(rng.uniform(-28.0, 28.0))
            off_y = float(rng.uniform(-24.0, 24.0))
            modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(mode_cjk_dense if tier == 2 else ['mid_96', 'pixelated_64']), 'soft_scan']
            jobs.append(('fit', fe['path'], fe.get('font_number', 0), ch, h, 0.0, 0.0, False, off_x, off_y, modes, 'cjk', seed * 100000 + i))

        for i in range(n_zoom):
            fe = cjk_fonts[i % len(cjk_fonts)]
            c = cov[fe['id']]
            pool = c['dense'] + c['medium'] or c['all']
            if not pool:
                continue
            text = rng.choice(c['phrases']) if (i % 2 == 0 and c['phrases']) else ''.join(rng.choices(pool, k=rng.choice([1, 2])))
            h = float(rng.uniform(340.0, 540.0))
            vert = (len(text) > 1 and i % 3 == 0)
            modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(['mid_96', 'soft_scan'])]
            jobs.append(('zoom', fe['path'], fe.get('font_number', 0), text, h, 0.0, 0.0, vert, modes, 'cjk', seed * 100000 + 20000 + i))

        for i in range(n_strip):
            fe = cjk_fonts[i % len(cjk_fonts)]
            c = cov[fe['id']]
            phrase = rng.choice(c['phrases']) if c['phrases'] else ''.join(rng.choices(c['all'], k=4))
            h = float(rng.uniform(120.0, 195.0))
            vert = (i % 3 == 0)
            modes = [rng.choice(mode_cjk_dense) for _ in range(4)]
            jobs.append(('strip', fe['path'], fe.get('font_number', 0), phrase, h, 0.0, vert, modes, 4, 'cjk', seed * 100000 + 40000 + i))

    # 2. Arabic Standard/Naskh/Kufi (HarfBuzz RTL)
    arab_fonts = by_cat.get('arabic', [])
    if arab_fonts:
        n_word, n_zoom, n_strip = counts['arabic']
        for i in range(n_word):
            fe = arab_fonts[i % len(arab_fonts)]
            c = cov[fe['id']]
            if not c['words']:
                continue
            word = rng.choice(c['words'])
            h = float(rng.uniform(100.0, 190.0))
            off_x = float(rng.uniform(-16.0, 16.0))
            off_y = float(rng.uniform(-14.0, 14.0))
            modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(['mid_96', 'soft_scan']), rng.choice(['pixelated_64', 'smooth_128'])]
            jobs.append(('fit', fe['path'], fe.get('font_number', 0), word, h, 0.0, 0.0, False, off_x, off_y, modes, 'arabic', seed * 100000 + 60000 + i))

        for i in range(n_zoom):
            fe = arab_fonts[i % len(arab_fonts)]
            c = cov[fe['id']]
            cand = c['phrases'] or c['words']
            if not cand:
                continue
            text = rng.choice(cand)
            h = float(rng.uniform(250.0, 420.0))
            modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(['mid_96', 'soft_scan'])]
            jobs.append(('zoom', fe['path'], fe.get('font_number', 0), text, h, 0.0, 0.0, False, modes, 'arabic', seed * 100000 + 80000 + i))

        for i in range(n_strip):
            fe = arab_fonts[i % len(arab_fonts)]
            c = cov[fe['id']]
            cand = c['phrases'] or c['words']
            if not cand:
                continue
            phrase = rng.choice(cand)
            h = float(rng.uniform(120.0, 190.0))
            modes = [rng.choice(mode_std) for _ in range(4)]
            jobs.append(('strip', fe['path'], fe.get('font_number', 0), phrase, h, 0.0, False, modes, 4, 'arabic', seed * 100000 + 100000 + i))

    # 3. Calligraphy (Latin/Vietnamese + CJK brush + Arabic Ruqaa/Nastaliq)
    callig_lat = by_cat.get('latin_callig', [])
    callig_cjk = by_cat.get('cjk_callig', [])
    callig_arb = by_cat.get('arabic_callig', [])
    n_clat, n_ccjk, n_carb = counts['calligraphy']

    for i in range(n_clat):
        if not callig_lat:
            break
        fe = callig_lat[i % len(callig_lat)]
        c = cov[fe['id']]
        if i % 3 == 0 and c['chars']:
            text = rng.choice(c['chars'])
            h = float(rng.uniform(110.0, 210.0))
            modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(['mid_96', 'soft_scan']), 'pixelated_64']
            jobs.append(('fit', fe['path'], 0, text, h, 0.0, 0.0, False, rng.uniform(-24, 24), rng.uniform(-20, 20), modes, 'calligraphy', seed * 100000 + 120000 + i))
        elif i % 3 == 1 and c['words']:
            word = rng.choice(c['words'])
            h = float(rng.uniform(220.0, 380.0))
            modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(['mid_96', 'soft_scan'])]
            jobs.append(('zoom', fe['path'], 0, word, h, 0.0, 0.0, False, modes, 'calligraphy', seed * 100000 + 120000 + i))
        elif c['words']:
            phrase = rng.choice(c['words']) + ' ' + rng.choice(c['words'])
            h = float(rng.uniform(110.0, 175.0))
            modes = [rng.choice(mode_cjk_dense) for _ in range(3)]
            jobs.append(('strip', fe['path'], 0, phrase, h, 0.0, False, modes, 3, 'calligraphy', seed * 100000 + 120000 + i))

    for i in range(n_ccjk):
        if not callig_cjk:
            break
        fe = callig_cjk[i % len(callig_cjk)]
        c = cov[fe['id']]
        if not c['all']:
            continue
        if i % 3 == 0:
            ch = rng.choice(c['all'])
            h = float(rng.uniform(135.0, 215.0))
            modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(['mid_96', 'soft_scan'])]
            jobs.append(('fit', fe['path'], 0, ch, h, 0.0, 0.0, False, rng.uniform(-20, 20), rng.uniform(-20, 20), modes, 'calligraphy', seed * 100000 + 150000 + i))
        elif i % 3 == 1:
            text = rng.choice(c['phrases']) if c['phrases'] else rng.choice(c['all'])
            h = float(rng.uniform(320.0, 500.0))
            vert = (len(text) > 1 and i % 2 == 0)
            modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(['mid_96', 'soft_scan'])]
            jobs.append(('zoom', fe['path'], 0, text, h, 0.0, 0.0, vert, modes, 'calligraphy', seed * 100000 + 150000 + i))
        else:
            phrase = rng.choice(c['phrases']) if c['phrases'] else ''.join(rng.choices(c['all'], k=3))
            h = float(rng.uniform(130.0, 195.0))
            vert = (i % 2 == 0)
            modes = [rng.choice(mode_cjk_dense) for _ in range(3)]
            jobs.append(('strip', fe['path'], 0, phrase, h, 0.0, vert, modes, 3, 'calligraphy', seed * 100000 + 150000 + i))

    for i in range(n_carb):
        if not callig_arb:
            break
        fe = callig_arb[i % len(callig_arb)]
        c = cov[fe['id']]
        cand = c['words'] or c['phrases']
        if not cand:
            continue
        if i % 3 == 0:
            word = rng.choice(cand)
            h = float(rng.uniform(110.0, 185.0))
            modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(['mid_96', 'soft_scan'])]
            jobs.append(('fit', fe['path'], 0, word, h, 0.0, 0.0, False, rng.uniform(-16, 16), rng.uniform(-16, 16), modes, 'calligraphy', seed * 100000 + 180000 + i))
        elif i % 3 == 1:
            text = rng.choice(c['phrases'] or cand)
            h = float(rng.uniform(240.0, 380.0))
            modes = [rng.choice(['clean_256', 'smooth_128']), rng.choice(['mid_96', 'soft_scan'])]
            jobs.append(('zoom', fe['path'], 0, text, h, 0.0, 0.0, False, modes, 'calligraphy', seed * 100000 + 180000 + i))
        else:
            phrase = rng.choice(c['phrases'] or cand)
            h = float(rng.uniform(120.0, 180.0))
            modes = [rng.choice(mode_cjk_dense) for _ in range(3)]
            jobs.append(('strip', fe['path'], 0, phrase, h, 0.0, False, modes, 3, 'calligraphy', seed * 100000 + 180000 + i))

    return jobs


def load_v6_retention(split_name, n_keep, seed=707):
    """Subsample V6 data_cache cleanly so V7 retains Latin/Vietnamese/strip precision."""
    v6_dir = Path(r'D:\glyph_vector\v6_multi\data_cache')
    v6_split = {'train': 'train', 'val': 'val_multi', 'test': 'test_multi'}[split_name]
    v6_x = np.load(v6_dir / f'{v6_split}_x.npy', mmap_mode='r')
    v6_yw = np.load(v6_dir / f'{v6_split}_yw.npy', mmap_mode='r')
    v6_idx = np.load(v6_dir / f'{v6_split}_indices.npy')

    rng = np.random.default_rng(seed)
    n_take = min(n_keep, len(v6_x))
    sel = np.sort(rng.choice(len(v6_x), size=n_take, replace=False))
    used_groups, inv_idx = np.unique(v6_idx[sel], return_inverse=True)
    x_part = np.array(v6_x[sel], dtype=np.float16)
    yw_part = np.array(v6_yw[used_groups], dtype=np.float16)
    idx_part = inv_idx.astype(np.int64)
    cats = ['v6_latin_vi'] * len(sel)
    return x_part, yw_part, idx_part, cats


def _merge_npy_shards(shard_paths, out_path, dtype, shape_tail):
    total = sum(n for _, n in shard_paths)
    mm = np.lib.format.open_memmap(out_path, mode='w+', dtype=dtype, shape=(total,) + shape_tail)
    pos = 0
    for sp, n in shard_paths:
        arr = np.load(sp)
        mm[pos:pos + n] = arr
        pos += n
        del arr
        sp.unlink(missing_ok=True)
    mm.flush()
    del mm
    return total


def materialize_split(out_dir: Path, split_name: str, jobs: list, v6_keep: int, workers: int = 12):
    t0 = time.monotonic()
    shard_dir = out_dir / f'_shards_{split_name}'
    shard_dir.mkdir(parents=True, exist_ok=True)
    x_shards, yw_shards, idx_parts, cats_all = [], [], [], []
    yw_cursor = 0
    shard_id = 0

    def flush_buffers(bx, byw):
        nonlocal shard_id
        if bx:
            sp_x = shard_dir / f'x_{shard_id:04d}.npy'
            np.save(sp_x, np.asarray(bx, dtype=np.float16))
            x_shards.append((sp_x, len(bx)))
            bx.clear()
        if byw:
            sp_y = shard_dir / f'yw_{shard_id:04d}.npy'
            np.save(sp_y, np.asarray(byw, dtype=np.float16))
            yw_shards.append((sp_y, len(byw)))
            byw.clear()
        shard_id += 1

    if v6_keep > 0:
        vx, vyw, vidx, vcats = load_v6_retention(split_name, v6_keep, seed=707 if split_name == 'train' else 808)
        sp_x = shard_dir / f'x_{shard_id:04d}.npy'
        sp_y = shard_dir / f'yw_{shard_id:04d}.npy'
        np.save(sp_x, vx)
        np.save(sp_y, vyw)
        x_shards.append((sp_x, len(vx)))
        yw_shards.append((sp_y, len(vyw)))
        idx_parts.append(vidx)
        cats_all.extend(vcats)
        yw_cursor += len(vyw)
        print(f'[{split_name}] V6 retention loaded: {len(vx)} images, {len(vyw)} targets', flush=True)
        del vx, vyw
        shard_id += 1

    c_x, c_yw, c_idx = [], [], []
    done = 0
    total_new = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for res in pool.map(_worker_job, jobs, chunksize=8):
            done += 1
            if done % 500 == 0:
                print(f'[{split_name}] processed {done}/{len(jobs)} jobs -> {total_new + len(c_x)} new images', flush=True)
            if res is None or res[1] is None:
                continue
            rtype, payload = res
            if rtype == 'fit':
                xs, yw, cat = payload
                for xi in xs:
                    c_x.append(xi)
                    c_idx.append(yw_cursor)
                    cats_all.append(cat)
                c_yw.append(yw)
                yw_cursor += 1
            elif rtype == 'crops':
                for xc, ywc, cat in payload:
                    c_x.append(xc)
                    c_yw.append(ywc)
                    c_idx.append(yw_cursor)
                    cats_all.append(cat)
                    yw_cursor += 1
            if len(c_x) >= 1200 or len(c_yw) >= 1000:
                total_new += len(c_x)
                idx_parts.append(np.asarray(c_idx, dtype=np.int64))
                c_idx.clear()
                flush_buffers(c_x, c_yw)

    if c_x or c_yw:
        total_new += len(c_x)
        if c_idx:
            idx_parts.append(np.asarray(c_idx, dtype=np.int64))
            c_idx.clear()
        flush_buffers(c_x, c_yw)

    n_x = _merge_npy_shards(x_shards, out_dir / f'{split_name}_x.npy', np.float16, (2, SIZE, SIZE))
    n_yw = _merge_npy_shards(yw_shards, out_dir / f'{split_name}_yw.npy', np.float16, (2, SIZE, SIZE))
    try:
        shard_dir.rmdir()
    except OSError:
        pass

    all_idx = np.concatenate(idx_parts, axis=0)
    assert len(all_idx) == n_x == len(cats_all), f'Mismatch: idx={len(all_idx)} x={n_x} cats={len(cats_all)}'
    np.save(out_dir / f'{split_name}_indices.npy', all_idx)
    (out_dir / f'{split_name}_cats.json').write_text(json.dumps(cats_all), encoding='utf-8')

    cat_counts = {}
    for c in cats_all:
        cat_counts[c] = cat_counts.get(c, 0) + 1

    info = {
        'split': split_name,
        'images': int(n_x),
        'targets': int(n_yw),
        'category_counts': cat_counts,
        'seconds': round(time.monotonic() - t0, 2),
    }
    print(f'SAVED {split_name}:', json.dumps(info), flush=True)
    return info


def main():
    manifest = json.loads(Path(r'D:\glyph_vector\v7_fonts\font_manifest_expanded.json').read_text(encoding='utf-8'))
    out_dir = Path(r'D:\glyph_vector\v7_multi\data_cache')
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = 12

    train_jobs = generate_split_jobs(
        manifest, 'train',
        counts={'cjk': (900, 950, 500), 'arabic': (950, 750, 450), 'calligraphy': (800, 800, 800)},
        seed=701,
    )
    val_jobs = generate_split_jobs(
        manifest, 'val',
        counts={'cjk': (75, 75, 35), 'arabic': (80, 60, 35), 'calligraphy': (70, 70, 70)},
        seed=702,
    )
    test_jobs = generate_split_jobs(
        manifest, 'test',
        counts={'cjk': (50, 50, 25), 'arabic': (55, 45, 25), 'calligraphy': (50, 50, 50)},
        seed=703,
    )
    print(f'Planned jobs -> train={len(train_jobs)}, val={len(val_jobs)}, test={len(test_jobs)}', flush=True)

    summary = {
        'train': materialize_split(out_dir, 'train', train_jobs, v6_keep=6000, workers=workers),
        'val': materialize_split(out_dir, 'val', val_jobs, v6_keep=400, workers=workers),
        'test': materialize_split(out_dir, 'test', test_jobs, v6_keep=240, workers=workers),
    }
    (out_dir / 'prep_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('ALL V7 DATA DONE:', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
