"""Prepare V9 hard-sample cache (teardrops, curved hooks, micro-fillets, sharp contrast, rounded/serif zoom).
Zero replay duplication on disk: train_v9_gpu.py samples V5/V6/V7/V8 caches directly via mmap."""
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
from fontTools.pens.basePen import BasePen
from fontTools.pens.transformPen import TransformPen
from matplotlib.path import Path as PolygonPath
from PIL import Image, ImageFilter
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.affinity import translate
from shapely.geometry import box
from shapely.ops import unary_union

from v7_corpora import ARABIC_WORDS, CJK_DENSE, CJK_MEDIUM, CJK_PHRASES, CJK_SIMPLE, LATIN_CALLIG_WORDS, vietnamese_calligraphy_chars
from v7_shaping import get_font_bundle, rings_to_nonzero_geom, shape_text_runs
from v9_hard_primitives import sample_v9_primitive_pair

SIZE = 256
DISTANCE_SCALE = 12.0


def signed_distance_256(ink):
    ink = np.asarray(ink, dtype=np.float32)
    mask = ink >= 0.5
    distance = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
    distance = distance - np.sign(distance) * 0.5 + ink - mask.astype(np.float32)
    return np.clip(distance / DISTANCE_SCALE, -1.0, 1.0).astype(np.float32)


class UltraFineGlyphPen(BasePen):
    """Ultra-fine curve sampling (0.18px) so tight rounded arcs have zero false polygon vertices."""

    def __init__(self, gs, step=0.18):
        super().__init__(gs)
        self.polys, self.cur, self.cmds, self.step = [], [], [], step

    def _moveTo(self, p):
        self.cur = [p]
        self.cmds.append(f'M {p[0]:.4f} {p[1]:.4f}')

    def _lineTo(self, p):
        if not self.cur or np.linalg.norm(np.array(p) - np.array(self.cur[-1])) > 1e-6:
            self.cur.append(p)
            self.cmds.append(f'L {p[0]:.4f} {p[1]:.4f}')

    def _qCurveToOne(self, p1, p2):
        p0, a, b = np.array(self.cur[-1], float), np.array(p1, float), np.array(p2, float)
        n = max(5, int(math.ceil((np.linalg.norm(a - p0) + np.linalg.norm(b - a)) / self.step)) + 1)
        t = np.linspace(0.0, 1.0, n)[1:, None]
        self.cur.extend(map(tuple, (1 - t) ** 2 * p0 + 2 * (1 - t) * t * a + t ** 2 * b))
        self.cmds.append(f'Q {p1[0]:.4f} {p1[1]:.4f} {p2[0]:.4f} {p2[1]:.4f}')

    def _curveToOne(self, p1, p2, p3):
        p0, a, b, c = np.array(self.cur[-1], float), np.array(p1, float), np.array(p2, float), np.array(p3, float)
        n = max(6, int(math.ceil((np.linalg.norm(a - p0) + np.linalg.norm(b - a) + np.linalg.norm(c - b)) / self.step)) + 1)
        t = np.linspace(0.0, 1.0, n)[1:, None]
        self.cur.extend(map(tuple, (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t ** 2 * b + t ** 3 * c))
        self.cmds.append(f'C {p1[0]:.4f} {p1[1]:.4f} {p2[0]:.4f} {p2[1]:.4f} {p3[0]:.4f} {p3[1]:.4f}')

    def _closePath(self):
        if len(self.cur) >= 3:
            self.polys.append(self.cur)
        self.cur = []
        self.cmds.append('Z')

    def _endPath(self):
        self.cur = []


def draw_ultrafine_placements(font_path, font_number, placements, fit_scale, tx, ty):
    bundle = get_font_bundle(font_path, font_number)
    gs = bundle['gs']
    geoms, cmds = [], []
    for gn, s, ks, gx, gy in placements:
        pen = UltraFineGlyphPen(gs, step=0.18)
        s_eff = s * fit_scale
        mat = (s_eff, 0.0, s_eff * ks, -s_eff, tx + gx * fit_scale, ty + gy * fit_scale)
        gs[gn].draw(TransformPen(pen, mat))
        if pen.polys:
            geom = rings_to_nonzero_geom(pen.polys)
            if not geom.is_empty:
                geoms.append(geom)
            cmds.extend(pen.cmds)
    return geoms, cmds


def union_sdf_and_corners_v9(geoms, width, height, corner_sigma=1.35, corner_thresh_deg=36.0):
    """Exact SDF + crisp localized corner_map (sigma=1.35px) that turns OFF completely on smooth fillets."""
    valid_geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not valid_geoms:
        return np.full((2, height, width), -1.0, dtype=np.float16)
    u = unary_union(valid_geoms)
    if u.is_empty:
        return np.full((2, height, width), -1.0, dtype=np.float16)

    polys = list(u.geoms) if hasattr(u, 'geoms') else [u]
    y, x = np.mgrid[:height, :width]
    queries = np.column_stack((x.ravel() + 0.5, y.ravel() + 0.5))

    inside_all = np.zeros(len(queries), dtype=bool)
    first, second, corners = [], [], []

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
            for idx in np.where(angs >= corner_thresh_deg)[0]:
                corners.append((a_v[idx], min(1.5, float(angs[idx]) / 90.0)))

    if not first:
        return np.full((2, height, width), -1.0, dtype=np.float16)

    first_arr, second_arr = np.asarray(first, float), np.asarray(second, float)
    tree = cKDTree((first_arr + second_arr) / 2.0)
    _, indices = tree.query(queries, k=min(4, len(first_arr)), workers=1)
    if indices.ndim == 1:
        indices = indices[:, None]
    pa, pb = first_arr[indices], second_arr[indices]
    direction = pb - pa
    delta = queries[:, None] - pa
    denom = np.sum(direction * direction, axis=2)
    t = np.clip(np.divide(np.sum(delta * direction, axis=2), denom, out=np.zeros_like(denom), where=denom > 1e-12), 0.0, 1.0)
    distance = np.sqrt(np.min(np.sum((delta - t[:, :, None] * direction) ** 2, axis=2), axis=1))
    sdf = np.clip(distance * np.where(inside_all, 1.0, -1.0) / DISTANCE_SCALE, -1.0, 1.0).reshape(height, width)

    if corners:
        c_pts = np.array([c[0] for c in corners])
        c_str = np.array([c[1] for c in corners])
        d_c, idx_c = cKDTree(c_pts).query(queries, workers=1)
        corner_map = (c_str[idx_c] * np.exp(-(d_c ** 2) / (2.0 * corner_sigma ** 2))).reshape(height, width)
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
    elif mode == 'soft_scan':
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=width, output_height=height)
        im = Image.open(io.BytesIO(png)).convert('L').filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.35, 0.70))))
        arr = np.asarray(im, dtype=np.float32)
        gain = float(rng.uniform(0.88, 1.0))
        arr = np.clip(255.0 - (255.0 - arr) * gain, 0.0, 255.0).astype(np.uint8)
        im = Image.fromarray(arr, mode='L')
    else:
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=width, output_height=height)
        im = Image.open(io.BytesIO(png)).convert('L').filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.20, 0.45))))
    ink = 1.0 - np.asarray(im, dtype=np.float32) / 255.0
    return np.stack((ink, signed_distance_256(ink))).astype(np.float16)


def _render_clean_mask(svg, width, height):
    png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=width, output_height=height)
    arr = 1.0 - np.asarray(Image.open(io.BytesIO(png)).convert('L'), dtype=np.float32) / 255.0
    return arr >= 0.5


def build_v9_prim_job(kind, modes_sharp, modes_fillet, seed):
    rng = random.Random(seed)
    pair_s, pair_f = sample_v9_primitive_pair(kind, rng, size=SIZE)
    out = []
    for sub_cat, pair, modes in (('v9_sharp_contrast', pair_s, modes_sharp), ('v9_micro_fillet', pair_f, modes_fillet)):
        if pair is None or pair[0] is None or not pair[1]:
            continue
        geom, cmd = pair
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">\n'
            f'<rect width="{SIZE}" height="{SIZE}" fill="white"/>\n'
            f'<path fill="black" fill-rule="evenodd" d="{cmd}"/>\n</svg>\n'
        )
        yw = union_sdf_and_corners_v9([geom], SIZE, SIZE)
        gt_mask = yw[0] > 0
        ir = float(gt_mask.mean())
        if ir < 0.01 or ir > 0.72:
            continue
        clean_m = _render_clean_mask(svg, SIZE, SIZE)
        inter = np.count_nonzero(clean_m & gt_mask)
        union = np.count_nonzero(clean_m | gt_mask)
        if union == 0 or (inter / union) < 0.90:
            continue
        xs = [render_degraded(svg, SIZE, SIZE, m, rng) for m in modes]
        out.append((xs, yw, sub_cat))
    return out


def build_v9_font_job(font_path, font_number, text, target_height, zoom_crop, modes, cat, seed):
    rng = random.Random(seed)
    placements, (xmin, ymin, xmax, ymax) = shape_text_runs(font_path, font_number, text, target_height, 0.0, 0.0, False)
    if not placements:
        return []
    bw, bh = xmax - xmin, ymax - ymin
    if bw < 6.0 or bh < 6.0:
        return []

    if zoom_crop:
        pad = 24.0
        cw = min(768, max(SIZE, int(math.ceil(bw + 2 * pad))))
        ch = min(768, max(SIZE, int(math.ceil(bh + 2 * pad))))
        fit_scale = min(1.0, (cw - 20.0) / bw, (ch - 20.0) / bh)
        tx, ty = (cw - bw * fit_scale) / 2.0 - xmin * fit_scale, (ch - bh * fit_scale) / 2.0 - ymin * fit_scale
        geoms, cmds = draw_ultrafine_placements(font_path, font_number, placements, fit_scale, tx, ty)
        if not geoms:
            return []
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">\n'
            f'<rect width="{cw}" height="{ch}" fill="white"/>\n'
            '<path fill="black" fill-rule="nonzero" d="' + ' '.join(cmds) + '"/>\n</svg>\n'
        )
        clean_big = _render_clean_mask(svg, cw, ch)
        gy, gx = np.gradient(clean_big.astype(np.float32))
        edge_pts = np.argwhere((gx * gx + gy * gy) > 0.1)
        if len(edge_pts) < 40:
            return []
        chosen = None
        for _ in range(14):
            pt = edge_pts[rng.randrange(len(edge_pts))]
            x0 = max(0, min(cw - SIZE, int(pt[1]) - SIZE // 2 + rng.randint(-32, 32)))
            y0 = max(0, min(ch - SIZE, int(pt[0]) - SIZE // 2 + rng.randint(-32, 32)))
            sub_m = clean_big[y0:y0 + SIZE, x0:x0 + SIZE]
            if 0.035 <= float(sub_m.mean()) <= 0.68:
                chosen = (x0, y0, sub_m)
                break
        if chosen is None:
            return []
        x0, y0, sub_clean = chosen
        clip_box = box(x0 - 2.0, y0 - 2.0, x0 + SIZE + 2.0, y0 + SIZE + 2.0)
        sub_geoms = [translate(g.intersection(clip_box), xoff=-x0, yoff=-y0) for g in geoms if not g.intersection(clip_box).is_empty]
        if not sub_geoms:
            return []
        yw = union_sdf_and_corners_v9(sub_geoms, SIZE, SIZE)
        gt_mask = yw[0] > 0
        inter, union = np.count_nonzero(sub_clean & gt_mask), np.count_nonzero(sub_clean | gt_mask)
        if union == 0 or (inter / union) < 0.89:
            return []
        return [([render_degraded(svg, cw, ch, m, rng)[:, y0:y0 + SIZE, x0:x0 + SIZE] for m in modes], yw, cat)]

    fit_scale = min(1.0, (SIZE - 20.0) / bw, (SIZE - 20.0) / bh)
    tx = (SIZE - bw * fit_scale) / 2.0 - xmin * fit_scale + rng.uniform(-16.0, 16.0)
    ty = (SIZE - bh * fit_scale) / 2.0 - ymin * fit_scale + rng.uniform(-14.0, 14.0)
    geoms, cmds = draw_ultrafine_placements(font_path, font_number, placements, fit_scale, tx, ty)
    if not geoms:
        return []
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">\n'
        f'<rect width="{SIZE}" height="{SIZE}" fill="white"/>\n'
        '<path fill="black" fill-rule="nonzero" d="' + ' '.join(cmds) + '"/>\n</svg>\n'
    )
    yw = union_sdf_and_corners_v9(geoms, SIZE, SIZE)
    gt_mask = yw[0] > 0
    if not (0.005 <= float(gt_mask.mean()) <= 0.72):
        return []
    clean_m = _render_clean_mask(svg, SIZE, SIZE)
    inter, union = np.count_nonzero(clean_m & gt_mask), np.count_nonzero(clean_m | gt_mask)
    if union == 0 or (inter / union) < 0.89:
        return []
    return [([render_degraded(svg, SIZE, SIZE, m, rng) for m in modes], yw, cat)]


def _worker_job(job):
    try:
        if job[0] == 'prim':
            return build_v9_prim_job(*job[1:])
        elif job[0] == 'font':
            return build_v9_font_job(*job[1:])
    except Exception:
        return []
    return []


def generate_v9_jobs(m_v8, m_v7, split_name, prim_count, font_count, seed):
    rng = random.Random(seed)
    prim_kinds = [
        'teardrop_cluster',
        'curved_hook_pair',
        'uroko_serif_tip',
        'outer_inner_fillet',
        'round_caps_and_dots',
        'bracketed_serif_inktrap',
        'rounded_counters',
    ]
    jobs = []
    for i in range(prim_count):
        kind = prim_kinds[i % len(prim_kinds)]
        ms = [rng.choice(['clean_256', 'subpixel_shift_aa']), rng.choice(['soft_scan', 'smooth_128'])]
        mf = [rng.choice(['clean_256', 'subpixel_shift_aa']), rng.choice(['soft_scan', 'smooth_128'])]
        jobs.append(('prim', kind, ms, mf, seed * 100000 + i))

    fonts = [e for e in m_v8 if e['split'] == split_name]
    for e7 in m_v7:
        if e7['split'] == split_name and e7['family'] in ('notoseriftc', 'notoserifsc', 'amiri', 'reemkufi'):
            fonts.append(e7)

    vi_chars = vietnamese_calligraphy_chars()
    cjk_all = CJK_SIMPLE + CJK_MEDIUM + CJK_DENSE
    cov = {}
    for e in fonts:
        b = get_font_bundle(e['path'], e.get('font_number', 0))
        cmap = b['cmap']
        cov[e['id']] = {
            'cjk': [c for c in cjk_all if ord(c) in cmap],
            'cjk_phrases': [p for p in CJK_PHRASES if all(ord(c) in cmap for c in p)],
            'arab_words': [w for w in ARABIC_WORDS if all((c.isspace() or ord(c) in cmap) for c in w)],
            'lat_chars': [c for c in vi_chars if ord(c) in cmap],
            'lat_words': [w for w in LATIN_CALLIG_WORDS if all((c.isspace() or ord(c) in cmap) for c in w)],
        }

    for i in range(font_count):
        fe = fonts[i % len(fonts)]
        c = cov[fe['id']]
        cat = 'v9_cjk_serif' if ('cjk' in fe['category']) else ('v9_arab_round' if 'arab' in fe['category'] else 'v9_lat_serif_round')
        if c['cjk'] and (not c['lat_words'] or i % 2 == 0):
            zoom = (i % 3 != 0)
            txt = rng.choice(c['cjk_phrases']) if (zoom and c['cjk_phrases'] and i % 4 == 0) else (''.join(rng.choices(c['cjk'], k=rng.choice([1, 2]))) if zoom else rng.choice(c['cjk']))
            h = float(rng.uniform(250.0, 460.0)) if zoom else float(rng.uniform(145.0, 220.0))
        elif c['arab_words'] and (fe['arabic'] > 30):
            zoom = (i % 2 == 0)
            txt = rng.choice(c['arab_words'])
            h = float(rng.uniform(220.0, 380.0)) if zoom else float(rng.uniform(125.0, 200.0))
        else:
            zoom = (i % 3 != 0)
            if c['lat_words'] and i % 4 != 0:
                txt = rng.choice(c['lat_words'])
                h = float(rng.uniform(210.0, 360.0)) if zoom else float(rng.uniform(115.0, 195.0))
            elif c['lat_chars']:
                txt = ''.join(rng.choices(c['lat_chars'], k=rng.choice([1, 2])))
                h, zoom = float(rng.uniform(155.0, 225.0)), False
            else:
                continue
        modes = [rng.choice(['clean_256', 'subpixel_shift_aa']), rng.choice(['soft_scan', 'smooth_128', 'mid_96'])]
        jobs.append(('font', fe['path'], fe.get('font_number', 0), txt, h, zoom, modes, cat, seed * 100000 + 50000 + i))
    return jobs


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


def materialize_split(out_dir: Path, split_name: str, jobs: list, workers: int = 12):
    t0 = time.monotonic()
    shard_dir = out_dir / f'_shards_{split_name}'
    shard_dir.mkdir(parents=True, exist_ok=True)
    x_shards, yw_shards, idx_parts, cats_all = [], [], [], []
    yw_cursor, shard_id, done, total_new = 0, 0, 0, 0
    c_x, c_yw, c_idx = [], [], []

    def flush():
        nonlocal shard_id, total_new
        if c_x:
            total_new += len(c_x)
            sp_x = shard_dir / f'x_{shard_id:04d}.npy'
            np.save(sp_x, np.asarray(c_x, dtype=np.float16))
            x_shards.append((sp_x, len(c_x)))
            c_x.clear()
        if c_yw:
            sp_y = shard_dir / f'yw_{shard_id:04d}.npy'
            np.save(sp_y, np.asarray(c_yw, dtype=np.float16))
            yw_shards.append((sp_y, len(c_yw)))
            c_yw.clear()
        if c_idx:
            idx_parts.append(np.asarray(c_idx, dtype=np.int64))
            c_idx.clear()
        shard_id += 1

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for items in pool.map(_worker_job, jobs, chunksize=8):
            done += 1
            if done % 500 == 0:
                print(f'[{split_name}] processed {done}/{len(jobs)} jobs -> {total_new + len(c_x)} images', flush=True)
            for xs, yw, cat in items:
                for xi in xs:
                    c_x.append(xi)
                    c_idx.append(yw_cursor)
                    cats_all.append(cat)
                c_yw.append(yw)
                yw_cursor += 1
            if len(c_x) >= 1200 or len(c_yw) >= 1000:
                flush()
    flush()

    n_x = _merge_npy_shards(x_shards, out_dir / f'{split_name}_x.npy', np.float16, (2, SIZE, SIZE))
    n_yw = _merge_npy_shards(yw_shards, out_dir / f'{split_name}_yw.npy', np.float16, (2, SIZE, SIZE))
    try:
        shard_dir.rmdir()
    except OSError:
        pass
    all_idx = np.concatenate(idx_parts, axis=0)
    np.save(out_dir / f'{split_name}_indices.npy', all_idx)
    (out_dir / f'{split_name}_cats.json').write_text(json.dumps(cats_all), encoding='utf-8')
    cat_counts = {}
    for c in cats_all:
        cat_counts[c] = cat_counts.get(c, 0) + 1
    info = {'split': split_name, 'images': int(n_x), 'targets': int(n_yw), 'category_counts': cat_counts, 'seconds': round(time.monotonic() - t0, 2)}
    print(f'SAVED {split_name}:', json.dumps(info), flush=True)
    return info


def main():
    m_v8 = json.loads(Path(r'D:\glyph_vector\v8_fonts\font_manifest_v8.json').read_text(encoding='utf-8'))
    m_v7 = json.loads(Path(r'D:\glyph_vector\v7_fonts\font_manifest_expanded.json').read_text(encoding='utf-8'))
    out_dir = Path(r'D:\glyph_vector\v9_multi\data_cache')
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = 12

    train_jobs = generate_v9_jobs(m_v8, m_v7, 'train', prim_count=1400, font_count=2000, seed=911)
    val_jobs = generate_v9_jobs(m_v8, m_v7, 'val', prim_count=140, font_count=220, seed=912)
    test_jobs = generate_v9_jobs(m_v8, m_v7, 'test', prim_count=105, font_count=160, seed=913)
    print(f'Planned V9 hard jobs -> train={len(train_jobs)}, val={len(val_jobs)}, test={len(test_jobs)}', flush=True)

    summary = {
        'train': materialize_split(out_dir, 'train', train_jobs, workers=workers),
        'val': materialize_split(out_dir, 'val', val_jobs, workers=workers),
        'test': materialize_split(out_dir, 'test', test_jobs, workers=workers),
    }
    (out_dir / 'prep_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('ALL V9 HARD DATA DONE!', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
