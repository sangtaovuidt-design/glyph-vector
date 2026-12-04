"""Prepare V13 GeoPrim dataset: exact SVG vector -> subpixel raster + exact analytical SDF & corner heatmaps across H/V/slanted strokes, rects/trapezoids, circles/ellipses/arcs, polygons/arrows & compound icons."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import argparse
import io
import json
import math
import multiprocessing as mp
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import Polygon

V12_DIR = str(Path(__file__).resolve().parent.parent / 'v12_multi')
if V12_DIR not in sys.path:
    sys.path.insert(0, V12_DIR)
V13_DIR = str(Path(__file__).resolve().parent)
if V13_DIR not in sys.path:
    sys.path.insert(0, V13_DIR)

from geoprim_primitives import sample_geoprim_sample  # noqa: E402
from input_clean_v13 import clean_monochrome_array_v13  # noqa: E402
from prepare_v12_data import (  # noqa: E402
    SIZE,
    _jpeg_roundtrip,
    _merge_npy_shards,
    _render_clean_mask,
    signed_distance_256,
    union_sdf_and_corners_v9,
)

CATEGORIES = [
    'geo_lines_angles',
    'geo_rects_frames',
    'geo_circles_ellipses',
    'geo_polygons_arrows',
    'geo_icons_compound',
]


def _subdivide_ring(coords, max_step=3.5):
    pts = np.asarray(coords, dtype=float)
    if len(pts) < 2:
        return coords
    out = []
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        d = float(np.linalg.norm(p1 - p0))
        n = max(1, int(math.ceil(d / max_step)))
        for k in range(n):
            t = k / n
            pt = (1.0 - t) * p0 + t * p1
            out.append((float(pt[0]), float(pt[1])))
    out.append((float(pts[-1, 0]), float(pts[-1, 1])))
    return out


def _subdivide_geom(geom, max_step=3.5):
    polys = list(geom.geoms) if hasattr(geom, 'geoms') else [geom]
    out = []
    for p in polys:
        if p.geom_type != 'Polygon' or p.area < 0.25:
            continue
        ext = _subdivide_ring(p.exterior.coords, max_step=max_step)
        holes = [_subdivide_ring(hr.coords, max_step=max_step) for hr in p.interiors]
        sp = Polygon(ext, holes)
        if not sp.is_empty:
            out.append(sp)
    return out


def degrade_geoprim(svg, width, height, mode, rng):
    """Monochrome raster degradation mixing crisp SVG, AI haze + pre-clean, bicubic/Lanczos staircase, and mild JPEG."""
    if mode == 'clean_256':
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=width, output_height=height)
        arr = np.asarray(Image.open(io.BytesIO(png)).convert('L'), dtype=np.float32)
    elif mode == 'soft_bicubic_up':
        factor = float(rng.uniform(0.38, 0.80))
        nw, nh = max(28, round(width * factor)), max(28, round(height * factor))
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=nw, output_height=nh)
        im = Image.open(io.BytesIO(png)).convert('L').resize((width, height), Image.Resampling.BICUBIC)
        if rng.random() < 0.5:
            im = im.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.25, 0.55))))
        arr = np.asarray(im, dtype=np.float32)
        if rng.random() < 0.5:
            arr = clean_monochrome_array_v13(arr).astype(np.float32)
    elif mode == 'ai_haze_clean':
        factor = float(rng.uniform(0.45, 0.82))
        nw, nh = max(32, round(width * factor)), max(32, round(height * factor))
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=nw, output_height=nh)
        im = Image.open(io.BytesIO(png)).convert('L').resize((width, height), Image.Resampling.LANCZOS)
        raw = np.asarray(im, dtype=np.float32)
        black_lo = float(rng.uniform(4.0, 11.0))
        white_hi = float(rng.uniform(244.0, 251.0))
        hazy = np.clip(black_lo + (white_hi - black_lo) * (raw / 255.0), 0.0, 255.0).astype(np.uint8)
        arr = clean_monochrome_array_v13(hazy).astype(np.float32) if rng.random() < 0.70 else hazy.astype(np.float32)
    elif mode == 'jpeg_staircase_up':
        factor = float(rng.uniform(0.34, 0.64))
        nw, nh = max(24, round(width * factor)), max(24, round(height * factor))
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=nw, output_height=nh)
        im_low = _jpeg_roundtrip(Image.open(io.BytesIO(png)).convert('L'), rng.randint(70, 92))
        im = im_low.resize((width, height), rng.choice([Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]))
        arr = clean_monochrome_array_v13(np.asarray(im, dtype=np.uint8)).astype(np.float32)
    else:  # crisp_blur
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=width, output_height=height)
        im = Image.open(io.BytesIO(png)).convert('L').filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.30, 0.75))))
        arr = np.asarray(im, dtype=np.float32)

    ink = 1.0 - np.clip(arr, 0.0, 255.0) / 255.0
    return np.stack((ink, signed_distance_256(ink))).astype(np.float16)


def _pick_modes(rng):
    m1 = rng.choices(['clean_256', 'ai_haze_clean', 'soft_bicubic_up'], weights=[0.42, 0.32, 0.26], k=1)[0]
    m2 = rng.choices(['ai_haze_clean', 'soft_bicubic_up', 'jpeg_staircase_up', 'crisp_blur'], weights=[0.35, 0.30, 0.20, 0.15], k=1)[0]
    return [m1, m2]


def _worker_geoprim(job):
    cat, seed = job
    for attempt in range(4):
        rng = random.Random(seed * 13 + attempt)
        geom, svg, _ = sample_geoprim_sample(cat, rng, size=SIZE)
        if geom is None or svg is None:
            continue
        sub_geoms = _subdivide_geom(geom, max_step=3.5)
        if not sub_geoms:
            continue
        yw = union_sdf_and_corners_v9(sub_geoms, SIZE, SIZE)
        gt_mask = yw[0] > 0
        area_frac = float(gt_mask.mean())
        if not (0.015 <= area_frac <= 0.94):
            continue
        clean_m = _render_clean_mask(svg, SIZE, SIZE)
        inter = np.count_nonzero(clean_m & gt_mask)
        union = np.count_nonzero(clean_m | gt_mask)
        if union == 0 or (inter / union) < 0.94:
            continue
        xs = [degrade_geoprim(svg, SIZE, SIZE, mode, rng) for mode in _pick_modes(rng)]
        return [(xs, yw, cat)]
    return []


def build_jobs(n_per_cat, base_seed):
    jobs = []
    s = base_seed
    for c in CATEGORIES:
        for _ in range(n_per_cat):
            jobs.append((c, s))
            s += 1
    rng = random.Random(base_seed + 9999)
    rng.shuffle(jobs)
    return jobs


def build_split(out_dir: Path, split_name: str, jobs, workers: int):
    t0 = time.monotonic()
    shard_dir = out_dir / f'_shards_{split_name}'
    shard_dir.mkdir(parents=True, exist_ok=True)
    c_x, c_yw, c_idx, cats_all = [], [], [], []
    x_shards, yw_shards, idx_parts = [], [], []
    yw_cursor = shard_id = total_new = done = 0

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
        for items in pool.map(_worker_geoprim, jobs, chunksize=8):
            done += 1
            if done % 300 == 0:
                print(f'[{split_name}] {done}/{len(jobs)} jobs -> {total_new + len(c_x)} images', flush=True)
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


def save_qc_grid(jobs, out_png: Path, per_cat=3):
    rows = []
    for cat in CATEGORIES:
        sub = [j for j in jobs if j[0] == cat]
        cnt = 0
        for job in sub:
            items = _worker_geoprim(job)
            if items:
                xs, yw, c = items[0]
                rows.append((xs[0], xs[1], yw, c))
                cnt += 1
                if cnt >= per_cat:
                    break
    cell = 192
    canvas = Image.new('RGB', (cell * 4, cell * len(rows)), (240, 240, 240))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (x0, x1, yw, cat) in enumerate(rows):
        p0 = Image.fromarray((np.clip(1.0 - x0[0].astype(np.float32), 0.0, 1.0) * 255).astype(np.uint8)).convert('RGB').resize((cell, cell), Image.Resampling.NEAREST)
        p1 = Image.fromarray((np.clip(1.0 - x1[0].astype(np.float32), 0.0, 1.0) * 255).astype(np.uint8)).convert('RGB').resize((cell, cell), Image.Resampling.NEAREST)
        gt = np.where(yw[0].astype(np.float32) > 0.0, 0.0, 1.0)
        p_gt = Image.fromarray((gt * 255).astype(np.uint8)).convert('RGB').resize((cell, cell), Image.Resampling.NEAREST)
        corn = np.clip(yw[1].astype(np.float32), 0.0, 1.0)
        ov = np.asarray(p_gt, dtype=np.float32).copy()
        c_res = np.asarray(Image.fromarray((corn * 255).astype(np.uint8)).resize((cell, cell), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        ov[:, :, 0] = np.clip(ov[:, :, 0] + c_res * 230.0, 0, 255)
        ov[:, :, 1] = np.clip(ov[:, :, 1] * (1.0 - 0.75 * c_res), 0, 255)
        ov[:, :, 2] = np.clip(ov[:, :, 2] * (1.0 - 0.75 * c_res), 0, 255)
        y_off = r_idx * cell
        canvas.paste(p0, (0, y_off))
        canvas.paste(p1, (cell, y_off))
        canvas.paste(p_gt, (cell * 2, y_off))
        canvas.paste(Image.fromarray(ov.astype(np.uint8)), (cell * 3, y_off))
        draw.text((4, y_off + 4), cat, fill=(220, 30, 30))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f'Saved QC grid {out_png} ({canvas.size})', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path(r'D:\glyph_vector\v13_multi\data_cache_geoprim'))
    parser.add_argument('--train-per-cat', type=int, default=650)
    parser.add_argument('--val-per-cat', type=int, default=70)
    parser.add_argument('--test-per-cat', type=int, default=70)
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    train_jobs = build_jobs(args.train_per_cat, 10000)
    val_jobs = build_jobs(args.val_per_cat, 200000)
    test_jobs = build_jobs(args.test_per_cat, 300000)

    save_qc_grid(val_jobs, args.out / 'qc_geoprim_grid.png', per_cat=3)
    meta = {
        'train': build_split(args.out, 'train', train_jobs, args.workers),
        'val': build_split(args.out, 'val', val_jobs, args.workers),
        'test': build_split(args.out, 'test', test_jobs, args.workers),
    }
    (args.out / 'geoprim_meta.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
