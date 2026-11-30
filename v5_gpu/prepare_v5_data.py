"""Prepare 256x256 dataset with original fonts, 14-deg vector-sheared Italic variants, real Windows Italic fonts, and corner weight maps."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import io
import json
import math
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
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.spatial import cKDTree

SIZE = 256
PADDING = 24
DISTANCE_SCALE = 12.0
VARIANTS = ('clean_256', 'smooth_128', 'pixelated_64')


def alphabet():
    chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    for base in 'aăâeêioôơuưyAĂÂEÊIOÔƠUƯY':
        for mark in ('', '\u0300', '\u0301', '\u0309', '\u0303', '\u0323'):
            chars += unicodedata.normalize('NFC', base + mark)
    return list(dict.fromkeys(chars + 'đĐ'))


class CommandPen(BasePen):
    def __init__(self, glyph_set):
        super().__init__(glyph_set)
        self.commands = []

    def add(self, op, *points):
        self.commands.append({'op': op, 'values': [round(float(v), 6) for p in points for v in p]})

    def _moveTo(self, p): self.add('M', p)
    def _lineTo(self, p): self.add('L', p)
    def _curveToOne(self, p1, p2, p3): self.add('C', p1, p2, p3)
    def _qCurveToOne(self, p1, p2): self.add('Q', p1, p2)
    def _closePath(self): self.add('Z')
    def _endPath(self): raise ValueError('Unexpected open contour in font glyph')


def path_data(commands):
    return ' '.join(
        c['op'] + ' '.join(format(v, '.6f').rstrip('0').rstrip('.') or '0' for v in c['values'])
        for c in commands
    )


def svg_document(commands):
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">\n'
        '<rect width="256" height="256" fill="white"/>\n'
        f'<path fill="black" fill-rule="nonzero" d="{path_data(commands)}"/>\n</svg>\n'
    )


def signed_distance_256(ink):
    ink = np.asarray(ink, dtype=np.float32)
    mask = ink >= 0.5
    distance = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
    distance = distance - np.sign(distance) * 0.5 + ink - mask.astype(np.float32)
    return np.clip(distance / DISTANCE_SCALE, -1.0, 1.0).astype(np.float32)


def preprocess_256(image):
    image = ImageOps.exif_transpose(image).convert('RGBA')
    white = Image.new('RGBA', image.size, (255, 255, 255, 255))
    white.alpha_composite(image)
    gray = white.convert('RGB').convert('L')
    if gray.size != (SIZE, SIZE):
        gray = gray.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    ink = 1.0 - np.asarray(gray, dtype=np.float32) / 255.0
    return np.stack((ink, signed_distance_256(ink))).astype(np.float16)


def shear_commands(commands, angle_deg=14.0):
    """Apply horizontal italic shear in 256x256 SVG coordinates and re-fit inside [24..232]."""
    k = math.tan(math.radians(angle_deg))
    pts = []
    for c in commands:
        if c['values']:
            arr = np.array(c['values'], dtype=float).reshape(-1, 2)
            arr[:, 0] = arr[:, 0] + (128.0 - arr[:, 1]) * k
            pts.append(arr)
    all_pts = np.vstack(pts)
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    scale = (SIZE - 2 * PADDING) / max(1e-6, xmax - xmin, ymax - ymin)
    tx = (SIZE - scale * (xmax - xmin)) / 2.0 - scale * xmin
    ty = (SIZE - scale * (ymax - ymin)) / 2.0 - scale * ymin
    out = []
    for c in commands:
        if not c['values']:
            out.append({'op': c['op'], 'values': []})
            continue
        arr = np.array(c['values'], dtype=float).reshape(-1, 2)
        arr[:, 0] = arr[:, 0] + (128.0 - arr[:, 1]) * k
        arr[:, 0] = arr[:, 0] * scale + tx
        arr[:, 1] = arr[:, 1] * scale + ty
        out.append({'op': c['op'], 'values': [round(float(v), 6) for v in arr.ravel()]})
    return out


def outline_contours_and_corners(commands):
    """Sample dense contour points and extract sharp corner vertices directly from vector commands."""
    contours = []
    corners = []
    current = []
    segs = []
    point = None
    start = None

    def _unit(v):
        n = np.linalg.norm(v)
        return v / n if n > 1e-10 else np.zeros_like(v)

    def _seg_tangents(op, p0, vals):
        if op == 'L':
            d = _unit(vals[0] - p0)
            return d, d
        if op == 'Q':
            d0 = _unit(vals[0] - p0)
            if np.linalg.norm(d0) < 1e-8:
                d0 = _unit(vals[1] - p0)
            d1 = _unit(vals[1] - vals[0])
            if np.linalg.norm(d1) < 1e-8:
                d1 = _unit(vals[1] - p0)
            return d0, d1
        d0 = _unit(vals[0] - p0)
        if np.linalg.norm(d0) < 1e-8:
            d0 = _unit(vals[1] - p0)
        if np.linalg.norm(d0) < 1e-8:
            d0 = _unit(vals[2] - p0)
        d1 = _unit(vals[2] - vals[1])
        if np.linalg.norm(d1) < 1e-8:
            d1 = _unit(vals[2] - vals[0])
        if np.linalg.norm(d1) < 1e-8:
            d1 = _unit(vals[2] - p0)
        return d0, d1

    for command in commands:
        op = command['op']
        values = np.array(command['values'], dtype=float).reshape(-1, 2) if command['values'] else np.empty((0, 2))
        if op == 'M':
            point = values[0]
            start = point.copy()
            current = [point.copy()]
            segs = []
        elif op in ('L', 'Q', 'C'):
            if np.linalg.norm(values[-1] - point) > 1e-8 or op != 'L':
                t_start, t_end = _seg_tangents(op, point, values)
                if np.linalg.norm(t_start) > 1e-8:
                    segs.append((point.copy(), values[-1].copy(), t_start, t_end))
            controls = np.vstack((point, values))
            length = np.linalg.norm(np.diff(controls, axis=0), axis=1).sum()
            count = max(2, int(math.ceil(length / 0.35)) + 1)
            t = np.linspace(0, 1, count)[:, None]
            if op == 'L':
                points = (1 - t) * point + t * values[0]
            elif op == 'Q':
                points = (1 - t) ** 2 * point + 2 * (1 - t) * t * values[0] + t * t * values[1]
            else:
                points = (1 - t) ** 3 * point + 3 * (1 - t) ** 2 * t * values[0] + 3 * (1 - t) * t * t * values[1] + t ** 3 * values[2]
            current.extend(points[1:])
            point = values[-1]
        elif op == 'Z':
            if np.linalg.norm(point - start) > 1e-6:
                d = _unit(start - point)
                segs.append((point.copy(), start.copy(), d, d))
                count = max(2, int(math.ceil(np.linalg.norm(point - start) / 0.35)) + 1)
                current.extend(np.linspace(point, start, count)[1:])
            elif len(current) > 0 and np.linalg.norm(np.asarray(current)[-1] - start) > 1e-10:
                current.append(start.copy())
            if len(segs) >= 2:
                for i in range(len(segs)):
                    prev_s = segs[i - 1]
                    curr_s = segs[i]
                    ang = math.degrees(math.acos(float(np.clip(prev_s[3] @ curr_s[2], -1.0, 1.0))))
                    if ang >= 25.0:
                        corners.append((curr_s[0], min(1.5, ang / 90.0)))
            contours.append(np.array(current))
            current = []
            segs = []
    return contours, corners


def geometric_sdf_and_corners_256(commands):
    contours, corners = outline_contours_and_corners(commands)
    y, x = np.mgrid[:SIZE, :SIZE]
    queries = np.column_stack((x.ravel() + 0.5, y.ravel() + 0.5))
    winding = np.zeros(len(queries), dtype=np.int16)
    first, second = [], []
    for contour in contours:
        if len(contour) < 3:
            continue
        if np.linalg.norm(contour[0] - contour[-1]) > 1e-10:
            contour = np.vstack((contour, contour[0]))
        area = np.sum(contour[:-1, 0] * contour[1:, 1] - contour[1:, 0] * contour[:-1, 1]) / 2.0
        inside = PolygonPath(contour, closed=True).contains_points(queries)
        winding += inside.astype(np.int16) * (1 if area > 0 else -1)
        a, b = contour[:-1], contour[1:]
        valid = np.linalg.norm(b - a, axis=1) > 1e-10
        first.extend(a[valid])
        second.extend(b[valid])
    first, second = np.array(first), np.array(second)
    centers = (first + second) / 2.0
    tree = cKDTree(centers)
    _, indices = tree.query(queries, k=min(4, len(centers)), workers=1)
    if indices.ndim == 1:
        indices = indices[:, None]
    a, b = first[indices], second[indices]
    direction = b - a
    delta = queries[:, None] - a
    denom = np.sum(direction * direction, axis=2)
    t = np.clip(np.divide(np.sum(delta * direction, axis=2), denom, out=np.zeros_like(denom), where=denom > 1e-12), 0.0, 1.0)
    distance = np.sqrt(np.min(np.sum((delta - t[:, :, None] * direction) ** 2, axis=2), axis=1))
    sign = np.where(winding != 0, 1.0, -1.0)
    sdf = np.clip(distance * sign / DISTANCE_SCALE, -1.0, 1.0).reshape(SIZE, SIZE)

    if corners:
        c_pts = np.array([c[0] for c in corners])
        c_str = np.array([c[1] for c in corners])
        c_tree = cKDTree(c_pts)
        d_c, idx_c = c_tree.query(queries, workers=1)
        corner_map = (c_str[idx_c] * np.exp(-(d_c ** 2) / (2.0 * 3.0 ** 2))).reshape(SIZE, SIZE)
    else:
        corner_map = np.zeros((SIZE, SIZE), dtype=np.float32)

    return np.stack((sdf, corner_map)).astype(np.float16)


def _worker_render_and_preprocess(job):
    svg, commands, variants = job
    x_list = []
    for variant, native_size in zip(VARIANTS, (256, 128, 64)):
        if variant not in variants:
            continue
        png = cairosvg.svg2png(bytestring=svg.encode('utf-8'), output_width=native_size, output_height=native_size)
        im = Image.open(io.BytesIO(png)).convert('L')
        if native_size != SIZE:
            resample = Image.Resampling.BILINEAR if native_size == 128 else Image.Resampling.NEAREST
            im = im.resize((SIZE, SIZE), resample)
        x_list.append(preprocess_256(im))
    yw = geometric_sdf_and_corners_256(commands)
    return x_list, yw


def _worker_existing_x(img_path):
    with Image.open(img_path) as im:
        return preprocess_256(im)


def _worker_existing_yw(label_path):
    data = json.loads(Path(label_path).read_text(encoding='utf-8'))
    return geometric_sdf_and_corners_256(data['commands'])


def extract_windows_italic_fonts(out_dir):
    specs = [
        ('times_italic', r'C:\Windows\Fonts\timesi.ttf', 'train'),
        ('times_bold_italic', r'C:\Windows\Fonts\timesbi.ttf', 'train'),
        ('palatino_italic', r'C:\Windows\Fonts\palai.ttf', 'train'),
        ('montserrat_italic', r'C:\Windows\Fonts\Montserrat-Italic.ttf', 'train'),
        ('cambria_italic', r'C:\Windows\Fonts\cambriai.ttf', 'val_italic'),
        ('merriweather_italic', r'C:\Windows\Fonts\Merriweather-Italic-VariableFont_opsz,wdth,wght.ttf', 'val_italic'),
    ]
    chars = alphabet()
    records = {'train': [], 'val_italic': []}
    for font_id, font_path, split in specs:
        font = TTFont(font_path)
        gs = font.getGlyphSet()
        cmap = font.getBestCmap()
        for c in chars:
            code = f'U{ord(c):04X}'
            gid = f'{font_id}__{code}'
            glyph = gs[cmap[ord(c)]]
            bp = BoundsPen(gs)
            glyph.draw(bp)
            xmin, ymin, xmax, ymax = bp.bounds
            scale = (SIZE - 2 * PADDING) / max(1e-6, xmax - xmin, ymax - ymin)
            tx = (SIZE - scale * (xmax - xmin)) / 2.0 - scale * xmin
            ty = (SIZE - scale * (ymax - ymin)) / 2.0 + scale * ymax
            pen = CommandPen(gs)
            glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, tx, ty)))
            cmds = pen.commands
            svg = svg_document(cmds)
            records[split].append((gid, font_id, c, svg, cmds))
        font.close()
        print(f'Extracted Windows font {font_id}: {len(chars)} glyphs -> {split}', flush=True)
    return records


def build_split_existing(dataset_root, out_dir, split_name, workers=12):
    manifest = dataset_root / 'metadata/qc_filtered' / split_name / 'manifest.jsonl'
    rows = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()]
    groups = list(dict.fromkeys(r['group_id'] for r in rows))
    group_index = {g: i for i, g in enumerate(groups)}
    labels = {r['group_id']: str(dataset_root / r['label']) for r in rows}

    x_arr = np.lib.format.open_memmap(out_dir / f'{split_name}_x.npy', mode='w+', dtype=np.float16, shape=(len(rows), 2, SIZE, SIZE))
    yw_arr = np.lib.format.open_memmap(out_dir / f'{split_name}_yw.npy', mode='w+', dtype=np.float16, shape=(len(groups), 2, SIZE, SIZE))
    indices = np.array([group_index[r['group_id']] for r in rows], dtype=np.int64)

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for i, res in enumerate(pool.map(_worker_existing_x, [str(dataset_root / r['image']) for r in rows], chunksize=32)):
            x_arr[i] = res
        for i, res in enumerate(pool.map(_worker_existing_yw, [labels[g] for g in groups], chunksize=16)):
            yw_arr[i] = res

    x_arr.flush()
    yw_arr.flush()
    np.save(out_dir / f'{split_name}_indices.npy', indices)
    (out_dir / f'{split_name}_rows.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
    print(f'Prepared existing {split_name}: {len(rows)} images, {len(groups)} targets', flush=True)
    return rows, groups


def main():
    t0 = time.monotonic()
    dataset_root = Path(r'D:\glyph_vector\glyph_vector_dataset')
    out_dir = Path(r'D:\glyph_vector\v5_gpu\data_cache')
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = 12

    # 1. Existing val and test (untouched splits for exact benchmarking)
    build_split_existing(dataset_root, out_dir, 'val', workers=workers)
    build_split_existing(dataset_root, out_dir, 'test', workers=workers)

    # 2. Existing train + sheared italic + real Windows italic fonts
    manifest_train = dataset_root / 'metadata/qc_filtered/train/manifest.jsonl'
    orig_train_rows = [json.loads(line) for line in manifest_train.read_text(encoding='utf-8').splitlines()]
    orig_groups = list(dict.fromkeys(r['group_id'] for r in orig_train_rows))
    orig_labels = {r['group_id']: str(dataset_root / r['label']) for r in orig_train_rows}

    # Build sheared italic jobs from unique train glyphs
    shear_jobs = []
    shear_meta = []
    for gid in orig_groups:
        lbl = json.loads(Path(orig_labels[gid]).read_text(encoding='utf-8'))
        sheared_cmds = shear_commands(lbl['commands'], angle_deg=14.0)
        shear_gid = f'{gid}__shear14'
        shear_jobs.append((svg_document(sheared_cmds), sheared_cmds, VARIANTS))
        shear_meta.append((shear_gid, lbl['font_id'] + '_shear14', lbl['character']))

    # Real Windows Italic fonts
    win_records = extract_windows_italic_fonts(out_dir)
    train_win_jobs = [(svg, cmds, VARIANTS) for _, _, _, svg, cmds in win_records['train']]
    val_it_jobs = [(svg, cmds, VARIANTS) for _, _, _, svg, cmds in win_records['val_italic']]

    # Save val_italic
    n_vi_groups = len(val_it_jobs)
    vi_x = np.lib.format.open_memmap(out_dir / 'val_italic_x.npy', mode='w+', dtype=np.float16, shape=(n_vi_groups * 3, 2, SIZE, SIZE))
    vi_yw = np.lib.format.open_memmap(out_dir / 'val_italic_yw.npy', mode='w+', dtype=np.float16, shape=(n_vi_groups, 2, SIZE, SIZE))
    vi_indices = np.repeat(np.arange(n_vi_groups, dtype=np.int64), 3)
    vi_rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for gi, ((x_list, yw), (gid, fid, ch, _, _)) in enumerate(zip(pool.map(_worker_render_and_preprocess, val_it_jobs, chunksize=8), win_records['val_italic'])):
            vi_yw[gi] = yw
            for vi, (variant, x_item) in enumerate(zip(VARIANTS, x_list)):
                idx = gi * 3 + vi
                vi_x[idx] = x_item
                vi_rows.append({'sample_id': f'{gid}__{variant}', 'group_id': gid, 'font_id': fid, 'character': ch, 'variant': variant})
    vi_x.flush()
    vi_yw.flush()
    np.save(out_dir / 'val_italic_indices.npy', vi_indices)
    (out_dir / 'val_italic_rows.json').write_text(json.dumps(vi_rows, ensure_ascii=False), encoding='utf-8')
    print(f'Prepared val_italic: {len(vi_rows)} images, {n_vi_groups} targets', flush=True)

    # Save combined train (orig + shear14 + windows train italic)
    n_orig_img = len(orig_train_rows)
    n_shear_img = len(shear_jobs) * 3
    n_win_img = len(train_win_jobs) * 3
    total_train_img = n_orig_img + n_shear_img + n_win_img
    total_train_grp = len(orig_groups) + len(shear_jobs) + len(train_win_jobs)

    tr_x = np.lib.format.open_memmap(out_dir / 'train_x.npy', mode='w+', dtype=np.float16, shape=(total_train_img, 2, SIZE, SIZE))
    tr_yw = np.lib.format.open_memmap(out_dir / 'train_yw.npy', mode='w+', dtype=np.float16, shape=(total_train_grp, 2, SIZE, SIZE))
    orig_g_idx = {g: i for i, g in enumerate(orig_groups)}
    indices_list = [orig_g_idx[r['group_id']] for r in orig_train_rows]

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for i, res in enumerate(pool.map(_worker_existing_x, [str(dataset_root / r['image']) for r in orig_train_rows], chunksize=32)):
            tr_x[i] = res
        for i, res in enumerate(pool.map(_worker_existing_yw, [orig_labels[g] for g in orig_groups], chunksize=16)):
            tr_yw[i] = res
        print('Loaded original train into combined train memmap', flush=True)

        img_cursor = n_orig_img
        grp_cursor = len(orig_groups)
        for x_list, yw in pool.map(_worker_render_and_preprocess, shear_jobs, chunksize=8):
            tr_yw[grp_cursor] = yw
            for x_item in x_list:
                tr_x[img_cursor] = x_item
                indices_list.append(grp_cursor)
                img_cursor += 1
            grp_cursor += 1
        print('Added sheared italic train glyphs:', len(shear_jobs), flush=True)

        for x_list, yw in pool.map(_worker_render_and_preprocess, train_win_jobs, chunksize=8):
            tr_yw[grp_cursor] = yw
            for x_item in x_list:
                tr_x[img_cursor] = x_item
                indices_list.append(grp_cursor)
                img_cursor += 1
            grp_cursor += 1
        print('Added Windows italic train glyphs:', len(train_win_jobs), flush=True)

    tr_x.flush()
    tr_yw.flush()
    np.save(out_dir / 'train_indices.npy', np.array(indices_list, dtype=np.int64))
    summary = {
        'size': SIZE,
        'distance_scale': DISTANCE_SCALE,
        'train_images': total_train_img,
        'train_groups': total_train_grp,
        'val_italic_images': len(vi_rows),
        'seconds': time.monotonic() - t0,
    }
    (out_dir / 'prep_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('DATA PREP DONE:', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
