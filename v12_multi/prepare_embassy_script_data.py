"""Prepare V12-ScriptEmbassy cache: Embassy BT / Copperplate calligraphy, high-contrast Bodoni serifs, and heavy Clarendon/Slab serifs."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.affinity import translate
from shapely.geometry import box

from prepare_v12_data import (
    SIZE,
    _merge_npy_shards,
    _render_clean_mask,
    degrade_v12,
    draw_ultrafine_placements,
    union_sdf_and_corners_v9,
)
from v7_shaping import get_font_bundle, shape_text_runs

WIN_FONTS = Path(r'C:\Windows\Fonts')
V7_LATIN = Path(r'D:\glyph_vector\v7_fonts\latin_callig')
V8_INST = Path(r'D:\glyph_vector\v8_fonts\instanced')
OFL = Path(r'D:\glyph_vector\hoc_huan_luyen\font_ofl')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hoc_huan_luyen' / 'cong_cu'))
from font_tu_so import chia_font, ghi_meta_jsonl  # noqa: E402

# MỘT danh sách font, không chia phần. Phần train/val/test do sổ font chung quyết (hoc_huan_luyen/so_font.json,
# BH-001/BH-013); font thiếu hoặc không hợp lệ thì dừng (BH-006). Bản r2 (07/12/2026): bỏ UTM Centur
# (khong_dung_cho_du_lieu_moi); Bodoni theo sổ về val; Clarendon/GeoSlab/EdwardianB/segoescb/.VnMonotype corsiva/
# Century751 theo sổ về train; thêm font val/test để mỗi loại mẫu có ít nhất 3 nhóm.
FONT_POOL = [
    # Connecting calligraphy
    (WIN_FONTS / 'Embassy BT.ttf', 'embassy_callig'),
    (WIN_FONTS / 'UTM EdwardianKT.ttf', 'embassy_callig'),
    (WIN_FONTS / 'UTM EdwardianB.ttf', 'embassy_callig'),
    (WIN_FONTS / 'UTM Scriptina KT.ttf', 'embassy_callig'),
    (WIN_FONTS / 'hlscriptibk2.TTF', 'embassy_callig'),
    (WIN_FONTS / 'UTM French Vanilla.ttf', 'embassy_callig'),
    (WIN_FONTS / 'Kaufmann BT.ttf', 'embassy_callig'),
    (WIN_FONTS / 'segoesc.ttf', 'embassy_callig'),
    (WIN_FONTS / 'segoescb.ttf', 'embassy_callig'),
    (WIN_FONTS / 'MTCORSVA.TTF', 'embassy_callig'),
    (WIN_FONTS / 'VnMonotype-corsiva-Italic.TTF', 'embassy_callig'),
    (WIN_FONTS / 'VnCommercial-Script-Italic.TTF', 'embassy_callig'),
    (WIN_FONTS / 'AnkeCalligraphthuphap.TTF', 'embassy_callig'),
    (WIN_FONTS / 'UTM Silk Script.ttf', 'embassy_callig'),
    (V7_LATIN / 'alexbrush/AlexBrush-Regular.ttf', 'embassy_callig'),
    (V7_LATIN / 'allura/Allura-Regular.ttf', 'embassy_callig'),
    (WIN_FONTS / 'UTM IsadoraR.ttf', 'embassy_callig'),
    (WIN_FONTS / 'UTM Brushtip-C.ttf', 'embassy_callig'),
    (V7_LATIN / 'marckscript/MarckScript-Regular.ttf', 'embassy_callig'),
    (V7_LATIN / 'sacramento/Sacramento-Regular.ttf', 'embassy_callig'),
    (WIN_FONTS / 'UTM Wedding K&T.ttf', 'embassy_callig'),
    # High-contrast modern serif
    (WIN_FONTS / 'Century751 No2 BT Bold.ttf', 'embassy_modern_serif'),
    (WIN_FONTS / 'Century751 BT Roman.ttf', 'embassy_modern_serif'),
    (V8_INST / 'playfairdisplay_PlayfairDisplay[wght]_w400.ttf', 'embassy_modern_serif'),
    (V8_INST / 'playfairdisplay_PlayfairDisplay[wght]_w700.ttf', 'embassy_modern_serif'),
    (OFL / 'prata' / 'Prata-Regular.ttf', 'embassy_modern_serif'),
    (WIN_FONTS / 'Bodoni Bd BT Bold.ttf', 'embassy_modern_serif'),
    (WIN_FONTS / 'Bodoni Bk BT Book.ttf', 'embassy_modern_serif'),
    (WIN_FONTS / 'Bodoni Bk BT Book Italic.ttf', 'embassy_modern_serif'),
    (WIN_FONTS / 'Bodoni Bd BT Bold Italic.ttf', 'embassy_modern_serif'),
    (OFL / 'abrilfatface' / 'AbrilFatface-Regular.ttf', 'embassy_modern_serif'),
    (OFL / 'dmserifdisplay' / 'DMSerifDisplay-Regular.ttf', 'embassy_modern_serif'),
    (WIN_FONTS / 'CENTURY.TTF', 'embassy_modern_serif'),
    (WIN_FONTS / 'UTM ClassizismAntiqua.ttf', 'embassy_modern_serif'),
    (WIN_FONTS / 'DeVinne Txt BT.ttf', 'embassy_modern_serif'),
    # Heavy slab / display
    (WIN_FONTS / 'Clarendon BT Bold.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'Clarendon Blk BT Black.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'Clarendon BT Roman.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'Clarendon Lt BT Light.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'GeoSlab703 Md BT Bold.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'GeoSlab703 Md BT Medium.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'UTM Rockwell.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'AlfaSlabOne-Regular.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'RobotoSlab-Black.ttf', 'embassy_slab_display'),
    (OFL / 'bitter' / 'instanced' / 'bitter_Bitter[wght]_w700.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'Schadow BT Bold.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'Bevan-Regular.ttf', 'embassy_slab_display'),
    (OFL / 'arvo' / 'Arvo-Bold.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'UTM Copperplate.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'UTM CopperplateB.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'News701 BT Bold.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'News706 BT Bold.ttf', 'embassy_slab_display'),
    (OFL / 'zillaslab' / 'ZillaSlab-Bold.ttf', 'embassy_slab_display'),
    (WIN_FONTS / 'EngraversGothic BT.ttf', 'embassy_slab_display'),
]

CHIA_FONT = chia_font(FONT_POOL, nguon='embassy', so_nhom_toi_thieu={'val': 3, 'test': 3})
EMBASSY_TRAIN_FONTS = CHIA_FONT.danh_sach('train')
EMBASSY_VAL_FONTS = CHIA_FONT.danh_sach('val')
EMBASSY_TEST_FONTS = CHIA_FONT.danh_sach('test')

SCRIPT_WORDS = [
    'QTFsdsadsx', 'sdasdsadsx', 'adsasdad', 'Signature', 'Exquisite',
    'Boulevard', 'Magnifique', 'Champagne', 'Chocolate', 'Strawberry',
    'Premium Quality', 'Handcrafted', 'Collection', 'Royal Reserve',
    'Elegance', 'Victoria', 'Original', 'Authentic', 'Masterpiece',
    'Flourishes', 'Typography', 'Vectorize', 'Sweetheart', 'Special Day',
]

DISPLAY_ALLCAPS = [
    'DASCCZXC', 'CZXCZXC', 'GLOBAL AGRI', 'PREMIUM', 'ARTISAN',
    'CHOCOLATE', 'RESERVE', 'TRADITION', 'EXCELLENCE', 'EST. 1998',
    'QUALITY', 'CRUNCHY', 'NATURAL', 'EDITION', 'HERITAGE',
]


def _pick_modes(rng):
    # Mix sharp crisp 300 DPI print with mild soft/upscale degradation
    m1 = rng.choices(['clean_256', 'ai_soft_upscale', 'soft_scan'], weights=[0.50, 0.30, 0.20], k=1)[0]
    m2 = rng.choices(['ai_soft_upscale', 'soft_scan', 'jpeg_small_upscale'], weights=[0.45, 0.35, 0.20], k=1)[0]
    return [m1, m2]


def _resolve_fonts(spec_list):
    """Font đã được sổ font kiểm ở chia_font; ở đây chỉ chặn file biến mất giữa chừng (không lọc âm thầm, BH-006)."""
    out = []
    for fpath, cat in spec_list:
        if not Path(fpath).exists():
            raise FileNotFoundError(fpath)
        out.append((str(fpath), cat))
    return out


def build_embassy_job(font_path, text, target_h, crop_mode, cat, seed):
    rng = random.Random(seed)
    b = get_font_bundle(font_path, 0)
    cmap = b['cmap']
    clean_txt = ''.join(ch if (ch.isspace() or ord(ch) in cmap) else ' ' for ch in text).strip()
    if len(clean_txt) < 2:
        return []
    tracking = float(rng.uniform(-0.015, 0.015))
    placed, bounds = shape_text_runs(font_path, 0, clean_txt, target_h, 0.0, tracking, False)
    if not placed:
        return []
    xmin, ymin, xmax, ymax = bounds
    bw, bh = xmax - xmin, ymax - ymin
    if bw < 8.0 or bh < 8.0:
        return []

    if crop_mode == 'strip_crop':
        cw = min(760, max(SIZE, int(math.ceil(bw + 40.0))))
        ch = min(420, max(SIZE, int(math.ceil(bh + 40.0))))
        fit_scale = min(1.0, (cw - 24.0) / bw, (ch - 24.0) / bh)
        tx = (cw - bw * fit_scale) / 2.0 - xmin * fit_scale
        ty = (ch - bh * fit_scale) / 2.0 - ymin * fit_scale
        geoms, cmds = draw_ultrafine_placements(font_path, 0, placed, fit_scale, tx, ty)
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
        for _ in range(12):
            pt = edge_pts[rng.randrange(len(edge_pts))]
            x0 = max(0, min(cw - SIZE, int(pt[1]) - SIZE // 2 + rng.randint(-28, 28)))
            y0 = max(0, min(ch - SIZE, int(pt[0]) - SIZE // 2 + rng.randint(-20, 20)))
            sub_m = clean_big[y0:y0 + SIZE, x0:x0 + SIZE]
            if 0.025 <= float(sub_m.mean()) <= 0.68:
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
        if union == 0 or (inter / union) < 0.88:
            return []
        modes = _pick_modes(rng)
        xs = [degrade_v12(svg, cw, ch, m, rng, apply_dehalo=(i % 2 == 1))[:, y0:y0 + SIZE, x0:x0 + SIZE] for i, m in enumerate(modes)]
        return [(xs, yw, cat, {'modes': modes})]

    # Framed glyph/flourish closeup
    fit_scale = min(1.0, (SIZE - 22.0) / bw, (SIZE - 22.0) / bh)
    tx = (SIZE - bw * fit_scale) / 2.0 - xmin * fit_scale + rng.uniform(-10.0, 10.0)
    ty = (SIZE - bh * fit_scale) / 2.0 - ymin * fit_scale + rng.uniform(-10.0, 10.0)
    geoms, cmds = draw_ultrafine_placements(font_path, 0, placed, fit_scale, tx, ty)
    if not geoms:
        return []
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">\n'
        f'<rect width="{SIZE}" height="{SIZE}" fill="white"/>\n'
        '<path fill="black" fill-rule="nonzero" d="' + ' '.join(cmds) + '"/>\n</svg>\n'
    )
    yw = union_sdf_and_corners_v9(geoms, SIZE, SIZE)
    gt_mask = yw[0] > 0
    if not (0.012 <= float(gt_mask.mean()) <= 0.72):
        return []
    clean_m = _render_clean_mask(svg, SIZE, SIZE)
    inter, union = np.count_nonzero(clean_m & gt_mask), np.count_nonzero(clean_m | gt_mask)
    if union == 0 or (inter / union) < 0.88:
        return []
    modes = _pick_modes(rng)
    xs = [degrade_v12(svg, SIZE, SIZE, m, rng, apply_dehalo=(i % 2 == 1)) for i, m in enumerate(modes)]
    return [(xs, yw, cat, {'modes': modes})]


def _worker_embassy(job):
    try:
        return build_embassy_job(*job)
    except Exception:
        return []


def generate_embassy_jobs(font_specs, count, seed):
    rng = random.Random(seed)
    fonts = _resolve_fonts(font_specs)
    if not fonts:
        raise RuntimeError('No script/serif/slab fonts resolved!')
    jobs = []
    for i in range(count):
        fpath, cat = fonts[i % len(fonts)]
        if cat == 'embassy_slab_display':
            txt = rng.choice(DISPLAY_ALLCAPS) if i % 3 != 0 else ''.join(rng.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ', k=rng.randint(3, 7)))
            crop_mode = 'strip_crop' if (len(txt) >= 5 and i % 2 == 0) else 'framed'
            h = float(rng.uniform(72.0, 150.0)) if crop_mode == 'strip_crop' else float(rng.uniform(110.0, 195.0))
        elif cat == 'embassy_modern_serif':
            txt = rng.choice(SCRIPT_WORDS).lower() if i % 2 == 0 else rng.choice(SCRIPT_WORDS)
            crop_mode = 'strip_crop' if i % 2 == 0 else 'framed'
            h = float(rng.uniform(78.0, 160.0))
        else:
            # Connected script: full capitalized + lowercase flourishes & hairline joins
            if i % 3 == 0:
                txt = rng.choice(['QTFsdsadsx', 'QTF', 'adsasdad', 'Signature', 'Elegance', 'Exquisite', 'Royal'])
                crop_mode = 'strip_crop' if len(txt) >= 6 else 'framed'
                h = float(rng.uniform(85.0, 165.0))
            else:
                # 1-3 character swirl/join closeup focusing on loops and thin connecting hairlines
                lead = rng.choice('QTFRBMSPDGHE')
                tail = ''.join(rng.choices('sdsaxfdglmnr', k=rng.randint(1, 3)))
                txt = lead + tail
                crop_mode = 'framed'
                h = float(rng.uniform(120.0, 210.0))
        jobs.append((fpath, txt, h, crop_mode, cat, seed * 10000 + i))
    return jobs


def save_qc(jobs, out_png: Path, max_samples=12):
    rows = []
    for job in jobs[:40]:
        for xs, yw, cat, _info in _worker_embassy(job):
            rows.append((xs[0], yw, cat))
            if len(rows) >= max_samples:
                break
        if len(rows) >= max_samples:
            break
    cell = 192
    canvas = Image.new('RGB', (cell * 3, cell * len(rows)), (240, 240, 240))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (x, yw, cat) in enumerate(rows):
        ink = np.clip(1.0 - x[0].astype(np.float32), 0.0, 1.0)
        gt = np.where(yw[0].astype(np.float32) > 0.0, 0.0, 1.0)
        corn = np.clip(yw[1].astype(np.float32), 0.0, 1.0)
        p_in = Image.fromarray((ink * 255).astype(np.uint8)).convert('RGB').resize((cell, cell), Image.Resampling.NEAREST)
        p_gt = Image.fromarray((gt * 255).astype(np.uint8)).convert('RGB').resize((cell, cell), Image.Resampling.NEAREST)
        ov = np.asarray(p_gt, dtype=np.float32).copy()
        c_res = np.asarray(Image.fromarray((corn * 255).astype(np.uint8)).resize((cell, cell), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        ov[:, :, 0] = np.clip(ov[:, :, 0] + c_res * 220.0, 0, 255)
        ov[:, :, 1] = np.clip(ov[:, :, 1] * (1.0 - 0.75 * c_res), 0, 255)
        ov[:, :, 2] = np.clip(ov[:, :, 2] * (1.0 - 0.75 * c_res), 0, 255)
        y_off = r_idx * cell
        canvas.paste(p_in, (0, y_off))
        canvas.paste(p_gt, (cell, y_off))
        canvas.paste(Image.fromarray(ov.astype(np.uint8)), (cell * 2, y_off))
        draw.text((4, y_off + 4), cat, fill=(200, 0, 0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f'Saved Embassy QC ({len(rows)} rows) to {out_png}', flush=True)


def materialize_embassy(out_dir: Path, split_name: str, jobs: list, workers: int = 12):
    import multiprocessing as mp
    import time
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.monotonic()
    shard_dir = out_dir / f'_shards_{split_name}'
    shard_dir.mkdir(parents=True, exist_ok=True)
    x_shards, yw_shards, idx_parts, cats_all, meta_all = [], [], [], [], []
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
        for job, items in zip(jobs, pool.map(_worker_embassy, jobs, chunksize=8)):
            done += 1
            if done % 500 == 0:
                print(f'[{split_name}] processed {done}/{len(jobs)} jobs -> {total_new + len(c_x)} images', flush=True)
            for xs, yw, cat, info in items:
                for xi in xs:
                    c_x.append(xi)
                    c_idx.append(yw_cursor)
                    cats_all.append(cat)
                c_yw.append(yw)
                fpath, txt, h, crop_mode, _cat, seed = job
                meta_all.append({'i': yw_cursor, 'split': split_name, 'font': Path(fpath).name,
                                 'nhom': CHIA_FONT.nhom_cua(fpath), 'cat': cat, 'text': txt,
                                 'target_h': round(float(h), 1), 'crop_mode': crop_mode, 'seed': seed, **info})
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
    ghi_meta_jsonl(out_dir / f'{split_name}_meta.jsonl', meta_all[:int(n_yw)])
    cat_counts = {}
    for c in cats_all:
        cat_counts[c] = cat_counts.get(c, 0) + 1
    info = {'split': split_name, 'images': int(n_x), 'targets': int(n_yw), 'category_counts': cat_counts, 'seconds': round(time.monotonic() - t0, 2)}
    print(f'SAVED {split_name}:', json.dumps(info), flush=True)
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qc-only', action='store_true')
    parser.add_argument('--out', type=Path, default=Path(r'D:\glyph_vector\v12_multi\data_cache_embassy_r2'),
                        help='thư mục ra; mặc định bản r2 (07/12/2026), không ghi đè cache cũ')
    parser.add_argument('--qc-out', type=Path, default=None)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--thu', type=int, default=0, help='chạy thử: số job mỗi phần (0 = đủ số mặc định)')
    args = parser.parse_args()

    out_dir = args.out
    if (out_dir / 'prep_summary.json').exists() and not args.qc_only:
        raise SystemExit(f'{out_dir} đã có dữ liệu (prep_summary.json). Không ghi đè; chọn --out khác.')
    out_dir.mkdir(parents=True, exist_ok=True)
    CHIA_FONT.in_bang()
    n_tr, n_va, n_te = (args.thu,) * 3 if args.thu else (2400, 300, 260)

    # Weight connecting calligraphy ~55%, modern serif ~20%, heavy slab serif ~25% (train), như bản cũ
    callig = [f for f in EMBASSY_TRAIN_FONTS if f[1] == 'embassy_callig']
    khac = [f for f in EMBASSY_TRAIN_FONTS if f[1] != 'embassy_callig']
    train_specs = callig * 2 + khac
    train_jobs = generate_embassy_jobs(train_specs, count=n_tr, seed=1281)
    if args.qc_only:
        save_qc(train_jobs, args.qc_out or out_dir / 'qc_embassy.png', max_samples=12)
        return

    val_jobs = generate_embassy_jobs(EMBASSY_VAL_FONTS, count=n_va, seed=1282)
    test_jobs = generate_embassy_jobs(EMBASSY_TEST_FONTS, count=n_te, seed=1283)
    print(f'Planned Embassy/Script/Slab jobs -> train={len(train_jobs)}, val={len(val_jobs)}, test={len(test_jobs)}', flush=True)

    summary = {
        'so_font': CHIA_FONT.meta_font(),
        'train': materialize_embassy(out_dir, 'train', train_jobs, workers=args.workers),
        'val': materialize_embassy(out_dir, 'val', val_jobs, workers=args.workers),
        'test': materialize_embassy(out_dir, 'test', test_jobs, workers=args.workers),
    }
    (out_dir / 'prep_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('ALL EMBASSY DATA DONE!', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
