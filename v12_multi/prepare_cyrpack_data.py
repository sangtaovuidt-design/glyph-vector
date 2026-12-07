"""Prepare V12-CyrPack cache: Geometric Cyrillic + mixed RU/EN packaging typography (Montserrat/Grotesque/Sans style)."""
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
from shapely.affinity import translate
from shapely.geometry import box

from prepare_v12_data import (
    SIZE,
    _render_clean_mask,
    degrade_v12,
    draw_ultrafine_placements,
    materialize_split,
    union_sdf_and_corners_v9,
)
from v7_shaping import get_font_bundle, shape_text_runs

WIN_FONTS = Path(r'C:\Windows\Fonts')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hoc_huan_luyen' / 'cong_cu'))
from font_tu_so import KIRIN_CO_BAN, chia_font, ghi_meta_jsonl  # noqa: E402

# MỘT danh sách cặp (đậm, thường, nhãn), không chia phần. Phần train/val/test do sổ font chung quyết
# (hoc_huan_luyen/so_font.json, BH-001/BH-013); hai font của một cặp phải cùng nhóm; thiếu font thì dừng (BH-006).
# Bản r2 (07/12/2026): các cặp Montserrat/Artifakt/Segoe/Swiss ở val/test cũ nay theo sổ về train;
# Calibri về test; thêm cặp val/test có chữ Kirin từ sổ.
# Bỏ 2 cặp Futura BT (07/12/2026, người dùng duyệt): Futura Md/Bk BT không có chữ Kirin nào, script thay bằng
# dấu cách nên mẫu chỉ còn chữ Latin (BH-018). Mọi font phải có đủ KIRIN_CO_BAN, thiếu thì dừng.
FONT_PAIRS = [
    (WIN_FONTS / 'Montserrat-Bold.ttf', WIN_FONTS / 'Montserrat-Regular.ttf', 'montserrat_main'),
    (WIN_FONTS / 'Montserrat-ExtraBold.ttf', WIN_FONTS / 'Montserrat-Regular.ttf', 'montserrat_xbold'),
    (WIN_FONTS / 'Montserrat-Black.ttf', WIN_FONTS / 'Montserrat-Light.ttf', 'montserrat_contrast'),
    (WIN_FONTS / 'Montserrat-BoldItalic.ttf', WIN_FONTS / 'Montserrat-Italic.ttf', 'montserrat_italic'),
    (WIN_FONTS / 'Montserrat-SemiBold.ttf', WIN_FONTS / 'Montserrat-Medium.ttf', 'montserrat_semi'),
    (WIN_FONTS / 'Montserrat-SemiBoldItalic.ttf', WIN_FONTS / 'Montserrat-MediumItalic.ttf', 'montserrat_semi_italic'),
    (WIN_FONTS / 'Artifakt Element Bold.ttf', WIN_FONTS / 'Artifakt Element Regular.ttf', 'artifakt_main'),
    (WIN_FONTS / 'Artifakt Element Heavy.ttf', WIN_FONTS / 'Artifakt Element Light.ttf', 'artifakt_heavy'),
    (WIN_FONTS / 'Artifakt Element Medium.ttf', WIN_FONTS / 'Artifakt Element Regular.ttf', 'artifakt_medium'),
    (WIN_FONTS / 'Artifakt Element Bold Italic.ttf', WIN_FONTS / 'Artifakt Element Book.ttf', 'artifakt_italic'),
    (WIN_FONTS / 'Swis721 WGL4 BT Bold.ttf', WIN_FONTS / 'Swis721 WGL4 BT Roman.ttf', 'swis721'),
    (WIN_FONTS / 'Swis721 WGL4 BT Bold Italic.ttf', WIN_FONTS / 'Swis721 WGL4 BT Italic.ttf', 'swis721_italic'),
    (WIN_FONTS / 'arialbd.ttf', WIN_FONTS / 'arial.ttf', 'arial'),
    (WIN_FONTS / 'ariblk.ttf', WIN_FONTS / 'arial.ttf', 'arial_black'),
    (WIN_FONTS / 'ARIALNB.TTF', WIN_FONTS / 'ARIALN.TTF', 'arial_narrow'),
    (WIN_FONTS / 'segoeuib.ttf', WIN_FONTS / 'segoeui.ttf', 'segoe'),
    (WIN_FONTS / 'seguibl.ttf', WIN_FONTS / 'segoeuil.ttf', 'segoe_black'),
    (WIN_FONTS / 'seguisb.ttf', WIN_FONTS / 'segoeui.ttf', 'segoe_semibold'),
    (WIN_FONTS / 'tahomabd.ttf', WIN_FONTS / 'tahoma.ttf', 'tahoma'),
    (WIN_FONTS / 'verdanab.ttf', WIN_FONTS / 'verdana.ttf', 'verdana'),
    (WIN_FONTS / 'corbelb.ttf', WIN_FONTS / 'corbel.ttf', 'corbel'),
    # val theo sổ (có chữ Kirin)
    (WIN_FONTS / 'trebucbd.ttf', WIN_FONTS / 'trebuc.ttf', 'trebuchet'),
    (WIN_FONTS / 'Oswald-Bold.ttf', WIN_FONTS / 'Oswald-Regular.ttf', 'oswald'),
    (WIN_FONTS / 'OpenSans-ExtraBold.ttf', WIN_FONTS / 'OpenSans-Bold.ttf', 'open_sans'),
    (WIN_FONTS / 'Candarab.ttf', WIN_FONTS / 'Candara.ttf', 'candara'),
    # test theo sổ (có chữ Kirin)
    (WIN_FONTS / 'GOTHICB.TTF', WIN_FONTS / 'GOTHIC.TTF', 'century_gothic'),
    (WIN_FONTS / 'GOTHICB.TTF', WIN_FONTS / 'GOTHICI.TTF', 'century_gothic_italic'),
    (WIN_FONTS / 'framd.ttf', WIN_FONTS / 'framd.ttf', 'franklin'),
    (WIN_FONTS / 'calibrib.ttf', WIN_FONTS / 'calibri.ttf', 'calibri'),
    (WIN_FONTS / 'l_10646.ttf', WIN_FONTS / 'l_10646.ttf', 'lucida_sans'),
    (WIN_FONTS / 'impact.ttf', WIN_FONTS / 'impact.ttf', 'impact'),
]

CHIA_FONT = chia_font(FONT_PAIRS, nguon='cyrpack', so_font_moi_muc=2, so_nhom_toi_thieu={'val': 3, 'test': 3},
                      chi_so_loai=99, ky_tu_can=KIRIN_CO_BAN)
FONT_PAIRS_TRAIN = CHIA_FONT.danh_sach('train')
FONT_PAIRS_VAL = CHIA_FONT.danh_sach('val')
FONT_PAIRS_TEST = CHIA_FONT.danh_sach('test')

CYRPACK_HEADER_LINES = [
    'ИЗГОТОВИТЕЛЬ/ЭКСПОРТЕР:',
    'GLOBAL AGRI FOOD CO., LTD.',
    'АДРЕС ИЗГОТОВИТЕЛЯ/АДРЕС',
    'ЭКСПОРТЕРА: ООО "МАСТЕРФУД"',
    'ИМПОРТЕР, УПОЛНОМОЧЕННОЕ',
    'ИЗГОТОВИТЕЛЕМ ЛИЦО:',
    'УСЛОВИЯ ХРАНЕНИЯ:',
    'ОСОБЫХ УСЛОВИЙ ТРАНСПОР-',
    'ТИРОВКИ НЕ ТРЕБУЕТСЯ.',
    'СОСТАВ / МАССА НЕТТО: 500 Г',
    'ДАТА ИЗГОТОВЛЕНИЯ / ГОДЕН ДО:',
    'ПИЩЕВАЯ ЦЕННОСТЬ НА 100 Г:',
    'ШТРИХКОД / ПАРТИЯ № 24/09',
]

CYRPACK_BODY_LINES = [
    'No. 112, National Highway 1A, Hung Nhon',
    'Hamlet, Dau Giay Commune, Dong Nai,',
    'Dong Nai Province, Вьетнам.',
    'Российская Федерация, 117587, г. Москва,',
    'вн. тер. г. муниципальный округ Чер-',
    'таново Северное, ш. Варшавское,',
    'д. 118, к. 1, помещ. 1/5.',
    'хранить при температуре не выше',
    '+25°C и относительной влажности',
    'воздуха не более 75%.',
    'Упаковано под вакуумом.',
    'Йогурт, сушеный банан, без ГМО.',
    'кДж / ккал: 1450 / 345, белки 3,8 г.',
    'ТУ 10.39.25-001-48291045-2026',
    'тел./факс: +7 (495) 123-45-67',
]

CYRPACK_GLYPH_PAIRS = [
    'ИЗГОТОВИТЕЛЬ', 'ЭКСПОРТЕР', 'Вьетнам', 'Федерация',
    'муниципальный', 'относительной', 'влажности', 'вакуумом',
    'Упаковано', 'МАСТЕРФУД', 'ТРЕБУЕТСЯ', 'Чертаново',
    'Варшавское', '+25°C / 75%', 'помещ. 1/5', 'Hamlet, No. 112',
    'ЙЙйй Дд Лл Жж', 'Фф Щщ Цц Ээ', 'Юю Яя Бб Зз', 'GLOBAL AGRI',
]


def _pick_cyrpack_modes(rng):
    # Mix crisp clean PNG/print with AI-soft-halo and compressed/upscaled crops
    m1 = rng.choices(['clean_256', 'ai_soft_upscale', 'soft_scan'], weights=[0.35, 0.45, 0.20], k=1)[0]
    m2 = rng.choices(['ai_soft_upscale', 'jpeg_small_upscale', 'soft_scan'], weights=[0.45, 0.30, 0.25], k=1)[0]
    return [m1, m2]


def _available_pairs(pair_defs):
    """Cặp font đã được sổ font kiểm ở chia_font; ở đây chỉ chặn file biến mất giữa chừng (không lọc âm thầm, BH-006)."""
    for bp, rp, _fam in pair_defs:
        for f in (bp, rp):
            if not Path(f).exists():
                raise FileNotFoundError(f)
    return [(str(bp), str(rp), fam) for bp, rp, fam in pair_defs]


def build_cyrpack_job(bold_path, reg_path, mode_kind, lines, target_h, tracking, cat, seed):
    rng = random.Random(seed)
    placements_by_font = {}
    all_bounds = [1e9, 1e9, -1e9, -1e9]
    y_cursor = 0.0

    for li, (use_bold, txt) in enumerate(lines):
        fpath = bold_path if use_bold else reg_path
        b = get_font_bundle(fpath, 0)
        cmap = b['cmap']
        clean_txt = ''.join(ch if (ch.isspace() or ord(ch) in cmap) else ' ' for ch in txt).strip()
        if not clean_txt:
            continue
        placed, bounds = shape_text_runs(fpath, 0, clean_txt, target_h, 0.0, tracking, False)
        if not placed:
            continue
        lx0, ly0, lx1, ly1 = bounds
        all_bounds[0] = min(all_bounds[0], lx0)
        all_bounds[1] = min(all_bounds[1], ly0 + y_cursor)
        all_bounds[2] = max(all_bounds[2], lx1)
        all_bounds[3] = max(all_bounds[3], ly1 + y_cursor)
        bucket = placements_by_font.setdefault(fpath, [])
        for gn, s, ks, gx, gy in placed:
            bucket.append((gn, s, ks, gx, gy + y_cursor))
        y_cursor += target_h * float(rng.uniform(1.12, 1.30))

    if not placements_by_font:
        return []
    xmin, ymin, xmax, ymax = all_bounds
    bw, bh = xmax - xmin, ymax - ymin
    if bw < 8.0 or bh < 8.0:
        return []

    if mode_kind == 'multiline':
        cw = min(640, max(SIZE, int(math.ceil(bw + 40.0))))
        ch = min(640, max(SIZE, int(math.ceil(bh + 40.0))))
        fit_scale = min(1.0, (cw - 24.0) / bw, (ch - 24.0) / bh)
        tx = (cw - bw * fit_scale) / 2.0 - xmin * fit_scale
        ty = (ch - bh * fit_scale) / 2.0 - ymin * fit_scale
        geoms, cmds = [], []
        for fpath, pls in placements_by_font.items():
            g, c = draw_ultrafine_placements(fpath, 0, pls, fit_scale, tx, ty)
            geoms.extend(g)
            cmds.extend(c)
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
            y0 = max(0, min(ch - SIZE, int(pt[0]) - SIZE // 2 + rng.randint(-28, 28)))
            sub_m = clean_big[y0:y0 + SIZE, x0:x0 + SIZE]
            if 0.03 <= float(sub_m.mean()) <= 0.65:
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
        modes = _pick_cyrpack_modes(rng)
        xs = [degrade_v12(svg, cw, ch, m, rng, apply_dehalo=(i % 2 == 1))[:, y0:y0 + SIZE, x0:x0 + SIZE] for i, m in enumerate(modes)]
        return [(xs, yw, cat, {'modes': modes})]

    # Framed glyph/word detail sample (closely shows strokes, counters, Й breve, Д/Л/Ж/Ф corners)
    fit_scale = min(1.0, (SIZE - 22.0) / bw, (SIZE - 22.0) / bh)
    tx = (SIZE - bw * fit_scale) / 2.0 - xmin * fit_scale + rng.uniform(-10.0, 10.0)
    ty = (SIZE - bh * fit_scale) / 2.0 - ymin * fit_scale + rng.uniform(-10.0, 10.0)
    geoms, cmds = [], []
    for fpath, pls in placements_by_font.items():
        g, c = draw_ultrafine_placements(fpath, 0, pls, fit_scale, tx, ty)
        geoms.extend(g)
        cmds.extend(c)
    if not geoms:
        return []
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">\n'
        f'<rect width="{SIZE}" height="{SIZE}" fill="white"/>\n'
        '<path fill="black" fill-rule="nonzero" d="' + ' '.join(cmds) + '"/>\n</svg>\n'
    )
    yw = union_sdf_and_corners_v9(geoms, SIZE, SIZE)
    gt_mask = yw[0] > 0
    if not (0.015 <= float(gt_mask.mean()) <= 0.72):
        return []
    clean_m = _render_clean_mask(svg, SIZE, SIZE)
    inter, union = np.count_nonzero(clean_m & gt_mask), np.count_nonzero(clean_m | gt_mask)
    if union == 0 or (inter / union) < 0.88:
        return []
    modes = _pick_cyrpack_modes(rng)
    xs = [degrade_v12(svg, SIZE, SIZE, m, rng, apply_dehalo=(i % 2 == 1)) for i, m in enumerate(modes)]
    return [(xs, yw, cat, {'modes': modes})]


def _worker_cyrpack(job):
    try:
        return build_cyrpack_job(*job)
    except Exception:
        return []


def generate_cyrpack_jobs(pair_defs, count, seed):
    rng = random.Random(seed)
    pairs = _available_pairs(pair_defs)
    if not pairs:
        raise RuntimeError('No Cyrillic font pairs found!')
    jobs = []
    for i in range(count):
        bp, rp, fam = pairs[i % len(pairs)]
        style_kind = i % 3
        tracking = float(rng.uniform(-0.025, 0.025))
        if style_kind == 0:
            # Mixed Bold header + Regular RU/EN body dense multi-line block (exact label layout)
            n_lines = rng.randint(3, 4)
            lines = [(True, rng.choice(CYRPACK_HEADER_LINES))]
            for _ in range(n_lines - 1):
                lines.append((rng.random() < 0.25, rng.choice(CYRPACK_BODY_LINES)))
            h = float(rng.uniform(44.0, 82.0))
            cat = 'cyrpack_mixed_block'
            mk = 'multiline'
        elif style_kind == 1:
            # Dense Bold uppercase OR Regular paragraph multiline crop
            is_b = (i % 2 == 0)
            pool = CYRPACK_HEADER_LINES if is_b else CYRPACK_BODY_LINES
            lines = [(is_b, rng.choice(pool)) for _ in range(rng.randint(2, 4))]
            h = float(rng.uniform(48.0, 92.0))
            cat = 'cyrpack_bold_header' if is_b else 'cyrpack_body_dense'
            mk = 'multiline'
        else:
            # Larger closeup word/pair teaching clean straight stems, corners & curves
            is_b = (i % 2 == 0)
            w_txt = rng.choice(CYRPACK_GLYPH_PAIRS)
            lines = [(is_b, w_txt)]
            h = float(rng.uniform(75.0, 145.0))
            cat = 'cyrpack_word_closeup'
            mk = 'single'
        jobs.append((bp, rp, mk, lines, h, tracking, cat, seed * 10000 + i))
    return jobs


def save_qc(jobs, out_png: Path, max_samples=12):
    rows = []
    for job in jobs[:40]:
        for xs, yw, cat, _info in _worker_cyrpack(job):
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
    print(f'Saved CyrPack QC ({len(rows)} rows) to {out_png}', flush=True)


def materialize_cyrpack(out_dir: Path, split_name: str, jobs: list, workers: int = 12):
    # Use _worker_cyrpack via prepare_v12_data-compatible sharding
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

    from prepare_v12_data import _merge_npy_shards
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for job, items in zip(jobs, pool.map(_worker_cyrpack, jobs, chunksize=8)):
            done += 1
            if done % 500 == 0:
                print(f'[{split_name}] processed {done}/{len(jobs)} jobs -> {total_new + len(c_x)} images', flush=True)
            for xs, yw, cat, info in items:
                for xi in xs:
                    c_x.append(xi)
                    c_idx.append(yw_cursor)
                    cats_all.append(cat)
                c_yw.append(yw)
                bp, rp, mk, lines, h, tracking, _cat, seed = job
                meta_all.append({'i': yw_cursor, 'split': split_name, 'font': Path(bp).name,
                                 'font_thuong': Path(rp).name, 'nhom': CHIA_FONT.nhom_cua(bp), 'cat': cat,
                                 'mode_kind': mk, 'so_dong': len(lines), 'target_h': round(float(h), 1),
                                 'tracking': round(float(tracking), 4), 'seed': seed, **info})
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
    parser.add_argument('--out', type=Path, default=Path(r'D:\glyph_vector\v12_multi\data_cache_cyrpack_r2'),
                        help='thư mục ra; mặc định bản r2 (07/12/2026), không ghi đè cache cũ')
    parser.add_argument('--qc-out', type=Path, default=None)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--thu', type=int, default=0, help='chạy thử: số job mỗi phần (0 = đủ số mặc định)')
    args = parser.parse_args()

    out_dir = args.out
    if (out_dir / 'prep_summary.json').exists() and not args.qc_only:
        raise SystemExit(f'{out_dir} đã có dữ liệu (prep_summary.json). Không ghi đè; chọn --out khác.')
    out_dir.mkdir(parents=True, exist_ok=True)
    CHIA_FONT.in_bang(chi_so_loai=99)
    n_tr, n_va, n_te = (args.thu,) * 3 if args.thu else (2600, 300, 260)

    train_jobs = generate_cyrpack_jobs(FONT_PAIRS_TRAIN, count=n_tr, seed=1251)
    if args.qc_only:
        save_qc(train_jobs, args.qc_out or out_dir / 'qc_cyrpack.png', max_samples=12)
        return

    val_jobs = generate_cyrpack_jobs(FONT_PAIRS_VAL, count=n_va, seed=1252)
    test_jobs = generate_cyrpack_jobs(FONT_PAIRS_TEST, count=n_te, seed=1253)
    print(f'Planned CyrPack jobs -> train={len(train_jobs)}, val={len(val_jobs)}, test={len(test_jobs)}', flush=True)

    summary = {
        'so_font': CHIA_FONT.meta_font(),
        'train': materialize_cyrpack(out_dir, 'train', train_jobs, workers=args.workers),
        'val': materialize_cyrpack(out_dir, 'val', val_jobs, workers=args.workers),
        'test': materialize_cyrpack(out_dir, 'test', test_jobs, workers=args.workers),
    }
    (out_dir / 'prep_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('ALL CYRPACK DATA DONE!', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
