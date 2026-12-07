"""Prepare V12-Knockout cache: reverse-knockout badges (white-on-black condensed/sans text & icons), Triman/Info-Tri curved arrows, and wireframe boxes."""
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
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.affinity import scale as shp_scale, translate
from shapely.geometry import Point as ShpPoint, Polygon, box
from shapely.ops import unary_union

from micro_fillet_primitives import _geom_to_svg_cmd, _rotate_translate, build_filleted_polygon
from prepare_v12_data import (
    SIZE,
    _merge_npy_shards,
    degrade_v12,
    draw_ultrafine_placements,
    union_sdf_and_corners_v9,
)
from v7_shaping import shape_text_runs

WIN_FONTS = Path(r'C:\Windows\Fonts')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hoc_huan_luyen' / 'cong_cu'))
from font_tu_so import chia_font, ghi_meta_jsonl  # noqa: E402

# MỘT danh sách font, không chia phần. Phần train/val/test do sổ font chung quyết (hoc_huan_luyen/so_font.json,
# BH-001/BH-013); font thiếu hoặc không hợp lệ thì dừng (BH-006). Bản r2 (07/12/2026): swissc/swisscb/UTM HelveBold/
# Montserrat-Medium (val cũ) và Swis721 BlkCn (test cũ) nay theo sổ về train; thêm font val/test mới.
FONT_POOL = [
    WIN_FONTS / 'ARIALN.TTF',
    WIN_FONTS / 'ARIALNB.TTF',
    WIN_FONTS / 'arialbd.ttf',
    WIN_FONTS / 'Swis721 Cn BT Roman.ttf',
    WIN_FONTS / 'Swis721 Cn BT Bold.ttf',
    WIN_FONTS / 'Swis721 BlkCn BT Black.ttf',
    WIN_FONTS / 'swissc.ttf',
    WIN_FONTS / 'swisscb.ttf',
    WIN_FONTS / 'UTM Swiss Condensed.ttf',
    WIN_FONTS / 'UTM Swiss CondensedBold.ttf',
    WIN_FONTS / 'UTM HelveBold.ttf',
    WIN_FONTS / 'UTM Bebas.ttf',
    WIN_FONTS / 'UTM Alter Gothic.ttf',
    WIN_FONTS / 'bahnschrift.ttf',
    WIN_FONTS / 'Montserrat-SemiBold.ttf',
    WIN_FONTS / 'Montserrat-Bold.ttf',
    WIN_FONTS / 'Montserrat-Medium.ttf',
    WIN_FONTS / 'Futura Md BT Medium.ttf',
    WIN_FONTS / 'segoeuib.ttf',
    # val theo sổ
    WIN_FONTS / 'Oswald-Bold.ttf',
    WIN_FONTS / 'Oswald-Medium.ttf',
    WIN_FONTS / 'Humnst777 Cn BT Bold.ttf',
    WIN_FONTS / 'Humnst777 BlkCn BT Black.ttf',
    WIN_FONTS / 'NewsGoth BT Bold.ttf',
    WIN_FONTS / 'trebucbd.ttf',
    WIN_FONTS / 'OpenSans-Bold.ttf',
    WIN_FONTS / 'Candarab.ttf',
    # test theo sổ
    WIN_FONTS / 'Century725 Cn BT.ttf',
    WIN_FONTS / 'UTM Iron Gothic.ttf',
    WIN_FONTS / 'GOTHICB.TTF',
    WIN_FONTS / 'impact.ttf',
    WIN_FONTS / 'Geometr706 BlkCn BT Black.ttf',
    WIN_FONTS / 'calibrib.ttf',
    WIN_FONTS / 'framd.ttf',
]

CHIA_FONT = chia_font(FONT_POOL, nguon='knockout', so_nhom_toi_thieu={'val': 3, 'test': 3})
KNOCKOUT_TRAIN_FONTS = [t[0] for t in CHIA_FONT.danh_sach('train')]
KNOCKOUT_VAL_FONTS = [t[0] for t in CHIA_FONT.danh_sach('val')]
KNOCKOUT_TEST_FONTS = [t[0] for t in CHIA_FONT.danh_sach('test')]

BADGE_LABELS = [
    'FR', 'FR', 'FR', 'PAP', '21', 'PP', 'PE', 'HDPE', 'LDPE', 'ALU', 'FE', 'GL',
    'CE', 'EAC', 'PET', 'PS', 'TEX', 'CA', 'DE', 'IT', 'ES', 'UK', 'BAC', 'BOX',
    'TRI', 'INF', 'ECO', 'BIO', 'MAX', 'PRO', 'A+', '41', '05', '02', '04',
    '2026', 'LOT', 'NET', '100%', 'ISO', 'OK', 'NO', 'YES', 'RE', 'CARTON',
]


def _rounded_rect(x0, y0, x1, y1, r):
    b = box(x0, y0, x1, y1)
    if r <= 0.2:
        return b
    r_clamped = min(r, 0.45 * min(x1 - x0, y1 - y0))
    return b.buffer(-r_clamped, join_style=2).buffer(r_clamped, resolution=16)


def _text_to_geom(font_path, text, target_h, tracking=0.04):
    placed, bounds = shape_text_runs(font_path, 0, text, target_h, 0.0, tracking, False)
    if not placed:
        return None
    geoms, _ = draw_ultrafine_placements(font_path, 0, placed, 1.0, 0.0, 0.0)
    if not geoms:
        return None
    u = unary_union(geoms)
    return u if not u.is_empty else None


def _sample_knockout_badge(rng, font_path, text, size=256):
    # Mix tight small-stroke FR-like badges (36-64px height) and larger bold badges (72-120px)
    small_mode = rng.random() < 0.65
    target_h = float(rng.uniform(34.0, 62.0)) if small_mode else float(rng.uniform(68.0, 118.0))
    tgeom = _text_to_geom(font_path, text, target_h, tracking=float(rng.uniform(0.01, 0.09)))
    if tgeom is None:
        return None, {}
    bx0, by0, bx1, by1 = tgeom.bounds
    tw, th = bx1 - bx0, by1 - by0
    if tw < 12 or th < 14 or tw > size * 0.78:
        return None, {}

    cx, cy = size * 0.5 + rng.uniform(-12.0, 12.0), size * 0.5 + rng.uniform(-12.0, 12.0)
    # Center text
    tgeom = translate(tgeom, xoff=cx - (bx0 + bx1) * 0.5, yoff=cy - (by0 + by1) * 0.5)
    pad_x = float(rng.uniform(14.0, 32.0))
    pad_y = float(rng.uniform(12.0, 28.0))
    style = rng.choice(['top_tab_bar', 'rounded_badge', 'pill', 'split_chevron_badge', 'framed_tab'])
    info = {'style': style, 'text': text, 'target_h': round(target_h, 1), 'text_h': round(float(th), 1)}

    rx0, ry0 = cx - tw * 0.5 - pad_x, cy - th * 0.5 - pad_y
    rx1, ry1 = cx + tw * 0.5 + pad_x, cy + th * 0.5 + pad_y
    r_corner = float(rng.uniform(10.0, min(28.0, 0.42 * min(rx1 - rx0, ry1 - ry0))))

    if style == 'top_tab_bar':
        # Matches Info-Tri FR tab + horizontal dark frame bar below
        tab = _rounded_rect(rx0, ry0, rx1, ry1 + 24.0, r_corner)
        bar_y0 = ry1 - 2.0
        bar_h = float(rng.uniform(10.0, 22.0))
        right_ext = min(size - 14.0, rx1 + float(rng.uniform(45.0, 110.0)))
        bar = box(rx0, bar_y0, right_ext, min(size - 16.0, bar_y0 + bar_h))
        left_leg = box(rx0, bar_y0, rx0 + bar_h, min(size - 16.0, bar_y0 + float(rng.uniform(60.0, 120.0))))
        badge = unary_union([tab, bar, left_leg])
    elif style == 'split_chevron_badge':
        # Dark right chevron panel containing knockout text + outlined white left panel
        total_x0 = max(14.0, rx0 - float(rng.uniform(35.0, 80.0)))
        total_x1 = min(size - 14.0, rx1 + float(rng.uniform(8.0, 20.0)))
        cy0 = max(18.0, ry0 - 8.0)
        cy1 = min(size - 18.0, ry1 + 8.0)
        outer = _rounded_rect(total_x0, cy0, total_x1, cy1, float(rng.uniform(12.0, 26.0)))
        stroke_w = float(rng.uniform(6.0, 12.0))
        left_x = rx0 - float(rng.uniform(4.0, 14.0))
        tip_x = left_x + float(rng.uniform(14.0, 26.0))
        mid_y = 0.5 * (cy0 + cy1)
        white_left = Polygon([
            (total_x0 + stroke_w, cy0 + stroke_w),
            (left_x, cy0 + stroke_w),
            (tip_x, mid_y),
            (left_x, cy1 - stroke_w),
            (total_x0 + stroke_w, cy1 - stroke_w),
        ]).buffer(0)
        badge = outer.difference(white_left)
    elif style == 'framed_tab':
        badge_in = _rounded_rect(rx0, ry0, rx1, ry1, r_corner)
        outer = _rounded_rect(max(12.0, rx0 - 16.0), max(12.0, ry0 - 16.0), min(size - 12.0, rx1 + 16.0), min(size - 12.0, ry1 + 16.0), r_corner + 8.0)
        mid = _rounded_rect(rx0 - 6.0, ry0 - 6.0, rx1 + 6.0, ry1 + 6.0, max(4.0, r_corner))
        badge = unary_union([outer.difference(mid), badge_in])
    elif style == 'pill':
        badge = _rounded_rect(rx0, ry0, rx1, ry1, 0.5 * (ry1 - ry0))
    else:
        badge = _rounded_rect(rx0, ry0, rx1, ry1, r_corner)

    # Optionally shrink or add slight bottom/top border accent
    out = badge.difference(tgeom).buffer(0)
    if out.is_empty:
        return None, info
    return out, info


def _sample_knockout_bin_arrow(rng, size=256):
    """Dark rounded/chevron panel with white reverse-knockout bin/container + curved arrow inside."""
    cx = size * 0.5 + rng.uniform(-10.0, 10.0)
    cy = size * 0.52 + rng.uniform(-8.0, 8.0)
    pw = float(rng.uniform(130.0, 180.0))
    ph = float(rng.uniform(155.0, 200.0))
    # Rounded one-corner or pill panel
    panel = box(cx - pw * 0.5, cy - ph * 0.5, cx + pw * 0.5, cy + ph * 0.5)
    # Round top-right & bottom-left corners selectively
    r = float(rng.uniform(22.0, 48.0))
    panel = _rounded_rect(cx - pw * 0.5, cy - ph * 0.5, cx + pw * 0.5, cy + ph * 0.5, r)

    cutouts = []
    # White outline trapezoidal container
    bw_top = float(rng.uniform(62.0, 82.0))
    bw_bot = bw_top * float(rng.uniform(0.76, 0.88))
    bh = float(rng.uniform(86.0, 112.0))
    st = float(rng.uniform(5.0, 8.5))
    body_out = Polygon([
        (cx - bw_top * 0.5, cy - bh * 0.35),
        (cx + bw_top * 0.5, cy - bh * 0.35),
        (cx + bw_bot * 0.5, cy + bh * 0.52),
        (cx - bw_bot * 0.5, cy + bh * 0.52),
    ]).buffer(0)
    body_in = Polygon([
        (cx - bw_top * 0.5 + st, cy - bh * 0.35 + st),
        (cx + bw_top * 0.5 - st, cy - bh * 0.35 + st),
        (cx + bw_bot * 0.5 - st, cy + bh * 0.52 - st),
        (cx - bw_bot * 0.5 + st, cy + bh * 0.52 - st),
    ]).buffer(0)
    cutouts.append(body_out.difference(body_in))
    # Lid bar above
    lid_w = bw_top + float(rng.uniform(8.0, 14.0))
    lid_y = cy - bh * 0.35 - st * 1.4
    cutouts.append(_rounded_rect(cx - lid_w * 0.5, lid_y - st * 1.2, cx + lid_w * 0.5, lid_y, 2.5))
    # White circular arrow inside body
    ar_r = float(rng.uniform(16.0, 24.0))
    ar_st = float(rng.uniform(4.2, 6.8))
    cy_ar = cy + bh * 0.08
    outer_c = ShpPoint(cx, cy_ar).buffer(ar_r + ar_st * 0.5, resolution=28)
    inner_c = ShpPoint(cx, cy_ar).buffer(ar_r - ar_st * 0.5, resolution=28)
    gap_wedge = Polygon([(cx, cy_ar), (cx + ar_r * 1.5, cy_ar - ar_r * 0.7), (cx + ar_r * 1.5, cy_ar + ar_r * 0.1)]).buffer(0)
    cutouts.append(outer_c.difference(inner_c).difference(gap_wedge))
    # Arrowhead on white circle
    tip = Polygon([
        (cx + ar_r * 0.85, cy_ar - ar_r * 1.05),
        (cx + ar_r * 0.40, cy_ar - ar_r * 0.45),
        (cx + ar_r * 1.15, cy_ar - ar_r * 0.35),
    ]).buffer(0)
    cutouts.append(tip)

    out = panel.difference(unary_union(cutouts)).buffer(0)
    return None if out.is_empty else out


def _sample_triman_arrows(rng, size=256):
    """Curved ring-arc + converging tapered curved arrows + circle head (Triman-like curves & sharp arrow heads)."""
    cx = size * 0.5 + rng.uniform(-10.0, 10.0)
    cy = size * 0.5 + rng.uniform(-10.0, 10.0)
    geoms = []
    # Circular outer C-arc
    R = float(rng.uniform(72.0, 92.0))
    w_arc = float(rng.uniform(9.0, 15.0))
    outer = ShpPoint(cx, cy).buffer(R, resolution=36)
    inner = ShpPoint(cx, cy).buffer(R - w_arc, resolution=36)
    ang0 = float(rng.uniform(0.55, 0.95))
    ang1 = float(rng.uniform(4.55, 5.15))
    wedge_pts = [(cx, cy)]
    for th in np.linspace(ang0 - 2 * math.pi, ang1 - 2 * math.pi, 16):
        wedge_pts.append((cx + R * 1.4 * math.cos(th), cy + R * 1.4 * math.sin(th)))
    arc = outer.difference(inner).difference(Polygon(wedge_pts).buffer(0))
    if not arc.is_empty:
        geoms.append(arc)

    # Head dot inside arc
    hx = cx - R * float(rng.uniform(0.18, 0.35))
    hy = cy - R * float(rng.uniform(0.25, 0.45))
    geoms.append(ShpPoint(hx, hy).buffer(float(rng.uniform(12.0, 19.0)), resolution=28))

    # 2 to 3 tapered curved arrows fanning outward
    n_ar = rng.randint(2, 3)
    hub_x, hub_y = cx + R * 0.08, cy + R * 0.05
    for k in range(n_ar):
        base_ang = math.radians(-35 + 48 * k + rng.uniform(-8, 8))
        curve_len = float(rng.uniform(44.0, 64.0))
        shaft_pts_top, shaft_pts_bot = [], []
        for t in np.linspace(0.0, 1.0, 14):
            ang = base_ang + 0.45 * math.sin(t * 1.4)
            dist = t * curve_len
            px = hub_x + dist * math.cos(ang)
            py = hub_y + dist * math.sin(ang)
            half_w = 1.6 + (6.5 + rng.uniform(0.0, 2.5)) * (t ** 1.1)
            nx, ny = -math.sin(ang), math.cos(ang)
            shaft_pts_top.append((px + half_w * nx, py + half_w * ny))
            shaft_pts_bot.append((px - half_w * nx, py - half_w * ny))
        shaft = Polygon(shaft_pts_top + shaft_pts_bot[::-1]).buffer(0)
        if not shaft.is_empty:
            geoms.append(shaft)
        # Sharp triangular arrowhead at tip
        end_ang = base_ang + 0.45 * math.sin(1.4)
        ex = hub_x + curve_len * math.cos(end_ang)
        ey = hub_y + curve_len * math.sin(end_ang)
        hl = float(rng.uniform(16.0, 24.0))
        hw = float(rng.uniform(14.0, 20.0))
        nx, ny = -math.sin(end_ang), math.cos(end_ang)
        head = Polygon([
            (ex + hl * math.cos(end_ang), ey + hl * math.sin(end_ang)),
            (ex - 2 * math.cos(end_ang) + hw * nx, ey - 2 * math.sin(end_ang) + hw * ny),
            (ex - 2 * math.cos(end_ang) - hw * nx, ey - 2 * math.sin(end_ang) - hw * ny),
        ]).buffer(0)
        if not head.is_empty:
            geoms.append(head)
    u = unary_union(geoms)
    return None if u.is_empty else u


def _sample_wireframe_box_flaps(rng, size=256):
    """Crisp straight-segment open box / polygon flaps (pure sharp angles 30-150 deg, thin 5-10 px strokes)."""
    cx = size * 0.5 + rng.uniform(-10.0, 10.0)
    cy = size * 0.54 + rng.uniform(-8.0, 8.0)
    w = float(rng.uniform(58.0, 80.0))
    d = float(rng.uniform(42.0, 62.0))
    h = float(rng.uniform(48.0, 72.0))
    st = float(rng.uniform(5.0, 8.8))

    # Isometric diamond center + front vertical wall + 4 open angled lid flaps
    top_c = (cx, cy - d * 0.45)
    left_c = (cx - w * 0.72, cy)
    right_c = (cx + w * 0.72, cy)
    bot_c = (cx, cy + d * 0.45)
    mid_b = (cx, cy + d * 0.45 + h)
    left_b = (cx - w * 0.72, cy + h)
    right_b = (cx + w * 0.72, cy + h)

    def _seg_poly(p1, p2, thick):
        vx, vy = p2[0] - p1[0], p2[1] - p1[1]
        L = max(1e-6, math.hypot(vx, vy))
        nx, ny = -vy / L * (thick * 0.5), vx / L * (thick * 0.5)
        return Polygon([
            (p1[0] + nx, p1[1] + ny), (p2[0] + nx, p2[1] + ny),
            (p2[0] - nx, p2[1] - ny), (p1[0] - nx, p1[1] - ny),
        ]).buffer(0)

    segs = [
        (top_c, left_c), (top_c, right_c), (left_c, bot_c), (right_c, bot_c),
        (top_c, bot_c), (left_c, left_b), (bot_c, mid_b), (right_c, right_b),
        (left_b, mid_b), (mid_b, right_b),
    ]
    # Front-left and front-right flaps
    fl_ext = (left_c[0] - w * 0.38, left_c[1] + d * 0.36)
    fm_ext = (bot_c[0] - w * 0.38, bot_c[1] + d * 0.36)
    fr_ext = (right_c[0] + w * 0.38, right_c[1] + d * 0.36)
    frm_ext = (bot_c[0] + w * 0.38, bot_c[1] + d * 0.36)
    segs.extend([(left_c, fl_ext), (fl_ext, fm_ext), (fm_ext, bot_c), (right_c, fr_ext), (fr_ext, frm_ext), (frm_ext, bot_c)])
    # Back open flaps
    bl_ext = (left_c[0] - w * 0.18, top_c[1] - d * 0.38)
    bm_ext = (top_c[0] - w * 0.18, top_c[1] - d * 0.62)
    br_ext = (right_c[0] + w * 0.18, top_c[1] - d * 0.38)
    brm_ext = (top_c[0] + w * 0.18, top_c[1] - d * 0.62)
    segs.extend([(left_c, bl_ext), (bl_ext, bm_ext), (bm_ext, top_c), (right_c, br_ext), (br_ext, brm_ext), (brm_ext, top_c)])

    polys = [_seg_poly(p1, p2, st) for p1, p2 in segs]
    u = unary_union([p for p in polys if not p.is_empty])
    return None if u.is_empty else u


def _pick_modes(rng):
    m1 = rng.choices(['clean_256', 'ai_soft_upscale', 'soft_scan'], weights=[0.42, 0.38, 0.20], k=1)[0]
    m2 = rng.choices(['ai_soft_upscale', 'jpeg_small_upscale', 'soft_scan'], weights=[0.45, 0.30, 0.25], k=1)[0]
    return [m1, m2]


def _geom_to_svg(geom):
    cmds = _geom_to_svg_cmd(geom)
    if not cmds:
        return None
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">\n'
        f'<rect width="{SIZE}" height="{SIZE}" fill="white"/>\n'
        f'<path fill="black" fill-rule="evenodd" d="{cmds}"/>\n</svg>\n'
    )


def _worker_knockout(job):
    kind, font_path, text, seed = job
    rng = random.Random(seed)
    info = {}
    if kind == 'knockout_badge_text':
        geom, info = _sample_knockout_badge(rng, font_path, text, size=SIZE)
    elif kind == 'knockout_icon_bin':
        geom = _sample_knockout_bin_arrow(rng, size=SIZE)
    elif kind == 'triman_arrows':
        geom = _sample_triman_arrows(rng, size=SIZE)
    else:
        geom = _sample_wireframe_box_flaps(rng, size=SIZE)

    if geom is None or geom.is_empty:
        return []
    svg = _geom_to_svg(geom)
    if svg is None:
        return []

    geoms = list(geom.geoms) if hasattr(geom, 'geoms') else [geom]
    yw = union_sdf_and_corners_v9(geoms, SIZE, SIZE)
    xs = []
    modes = _pick_modes(rng)
    for idx, mode in enumerate(modes):
        apply_dehalo = (idx % 2 == 1) and (mode != 'clean_256')
        xs.append(degrade_v12(svg, SIZE, SIZE, mode, rng, apply_dehalo=apply_dehalo))
    info['modes'] = modes
    return [(xs, yw, kind, info)]


def generate_knockout_jobs(fonts, count, seed):
    rng = random.Random(seed)
    jobs = []
    # Mix: 50% knockout_badge_text, 20% knockout_icon_bin, 15% triman_arrows, 15% wireframe_box (interleaved)
    kinds = [
        'knockout_badge_text', 'knockout_icon_bin', 'knockout_badge_text', 'triman_arrows',
        'knockout_badge_text', 'wireframe_box', 'knockout_badge_text', 'knockout_icon_bin',
        'knockout_badge_text', 'triman_arrows', 'knockout_badge_text', 'wireframe_box',
        'knockout_badge_text', 'knockout_icon_bin', 'knockout_badge_text', 'knockout_badge_text',
        'knockout_icon_bin', 'triman_arrows', 'wireframe_box', 'knockout_badge_text',
    ]
    for idx in range(count * 2):
        kind = kinds[idx % len(kinds)]
        font = rng.choice(fonts)
        text = rng.choice(BADGE_LABELS)
        jobs.append((kind, font, text, seed * 100000 + idx))
    return jobs


def save_qc(jobs, out_png, max_samples=12):
    out_png.parent.mkdir(parents=True, exist_ok=True)
    thumbs = []
    seen = {}
    for job in jobs:
        cat_hint = job[0]
        if seen.get(cat_hint, 0) >= 3:
            continue
        items = _worker_knockout(job)
        if not items:
            continue
        xs, yw, cat, _info = items[0]
        seen[cat] = seen.get(cat, 0) + 1
        img = np.clip((1.0 - xs[0][0]) * 255.0, 0, 255).astype(np.uint8)
        sdf = yw[0].astype(np.float32)
        cprob = np.clip(yw[1].astype(np.float32), 0.0, 1.0)
        vis = np.stack([img, img, img], axis=-1)
        boundary = np.abs(sdf) < 0.09
        vis[boundary] = [40, 120, 255]
        c_hit = cprob > 0.45
        vis[c_hit] = [255, 50, 50]
        pimg = Image.fromarray(vis)
        ImageDraw.Draw(pimg).text((6, 4), cat, fill=(0, 140, 40))
        thumbs.append(pimg)
        if len(thumbs) >= max_samples:
            break

    cols = 4
    rows = max(1, math.ceil(len(thumbs) / cols))
    canvas = Image.new('RGB', (cols * SIZE, rows * SIZE), (245, 245, 245))
    for i, t in enumerate(thumbs):
        canvas.paste(t, ((i % cols) * SIZE, (i // cols) * SIZE))
    canvas.save(out_png)
    print(f'Saved QC -> {out_png} ({len(thumbs)} tiles, cats={seen})')


def materialize_knockout(out_dir, split_name, jobs, target_targets, workers=12):
    shard_dir = out_dir / f'_shards_{split_name}'
    shard_dir.mkdir(parents=True, exist_ok=True)
    x_shards, yw_shards, idx_parts, cats_all, meta_all = [], [], [], [], []
    c_x, c_yw, c_idx = [], [], []
    yw_cursor, shard_id, done = 0, 0, 0
    import time
    t0 = time.monotonic()

    def flush():
        nonlocal shard_id
        if c_x:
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
        for job, items in zip(jobs, pool.map(_worker_knockout, jobs, chunksize=8)):
            done += 1
            for xs, yw, cat, info in items:
                for xi in xs:
                    c_x.append(xi)
                    c_idx.append(yw_cursor)
                    cats_all.append(cat)
                c_yw.append(yw)
                co_chu = cat == 'knockout_badge_text'
                meta_all.append({'i': yw_cursor, 'split': split_name, 'cat': cat, 'seed': job[3],
                                 'font': Path(job[1]).name if co_chu else None,
                                 'nhom': CHIA_FONT.nhom_cua(job[1]) if co_chu else None, **info})
                yw_cursor += 1
            if len(c_x) >= 1200 or len(c_yw) >= 1000:
                flush()
            if yw_cursor >= target_targets:
                break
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
    parser.add_argument('--out', type=Path, default=Path(r'D:\glyph_vector\v12_multi\data_cache_knockout_r2'),
                        help='thư mục ra; mặc định bản r2 (07/12/2026), không ghi đè cache cũ')
    parser.add_argument('--qc-out', type=Path, default=None)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--thu', type=int, default=0, help='chạy thử: số đích mỗi phần (0 = đủ số mặc định)')
    args = parser.parse_args()

    out_dir = args.out
    if (out_dir / 'prep_summary.json').exists() and not args.qc_only:
        raise SystemExit(f'{out_dir} đã có dữ liệu (prep_summary.json). Không ghi đè; chọn --out khác.')
    out_dir.mkdir(parents=True, exist_ok=True)
    CHIA_FONT.in_bang()
    tr_fonts, va_fonts, te_fonts = KNOCKOUT_TRAIN_FONTS, KNOCKOUT_VAL_FONTS, KNOCKOUT_TEST_FONTS
    n_tr, n_va, n_te = (args.thu,) * 3 if args.thu else (2000, 260, 260)

    train_jobs = generate_knockout_jobs(tr_fonts, count=n_tr, seed=1301)
    if args.qc_only:
        save_qc(train_jobs, args.qc_out or out_dir / 'qc_knockout.png', max_samples=12)
        return

    val_jobs = generate_knockout_jobs(va_fonts, count=n_va, seed=1302)
    test_jobs = generate_knockout_jobs(te_fonts, count=n_te, seed=1303)
    print(f'Fonts train/val/test={len(tr_fonts)}/{len(va_fonts)}/{len(te_fonts)}', flush=True)

    summary = {
        'so_font': CHIA_FONT.meta_font(),
        'train': materialize_knockout(out_dir, 'train', train_jobs, target_targets=n_tr, workers=args.workers),
        'val': materialize_knockout(out_dir, 'val', val_jobs, target_targets=n_va, workers=args.workers),
        'test': materialize_knockout(out_dir, 'test', test_jobs, target_targets=n_te, workers=args.workers),
    }
    (out_dir / 'prep_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('ALL KNOCKOUT DATA DONE!', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
