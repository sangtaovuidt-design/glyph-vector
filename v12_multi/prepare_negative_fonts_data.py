"""Prepare V12-NegativeFonts cache: reverse-knockout (white-on-black) across ALL font families (Sans/Condensed, Serif, Slab, Calligraphy/Script) in Latin, Vietnamese, Cyrillic & Packaging codes."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import argparse
import json
import math
import multiprocessing as mp
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.affinity import rotate as shp_rotate, translate
from shapely.geometry import Point as ShpPoint, box
from shapely.ops import unary_union

from micro_fillet_primitives import _geom_to_svg_cmd
from prepare_v12_data import (
    SIZE,
    _merge_npy_shards,
    degrade_v12,
    draw_ultrafine_placements,
    union_sdf_and_corners_v9,
)
from v7_shaping import get_font_bundle, shape_text_runs

WIN_FONTS = Path(r'C:\Windows\Fonts')
V7_LATIN = Path(r'D:\glyph_vector\v7_fonts\latin_callig')
V7_INST = Path(r'D:\glyph_vector\v7_fonts\instanced')
V8_INST = Path(r'D:\glyph_vector\v8_fonts\instanced')
OFL = Path(r'D:\glyph_vector\hoc_huan_luyen\font_ofl')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hoc_huan_luyen' / 'cong_cu'))
from font_tu_so import chia_font, ghi_meta_jsonl  # noqa: E402

# MỘT danh sách font, không chia phần. Phần train/val/test của từng font do sổ font chung quyết
# (hoc_huan_luyen/so_font.json, BH-001/BH-013). Font thiếu hoặc không hợp lệ thì dừng, không lọc âm thầm (BH-006).
# Bản r2 (07/12/2026): bỏ UTM Centur (khong_dung_cho_du_lieu_moi); sửa đường dẫn v8 (instanced/) bị lọc âm thầm ở bản cũ;
# Century725 Cn chuyển sang neg_serif (là serif hẹp); thêm font val/test để mỗi loại mẫu có ít nhất 3 nhóm.
FONT_POOL = [
    # 1. Sans & Condensed Packaging Fonts
    (WIN_FONTS / 'ARIALN.TTF', 'neg_sans_cond'),
    (WIN_FONTS / 'ARIALNB.TTF', 'neg_sans_cond'),
    (WIN_FONTS / 'arial.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'arialbd.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Swis721 Cn BT Roman.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Swis721 Cn BT Bold.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Swis721 BlkCn BT Black.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'swissc.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'swisscb.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'UTM Swiss Condensed.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'UTM Swiss CondensedBold.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'UTM HelveBold.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'UTM Bebas.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'UTM Alter Gothic.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'bahnschrift.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Montserrat-Bold.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Montserrat-SemiBold.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Montserrat-Medium.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Montserrat-Regular.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Futura Md BT Medium.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Futura Bk BT Book.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'segoeui.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'segoeuib.ttf', 'neg_sans_cond'),
    (V8_INST / 'nunito_Nunito[wght]_w700.ttf', 'neg_sans_cond'),
    (V8_INST / 'rubik_Rubik[wght]_w700.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'trebucbd.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Oswald-Regular.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Oswald-Bold.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Humnst777 Cn BT.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Humnst777 Cn BT Bold.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'NewsGoth BT Roman.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'NewsGoth BT Bold.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'OpenSans-Bold.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Candara.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Candarab.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'UTM Kabel KT.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'Geometr415 Blk BT Black.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'GOTHIC.TTF', 'neg_sans_cond'),
    (WIN_FONTS / 'GOTHICB.TTF', 'neg_sans_cond'),
    (V8_INST / 'fredoka_Fredoka[wdth,wght]_w400.ttf', 'neg_sans_cond'),
    (V8_INST / 'fredoka_Fredoka[wdth,wght]_w600.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'UTM Iron Gothic.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'calibri.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'calibrib.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'impact.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'UTM Avo.ttf', 'neg_sans_cond'),
    (WIN_FONTS / 'UTM AvoBold.ttf', 'neg_sans_cond'),

    # 2. Classic & High-Contrast Serifs
    (WIN_FONTS / 'times.ttf', 'neg_serif'),
    (WIN_FONTS / 'timesbd.ttf', 'neg_serif'),
    (WIN_FONTS / 'timesi.ttf', 'neg_serif'),
    (WIN_FONTS / 'timesbi.ttf', 'neg_serif'),
    (WIN_FONTS / 'pala.ttf', 'neg_serif'),
    (WIN_FONTS / 'palab.ttf', 'neg_serif'),
    (WIN_FONTS / 'Century751 No2 BT Bold.ttf', 'neg_serif'),
    (WIN_FONTS / 'Century751 BT Roman.ttf', 'neg_serif'),
    (V8_INST / 'playfairdisplay_PlayfairDisplay[wght]_w400.ttf', 'neg_serif'),
    (V8_INST / 'playfairdisplay_PlayfairDisplay[wght]_w700.ttf', 'neg_serif'),
    (OFL / 'prata' / 'Prata-Regular.ttf', 'neg_serif'),
    (WIN_FONTS / 'Bodoni Bd BT Bold.ttf', 'neg_serif'),
    (WIN_FONTS / 'Bodoni Bk BT Book.ttf', 'neg_serif'),
    (WIN_FONTS / 'Bodoni Bk BT Book Italic.ttf', 'neg_serif'),
    (WIN_FONTS / 'Bodoni Bd BT Bold Italic.ttf', 'neg_serif'),
    (V8_INST / 'cormorantgaramond_CormorantGaramond[wght]_w400.ttf', 'neg_serif'),
    (V8_INST / 'cormorantgaramond_CormorantGaramond[wght]_w600.ttf', 'neg_serif'),
    (OFL / 'abrilfatface' / 'AbrilFatface-Regular.ttf', 'neg_serif'),
    (OFL / 'dmserifdisplay' / 'DMSerifDisplay-Regular.ttf', 'neg_serif'),
    (WIN_FONTS / 'cambriab.ttf', 'neg_serif'),
    (WIN_FONTS / 'georgia.ttf', 'neg_serif'),
    (WIN_FONTS / 'georgiab.ttf', 'neg_serif'),
    (WIN_FONTS / 'georgiai.ttf', 'neg_serif'),
    (WIN_FONTS / 'Century725 Cn BT.ttf', 'neg_serif'),
    (WIN_FONTS / 'CENTURY.TTF', 'neg_serif'),
    (WIN_FONTS / 'constan.ttf', 'neg_serif'),
    (WIN_FONTS / 'constanb.ttf', 'neg_serif'),
    (WIN_FONTS / 'DeVinne Txt BT.ttf', 'neg_serif'),
    (WIN_FONTS / 'UTM ClassizismAntiqua.ttf', 'neg_serif'),

    # 3. Heavy Slab Serif & Display
    (WIN_FONTS / 'Clarendon BT Bold.ttf', 'neg_slab'),
    (WIN_FONTS / 'Clarendon Blk BT Black.ttf', 'neg_slab'),
    (WIN_FONTS / 'Clarendon BT Roman.ttf', 'neg_slab'),
    (WIN_FONTS / 'Clarendon Lt BT Light.ttf', 'neg_slab'),
    (WIN_FONTS / 'GeoSlab703 Md BT Bold.ttf', 'neg_slab'),
    (WIN_FONTS / 'GeoSlab703 Md BT Medium.ttf', 'neg_slab'),
    (WIN_FONTS / 'UTM Rockwell.ttf', 'neg_slab'),
    (WIN_FONTS / 'AlfaSlabOne-Regular.ttf', 'neg_slab'),
    (WIN_FONTS / 'RobotoSlab-Bold.ttf', 'neg_slab'),
    (WIN_FONTS / 'RobotoSlab-Regular.ttf', 'neg_slab'),
    (WIN_FONTS / 'RobotoSlab-Medium.ttf', 'neg_slab'),
    (WIN_FONTS / 'RobotoSlab-SemiBold.ttf', 'neg_slab'),
    (OFL / 'bitter' / 'instanced' / 'bitter_Bitter[wght]_w400.ttf', 'neg_slab'),
    (OFL / 'bitter' / 'instanced' / 'bitter_Bitter[wght]_w700.ttf', 'neg_slab'),
    (WIN_FONTS / 'Schadow BT Roman.ttf', 'neg_slab'),
    (WIN_FONTS / 'Schadow BT Bold.ttf', 'neg_slab'),
    (WIN_FONTS / 'Bevan-Regular.ttf', 'neg_slab'),
    (OFL / 'arvo' / 'Arvo-Regular.ttf', 'neg_slab'),
    (OFL / 'arvo' / 'Arvo-Bold.ttf', 'neg_slab'),
    (WIN_FONTS / 'UTM Copperplate.ttf', 'neg_slab'),
    (WIN_FONTS / 'UTM CopperplateB.ttf', 'neg_slab'),
    (WIN_FONTS / 'News701 BT Bold.ttf', 'neg_slab'),
    (WIN_FONTS / 'News706 BT Bold.ttf', 'neg_slab'),
    (OFL / 'zillaslab' / 'ZillaSlab-Regular.ttf', 'neg_slab'),
    (OFL / 'zillaslab' / 'ZillaSlab-Bold.ttf', 'neg_slab'),
    (WIN_FONTS / 'EngraversGothic BT.ttf', 'neg_slab'),

    # 4. Calligraphy & Connecting Scripts
    (WIN_FONTS / 'Embassy BT.ttf', 'neg_script'),
    (WIN_FONTS / 'UTM EdwardianKT.ttf', 'neg_script'),
    (WIN_FONTS / 'UTM EdwardianB.ttf', 'neg_script'),
    (WIN_FONTS / 'UTM Scriptina KT.ttf', 'neg_script'),
    (WIN_FONTS / 'UTM French Vanilla.ttf', 'neg_script'),
    (WIN_FONTS / 'Kaufmann BT.ttf', 'neg_script'),
    (WIN_FONTS / 'segoesc.ttf', 'neg_script'),
    (WIN_FONTS / 'segoescb.ttf', 'neg_script'),
    (WIN_FONTS / 'MTCORSVA.TTF', 'neg_script'),
    (WIN_FONTS / 'VnMonotype-corsiva-Italic.TTF', 'neg_script'),
    (V7_LATIN / 'greatvibes/GreatVibes-Regular.ttf', 'neg_script'),
    (V7_LATIN / 'lobster/Lobster-Regular.ttf', 'neg_script'),
    (V7_LATIN / 'pacifico/Pacifico-Regular.ttf', 'neg_script'),
    (V7_LATIN / 'parisienne/Parisienne-Regular.ttf', 'neg_script'),
    (V7_LATIN / 'tangerine/Tangerine-Bold.ttf', 'neg_script'),
    (V7_INST / 'dancingscript_DancingScript[wght]_w700.ttf', 'neg_script'),
    (V7_LATIN / 'alexbrush/AlexBrush-Regular.ttf', 'neg_script'),
    (V7_LATIN / 'allura/Allura-Regular.ttf', 'neg_script'),
    (WIN_FONTS / 'UTM Silk Script.ttf', 'neg_script'),
    (WIN_FONTS / 'UTM IsadoraR.ttf', 'neg_script'),
    (WIN_FONTS / 'UTM Brushtip-C.ttf', 'neg_script'),
    (V7_LATIN / 'marckscript/MarckScript-Regular.ttf', 'neg_script'),
    (V7_LATIN / 'sacramento/Sacramento-Regular.ttf', 'neg_script'),
    (WIN_FONTS / 'UTM Wedding K&T.ttf', 'neg_script'),
]

CHIA_FONT = chia_font(FONT_POOL, nguon='negfonts', so_nhom_toi_thieu={'val': 3, 'test': 3})
TRAIN_FONT_SPECS = CHIA_FONT.danh_sach('train')
VAL_FONT_SPECS = CHIA_FONT.danh_sach('val')
TEST_FONT_SPECS = CHIA_FONT.danh_sach('test')

BADGE_TOKENS = [
    'FR', 'CE', 'EAC', 'PAP 21', 'PP 05', 'LDPE', 'HDPE', 'ALU', 'FE', 'BIO',
    'VIP', 'HOT', 'NEW', 'MAX', 'PRO', 'NET 250g', '2026', 'ISO', '100%', 'OK',
]

LATIN_VI_WORDS = [
    'Ocean', 'Delicatessen', 'Premium', 'Natural', 'Signature', 'Quality',
    'Classic', 'Reserve', 'Original', 'Authentic', 'Artisan', 'Fresh',
    'Đặc Sản', 'Khuyến Mãi', 'Hảo Hảo', 'Chính Hãng', 'Chất Lượng', 'Việt Nam',
    'Thành Phần', 'Hướng Dẫn', 'Bảo Quản', 'Ngày SX',
]

CYRILLIC_WORDS = [
    'СОСТАВ', 'ГОСТ', 'МАССА', 'КАЧЕСТВО', 'СДЕЛАНО', 'ПРОДУКТ', 'УПАКОВКА',
    'ДАТА', 'СРОК', 'СВЕЖИЙ', 'НАТУРАЛЬНЫЙ', 'ПРЕМИУМ', 'ВКУС',
]

MULTI_LINES = [
    ('FR', 'INFO-TRI'),
    ('PAP 21', 'RECYCLE'),
    ('NET WT.', '250g / 8.8oz'),
    ('PREMIUM', 'QUALITY'),
    ('BEST BEFORE', '12 / 2026'),
    ('СОСТАВ:', '100% НАТУР.'),
    ('SẢN XUẤT', 'VIỆT NAM'),
    ('SPECIAL', 'EDITION'),
]


def _filter_supported_text(font_path, text):
    b = get_font_bundle(font_path, 0)
    cmap = b['cmap']
    if all(ch.isspace() or ord(ch) in cmap for ch in text):
        return text.strip()
    return ''


def _shape_text_geom(font_path, text, target_h, shear=0.0, tracking=0.02):
    clean = _filter_supported_text(font_path, text)
    if len(clean) < 2:
        return None
    placed, _ = shape_text_runs(font_path, 0, clean, target_h, shear, tracking, False)
    if not placed:
        return None
    geoms, _ = draw_ultrafine_placements(font_path, 0, placed, 1.0, 0.0, 0.0)
    if not geoms:
        return None
    u = unary_union(geoms)
    return None if u.is_empty else u


def _rounded_rect(x0, y0, x1, y1, r):
    b = box(x0, y0, x1, y1)
    if r <= 0.2:
        return b
    rc = min(r, 0.45 * min(x1 - x0, y1 - y0))
    return b.buffer(-rc, join_style=2).buffer(rc, resolution=16)


def _sample_negative_font_sample(rng, font_path, cat, size=256):
    # Pick text appropriate for font glyph coverage (fallback cleanly to ASCII)
    if cat == 'neg_script':
        candidates = [w for w in LATIN_VI_WORDS if w.isascii()] + ['Elegant', 'Royal', 'Script', 'Sweet']
    elif rng.random() < 0.25:
        candidates = CYRILLIC_WORDS + LATIN_VI_WORDS + BADGE_TOKENS
    else:
        candidates = BADGE_TOKENS + LATIN_VI_WORDS

    rng.shuffle(candidates)
    layout = rng.choices(
        ['neg_full_slab', 'neg_pill_badge', 'neg_multi_line', 'neg_framed_tab', 'neg_ribbon_oval'],
        weights=[0.26, 0.26, 0.20, 0.16, 0.12],
        k=1,
    )[0]
    info = {'layout': layout}

    text_geom = None
    if layout == 'neg_multi_line' and cat != 'neg_script':
        top_txt, bot_txt = rng.choice(MULTI_LINES)
        g1 = _shape_text_geom(font_path, top_txt, float(rng.uniform(34.0, 48.0)), tracking=float(rng.uniform(0.01, 0.06)))
        g2 = _shape_text_geom(font_path, bot_txt, float(rng.uniform(24.0, 34.0)), tracking=float(rng.uniform(0.01, 0.05)))
        if g1 is not None and g2 is not None:
            b1, b2 = g1.bounds, g2.bounds
            w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
            w2, h2 = b2[2] - b2[0], b2[3] - b2[1]
            max_w = size * 0.78
            sc = min(1.0, max_w / max(w1, w2, 1.0))
            g1 = translate(g1, xoff=-(b1[0] + b1[2]) * 0.5, yoff=-b1[3] - 6.0)
            g2 = translate(g2, xoff=-(b2[0] + b2[2]) * 0.5, yoff=-b2[1] + 6.0)
            u = unary_union([g1, g2])
            if sc < 1.0:
                from shapely.affinity import scale as shp_scale
                u = shp_scale(u, xfact=sc, yfact=sc, origin=(0, 0))
            text_geom = u
            info.update(text=f'{top_txt} / {bot_txt}', text_h=round(float(u.bounds[3] - u.bounds[1]), 1))

    if text_geom is None:
        # Single/word line across huge height spectrum: crisp small 28-46px up to bold closeup 68-112px
        target_h = float(rng.uniform(32.0, 96.0))
        if cat == 'neg_script':
            target_h = float(rng.uniform(48.0, 108.0))
        for cand in candidates[:8]:
            if len(cand) > 10 and target_h > 56.0:
                cand = cand[:6].strip()
            g = _shape_text_geom(font_path, cand, target_h, shear=(float(rng.uniform(-0.14, 0.14)) if rng.random() < 0.25 else 0.0), tracking=float(rng.uniform(0.0, 0.06)))
            if g is None:
                continue
            bx0, by0, bx1, by1 = g.bounds
            tw, th = bx1 - bx0, by1 - by0
            if tw < 16.0 or th < 16.0:
                continue
            if tw > size * 0.80:
                sc = (size * 0.78) / tw
                from shapely.affinity import scale as shp_scale
                g = shp_scale(g, xfact=sc, yfact=sc, origin=((bx0 + bx1) * 0.5, (by0 + by1) * 0.5))
                bx0, by0, bx1, by1 = g.bounds
            if (by1 - by0) < 18.0:
                continue
            text_geom = translate(g, xoff=-(bx0 + bx1) * 0.5, yoff=-(by0 + by1) * 0.5)
            info.update(text=cand, text_h=round(float(by1 - by0), 1), target_h=round(target_h, 1))
            break

    if text_geom is None or text_geom.is_empty:
        return None, info

    cx = size * 0.5 + rng.uniform(-10.0, 10.0)
    cy = size * 0.5 + rng.uniform(-10.0, 10.0)
    tgeom = translate(text_geom, xoff=cx, yoff=cy)
    bx0, by0, bx1, by1 = tgeom.bounds
    tw, th = bx1 - bx0, by1 - by0

    if layout == 'neg_full_slab':
        # Mix full-bleed solid black background and padded dark rectangular slabs
        if rng.random() < 0.50:
            bg = box(0.0, 0.0, float(size), float(size))
        else:
            pad = float(rng.uniform(18.0, 42.0))
            bg = _rounded_rect(max(6.0, bx0 - pad), max(6.0, by0 - pad), min(size - 6.0, bx1 + pad), min(size - 6.0, by1 + pad), float(rng.choice([0.0, 8.0, 18.0])))
    elif layout == 'neg_pill_badge':
        pad_x = float(rng.uniform(16.0, 30.0))
        pad_y = float(rng.uniform(14.0, 26.0))
        x0, y0, x1, y1 = max(8.0, bx0 - pad_x), max(8.0, by0 - pad_y), min(size - 8.0, bx1 + pad_x), min(size - 8.0, by1 + pad_y)
        r = 0.5 * (y1 - y0) if rng.random() < 0.5 else float(rng.uniform(12.0, 26.0))
        bg = _rounded_rect(x0, y0, x1, y1, r)
    elif layout == 'neg_framed_tab':
        pad_x = float(rng.uniform(14.0, 24.0))
        pad_y = float(rng.uniform(12.0, 22.0))
        x0, y0, x1, y1 = max(10.0, bx0 - pad_x), max(10.0, by0 - pad_y), min(size - 10.0, bx1 + pad_x), min(size - 10.0, by1 + pad_y)
        r = float(rng.uniform(10.0, 24.0))
        tab = _rounded_rect(x0, y0, x1, y1 + 18.0, r)
        bar_h = float(rng.uniform(8.0, 18.0))
        bar = box(x0, y1 - 2.0, min(size - 10.0, x1 + rng.uniform(30.0, 80.0)), min(size - 10.0, y1 - 2.0 + bar_h))
        leg = box(x0, y1 - 2.0, x0 + bar_h, min(size - 10.0, y1 - 2.0 + rng.uniform(35.0, 80.0)))
        bg = unary_union([tab, bar, leg])
    elif layout == 'neg_ribbon_oval':
        rx = min(size * 0.45, tw * 0.5 + float(rng.uniform(24.0, 38.0)))
        ry = min(size * 0.42, th * 0.5 + float(rng.uniform(22.0, 36.0)))
        from shapely.affinity import scale as shp_scale
        oval = ShpPoint(cx, cy).buffer(1.0, resolution=36)
        bg = shp_scale(oval, xfact=rx, yfact=ry, origin=(cx, cy))
    else:  # neg_multi_line panel with subtle border cutout
        pad_x = float(rng.uniform(16.0, 28.0))
        pad_y = float(rng.uniform(14.0, 24.0))
        x0, y0, x1, y1 = max(8.0, bx0 - pad_x), max(8.0, by0 - pad_y), min(size - 8.0, bx1 + pad_x), min(size - 8.0, by1 + pad_y)
        bg = _rounded_rect(x0, y0, x1, y1, float(rng.uniform(10.0, 22.0)))

    out = bg.difference(tgeom).buffer(0)
    if out.is_empty:
        return None, info
    return out, info


def _pick_modes(rng):
    m1 = rng.choices(['clean_256', 'ai_soft_upscale', 'soft_scan'], weights=[0.40, 0.38, 0.22], k=1)[0]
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


def _worker_negfont(job):
    font_path, cat, seed = job
    rng = random.Random(seed)
    geom, info = _sample_negative_font_sample(rng, font_path, cat, size=SIZE)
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
    return [(xs, yw, cat, info)]


def generate_negfont_jobs(font_specs, count, seed):
    rng = random.Random(seed)
    by_cat = {}
    for fp, cat in font_specs:
        by_cat.setdefault(cat, []).append(fp)
    cats = list(by_cat.keys())
    jobs = []
    for idx in range(count * 2):
        cat = cats[idx % len(cats)]
        fp = rng.choice(by_cat[cat])
        jobs.append((fp, cat, seed * 100000 + idx))
    return jobs


def save_qc(jobs, out_png, max_samples=16):
    out_png.parent.mkdir(parents=True, exist_ok=True)
    thumbs, seen = [], {}
    for job in jobs:
        cat_hint = job[1]
        if seen.get(cat_hint, 0) >= 4:
            continue
        items = _worker_negfont(job)
        if not items:
            continue
        xs, yw, cat, _info = items[0]
        seen[cat] = seen.get(cat, 0) + 1
        img = np.clip((1.0 - xs[0][0]) * 255.0, 0, 255).astype(np.uint8)
        sdf = yw[0].astype(np.float32)
        cprob = np.clip(yw[1].astype(np.float32), 0.0, 1.0)
        vis = np.stack([img, img, img], axis=-1)
        vis[np.abs(sdf) < 0.09] = [40, 120, 255]
        vis[cprob > 0.45] = [255, 50, 50]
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


def materialize_negfonts(out_dir, split_name, jobs, target_targets, workers=12):
    shard_dir = out_dir / f'_shards_{split_name}'
    shard_dir.mkdir(parents=True, exist_ok=True)
    x_shards, yw_shards, idx_parts, cats_all, meta_all = [], [], [], [], []
    c_x, c_yw, c_idx = [], [], []
    yw_cursor, shard_id = 0, 0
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
        for job, items in zip(jobs, pool.map(_worker_negfont, jobs, chunksize=8)):
            for xs, yw, cat, info in items:
                for xi in xs:
                    c_x.append(xi)
                    c_idx.append(yw_cursor)
                    cats_all.append(cat)
                c_yw.append(yw)
                meta_all.append({'i': yw_cursor, 'split': split_name, 'font': Path(job[0]).name,
                                 'nhom': CHIA_FONT.nhom_cua(job[0]), 'cat': cat, 'seed': job[2], **info})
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
    np.save(out_dir / f'{split_name}_indices.npy', np.concatenate(idx_parts, axis=0))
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
    parser.add_argument('--out', type=Path, default=Path(r'D:\glyph_vector\v12_multi\data_cache_negfonts_r2'),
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
    print(f'Fonts loaded -> train={len(TRAIN_FONT_SPECS)}, val={len(VAL_FONT_SPECS)}, test={len(TEST_FONT_SPECS)}', flush=True)
    n_tr, n_va, n_te = (args.thu,) * 3 if args.thu else (3200, 300, 300)

    train_jobs = generate_negfont_jobs(TRAIN_FONT_SPECS, count=n_tr, seed=1321)
    if args.qc_only:
        save_qc(train_jobs, args.qc_out or out_dir / 'qc_negfonts.png', max_samples=16)
        return

    val_jobs = generate_negfont_jobs(VAL_FONT_SPECS, count=n_va, seed=1322)
    test_jobs = generate_negfont_jobs(TEST_FONT_SPECS, count=n_te, seed=1323)

    summary = {
        'fonts': {'train': len(TRAIN_FONT_SPECS), 'val': len(VAL_FONT_SPECS), 'test': len(TEST_FONT_SPECS)},
        'so_font': CHIA_FONT.meta_font(),
        'train': materialize_negfonts(out_dir, 'train', train_jobs, target_targets=n_tr, workers=args.workers),
        'val': materialize_negfonts(out_dir, 'val', val_jobs, target_targets=n_va, workers=args.workers),
        'test': materialize_negfonts(out_dir, 'test', test_jobs, target_targets=n_te, workers=args.workers),
    }
    (out_dir / 'prep_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('ALL NEGFONTS DATA DONE!', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
