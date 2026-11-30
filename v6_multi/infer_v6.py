"""Unified V6 inference: single glyphs, multi-glyph lines, touching letters, and full-page TIFF/PNG via stroke-normalized overlap tiling."""
import argparse
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import cairosvg
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy import ndimage

import re
from exporter_v6 import export


def _scale_and_shift_path_d(d_str, sx, sy, dx, dy):
    tokens = re.findall(r'[MLCZ]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', d_str)
    out = []
    coord_idx = 0
    for tok in tokens:
        if tok in ('M', 'L', 'C', 'Z'):
            out.append(tok)
            coord_idx = 0
        else:
            val = float(tok) * (sx if coord_idx % 2 == 0 else sy) + (dx if coord_idx % 2 == 0 else dy)
            out.append(f'{val:.6f}')
            coord_idx += 1
    return ' '.join(out)
from model_v6 import load_v6_model, predict_tiled
from prepare_v6_data import DISTANCE_SCALE, signed_distance_256


def estimate_stroke_width(gray_arr):
    mask = gray_arr < 180
    if not mask.any():
        return 24.0
    edt = ndimage.distance_transform_edt(mask)
    vals = edt[mask]
    # Robust upper-mid stroke thickness estimate (2 * 80th percentile of internal EDT)
    return float(max(2.0, 2.0 * np.percentile(vals, 80)))


def preprocess_arbitrary(gray_img):
    ink = 1.0 - np.asarray(gray_img, dtype=np.float32) / 255.0
    return np.stack((ink, signed_distance_256(ink))).astype(np.float32)


def group_page_lines(gray_arr):
    """Find ink bounding line/cluster regions without overlapping ink across padded borders."""
    mask = gray_arr < 200
    # Connect characters across a full line/word gap while staying tight vertically
    dilated = ndimage.binary_dilation(mask, structure=np.ones((3, 150), dtype=bool))
    lbl, n = ndimage.label(dilated)
    regions = []
    H, W = gray_arr.shape
    for k in range(1, n + 1):
        ys, xs = np.where((lbl == k) & mask)
        if len(ys) < 6:
            continue
        pad = 12
        y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
        x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
        regions.append((k, x0, y0, x1, y1))
    return lbl, mask, regions


def vectorize_image(model, device, image, config, target_stroke_px=22.0, mode='auto'):
    rgba = ImageOps.exif_transpose(image).convert('RGBA')
    white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
    white.alpha_composite(rgba)
    gray = white.convert('RGB').convert('L')
    orig_w, orig_h = gray.size
    gray_arr = np.asarray(gray)

    if mode == 'single' or (orig_w <= 256 and orig_h <= 256):
        # Single-patch mode or already cropped
        if orig_w == 256 and orig_h == 256 and mode == 'already_framed':
            x = preprocess_arbitrary(gray)
            field = predict_tiled(model, x, device)
            svg, info = export(field, config, width=256, height=256)
            return svg, svg, info

    # Auto line/cluster detection across arbitrary pages
    lbl, mask, regions = group_page_lines(gray_arr)
    if not regions:
        raise ValueError('No dark glyphs found on light background')

    page_d_parts = []
    norm_preview_svg = None
    total_anchors = 0
    total_cubics = 0
    total_lines = 0
    total_contours = 0
    fallbacks = 0

    for reg_id, x0, y0, x1, y1 in regions:
        crop_arr = gray_arr[y0:y1, x0:x1].copy()
        other_ink = mask[y0:y1, x0:x1] & (lbl[y0:y1, x0:x1] != reg_id)
        if other_ink.any():
            crop_arr[other_ink] = 255
        crop = Image.fromarray(crop_arr, mode='L')
        cw, ch = crop.size
        stroke_px = estimate_stroke_width(np.asarray(crop))
        scale = float(np.clip(target_stroke_px / max(2.0, stroke_px), 0.75, 3.2))
        sw = max(16, int(round(cw * scale)))
        sh = max(16, int(round(ch * scale)))
        scaled_crop = crop.resize((sw, sh), Image.Resampling.LANCZOS)

        x_in = preprocess_arbitrary(scaled_crop)
        field = predict_tiled(model, x_in, device, tile_size=256, overlap=64)
        # Export in calibrated (sw, sh) stroke-normalized space, then scale back 1/scale to page coordinates
        sub_svg, sub_info = export(field, config, width=sw, height=sh)
        if len(regions) == 1:
            norm_preview_svg = sub_svg
        path_el = ET.fromstring(sub_svg).find('.//{http://www.w3.org/2000/svg}path')
        if path_el is not None and path_el.attrib.get('d', '').strip():
            page_d_parts.append(_scale_and_shift_path_d(path_el.attrib['d'], cw / sw, ch / sh, x0, y0))
        total_anchors += sub_info['anchor_points']
        total_cubics += sub_info.get('cubic_segments', sub_info['anchor_points'])
        total_lines += sub_info.get('line_segments', 0)
        total_contours += sub_info['closed_contours']
        fallbacks += int(sub_info['legacy_fallback'])

    # Emit one <path> per region so independent lines/clusters never XOR each other
    paths_xml = '\n'.join(
        f'<path fill="black" fill-rule="evenodd" d="{dp}"/>' for dp in page_d_parts
    )
    page_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{orig_w}" height="{orig_h}" viewBox="0 0 {orig_w} {orig_h}">\n'
        f'{paths_xml}\n</svg>\n'
    )
    if norm_preview_svg is None:
        norm_preview_svg = page_svg

    info = {
        'regions_processed': len(regions),
        'original_size': [orig_w, orig_h],
        'closed_contours': total_contours,
        'anchor_points': total_anchors,
        'cubic_segments': total_cubics,
        'line_segments': total_lines,
        'legacy_fallback_regions': fallbacks,
        'optimizer': config,
    }
    return page_svg, norm_preview_svg, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('image', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=root / 'run_v6/best.pt')
    parser.add_argument('--config', type=Path, default=root / 'run_v6/export_config.json')
    parser.add_argument('--output', type=Path, default=Path('v6_prediction.svg'))
    parser.add_argument('--already-framed', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = load_v6_model(bundle, device=device)
    config = json.loads(args.config.read_text())

    with Image.open(args.image) as im:
        page_svg, crop_svg, info = vectorize_image(
            model, device, im, config, mode=('already_framed' if args.already_framed else 'auto')
        )

    orig_w, orig_h = info['original_size']
    orig_dpi = im.info.get('dpi') if hasattr(im, 'info') else None
    if orig_dpi and isinstance(orig_dpi, tuple) and orig_dpi[0] > 0 and orig_dpi[1] > 0:
        w_mm = orig_w * 25.4 / float(orig_dpi[0])
        h_mm = orig_h * 25.4 / float(orig_dpi[1])
        page_svg_mm = page_svg.replace(
            f'width="{orig_w}" height="{orig_h}"',
            f'width="{w_mm:.6f}mm" height="{h_mm:.6f}mm"',
            1,
        )
    else:
        page_svg_mm = page_svg

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(crop_svg, encoding='utf-8')
    page_path = args.output.with_name(args.output.stem + '_page.svg')
    page_path.write_text(page_svg_mm, encoding='utf-8')
    pdf_path = args.output.with_name(args.output.stem + '_page.pdf')
    cairosvg.svg2pdf(bytestring=page_svg_mm.encode('utf-8'), write_to=str(pdf_path))
    cairosvg.svg2png(bytestring=crop_svg.encode(), background_color='white', write_to=str(args.output.with_suffix('.png')))
    report = {
        'neural_model_used': True,
        'revision': bundle.get('revision'),
        'epoch': bundle.get('epoch'),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'input_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
        'source': args.image.name,
        **info,
    }
    args.output.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
