"""Standalone V12 inference: Input Profiler + Adaptive Line Grouping + Minimal-Anchor Bezier Export."""
import argparse
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import cairosvg
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None

from exporter_v12 import export
from input_profile import classify_input, preprocess_crop
from model_v10 import load_v10_model, predict_tiled_dual


def signed_distance_256(ink):
    ink = np.asarray(ink, dtype=np.float32)
    mask = ink >= 0.5
    distance = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
    distance = distance - np.sign(distance) * 0.5 + ink - mask.astype(np.float32)
    return np.clip(distance / 12.0, -1.0, 1.0).astype(np.float32)


def _scale_and_shift_path_d(d_str, sx, sy, dx, dy):
    tokens = re.findall(r'[MLCZ]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', d_str)
    out, coord_idx = [], 0
    for tok in tokens:
        if tok in ('M', 'L', 'C', 'Z'):
            out.append(tok)
            coord_idx = 0
        else:
            val = float(tok) * (sx if coord_idx % 2 == 0 else sy) + (dx if coord_idx % 2 == 0 else dy)
            out.append(f'{val:.6f}')
            coord_idx += 1
    return ' '.join(out)


def estimate_stroke_width(gray_arr):
    """Estimate thinnest dominant dark or interior-knockout stroke width in pixels."""
    mask = gray_arr < 180
    if not mask.any():
        return 24.0
    edt = ndimage.distance_transform_edt(mask)
    fg_px = float(max(1.5, 2.0 * np.percentile(edt[mask], 80)))

    # Guard against thick solid panels hiding thin reverse-knockout details (e.g. white text/icons inside black badges)
    holes = ndimage.binary_fill_holes(mask) & (~mask)
    if int(holes.sum()) >= 20:
        hlbl, hn = ndimage.label(holes)
        hole_strokes = []
        for k in range(1, hn + 1):
            hm = hlbl == k
            if int(hm.sum()) < 20:
                continue
            vals = ndimage.distance_transform_edt(hm)[hm]
            if int((vals >= 1.2).sum()) >= 16:
                hole_strokes.append(float(max(1.5, 2.0 * np.percentile(vals, 85))))
        if hole_strokes:
            fg_px = min(fg_px, min(hole_strokes))
    return fg_px


def preprocess_arbitrary(gray_img):
    ink = 1.0 - np.asarray(gray_img, dtype=np.float32) / 255.0
    return np.stack((ink, signed_distance_256(ink))).astype(np.float32)


def adaptive_line_grouping(gray_arr, profile_name):
    """Group components along horizontal lines without merging vertically adjacent paragraphs."""
    thresh = 205 if profile_name == 'SoftJpeg' else 200
    mask = gray_arr < thresh
    if profile_name == 'SoftJpeg':
        # Drop isolated <=2-px light-gray JPEG compression specks while keeping dark raindrops/dots
        raw_lbl, raw_n = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        if raw_n > 0:
            areas = np.bincount(raw_lbl.ravel())
            tiny = np.where((areas <= 2) & (np.arange(raw_n + 1) > 0))[0]
            if len(tiny) > 0:
                mins = ndimage.minimum(gray_arr, raw_lbl, index=tiny)
                drop = tiny[mins > 165]
                if len(drop) > 0:
                    mask[np.isin(raw_lbl, drop)] = False

    # Horizontal radius 28, vertical radius 1 (3x28) keeps accents/dots with glyphs while preventing multi-line merge
    dilated = ndimage.binary_dilation(mask, structure=np.ones((3, 28), dtype=bool))
    lbl, n = ndimage.label(dilated)
    regions, (H, W) = [], gray_arr.shape
    for k in range(1, n + 1):
        ys, xs = np.where((lbl == k) & mask)
        if len(ys) < 3:
            continue
        pad = 12
        regions.append((k, max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(W, int(xs.max()) + pad + 1), min(H, int(ys.max()) + pad + 1)))
    return lbl, mask, regions


def _load_gray(image):
    im_t = ImageOps.exif_transpose(image)
    if 'A' in im_t.getbands():
        rgba = im_t.convert('RGBA')
        white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        white.alpha_composite(rgba)
        return white.convert('RGB').convert('L')
    return im_t.convert('L')


def vectorize_image(model, device, image, config, target_stroke_px=22.0, mode='auto'):
    gray = _load_gray(image)
    orig_w, orig_h = gray.size
    gray_arr = np.asarray(gray)
    input_meta = classify_input(gray_arr)

    if mode == 'already_framed' and orig_w == 256 and orig_h == 256:
        field, cprob = predict_tiled_dual(model, preprocess_arbitrary(gray), device)
        svg, info = export(field, config, width=256, height=256, corner_prob=cprob)
        info['input_profile'] = input_meta
        return svg, svg, info

    lbl, mask, regions = adaptive_line_grouping(gray_arr, input_meta['profile'])
    if not regions:
        raise ValueError('No dark glyphs found on light background')

    page_d_parts, norm_preview_svg = [], None
    total_anchors, total_cubics, total_lines, total_contours = 0, 0, 0, 0
    fallback_regions, fallback_comps, total_comps = 0, 0, 0
    tri_violations, extrema_total, extrema_hv, redundant_lines = 0, 0, 0, 0

    for reg_id, x0, y0, x1, y1 in regions:
        crop_arr = gray_arr[y0:y1, x0:x1].copy()
        other_ink = mask[y0:y1, x0:x1] & (lbl[y0:y1, x0:x1] != reg_id)
        if other_ink.any():
            crop_arr[other_ink] = 255
        ch, cw = crop_arr.shape
        stroke_px = estimate_stroke_width(crop_arr)
        max_scale = 4.0 if stroke_px < 4.5 else 3.0
        min_scale = 1.0 if stroke_px <= 40.0 else max(0.75, 36.0 / stroke_px)
        scale = float(np.clip(target_stroke_px / max(1.5, stroke_px), min_scale, max_scale))
        # Guard memory on extra-wide regions
        if max(cw * scale, ch * scale) > 2200:
            scale = min(scale, 2200.0 / max(cw, ch))

        scaled_arr = preprocess_crop(crop_arr, scale, input_meta['profile'])
        sh, sw = scaled_arr.shape

        field, cprob = predict_tiled_dual(model, preprocess_arbitrary(scaled_arr), device, tile_size=256, overlap=64)
        sub_svg, sub_info = export(field, config, width=sw, height=sh, corner_prob=cprob)
        if len(regions) == 1:
            norm_preview_svg = sub_svg
        path_el = ET.fromstring(sub_svg).find('.//{http://www.w3.org/2000/svg}path')
        if path_el is not None and path_el.attrib.get('d', '').strip():
            page_d_parts.append(_scale_and_shift_path_d(path_el.attrib['d'], cw / sw, ch / sh, x0, y0))
        total_anchors += sub_info['anchor_points']
        total_cubics += sub_info.get('cubic_segments', sub_info['anchor_points'])
        total_lines += sub_info.get('line_segments', 0)
        total_contours += sub_info['closed_contours']
        fallback_regions += int(sub_info['legacy_fallback'])
        fallback_comps += sub_info.get('legacy_fallback_components', int(sub_info['legacy_fallback']))
        total_comps += sub_info.get('components_processed', 1)
        tri_violations += sub_info.get('handle_triangle_violations', 0)
        extrema_total += sub_info.get('extrema_total', 0)
        extrema_hv += sub_info.get('extrema_hv_aligned', 0)
        redundant_lines += sub_info.get('redundant_collinear_lines', 0)

    paths_xml = '\n'.join(f'<path fill="black" fill-rule="evenodd" d="{dp}"/>' for dp in page_d_parts)
    page_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{orig_w}" height="{orig_h}" viewBox="0 0 {orig_w} {orig_h}">\n'
        f'{paths_xml}\n</svg>\n'
    )
    if norm_preview_svg is None:
        norm_preview_svg = page_svg

    info = {
        'input_profile': input_meta,
        'regions_processed': len(regions),
        'components_processed': total_comps,
        'original_size': [orig_w, orig_h],
        'closed_contours': total_contours,
        'anchor_points': total_anchors,
        'cubic_segments': total_cubics,
        'line_segments': total_lines,
        'handle_triangle_violations': tri_violations,
        'extrema_total': extrema_total,
        'extrema_hv_aligned': extrema_hv,
        'redundant_collinear_lines': redundant_lines,
        'legacy_fallback_regions': fallback_regions,
        'legacy_fallback_components': fallback_comps,
        'optimizer': config,
    }
    return page_svg, norm_preview_svg, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('image', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=root / 'run_v12' / 'best.pt')
    parser.add_argument('--blur-checkpoint', type=Path, default=root / 'run_v12' / 'best_soft.pt')
    parser.add_argument('--no-blur-routing', action='store_true')
    parser.add_argument('--config', type=Path, default=Path(r'D:\glyph_vector\v6_multi\run_v6\export_config.json'))
    parser.add_argument('--output', type=Path, default=Path('v12_prediction.svg'))
    parser.add_argument('--already-framed', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = json.loads(args.config.read_text(encoding='utf-8'))

    with Image.open(args.image) as im:
        gray_probe = np.asarray(_load_gray(im))
        probe_meta = classify_input(gray_probe)
        chosen_ckpt = args.checkpoint
        if not args.no_blur_routing and probe_meta['profile'] == 'SoftJpeg' and args.blur_checkpoint.exists():
            chosen_ckpt = args.blur_checkpoint

        bundle = torch.load(chosen_ckpt, map_location='cpu', weights_only=True)
        model = load_v10_model(bundle, device=device)
        page_svg, norm_svg, info = vectorize_image(
            model,
            device,
            im,
            config,
            mode='already_framed' if args.already_framed else 'auto',
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(norm_svg, encoding='utf-8')
    page_path = args.output.with_name(args.output.stem + '_page.svg')
    page_path.write_text(page_svg, encoding='utf-8')
    png_path = args.output.with_suffix('.png')
    cairosvg.svg2png(bytestring=page_svg.encode('utf-8'), write_to=str(png_path), background_color='white')

    meta = {
        'neural_model_used': True,
        'dual_head': True,
        'revision': 'v12-minimal-anchor-straight-run',
        'checkpoint_used': str(chosen_ckpt),
        'epoch': bundle.get('epoch'),
        'checkpoint_sha256': hashlib.sha256(chosen_ckpt.read_bytes()).hexdigest(),
        'input_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
        'source': args.image.name,
        **info,
    }
    args.output.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, indent=2))
