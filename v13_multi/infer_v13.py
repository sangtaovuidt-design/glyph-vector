"""Standalone V13 monochrome inference: V12-NegFonts neural SDF/Corner + V13 4-C Ellipse Fit + Acute-Tip & Corner Preservation + Micro-Topology Rescue."""
import argparse
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

V12_DIR = str(Path(__file__).resolve().parent.parent / 'v12_multi')
if V12_DIR not in sys.path:
    sys.path.insert(0, V12_DIR)

import cairosvg
import numpy as np
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

from exporter_v13 import export_v13  # noqa: E402
from infer_v12 import (  # noqa: E402
    _load_gray,
    _scale_and_shift_path_d,
    adaptive_line_grouping,
    estimate_stroke_width,
    preprocess_arbitrary,
)
from input_clean_v13 import clean_monochrome_array_v13, preprocess_crop_v13  # noqa: E402
from input_profile import classify_input  # noqa: E402
from model_v10 import load_v10_model, predict_tiled_dual  # noqa: E402


def vectorize_image_v13(model, device, image, config, target_stroke_px=22.0, mode='auto'):
    gray = _load_gray(image)
    orig_w, orig_h = gray.size
    raw_arr = np.asarray(gray)
    input_meta = classify_input(raw_arr)
    gray_arr = clean_monochrome_array_v13(raw_arr)

    if mode == 'already_framed' and orig_w == 256 and orig_h == 256:
        field, cprob = predict_tiled_dual(model, preprocess_arbitrary(Image.fromarray(gray_arr)), device)
        svg, info = export_v13(field, config, width=256, height=256, corner_prob=cprob)
        info['input_profile'] = input_meta
        return svg, svg, info

    lbl, mask, regions = adaptive_line_grouping(gray_arr, input_meta['profile'])
    if not regions:
        raise ValueError('No dark glyphs found on light background')

    page_d_parts, norm_preview_svg = [], None
    total_anchors = total_cubics = total_lines = total_contours = ellipses_4c = 0
    fallback_regions = fallback_comps = total_comps = 0
    tri_violations = extrema_total = extrema_hv = redundant_lines = 0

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
        if max(cw * scale, ch * scale) > 2200:
            scale = min(scale, 2200.0 / max(cw, ch))

        scaled_arr = preprocess_crop_v13(crop_arr, scale, input_meta['profile'])
        sh, sw = scaled_arr.shape

        field, cprob = predict_tiled_dual(model, preprocess_arbitrary(scaled_arr), device, tile_size=256, overlap=64)
        sub_svg, sub_info = export_v13(field, config, width=sw, height=sh, corner_prob=cprob, upscale_factor=scale)
        if len(regions) == 1:
            norm_preview_svg = sub_svg
        path_el = ET.fromstring(sub_svg).find('.//{http://www.w3.org/2000/svg}path')
        if path_el is not None and path_el.attrib.get('d', '').strip():
            page_d_parts.append(_scale_and_shift_path_d(path_el.attrib['d'], cw / sw, ch / sh, x0, y0))
        total_anchors += sub_info['anchor_points']
        total_cubics += sub_info.get('cubic_segments', sub_info['anchor_points'])
        total_lines += sub_info.get('line_segments', 0)
        total_contours += sub_info['closed_contours']
        ellipses_4c += sub_info.get('ellipses_fitted_4c', 0)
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
        'ellipses_fitted_4c': ellipses_4c,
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
    v12_root = root.parent / 'v12_multi'
    parser.add_argument('image', type=Path)
    # Mặc định từ tối 07/12/2026 (người dùng duyệt): trộn 50% trọng số mốc run_v12 + V14 lượt hai ep8
    # (sha256 f79c74f5...). GeoPrim cũ: --checkpoint v13_multi/run_v13_geoprim/best.pt
    parser.add_argument('--checkpoint', type=Path,
                        default=root.parent / 'v14_multi' / 'run_v14_tron' / 'moc_v14b8_a50.pt')
    # Mặc định từ 07/12/2026: cấu hình v6 + làm trơn điểm nối (noi_tron_v13). Muốn hậu xử lý cũ:
    # --config v6_multi/run_v6/export_config.json
    parser.add_argument('--config', type=Path, default=root / 'export_config_noi_tron.json')
    parser.add_argument('--output', type=Path, default=Path('v13_prediction.svg'))
    parser.add_argument('--already-framed', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = json.loads(args.config.read_text(encoding='utf-8'))

    with Image.open(args.image) as im:
        bundle = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        model = load_v10_model(bundle, device=device)
        page_svg, norm_svg, info = vectorize_image_v13(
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
        'revision': 'v13-phase1-monochrome-ellipse-acute-rescue',
        'checkpoint_used': str(args.checkpoint),
        'epoch': bundle.get('epoch'),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'input_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
        'source': args.image.name,
        **info,
    }
    args.output.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, indent=2))
