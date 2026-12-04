"""Separate raster/model/corner/curve-fit errors on the FR regression crop.

Existing models and exporters are imported unchanged. Outputs are experimental.
The user image is regression-only, never a vector ground-truth training target.
"""
import argparse
import io
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if os.name == 'nt':
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')
sys.path.insert(0, str(REPO / 'v12_multi'))
import cairosvg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from skimage.measure import find_contours
from compact_curves_v12 import field_to_svg
from exporter_v12 import _parse_svg_contours
from infer_v12 import preprocess_arbitrary
from model_v10 import load_v10_model, predict_tiled_dual
import infer_v12
from input_profile import classify_input

BOX = (676, 90, 752, 158)


def polygon_svg(field):
    h, w = field.shape
    parts = []
    for ring in find_contours(np.pad(field, 1, constant_values=-1), 0, fully_connected='high'):
        xy = np.column_stack((ring[:, 1] - .5, ring[:, 0] - .5))
        if len(xy) < 4:
            continue
        parts.append('M ' + ' L '.join(f'{x:.5f} {y:.5f}' for x, y in xy) + ' Z')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="white"/>'
            f'<path fill="black" fill-rule="evenodd" d="{" ".join(parts)}"/></svg>')


def render(svg, width, height, invert=False):
    im = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(),
                                              output_width=width, output_height=height,
                                              background_color='white'))).convert('RGB')
    return ImageOps.invert(im) if invert else im


def tangent(q, end):
    vs = q[-1] - q[-2::-1] if end else q[1:] - q[0]
    return next((v / np.linalg.norm(v) for v in vs if np.linalg.norm(v) > 1e-9), np.zeros(2))


def audit_counter(svg, scale):
    nodes = []
    for p in ET.fromstring(svg).findall('.//{http://www.w3.org/2000/svg}path'):
        for segs in _parse_svg_contours(p.get('d', '')):
            pts = np.vstack([q for _, q in segs]) / scale
            lo, hi = pts.min(0), pts.max(0)
            # Select only the small R counter, not the outer R or F.
            if not (41 < lo[0] < 48 and hi[0] < 65 and 10 < lo[1] < 20 and hi[1] < 36):
                continue
            for i, (_, q) in enumerate(segs):
                xy = q[0] / scale
                a, b = tangent(segs[i-1][1], True), tangent(q, False)
                angle = float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))
                if xy[0] > 49 and angle > 15:
                    nodes.append({'xy_source': (xy + np.array(BOX[:2])).tolist(),
                                  'tangent_jump_deg': angle})
    return nodes


def production_probe(model, device, image, out):
    gray = infer_v12._load_gray(image)
    profile = classify_input(np.asarray(gray))
    regions = infer_v12.adaptive_line_grouping(np.asarray(gray), profile['profile'])[2]
    captured = []
    original_predict = infer_v12.predict_tiled_dual

    def capture(*a, **kw):
        field, corner = original_predict(*a, **kw)
        captured.append((field, corner))
        return field, corner

    infer_v12.predict_tiled_dual = capture
    config = json.loads((REPO/'v6_multi/run_v6/export_config.json').read_text())
    try:
        _, _, info = infer_v12.vectorize_image(model, device, image, config)
    finally:
        infer_v12.predict_tiled_dual = original_predict
    descriptions = []
    for (_, x0, y0, x1, y1), (field, cp) in zip(regions, captured):
        if not (x0 <= 712 <= x1 and y0 <= 122 <= y1):
            continue
        h, w = field.shape
        sx, sy = (x1-x0)/w, (y1-y0)/h
        np.savez_compressed(out/'production_fr_fields.npz', sdf=field, corner=cp,
                            bbox=[x0,y0,x1,y1], scale_xy=[1/sx,1/sy])
        variants = {'MODEL ZERO': polygon_svg(field)}
        for label, corner, cleanup in [('PRED CORNER',cp,'full'),
                                        ('NO CLEAN',cp,'off'),
                                        ('ZERO CORNER',np.zeros_like(cp),'full')]:
            variants[label] = field_to_svg(field,width=w,height=h,corner_prob=corner,
                                           cleanup_mode=cleanup,**config)[0]
        tiles = [gray.crop(BOX).convert('RGB').resize((456,408),Image.Resampling.BICUBIC)]
        for label, svg in variants.items():
            root = ET.fromstring(svg)
            paths = []
            for p in root.findall('.//{http://www.w3.org/2000/svg}path'):
                paths.append(infer_v12._scale_and_shift_path_d(p.get('d',''),sx,sy,x0,y0))
            page = (f'<svg xmlns="http://www.w3.org/2000/svg" width="456" height="408" '
                    f'viewBox="676 90 76 68"><rect x="676" y="90" width="76" height="68" fill="white"/>'
                    + ''.join(f'<path fill="black" fill-rule="evenodd" d="{p}"/>' for p in paths)+'</svg>')
            (out/f'production_{label.lower().replace(" ","_")}.svg').write_text(page)
            tiles.append(render(page,456,408))
        sheet=Image.new('RGB',(456*len(tiles),436),'white')
        d=ImageDraw.Draw(sheet)
        for i,(label,tile) in enumerate(zip(['SOURCE']+list(variants),tiles)):
            sheet.paste(tile,(456*i,28));d.text((456*i+8,8),label,fill='black')
        sheet.save(out/'production_ablation.png')
        descriptions.append({'region_bbox':[x0,y0,x1,y1],'field_wh':[w,h],
                             'source_to_model_scale_xy':[1/sx,1/sy]})
    return {'regions':descriptions,'production_info':info}


def main(args):
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_v10_model(torch.load(args.checkpoint, map_location='cpu', weights_only=True), device)
    src = Image.open(args.image).convert('L').crop(BOX)
    production = production_probe(model, device, Image.open(args.image), args.out)
    w, h = src.size
    rows, records = [], []
    for polarity in ('native_white_on_black', 'inverted_black_on_white'):
        for scale in (1, 2, 4):
            base = ImageOps.invert(src) if polarity.startswith('inverted') else src
            im = base.resize((w*scale, h*scale), Image.Resampling.LANCZOS)
            x = preprocess_arbitrary(im)
            sdf, cp = predict_tiled_dual(model, x, device)
            key = f'{polarity}_{scale}x'
            invert = polarity.startswith('inverted')
            # Columns: source, model zero contour, fit with predicted corner map,
            # same model field but zero corner probability, zero corner + no cleanup.
            svgs = {'model_zero_contour': polygon_svg(sdf)}
            for name, corner, cleanup in [('predicted_corner_full', cp, 'full'),
                                           ('zero_corner_full', np.zeros_like(cp), 'full'),
                                           ('zero_corner_no_cleanup', np.zeros_like(cp), 'off')]:
                svg, info = field_to_svg(sdf, width=w*scale, height=h*scale,
                                         corner_prob=corner, cleanup_mode=cleanup)
                svgs[name] = svg
                (args.out / f'{key}_{name}.svg').write_text(svg)
                records.append({'case': key, 'variant': name,
                                'counter_false_sharp_nodes': audit_counter(svg, scale),
                                'anchors': info['anchor_points']})
            # Save the raster-derived input zero contour as well, without claiming vector GT.
            svgs['input_zero_contour'] = polygon_svg(x[1])
            tiles = [src.convert('RGB').resize((w*5, h*5), Image.Resampling.BICUBIC)]
            tiles += [render(svgs[n], w*5, h*5, invert) for n in
                      ['input_zero_contour', 'model_zero_contour', 'predicted_corner_full',
                       'zero_corner_full', 'zero_corner_no_cleanup']]
            row = Image.new('RGB', (w*5*6, h*5+28), 'white')
            d = ImageDraw.Draw(row)
            for i, (label, tile) in enumerate(zip(['SOURCE', 'INPUT ZERO', 'MODEL ZERO',
                                                  'PRED CORNER', 'ZERO CORNER', 'ZERO + NO CLEAN'], tiles)):
                row.paste(tile, (i*w*5, 28)); d.text((i*w*5+5, 8), label, fill='black')
            row.save(args.out / f'{key}.png')
            rows.append(key)
            print(key, 'completed', flush=True)
    (args.out / 'diagnostics.json').write_text(json.dumps({'device': str(device),
        'checkpoint': str(args.checkpoint), 'crop_xyxy': BOX, 'production': production,
        'records': records}, indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', type=Path, default=Path(r'C:\Users\Admin\Downloads\Gemini_Generated_Image_m8w7ckm8w7ckm8w7.tif'))
    ap.add_argument('--checkpoint', type=Path, default=REPO/'v12_multi/run_v12_embassy/best.pt')
    ap.add_argument('--out', type=Path, default=REPO/'outputs/Gemini_m8w7_research')
    main(ap.parse_args())
