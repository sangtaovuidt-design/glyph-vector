"""Inspect per-path SVG anchor/op counts, triangle violations, and render zoomed node overlays for visual audit."""
import argparse
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import cairosvg
import numpy as np
from PIL import Image, ImageDraw

from bezier_cleanup_v12 import audit_contour_structure
from exporter_v12 import _parse_svg_contours


def audit_svg(svg_path: Path):
    root = ET.fromstring(svg_path.read_text(encoding='utf-8'))
    paths = root.findall('.//{http://www.w3.org/2000/svg}path')
    stats = []
    tot = {'M': 0, 'L': 0, 'C': 0, 'Z': 0, 'tri_v': 0, 'red_l': 0, 'ext_tot': 0, 'ext_hv': 0}
    for idx, p in enumerate(paths):
        d = p.attrib.get('d', '')
        toks = re.findall(r'[MLCZ]', d)
        c_m = toks.count('M')
        c_l = toks.count('L')
        c_c = toks.count('C')
        c_z = toks.count('Z')
        contours = _parse_svg_contours(d)
        pts = np.vstack([q[0][None, :] for segs in contours for _, q in segs]) if contours else np.zeros((0, 2))
        bbox = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())] if len(pts) else [0, 0, 0, 0]
        tv = rl = et = ehv = 0
        sub_summaries = []
        for segs in contours:
            if len(segs) < 2:
                continue
            au = audit_contour_structure(segs)
            tv += au['handle_triangle_violations']
            rl += au['redundant_collinear_lines']
            et += au['extrema_total']
            ehv += au['extrema_hv_aligned']
            sub_summaries.append({'ops': len(segs), 'L': sum(op == 'L' for op, _ in segs), 'C': sum(op == 'C' for op, _ in segs)})
        stats.append({'idx': idx, 'M': c_m, 'L': c_l, 'C': c_c, 'Z': c_z, 'tri_v': tv, 'red_l': rl, 'bbox': [round(v, 1) for v in bbox], 'contours': sub_summaries})
        tot['M'] += c_m; tot['L'] += c_l; tot['C'] += c_c; tot['Z'] += c_z
        tot['tri_v'] += tv; tot['red_l'] += rl; tot['ext_tot'] += et; tot['ext_hv'] += ehv
    return {'totals': tot, 'paths': stats}


def render_node_overlay(svg_path: Path, crop_box, out_png: Path, zoom=2):
    svg_txt = svg_path.read_text(encoding='utf-8')
    root = ET.fromstring(svg_txt)
    png_bytes = cairosvg.svg2png(bytestring=svg_txt.encode('utf-8'), background_color='white')
    import io
    im = Image.open(io.BytesIO(png_bytes)).convert('RGB')
    x0, y0, x1, y1 = crop_box
    crop = im.crop((x0, y0, x1, y1)).resize(((x1 - x0) * zoom, (y1 - y0) * zoom), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(crop)
    for p in root.findall('.//{http://www.w3.org/2000/svg}path'):
        for segs in _parse_svg_contours(p.attrib.get('d', '')):
            for op, q in segs:
                ax, ay = q[0]
                if x0 <= ax <= x1 and y0 <= ay <= y1:
                    px, py = (ax - x0) * zoom, (ay - y0) * zoom
                    col = (0, 110, 255) if op == 'L' else (230, 50, 30)
                    r = 3
                    draw.rectangle((px - r, py - r, px + r, py + r), fill=col)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out_png)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('svg', type=Path)
    ap.add_argument('--crop', type=int, nargs=4, default=None)
    ap.add_argument('--overlay', type=Path, default=None)
    args = ap.parse_args()
    res = audit_svg(args.svg)
    print(json.dumps({'totals': res['totals'], 'paths_summary': [{k: v for k, v in p.items() if k != 'contours'} for p in res['paths']]}, indent=2))
    if args.crop and args.overlay:
        render_node_overlay(args.svg, args.crop, args.overlay)
