import io
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.add_dll_directory(r'C:\Program Files\Inkscape\bin')
sys.path.insert(0, r'D:\glyph_vector\v12_multi')
import cairosvg
import numpy as np
from PIL import Image, ImageDraw
from audit_svg_paths import audit_svg
from exporter_v12 import _parse_svg_contours

OUT = Path(__file__).resolve().parent
SOURCE = Path(r'C:\Users\Admin\Downloads\Gemini_Generated_Image_m8w7ckm8w7ckm8w7.tif')
FILES = {
    'V10': Path(r'D:\glyph_vector\outputs\Gemini_m8w7_v10\Gemini_m8w7_v10_page.svg'),
    'V12': Path(r'D:\glyph_vector\outputs\Gemini_m8w7_v12\Gemini_m8w7_v12_embassy_page.svg'),
}
NS = '{http://www.w3.org/2000/svg}'
source = Image.open(SOURCE).convert('L').convert('RGB')


def tangent(q, at_end):
    candidates = q[-1] - q[-2::-1] if at_end else q[1:] - q[0]
    return next(v / np.linalg.norm(v) for v in candidates if np.linalg.norm(v) > 1e-9)


def contours(path):
    return [segs for p in ET.parse(path).getroot().findall('.//' + NS + 'path')
            for segs in _parse_svg_contours(p.attrib.get('d', ''))]


def junctions(segs):
    result = []
    for i, (_, q) in enumerate(segs):
        prev = segs[i - 1][1]
        a, b = tangent(prev, True), tangent(q, False)
        angle = float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))
        result.append({'segment': i, 'xy': q[0].tolist(), 'tangent_jump_deg': angle})
    return result


def render(path, box, scale):
    x0, y0, x1, y1 = box
    el = ET.parse(path).getroot()
    el.set('viewBox', f'{x0} {y0} {x1-x0} {y1-y0}')
    el.set('width', str((x1-x0)*scale))
    el.set('height', str((y1-y0)*scale))
    return Image.open(io.BytesIO(cairosvg.svg2png(bytestring=ET.tostring(el),
                                               background_color='white'))).convert('RGB')


def sheet(name, box, scale, marks=None):
    x0, y0, x1, y1 = box
    w, h = (x1-x0)*scale, (y1-y0)*scale
    images = [source.crop(box).resize((w, h), Image.Resampling.BICUBIC)]
    images += [render(path, box, scale) for path in FILES.values()]
    result = Image.new('RGB', (3*w, h+34), 'white')
    d = ImageDraw.Draw(result)
    for i, (label, im) in enumerate(zip(['INPUT', 'V10', 'V12 EMBASSY'], images)):
        result.paste(im, (i*w, 34))
        d.text((i*w+8, 10), label, fill='black')
        if i and marks:
            for number, (mx, my) in marks.items():
                px, py = i*w+(mx-x0)*scale, 34+(my-y0)*scale
                d.ellipse((px-10, py-10, px+10, py+10), outline='#f04b18', width=2)
                d.text((px+12, py-12), str(number), fill='#d03600')
    result.save(OUT/(name+'.png'))


report = {}
for label, path in FILES.items():
    cs = contours(path)
    fr = []
    for index, segs in enumerate(cs):
        pts = np.vstack([q for _, q in segs])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        if lo[0] > 675 and hi[0] < 750 and hi[1] < 158:
            fr.append({'contour': index, 'bbox_control_points': [*lo.tolist(), *hi.tolist()],
                       'junctions': junctions(segs)})
    report[label] = {'structure': audit_svg(path)['totals'], 'fr': fr}

sheet('01_FR_corners', (682, 94, 746, 154), 9,
      {1: (731.46,105.73), 2: (730.65,120.99), 3: (731.01,128.45),
       4: (702,123), 5: (690,150)})
sheet('02_arrow_tips', (404, 205, 526, 286), 4)
sheet('03_rounded_tab', (650, 74, 776, 165), 4)
sheet('04_bin_lid', (1120, 203, 1330, 274), 3)
sheet('05_box_corners', (710, 230, 850, 320), 4)
sheet('06_round_head', (219, 179, 298, 257), 4)
sheet('07_R_counter_closeup', (717, 101, 737, 125), 18)
sheet('08_lid_inner_rounding', (1133, 244, 1154, 261), 18)

# Tangent jumps flag geometric discontinuities; intended sharp corners must
# remain discontinuous. These numbers cannot classify design intent alone.
report['interpretation'] = {
    'status': 'FAIL: both exports need local geometric correction',
    'source_limit': '72 DPI raster; subpixel fillet radii cannot be certified',
    'findings': [
        'V10 R counter lower-right has a 54.4 degree tangent discontinuity.',
        'V12 R counter upper-right/lower-right have 46.1/49.3 degree tangent discontinuities.',
        'V12 R inner shoulder has a 50.8 degree discontinuity on the curved transition.',
        'V10 F crossbar uses bowed cubic segments and its foot has extra wavy curves.',
        'V12 F crossbar lower edge has an extra 6.4 degree polyline kink.',
        'Structural handle checks do not prove correct sharp-versus-rounded geometry.',
        'Both versions sharpen the visibly rounded inside lower-left corner of the bin lid.',
        'Arrow tips remain sharp in both versions; circular head joins have zero tangent jump in both.',
        'Broad tab corners remain rounded; V12 introduces visible waviness in the tab top edge.',
        'Box corners remain sharp, but V12 adds small 4.1/5.9 degree kinks along straight edges.',
    ],
}
(OUT/'qc_report.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({k:v['structure'] for k,v in report.items() if 'structure' in v},indent=2))
