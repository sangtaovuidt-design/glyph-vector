import io
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import cairosvg
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont


def anchors(svg):
    root = ET.fromstring(svg)
    all_points = []
    for path in root.findall('.//{http://www.w3.org/2000/svg}path'):
        current = []
        for match in re.finditer(r'([MLCZ])([^MLCZ]*)', path.attrib['d']):
            op = match.group(1)
            numbers = [float(v) for v in match.group(2).split()]
            if op == 'M':
                current = [numbers[-2:]]
            elif op in ('L', 'C'):
                current.append(numbers[-2:])
            elif op == 'Z':
                if len(current) > 1 and sum((a - b) ** 2 for a, b in zip(current[0], current[-1])) < 1e-8:
                    current.pop()
                all_points.extend(current)
                current = []
    return all_points


def render_crop(svg, viewbox, width, height, stroke=False):
    tree = ET.fromstring(svg)
    tree.set('viewBox', viewbox)
    for rect in tree.findall('{http://www.w3.org/2000/svg}rect'):
        tree.remove(rect)
    if stroke:
        for path in tree.findall('.//{http://www.w3.org/2000/svg}path'):
            path.set('stroke', '#3678ff')
            path.set('stroke-width', '.30')
            path.set('stroke-linejoin', 'round')
    return Image.open(
        io.BytesIO(cairosvg.svg2png(bytestring=ET.tostring(tree), output_width=width, output_height=height, background_color='white'))
    ).convert('RGB')


def main():
    root = Path(__file__).resolve().parent
    v4_demo = Path(r'D:\glyph_vector\v4_upgrade\demo_b')
    old_demo = Path(r'D:\glyph_vector\glyph_vector_compact\demo_b')
    v5_demo = root / 'demo_b'
    v5_demo.mkdir(parents=True, exist_ok=True)

    v4_svg = (v4_demo / 'b_model_v4_compact.svg').read_text(encoding='utf-8')
    v5_svg = (v5_demo / 'b_model_v5_compact.svg').read_text(encoding='utf-8')
    v4_pts, v5_pts = anchors(v4_svg), anchors(v5_svg)

    panel_w, panel_h = 420, 609
    sheet = Image.new('RGB', (920, 735), 'white')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(findfont('DejaVu Sans'), 23)
    small = ImageFont.truetype(findfont('DejaVu Sans'), 16)

    for j, (svg, points, label) in enumerate((
        (v4_svg, v4_pts, f'V4 (128x128): {len(v4_pts)} diem neo'),
        (v5_svg, v5_pts, f'V5 (256x256 GPU): {len(v5_pts)} diem neo'),
    )):
        image = render_crop(svg, '48 12 160 232', panel_w, panel_h, stroke=True)
        x0 = 20 + j * 460
        y0 = 58
        sheet.paste(image, (x0, y0))
        draw.text((x0 + 20, 18), label, font=font, fill='black')
        for x, y in points:
            px = x0 + (x - 48) * panel_w / 160
            py = y0 + (y - 12) * panel_h / 232
            draw.rectangle((px - 3.0, py - 3.0, px + 3.0, py + 3.0), fill='#3678ff')

    draw.text((25, 688), 'V5 train 256x256 tren RTX 3050 + du lieu Italic + Corner-Weighted Loss.', font=small, fill='#333333')
    draw.text((25, 711), 'Cham xanh la diem neo tren duong bien (khong tinh tay nam Bezier).', font=small, fill='#333333')
    sheet.save(v5_demo / 'anchor_comparison_v4_vs_v5.png')

    # Generate 3 zoomed corner comparison strips (serif top, V-crotch + counter, bottom foot)
    crops = [
        ('Dau serif & dinh tren', '82 18 70 42', 420, 252),
        ('Khe V noi than-bung & cung trong', '104 92 75 68', 420, 381),
        ('Chan chu phia duoi', '56 196 80 42', 420, 220),
    ]
    z_sheet = Image.new('RGB', (900, 960), 'white')
    z_draw = ImageDraw.Draw(z_sheet)
    y_cur = 15
    for title, vb, w, h in crops:
        z_draw.text((20, y_cur), f'{title}  |  Trai: V4    Phai: V5', font=small, fill='black')
        y_cur += 26
        z_sheet.paste(render_crop(v4_svg, vb, w, h, stroke=False), (20, y_cur))
        z_sheet.paste(render_crop(v5_svg, vb, w, h, stroke=False), (460, y_cur))
        y_cur += h + 20
    z_sheet.save(v5_demo / 'zoom_corners_v4_vs_v5.png')

    mapping = json.loads((old_demo / 'source_page_mapping.json').read_text())['normalized_svg_to_original_page_matrix']
    d = ET.fromstring(v5_svg).find('.//{http://www.w3.org/2000/svg}path').attrib['d']
    page = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="209.973333mm" height="297.010667mm" viewBox="0 0 2480 3508">'
        '<g transform="matrix(' + ' '.join(str(v) for v in mapping) + ')"><path fill="black" fill-rule="evenodd" d="' + d + '"/></g></svg>'
    )
    (v5_demo / 'b_model_v5_original_page.svg').write_text(page, encoding='utf-8')
    cairosvg.svg2pdf(bytestring=page.encode(), write_to=str(v5_demo / 'b_model_v5_original_page.pdf'))
    print(f'Verified V5 demo_b: v4={len(v4_pts)} -> v5={len(v5_pts)} anchors')


if __name__ == '__main__':
    main()
