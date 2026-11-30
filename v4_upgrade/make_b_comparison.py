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


def main():
    root = Path(__file__).resolve().parent
    old_demo = Path(r'D:\glyph_vector\glyph_vector_compact\demo_b')
    new_demo = root / 'demo_b'
    new_demo.mkdir(parents=True, exist_ok=True)

    old = (old_demo / 'b_model_v3_compact.svg').read_text(encoding='utf-8')
    new = (new_demo / 'b_model_v4_compact.svg').read_text(encoding='utf-8')
    old_points, new_points = anchors(old), anchors(new)

    panel_w, panel_h = 420, 609
    sheet = Image.new('RGB', (920, 735), 'white')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(findfont('DejaVu Sans'), 23)
    small = ImageFont.truetype(findfont('DejaVu Sans'), 16)

    for j, (svg, points, label) in enumerate((
        (old, old_points, f'V3 cu: {len(old_points)} diem neo'),
        (new, new_points, f'V4 moi: {len(new_points)} diem neo'),
    )):
        tree = ET.fromstring(svg)
        tree.set('viewBox', '48 12 160 232')
        for rect in tree.findall('{http://www.w3.org/2000/svg}rect'):
            tree.remove(rect)
        for path in tree.findall('.//{http://www.w3.org/2000/svg}path'):
            path.set('stroke', '#3678ff')
            path.set('stroke-width', '.35')
            path.set('stroke-linejoin', 'round')
        image = Image.open(
            io.BytesIO(cairosvg.svg2png(bytestring=ET.tostring(tree), output_width=panel_w, output_height=panel_h, background_color='white'))
        ).convert('RGB')
        x0 = 20 + j * 460
        y0 = 58
        sheet.paste(image, (x0, y0))
        draw.text((x0 + 30, 18), label, font=font, fill='black')
        for x, y in points:
            px = x0 + (x - 48) * panel_w / 160
            py = y0 + (y - 12) * panel_h / 232
            draw.rectangle((px - 3.0, py - 3.0, px + 3.0, py + 3.0), fill='#3678ff')

    draw.text((25, 688), 'Cham xanh la diem neo tren duong bien; khong tinh tay nam Bezier.', font=small, fill='#333333')
    draw.text((25, 711), 'V4 dung Residual U-Net da ti le + phuc hoi goc sac & doan thang.', font=small, fill='#333333')
    sheet.save(new_demo / 'anchor_comparison_v3_vs_v4.png')

    (new_demo / 'anchor_count_audit.json').write_text(json.dumps({
        'v3_anchor_count': len(old_points),
        'v4_anchor_count': len(new_points),
        'reduction_vs_v3_percent': 100.0 * (1.0 - len(new_points) / len(old_points)),
        'counts_verified_from_actual_svg_paths': True,
        'v3_points': old_points,
        'v4_points': new_points,
    }, indent=2) + '\n')

    mapping = json.loads((old_demo / 'source_page_mapping.json').read_text())['normalized_svg_to_original_page_matrix']
    d = ET.fromstring(new).find('.//{http://www.w3.org/2000/svg}path').attrib['d']
    page = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="209.973333mm" height="297.010667mm" viewBox="0 0 2480 3508">'
        '<g transform="matrix(' + ' '.join(str(v) for v in mapping) + ')"><path fill="black" fill-rule="evenodd" d="' + d + '"/></g></svg>'
    )
    (new_demo / 'b_model_v4_original_page.svg').write_text(page, encoding='utf-8')
    cairosvg.svg2pdf(bytestring=page.encode(), write_to=str(new_demo / 'b_model_v4_original_page.pdf'))
    print(f'Verified SVG endpoints: v3={len(old_points)} -> v4={len(new_points)}')


if __name__ == '__main__':
    main()
