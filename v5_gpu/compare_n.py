import io
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import cairosvg
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont, ImageOps
from metrics import compare, topology


def anchors(svg):
    root = ET.fromstring(svg)
    pts = []
    for path in root.findall('.//{http://www.w3.org/2000/svg}path'):
        cur = []
        for m in re.finditer(r'([MLCZ])([^MLCZ]*)', path.attrib['d']):
            op = m.group(1)
            nums = [float(v) for v in m.group(2).split()]
            if op == 'M':
                cur = [nums[-2:]]
            elif op in ('L', 'C'):
                cur.append(nums[-2:])
            elif op == 'Z':
                if len(cur) > 1 and sum((a - b) ** 2 for a, b in zip(cur[0], cur[-1])) < 1e-8:
                    cur.pop()
                pts.extend(cur)
                cur = []
    return pts


def render_vb(svg, vb, w, h, stroke=False):
    tree = ET.fromstring(svg)
    tree.set('viewBox', vb)
    for rect in tree.findall('{http://www.w3.org/2000/svg}rect'):
        tree.remove(rect)
    if stroke:
        for p in tree.findall('.//{http://www.w3.org/2000/svg}path'):
            p.set('stroke', '#3678ff')
            p.set('stroke-width', '.35')
            p.set('stroke-linejoin', 'round')
    return Image.open(
        io.BytesIO(cairosvg.svg2png(bytestring=ET.tostring(tree), output_width=w, output_height=h, background_color='white'))
    ).convert('RGB')


def main():
    demo = Path(r'D:\glyph_vector\v5_gpu\demo_n')
    v3_svg = (demo / 'n_v3.svg').read_text(encoding='utf-8')
    v5_svg = (demo / 'n_v5.svg').read_text(encoding='utf-8')

    with Image.open(demo / 'n.tif') as im:
        gray = ImageOps.exif_transpose(im).convert('L')
        gray = ImageOps.autocontrast(gray)
        mask = gray.point(lambda v: 255 if v < 200 else 0)
        bounds = mask.getbbox()
        glyph = gray.crop(bounds)
        longest = max(glyph.size)
        resized = glyph.resize(tuple(max(1, round(v * 208 / longest)) for v in glyph.size), Image.Resampling.LANCZOS)
        norm_im = Image.new('L', (256, 256), 255)
        ox, oy = (256 - resized.width) // 2, (256 - resized.height) // 2
        norm_im.paste(resized, (ox, oy))
        norm_im.save(demo / 'n_input_normalized.png')

    v3_im = Image.open(demo / 'n_v3.png').convert('L')
    v5_im = Image.open(demo / 'n_v5.png').convert('L')
    print('V3 vs norm input:', compare(v3_im, norm_im), 'topo:', topology(v3_im))
    print('V5 vs norm input:', compare(v5_im, norm_im), 'topo:', topology(v5_im))

    v3_pts, v5_pts = anchors(v3_svg), anchors(v5_svg)
    sheet = Image.new('RGB', (960, 560), 'white')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(findfont('DejaVu Sans'), 22)
    small = ImageFont.truetype(findfont('DejaVu Sans'), 15)
    for j, (svg, pts, title) in enumerate((
        (v3_svg, v3_pts, f'V3: {len(v3_pts)} diem neo'),
        (v5_svg, v5_pts, f'V5 (256x256 GPU): {len(v5_pts)} diem neo'),
    )):
        im_r = render_vb(svg, '12 12 232 232', 440, 440, stroke=True)
        x0, y0 = 20 + j * 480, 56
        sheet.paste(im_r, (x0, y0))
        draw.text((x0 + 20, 16), title, font=font, fill='black')
        for x, y in pts:
            px = x0 + (x - 12) * 440 / 232
            py = y0 + (y - 12) * 440 / 232
            draw.rectangle((px - 3, py - 3, px + 3, py + 3), fill='#3678ff')
    draw.text((25, 515), 'Thu nghiem n.tif (67x69px tren trang A4 300dpi) - cham xanh la diem neo.', font=small, fill='#333333')
    sheet.save(demo / 'anchor_comparison_n_v3_vs_v5.png')

    inv_scale = longest / 208.0
    tx = bounds[0] - ox * inv_scale
    ty = bounds[1] - oy * inv_scale
    d = ET.fromstring(v5_svg).find('.//{http://www.w3.org/2000/svg}path').attrib['d']
    page = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="209.973333mm" height="297.010667mm" viewBox="0 0 2480 3508">'
        f'<g transform="matrix({inv_scale:.8f} 0 0 {inv_scale:.8f} {tx:.8f} {ty:.8f})"><path fill="black" fill-rule="evenodd" d="{d}"/></g></svg>'
    )
    (demo / 'n_model_v5_original_page.svg').write_text(page, encoding='utf-8')
    cairosvg.svg2pdf(bytestring=page.encode(), write_to=str(demo / 'n_model_v5_original_page.pdf'))
    print(f'Verified n.tif: V3={len(v3_pts)} anchors -> V5={len(v5_pts)} anchors')


if __name__ == '__main__':
    main()
