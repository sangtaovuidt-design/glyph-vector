#!/usr/bin/env python3
"""Build deterministic paired glyph SVG/PNG data from bundled font outlines."""
import argparse
import csv
import hashlib
import io
import json
import platform
import unicodedata
from collections import Counter
from pathlib import Path

import cairosvg
from PIL import Image, ImageDraw, ImageFont
from fontTools.pens.basePen import BasePen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

SIZE = 256
PADDING = 24
VARIANTS = ('clean_256', 'smooth_128', 'pixelated_64')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alphabet():
    chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    for base in 'aăâeêioôơuưyAĂÂEÊIOÔƠUƯY':
        for mark in ('', '\u0300', '\u0301', '\u0309', '\u0303', '\u0323'):
            chars += unicodedata.normalize('NFC', base + mark)
    return list(dict.fromkeys(chars + 'đĐ'))


class CommandPen(BasePen):
    """Expand composites and split multi-point quadratic curves into Q segments."""
    def __init__(self, glyph_set):
        super().__init__(glyph_set)
        self.commands = []

    def add(self, op, *points):
        self.commands.append({'op': op, 'values': [round(float(v), 6) for p in points for v in p]})

    def _moveTo(self, p): self.add('M', p)
    def _lineTo(self, p): self.add('L', p)
    def _curveToOne(self, p1, p2, p3): self.add('C', p1, p2, p3)
    def _qCurveToOne(self, p1, p2): self.add('Q', p1, p2)
    def _closePath(self): self.add('Z')
    def _endPath(self): raise ValueError('Unexpected open contour in font glyph')


def path_data(commands):
    return ' '.join(c['op'] + ' '.join(format(v, '.6f').rstrip('0').rstrip('.') or '0'
                                     for v in c['values']) for c in commands)


def svg_document(commands):
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" '
            'viewBox="0 0 256 256">\n'
            '<rect width="256" height="256" fill="white"/>\n'
            f'<path fill="black" fill-rule="nonzero" d="{path_data(commands)}"/>\n</svg>\n')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def create_previews(root, fonts):
    chars = ['A', 'a', 'n', 'g', '0', '8', 'Đ', 'ắ', 'Ễ', 'ộ', 'ự']
    cell = 84
    sheet = Image.new('RGB', (240 + cell * len(chars), 55 + 80 * len(fonts)), 'white')
    draw = ImageDraw.Draw(sheet)
    for j, c in enumerate(chars):
        draw.text((266 + j * cell, 16), c, fill='black', font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22) if Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf').exists() else ImageFont.load_default())
    for i, font in enumerate(fonts):
        y = 55 + i * 80
        draw.text((10, y + 18), font['family'], fill='black')
        draw.text((10, y + 36), font['split'], fill='#555555')
        for j, c in enumerate(chars):
            p = root / font['split'] / 'images' / font['id'] / f'U{ord(c):04X}__clean_256.png'
            with Image.open(p) as im:
                sheet.paste(im.resize((76, 76), Image.Resampling.LANCZOS), (240 + j * cell, y))
    sheet.save(root / 'preview_fonts.png')
    sheet = Image.new('RGB', (768, 300), 'white')
    draw = ImageDraw.Draw(sheet)
    for j, variant in enumerate(VARIANTS):
        draw.text((j * 256 + 25, 10), variant, fill='black')
        with Image.open(root / 'train/images/dejavu_sans' / f'U006E__{variant}.png') as im:
            sheet.paste(im, (j * 256, 40))
    sheet.save(root / 'preview_variants.png')


def build(root):
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    characters = alphabet()
    write_json(root / 'metadata/characters.json', [
        {'character': c, 'codepoint': f'U+{ord(c):04X}', 'unicode_name': unicodedata.name(c)}
        for c in characters])
    rows, font_metadata, command_counts = [], [], []
    for spec in config['fonts']:
        font_path = root / spec['file']
        font = TTFont(font_path)
        glyph_set = font.getGlyphSet()
        cmap = font.getBestCmap()
        missing = [c for c in characters if ord(c) not in cmap]
        if missing:
            raise ValueError(f"{spec['id']} missing characters: {missing}")
        info = dict(spec, family=font['name'].getDebugName(1),
                    style=font['name'].getDebugName(2),
                    units_per_em=font['head'].unitsPerEm,
                    sha256=digest(font_path), num_glyphs=len(characters))
        font_metadata.append(info)
        split = spec['split']
        for kind in ('images', 'vectors', 'labels'):
            (root / split / kind / spec['id']).mkdir(parents=True, exist_ok=True)
        for c in characters:
            code = f'U{ord(c):04X}'
            group_id = f"{spec['id']}__{code}"
            glyph_name = cmap[ord(c)]
            glyph = glyph_set[glyph_name]
            bounds_pen = BoundsPen(glyph_set)
            glyph.draw(bounds_pen)
            if bounds_pen.bounds is None:
                raise ValueError(f'Empty glyph: {group_id}')
            xmin, ymin, xmax, ymax = bounds_pen.bounds
            scale = (SIZE - 2 * PADDING) / max(xmax - xmin, ymax - ymin)
            tx = (SIZE - scale * (xmax - xmin)) / 2 - scale * xmin
            ty = (SIZE - scale * (ymax - ymin)) / 2 + scale * ymax
            raw_pen = CommandPen(glyph_set)
            glyph.draw(raw_pen)
            normalized_pen = CommandPen(glyph_set)
            glyph.draw(TransformPen(normalized_pen, (scale, 0, 0, -scale, tx, ty)))
            commands = normalized_pen.commands
            command_counts.append(len(commands))
            vector_rel = f'{split}/vectors/{spec["id"]}/{code}.svg'
            label_rel = f'{split}/labels/{spec["id"]}/{code}.json'
            svg = svg_document(commands)
            (root / vector_rel).write_text(svg, encoding='utf-8')
            write_json(root / label_rel, {
                'schema_version': '1.0', 'group_id': group_id,
                'font_id': spec['id'], 'character': c, 'codepoint': f'U+{ord(c):04X}',
                'glyph_name': glyph_name, 'split': split,
                'coordinate_system': 'SVG pixels, x right, y down',
                'canvas': [SIZE, SIZE], 'fill_rule': 'nonzero',
                'commands': commands, 'path_d': path_data(commands),
                'original_font_units_commands': raw_pen.commands,
                'original_bbox_font_units': [xmin, ymin, xmax, ymax],
                'advance_width_font_units': font['hmtx'].metrics[glyph_name][0],
                'units_per_em': font['head'].unitsPerEm,
                'font_to_svg_matrix': [scale, 0, 0, -scale, tx, ty],
                'baseline_y_svg': ty,
                'rounding_decimals': 6,
            })
            for variant, native_size in zip(VARIANTS, (256, 128, 64)):
                png = cairosvg.svg2png(bytestring=svg.encode('utf-8'),
                                      output_width=native_size, output_height=native_size)
                im = Image.open(io.BytesIO(png)).convert('L')
                if native_size != SIZE:
                    resample = Image.Resampling.BILINEAR if native_size == 128 else Image.Resampling.NEAREST
                    im = im.resize((SIZE, SIZE), resample)
                image_rel = f'{split}/images/{spec["id"]}/{code}__{variant}.png'
                im.save(root / image_rel)
                rows.append({
                    'sample_id': f'{group_id}__{variant}', 'group_id': group_id,
                    'split': split, 'font_id': spec['id'], 'font_family': info['family'],
                    'character': c, 'codepoint': f'U+{ord(c):04X}',
                    'variant': variant, 'native_render_size': native_size,
                    'width': SIZE, 'height': SIZE,
                    'image': image_rel, 'vector': vector_rel, 'label': label_rel,
                    'command_count': len(commands),
                    'image_sha256': digest(root / image_rel),
                    'vector_sha256': digest(root / vector_rel),
                    'label_sha256': digest(root / label_rel),
                })
        font.close()
        print(f"Built {info['family']}: {len(characters)} SVG + {len(characters)*len(VARIANTS)} PNG [{split}]", flush=True)
    write_json(root / 'metadata/fonts.json', font_metadata)
    for split in ('train', 'val', 'test', 'all'):
        subset = rows if split == 'all' else [r for r in rows if r['split'] == split]
        output = root / 'metadata' if split == 'all' else root / split
        with (output / 'manifest.jsonl').open('w', encoding='utf-8') as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        with (output / 'manifest.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(subset)
    stats = {
        'schema_version': '1.0', 'font_count': len(font_metadata),
        'characters_per_font': len(characters), 'svg_count': len(command_counts),
        'label_count': len(command_counts), 'png_count': len(rows),
        'images_per_glyph': len(VARIANTS), 'image_shape': [256, 256],
        'image_mode': 'L', 'background': 'white', 'foreground': 'black',
        'split_strategy': 'held-out font families; all glyph variants stay together',
        'split_fonts': {s: [f['id'] for f in font_metadata if f['split'] == s] for s in ('train', 'val', 'test')},
        'split_images': dict(Counter(r['split'] for r in rows)),
        'split_vectors': dict(Counter(f['split'] for f in font_metadata for _ in characters)),
        'svg_command_count': {'min': min(command_counts), 'max': max(command_counts)},
        'python_version': platform.python_version(), 'training_started': False,
    }
    write_json(root / 'metadata/stats.json', stats)
    create_previews(root, font_metadata)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    build(args.root.resolve())
