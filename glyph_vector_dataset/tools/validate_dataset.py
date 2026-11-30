#!/usr/bin/env python3
"""Validate all pairs, checksums, outlines, raster properties, and held-out splits."""
import argparse
import io
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cairosvg
from PIL import Image, ImageChops, ImageOps
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

from generate_dataset import alphabet, digest, svg_document, write_json


def validate(root):
    rows = [json.loads(line) for line in (root / 'metadata/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    fonts = json.loads((root / 'metadata/fonts.json').read_text(encoding='utf-8'))
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    assert len(fonts) >= 10
    assert len({f['family'] for f in fonts}) == len(fonts)
    assert len({r['sample_id'] for r in rows}) == len(rows)
    assert len(rows) == len(fonts) * len(alphabet()) * 3
    assert sum(1 for _ in root.glob('*/images/*/*.png')) == len(rows)
    unique_vectors = {r['vector'] for r in rows}
    assert sum(1 for _ in root.glob('*/vectors/*/*.svg')) == len(unique_vectors)
    assert sum(1 for _ in root.glob('*/labels/*/*.json')) == len(unique_vectors)
    checked_files, groups, per_font = set(), {}, Counter()
    label_cache, font_cache = {}, {}
    max_reference_error = 0
    for row in rows:
        split = row['split']
        assert row['group_id'] not in groups or groups[row['group_id']] == split
        groups[row['group_id']] = split
        for kind in ('image', 'vector', 'label'):
            path = root / row[kind]
            assert path.is_file(), path
            assert row[kind].startswith(split + '/'), path
            if row[kind] not in checked_files:
                assert digest(path) == row[kind + '_sha256'], path
                checked_files.add(row[kind])
        with Image.open(root / row['image']) as image:
            assert image.size == (256, 256) and image.mode == 'L'
            assert image.getextrema() == (0, 255)
            bounds = ImageOps.invert(image).getbbox()
            assert bounds and bounds[0] >= 16 and bounds[1] >= 16 and bounds[2] <= 240 and bounds[3] <= 240
            if row['variant'] == 'clean_256':
                label = json.loads((root / row['label']).read_text(encoding='utf-8'))
                label_cache[row['group_id']] = label
                assert label['group_id'] == row['group_id'] and label['character'] == row['character']
                assert label['codepoint'] == row['codepoint'] and len(label['commands']) == row['command_count']
                arity = {'M': 2, 'L': 2, 'Q': 4, 'C': 6, 'Z': 0}
                assert all(len(cmd['values']) == arity[cmd['op']] for cmd in label['commands'])
                tree = ET.fromstring((root / row['vector']).read_text())
                assert tree.find('.//{http://www.w3.org/2000/svg}text') is None
                assert tree.find('.//{http://www.w3.org/2000/svg}image') is None
                path = tree.find('{http://www.w3.org/2000/svg}path')
                assert path.attrib['d'] == label['path_d']
                regenerated = cairosvg.svg2png(bytestring=svg_document(label['commands']).encode())
                expected = Image.open(io.BytesIO(regenerated)).convert('L')
                assert ImageChops.difference(image, expected).getbbox() is None
                # Independent FontTools SVG pen checks conversion from the source font.
                if row['font_id'] not in font_cache:
                    spec = next(f for f in config['fonts'] if f['id'] == row['font_id'])
                    font_cache[row['font_id']] = TTFont(root / spec['file'])
                source = font_cache[row['font_id']]
                glyph_set = source.getGlyphSet()
                glyph = glyph_set[label['glyph_name']]
                reference_pen = SVGPathPen(glyph_set)
                glyph.draw(TransformPen(reference_pen, tuple(label['font_to_svg_matrix'])))
                ref_svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256">'
                           '<rect width="256" height="256" fill="white"/>'
                           f'<path fill="black" d="{reference_pen.getCommands()}"/></svg>')
                reference = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=ref_svg.encode()))).convert('L')
                error = ImageChops.difference(image, reference).getextrema()[1]
                max_reference_error = max(max_reference_error, error)
                assert error <= 2, (row['sample_id'], error)
                per_font[row['font_id']] += 1
    assert all(v == len(alphabet()) for v in per_font.values())
    assert all(len({r['variant'] for r in rows if r['group_id'] == g}) == 3 for g in groups)
    sets = {}
    for split in ('train', 'val', 'test'):
        split_rows = [json.loads(line) for line in (root / split / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
        assert split_rows == [r for r in rows if r['split'] == split]
        sets[split] = {r['font_id'] for r in split_rows}
    assert not (sets['train'] & sets['val'] or sets['train'] & sets['test'] or sets['val'] & sets['test'])
    for source in font_cache.values(): source.close()
    result = {'status': 'PASS', 'verified_png': len(rows), 'verified_svg': len(unique_vectors),
              'verified_labels': len(label_cache), 'distinct_font_families': len(fonts),
              'checksums': 'all image, SVG and label files verified',
              'font_split_overlap': [], 'glyph_variant_split_overlap': [],
              'svg_label_render': 'pixel-identical for every clean image',
              'source_font_reference_max_pixel_error': max_reference_error,
              'source_font_reference_pixel_error_tolerance': 2}
    write_json(root / 'metadata/validation_report.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    validate(parser.parse_args().root.resolve())
