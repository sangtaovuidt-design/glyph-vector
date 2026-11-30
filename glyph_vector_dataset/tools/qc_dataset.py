#!/usr/bin/env python3
"""Extended QC: independent coverage, geometry, raster recipes, duplicates, topology."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps
from scipy import ndimage
from fontTools.pens.boundsPen import BoundsPen
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont

from generate_dataset import write_json


def check(condition, message):
    if not condition:
        raise ValueError(message)


def topology(image):
    ink = np.asarray(image) < 128
    _, components = ndimage.label(ink, structure=np.ones((3, 3), dtype=np.uint8))
    _, white_components = ndimage.label(~ink)
    # All four canvas borders are white, hence one connected exterior region.
    return {'ink_components': int(components), 'holes': int(white_components - 1)}


def qc(root):
    rows = [json.loads(l) for l in (root / 'metadata/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    fonts = json.loads((root / 'metadata/fonts.json').read_text(encoding='utf-8'))
    # Explicit Vietnamese letters, independent of the generator's tone-composition loop.
    extra = 'àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ'
    expected = set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789' + extra + extra.upper())
    check(len(expected) == 196, 'QC alphabet is incorrect')
    pixels, vectors, grouped = defaultdict(list), defaultdict(list), defaultdict(list)
    clean_masks, clean_by_character = {}, defaultdict(list)
    by_font = defaultdict(set)
    image_properties = []
    for row in rows:
        grouped[row['group_id']].append(row)
        by_font[row['font_id']].add(row['character'])
        with Image.open(root / row['image']) as im:
            check(im.mode == 'L' and im.size == (256, 256), row['image'])
            arr = np.asarray(im)
            check(np.all(arr[0] == 255) and np.all(arr[-1] == 255) and
                  np.all(arr[:, 0] == 255) and np.all(arr[:, -1] == 255), 'Non-white image border')
            pixels[hashlib.sha256(im.tobytes()).hexdigest()].append(row)
            if row['variant'] == 'clean_256':
                clean_masks[row['group_id']] = arr < 128
                clean_by_character[row['character']].append(row)
            image_properties.append({'ink_fraction': float((arr < 128).mean()),
                                     'gray_fraction': float(((arr > 0) & (arr < 255)).mean())})
    for f in fonts:
        check(by_font[f['id']] == expected, f"Character coverage mismatch: {f['id']}")
        source = root / f['file']
        check(hashlib.sha256(source.read_bytes()).hexdigest() == f['sha256'], 'Source font checksum mismatch')
        check((root / f['license_file']).is_file(), 'Missing font license')

    issues, topology_changes, op_counts, lengths = [], [], Counter(), []
    all_bounds, coordinates, font_ops = [], [], defaultdict(Counter)
    raw_checked, raster_checked = 0, 0
    font_cache = {f['id']: TTFont(root / f['file']) for f in fonts}
    try:
        for index, (group, variants) in enumerate(grouped.items()):
            check(len(variants) == 3 and len({r['variant'] for r in variants}) == 3, 'Variant count mismatch')
            check(len({r['split'] for r in variants}) == 1, 'Glyph split leakage')
            row = variants[0]
            label = json.loads((root / row['label']).read_text(encoding='utf-8'))
            check(label['character'] == row['character'] and label['split'] == row['split'], 'Label mismatch')
            source = font_cache[row['font_id']]
            check(source.getBestCmap()[ord(row['character'])] == label['glyph_name'], 'Source cmap mismatch')
            check(source['head'].unitsPerEm == label['units_per_em'], 'Units-per-em mismatch')
            check(source['hmtx'].metrics[label['glyph_name']][0] == label['advance_width_font_units'], 'Advance mismatch')
            glyph_set = source.getGlyphSet()
            source_bounds = BoundsPen(glyph_set)
            glyph_set[label['glyph_name']].draw(source_bounds)
            check(np.allclose(source_bounds.bounds, label['original_bbox_font_units'], atol=1e-6, rtol=0), 'Original bbox mismatch')
            commands = label['commands']
            raw = label['original_font_units_commands']
            check(len(commands) == len(raw), 'Original/transformed command count mismatch')
            a, b, c, d, e, f = label['font_to_svg_matrix']
            check(a > 0 and abs(a + d) < 1e-12 and b == c == 0, 'Non-uniform glyph scale')
            opened = False
            for cmd, original in zip(commands, raw):
                op, vals = cmd['op'], cmd['values']
                check(op == original['op'], 'Original/transformed operation mismatch')
                check(all(math.isfinite(v) for v in vals), 'Non-finite coordinate')
                op_counts[op] += 1
                font_ops[row['font_id']][op] += 1
                coordinates.extend(vals)
                if op == 'M':
                    check(not opened, 'Unclosed previous contour')
                    opened = True
                elif op == 'Z':
                    check(opened, 'Close command outside contour')
                    opened = False
                else:
                    check(opened, 'Drawing operation outside contour')
                original_points = list(zip(original['values'][::2], original['values'][1::2]))
                transformed = [v for x, y in original_points for v in (a*x + c*y + e, b*x + d*y + f)]
                check(np.allclose(vals, transformed, atol=1e-6, rtol=0), 'Coordinate transform mismatch')
            check(not opened, 'Open final contour')
            raw_checked += 1
            bounds = BoundsPen(None)
            parse_path(label['path_d'], bounds)
            box = bounds.bounds
            check(box is not None and min(box) >= 24 - 1e-5 and max(box) <= 232 + 1e-5, 'Vector clipping')
            check(abs((box[0] + box[2])/2 - 128) < 1e-5 and abs((box[1] + box[3])/2 - 128) < 1e-5, 'Off-center glyph')
            all_bounds.append(box)
            lengths.append(len(commands))
            vectors[hashlib.sha256(json.dumps(commands, sort_keys=True).encode()).hexdigest()].append(row)
            clean_row = next(r for r in variants if r['variant'] == 'clean_256')
            with Image.open(root / clean_row['image']) as image:
                clean_topology = topology(image)
            svg = (root / row['vector']).read_bytes()
            for variant in variants:
                with Image.open(root / variant['image']) as actual:
                    observed = topology(actual)
                    if variant['variant'] != 'clean_256' and observed != clean_topology:
                        topology_changes.append({k: variant[k] for k in ('sample_id', 'font_id', 'character', 'variant', 'split', 'image')}
                                                | {'clean_topology': clean_topology, 'variant_topology': observed})
                    size = variant['native_render_size']
                    check(size == {'clean_256': 256, 'smooth_128': 128, 'pixelated_64': 64}[variant['variant']], 'Native size mismatch')
                    expected_image = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg, output_width=size, output_height=size))).convert('L')
                    if size != 256:
                        expected_image = expected_image.resize((256, 256), Image.Resampling.BILINEAR if size == 128 else Image.Resampling.NEAREST)
                    check(ImageChops.difference(actual, expected_image).getbbox() is None, f"Raster recipe mismatch: {variant['image']}")
                    raster_checked += 1
            if (index + 1) % 400 == 0:
                print(f'QC {index+1}/{len(grouped)} glyphs', flush=True)
    finally:
        for font in font_cache.values(): font.close()

    duplicate_images = [g for g in pixels.values() if len(g) > 1]
    cross_images = [g for g in duplicate_images if len({r['split'] for r in g}) > 1]
    conflicting = [g for g in duplicate_images if len({r['vector_sha256'] for r in g}) > 1]
    duplicate_vectors = [g for g in vectors.values() if len(g) > 1]
    cross_vectors = [g for g in duplicate_vectors if len({r['split'] for r in g}) > 1]
    similarities = []
    for character, members in clean_by_character.items():
        for left, right in combinations(members, 2):
            if left['split'] == right['split']:
                continue
            x, y = clean_masks[left['group_id']], clean_masks[right['group_id']]
            score = float(np.count_nonzero(x & y) / np.count_nonzero(x | y))
            similarities.append((score, left, right))
    similarities.sort(key=lambda item: item[0], reverse=True)
    near_report = {
        'method': 'Binary ink-mask IoU at grayscale <128, clean_256; same Unicode across different splits.',
        'comparison_count': len(similarities),
        'threshold_0_99_count': int(sum(score >= .99 for score, _, _ in similarities)),
        'threshold_0_995_count': int(sum(score >= .995 for score, _, _ in similarities)),
        'max_iou': similarities[0][0],
        'top_20': [{'iou': score, 'character': left['character'], 'a': left['group_id'],
                    'a_split': left['split'], 'b': right['group_id'], 'b_split': right['split']}
                   for score, left, right in similarities[:20]],
        'note': 'Similarity alone does not prove duplicate curves or leakage. Cross-character pairs are not scanned.',
    }
    write_json(root / 'metadata/near_similarity_report.json', near_report)
    csv_checked = 0
    for split in ('train', 'val', 'test', 'all'):
        directory = root / 'metadata' if split == 'all' else root / split
        expected_rows = rows if split == 'all' else [r for r in rows if r['split'] == split]
        with (directory / 'manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
            csv_rows = list(csv.DictReader(stream))
        check(len(csv_rows) == len(expected_rows), 'CSV row count mismatch')
        for actual, expected_row in zip(csv_rows, expected_rows):
            check(actual == {key: str(value) for key, value in expected_row.items()}, 'CSV/JSONL mismatch')
            csv_checked += 1
    flagged_ids = {item['sample_id'] for item in topology_changes}
    filtered_counts = {}
    for split in ('train', 'val', 'test'):
        retained = [r for r in rows if r['split'] == split and r['sample_id'] not in flagged_ids]
        directory = root / 'metadata/qc_filtered' / split
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'manifest.jsonl').open('w', encoding='utf-8') as stream:
            for row in retained:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        filtered_counts[split] = len(retained)
        check({r['group_id'] for r in retained} == {r['group_id'] for r in rows if r['split'] == split}, 'Filtered set loses glyph coverage')
        check(all(r['sample_id'] not in flagged_ids for r in retained), 'Flagged sample retained')
    with (root / 'metadata/sample_qc.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps({'sample_id': row['sample_id'],
                                     'threshold_topology_changed': row['sample_id'] in flagged_ids,
                                     'keep_in_optional_filtered_manifest': row['sample_id'] not in flagged_ids}) + '\n')
    report = {
        'qc_version': '1.0', 'structural_status': 'PASS',
        'scope_verdict': 'Meets requested minimum 10-font paired dataset; suitable for a pilot image-to-vector pipeline.',
        'generalization_verdict': 'Not demonstrated: no model has been trained/evaluated; real-image coverage is absent.',
        'coverage': {'families': len(fonts), 'characters_per_font': len(expected), 'all_fonts_complete': True,
                     'vectors': len(grouped), 'images': len(rows), 'independent_explicit_vietnamese_alphabet': True},
        'geometry': {'closed_contours': op_counts['Z'], 'command_counts': dict(op_counts),
                     'commands_per_glyph_percentiles': {str(p): float(np.percentile(lengths,p)) for p in (0,50,95,99,100)},
                     'coordinate_range': [min(coordinates),max(coordinates)],
                     'source_cmap_metrics_bounds_transforms_checked': raw_checked,
                     'clipped_or_off_center_glyphs': 0},
        'raster': {'recipes_verified_pixel_exact': raster_checked, 'all_borders_white': True,
                   'ink_fraction_range': [min(p['ink_fraction'] for p in image_properties),max(p['ink_fraction'] for p in image_properties)]},
        'duplicates': {'unique_decoded_images': len(pixels), 'exact_image_duplicate_groups': len(duplicate_images),
                       'cross_split_exact_image_groups': len(cross_images), 'same_image_different_svg_groups': len(conflicting),
                       'exact_command_duplicate_groups': len(duplicate_vectors), 'cross_split_exact_command_groups': len(cross_vectors),
                       'note': 'Exact hashes only; near-duplicate or equivalent curves with different parameterizations are not ruled out.'},
        'manifest_csv_rows_checked': csv_checked,
        'near_similarity_summary': {k:v for k,v in near_report.items() if k not in ('top_20', 'note')},
        'optional_filtered_manifests': {'path': 'metadata/qc_filtered/<split>/manifest.jsonl',
                                        'removed_images': len(flagged_ids), 'retained_images': sum(filtered_counts.values()),
                                        'split_images': filtered_counts, 'all_original_glyphs_retained': True,
                                        'note': 'Optional conservative subset. Original images/manifests are unchanged; flagged images are valid low-resolution stress examples.'},
        'font_operation_counts': {k: dict(v) for k,v in font_ops.items()},
        'topology_diagnostics': {'threshold': 'ink <128; 8-connected ink, 4-connected background',
                                 'count': len(topology_changes),
                                 'by_variant': dict(Counter(x['variant'] for x in topology_changes)),
                                 'affected_characters': sorted({x['character'] for x in topology_changes}),
                                 'meaning': 'Thresholded low-resolution topology changes; diagnostic only, not proof that a label is wrong.'},
        'topology_changes': topology_changes,
        'limitations': ['12 regular/book styles; only 8 font families in train.',
                        'Only 3 deterministic raster variants per unique vector; these are not independent new shapes.',
                        'Only black glyphs on white, centered per glyph; no real photos, perspective, compression, or varied backgrounds.',
                        'No punctuation, words, lines, kerning examples, or whitespace.',
                        'Ground-truth tokenization is source-dependent: both Q/C curves, source contour order/start points.',
                        'Not sufficient evidence for production accuracy or exact recovery on unseen arbitrary vectors.'],
        'hard_failures': issues,
    }
    write_json(root / 'metadata/qc_report.json', report)
    if topology_changes:
        examples = topology_changes[:24]
        sheet = Image.new('RGB', (660, 110*len(examples)), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, issue in enumerate(examples):
            row = next(r for r in rows if r['sample_id'] == issue['sample_id'])
            clean = next(r for r in grouped[row['group_id']] if r['variant'] == 'clean_256')
            draw.text((5, i*110+10), f"{issue['font_id']} / {issue['variant']}", fill='black')
            draw.text((5, i*110+32), f"U+{ord(issue['character']):04X}", fill='black')
            draw.text((5, i*110+54), str(issue['clean_topology']), fill='black')
            draw.text((5, i*110+76), str(issue['variant_topology']), fill='black')
            for j,r in enumerate((clean,row)):
                with Image.open(root / r['image']) as image:
                    sheet.paste(image.resize((108,108)), (400+j*120,i*110))
        sheet.save(root / 'preview_qc_topology.png')
    print(json.dumps({k:v for k,v in report.items() if k not in ('topology_changes','font_operation_counts')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    qc(parser.parse_args().root.resolve())
