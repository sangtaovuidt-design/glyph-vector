import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from exporter import export
from metrics import compare, render, topology
from model import load_model_from_bundle


def process(job):
    row, field, config, old_record, data, old_run, output = job
    svg, info = export(field, config)
    image = render(svg)
    target_path = data / row['vector'].replace('/vectors/', '/images/').replace('.svg', '__clean_256.png')
    with Image.open(target_path) as im:
        target = im.convert('L').copy()
    with Image.open((old_run / old_record['prediction']).with_suffix('.png')) as im:
        old_image = im.convert('L').copy()
    before = compare(old_image, target)
    after = compare(image, target)
    name = output / 'predictions' / row['font_id'] / (row['sample_id'] + '.svg')
    name.parent.mkdir(parents=True, exist_ok=True)
    name.write_text(svg, encoding='utf-8')
    image.save(name.with_suffix('.png'))
    v3_anchors = int(old_record.get('new_anchors', old_record.get('old_anchors')))
    v2_anchors = int(old_record.get('old_anchors', v3_anchors))
    return {
        'sample_id': row['sample_id'],
        'group_id': row['group_id'],
        'font_id': row['font_id'],
        'character': row['character'],
        'variant': row['variant'],
        'prediction': str(name.relative_to(output.parent)),
        'v2_anchors': v2_anchors,
        'v3_anchors': v3_anchors,
        'v4_anchors': info['anchor_points'],
        'v4_cubic_segments': info['cubic_segments'],
        'v4_line_segments': info['line_segments'],
        'legacy_fallback': info['legacy_fallback'],
        'v3_source_topology_match': topology(old_image) == topology(target),
        'v4_source_topology_match': topology(image) == topology(target),
        **{'v3_' + k: v for k, v in before.items()},
        **{'v4_' + k: v for k, v in after.items()},
    }


def summarize(rows):
    result = {'count': len(rows)}
    for key in ('anchors', 'iou', 'mean_boundary_distance_px', 'boundary_distance_p99_px'):
        for prefix in ('v3', 'v4'):
            result[prefix + '_' + key] = float(np.mean([r[prefix + '_' + key] for r in rows]))
    result['v2_anchors'] = float(np.mean([r['v2_anchors'] for r in rows]))
    result['anchor_reduction_vs_v3_percent'] = 100.0 * (1.0 - result['v4_anchors'] / result['v3_anchors'])
    result['anchor_reduction_vs_v2_percent'] = 100.0 * (1.0 - result['v4_anchors'] / result['v2_anchors'])
    result['iou_change_vs_v3_percentage_points'] = 100.0 * (result['v4_iou'] - result['v3_iou'])
    result['legacy_fallback_images'] = sum(r['legacy_fallback'] for r in rows)
    result['v3_topology_matches'] = sum(r['v3_source_topology_match'] for r in rows)
    result['v4_topology_matches'] = sum(r['v4_source_topology_match'] for r in rows)
    return result


@torch.inference_mode()
def main(args):
    run = args.run
    old_run = args.parent_run
    data = args.data
    cache = args.cache
    output = run / 'evaluation'
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((run / 'export_config.json').read_text())
    rows = json.loads((cache / 'test_rows.json').read_text())
    x = np.load(cache / 'test_x.npy', mmap_mode='r')
    with (old_run / 'evaluation/per_sample_metrics.csv').open(encoding='utf-8-sig', newline='') as stream:
        old_records = {r['sample_id']: r for r in csv.DictReader(stream)}

    torch.set_num_threads(4)
    bundle = torch.load(run / 'best.pt', weights_only=True, map_location='cpu')
    model = load_model_from_bundle(bundle)
    fields = []
    start = time.monotonic()
    for i in range(0, len(rows), 64):
        fields.extend(model(torch.from_numpy(x[i:i + 64].astype('float32')))[:, 0].numpy())

    jobs = [(row, field, config, old_records[row['sample_id']], data, old_run, output) for row, field in zip(rows, fields)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        for result in pool.map(process, jobs, chunksize=8):
            results.append(result)
            if len(results) % 128 == 0:
                print(f'Evaluated v4 {len(results)}/{len(rows)} test images', flush=True)

    with (output / 'per_sample_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    report = {
        'checkpoint_sha256': hashlib.sha256((run / 'best.pt').read_bytes()).hexdigest(),
        'revision': bundle['revision'],
        'epoch_selected': bundle['epoch'],
        'test_fonts': sorted({r['font_id'] for r in rows}),
        'export_config': config,
        'all_samples': summarize(results),
        'by_variant': {v: summarize([r for r in results if r['variant'] == v]) for v in sorted({r['variant'] for r in results})},
        'by_font': {v: summarize([r for r in results if r['font_id'] == v]) for v in sorted({r['font_id'] for r in results})},
        'seconds': time.monotonic() - start,
        'test_used_to_select_checkpoint_or_export_config': False,
        'anchor_definition': 'Endpoint anchors per closed contour, excluding Bezier handles and repeated closing endpoints.',
        'baseline_pipeline': 'v3 (fine-tuned GlyphBoundaryNet-v2 + compact exporter)',
        'upgraded_pipeline': 'v4 (GlyphBoundaryNet-v4 multi-scale Residual U-Net + multi-objective SDF/BCE/Dice loss + compact exporter)',
    }
    (output / 'test_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print('COMPLETED ' + json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path(__file__).resolve().parent / 'run_v4')
    parser.add_argument('--parent-run', type=Path, default=Path(r'D:\glyph_vector\glyph_vector_compact\run_v3'))
    parser.add_argument('--cache', type=Path, default=Path(r'D:\glyph_vector\data_cache\cache'))
    parser.add_argument('--data', type=Path, default=Path(r'D:\glyph_vector\glyph_vector_dataset'))
    parser.add_argument('--workers', type=int, default=8)
    main(parser.parse_args())
