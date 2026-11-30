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

from exporter_v5 import export
from metrics import compare, render, topology
from model_v5 import load_v5_model


def process(job):
    row, field, config, v4_record, data, v4_run, output, target_img = job
    svg, info = export(field, config)
    image = render(svg)
    if target_img is None:
        target_path = data / row['vector'].replace('/vectors/', '/images/').replace('.svg', '__clean_256.png')
        with Image.open(target_path) as im:
            target = im.convert('L').copy()
    else:
        target = Image.fromarray(target_img, mode='L')
    after = compare(image, target)
    name = output / 'predictions' / row['font_id'] / (row['sample_id'] + '.svg')
    name.parent.mkdir(parents=True, exist_ok=True)
    name.write_text(svg, encoding='utf-8')
    image.save(name.with_suffix('.png'))

    rec = {
        'sample_id': row['sample_id'],
        'group_id': row['group_id'],
        'font_id': row['font_id'],
        'character': row['character'],
        'variant': row['variant'],
        'prediction': str(name.relative_to(output.parent)),
        'v5_anchors': info['anchor_points'],
        'v5_cubic_segments': info['cubic_segments'],
        'v5_line_segments': info['line_segments'],
        'legacy_fallback': info['legacy_fallback'],
        'v5_source_topology_match': topology(image) == topology(target),
        **{'v5_' + k: v for k, v in after.items()},
    }
    if v4_record is not None:
        rec['v3_anchors'] = int(v4_record['v3_anchors'])
        rec['v4_anchors'] = int(v4_record['v4_anchors'])
        rec['v4_iou'] = float(v4_record['v4_iou'])
        rec['v4_mean_boundary_distance_px'] = float(v4_record['v4_mean_boundary_distance_px'])
        rec['v4_boundary_distance_p99_px'] = float(v4_record['v4_boundary_distance_p99_px'])
        rec['v4_source_topology_match'] = v4_record['v4_source_topology_match'] == 'True'
    return rec


def summarize(rows, has_v4=True):
    result = {'count': len(rows)}
    for key in ('anchors', 'iou', 'mean_boundary_distance_px', 'boundary_distance_p99_px'):
        result['v5_' + key] = float(np.mean([r['v5_' + key] for r in rows]))
        if has_v4:
            result['v4_' + key] = float(np.mean([r['v4_' + key] for r in rows]))
    result['legacy_fallback_images'] = sum(r['legacy_fallback'] for r in rows)
    result['v5_topology_matches'] = sum(r['v5_source_topology_match'] for r in rows)
    if has_v4:
        result['v3_anchors'] = float(np.mean([r['v3_anchors'] for r in rows]))
        result['v4_topology_matches'] = sum(r['v4_source_topology_match'] for r in rows)
        result['anchor_reduction_vs_v3_percent'] = 100.0 * (1.0 - result['v5_anchors'] / result['v3_anchors'])
        result['iou_change_vs_v4_percentage_points'] = 100.0 * (result['v5_iou'] - result['v4_iou'])
    return result


@torch.inference_mode()
def run_split(model, device, run, cache, data, v4_run, split_name, workers):
    output = run / f'eval_{split_name}'
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((run / 'export_config.json').read_text())
    rows = json.loads((cache / f'{split_name}_rows.json').read_text(encoding='utf-8'))
    x = np.load(cache / f'{split_name}_x.npy', mmap_mode='r')

    v4_records = None
    if split_name == 'test' and (v4_run / 'evaluation/per_sample_metrics.csv').exists():
        with (v4_run / 'evaluation/per_sample_metrics.csv').open(encoding='utf-8-sig', newline='') as stream:
            v4_records = {r['sample_id']: r for r in csv.DictReader(stream)}

    fields = []
    start = time.monotonic()
    for i in range(0, len(rows), 32):
        bx = torch.from_numpy(x[i:i + 32].astype('float32')).to(device)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            pred = model(bx)[:, 0]
        fields.extend(pred.float().cpu().numpy())

    jobs = []
    for idx, (row, field) in enumerate(zip(rows, fields)):
        v4_rec = v4_records[row['sample_id']] if v4_records else None
        target_img = None
        if split_name == 'val_italic':
            clean_idx = (idx // 3) * 3
            target_img = np.clip((1.0 - x[clean_idx, 0].astype('float32')) * 255.0, 0, 255).round().astype(np.uint8)
        jobs.append((row, field, config, v4_rec, data, v4_run, output, target_img))

    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for res in pool.map(process, jobs, chunksize=8):
            results.append(res)
            if len(results) % 128 == 0:
                print(f'Evaluated {split_name} {len(results)}/{len(rows)}', flush=True)

    with (output / 'per_sample_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    has_v4 = v4_records is not None
    report = {
        'split': split_name,
        'export_config': config,
        'all_samples': summarize(results, has_v4=has_v4),
        'by_variant': {v: summarize([r for r in results if r['variant'] == v], has_v4=has_v4) for v in sorted({r['variant'] for r in results})},
        'by_font': {v: summarize([r for r in results if r['font_id'] == v], has_v4=has_v4) for v in sorted({r['font_id'] for r in results})},
        'seconds': time.monotonic() - start,
    }
    (output / f'{split_name}_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(f'COMPLETED {split_name}: ' + json.dumps(report['all_samples'], ensure_ascii=False, indent=2), flush=True)


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = torch.load(args.run / 'best.pt', weights_only=True, map_location='cpu')
    model = load_v5_model(bundle, device=device)
    run_split(model, device, args.run, args.cache, args.data, args.v4_run, 'test', args.workers)
    run_split(model, device, args.run, args.cache, args.data, args.v4_run, 'val_italic', args.workers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--run', type=Path, default=root / 'run_v5')
    parser.add_argument('--v4-run', type=Path, default=Path(r'D:\glyph_vector\v4_upgrade\run_v4'))
    parser.add_argument('--cache', type=Path, default=root / 'data_cache')
    parser.add_argument('--data', type=Path, default=Path(r'D:\glyph_vector\glyph_vector_dataset'))
    parser.add_argument('--workers', type=int, default=8)
    main(parser.parse_args())
