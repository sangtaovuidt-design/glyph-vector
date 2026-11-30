import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import csv
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from exporter_v6 import export
from metrics import compare, render, topology
from model_v6 import load_v6_model


def process(job):
    sid, field, config, target_img, save_svg_path = job
    svg, info = export(field, config, width=256, height=256)
    image = render(svg)
    target = target_img if isinstance(target_img, Image.Image) else Image.fromarray(target_img, mode='L')
    metrics_res = compare(image, target)
    if save_svg_path is not None:
        save_svg_path.parent.mkdir(parents=True, exist_ok=True)
        save_svg_path.write_text(svg, encoding='utf-8')
        image.save(save_svg_path.with_suffix('.png'))
    return {
        'sample_id': sid,
        'anchors': info['anchor_points'],
        'cubic_segments': info['cubic_segments'],
        'line_segments': info['line_segments'],
        'legacy_fallback': info['legacy_fallback'],
        'topology_match': topology(image) == topology(target),
        **metrics_res,
    }


def summarize(rows):
    return {
        'count': len(rows),
        'mean_anchors': float(np.mean([r['anchors'] for r in rows])),
        'mean_iou': float(np.mean([r['iou'] for r in rows])),
        'mean_boundary_distance_px': float(np.mean([r['mean_boundary_distance_px'] for r in rows])),
        'mean_p99_px': float(np.mean([r['boundary_distance_p99_px'] for r in rows])),
        'legacy_fallback_images': sum(r['legacy_fallback'] for r in rows),
        'topology_matches': sum(r['topology_match'] for r in rows),
    }


@torch.inference_mode()
def eval_single_split(model, device, run, config, split_name, workers):
    v5_cache = Path(r'D:\glyph_vector\v5_gpu\data_cache')
    data = Path(r'D:\glyph_vector\glyph_vector_dataset')
    rows = json.loads((v5_cache / f'{split_name}_rows.json').read_text(encoding='utf-8'))
    x = np.load(v5_cache / f'{split_name}_x.npy', mmap_mode='r')

    fields = []
    for i in range(0, len(rows), 32):
        bx = torch.from_numpy(x[i:i + 32].astype('float32')).to(device)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            fields.extend(model(bx)[:, 0].float().cpu().numpy())

    out_dir = run / f'eval_{split_name}'
    jobs = []
    for idx, (row, field) in enumerate(zip(rows, fields)):
        if split_name == 'val_italic':
            clean_idx = (idx // 3) * 3
            t_img = np.clip((1.0 - x[clean_idx, 0].astype('float32')) * 255.0, 0, 255).round().astype(np.uint8)
        else:
            t_path = data / row['vector'].replace('/vectors/', '/images/').replace('.svg', '__clean_256.png')
            with Image.open(t_path) as im:
                t_img = im.convert('L').copy()
        jobs.append((row['sample_id'], field, config, t_img, out_dir / 'predictions' / (row['sample_id'] + '.svg')))

    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for res in pool.map(process, jobs, chunksize=8):
            results.append(res)
    summary = summarize(results)
    (out_dir / f'{split_name}_metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'EVAL {split_name}: {json.dumps(summary)}', flush=True)
    return summary


@torch.inference_mode()
def eval_multi_split(model, device, run, cache, config, split_name, workers):
    x = np.load(cache / f'{split_name}_x.npy', mmap_mode='r')
    yw = np.load(cache / f'{split_name}_yw.npy', mmap_mode='r')
    idx_arr = np.load(cache / f'{split_name}_indices.npy')

    fields = []
    for i in range(0, len(x), 32):
        bx = torch.from_numpy(x[i:i + 32].astype('float32')).to(device)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            fields.extend(model(bx)[:, 0].float().cpu().numpy())

    out_dir = run / f'eval_{split_name}'
    jobs = []
    for i, field in enumerate(fields):
        t_img = np.where(yw[idx_arr[i], 0] > 0, 0, 255).astype(np.uint8)
        jobs.append((f'{split_name}_{i:04d}', field, config, t_img, out_dir / 'predictions' / f'{split_name}_{i:04d}.svg'))

    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for res in pool.map(process, jobs, chunksize=8):
            results.append(res)
    summary = summarize(results)
    (out_dir / f'{split_name}_metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'EVAL {split_name}: {json.dumps(summary)}', flush=True)
    return summary


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = torch.load(args.run / 'best.pt', weights_only=True, map_location='cpu')
    model = load_v6_model(bundle, device=device)
    config = json.loads((args.run / 'export_config.json').read_text())

    report = {
        'test_single': eval_single_split(model, device, args.run, config, 'test', args.workers),
        'val_italic': eval_single_split(model, device, args.run, config, 'val_italic', args.workers),
        'test_multi': eval_multi_split(model, device, args.run, args.cache, config, 'test_multi', args.workers),
    }
    (args.run / 'all_eval_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print('ALL EVAL DONE:', json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--run', type=Path, default=root / 'run_v6')
    parser.add_argument('--cache', type=Path, default=root / 'data_cache')
    parser.add_argument('--workers', type=int, default=8)
    main(parser.parse_args())
