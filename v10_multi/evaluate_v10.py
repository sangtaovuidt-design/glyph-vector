"""Evaluate V10 across test_v9, test_v8, test_v7, v6_test_multi, and v5_test_single."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from exporter_v10 import export
from metrics import compare, render, topology
from model_v10 import load_v10_model


def process(job):
    sid, cat, field, cprob, config, target_img, save_svg_path = job
    svg, info = export(field, config, width=256, height=256, corner_prob=cprob)
    image = render(svg)
    target = target_img if isinstance(target_img, Image.Image) else Image.fromarray(target_img, mode='L')
    metrics_res = compare(image, target)
    if save_svg_path is not None:
        save_svg_path.parent.mkdir(parents=True, exist_ok=True)
        save_svg_path.write_text(svg, encoding='utf-8')
        image.save(save_svg_path.with_suffix('.png'))
    return {
        'sample_id': sid, 'category': cat,
        'anchors': info['anchor_points'], 'cubic_segments': info['cubic_segments'], 'line_segments': info['line_segments'],
        'legacy_fallback': info['legacy_fallback'], 'topology_match': topology(image) == topology(target),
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
def eval_split(model, device, run, cache, config, split_name, workers, tag=None):
    tag = tag or split_name
    x = np.load(cache / f'{split_name}_x.npy', mmap_mode='r')
    yw = np.load(cache / f'{split_name}_yw.npy', mmap_mode='r')
    idx_arr = np.load(cache / f'{split_name}_indices.npy')
    cats_file = cache / f'{split_name}_cats.json'
    cats = json.loads(cats_file.read_text(encoding='utf-8')) if cats_file.exists() else ['all'] * len(x)

    fields, cprobs = [], []
    for i in range(0, len(x), 32):
        bx = torch.from_numpy(x[i:i + 32].astype('float32')).to(device)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            sdf, clogit = model(bx)
        fields.extend(sdf[:, 0].float().cpu().numpy())
        cprobs.extend(torch.sigmoid(clogit[:, 0].float()).cpu().numpy())

    out_dir = run / f'eval_{tag}'
    jobs = []
    for i, (field, cprob, cat) in enumerate(zip(fields, cprobs, cats)):
        t_img = np.where(yw[idx_arr[i], 0] > 0, 0, 255).astype(np.uint8)
        save_p = (out_dir / 'predictions' / f'{cat}_{i:04d}.svg') if (i < 40) else None
        jobs.append((f'{tag}_{i:04d}', cat, field, cprob, config, t_img, save_p))

    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for res in pool.map(process, jobs, chunksize=8):
            results.append(res)

    summary = {'overall': summarize(results), 'by_category': {}}
    for cat in sorted(set(cats)):
        sub = [r for r in results if r['category'] == cat]
        if sub:
            summary['by_category'][cat] = summarize(sub)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{tag}_metrics.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'EVAL {tag}:', json.dumps(summary, indent=2), flush=True)
    return summary


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = torch.load(args.run / 'best.pt', weights_only=True, map_location='cpu')
    model = load_v10_model(bundle, device=device)
    config = json.loads(Path(r'D:\glyph_vector\v6_multi\run_v6\export_config.json').read_text(encoding='utf-8'))

    report = {
        'test_v9': eval_split(model, device, args.run, args.cache, config, 'test', args.workers, tag='test_v9'),
        'test_v8': eval_split(model, device, args.run, Path(r'D:\glyph_vector\v8_multi\data_cache'), config, 'test', args.workers, tag='test_v8'),
        'test_v7': eval_split(model, device, args.run, Path(r'D:\glyph_vector\v7_multi\data_cache'), config, 'test', args.workers, tag='test_v7'),
        'v6_test_multi': eval_split(model, device, args.run, Path(r'D:\glyph_vector\v6_multi\data_cache'), config, 'test_multi', args.workers, tag='v6_test_multi'),
        'v5_test_single': eval_split(model, device, args.run, Path(r'D:\glyph_vector\v5_gpu\data_cache'), config, 'test', args.workers, tag='v5_test_single'),
    }
    (args.run / 'all_eval_summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('ALL V10 EVAL DONE!', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--run', type=Path, default=root / 'run_v10')
    parser.add_argument('--cache', type=Path, default=Path(r'D:\glyph_vector\v9_multi\data_cache'))
    parser.add_argument('--workers', type=int, default=8)
    main(parser.parse_args())
