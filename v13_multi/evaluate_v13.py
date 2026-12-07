"""Evaluate V13 core vectorizer across V12-NegFonts and held-out V12 test suites."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys

V12_DIR = str(Path(__file__).resolve().parent.parent / 'v12_multi')
if V12_DIR not in sys.path:
    sys.path.insert(0, V12_DIR)

import numpy as np
import torch

from exporter_v13 import export_v13  # noqa: E402
from metrics import compare, render, topology  # noqa: E402
from model_v10 import load_v10_model  # noqa: E402


def process_v13(task):
    sample_id, category, field, cprob, config, target_img, save_path = task
    svg, info = export_v13(field, config, corner_prob=cprob)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(svg, encoding='utf-8')
        render(svg).save(save_path.with_suffix('.png'))
    rendered = render(svg)
    from PIL import Image
    metrics = compare(rendered, Image.fromarray(target_img, mode='L'))
    return {
        'sample_id': sample_id,
        'category': category,
        'anchors': info['anchor_points'],
        'cubic_segments': info.get('cubic_segments', info['anchor_points']),
        'line_segments': info.get('line_segments', 0),
        'ellipses_fitted_4c': info.get('ellipses_fitted_4c', 0),
        'handle_triangle_violations': info.get('handle_triangle_violations', 0),
        'extrema_total': info.get('extrema_total', 0),
        'extrema_hv_aligned': info.get('extrema_hv_aligned', 0),
        'redundant_collinear_lines': info.get('redundant_collinear_lines', 0),
        'legacy_fallback': info['legacy_fallback'],
        'topology_match': topology(rendered) == topology(Image.fromarray(target_img, mode='L')),
        **metrics,
    }


def summarize(items):
    ex_tot = int(sum(r['extrema_total'] for r in items))
    ex_hv = int(sum(r['extrema_hv_aligned'] for r in items))
    return {
        'count': len(items),
        'mean_anchors': float(np.mean([r['anchors'] for r in items])),
        'mean_cubics': float(np.mean([r['cubic_segments'] for r in items])),
        'mean_lines': float(np.mean([r['line_segments'] for r in items])),
        'ellipses_fitted_4c': int(sum(r['ellipses_fitted_4c'] for r in items)),
        'mean_iou': float(np.mean([r['iou'] for r in items])),
        'mean_boundary_distance_px': float(np.mean([r['mean_boundary_distance_px'] for r in items])),
        'mean_p99_px': float(np.mean([r['boundary_distance_p99_px'] for r in items])),
        'legacy_fallback_images': int(sum(r['legacy_fallback'] for r in items)),
        'topology_matches': int(sum(r['topology_match'] for r in items)),
        'handle_triangle_violations': int(sum(r['handle_triangle_violations'] for r in items)),
        'redundant_collinear_lines': int(sum(r['redundant_collinear_lines'] for r in items)),
        'extrema_total': ex_tot,
        'extrema_hv_aligned': ex_hv,
        'extrema_hv_ratio': float(ex_hv / max(1, ex_tot)),
    }


@torch.inference_mode()
def eval_split(model, device, out_root, cache_dir, config, split_name, workers, tag):
    x = np.load(cache_dir / f'{split_name}_x.npy', mmap_mode='r')
    yw = np.load(cache_dir / f'{split_name}_yw.npy', mmap_mode='r')
    idx_arr = np.load(cache_dir / f'{split_name}_indices.npy')
    cats = json.loads((cache_dir / f'{split_name}_cats.json').read_text(encoding='utf-8'))

    fields, cprobs = [], []
    for start in range(0, len(x), 32):
        bx = torch.from_numpy(np.array(x[start:start + 32]).astype('float32')).to(device)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            sdf, clogit = model(bx)
        fields.extend(sdf[:, 0].float().cpu().numpy())
        cprobs.extend(torch.sigmoid(clogit[:, 0].float()).cpu().numpy())

    out_dir = out_root / f'eval_{tag}'
    jobs = []
    for i, (field, cprob, cat) in enumerate(zip(fields, cprobs, cats)):
        t_img = np.where(yw[idx_arr[i], 0] > 0, 0, 255).astype(np.uint8)
        save_p = (out_dir / 'predictions' / f'{cat}_{i:04d}.svg') if (i < 40) else None
        jobs.append((f'{tag}_{i:04d}', cat, field, cprob, config, t_img, save_p))

    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for res in pool.map(process_v13, jobs, chunksize=8):
            results.append(res)

    summary = {'overall': summarize(results), 'by_category': {}}
    for cat in sorted(set(cats)):
        sub = [r for r in results if r['category'] == cat]
        if sub:
            summary['by_category'][cat] = summarize(sub)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{tag}_metrics.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'V13 EVAL {tag}:', json.dumps(summary['overall'], indent=2), flush=True)
    return summary


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    model = load_v10_model(bundle, device=device)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    print(f'V13 EVAL: cấu hình xuất {args.config}', flush=True)

    v12_root = Path(__file__).resolve().parent.parent / 'v12_multi'
    args.out.mkdir(parents=True, exist_ok=True)
    all_specs = {
        'test_geoprim': (root / 'data_cache_geoprim', 'test'),
        'test_negfonts': (v12_root / 'data_cache_negfonts', 'test'),
        'test_knockout': (v12_root / 'data_cache_knockout', 'test'),
        'test_embassy': (v12_root / 'data_cache_embassy', 'test'),
        'test_cyrpack': (v12_root / 'data_cache_cyrpack', 'test'),
        'test_v12': (v12_root / 'data_cache', 'test'),
    }
    chosen = args.splits or ['test_negfonts', 'test_embassy']
    summary_path = args.out / 'all_eval_summary.json'
    report = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
    for tag in chosen:
        cache_p, split_name = all_specs[tag]
        report[tag] = eval_split(model, device, args.out, cache_p, config, split_name, args.workers, tag=tag)
        report.setdefault('export_config', {})[tag] = str(args.config)
        summary_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('ALL V13 EVAL DONE!', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    v12_root = root.parent / 'v12_multi'
    # cùng mặc định với infer_v13.py: trộn 50% mốc run_v12 + V14 ep8 (từ tối 07/12/2026); GeoPrim cũ ở
    # run_v13_geoprim/best.pt. Số cũ trong run_v13_eval đo bằng GeoPrim.
    parser.add_argument('--checkpoint', type=Path,
                        default=root.parent / 'v14_multi' / 'run_v14_tron' / 'moc_v14b8_a50.pt')
    parser.add_argument('--out', type=Path, default=root / 'run_v13_eval')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--splits', nargs='*', default=None)
    # cùng mặc định với infer_v13.py (v6 + làm trơn điểm nối, từ 07/12/2026); số cũ trong run_v13_eval đo bằng v6
    parser.add_argument('--config', type=Path, default=root / 'export_config_noi_tron.json')
    main(parser.parse_args())
