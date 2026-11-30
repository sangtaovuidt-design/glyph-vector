import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from compact_curves_v6 import field_to_svg
from metrics import compare, render, topology
from model_v6 import load_v6_model


@torch.inference_mode()
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run = args.run
    v5_cache = Path(r'D:\glyph_vector\v5_gpu\data_cache')
    v6_cache = args.cache
    data = args.data

    bundle = torch.load(run / 'best.pt', weights_only=True, map_location='cpu')
    model = load_v6_model(bundle, device=device)

    # Calibrate on 64 single val images + 48 val_multi images (no test data!)
    rows = json.loads((v5_cache / 'val_rows.json').read_text(encoding='utf-8'))
    features = np.load(v5_cache / 'val_x.npy', mmap_mode='r')
    groups = defaultdict(list)
    for row in rows:
        groups[row['font_id']].append(row['group_id'])
    rng = np.random.default_rng(44)
    selected = set()
    for _, members in groups.items():
        selected.update(rng.choice(list(dict.fromkeys(members)), 12, replace=False).tolist())
    val_indices = [i for i, row in enumerate(rows) if row['group_id'] in selected]

    vm_x = np.load(v6_cache / 'val_multi_x.npy', mmap_mode='r')
    vm_yw = np.load(v6_cache / 'val_multi_yw.npy', mmap_mode='r')
    vm_idx = np.load(v6_cache / 'val_multi_indices.npy')
    vm_sel = rng.choice(len(vm_x), size=min(48, len(vm_x)), replace=False)

    candidates = [{'tolerance': tol, 'smoothing': 0.8, 'corner_angle': 55} for tol in (0.15, 0.20, 0.25, 0.35)]
    values = [[] for _ in candidates]

    for index in val_indices:
        row = rows[index]
        x = torch.from_numpy(features[index].astype('float32'))[None].to(device)
        field = model(x)[0, 0].cpu().numpy()
        gt = row['vector'].replace('/vectors/', '/images/').replace('.svg', '__clean_256.png')
        with Image.open(data / gt) as im:
            target = im.convert('L').copy()
        for j, config in enumerate(candidates):
            svg, info = field_to_svg(field, width=256, height=256, **config)
            after = render(svg)
            values[j].append({
                **compare(after, target),
                'anchors': info['anchor_points'],
                'topo': topology(after) == topology(target),
            })

    for index in vm_sel:
        x = torch.from_numpy(vm_x[index].astype('float32'))[None].to(device)
        field = model(x)[0, 0].cpu().numpy()
        gt_arr = np.where(vm_yw[vm_idx[index], 0] > 0, 0, 255).astype(np.uint8)
        target = Image.fromarray(gt_arr, mode='L')
        for j, config in enumerate(candidates):
            svg, info = field_to_svg(field, width=256, height=256, **config)
            after = render(svg)
            values[j].append({
                **compare(after, target),
                'anchors': info['anchor_points'],
                'topo': topology(after) == topology(target),
            })

    summaries = []
    total_n = len(val_indices) + len(vm_sel)
    for config, results in zip(candidates, values):
        summary = {
            'config': config,
            **{key: float(np.mean([x[key] for x in results])) for key in ('iou', 'mean_boundary_distance_px', 'anchors')},
            'topology_matches': sum(x['topo'] for x in results),
            'total_images': total_n,
        }
        summary['eligible'] = summary['iou'] >= 0.9830 and summary['mean_boundary_distance_px'] <= 0.11 and summary['topology_matches'] >= total_n - 6
        summaries.append(summary)

    eligible = [s for s in summaries if s['eligible']]
    chosen = min(eligible, key=lambda s: s['anchors']) if eligible else max(summaries, key=lambda s: (s['topology_matches'], s['iou']))
    report = {'split': 'val + val_multi', 'candidates': summaries, 'selected': chosen}
    (run / 'export_calibration.json').write_text(json.dumps(report, indent=2) + '\n')
    (run / 'export_config.json').write_text(json.dumps(chosen['config'], indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--run', type=Path, default=root / 'run_v6')
    parser.add_argument('--cache', type=Path, default=root / 'data_cache')
    parser.add_argument('--data', type=Path, default=Path(r'D:\glyph_vector\glyph_vector_dataset'))
    main(parser.parse_args())
