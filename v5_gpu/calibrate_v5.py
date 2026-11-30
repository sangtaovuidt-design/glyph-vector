import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from compact_curves_v5 import field_to_svg
from metrics import compare, render, topology
from model_v5 import load_v5_model


@torch.inference_mode()
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run = args.run
    cache = args.cache
    data = args.data

    bundle = torch.load(run / 'best.pt', weights_only=True, map_location='cpu')
    model = load_v5_model(bundle, device=device)

    rows = json.loads((cache / 'val_rows.json').read_text(encoding='utf-8'))
    features = np.load(cache / 'val_x.npy', mmap_mode='r')
    groups = defaultdict(list)
    for row in rows:
        groups[row['font_id']].append(row['group_id'])
    rng = np.random.default_rng(44)
    selected = set()
    for _, members in groups.items():
        selected.update(rng.choice(list(dict.fromkeys(members)), 16, replace=False).tolist())
    indices = [i for i, row in enumerate(rows) if row['group_id'] in selected]

    candidates = [{'tolerance': tol, 'smoothing': 0.8, 'corner_angle': 55} for tol in (0.15, 0.20, 0.25, 0.35)]
    values = [[] for _ in candidates]

    for k, index in enumerate(indices):
        row = rows[index]
        x = torch.from_numpy(features[index].astype('float32'))[None].to(device)
        field = model(x)[0, 0].cpu().numpy()
        gt = row['vector'].replace('/vectors/', '/images/').replace('.svg', '__clean_256.png')
        with Image.open(data / gt) as im:
            target = im.convert('L').copy()
        for j, config in enumerate(candidates):
            svg, info = field_to_svg(field, **config)
            after = render(svg)
            values[j].append({
                'sample_id': row['sample_id'],
                **compare(after, target),
                'anchors': info['anchor_points'],
                'same_source_topology': topology(after) == topology(target),
            })
        if (k + 1) % 16 == 0:
            print(f'Calibration {k + 1}/{len(indices)} validation images', flush=True)

    summaries = []
    for config, results in zip(candidates, values):
        summary = {
            'config': config,
            **{key: float(np.mean([x[key] for x in results])) for key in ('iou', 'mean_boundary_distance_px', 'anchors')},
            'topology_matches': sum(x['same_source_topology'] for x in results),
        }
        # Require higher IoU than v4's validation level (0.9856) and full 95/95 topology match
        summary['eligible'] = summary['iou'] >= 0.9860 and summary['topology_matches'] == len(indices)
        summaries.append(summary)

    eligible = [s for s in summaries if s['eligible']]
    chosen = min(eligible, key=lambda s: s['anchors']) if eligible else max(summaries, key=lambda s: (s['topology_matches'], s['iou']))

    report = {
        'split': 'validation only',
        'seed': 44,
        'images': len(indices),
        'candidates': summaries,
        'selected': chosen,
    }
    (run / 'export_calibration.json').write_text(json.dumps(report, indent=2) + '\n')
    (run / 'export_config.json').write_text(json.dumps(chosen['config'], indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--run', type=Path, default=root / 'run_v5')
    parser.add_argument('--cache', type=Path, default=root / 'data_cache')
    parser.add_argument('--data', type=Path, default=Path(r'D:\glyph_vector\glyph_vector_dataset'))
    main(parser.parse_args())
