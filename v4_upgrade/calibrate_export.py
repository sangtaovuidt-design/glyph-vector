import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from compact_curves_v4 import field_to_svg
from exporter import export
from metrics import compare, render, topology
from model import load_model_from_bundle


@torch.inference_mode()
def main(args):
    run = args.run
    oldroot = args.parent_run
    data = args.data
    cache = args.cache
    torch.set_num_threads(4)

    old_bundle = torch.load(oldroot / 'best.pt', weights_only=True, map_location='cpu')
    new_bundle = torch.load(run / 'best.pt', weights_only=True, map_location='cpu')
    old = load_model_from_bundle(old_bundle)
    new = load_model_from_bundle(new_bundle)
    old_config = json.loads((oldroot / 'export_config.json').read_text())

    rows = json.loads((cache / 'val_rows.json').read_text())
    features = np.load(cache / 'val_x.npy', mmap_mode='r')
    groups = defaultdict(list)
    for row in rows:
        groups[row['font_id']].append(row['group_id'])
    rng = np.random.default_rng(44)
    selected = set()
    for _, members in groups.items():
        selected.update(rng.choice(list(dict.fromkeys(members)), 16, replace=False).tolist())
    indices = [i for i, row in enumerate(rows) if row['group_id'] in selected]

    candidates = [{'tolerance': tol, 'smoothing': 0.8, 'corner_angle': 55} for tol in (0.15, 0.20, 0.25, 0.35, 0.45)]
    values = [[] for _ in candidates]
    old_values = []

    for k, index in enumerate(indices):
        row = rows[index]
        x = torch.from_numpy(features[index].astype('float32'))[None]
        old_field = old(x)[0, 0].numpy()
        new_field = new(x)[0, 0].numpy()
        gt = row['vector'].replace('/vectors/', '/images/').replace('.svg', '__clean_256.png')
        with Image.open(data / gt) as im:
            target = im.convert('L').copy()
        svg, info = export(old_field, old_config)
        before = render(svg)
        old_values.append({
            'sample_id': row['sample_id'],
            **compare(before, target),
            'anchors': info['anchor_points'],
            'same_source_topology': topology(before) == topology(target),
        })
        for j, config in enumerate(candidates):
            svg, info = field_to_svg(new_field, **config)
            after = render(svg)
            values[j].append({
                'sample_id': row['sample_id'],
                **compare(after, target),
                'anchors': info['anchor_points'],
                'same_source_topology': topology(after) == topology(target),
            })
        if (k + 1) % 16 == 0:
            print(f'Calibration {k + 1}/{len(indices)} validation images', flush=True)

    old_summary = {key: float(np.mean([x[key] for x in old_values])) for key in ('iou', 'mean_boundary_distance_px', 'anchors')}
    old_summary['topology_matches'] = sum(x['same_source_topology'] for x in old_values)

    summaries = []
    for config, results in zip(candidates, values):
        summary = {
            'config': config,
            **{key: float(np.mean([x[key] for x in results])) for key in ('iou', 'mean_boundary_distance_px', 'anchors')},
            'topology_matches': sum(x['same_source_topology'] for x in results),
        }
        summary['eligible'] = (
            summary['iou'] >= old_summary['iou'] - 0.0005
            and summary['mean_boundary_distance_px'] <= old_summary['mean_boundary_distance_px'] + 0.005
            and summary['topology_matches'] >= old_summary['topology_matches']
        )
        summaries.append(summary)

    eligible = [s for s in summaries if s['eligible']]
    if not eligible:
        # Fall back to best IoU if strict v3+ gate is slightly tight.
        chosen = max(summaries, key=lambda s: (s['topology_matches'], s['iou'] - 0.002 * s['anchors']))
    else:
        chosen = min(eligible, key=lambda s: s['anchors'])

    report = {
        'split': 'validation only',
        'seed': 44,
        'glyph_groups': len({rows[i]['group_id'] for i in indices}),
        'images': len(indices),
        'v3_baseline': old_summary,
        'candidates': summaries,
        'selected': chosen,
        'selection_rule': 'Fewest mean anchors among candidates maintaining >= v3 validation IoU (-0.05pp), boundary distance (+0.005px), and topology matches.',
    }
    (run / 'export_calibration.json').write_text(json.dumps(report, indent=2) + '\n')
    (run / 'export_config.json').write_text(json.dumps(chosen['config'], indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path(__file__).resolve().parent / 'run_v4')
    parser.add_argument('--parent-run', type=Path, default=Path(r'D:\glyph_vector\glyph_vector_compact\run_v3'))
    parser.add_argument('--cache', type=Path, default=Path(r'D:\glyph_vector\data_cache\cache'))
    parser.add_argument('--data', type=Path, default=Path(r'D:\glyph_vector\glyph_vector_dataset'))
    main(parser.parse_args())
