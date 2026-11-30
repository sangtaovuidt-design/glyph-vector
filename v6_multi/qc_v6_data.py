"""Automated quality-control audit for V6 multi-glyph dataset cache."""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage


def qc_split(cache_dir, split_name):
    x = np.load(cache_dir / f'{split_name}_x.npy', mmap_mode='r')
    yw = np.load(cache_dir / f'{split_name}_yw.npy', mmap_mode='r')
    idx = np.load(cache_dir / f'{split_name}_indices.npy')

    assert np.isfinite(x).all(), f'{split_name}_x contains NaN/Inf'
    assert np.isfinite(yw).all(), f'{split_name}_yw contains NaN/Inf'

    rng = np.random.default_rng(77)
    sample_ids = rng.choice(len(x), size=min(400, len(x)), replace=False)
    ious = []
    ink_ratios = []
    strokes = []
    for i in sample_ids:
        xi = x[i].astype('float32')
        yi = yw[idx[i], 0].astype('float32')
        m_in = xi[0] >= 0.5
        m_gt = yi > 0
        ink_ratios.append(float(m_gt.mean()))
        inter = np.count_nonzero(m_in & m_gt)
        union = np.count_nonzero(m_in | m_gt)
        ious.append(inter / max(1, union))
        if m_gt.any():
            edt = ndimage.distance_transform_edt(m_gt)
            strokes.append(float(2.0 * np.percentile(edt[m_gt], 95)))

    return {
        'images': int(len(x)),
        'targets': int(len(yw)),
        'min_iou_x_vs_y': float(min(ious)),
        'mean_iou_x_vs_y': float(np.mean(ious)),
        'min_ink_ratio': float(min(ink_ratios)),
        'max_ink_ratio': float(max(ink_ratios)),
        'stroke_width_p05': float(np.percentile(strokes, 5)),
        'stroke_width_median': float(np.median(strokes)),
        'stroke_width_p95': float(np.percentile(strokes, 95)),
    }


def main():
    cache_dir = Path(r'D:\glyph_vector\v6_multi\data_cache')
    report = {s: qc_split(cache_dir, s) for s in ('train', 'val_multi', 'test_multi')}
    (cache_dir / 'qc_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
