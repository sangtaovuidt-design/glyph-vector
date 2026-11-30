"""Automated per-category quality-control audit for V7 dataset cache."""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage


def _audit_indices(x, yw, idx, sel_ids):
    rng = np.random.default_rng(77)
    if len(sel_ids) > 400:
        sample_ids = rng.choice(sel_ids, size=400, replace=False)
    else:
        sample_ids = sel_ids
    ious, ink_ratios, strokes = [], [], []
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
        'count': int(len(sel_ids)),
        'min_iou_x_vs_y': float(min(ious)),
        'mean_iou_x_vs_y': float(np.mean(ious)),
        'min_ink_ratio': float(min(ink_ratios)),
        'max_ink_ratio': float(max(ink_ratios)),
        'stroke_width_p05': float(np.percentile(strokes, 5)) if strokes else 0.0,
        'stroke_width_median': float(np.median(strokes)) if strokes else 0.0,
        'stroke_width_p95': float(np.percentile(strokes, 95)) if strokes else 0.0,
    }


def qc_split(cache_dir: Path, split_name: str):
    x = np.load(cache_dir / f'{split_name}_x.npy', mmap_mode='r')
    yw = np.load(cache_dir / f'{split_name}_yw.npy', mmap_mode='r')
    idx = np.load(cache_dir / f'{split_name}_indices.npy')
    cats = json.loads((cache_dir / f'{split_name}_cats.json').read_text(encoding='utf-8'))

    assert len(x) == len(idx) == len(cats), f'Length mismatch in {split_name}'
    # Finite check in chunks so RAM stays tiny
    for start in range(0, len(x), 1024):
        assert np.isfinite(x[start:start + 1024]).all(), f'{split_name}_x NaN/Inf at {start}'
    for start in range(0, len(yw), 1024):
        assert np.isfinite(yw[start:start + 1024]).all(), f'{split_name}_yw NaN/Inf at {start}'

    all_ids = np.arange(len(x))
    out = {
        'images': int(len(x)),
        'targets': int(len(yw)),
        'overall': _audit_indices(x, yw, idx, all_ids),
        'by_category': {},
    }
    cats_arr = np.asarray(cats)
    for c in sorted(set(cats)):
        ids = np.where(cats_arr == c)[0]
        out['by_category'][c] = _audit_indices(x, yw, idx, ids)
    return out


def main():
    cache_dir = Path(r'D:\glyph_vector\v7_multi\data_cache')
    report = {s: qc_split(cache_dir, s) for s in ('train', 'val', 'test')}
    (cache_dir / 'qc_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
