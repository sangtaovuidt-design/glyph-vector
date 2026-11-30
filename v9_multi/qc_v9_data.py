"""QC audit for V9 hard-sample dataset cache."""
import json
from pathlib import Path
import numpy as np


def qc_split(cache_dir: Path, split_name: str):
    x = np.load(cache_dir / f'{split_name}_x.npy', mmap_mode='r')
    yw = np.load(cache_dir / f'{split_name}_yw.npy', mmap_mode='r')
    idx = np.load(cache_dir / f'{split_name}_indices.npy')
    cats = json.loads((cache_dir / f'{split_name}_cats.json').read_text(encoding='utf-8'))
    assert len(x) == len(idx) == len(cats)
    for start in range(0, len(x), 1024):
        assert np.isfinite(x[start:start + 1024]).all()
    for start in range(0, len(yw), 1024):
        assert np.isfinite(yw[start:start + 1024]).all()
    rng = np.random.default_rng(77)
    sids = rng.choice(len(x), size=min(400, len(x)), replace=False)
    ious, c_means = [], []
    for i in sids:
        m_in = x[i, 0].astype('float32') >= 0.5
        m_gt = yw[idx[i], 0].astype('float32') > 0
        ious.append(np.count_nonzero(m_in & m_gt) / max(1, np.count_nonzero(m_in | m_gt)))
        c_means.append(float((yw[idx[i], 1].astype('float32') > 0.35).mean()))
    return {
        'images': int(len(x)), 'targets': int(len(yw)),
        'min_iou_x_vs_y': float(min(ious)), 'mean_iou_x_vs_y': float(np.mean(ious)),
        'mean_sharp_corner_pixel_ratio': float(np.mean(c_means)),
    }


def main():
    cache_dir = Path(r'D:\glyph_vector\v9_multi\data_cache')
    rep = {s: qc_split(cache_dir, s) for s in ('train', 'val', 'test')}
    (cache_dir / 'qc_report.json').write_text(json.dumps(rep, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
