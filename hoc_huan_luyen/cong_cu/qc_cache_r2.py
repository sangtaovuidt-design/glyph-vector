"""Ảnh QC cho cache sinh bởi các script v12 (bản r2): mỗi phần train/val/test vài mẫu, kèm tên font và nhóm từ meta.

Mỗi ô: ảnh vào (kênh mực của ảnh đầu tiên của đích), viền SDF màu xanh, góc (corner prob > 0.45) màu đỏ,
dòng chữ: phần, loại mẫu, font, nhóm. Đọc {split}_x.npy, {split}_yw.npy, {split}_indices.npy, {split}_meta.jsonl.
Chạy: python hoc_huan_luyen/cong_cu/qc_cache_r2.py <thư mục cache> [--moi-phan 8] [--ra qc.png]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8')
    except Exception:  # noqa: BLE001
        pass

ap = argparse.ArgumentParser()
ap.add_argument('cache', type=Path)
ap.add_argument('--moi-phan', type=int, default=8)
ap.add_argument('--ra', type=Path)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()

S = 256
seg = Path('C:/Windows/Fonts/segoeui.ttf')
lab = ImageFont.truetype(str(seg), 13) if seg.exists() else ImageFont.load_default()
rng = np.random.default_rng(a.seed)
o_list = []
for split in ('train', 'val', 'test'):
    px = a.cache / f'{split}_x.npy'
    if not px.exists():
        continue
    x = np.load(px, mmap_mode='r')
    yw = np.load(a.cache / f'{split}_yw.npy', mmap_mode='r')
    idx = np.load(a.cache / f'{split}_indices.npy')
    meta = [json.loads(l) for l in (a.cache / f'{split}_meta.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    # ảnh đầu tiên của mỗi đích
    dau = {}
    for i_img, t in enumerate(idx):
        dau.setdefault(int(t), i_img)
    chon = rng.choice(len(meta), size=min(a.moi_phan, len(meta)), replace=False)
    for t in sorted(chon):
        m = meta[t]
        assert m['i'] == t, (split, t, m['i'])
        ink = np.asarray(x[dau[t]][0], dtype=np.float32)
        img = np.clip((1.0 - ink) * 255.0, 0, 255).astype(np.uint8)
        vis = np.stack([img] * 3, axis=-1)
        sdf = np.asarray(yw[t][0], dtype=np.float32)
        cp = np.asarray(yw[t][1], dtype=np.float32)
        vis[np.abs(sdf) < 0.09] = [40, 120, 255]
        vis[cp > 0.45] = [255, 50, 50]
        tile = Image.new('RGB', (S, S + 34), 'white')
        tile.paste(Image.fromarray(vis), (0, 34))
        d = ImageDraw.Draw(tile)
        d.text((3, 1), f"{split} · {m.get('cat', '')}", font=lab, fill=(0, 110, 30))
        d.text((3, 17), f"{m.get('font') or '-'} [{m.get('nhom') or '-'}]", font=lab, fill=(20, 20, 20))
        o_list.append(tile)

cols = 8
rows = (len(o_list) + cols - 1) // cols
canvas = Image.new('RGB', (cols * S, rows * (S + 34)), (235, 235, 235))
for i, t in enumerate(o_list):
    canvas.paste(t, ((i % cols) * S, (i // cols) * (S + 34)))
ra = a.ra or a.cache / 'qc_r2.png'
canvas.save(ra, optimize=True)
print(f'QC: {ra} ({len(o_list)} ô)')
