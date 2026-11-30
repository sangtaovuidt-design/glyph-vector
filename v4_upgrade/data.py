import hashlib
import io
import json
import os
from pathlib import Path

if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import cairosvg
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy import ndimage
from torch.utils.data import Dataset

from model import MODEL_CONFIG


def signed_distance(ink):
    ink = np.asarray(ink, dtype=np.float32)
    mask = ink >= 0.5
    distance = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
    # AA pixels encode subpixel coverage; retain it rather than quantizing every edge.
    distance = distance - np.sign(distance) * 0.5 + ink - mask.astype(np.float32)
    return np.clip(distance / MODEL_CONFIG['distance_scale'], -1, 1).astype(np.float32)


def preprocess(image, auto_frame=False):
    image = ImageOps.exif_transpose(image).convert('RGBA')
    white = Image.new('RGBA', image.size, (255, 255, 255, 255))
    white.alpha_composite(image)
    image = white.convert('RGB')
    gray = image.convert('L')
    if auto_frame:
        gray = ImageOps.autocontrast(gray)
        # Designed for a dark isolated glyph on a light background.
        mask = gray.point(lambda value: 255 if value < 200 else 0)
        bounds = mask.getbbox()
        if bounds is None:
            raise ValueError('No dark glyph found on the light background')
        glyph = gray.crop(bounds)
        longest = max(glyph.size)
        resized = glyph.resize(tuple(max(1, round(v * 208 / longest)) for v in glyph.size), Image.Resampling.LANCZOS)
        gray = Image.new('L', (256, 256), 255)
        gray.paste(resized, ((256 - resized.width) // 2, (256 - resized.height) // 2))
    gray = gray.resize((128, 128), Image.Resampling.LANCZOS)
    ink = 1 - np.asarray(gray, dtype=np.float32) / 255
    return np.stack((ink, signed_distance(ink))).astype(np.float32)


def load_rows(root, split):
    manifest = root / 'metadata/qc_filtered' / split / 'manifest.jsonl'
    return [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()]


def prepare_cache(root, output):
    cache = output / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split in ('train', 'val', 'test'):
        rows = load_rows(root, split)
        groups = list(dict.fromkeys(r['group_id'] for r in rows))
        group_index = {g: i for i, g in enumerate(groups)}
        x = np.lib.format.open_memmap(cache / f'{split}_x.npy', mode='w+', dtype=np.float16, shape=(len(rows), 2, 128, 128))
        target = np.lib.format.open_memmap(cache / f'{split}_y.npy', mode='w+', dtype=np.float16, shape=(len(groups), 1, 128, 128))
        indices = np.array([group_index[r['group_id']] for r in rows], dtype=np.int64)
        completed = set()
        for i, row in enumerate(rows):
            with Image.open(root / row['image']) as image:
                x[i] = preprocess(image)
            if row['group_id'] not in completed:
                png = cairosvg.svg2png(url=str(root / row['vector']), output_width=128, output_height=128)
                ink = 1 - np.asarray(Image.open(io.BytesIO(png)).convert('L'), dtype=np.float32) / 255
                target[group_index[row['group_id']], 0] = signed_distance(ink)
                completed.add(row['group_id'])
        x.flush()
        target.flush()
        np.save(cache / f'{split}_indices.npy', indices)
        (cache / f'{split}_rows.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
        manifest = root / 'metadata/qc_filtered' / split / 'manifest.jsonl'
        hashes[split] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        print(f'Prepared {split}: {len(rows)} images, {len(groups)} SVG targets', flush=True)
    (output / 'dataset_fingerprints.json').write_text(json.dumps(hashes, indent=2) + '\n')


class GlyphDataset(Dataset):
    def __init__(self, cache, split):
        self.x = np.load(cache / f'{split}_x.npy', mmap_mode='r')
        self.y = np.load(cache / f'{split}_y.npy', mmap_mode='r')
        self.indices = np.load(cache / f'{split}_indices.npy')

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return torch.from_numpy(self.x[index].astype(np.float32)), torch.from_numpy(self.y[self.indices[index]].astype(np.float32))
