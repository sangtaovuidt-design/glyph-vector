import argparse
import hashlib
import json
import os
from pathlib import Path

if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import cairosvg
import numpy as np
import torch
from PIL import Image, ImageOps

from exporter_v5 import export
from model_v5 import load_v5_model
from prepare_v5_data import SIZE, signed_distance_256


def preprocess_image_256(image, auto_frame=True):
    image = ImageOps.exif_transpose(image).convert('RGBA')
    white = Image.new('RGBA', image.size, (255, 255, 255, 255))
    white.alpha_composite(image)
    gray = white.convert('RGB').convert('L')
    if auto_frame:
        gray = ImageOps.autocontrast(gray)
        mask = gray.point(lambda value: 255 if value < 200 else 0)
        bounds = mask.getbbox()
        if bounds is None:
            raise ValueError('No dark glyph found on the light background')
        glyph = gray.crop(bounds)
        longest = max(glyph.size)
        resized = glyph.resize(tuple(max(1, round(v * 208 / longest)) for v in glyph.size), Image.Resampling.LANCZOS)
        gray = Image.new('L', (SIZE, SIZE), 255)
        gray.paste(resized, ((SIZE - resized.width) // 2, (SIZE - resized.height) // 2))
    elif gray.size != (SIZE, SIZE):
        gray = gray.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    ink = 1.0 - np.asarray(gray, dtype=np.float32) / 255.0
    return np.stack((ink, signed_distance_256(ink))).astype(np.float32)


@torch.inference_mode()
def predict(model, device, image, config, auto_frame=True):
    x = preprocess_image_256(image, auto_frame=auto_frame)
    tx = torch.from_numpy(x)[None].to(device)
    field = model(tx)[0, 0].cpu().numpy()
    svg, info = export(field, config)
    return svg, info, field


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('image', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=root / 'run_v5/best.pt')
    parser.add_argument('--config', type=Path, default=root / 'run_v5/export_config.json')
    parser.add_argument('--output', type=Path, default=Path('v5_prediction.svg'))
    parser.add_argument('--already-framed', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = load_v5_model(bundle, device=device)
    config = json.loads(args.config.read_text())

    with Image.open(args.image) as image:
        svg, info, field = predict(model, device, image, config, not args.already_framed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg, encoding='utf-8')
    cairosvg.svg2png(bytestring=svg.encode(), background_color='white', write_to=str(args.output.with_suffix('.png')))
    np.save(args.output.with_suffix('.field.npy'), field)
    report = {
        'neural_model_used': True,
        'revision': bundle.get('revision'),
        'epoch': bundle.get('epoch'),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'input_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
        'source': args.image.name,
        'anchor_definition': 'Closed-contour segment endpoints; tangent handles and duplicated closing points are excluded.',
        **info,
    }
    args.output.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
