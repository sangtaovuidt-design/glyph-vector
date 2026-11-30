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
from PIL import Image

from data import preprocess
from exporter import export
from model import load_model_from_bundle


def load_model(checkpoint):
    bundle = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = load_model_from_bundle(bundle)
    return model, bundle


@torch.inference_mode()
def predict(model, image, config, auto_frame=True):
    x = preprocess(image, auto_frame=auto_frame)
    field = model(torch.from_numpy(x)[None])[0, 0].numpy()
    svg, info = export(field, config)
    return svg, info, field


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('image', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=root / 'run_v4/best.pt')
    parser.add_argument('--config', type=Path, default=root / 'run_v4/export_config.json')
    parser.add_argument('--output', type=Path, default=Path('v4_prediction.svg'))
    parser.add_argument('--already-framed', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, bundle = load_model(args.checkpoint)
    config = json.loads(args.config.read_text())
    with Image.open(args.image) as image:
        svg, info, field = predict(model, image, config, not args.already_framed)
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
