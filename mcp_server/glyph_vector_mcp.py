"""Stdio MCP server exposing Glyph Vector V10 Dual-Head raster-to-vector tools."""
import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import cairosvg
import numpy as np
import torch
from mcp.server.fastmcp import FastMCP
from PIL import Image, ImageDraw, ImageOps

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
V10_DIR = REPO_ROOT / 'v10_multi'
DEFAULT_CHECKPOINT = V10_DIR / 'run_v10' / 'best.pt'
DEFAULT_CONFIG = REPO_ROOT / 'v6_multi' / 'run_v6' / 'export_config.json'

if str(V10_DIR) not in sys.path:
    sys.path.insert(0, str(V10_DIR))

import infer_v10  # noqa: E402
import metrics  # noqa: E402
from model_v10 import load_v10_model  # noqa: E402

mcp = FastMCP('glyph-vector')
_MODEL_CACHE = {}


def _resolve_checkpoint(checkpoint: str) -> Path:
    return Path(checkpoint).expanduser().resolve() if checkpoint else DEFAULT_CHECKPOINT


def _resolve_config(config: str) -> Path:
    return Path(config).expanduser().resolve() if config else DEFAULT_CONFIG


def _get_model(checkpoint_path: Path):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    key = str(checkpoint_path)
    if key not in _MODEL_CACHE:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        bundle = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        model = load_v10_model(bundle, device=device)
        model.eval()
        sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        params = sum(p.numel() for p in model.parameters())
        _MODEL_CACHE[key] = (model, device, bundle, sha, params)
    return _MODEL_CACHE[key]


def _flatten_gray(image: Image.Image) -> Image.Image:
    im_t = ImageOps.exif_transpose(image)
    if 'A' in im_t.getbands():
        rgba = im_t.convert('RGBA')
        white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        white.alpha_composite(rgba)
        return white.convert('RGB').convert('L')
    return im_t.convert('L')


def _compute_page_metrics(page_svg: str, gray_gt: Image.Image) -> dict:
    png_bytes = cairosvg.svg2png(bytestring=page_svg.encode('utf-8'), background_color='white')
    pred_gray = Image.open(io.BytesIO(png_bytes)).convert('L')
    if pred_gray.size != gray_gt.size:
        pred_gray = pred_gray.resize(gray_gt.size, Image.Resampling.BILINEAR)
    comp = metrics.compare(pred_gray, gray_gt)
    return {
        **comp,
        'input_topology': list(metrics.topology(gray_gt)),
        'vector_topology': list(metrics.topology(pred_gray)),
    }


@mcp.tool()
def get_model_info(checkpoint: str = '', config: str = '') -> dict:
    """Return loaded GlyphBoundaryNet-v10 Dual-Head checkpoint info, device, parameter count, and export config."""
    ckpt_p = _resolve_checkpoint(checkpoint)
    cfg_p = _resolve_config(config)
    _, device, bundle, sha, params = _get_model(ckpt_p)
    cfg = json.loads(cfg_p.read_text(encoding='utf-8'))
    return {
        'checkpoint': str(ckpt_p),
        'checkpoint_sha256': sha,
        'revision': bundle.get('revision'),
        'epoch': bundle.get('epoch'),
        'parameters': params,
        'device': str(device),
        'cuda_available': bool(torch.cuda.is_available()),
        'export_config': cfg,
    }


@mcp.tool()
def inspect_glyph_image(image_path: str) -> dict:
    """Inspect raster dimensions, DPI metadata, ink pixel coverage, stroke width estimate, and detected line regions."""
    src = Path(image_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f'Image not found: {src}')
    with Image.open(src) as im:
        dpi = im.info.get('dpi') if hasattr(im, 'info') else None
        gray = _flatten_gray(im)
    arr = np.asarray(gray)
    _, mask, regions = infer_v10.group_page_lines(arr)
    stroke_px = infer_v10.estimate_stroke_width(arr) if mask.any() else 0.0
    return {
        'image_path': str(src),
        'width_px': int(gray.width),
        'height_px': int(gray.height),
        'dpi': [float(dpi[0]), float(dpi[1])] if (isinstance(dpi, tuple) and len(dpi) >= 2) else None,
        'dark_pixels_lt_200': int(mask.sum()),
        'estimated_stroke_width_px': round(float(stroke_px), 2),
        'regions_detected': len(regions),
        'region_boxes': [{'region_id': int(r[0]), 'bbox_xyxy': [int(r[1]), int(r[2]), int(r[3]), int(r[4])]} for r in regions],
    }


@mcp.tool()
def vectorize_image(
    image_path: str,
    output_svg: str = '',
    checkpoint: str = '',
    config: str = '',
    already_framed: bool = False,
) -> dict:
    """Vectorize a dark-on-light glyph image with V10 Dual-Head into SVG, Illustrator-ready PDF, PNG preview, and metrics JSON."""
    src = Path(image_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f'Image not found: {src}')

    ckpt_p = _resolve_checkpoint(checkpoint)
    cfg_p = _resolve_config(config)
    model, device, bundle, sha, _ = _get_model(ckpt_p)
    cfg = json.loads(cfg_p.read_text(encoding='utf-8'))

    out_svg_p = Path(output_svg).expanduser().resolve() if output_svg else src.with_name(f'{src.stem}_v10.svg')
    out_svg_p.parent.mkdir(parents=True, exist_ok=True)
    page_svg_p = out_svg_p.with_name(out_svg_p.stem + '_page.svg')
    page_pdf_p = out_svg_p.with_name(out_svg_p.stem + '_page.pdf')
    preview_png_p = out_svg_p.with_suffix('.png')
    report_json_p = out_svg_p.with_suffix('.json')

    with Image.open(src) as im:
        orig_dpi = im.info.get('dpi') if hasattr(im, 'info') else None
        gray_gt = _flatten_gray(im)
        page_svg, crop_svg, info = infer_v10.vectorize_image(
            model, device, im, cfg, mode=('already_framed' if already_framed else 'auto')
        )

    orig_w, orig_h = info['original_size']
    if orig_dpi and isinstance(orig_dpi, tuple) and orig_dpi[0] > 0 and orig_dpi[1] > 0:
        w_mm = orig_w * 25.4 / float(orig_dpi[0])
        h_mm = orig_h * 25.4 / float(orig_dpi[1])
        page_svg_mm = page_svg.replace(
            f'width="{orig_w}" height="{orig_h}"',
            f'width="{w_mm:.6f}mm" height="{h_mm:.6f}mm"',
            1,
        )
    else:
        page_svg_mm = page_svg

    out_svg_p.write_text(crop_svg, encoding='utf-8')
    page_svg_p.write_text(page_svg_mm, encoding='utf-8')
    cairosvg.svg2pdf(bytestring=page_svg_mm.encode('utf-8'), write_to=str(page_pdf_p))
    cairosvg.svg2png(bytestring=crop_svg.encode('utf-8'), background_color='white', write_to=str(preview_png_p))

    quality = _compute_page_metrics(page_svg, gray_gt)
    report = {
        'neural_model_used': True,
        'dual_head': True,
        'revision': bundle.get('revision'),
        'epoch': bundle.get('epoch'),
        'checkpoint_sha256': sha,
        'input_sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
        'source': src.name,
        **info,
        'quality_metrics': quality,
        'outputs': {
            'svg': str(out_svg_p),
            'page_svg': str(page_svg_p),
            'page_pdf': str(page_pdf_p),
            'preview_png': str(preview_png_p),
            'report_json': str(report_json_p),
        },
    }
    report_json_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report


def _run_self_test():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sample = tmp_dir / 'sample.png'
        img = Image.new('L', (128, 128), 255)
        draw = ImageDraw.Draw(img)
        draw.polygon([(24, 100), (64, 24), (104, 100), (84, 100), (64, 58), (44, 100)], fill=0)
        img.save(sample, dpi=(300, 300))

        info = get_model_info()
        insp = inspect_glyph_image(str(sample))
        res = vectorize_image(str(sample), str(tmp_dir / 'out.svg'))
        assert Path(res['outputs']['page_pdf']).is_file()
        assert res['quality_metrics']['iou'] > 0.90
        print(json.dumps({'self_test': 'PASSED', 'device': info['device'], 'inspected_regions': insp['regions_detected'], 'iou': res['quality_metrics']['iou'], 'anchors': res['anchor_points']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Glyph Vector V9 MCP Server')
    parser.add_argument('--self-test', action='store_true', help='Run offline smoke test and exit')
    args, _ = parser.parse_known_args()
    if args.self_test:
        _run_self_test()
    else:
        mcp.run()
