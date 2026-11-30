"""GPU fine-tuning script for GlyphBoundaryNet-V8 with Non-Regression Gate across V5/V6/V7/V8."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from model_v6 import GlyphBoundaryNetV6, MODEL_CONFIG_V6


class GeometricDataset256(Dataset):
    def __init__(self, cache_dir, split):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.index = np.load(self.cache_dir / f'{split}_indices.npy')
        cats_file = self.cache_dir / f'{split}_cats.json'
        self.cats = json.loads(cats_file.read_text(encoding='utf-8')) if cats_file.exists() else None
        self.x = None
        self.yw = None

    def _ensure_open(self):
        if self.x is None:
            self.x = np.load(self.cache_dir / f'{self.split}_x.npy', mmap_mode='r')
            self.yw = np.load(self.cache_dir / f'{self.split}_yw.npy', mmap_mode='r')

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        self._ensure_open()
        return (
            torch.from_numpy(self.x[i].astype('float32')),
            torch.from_numpy(self.yw[self.index[i]].astype('float32')),
        )


def geometric_loss_eval(pred, y, corner_map):
    weights = 1.0 + 6.0 * torch.exp(-y.abs() * 6.0)
    distance = (F.smooth_l1_loss(pred, y, reduction='none', beta=0.04) * weights).mean(dim=(1, 2, 3))
    corner_w = corner_map.clamp_min(0.05)
    corner_err = ((pred - y).abs() * corner_w).sum(dim=(1, 2, 3)) / corner_w.sum(dim=(1, 2, 3)).clamp_min(1e-6)
    return distance, corner_err


def loss_fn_v8(pred, y, corner_map):
    # Extra crisp boundary focus near SDF=0 (exp(-|y|*9.0)) + full corner_boost on true sharp vertices
    boundary_w = 1.0 + 6.5 * torch.exp(-y.abs() * 9.0)
    corner_boost = 1.0 + 4.0 * corner_map
    weights = boundary_w * corner_boost

    distance = (F.smooth_l1_loss(pred, y, reduction='none', beta=0.03) * weights).mean()
    error = pred - y
    band = ((y.abs() < 0.30).float() * (1.0 + 2.0 * corner_map))
    dx = (error[:, :, :, 2:] - error[:, :, :, :-2]) / 2.0
    dy = (error[:, :, 2:, :] - error[:, :, :-2, :]) / 2.0
    gradient = (dx.square() * band[:, :, :, 1:-1]).mean() + (dy.square() * band[:, :, 1:-1, :]).mean()
    # Relax curvature penalty away from corners slightly so tight micro-fillets (R=1.2-5px) aren't flattened
    curv_band = ((y.abs() < 0.30).float() * (0.35 + 2.0 * corner_map))
    lap = (
        error[:, :, 1:-1, 2:]
        + error[:, :, 1:-1, :-2]
        + error[:, :, 2:, 1:-1]
        + error[:, :, :-2, 1:-1]
        - 4.0 * error[:, :, 1:-1, 1:-1]
    )
    curvature = (lap.square() * curv_band[:, :, 1:-1, 1:-1]).mean()

    logits = pred * 16.0
    target_mask = (y > 0).float()
    bce = F.binary_cross_entropy_with_logits(logits, target_mask, weight=weights)
    probs = torch.sigmoid(logits)
    inter = (probs * target_mask).sum(dim=(1, 2, 3))
    denom = (probs + target_mask).sum(dim=(1, 2, 3)).clamp_min(1e-6)
    soft_dice = (1.0 - 2.0 * inter / denom).mean()

    return distance + 0.5 * gradient + 0.05 * curvature + 0.004 * bce + 0.02 * soft_dice


@torch.inference_mode()
def evaluate(model, loader, device, cats=None):
    model.eval()
    all_geo, all_corner, all_iou = [], [], []
    for x, yw in loader:
        x = x.to(device, non_blocking=True)
        yw = yw.to(device, non_blocking=True)
        y, corner_map = yw[:, 0:1], yw[:, 1:2]
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            pred = model(x)
            geo, c_err = geometric_loss_eval(pred.float(), y, corner_map)
        p = pred > 0
        t = y > 0
        iou = (p & t).sum((1, 2, 3)).float() / (p | t).sum((1, 2, 3)).float().clamp_min(1)
        all_geo.extend(geo.cpu().tolist())
        all_corner.extend(c_err.cpu().tolist())
        all_iou.extend(iou.cpu().tolist())

    res = {
        'geometric_sdf_loss': float(np.mean(all_geo)),
        'corner_mae': float(np.mean(all_corner)),
        'mask_iou': float(np.mean(all_iou)),
    }
    if cats is not None:
        by_cat = {}
        cats_arr = np.asarray(cats)
        g_arr, c_arr, i_arr = np.asarray(all_geo), np.asarray(all_corner), np.asarray(all_iou)
        for cat in sorted(set(cats)):
            m = cats_arr == cat
            by_cat[cat] = {
                'count': int(m.sum()),
                'geometric_sdf_loss': float(g_arr[m].mean()),
                'corner_mae': float(c_arr[m].mean()),
                'mask_iou': float(i_arr[m].mean()),
            }
        res['by_category'] = by_cat
    return res


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(48)
    np.random.seed(48)
    random.seed(48)
    args.run.mkdir(parents=True, exist_ok=True)

    model = GlyphBoundaryNetV6().to(device)
    init_from = None
    if args.init_checkpoint and args.init_checkpoint.exists():
        bundle = torch.load(args.init_checkpoint, weights_only=True, map_location='cpu')
        model.load_state_dict(bundle['state_dict'])
        init_from = str(args.init_checkpoint)
        print(f'Warm-started weights from {init_from}', flush=True)

    train_ds = GeometricDataset256(args.data_cache, 'train')
    val_v8_ds = GeometricDataset256(args.data_cache, 'val')
    val_v7_ds = GeometricDataset256(Path(r'D:\glyph_vector\v7_multi\data_cache'), 'val')
    val_v6_ds = GeometricDataset256(Path(r'D:\glyph_vector\v6_multi\data_cache'), 'val_multi')
    val_v5_ds = GeometricDataset256(Path(r'D:\glyph_vector\v5_gpu\data_cache'), 'val')
    val_v5_it_ds = GeometricDataset256(Path(r'D:\glyph_vector\v5_gpu\data_cache'), 'val_italic')

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))
    train_loader = DataLoader(train_ds, shuffle=True, generator=torch.Generator().manual_seed(48), **kw)
    val_v8_loader = DataLoader(val_v8_ds, **kw)
    val_v7_loader = DataLoader(val_v7_ds, **kw)
    val_v6_loader = DataLoader(val_v6_ds, **kw)
    val_v5_loader = DataLoader(val_v5_ds, **kw)
    val_v5_it_loader = DataLoader(val_v5_it_ds, **kw)

    base_v8 = evaluate(model, val_v8_loader, device, cats=val_v8_ds.cats)
    base_v7 = evaluate(model, val_v7_loader, device, cats=val_v7_ds.cats)
    base_v6 = evaluate(model, val_v6_loader, device)
    base_v5 = evaluate(model, val_v5_loader, device)
    base_v5_it = evaluate(model, val_v5_it_loader, device)

    print(f'Device: {device}, params={sum(p.numel() for p in model.parameters())}', flush=True)
    print(
        f"BASELINE v8={base_v8['mask_iou']:.5f} (micro_fillet={base_v8['by_category'].get('micro_fillet',{}).get('mask_iou',0):.5f}) "
        f"v7={base_v7['mask_iou']:.5f} v6={base_v6['mask_iou']:.5f} v5={base_v5['mask_iou']:.5f} v5_it={base_v5_it['mask_iou']:.5f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.04)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    config = {
        'architecture': dict(MODEL_CONFIG_V6, name='GlyphBoundaryNet-v8'),
        'param_count': sum(p.numel() for p in model.parameters()),
        'init_checkpoint': init_from,
        'epochs_planned': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'non_regression_max_drop': 0.0005,
        'baseline': {'val_v8': base_v8, 'val_v7': base_v7, 'val_v6': base_v6, 'val_v5': base_v5, 'val_v5_it': base_v5_it},
        'test_used_for_selection': False,
    }
    (args.run / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')

    best_score = -float('inf')
    best_epoch = None
    best_metrics = None
    start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        t0 = time.monotonic()
        for x, yw in train_loader:
            x = x.to(device, non_blocking=True)
            yw = yw.to(device, non_blocking=True)
            y, corner_map = yw[:, 0:1], yw[:, 1:2]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                pred = model(x)
                loss = loss_fn_v8(pred.float(), y, corner_map)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(x)
            count += len(x)
        scheduler.step()

        mv8 = evaluate(model, val_v8_loader, device, cats=val_v8_ds.cats)
        mv7 = evaluate(model, val_v7_loader, device, cats=val_v7_ds.cats)
        mv6 = evaluate(model, val_v6_loader, device)
        mv5 = evaluate(model, val_v5_loader, device)
        mv5_it = evaluate(model, val_v5_it_loader, device)

        # Non-Regression Gate: never let V5/V6/V7 sharp-corner accuracy drop > 0.0005 IoU
        gate_ok = (
            mv7['mask_iou'] >= base_v7['mask_iou'] - 0.0005
            and mv6['mask_iou'] >= base_v6['mask_iou'] - 0.0005
            and mv5['mask_iou'] >= base_v5['mask_iou'] - 0.0005
            and mv5_it['mask_iou'] >= base_v5_it['mask_iou'] - 0.0005
        )
        by_c = mv8.get('by_category', {})
        mf_iou = by_c.get('micro_fillet', {}).get('mask_iou', mv8['mask_iou'])
        sc_iou = by_c.get('sharp_contrast', {}).get('mask_iou', mv8['mask_iou'])
        rs_iou = by_c.get('rounded_serif', {}).get('mask_iou', mv8['mask_iou'])
        score = (
            0.35 * mv8['mask_iou']
            + 0.25 * 0.5 * (mf_iou + sc_iou)
            + 0.20 * mv7['mask_iou']
            + 0.20 * mv6['mask_iou']
            - 0.5 * mv8['geometric_sdf_loss']
            - 0.4 * mv8['corner_mae']
        )

        record = {
            'epoch': epoch,
            'lr': optimizer.param_groups[0]['lr'],
            'train_loss': total / count,
            'gate_ok': gate_ok,
            'val_v8': mv8,
            'val_v7': mv7,
            'val_v6': mv6,
            'val_v5': mv5,
            'val_v5_it': mv5_it,
            'score': score,
            'seconds': time.monotonic() - t0,
        }
        ckpt = {
            'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            'model_config': config['architecture'],
            'epoch': epoch,
            'revision': 'v8-micro-fillet-and-sharp-corner-balanced',
            'val_v8_metrics': mv8,
            'val_v7_metrics': mv7,
            'val_v6_metrics': mv6,
            'val_v5_metrics': mv5,
        }
        if gate_ok and score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = {'val_v8': mv8, 'val_v7': mv7, 'val_v6': mv6, 'val_v5': mv5, 'val_v5_it': mv5_it}
            torch.save(ckpt, args.run / 'best.pt')
        torch.save(ckpt, args.run / 'last.pt')
        with (args.run / 'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')

        print(
            f"EPOCH {epoch}/{args.epochs} gate={gate_ok} loss={record['train_loss']:.5f} "
            f"v8={mv8['mask_iou']:.5f} (mf={mf_iou:.4f} sc={sc_iou:.4f} rs={rs_iou:.4f}) "
            f"v7={mv7['mask_iou']:.5f} v6={mv6['mask_iou']:.5f} v5={mv5['mask_iou']:.5f} "
            f"best={best_epoch} ({record['seconds']:.1f}s)",
            flush=True,
        )

    if best_epoch is None:
        # Fallback if gate never passed strictly
        (args.run / 'best.pt').write_bytes((args.run / 'last.pt').read_bytes())
        best_epoch = args.epochs
        best_metrics = {'val_v8': mv8, 'val_v7': mv7, 'val_v6': mv6, 'val_v5': mv5, 'val_v5_it': mv5_it}

    summary = {
        'status': 'completed',
        'epochs_run': args.epochs,
        'best_epoch': best_epoch,
        'best_metrics': best_metrics,
        'best_checkpoint_sha256': hashlib.sha256((args.run / 'best.pt').read_bytes()).hexdigest(),
        'seconds': time.monotonic() - start,
        'test_used_for_selection': False,
    }
    (args.run / 'training_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--data-cache', type=Path, default=root / 'data_cache')
    parser.add_argument('--run', type=Path, default=root / 'run_v8')
    parser.add_argument('--init-checkpoint', type=Path, default=Path(r'D:\glyph_vector\v7_multi\run_v7\best.pt'))
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.00025)
    parser.add_argument('--num-workers', type=int, default=2)
    main(parser.parse_args())
