"""GPU training script for GlyphBoundaryNet-v6 (multi-glyph, multi-scale, touching letters, GroupNorm-free)."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from model_v6 import GlyphBoundaryNetV6, MODEL_CONFIG_V6


class GeometricDataset256(Dataset):
    def __init__(self, cache_dir, split):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.index = np.load(self.cache_dir / f'{split}_indices.npy')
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
    distance = (F.smooth_l1_loss(pred, y, reduction='none', beta=0.04) * weights).mean()
    corner_w = corner_map.clamp_min(0.05)
    corner_err = ((pred - y).abs() * corner_w).sum() / corner_w.sum().clamp_min(1e-6)
    return distance, corner_err


def loss_fn_v6(pred, y, corner_map):
    boundary_w = 1.0 + 6.0 * torch.exp(-y.abs() * 6.0)
    corner_boost = 1.0 + 4.0 * corner_map
    weights = boundary_w * corner_boost

    distance = (F.smooth_l1_loss(pred, y, reduction='none', beta=0.04) * weights).mean()
    error = pred - y
    band = ((y.abs() < 0.35).float() * (1.0 + 2.0 * corner_map))
    dx = (error[:, :, :, 2:] - error[:, :, :, :-2]) / 2.0
    dy = (error[:, :, 2:, :] - error[:, :, :-2, :]) / 2.0
    gradient = (dx.square() * band[:, :, :, 1:-1]).mean() + (dy.square() * band[:, :, 1:-1, :]).mean()
    lap = (
        error[:, :, 1:-1, 2:]
        + error[:, :, 1:-1, :-2]
        + error[:, :, 2:, 1:-1]
        + error[:, :, :-2, 1:-1]
        - 4.0 * error[:, :, 1:-1, 1:-1]
    )
    curvature = (lap.square() * band[:, :, 1:-1, 1:-1]).mean()

    logits = pred * 14.0
    target_mask = (y > 0).float()
    bce = F.binary_cross_entropy_with_logits(logits, target_mask, weight=weights)
    probs = torch.sigmoid(logits)
    inter = (probs * target_mask).sum(dim=(1, 2, 3))
    denom = (probs + target_mask).sum(dim=(1, 2, 3)).clamp_min(1e-6)
    soft_dice = (1.0 - 2.0 * inter / denom).mean()

    return distance + 0.5 * gradient + 0.08 * curvature + 0.004 * bce + 0.02 * soft_dice


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    geo_total = 0.0
    corner_total = 0.0
    iou_total = 0.0
    count = 0
    for x, yw in loader:
        x = x.to(device, non_blocking=True)
        yw = yw.to(device, non_blocking=True)
        y, corner_map = yw[:, 0:1], yw[:, 1:2]
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            pred = model(x)
            geo, c_err = geometric_loss_eval(pred.float(), y, corner_map)
        p = pred > 0
        t = y > 0
        geo_total += geo.item() * len(x)
        corner_total += c_err.item() * len(x)
        iou_total += ((p & t).sum((1, 2, 3)).float() / (p | t).sum((1, 2, 3)).float().clamp_min(1)).sum().item()
        count += len(x)
    return {
        'geometric_sdf_loss': geo_total / count,
        'corner_mae': corner_total / count,
        'mask_iou': iou_total / count,
    }


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(43)
    np.random.seed(43)
    random.seed(43)
    args.run.mkdir(parents=True, exist_ok=True)

    model = GlyphBoundaryNetV6().to(device)
    v5_cache = Path(r'D:\glyph_vector\v5_gpu\data_cache')

    train_ds = GeometricDataset256(args.data_cache, 'train')
    val_ds = GeometricDataset256(v5_cache, 'val')
    val_it_ds = GeometricDataset256(v5_cache, 'val_italic')
    val_multi_ds = GeometricDataset256(args.data_cache, 'val_multi')

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
        persistent_workers=(args.num_workers > 0),
        generator=torch.Generator().manual_seed(43),
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))
    val_it_loader = DataLoader(val_it_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))
    val_m_loader = DataLoader(val_multi_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))

    base_val = evaluate(model, val_loader, device)
    base_it = evaluate(model, val_it_loader, device)
    base_m = evaluate(model, val_m_loader, device)
    print(f'Device: {device} ({torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"}), params={sum(p.numel() for p in model.parameters())}', flush=True)
    print('BASELINE val_iou=', round(base_val['mask_iou'], 5), 'it_iou=', round(base_it['mask_iou'], 5), 'multi_iou=', round(base_m['mask_iou'], 5), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.02)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    config = {
        'architecture': MODEL_CONFIG_V6,
        'param_count': sum(p.numel() for p in model.parameters()),
        'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
        'epochs_planned': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'train_images': len(train_ds),
        'val_images': len(val_ds),
        'val_italic_images': len(val_it_ds),
        'val_multi_images': len(val_multi_ds),
        'baseline': {'val': base_val, 'val_italic': base_it, 'val_multi': base_m},
        'test_used_for_selection': False,
    }
    (args.run / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')

    best_score = -float('inf')
    best_epoch = None
    best_metrics = None
    start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        count = 0
        t0 = time.monotonic()
        for x, yw in train_loader:
            x = x.to(device, non_blocking=True)
            yw = yw.to(device, non_blocking=True)
            y, corner_map = yw[:, 0:1], yw[:, 1:2]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                pred = model(x)
                loss = loss_fn_v6(pred.float(), y, corner_map)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(x)
            count += len(x)
        scheduler.step()

        mv = evaluate(model, val_loader, device)
        mi = evaluate(model, val_it_loader, device)
        mm = evaluate(model, val_m_loader, device)

        comp_iou = 0.25 * mv['mask_iou'] + 0.25 * mi['mask_iou'] + 0.50 * mm['mask_iou']
        comp_geo = 0.25 * mv['geometric_sdf_loss'] + 0.25 * mi['geometric_sdf_loss'] + 0.50 * mm['geometric_sdf_loss']
        comp_corner = 0.25 * mv['corner_mae'] + 0.25 * mi['corner_mae'] + 0.50 * mm['corner_mae']
        score = comp_iou - 0.5 * comp_geo - 0.5 * comp_corner

        record = {
            'epoch': epoch,
            'lr': optimizer.param_groups[0]['lr'],
            'train_loss': total / count,
            'val': mv,
            'val_italic': mi,
            'val_multi': mm,
            'score': score,
            'seconds': time.monotonic() - t0,
            'elapsed_seconds': time.monotonic() - start,
        }
        ckpt = {
            'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            'model_config': MODEL_CONFIG_V6,
            'epoch': epoch,
            'revision': 'v6-multiglyph-fcn-gpu',
            'val_metrics': mv,
            'val_italic_metrics': mi,
            'val_multi_metrics': mm,
        }
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = {'val': mv, 'val_italic': mi, 'val_multi': mm}
            torch.save(ckpt, args.run / 'best.pt')
        torch.save(ckpt, args.run / 'last.pt')
        with (args.run / 'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')

        print(
            f"EPOCH {epoch}/{args.epochs} loss={record['train_loss']:.5f} "
            f"val_iou={mv['mask_iou']:.5f} it_iou={mi['mask_iou']:.5f} multi_iou={mm['mask_iou']:.5f} "
            f"multi_corner={mm['corner_mae']:.5f} best={best_epoch} ({record['seconds']:.1f}s)",
            flush=True,
        )

    summary = {
        'status': 'completed',
        'epochs_run': args.epochs,
        'best_epoch': best_epoch,
        'best_metrics': best_metrics,
        'best_checkpoint_sha256': hashlib.sha256((args.run / 'best.pt').read_bytes()).hexdigest(),
        'seconds': time.monotonic() - start,
        'test_used_for_selection': False,
    }
    (args.run / 'training_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--data-cache', type=Path, default=root / 'data_cache')
    parser.add_argument('--run', type=Path, default=root / 'run_v6')
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--num-workers', type=int, default=2)
    main(parser.parse_args())
