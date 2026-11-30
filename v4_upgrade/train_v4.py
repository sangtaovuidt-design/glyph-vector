"""Train GlyphBoundaryNet-v4 with combined geometric SDF, boundary gradient/curvature, BCE, and soft-Dice loss."""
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

from model import GlyphBoundaryNetV4, MODEL_CONFIG_V4


class GeometricDataset(Dataset):
    def __init__(self, cache, targets, split):
        self.x = np.load(cache / f'{split}_x.npy', mmap_mode='r')
        self.y = np.load(targets / f'{split}_y.npy', mmap_mode='r')
        self.index = np.load(cache / f'{split}_indices.npy')

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return (
            torch.from_numpy(self.x[i].astype('float32')),
            torch.from_numpy(self.y[self.index[i]].astype('float32')),
        )


def geometric_loss_v3(pred, target):
    """Exact validation geometric loss from v3 for apples-to-apples comparison."""
    weights = 1.0 + 5.0 * torch.exp(-target.abs() * 6.0)
    distance = (F.smooth_l1_loss(pred, target, reduction='none', beta=0.05) * weights).mean()
    error = pred - target
    band = (target.abs() < 0.375).float()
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
    return distance + 0.5 * gradient + 0.1 * curvature


def loss_fn_v4(pred, target):
    """Multi-objective SDF + boundary gradient/curvature + zero-crossing BCE + soft-Dice loss."""
    weights = 1.0 + 6.0 * torch.exp(-target.abs() * 6.0)
    distance = (F.smooth_l1_loss(pred, target, reduction='none', beta=0.04) * weights).mean()
    error = pred - target
    band = (target.abs() < 0.375).float()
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

    logits = pred * 12.0
    target_mask = (target > 0).float()
    bce = F.binary_cross_entropy_with_logits(logits, target_mask, weight=weights)
    probs = torch.sigmoid(logits)
    inter = (probs * target_mask).sum(dim=(1, 2, 3))
    denom = (probs + target_mask).sum(dim=(1, 2, 3)).clamp_min(1e-6)
    soft_dice = (1.0 - 2.0 * inter / denom).mean()

    return distance + 0.4 * gradient + 0.08 * curvature + 0.005 * bce + 0.02 * soft_dice


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    geo_loss = 0.0
    v4_loss = 0.0
    iou = 0.0
    count = 0
    for x, y in loader:
        prediction = model(x)
        p = prediction > 0
        t = y > 0
        geo_loss += geometric_loss_v3(prediction, y).item() * len(x)
        v4_loss += loss_fn_v4(prediction, y).item() * len(x)
        iou += ((p & t).sum((1, 2, 3)).float() / (p | t).sum((1, 2, 3)).float().clamp_min(1)).sum().item()
        count += len(x)
    return {
        'geometric_loss': geo_loss / count,
        'v4_loss': v4_loss / count,
        'mask_iou': iou / count,
    }


def main(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(43)
    np.random.seed(43)
    random.seed(43)
    args.run.mkdir(parents=True, exist_ok=True)

    model = GlyphBoundaryNetV4()
    train_loader = DataLoader(
        GeometricDataset(args.cache, args.targets, 'train'),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(43),
    )
    val_loader = DataLoader(GeometricDataset(args.cache, args.targets, 'val'), batch_size=args.batch_size)

    baseline = evaluate(model, val_loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.02)

    config = {
        'architecture': MODEL_CONFIG_V4,
        'param_count': sum(p.numel() for p in model.parameters()),
        'revision': 'v4-multiscale-unet',
        'epochs_planned': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'threads': args.threads,
        'seed': 43,
        'loss': 'Weighted geometric SDF Smooth L1 + boundary gradient/curvature + zero-crossing BCE + soft-Dice',
        'selection': 'Highest composite score: val_mask_iou - 0.5 * val_geometric_loss (balancing IoU and subpixel SDF accuracy)',
        'baseline_identity_validation': baseline,
        'source_training_images': len(train_loader.dataset),
        'source_validation_images': len(val_loader.dataset),
        'test_used_for_selection': False,
        'cache_path': str(args.cache),
        'target_path': str(args.targets),
    }
    (args.run / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
    print('BASELINE ' + json.dumps(baseline), flush=True)

    best_score = -float('inf')
    best_epoch = None
    best_metrics = None
    start = time.monotonic()
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        count = 0
        t0 = time.monotonic()
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = loss_fn_v4(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(x)
            count += len(x)
        scheduler.step()

        metrics = evaluate(model, val_loader)
        score = metrics['mask_iou'] - 0.5 * metrics['geometric_loss']
        record = {
            'epoch': epoch,
            'lr': optimizer.param_groups[0]['lr'],
            'train_v4_loss': total / count,
            'val_geometric_loss': metrics['geometric_loss'],
            'val_v4_loss': metrics['v4_loss'],
            'val_mask_iou': metrics['mask_iou'],
            'val_score': score,
            'seconds': time.monotonic() - t0,
            'elapsed_seconds': time.monotonic() - start,
        }
        history.append(record)
        checkpoint = {
            'state_dict': model.state_dict(),
            'model_config': MODEL_CONFIG_V4,
            'epoch': epoch,
            'revision': 'v4-multiscale-unet',
            'val_metrics': metrics,
        }
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = metrics
            torch.save(checkpoint, args.run / 'best.pt')
        torch.save(checkpoint, args.run / 'last.pt')
        with (args.run / 'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        print(
            f"EPOCH {epoch}/{args.epochs} train={record['train_v4_loss']:.5f} "
            f"val_geo={metrics['geometric_loss']:.6f} val_iou={metrics['mask_iou']:.6f} "
            f"best={best_epoch} ({record['seconds']:.1f}s)",
            flush=True,
        )

    summary = {
        'status': 'completed',
        'epochs_run': len(history),
        'best_epoch': best_epoch,
        'best_val_metrics': best_metrics,
        'best_checkpoint_sha256': hashlib.sha256((args.run / 'best.pt').read_bytes()).hexdigest(),
        'seconds': time.monotonic() - start,
        'test_used_for_selection': False,
    }
    (args.run / 'training_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--cache', type=Path, default=Path(r'D:\glyph_vector\data_cache\cache'))
    parser.add_argument('--targets', type=Path, default=Path(r'D:\glyph_vector\data_cache\targets'))
    parser.add_argument('--run', type=Path, default=root / 'run_v4')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--threads', type=int, default=8)
    main(parser.parse_args())
