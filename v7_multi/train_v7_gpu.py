"""GPU fine-tuning script for GlyphBoundaryNet-V7 (CJK + Arabic + Calligraphy + V6 retention)."""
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


def loss_fn_v7(pred, y, corner_map):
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
        g_arr = np.asarray(all_geo)
        c_arr = np.asarray(all_corner)
        i_arr = np.asarray(all_iou)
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
    torch.manual_seed(47)
    np.random.seed(47)
    random.seed(47)
    args.run.mkdir(parents=True, exist_ok=True)

    model = GlyphBoundaryNetV6().to(device)
    init_from = None
    if args.init_checkpoint and args.init_checkpoint.exists():
        bundle = torch.load(args.init_checkpoint, weights_only=True, map_location='cpu')
        model.load_state_dict(bundle['state_dict'])
        init_from = str(args.init_checkpoint)
        print(f'Warm-started weights from {init_from}', flush=True)

    train_ds = GeometricDataset256(args.data_cache, 'train')
    val_ds = GeometricDataset256(args.data_cache, 'val')
    v6_cache = Path(r'D:\glyph_vector\v6_multi\data_cache')
    val_v6_ds = GeometricDataset256(v6_cache, 'val_multi')

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
        persistent_workers=(args.num_workers > 0),
        generator=torch.Generator().manual_seed(47),
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))
    val_v6_loader = DataLoader(val_v6_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))

    base_v7 = evaluate(model, val_loader, device, cats=val_ds.cats)
    base_v6 = evaluate(model, val_v6_loader, device)
    print(f'Device: {device} ({torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"}), params={sum(p.numel() for p in model.parameters())}', flush=True)
    print('BASELINE V7 val_iou=', round(base_v7['mask_iou'], 5), 'by_cat=', {k: round(v['mask_iou'], 4) for k, v in base_v7.get('by_category', {}).items()}, 'V6_val_multi=', round(base_v6['mask_iou'], 5), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.03)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    config = {
        'architecture': dict(MODEL_CONFIG_V6, name='GlyphBoundaryNet-v7', scripts=['latin', 'vietnamese', 'cjk', 'arabic', 'calligraphy']),
        'param_count': sum(p.numel() for p in model.parameters()),
        'init_checkpoint': init_from,
        'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
        'epochs_planned': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'train_images': len(train_ds),
        'val_v7_images': len(val_ds),
        'val_v6_multi_images': len(val_v6_ds),
        'baseline': {'val_v7': base_v7, 'val_v6_multi': base_v6},
        'test_used_for_selection': False,
    }
    (args.run / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')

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
                loss = loss_fn_v7(pred.float(), y, corner_map)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(x)
            count += len(x)
        scheduler.step()

        mv = evaluate(model, val_loader, device, cats=val_ds.cats)
        mv6 = evaluate(model, val_v6_loader, device)

        # Equal weight across new V7 scripts + V6 multi retention
        by_c = mv.get('by_category', {})
        cat_ious = [v['mask_iou'] for v in by_c.values()] if by_c else [mv['mask_iou']]
        mean_cat_iou = float(np.mean(cat_ious))
        score = 0.75 * mean_cat_iou + 0.25 * mv6['mask_iou'] - 0.5 * mv['geometric_sdf_loss'] - 0.5 * mv['corner_mae']

        record = {
            'epoch': epoch,
            'lr': optimizer.param_groups[0]['lr'],
            'train_loss': total / count,
            'val_v7': mv,
            'val_v6_multi': mv6,
            'score': score,
            'seconds': time.monotonic() - t0,
            'elapsed_seconds': time.monotonic() - start,
        }
        ckpt = {
            'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            'model_config': config['architecture'],
            'epoch': epoch,
            'revision': 'v7-multilingual-cjk-arabic-calligraphy',
            'val_v7_metrics': mv,
            'val_v6_multi_metrics': mv6,
        }
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = {'val_v7': mv, 'val_v6_multi': mv6}
            torch.save(ckpt, args.run / 'best.pt')
        torch.save(ckpt, args.run / 'last.pt')
        with (args.run / 'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')

        cat_str = ' '.join(f"{k}={v['mask_iou']:.4f}" for k, v in sorted(by_c.items()))
        print(
            f"EPOCH {epoch}/{args.epochs} loss={record['train_loss']:.5f} "
            f"v7_iou={mv['mask_iou']:.5f} [{cat_str}] v6_multi={mv6['mask_iou']:.5f} "
            f"best={best_epoch} ({record['seconds']:.1f}s)",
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
    (args.run / 'training_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--data-cache', type=Path, default=root / 'data_cache')
    parser.add_argument('--run', type=Path, default=root / 'run_v7')
    parser.add_argument('--init-checkpoint', type=Path, default=Path(r'D:\glyph_vector\v6_multi\run_v6\best.pt'))
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.0004)
    parser.add_argument('--num-workers', type=int, default=2)
    main(parser.parse_args())
