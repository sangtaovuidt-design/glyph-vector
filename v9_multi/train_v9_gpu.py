"""GPU training for GlyphBoundaryNetV9 Dual-Head ([SDF, CornerProb]) using zero-duplication mmap replay."""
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

from model_v9 import GlyphBoundaryNetV9, MODEL_CONFIG_V9, load_v9_model


class CompositeMmapDataset(Dataset):
    """Combines V9 hard-sample cache with direct mmap slices from V5/V6/V7/V8 caches (zero disk duplication)."""

    def __init__(self, sources):
        """sources: list of (cache_dir, split, max_samples_or_None, cat_override_or_None, seed)"""
        self.sources = []
        self.map = []  # (source_idx, local_idx)
        self.cats = []
        for s_idx, (cdir, split, max_n, cat_ov, seed) in enumerate(sources):
            cdir = Path(cdir)
            idx_arr = np.load(cdir / f'{split}_indices.npy')
            cats_file = cdir / f'{split}_cats.json'
            src_cats = json.loads(cats_file.read_text(encoding='utf-8')) if cats_file.exists() else [cat_ov or split] * len(idx_arr)
            n_tot = len(idx_arr)
            if max_n is not None and max_n < n_tot:
                rng = np.random.default_rng(seed)
                chosen = np.sort(rng.choice(n_tot, size=max_n, replace=False))
            else:
                chosen = np.arange(n_tot)
            self.sources.append({
                'dir': cdir,
                'split': split,
                'idx': idx_arr,
                'x': None,
                'yw': None,
            })
            for li in chosen:
                self.map.append((s_idx, int(li)))
                self.cats.append(cat_ov or src_cats[int(li)])

    def _ensure_open(self, s_idx):
        s = self.sources[s_idx]
        if s['x'] is None:
            s['x'] = np.load(s['dir'] / f"{s['split']}_x.npy", mmap_mode='r')
            s['yw'] = np.load(s['dir'] / f"{s['split']}_yw.npy", mmap_mode='r')
        return s

    def __len__(self):
        return len(self.map)

    def __getitem__(self, i):
        s_idx, li = self.map[i]
        s = self._ensure_open(s_idx)
        return (
            torch.from_numpy(s['x'][li].astype('float32')),
            torch.from_numpy(s['yw'][s['idx'][li]].astype('float32')),
        )


def loss_fn_v9_corner_only(corner_logit, y, corner_map):
    # Focused supervision: sharp peaks (corner_map >= 0.42) vs smooth curves/micro-fillets (< 0.15)
    c_target = (corner_map >= 0.42).float()
    near_band = (y.abs() < 0.40).float()
    pos_w = torch.where(c_target > 0.5, torch.full_like(c_target, 4.0), torch.ones_like(c_target))
    c_bce = F.binary_cross_entropy_with_logits(corner_logit, c_target, weight=near_band * pos_w + 0.04)
    c_prob = torch.sigmoid(corner_logit) * near_band
    c_inter = (c_prob * c_target).sum(dim=(1, 2, 3))
    c_denom = (c_prob + c_target).sum(dim=(1, 2, 3)).clamp_min(1.0)
    c_dice = (1.0 - (2.0 * c_inter + 1e-4) / (c_denom + 1e-4)).mean()
    return c_bce + 0.35 * c_dice


@torch.inference_mode()
def evaluate(model, loader, device, cats=None):
    model.eval()
    all_geo, all_corner, all_iou, all_c_f1 = [], [], [], []
    for x, yw in loader:
        x = x.to(device, non_blocking=True)
        yw = yw.to(device, non_blocking=True)
        y, corner_map = yw[:, 0:1], yw[:, 1:2]
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            sdf, clogit = model(x)
        sdf_f = sdf.float()
        weights = 1.0 + 6.0 * torch.exp(-y.abs() * 6.0)
        geo = (F.smooth_l1_loss(sdf_f, y, reduction='none', beta=0.04) * weights).mean(dim=(1, 2, 3))
        cw = corner_map.clamp_min(0.05)
        c_err = ((sdf_f - y).abs() * cw).sum(dim=(1, 2, 3)) / cw.sum(dim=(1, 2, 3)).clamp_min(1e-6)
        p, t = sdf_f > 0, y > 0
        iou = (p & t).sum((1, 2, 3)).float() / (p | t).sum((1, 2, 3)).float().clamp_min(1)

        cp = torch.sigmoid(clogit.float()) > 0.45
        ct = corner_map >= 0.42
        tp = (cp & ct).sum((1, 2, 3)).float()
        fp_fn = (cp.sum((1, 2, 3)) + ct.sum((1, 2, 3))).float().clamp_min(1.0)
        cf1 = torch.where(ct.sum((1, 2, 3)) > 0, 2.0 * tp / fp_fn, torch.where(cp.sum((1, 2, 3)) == 0, torch.ones_like(tp), torch.zeros_like(tp)))

        all_geo.extend(geo.cpu().tolist())
        all_corner.extend(c_err.cpu().tolist())
        all_iou.extend(iou.cpu().tolist())
        all_c_f1.extend(cf1.cpu().tolist())

    res = {
        'geometric_sdf_loss': float(np.mean(all_geo)),
        'corner_mae': float(np.mean(all_corner)),
        'mask_iou': float(np.mean(all_iou)),
        'corner_head_f1': float(np.mean(all_c_f1)),
    }
    if cats is not None:
        by_cat = {}
        ca, ia, fa = np.asarray(cats), np.asarray(all_iou), np.asarray(all_c_f1)
        for cat in sorted(set(cats)):
            m = ca == cat
            by_cat[cat] = {'count': int(m.sum()), 'mask_iou': float(ia[m].mean()), 'corner_head_f1': float(fa[m].mean())}
        res['by_category'] = by_cat
    return res


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(49)
    np.random.seed(49)
    random.seed(49)
    args.run.mkdir(parents=True, exist_ok=True)

    init_bundle = torch.load(args.init_checkpoint, weights_only=True, map_location='cpu')
    model = load_v9_model(init_bundle, device=device)
    # Lock proven V8 SDF weights (zero regression guaranteed!) and train dedicated corner_head cleanly
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith('corner_head.')
    print(f'Warm-started V9 Dual-Head (frozen SDF from V8, trainable corner_head) | trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)} / {sum(p.numel() for p in model.parameters())}', flush=True)

    train_ds = CompositeMmapDataset([
        (args.data_cache, 'train', None, None, 900),
        (r'D:\glyph_vector\v8_multi\data_cache', 'train', 4500, None, 901),
        (r'D:\glyph_vector\v7_multi\data_cache', 'train', 3000, None, 902),
    ])
    val_v9_ds = CompositeMmapDataset([(args.data_cache, 'val', None, None, 905)])
    val_v8_ds = CompositeMmapDataset([(r'D:\glyph_vector\v8_multi\data_cache', 'val', None, None, 906)])

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))
    train_loader = DataLoader(train_ds, shuffle=True, generator=torch.Generator().manual_seed(49), **kw)
    v9_loader = DataLoader(val_v9_ds, **kw)
    v8_loader = DataLoader(val_v8_ds, **kw)

    base_v9 = evaluate(model, v9_loader, device, cats=val_v9_ds.cats)
    base_v8 = evaluate(model, v8_loader, device, cats=val_v8_ds.cats)
    print(f"BASELINE train_imgs={len(train_ds)} | v9_iou={base_v9['mask_iou']:.5f} cf1={base_v9['corner_head_f1']:.4f} | v8_iou={base_v8['mask_iou']:.5f} cf1={base_v8['corner_head_f1']:.4f}", flush=True)

    corner_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(corner_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_score, best_epoch, best_metrics = -float('inf'), None, None
    start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, cnt = 0.0, 0
        t0 = time.monotonic()
        for x, yw in train_loader:
            x, yw = x.to(device, non_blocking=True), yw.to(device, non_blocking=True)
            y, corner_map = yw[:, 0:1], yw[:, 1:2]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                _, clogit = model(x)
                loss = loss_fn_v9_corner_only(clogit.float(), y, corner_map)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(corner_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            n = len(x)
            tot += loss.item() * n
            cnt += n
        scheduler.step()

        mv9 = evaluate(model, v9_loader, device, cats=val_v9_ds.cats)
        mv8 = evaluate(model, v8_loader, device, cats=val_v8_ds.cats)
        score = 0.55 * mv9['corner_head_f1'] + 0.45 * mv8['corner_head_f1']
        rec = {
            'epoch': epoch, 'corner_loss': tot / cnt,
            'val_v9': mv9, 'val_v8': mv8, 'score': score, 'seconds': time.monotonic() - t0,
        }
        ckpt = {
            'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            'model_config': MODEL_CONFIG_V9,
            'epoch': epoch,
            'revision': 'v9-dualhead-frozen-v8-sdf-trained-cornerhead',
            'val_v9_metrics': mv9, 'val_v8_metrics': mv8,
        }
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_metrics = {'val_v9': mv9, 'val_v8': mv8}
            torch.save(ckpt, args.run / 'best.pt')
        torch.save(ckpt, args.run / 'last.pt')
        with (args.run / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')

        c9 = mv9['by_category']
        print(
            f"EPOCH {epoch}/{args.epochs} c_loss={rec['corner_loss']:.4f} "
            f"v9_cf1={mv9['corner_head_f1']:.4f} (fillet={c9.get('v9_micro_fillet',{}).get('corner_head_f1',0):.4f} sharp={c9.get('v9_sharp_contrast',{}).get('corner_head_f1',0):.4f}) "
            f"v8_cf1={mv8['corner_head_f1']:.4f} best={best_epoch} ({rec['seconds']:.1f}s)",
            flush=True,
        )

    summary = {
        'status': 'completed', 'epochs_run': args.epochs, 'best_epoch': best_epoch,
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
    parser.add_argument('--run', type=Path, default=root / 'run_v9')
    parser.add_argument('--init-checkpoint', type=Path, default=Path(r'D:\glyph_vector\v8_multi\run_v8\best.pt'))
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.00025)
    parser.add_argument('--num-workers', type=int, default=2)
    main(parser.parse_args())
