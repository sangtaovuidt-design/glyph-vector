"""GPU Continual Learning for V11 (Blur/JPEG/Thin-Stroke) warm-started from V10 with L2-SP + Experience Replay + Non-Regression Gate."""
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

from model_v10 import MODEL_CONFIG_V10, load_v10_model


class CompositeMmapDataset(Dataset):
    """Zero-copy mmap composite dataset mixing V11 blur/JPEG cache with V9/V8/V5 replay."""

    def __init__(self, sources):
        self.sources = []
        self.map = []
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
            self.sources.append({'dir': cdir, 'split': split, 'idx': idx_arr, 'x': None, 'yw': None})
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


def _sobel_grads(field, kernels):
    kx, ky = kernels
    return F.conv2d(field, kx, padding=1), F.conv2d(field, ky, padding=1)


def loss_fn_v11(sdf, clogit, y, corner_map, kernels, anchor_pairs, l2sp_alpha=0.25):
    with torch.amp.autocast('cuda', enabled=False):
        sdf = sdf.float()
        clogit = clogit.float()
        y = y.float()
        corner_map = corner_map.float()

        # Thin-stroke & narrow-gap focal zone: |y| small AND local 5x5 peak |y| <= 0.26 (~3px max half-width)
        local_abs_peak = F.max_pool2d(y.abs(), kernel_size=5, stride=1, padding=2)
        thin_gap_zone = ((y.abs() < 0.22) & (local_abs_peak <= 0.26)).float()

        w_geo = (1.0 + 6.0 * torch.exp(-y.abs() * 6.0)) * (1.0 + 1.2 * thin_gap_zone)
        l_geo = (F.smooth_l1_loss(sdf, y, reduction='none', beta=0.04) * w_geo).mean()

        pgx, pgy = _sobel_grads(sdf, kernels)
        ygx, ygy = _sobel_grads(y, kernels)
        p_norm = torch.sqrt(pgx * pgx + pgy * pgy + 1e-6)
        y_norm = torch.sqrt(ygx * ygx + ygy * ygy + 1e-6)

        smooth_band = (y.abs() < 0.35) & (y_norm > 0.02) & (p_norm > 0.01) & (corner_map < 0.25)
        if smooth_band.any():
            p_unit = F.normalize(torch.cat((pgx, pgy), dim=1), dim=1, eps=1e-4)
            y_unit = F.normalize(torch.cat((ygx, ygy), dim=1), dim=1, eps=1e-4)
            cos_sim = (p_unit * y_unit).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
            l_normal = (1.0 - cos_sim)[smooth_band].mean()
        else:
            l_normal = sdf.new_zeros(())

        eik_band = (y.abs() < 0.55) & (corner_map < 0.25)
        l_eikonal = (12.0 * p_norm - 1.0).abs()[eik_band].mean() if eik_band.any() else sdf.new_zeros(())
        loss_sdf = l_geo + 0.03 * l_normal + 0.015 * l_eikonal

        c_bar = corner_map.clamp(0.0, 1.0)
        near_band = (y.abs() < 0.40).float()
        pos_w = torch.where(c_bar >= 0.38, torch.full_like(c_bar, 5.0), torch.ones_like(c_bar))
        raw_bce = F.binary_cross_entropy_with_logits(clogit, c_bar, reduction='none')
        l_cf = (raw_bce * (near_band * pos_w + 0.04)).mean()
        l_peak = ((c_bar * c_bar) * raw_bce * (near_band + 0.04)).mean()

        c_prob = torch.sigmoid(clogit) * near_band
        c_tgt_bin = (corner_map >= 0.42).float()
        inter = (c_prob * c_tgt_bin).sum(dim=(1, 2, 3))
        denom = (c_prob + c_tgt_bin).sum(dim=(1, 2, 3)).clamp_min(1.0)
        l_dice = (1.0 - (2.0 * inter + 1e-4) / (denom + 1e-4)).mean()
        loss_cf = l_cf + 3.5 * l_peak + 0.25 * l_dice

        # L2-SP Anchor Regularization to preserve V10 representations
        l_anchor = sdf.new_zeros(())
        if l2sp_alpha > 0.0 and anchor_pairs:
            sq_sum, n_elem = sdf.new_zeros(()), 0
            for p, p0 in anchor_pairs:
                sq_sum = sq_sum + (p - p0).square().sum()
                n_elem += p.numel()
            l_anchor = l2sp_alpha * (sq_sum / max(1, n_elem))

        total = loss_sdf + loss_cf + l_anchor
        return total, (float(l_geo), float(l_normal), float(l_peak), float(l_anchor))


@torch.inference_mode()
def evaluate(model, loader, device, kernels, cats=None):
    model.eval()
    all_geo, all_norm, all_iou, all_thin_iou, all_cf1, all_nms_f1 = [], [], [], [], [], []
    for x, yw in loader:
        x = x.to(device, non_blocking=True)
        yw = yw.to(device, non_blocking=True)
        y, corner_map = yw[:, 0:1], yw[:, 1:2]
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            sdf, clogit = model(x)
        sdf_f = sdf.float()
        weights = 1.0 + 6.0 * torch.exp(-y.abs() * 6.0)
        geo = (F.smooth_l1_loss(sdf_f, y, reduction='none', beta=0.04) * weights).mean(dim=(1, 2, 3))

        pgx, pgy = _sobel_grads(sdf_f, kernels)
        ygx, ygy = _sobel_grads(y, kernels)
        band = (y.abs() < 0.28) & (corner_map < 0.25)
        pu = F.normalize(torch.cat((pgx, pgy), dim=1), dim=1, eps=1e-4)
        yu = F.normalize(torch.cat((ygx, ygy), dim=1), dim=1, eps=1e-4)
        cos_map = (pu * yu).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
        b_cnt = band.sum(dim=(1, 2, 3)).clamp_min(1)
        ncos = (cos_map * band.float()).sum(dim=(1, 2, 3)) / b_cnt

        p, t = sdf_f > 0, y > 0
        iou = (p & t).sum((1, 2, 3)).float() / (p | t).sum((1, 2, 3)).float().clamp_min(1)

        local_abs_peak = F.max_pool2d(y.abs(), kernel_size=5, stride=1, padding=2)
        thin_zone = (y.abs() < 0.22) & (local_abs_peak <= 0.26)
        tp_thin = ((p & t) & thin_zone).sum((1, 2, 3)).float()
        un_thin = ((p | t) & thin_zone).sum((1, 2, 3)).float()
        thin_iou = torch.where(un_thin > 0, tp_thin / un_thin.clamp_min(1.0), iou)

        prob = torch.sigmoid(clogit.float())
        cp = prob > 0.45
        ct = corner_map >= 0.42
        tp = (cp & ct).sum((1, 2, 3)).float()
        fp_fn = (cp.sum((1, 2, 3)) + ct.sum((1, 2, 3))).float().clamp_min(1.0)
        cf1 = torch.where(ct.sum((1, 2, 3)) > 0, 2.0 * tp / fp_fn, torch.ones_like(tp))

        is_peak = (prob >= F.max_pool2d(prob, 3, stride=1, padding=1) - 1e-6) & (prob >= 0.42)
        gt_peak = (corner_map >= F.max_pool2d(corner_map, 3, stride=1, padding=1) - 1e-6) & ct
        gt_band = F.max_pool2d(gt_peak.float(), 5, stride=1, padding=2) > 0.5
        tp_n = (is_peak & gt_band).sum((1, 2, 3)).float()
        den_n = (is_peak.sum((1, 2, 3)) + gt_peak.sum((1, 2, 3))).float().clamp_min(1.0)
        nms_f1 = torch.where(
            gt_peak.sum((1, 2, 3)) > 0,
            (2.0 * tp_n / den_n).clamp_max(1.0),
            torch.where(is_peak.sum((1, 2, 3)) == 0, torch.ones_like(tp_n), torch.zeros_like(tp_n)),
        )

        all_geo.extend(geo.cpu().tolist())
        all_norm.extend(ncos.cpu().tolist())
        all_iou.extend(iou.cpu().tolist())
        all_thin_iou.extend(thin_iou.cpu().tolist())
        all_cf1.extend(cf1.cpu().tolist())
        all_nms_f1.extend(nms_f1.cpu().tolist())

    res = {
        'geometric_sdf_loss': float(np.mean(all_geo)),
        'contour_normal_cos': float(np.mean(all_norm)),
        'mask_iou': float(np.mean(all_iou)),
        'thin_gap_iou': float(np.mean(all_thin_iou)),
        'corner_head_f1': float(np.mean(all_cf1)),
        'corner_peak_nms_f1': float(np.mean(all_nms_f1)),
    }
    if cats is not None:
        by_cat = {}
        ca, ia, ta = np.asarray(cats), np.asarray(all_iou), np.asarray(all_thin_iou)
        for cat in sorted(set(cats)):
            m = ca == cat
            by_cat[cat] = {'count': int(m.sum()), 'mask_iou': float(ia[m].mean()), 'thin_gap_iou': float(ta[m].mean())}
        res['by_category'] = by_cat
    return res


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(111)
    np.random.seed(111)
    random.seed(111)
    args.run.mkdir(parents=True, exist_ok=True)

    init_bundle = torch.load(args.init_checkpoint, weights_only=True, map_location='cpu')
    model = load_v10_model(init_bundle, device=device)

    # Whole-network Continual Learning with L2-SP anchoring to V10 weights (aligned encoder+decoder)
    trunk_adapt_params, sdf_params, corner_params = [], [], []
    anchor_pairs = []
    for name, p in model.named_parameters():
        p.requires_grad = True
        if name.startswith('corner_head.'):
            corner_params.append(p)
        elif name.startswith('up1.') or name.startswith('head.'):
            sdf_params.append(p)
            anchor_pairs.append((p, p.detach().clone()))
        else:
            trunk_adapt_params.append(p)
            anchor_pairs.append((p, p.detach().clone()))

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f'V11 Continual Blur/JPEG on {device} | trainable={n_train}/{n_tot} | L2-SP anchored={len(anchor_pairs)}', flush=True)

    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    kernels = (kx, ky)

    train_ds = CompositeMmapDataset([
        (args.data_cache, 'train', None, None, 1101),
        (r'D:\glyph_vector\v9_multi\data_cache', 'train', 7000, None, 1102),
        (r'D:\glyph_vector\v8_multi\data_cache', 'train', 6000, None, 1103),
    ])
    val_v11_ds = CompositeMmapDataset([(args.data_cache, 'val', None, None, 1110)])
    val_v9_ds = CompositeMmapDataset([(r'D:\glyph_vector\v9_multi\data_cache', 'val', None, None, 1111)])
    val_v8_ds = CompositeMmapDataset([(r'D:\glyph_vector\v8_multi\data_cache', 'val', None, None, 1112)])

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))
    train_loader = DataLoader(train_ds, shuffle=True, generator=torch.Generator().manual_seed(111), **kw)
    v11_loader = DataLoader(val_v11_ds, **kw)
    v9_loader = DataLoader(val_v9_ds, **kw)
    v8_loader = DataLoader(val_v8_ds, **kw)

    base_v11 = evaluate(model, v11_loader, device, kernels, cats=val_v11_ds.cats)
    base_v9 = evaluate(model, v9_loader, device, kernels, cats=val_v9_ds.cats)
    base_v8 = evaluate(model, v8_loader, device, kernels, cats=val_v8_ds.cats)
    print(
        f"BASELINE train={len(train_ds)} | v11_iou={base_v11['mask_iou']:.5f} thin={base_v11['thin_gap_iou']:.5f} | "
        f"v9_iou={base_v9['mask_iou']:.5f} nms={base_v9['corner_peak_nms_f1']:.4f} | v8_iou={base_v8['mask_iou']:.5f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW([
        {'params': trunk_adapt_params, 'lr': args.trunk_lr},
        {'params': sdf_params, 'lr': args.sdf_lr},
        {'params': corner_params, 'lr': args.corner_lr},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.trunk_lr * 0.1)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_score = -900.0
    best_epoch = 0
    best_metrics = {'val_v11': base_v11, 'val_v9': base_v9, 'val_v8': base_v8}
    torch.save({**init_bundle, 'model_config': MODEL_CONFIG_V10, 'epoch': 0, 'revision': 'v11-warmstart-v10'}, args.run / 'best.pt')
    start = time.monotonic()

    trainable_all = trunk_adapt_params + sdf_params + corner_params
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums, cnt = [0.0] * 4, 0
        t0 = time.monotonic()
        for x, yw in train_loader:
            x, yw = x.to(device, non_blocking=True), yw.to(device, non_blocking=True)
            y, corner_map = yw[:, 0:1], yw[:, 1:2]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                sdf, clogit = model(x)
                loss, parts = loss_fn_v11(sdf.float(), clogit.float(), y, corner_map, kernels, anchor_pairs, l2sp_alpha=args.l2sp)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_all, 1.0)
            scaler.step(optimizer)
            scaler.update()
            n = len(x)
            for idx, pv in enumerate(parts):
                sums[idx] += pv * n
            cnt += n
        scheduler.step()

        mv11 = evaluate(model, v11_loader, device, kernels, cats=val_v11_ds.cats)
        mv9 = evaluate(model, v9_loader, device, kernels, cats=val_v9_ds.cats)
        mv8 = evaluate(model, v8_loader, device, kernels, cats=val_v8_ds.cats)

        gate_ok = (
            (mv9['mask_iou'] >= base_v9['mask_iou'] - 0.0012)
            and (mv8['mask_iou'] >= base_v8['mask_iou'] - 0.0012)
            and (mv9['corner_peak_nms_f1'] >= base_v9['corner_peak_nms_f1'] - 0.015)
        )
        score = (
            0.45 * mv11['mask_iou']
            + 0.35 * mv11['thin_gap_iou']
            + 0.10 * mv11['contour_normal_cos']
            + 0.10 * mv11['corner_peak_nms_f1']
        ) if gate_ok else -999.0

        rec = {
            'epoch': epoch,
            'losses': {'geo': sums[0] / cnt, 'normal': sums[1] / cnt, 'peak': sums[2] / cnt, 'l2sp': sums[3] / cnt},
            'val_v11': mv11, 'val_v9': mv9, 'val_v8': mv8, 'gate_ok': gate_ok, 'score': score, 'seconds': time.monotonic() - t0,
        }
        ckpt = {
            'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            'model_config': MODEL_CONFIG_V10,
            'epoch': epoch,
            'revision': 'v11-blur-jpeg-continual',
            'val_v11_metrics': mv11, 'val_v9_metrics': mv9, 'val_v8_metrics': mv8,
        }
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_metrics = {'val_v11': mv11, 'val_v9': mv9, 'val_v8': mv8}
            torch.save(ckpt, args.run / 'best.pt')
        torch.save(ckpt, args.run / 'last.pt')
        with (args.run / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')

        print(
            f"V11_EP {epoch}/{args.epochs} geo={sums[0]/cnt:.5f} l2sp={sums[3]/cnt:.5f} | "
            f"v11_iou={mv11['mask_iou']:.5f} thin={mv11['thin_gap_iou']:.5f} nms={mv11['corner_peak_nms_f1']:.4f} | "
            f"v9_iou={mv9['mask_iou']:.5f} nms={mv9['corner_peak_nms_f1']:.4f} v8_iou={mv8['mask_iou']:.5f} | "
            f"gate={gate_ok} best={best_epoch} ({rec['seconds']:.1f}s)",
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
    print('V11_TRAIN_SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--data-cache', type=Path, default=root / 'data_cache')
    parser.add_argument('--run', type=Path, default=root / 'run_v11_blur')
    parser.add_argument('--init-checkpoint', type=Path, default=Path(r'D:\glyph_vector\v10_multi\run_v10\best.pt'))
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--trunk-lr', type=float, default=1.2e-5)
    parser.add_argument('--sdf-lr', type=float, default=3.5e-5)
    parser.add_argument('--corner-lr', type=float, default=1.8e-4)
    parser.add_argument('--l2sp', type=float, default=250.0)
    parser.add_argument('--num-workers', type=int, default=4)
    main(parser.parse_args())
