"""GPU training for GlyphBoundaryNetV10 with ICCV'23 Normal + Eikonal SDF refinement and Peak-sharp Corner Field."""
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
    """Zero-copy mmap composite dataset combining V9 and V8 multi-script caches."""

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
    gx = F.conv2d(field, kx, padding=1)
    gy = F.conv2d(field, ky, padding=1)
    return gx, gy


def loss_fn_v10(sdf, clogit, y, corner_map, kernels):
    with torch.amp.autocast('cuda', enabled=False):
        sdf = sdf.float()
        clogit = clogit.float()
        y = y.float()
        corner_map = corner_map.float()
        # 1. SDF branch: Geometric Smooth-L1 + Normal Cosine (ICCV'23 Eq. 3) + Eikonal (Eq. 4)
        w_geo = 1.0 + 6.0 * torch.exp(-y.abs() * 6.0)
        l_geo = (F.smooth_l1_loss(sdf, y, reduction='none', beta=0.04) * w_geo).mean()

        pgx, pgy = _sobel_grads(sdf, kernels)
        ygx, ygy = _sobel_grads(y, kernels)
        p_norm = torch.sqrt(pgx * pgx + pgy * pgy + 1e-6)
        y_norm = torch.sqrt(ygx * ygx + ygy * ygy + 1e-6)

        # Exclude exact corner singularities (corner_map >= 0.25) from Normal/Eikonal smoothing
        smooth_band = (y.abs() < 0.35) & (y_norm > 0.02) & (p_norm > 0.01) & (corner_map < 0.25)
        if smooth_band.any():
            p_unit = F.normalize(torch.cat((pgx, pgy), dim=1), dim=1, eps=1e-4)
            y_unit = F.normalize(torch.cat((ygx, ygy), dim=1), dim=1, eps=1e-4)
            cos_sim = (p_unit * y_unit).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
            l_normal = (1.0 - cos_sim)[smooth_band].mean()
        else:
            l_normal = sdf.new_zeros(())

        eik_band = (y.abs() < 0.55) & (corner_map < 0.25)
        if eik_band.any():
            l_eikonal = (12.0 * p_norm - 1.0).abs()[eik_band].mean()
        else:
            l_eikonal = sdf.new_zeros(())

        loss_sdf = l_geo + 0.03 * l_normal + 0.015 * l_eikonal

        # 2. Corner Field branch: Continuous Gaussian BCE + ICCV'23 Peak Loss (Eq. 10) + Dice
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
        return loss_sdf + loss_cf, (float(l_geo), float(l_normal), float(l_eikonal), float(l_cf), float(l_peak))


@torch.inference_mode()
def evaluate(model, loader, device, kernels, cats=None):
    model.eval()
    all_geo, all_norm, all_iou, all_cf1, all_nms_f1 = [], [], [], [], []
    for x, yw in loader:
        x, yw = x.to(device, non_blocking=True), yw.to(device, non_blocking=True)
        y, corner_map = yw[:, 0:1], yw[:, 1:2]
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            sdf, clogit = model(x)
        sdf_f = sdf.float()
        weights = 1.0 + 6.0 * torch.exp(-y.abs() * 6.0)
        geo = (F.smooth_l1_loss(sdf_f, y, reduction='none', beta=0.04) * weights).mean(dim=(1, 2, 3))

        pgx, pgy = _sobel_grads(sdf_f, kernels)
        ygx, ygy = _sobel_grads(y, kernels)
        pn = torch.sqrt(pgx * pgx + pgy * pgy + 1e-8)
        yn = torch.sqrt(ygx * ygx + ygy * ygy + 1e-8)
        band = (y.abs() < 0.35) & (yn > 0.02) & (corner_map < 0.25)
        cos = ((pgx * ygx + pgy * ygy) / (pn * yn)).clamp(-1.0, 1.0)
        for bi in range(len(x)):
            m_b = band[bi]
            all_norm.append(float(cos[bi][m_b].mean()) if m_b.any() else 1.0)

        p, t = sdf_f > 0, y > 0
        iou = (p & t).sum((1, 2, 3)).float() / (p | t).sum((1, 2, 3)).float().clamp_min(1)

        cprob = torch.sigmoid(clogit.float())
        cp = cprob > 0.45
        ct = corner_map >= 0.42
        tp = (cp & ct).sum((1, 2, 3)).float()
        fp_fn = (cp.sum((1, 2, 3)) + ct.sum((1, 2, 3))).float().clamp_min(1.0)
        cf1 = torch.where(ct.sum((1, 2, 3)) > 0, 2.0 * tp / fp_fn, torch.where(cp.sum((1, 2, 3)) == 0, torch.ones_like(tp), torch.zeros_like(tp)))

        # 3x3 peak NMS F1 within 2px tolerance
        is_peak = (cprob == F.max_pool2d(cprob, 3, stride=1, padding=1)) & (cprob >= 0.42)
        gt_band = F.max_pool2d(ct.float(), 5, stride=1, padding=2) > 0.5
        tp_nms = (is_peak & gt_band).sum((1, 2, 3)).float()
        nms_denom = (is_peak.sum((1, 2, 3)) + ct.sum((1, 2, 3))).float().clamp_min(1.0)
        # Approximate peak F1 at exact peak count vs GT peak count
        gt_peak = (corner_map == F.max_pool2d(corner_map, 3, stride=1, padding=1)) & ct
        tp_p = (is_peak & F.max_pool2d(gt_peak.float(), 5, stride=1, padding=2).bool()).sum((1, 2, 3)).float()
        denom_p = (is_peak.sum((1, 2, 3)) + gt_peak.sum((1, 2, 3))).float().clamp_min(1.0)
        nms_f1 = torch.where(gt_peak.sum((1, 2, 3)) > 0, (2.0 * tp_p / denom_p).clamp_max(1.0), torch.where(is_peak.sum((1, 2, 3)) == 0, torch.ones_like(tp_p), torch.zeros_like(tp_p)))

        all_geo.extend(geo.cpu().tolist())
        all_iou.extend(iou.cpu().tolist())
        all_cf1.extend(cf1.cpu().tolist())
        all_nms_f1.extend(nms_f1.cpu().tolist())

    res = {
        'geometric_sdf_loss': float(np.mean(all_geo)),
        'contour_normal_cos': float(np.mean(all_norm)),
        'mask_iou': float(np.mean(all_iou)),
        'corner_head_f1': float(np.mean(all_cf1)),
        'corner_peak_nms_f1': float(np.mean(all_nms_f1)),
    }
    if cats is not None:
        by_cat = {}
        ca, ia, fa, pa = np.asarray(cats), np.asarray(all_iou), np.asarray(all_cf1), np.asarray(all_nms_f1)
        for cat in sorted(set(cats)):
            m = ca == cat
            by_cat[cat] = {'count': int(m.sum()), 'mask_iou': float(ia[m].mean()), 'corner_head_f1': float(fa[m].mean()), 'corner_peak_nms_f1': float(pa[m].mean())}
        res['by_category'] = by_cat
    return res


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(100)
    np.random.seed(100)
    random.seed(100)
    args.run.mkdir(parents=True, exist_ok=True)

    init_bundle = torch.load(args.init_checkpoint, weights_only=True, map_location='cpu')
    model = load_v10_model(init_bundle, device=device)

    # Freeze lower encoder/decoder trunk; refine up1+head (Normal+Eikonal) and corner_head (Peak Loss)
    sdf_refine_params, corner_params = [], []
    for name, p in model.named_parameters():
        if name.startswith('corner_head.'):
            p.requires_grad = True
            corner_params.append(p)
        elif name.startswith('up1.') or name.startswith('head.'):
            p.requires_grad = True
            sdf_refine_params.append(p)
        else:
            p.requires_grad = False

    print(f'V10 Dual-Head on {device} | sdf_refine={sum(p.numel() for p in sdf_refine_params)} corner={sum(p.numel() for p in corner_params)} / {sum(p.numel() for p in model.parameters())}', flush=True)

    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    kernels = (kx, ky)

    train_ds = CompositeMmapDataset([
        (args.data_cache, 'train', None, None, 1001),
        (r'D:\glyph_vector\v8_multi\data_cache', 'train', 12000, None, 1002),
    ])
    val_v9_ds = CompositeMmapDataset([(args.data_cache, 'val', None, None, 905)])
    val_v8_ds = CompositeMmapDataset([(r'D:\glyph_vector\v8_multi\data_cache', 'val', None, None, 906)])

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))
    train_loader = DataLoader(train_ds, shuffle=True, generator=torch.Generator().manual_seed(100), **kw)
    v9_loader = DataLoader(val_v9_ds, **kw)
    v8_loader = DataLoader(val_v8_ds, **kw)

    base_v9 = evaluate(model, v9_loader, device, kernels, cats=val_v9_ds.cats)
    base_v8 = evaluate(model, v8_loader, device, kernels, cats=val_v8_ds.cats)
    print(
        f"BASELINE train={len(train_ds)} | v9_iou={base_v9['mask_iou']:.5f} ncos={base_v9['contour_normal_cos']:.5f} cf1={base_v9['corner_head_f1']:.4f} nms={base_v9['corner_peak_nms_f1']:.4f} | "
        f"v8_iou={base_v8['mask_iou']:.5f} cf1={base_v8['corner_head_f1']:.4f} nms={base_v8['corner_peak_nms_f1']:.4f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW([
        {'params': sdf_refine_params, 'lr': args.sdf_lr},
        {'params': corner_params, 'lr': args.corner_lr},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.corner_lr * 0.05)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_score = -float('inf')
    best_epoch = 0
    best_metrics = {'val_v9': base_v9, 'val_v8': base_v8}
    torch.save({**init_bundle, 'model_config': MODEL_CONFIG_V10, 'epoch': 0, 'revision': 'v10-warmstart-v9'}, args.run / 'best.pt')
    start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        sums, cnt = [0.0] * 5, 0
        t0 = time.monotonic()
        for x, yw in train_loader:
            x, yw = x.to(device, non_blocking=True), yw.to(device, non_blocking=True)
            y, corner_map = yw[:, 0:1], yw[:, 1:2]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                sdf, clogit = model(x)
                loss, parts = loss_fn_v10(sdf.float(), clogit.float(), y, corner_map, kernels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(sdf_refine_params + corner_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            n = len(x)
            for idx, pv in enumerate(parts):
                sums[idx] += pv * n
            cnt += n
        scheduler.step()

        mv9 = evaluate(model, v9_loader, device, kernels, cats=val_v9_ds.cats)
        mv8 = evaluate(model, v8_loader, device, kernels, cats=val_v8_ds.cats)

        # Non-regression gate: never sacrifice SDF IoU
        gate_ok = (mv9['mask_iou'] >= base_v9['mask_iou'] - 0.0004) and (mv8['mask_iou'] >= base_v8['mask_iou'] - 0.0004)
        cf_mix = 0.50 * mv9['corner_head_f1'] + 0.50 * mv8['corner_head_f1']
        nms_mix = 0.50 * mv9['corner_peak_nms_f1'] + 0.50 * mv8['corner_peak_nms_f1']
        norm_mix = 0.50 * mv9['contour_normal_cos'] + 0.50 * mv8['contour_normal_cos']
        score = (0.55 * cf_mix + 0.45 * nms_mix + 0.25 * (norm_mix - 0.98)) if gate_ok else -999.0

        rec = {
            'epoch': epoch,
            'losses': {'geo': sums[0] / cnt, 'normal': sums[1] / cnt, 'eikonal': sums[2] / cnt, 'cf_bce': sums[3] / cnt, 'peak': sums[4] / cnt},
            'val_v9': mv9, 'val_v8': mv8, 'gate_ok': gate_ok, 'score': score, 'seconds': time.monotonic() - t0,
        }
        ckpt = {
            'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            'model_config': MODEL_CONFIG_V10,
            'epoch': epoch,
            'revision': 'v10-dualhead-normal-eikonal-peak',
            'val_v9_metrics': mv9, 'val_v8_metrics': mv8,
        }
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_metrics = {'val_v9': mv9, 'val_v8': mv8}
            torch.save(ckpt, args.run / 'best.pt')
        torch.save(ckpt, args.run / 'last.pt')
        with (args.run / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')

        print(
            f"V10_EP {epoch}/{args.epochs} geo={sums[0]/cnt:.5f} norm={sums[1]/cnt:.4f} peak={sums[4]/cnt:.4f} | "
            f"v9_iou={mv9['mask_iou']:.5f} ncos={mv9['contour_normal_cos']:.5f} cf1={mv9['corner_head_f1']:.4f} nms={mv9['corner_peak_nms_f1']:.4f} | "
            f"v8_iou={mv8['mask_iou']:.5f} cf1={mv8['corner_head_f1']:.4f} nms={mv8['corner_peak_nms_f1']:.4f} | gate={gate_ok} best={best_epoch} ({rec['seconds']:.1f}s)",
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
    print('V10_SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--data-cache', type=Path, default=Path(r'D:\glyph_vector\v9_multi\data_cache'))
    parser.add_argument('--run', type=Path, default=root / 'run_v10')
    parser.add_argument('--init-checkpoint', type=Path, default=Path(r'D:\glyph_vector\v9_multi\run_v9\best.pt'))
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--sdf-lr', type=float, default=5e-5)
    parser.add_argument('--corner-lr', type=float, default=7e-4)
    parser.add_argument('--num-workers', type=int, default=2)
    main(parser.parse_args())
