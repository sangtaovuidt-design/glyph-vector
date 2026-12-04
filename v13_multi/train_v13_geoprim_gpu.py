"""GPU Continual Learning V13-GeoPrim: pure geometric primitives (H/V/multi-angle slanted strokes, rects/trapezoids, circles/ellipses/arcs, polygons/arrows, compound icons) in both positive & reverse-knockout, with continual replay across NegFonts/Knockout/Embassy/V12."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

V12_DIR = str(Path(__file__).resolve().parent.parent / 'v12_multi')
if V12_DIR not in sys.path:
    sys.path.insert(0, V12_DIR)

from model_v10 import MODEL_CONFIG_V10, load_v10_model  # noqa: E402
from train_v12_gpu import CompositeMmapDataset, evaluate, loss_fn_v12  # noqa: E402


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(139)
    np.random.seed(139)
    random.seed(139)
    args.run.mkdir(parents=True, exist_ok=True)

    init_bundle = torch.load(args.init_checkpoint, weights_only=True, map_location='cpu')
    model = load_v10_model(init_bundle, device=device)

    trunk_adapt_params, sdf_params, corner_params, anchor_pairs = [], [], [], []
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
    print(f'V13-GeoPrim Continual Training on {device} | trainable={n_train} | L2-SP={args.l2sp}', flush=True)

    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    kernels = (kx, ky)

    train_ds = CompositeMmapDataset([
        (args.geo_cache, 'train', None, None, 1391),
        (r'D:\glyph_vector\v12_multi\data_cache_negfonts', 'train', 2600, None, 1392),
        (r'D:\glyph_vector\v12_multi\data_cache_knockout', 'train', 1400, None, 1393),
        (r'D:\glyph_vector\v12_multi\data_cache', 'train', 1800, None, 1394),
        (r'D:\glyph_vector\v12_multi\data_cache_embassy', 'train', 1000, None, 1395),
        (r'D:\glyph_vector\v12_multi\data_cache_cyrpack', 'train', 600, None, 1396),
        (r'D:\glyph_vector\v9_multi\data_cache', 'train', 600, None, 1397),
    ])
    val_gp_ds = CompositeMmapDataset([(args.geo_cache, 'val', None, None, 1400)])
    val_nf_ds = CompositeMmapDataset([(r'D:\glyph_vector\v12_multi\data_cache_negfonts', 'val', None, None, 1401)])
    val_ko_ds = CompositeMmapDataset([(r'D:\glyph_vector\v12_multi\data_cache_knockout', 'val', None, None, 1402)])
    val_em_ds = CompositeMmapDataset([(r'D:\glyph_vector\v12_multi\data_cache_embassy', 'val', None, None, 1403)])
    val_v12_ds = CompositeMmapDataset([(r'D:\glyph_vector\v12_multi\data_cache', 'val', None, None, 1404)])
    val_v9_ds = CompositeMmapDataset([(r'D:\glyph_vector\v9_multi\data_cache', 'val', None, None, 1405)])

    kw = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(args.num_workers > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True, generator=torch.Generator().manual_seed(139), **kw)
    gp_loader = DataLoader(val_gp_ds, **kw)
    nf_loader = DataLoader(val_nf_ds, **kw)
    ko_loader = DataLoader(val_ko_ds, **kw)
    em_loader = DataLoader(val_em_ds, **kw)
    v12_loader = DataLoader(val_v12_ds, **kw)
    v9_loader = DataLoader(val_v9_ds, **kw)

    base_gp = evaluate(model, gp_loader, device, kernels, cats=val_gp_ds.cats)
    base_nf = evaluate(model, nf_loader, device, kernels, cats=val_nf_ds.cats)
    base_ko = evaluate(model, ko_loader, device, kernels, cats=val_ko_ds.cats)
    base_em = evaluate(model, em_loader, device, kernels, cats=val_em_ds.cats)
    base_v12 = evaluate(model, v12_loader, device, kernels, cats=val_v12_ds.cats)
    base_v9 = evaluate(model, v9_loader, device, kernels, cats=val_v9_ds.cats)
    print(
        f"BASELINE train={len(train_ds)} | gp_iou={base_gp['mask_iou']:.5f} gp_nms={base_gp['corner_peak_nms_f1']:.4f} | "
        f"nf={base_nf['mask_iou']:.5f} ko={base_ko['mask_iou']:.5f} em={base_em['mask_iou']:.5f} "
        f"v12={base_v12['mask_iou']:.5f} v9={base_v9['mask_iou']:.5f}",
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
    best_metrics = {
        'val_geoprim': base_gp, 'val_negfonts': base_nf, 'val_knockout': base_ko,
        'val_embassy': base_em, 'val_v12': base_v12, 'val_v9': base_v9,
    }
    torch.save({**init_bundle, 'model_config': MODEL_CONFIG_V10, 'epoch': 0, 'revision': 'v13-geoprim-warmstart'}, args.run / 'best.pt')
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
                loss, parts = loss_fn_v12(sdf.float(), clogit.float(), y, corner_map, kernels, anchor_pairs, l2sp_alpha=args.l2sp)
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

        mgp = evaluate(model, gp_loader, device, kernels, cats=val_gp_ds.cats)
        mnf = evaluate(model, nf_loader, device, kernels, cats=val_nf_ds.cats)
        mko = evaluate(model, ko_loader, device, kernels, cats=val_ko_ds.cats)
        mem = evaluate(model, em_loader, device, kernels, cats=val_em_ds.cats)
        mv12 = evaluate(model, v12_loader, device, kernels, cats=val_v12_ds.cats)
        mv9 = evaluate(model, v9_loader, device, kernels, cats=val_v9_ds.cats)

        gate_ok = (
            (mnf['mask_iou'] >= base_nf['mask_iou'] - 0.0018)
            and (mnf['thin_gap_iou'] >= base_nf['thin_gap_iou'] - 0.0025)
            and (mko['mask_iou'] >= base_ko['mask_iou'] - 0.0018)
            and (mem['mask_iou'] >= base_em['mask_iou'] - 0.0018)
            and (mv12['mask_iou'] >= base_v12['mask_iou'] - 0.0018)
            and (mv9['mask_iou'] >= base_v9['mask_iou'] - 0.0015)
            and (mv9['corner_peak_nms_f1'] >= base_v9['corner_peak_nms_f1'] - 0.015)
        )
        score = (
            0.45 * mgp['mask_iou']
            + 0.15 * mgp['thin_gap_iou']
            + 0.20 * mgp['corner_peak_nms_f1']
            + 0.10 * mnf['mask_iou']
            + 0.10 * mv12['mask_iou']
        ) if gate_ok else -999.0

        rec = {
            'epoch': epoch,
            'losses': {'geo': sums[0] / cnt, 'straight': sums[1] / cnt, 'peak': sums[2] / cnt, 'l2sp': sums[3] / cnt},
            'val_geoprim': mgp, 'val_negfonts': mnf, 'val_knockout': mko,
            'val_embassy': mem, 'val_v12': mv12, 'val_v9': mv9,
            'gate_ok': gate_ok, 'score': score, 'seconds': time.monotonic() - t0,
        }
        ckpt = {
            'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            'model_config': MODEL_CONFIG_V10,
            'epoch': epoch,
            'revision': 'v13-geoprim-and-negfonts',
            'val_geoprim_metrics': mgp,
            'val_negfonts_metrics': mnf,
            'val_knockout_metrics': mko,
            'val_embassy_metrics': mem,
            'val_v12_metrics': mv12,
            'val_v9_metrics': mv9,
        }
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_metrics = {
                'val_geoprim': mgp, 'val_negfonts': mnf, 'val_knockout': mko,
                'val_embassy': mem, 'val_v12': mv12, 'val_v9': mv9,
            }
            torch.save(ckpt, args.run / 'best.pt')
        torch.save(ckpt, args.run / 'last.pt')
        with (args.run / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')

        print(
            f"GEOPRIM_EP {epoch}/{args.epochs} geo={sums[0]/cnt:.5f} str={sums[1]/cnt:.5f} | "
            f"gp_iou={mgp['mask_iou']:.5f} gp_nms={mgp['corner_peak_nms_f1']:.4f} | "
            f"nf={mnf['mask_iou']:.5f} ko={mko['mask_iou']:.5f} em={mem['mask_iou']:.5f} "
            f"v12={mv12['mask_iou']:.5f} gate={gate_ok} best_ep={best_epoch} t={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    best_bytes = (args.run / 'best.pt').read_bytes()
    summary = {
        'revision': 'v13-geoprim-and-negfonts',
        'init_checkpoint': str(args.init_checkpoint),
        'best_epoch': best_epoch,
        'best_score': best_score,
        'best_metrics': best_metrics,
        'baseline_metrics': {
            'val_geoprim': base_gp, 'val_negfonts': base_nf, 'val_knockout': base_ko,
            'val_embassy': base_em, 'val_v12': base_v12, 'val_v9': base_v9,
        },
        'trainable_params': n_train,
        'elapsed_seconds': round(time.monotonic() - start, 2),
        'best_sha256': hashlib.sha256(best_bytes).hexdigest(),
    }
    (args.run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('V13-GEOPRIM TRAINING DONE:', json.dumps({'best_epoch': best_epoch, 'best_score': best_score, 'best_sha256': summary['best_sha256']}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--geo-cache', type=Path, default=Path(r'D:\glyph_vector\v13_multi\data_cache_geoprim'))
    parser.add_argument('--init-checkpoint', type=Path, default=Path(r'D:\glyph_vector\v12_multi\run_v12_negfonts\best.pt'))
    parser.add_argument('--run', type=Path, default=Path(r'D:\glyph_vector\v13_multi\run_v13_geoprim'))
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=20)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--trunk-lr', type=float, default=1.0e-4)
    parser.add_argument('--sdf-lr', type=float, default=2.2e-4)
    parser.add_argument('--corner-lr', type=float, default=2.6e-4)
    parser.add_argument('--l2sp', type=float, default=140.0)
    main(parser.parse_args())
