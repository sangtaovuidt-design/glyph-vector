"""GPU Continual Learning V12-NegativeFonts: reverse-knockout across ALL font families (Sans/Cond, Serif, Slab, Script/Embassy, VI/RU)."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model_v10 import MODEL_CONFIG_V10, load_v10_model
from train_v12_gpu import CompositeMmapDataset, evaluate, loss_fn_v12


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(132)
    np.random.seed(132)
    random.seed(132)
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
    print(f'V12-NegFonts Continual Training on {device} | trainable={n_train} | L2-SP={args.l2sp}', flush=True)

    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    kernels = (kx, ky)

    train_ds = CompositeMmapDataset([
        (args.neg_cache, 'train', None, None, 1321),
        (r'D:\glyph_vector\v12_multi\data_cache_knockout', 'train', 2400, None, 1322),
        (r'D:\glyph_vector\v12_multi\data_cache', 'train', 3200, None, 1323),
        (r'D:\glyph_vector\v12_multi\data_cache_embassy', 'train', 2000, None, 1324),
        (r'D:\glyph_vector\v12_multi\data_cache_cyrpack', 'train', 1000, None, 1325),
        (r'D:\glyph_vector\v9_multi\data_cache', 'train', 1000, None, 1326),
    ])
    val_nf_ds = CompositeMmapDataset([(args.neg_cache, 'val', None, None, 1330)])
    val_ko_ds = CompositeMmapDataset([(r'D:\glyph_vector\v12_multi\data_cache_knockout', 'val', None, None, 1331)])
    val_em_ds = CompositeMmapDataset([(r'D:\glyph_vector\v12_multi\data_cache_embassy', 'val', None, None, 1332)])
    val_v12_ds = CompositeMmapDataset([(r'D:\glyph_vector\v12_multi\data_cache', 'val', None, None, 1333)])
    val_v9_ds = CompositeMmapDataset([(r'D:\glyph_vector\v9_multi\data_cache', 'val', None, None, 1334)])

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))
    train_loader = DataLoader(train_ds, shuffle=True, generator=torch.Generator().manual_seed(132), **kw)
    nf_loader = DataLoader(val_nf_ds, **kw)
    ko_loader = DataLoader(val_ko_ds, **kw)
    em_loader = DataLoader(val_em_ds, **kw)
    v12_loader = DataLoader(val_v12_ds, **kw)
    v9_loader = DataLoader(val_v9_ds, **kw)

    base_nf = evaluate(model, nf_loader, device, kernels, cats=val_nf_ds.cats)
    base_ko = evaluate(model, ko_loader, device, kernels, cats=val_ko_ds.cats)
    base_em = evaluate(model, em_loader, device, kernels, cats=val_em_ds.cats)
    base_v12 = evaluate(model, v12_loader, device, kernels, cats=val_v12_ds.cats)
    base_v9 = evaluate(model, v9_loader, device, kernels, cats=val_v9_ds.cats)
    print(
        f"BASELINE train={len(train_ds)} | nf_iou={base_nf['mask_iou']:.5f} nf_thin={base_nf['thin_gap_iou']:.5f} nms={base_nf['corner_peak_nms_f1']:.4f} | "
        f"ko={base_ko['mask_iou']:.5f} em={base_em['mask_iou']:.5f} v12={base_v12['mask_iou']:.5f} v9={base_v9['mask_iou']:.5f}",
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
    best_metrics = {'val_negfonts': base_nf, 'val_knockout': base_ko, 'val_embassy': base_em, 'val_v12': base_v12, 'val_v9': base_v9}
    torch.save({**init_bundle, 'model_config': MODEL_CONFIG_V10, 'epoch': 0, 'revision': 'v12-negfonts-warmstart'}, args.run / 'best.pt')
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

        mnf = evaluate(model, nf_loader, device, kernels, cats=val_nf_ds.cats)
        mko = evaluate(model, ko_loader, device, kernels, cats=val_ko_ds.cats)
        mem = evaluate(model, em_loader, device, kernels, cats=val_em_ds.cats)
        mv12 = evaluate(model, v12_loader, device, kernels, cats=val_v12_ds.cats)
        mv9 = evaluate(model, v9_loader, device, kernels, cats=val_v9_ds.cats)

        gate_ok = (
            (mko['mask_iou'] >= base_ko['mask_iou'] - 0.0018)
            and (mem['mask_iou'] >= base_em['mask_iou'] - 0.0018)
            and (mv12['mask_iou'] >= base_v12['mask_iou'] - 0.0018)
            and (mv9['mask_iou'] >= base_v9['mask_iou'] - 0.0015)
            and (mv9['corner_peak_nms_f1'] >= base_v9['corner_peak_nms_f1'] - 0.015)
        )
        score = (
            0.45 * mnf['mask_iou']
            + 0.25 * mnf['thin_gap_iou']
            + 0.15 * mnf['corner_peak_nms_f1']
            + 0.15 * mv12['mask_iou']
        ) if gate_ok else -999.0

        rec = {
            'epoch': epoch,
            'losses': {'geo': sums[0] / cnt, 'straight': sums[1] / cnt, 'peak': sums[2] / cnt, 'l2sp': sums[3] / cnt},
            'val_negfonts': mnf, 'val_knockout': mko, 'val_embassy': mem, 'val_v12': mv12, 'val_v9': mv9,
            'gate_ok': gate_ok, 'score': score, 'seconds': time.monotonic() - t0,
        }
        ckpt = {
            'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            'model_config': MODEL_CONFIG_V10,
            'epoch': epoch,
            'revision': 'v12-negfonts-all-families',
            'val_negfonts_metrics': mnf, 'val_knockout_metrics': mko,
            'val_embassy_metrics': mem, 'val_v12_metrics': mv12, 'val_v9_metrics': mv9,
        }
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_metrics = {'val_negfonts': mnf, 'val_knockout': mko, 'val_embassy': mem, 'val_v12': mv12, 'val_v9': mv9}
            torch.save(ckpt, args.run / 'best.pt')
        torch.save(ckpt, args.run / 'last.pt')
        with (args.run / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')

        print(
            f"NEGFONTS_EP {epoch}/{args.epochs} geo={sums[0]/cnt:.5f} str={sums[1]/cnt:.5f} | "
            f"nf_iou={mnf['mask_iou']:.5f} thin={mnf['thin_gap_iou']:.5f} nms={mnf['corner_peak_nms_f1']:.4f} | "
            f"ko={mko['mask_iou']:.5f} em={mem['mask_iou']:.5f} v12={mv12['mask_iou']:.5f} v9={mv9['mask_iou']:.5f} | "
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
    print('NEGFONTS_TRAIN_SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--neg-cache', type=Path, default=root / 'data_cache_negfonts')
    parser.add_argument('--run', type=Path, default=root / 'run_v12_negfonts')
    parser.add_argument('--init-checkpoint', type=Path, default=root / 'run_v12_knockout' / 'best.pt')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--trunk-lr', type=float, default=1.5e-5)
    parser.add_argument('--sdf-lr', type=float, default=4.5e-5)
    parser.add_argument('--corner-lr', type=float, default=1.6e-4)
    parser.add_argument('--l2sp', type=float, default=120.0)
    parser.add_argument('--num-workers', type=int, default=4)
    main(parser.parse_args())
