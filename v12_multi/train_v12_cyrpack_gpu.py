"""GPU Continual Learning V12-CyrPack: specialize on geometric Cyrillic + mixed RU/EN packaging typography while preserving barcodes, curves & corners."""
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
    torch.manual_seed(125)
    np.random.seed(125)
    random.seed(125)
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
    print(f'V12-CyrPack Continual Training on {device} | trainable={n_train} | L2-SP={args.l2sp}', flush=True)

    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    kernels = (kx, ky)

    train_ds = CompositeMmapDataset([
        (args.cyrpack_cache, 'train', None, None, 1251),
        (r'D:\glyph_vector\v12_multi\data_cache', 'train', 5500, None, 1252),
        (r'D:\glyph_vector\v11_multi\data_cache', 'train', 2500, None, 1253),
        (r'D:\glyph_vector\v9_multi\data_cache', 'train', 3500, None, 1254),
    ])
    val_cp_ds = CompositeMmapDataset([(args.cyrpack_cache, 'val', None, None, 1260)])
    val_v12_ds = CompositeMmapDataset([(r'D:\glyph_vector\v12_multi\data_cache', 'val', None, None, 1261)])
    val_v11_ds = CompositeMmapDataset([(r'D:\glyph_vector\v11_multi\data_cache', 'val', None, None, 1262)])
    val_v9_ds = CompositeMmapDataset([(r'D:\glyph_vector\v9_multi\data_cache', 'val', None, None, 1263)])

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), persistent_workers=(args.num_workers > 0))
    train_loader = DataLoader(train_ds, shuffle=True, generator=torch.Generator().manual_seed(125), **kw)
    cp_loader = DataLoader(val_cp_ds, **kw)
    v12_loader = DataLoader(val_v12_ds, **kw)
    v11_loader = DataLoader(val_v11_ds, **kw)
    v9_loader = DataLoader(val_v9_ds, **kw)

    base_cp = evaluate(model, cp_loader, device, kernels, cats=val_cp_ds.cats)
    base_v12 = evaluate(model, v12_loader, device, kernels, cats=val_v12_ds.cats)
    base_v11 = evaluate(model, v11_loader, device, kernels, cats=val_v11_ds.cats)
    base_v9 = evaluate(model, v9_loader, device, kernels, cats=val_v9_ds.cats)
    print(
        f"BASELINE train={len(train_ds)} | cp_iou={base_cp['mask_iou']:.5f} cp_thin={base_cp['thin_gap_iou']:.5f} cp_snorm={base_cp['straight_normal_cos']:.5f} | "
        f"v12={base_v12['mask_iou']:.5f} | v11={base_v11['mask_iou']:.5f} | v9={base_v9['mask_iou']:.5f} ({base_v9['corner_peak_nms_f1']:.4f})",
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
    best_metrics = {'val_cyrpack': base_cp, 'val_v12': base_v12, 'val_v11': base_v11, 'val_v9': base_v9}
    torch.save({**init_bundle, 'model_config': MODEL_CONFIG_V10, 'epoch': 0, 'revision': 'v12-cyrpack-warmstart'}, args.run / 'best.pt')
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

        mcp = evaluate(model, cp_loader, device, kernels, cats=val_cp_ds.cats)
        mv12 = evaluate(model, v12_loader, device, kernels, cats=val_v12_ds.cats)
        mv11 = evaluate(model, v11_loader, device, kernels, cats=val_v11_ds.cats)
        mv9 = evaluate(model, v9_loader, device, kernels, cats=val_v9_ds.cats)

        gate_ok = (
            (mv12['mask_iou'] >= base_v12['mask_iou'] - 0.0018)
            and (mv11['mask_iou'] >= base_v11['mask_iou'] - 0.0030)
            and (mv9['mask_iou'] >= base_v9['mask_iou'] - 0.0015)
            and (mv9['corner_peak_nms_f1'] >= base_v9['corner_peak_nms_f1'] - 0.015)
        )
        score = (
            0.45 * mcp['mask_iou']
            + 0.25 * mcp['thin_gap_iou']
            + 0.15 * mcp['straight_normal_cos']
            + 0.15 * mv12['mask_iou']
        ) if gate_ok else -999.0

        rec = {
            'epoch': epoch,
            'losses': {'geo': sums[0] / cnt, 'straight': sums[1] / cnt, 'peak': sums[2] / cnt, 'l2sp': sums[3] / cnt},
            'val_cyrpack': mcp, 'val_v12': mv12, 'val_v11': mv11, 'val_v9': mv9, 'gate_ok': gate_ok, 'score': score, 'seconds': time.monotonic() - t0,
        }
        ckpt = {
            'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            'model_config': MODEL_CONFIG_V10,
            'epoch': epoch,
            'revision': 'v12-cyrpack-geometric-sans',
            'val_cyrpack_metrics': mcp, 'val_v12_metrics': mv12, 'val_v11_metrics': mv11, 'val_v9_metrics': mv9,
        }
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_metrics = {'val_cyrpack': mcp, 'val_v12': mv12, 'val_v11': mv11, 'val_v9': mv9}
            torch.save(ckpt, args.run / 'best.pt')
        torch.save(ckpt, args.run / 'last.pt')
        with (args.run / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')

        print(
            f"CYRPACK_EP {epoch}/{args.epochs} geo={sums[0]/cnt:.5f} str={sums[1]/cnt:.5f} | "
            f"cp_iou={mcp['mask_iou']:.5f} thin={mcp['thin_gap_iou']:.5f} snorm={mcp['straight_normal_cos']:.5f} nms={mcp['corner_peak_nms_f1']:.4f} | "
            f"v12={mv12['mask_iou']:.5f} v11={mv11['mask_iou']:.5f} v9={mv9['mask_iou']:.5f} ({mv9['corner_peak_nms_f1']:.4f}) | "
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
    print('CYRPACK_TRAIN_SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument('--cyrpack-cache', type=Path, default=root / 'data_cache_cyrpack')
    parser.add_argument('--run', type=Path, default=root / 'run_v12_cyrpack')
    parser.add_argument('--init-checkpoint', type=Path, default=root / 'run_v12' / 'best.pt')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--trunk-lr', type=float, default=1.5e-5)
    parser.add_argument('--sdf-lr', type=float, default=4.5e-5)
    parser.add_argument('--corner-lr', type=float, default=1.6e-4)
    parser.add_argument('--l2sp', type=float, default=120.0)
    parser.add_argument('--num-workers', type=int, default=4)
    main(parser.parse_args())
