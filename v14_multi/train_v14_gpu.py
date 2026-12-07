"""V14: train lại GỘP một lần từ mốc run_v12/best.pt (kế hoạch tuần 07–11/12/2026, việc thứ 4).

Khác các bước v12-cyrpack → embassy → knockout → negfonts → GeoPrim (nối tiếp, mỗi bước một mốc mới):
- Xuất phát VÀ neo L2-SP cùng một checkpoint cố định: v12_multi/run_v12/best.pt (= moc_so_sanh, BH-003).
- Corner head cũng được neo, nhẹ hơn (BH-004); LR corner 8e-5 thay vì 1.6e-4; không weight decay (mọi tham số đã neo).
- Mỗi epoch bốc lại phần dữ liệu từ ĐỦ 8 bộ (4 bộ gốc v8/v9/v11/v12 + 4 bộ sạch _r2), seed khác mỗi epoch (BH-002).
- Cổng mỗi epoch = bộ kiểm hồi quy (kiem_hoi_quy.py) trên mọi tập trong cau_hinh.json, so với mốc, theo nhãn,
  có khoảng tin cậy. Epoch nào có chỉ số GIAM_THAT thì không được chọn (BH-002, BH-003).
- Chọn best trên các tập val SẠCH (v8, v9, v11_blur, v12 và 4 bộ _r2), không dùng test (BH-015).
- Lưu mọi epoch (ep_XX.pt, 1,7 MB mỗi file) để sau này chọn bằng số đo trên SVG cuối (BH-005); có --resume.
- training_summary.json ghi sha256 checkpoint xuất phát/mốc, phiên bản sổ font, dấu vân tay cache.

Chạy (env invsr_gpu):
  python v14_multi/train_v14_gpu.py                       # 8 epoch, khoảng 12 phút mỗi epoch trên RTX 3050
  python v14_multi/train_v14_gpu.py --resume              # chạy tiếp sau khi bị ngắt
  python v14_multi/train_v14_gpu.py --thu --run v14_multi/run_v14_thu   # chạy thử vài phút
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC / 'v12_multi'))
sys.path.insert(0, str(GOC / '.claude' / 'skills' / 'glyph-huan-luyen-hoc' / 'scripts'))
from model_v10 import MODEL_CONFIG_V10, load_v10_model  # noqa: E402
from train_v12_gpu import loss_fn_v12  # noqa: E402
from _chung import dau_van_tay_cache, doc_cau_hinh, sha256_file  # noqa: E402
from kiem_hoi_quy import CHI_SO, danh_gia_bo, ket_qua_co_dem, so_sanh  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8')
    except Exception:  # noqa: BLE001
        pass

# (tên, cache, số ảnh mỗi epoch). Kế hoạch: khoảng 38–40 nghìn ảnh mỗi epoch, bốc lại mỗi epoch.
TRON = [
    ('v12', 'v12_multi/data_cache', 8000),
    ('v11_blur', 'v11_multi/data_cache', 6000),
    ('v9', 'v9_multi/data_cache', 4000),
    ('v8', 'v8_multi/data_cache', 3000),
    ('cyrpack_r2', 'v12_multi/data_cache_cyrpack_r2', 4000),
    ('embassy_r2', 'v12_multi/data_cache_embassy_r2', 4000),
    ('knockout_r2', 'v12_multi/data_cache_knockout_r2', 3500),
    ('negfonts_r2', 'v12_multi/data_cache_negfonts_r2', 6000),
]
# Tập val dùng để CHỌN epoch: chỉ các tập sạch theo sổ font. 4 bộ cũ (cyrpack, embassy, knockout, negfonts) có font
# trùng train/val nên chỉ dùng làm cổng (giữ được), không dùng để chọn.
TAP_CHON = ('v8', 'v9', 'v11_blur', 'v12', 'cyrpack_r2', 'embassy_r2', 'knockout_r2', 'negfonts_r2')
KHONG_ON_LAI = {
    'cyrpack': 'thay bằng cyrpack_r2 (cùng script, font theo sổ, bỏ Futura BT)',
    'embassy': 'thay bằng embassy_r2 (cùng script, font theo sổ)',
    'knockout': 'thay bằng knockout_r2 (cùng script, font theo sổ)',
    'negfonts': 'thay bằng negfonts_r2 (cùng script, font theo sổ)',
}


class TronDataset(Dataset):
    """Mọi ảnh train của các cache, đánh số liên tiếp; mmap mở lười trong từng worker."""

    def __init__(self, caches):
        self.src = []
        self.offset = [0]
        for c in caches:
            idx = np.load(c / 'train_indices.npy')
            self.src.append({'dir': c, 'idx': idx, 'x': None, 'yw': None})
            self.offset.append(self.offset[-1] + len(idx))

    def __len__(self):
        return self.offset[-1]

    def __getitem__(self, i):
        s_idx = int(np.searchsorted(self.offset, i, side='right') - 1)
        li = i - self.offset[s_idx]
        s = self.src[s_idx]
        if s['x'] is None:
            s['x'] = np.load(s['dir'] / 'train_x.npy', mmap_mode='r')
            s['yw'] = np.load(s['dir'] / 'train_yw.npy', mmap_mode='r')
        return (torch.from_numpy(s['x'][li].astype('float32')),
                torch.from_numpy(s['yw'][s['idx'][li]].astype('float32')))


class TronSampler(Sampler):
    """Mỗi epoch bốc lại n ảnh từ mỗi cache (seed theo epoch), rồi trộn. Chạy ở tiến trình chính."""

    def __init__(self, offset, so_moi_bo, seed):
        self.offset, self.n, self.seed, self.epoch = offset, so_moi_bo, seed, 1

    def set_epoch(self, e):
        self.epoch = e

    def chi_so(self):
        out = []
        for s, n in enumerate(self.n):
            lo, hi = self.offset[s], self.offset[s + 1]
            rng = np.random.default_rng(self.seed + 1000 * self.epoch + s)
            out.append(lo + rng.choice(hi - lo, size=min(n, hi - lo), replace=False))
        tat_ca = np.concatenate(out)
        return np.random.default_rng(self.seed + self.epoch).permutation(tat_ca)

    def __iter__(self):
        return iter(self.chi_so().tolist())

    def __len__(self):
        return sum(min(n, self.offset[s + 1] - self.offset[s]) for s, n in enumerate(self.n))


def _sha_file(p):
    return sha256_file(p)


def _he_so_lr(epoch, tong, san=0.1):
    """Cosine từ 1 về san (theo epoch đã xong)."""
    return san + (1.0 - san) * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, tong)))


def kiem_epoch(model, device, goc, bo_list, kq_moc, nguong, toi_da_nhan, batch):
    """Bộ kiểm hồi quy trên model trong bộ nhớ: {ten_bo: so_sanh(...)} và số trung bình theo nhãn."""
    model.eval()
    out = {}
    for bo in bo_list:
        r = danh_gia_bo(model, device, goc / bo['cache'], bo['split'], toi_da_nhan, batch, torch, F)
        ss = so_sanh(kq_moc[bo['ten']], r, nguong, nguong.get('so_lan_bootstrap', 1000))
        out[bo['ten']] = ss
    model.train()
    return out


def diem_chon(ss_tat_ca):
    """Trung bình (trên TAP_CHON) của trung bình 3 chỉ số chênh so với mốc."""
    v = [np.mean([ss_tat_ca[t]['chi_so'][k]['chenh'] for k in CHI_SO]) for t in TAP_CHON if t in ss_tat_ca]
    return float(np.mean(v))


def tom_tat_ss(ss_tat_ca):
    giam = [(t, k) for t, ss in ss_tat_ca.items() for k, v in ss['chi_so'].items() if v['ket_luan'] == 'GIAM_THAT']
    co_the = [(t, k) for t, ss in ss_tat_ca.items() for k, v in ss['chi_so'].items() if v['ket_luan'] == 'co_the_giam']
    nhom = [(t, g['nhom'], round(g['chenh_mask_iou'], 4)) for t, ss in ss_tat_ca.items() for g in ss['nhom_giam']]
    return giam, co_the, nhom


def main(a):
    cfg = doc_cau_hinh(GOC)
    nguong = cfg['nguong']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print('CẢNH BÁO: không có CUDA, sẽ rất chậm và số kiểm không so được với mốc tính trên GPU (BH-011).')
    torch.manual_seed(140)
    np.random.seed(140)
    random.seed(140)
    run = a.run if a.run.is_absolute() else GOC / a.run
    run.mkdir(parents=True, exist_ok=True)

    # --- mốc và checkpoint xuất phát (BH-003, BH-015)
    moc = GOC / cfg['moc_so_sanh']['checkpoint']
    sha_moc = _sha_file(moc)
    if sha_moc != cfg['moc_so_sanh']['sha256']:
        raise SystemExit(f'Mốc {moc} đã bị thay (sha256 {sha_moc[:16]}…). Không train trên mốc trôi.')
    init = GOC / a.init if not Path(a.init).is_absolute() else Path(a.init)
    sha_init = _sha_file(init)
    if sha_init != sha_moc:
        print(f'CẢNH BÁO: checkpoint xuất phát {init} khác mốc neo {moc}. Kế hoạch là xuất phát từ chính mốc.')
    bundle_moc = torch.load(moc, weights_only=True, map_location='cpu')
    bundle_init = torch.load(init, weights_only=True, map_location='cpu')
    model = load_v10_model(bundle_init, device=device)
    model_moc = load_v10_model(bundle_moc, device=device)
    p_moc = dict(model_moc.named_parameters())

    nhom_chinh, nhom_sdf, nhom_goc, neo_chinh, neo_goc = [], [], [], [], []
    for name, p in model.named_parameters():
        p.requires_grad = True
        p0 = p_moc[name].detach().clone()
        if name.startswith('corner_head.'):
            nhom_goc.append(p)
            neo_goc.append((p, p0))
        else:
            (nhom_sdf if name.startswith(('up1.', 'head.')) else nhom_chinh).append(p)
            neo_chinh.append((p, p0))
    del model_moc
    n_chinh = sum(p.numel() for p, _ in neo_chinh)

    def l_neo():
        s = sum((p - p0).square().sum() for p, p0 in neo_chinh)
        s_goc = sum((p - p0).square().sum() for p, p0 in neo_goc)
        # cùng chuẩn hóa như loss_fn_v12 cũ (chia cho số phần tử thân + SDF) để a.l2sp so được với các lần train trước;
        # corner head kéo về mốc với tỉ lệ a.l2sp_goc trên mỗi phần tử so với thân.
        return a.l2sp * (s + a.l2sp_goc * s_goc) / n_chinh

    # --- dữ liệu
    caches = [GOC / c for _, c, _ in TRON]
    for c in caches:
        if not (c / 'train_x.npy').exists():
            raise SystemExit(f'Thiếu cache {c}')
    doi = dict(s.split('=') for s in a.so_anh)
    if set(doi) - {t for t, _, _ in TRON}:
        raise SystemExit(f'--so-anh: tên bộ lạ {sorted(set(doi) - {t for t, _, _ in TRON})}')
    so_moi_bo = [48 if a.thu else int(doi.get(t, n)) for t, _, n in TRON]
    ds = TronDataset(caches)
    sampler = TronSampler(ds.offset, so_moi_bo, seed=1400)
    kw = dict(batch_size=a.batch_size, num_workers=a.num_workers, pin_memory=(device.type == 'cuda'),
              persistent_workers=(a.num_workers > 0))
    loader = DataLoader(ds, sampler=sampler, **kw)

    bo_list = [b for b in cfg['bo_kiem_hoi_quy']]
    toi_da_nhan = 16 if a.thu else 0
    kq_moc = ket_qua_co_dem(GOC, cfg, 'moc', moc, bo_list, toi_da_nhan, 32, device, torch, F, False)

    optimizer = torch.optim.AdamW([
        {'params': nhom_chinh, 'lr': a.trunk_lr},
        {'params': nhom_sdf, 'lr': a.sdf_lr},
        {'params': nhom_goc, 'lr': a.corner_lr},
    ], weight_decay=0.0)
    lr0 = [g['lr'] for g in optimizer.param_groups]
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0

    trang_thai = run / 'trang_thai_resume.pt'
    bat_dau, best_diem, best_epoch = 1, -1e9, 0
    if a.resume:
        if not trang_thai.exists():
            raise SystemExit(f'Không có {trang_thai} để chạy tiếp.')
        tt = torch.load(trang_thai, weights_only=False, map_location='cpu')
        if tt['sha_init'] != sha_init or tt['epochs'] != a.epochs:
            raise SystemExit('Trạng thái resume khác checkpoint xuất phát hoặc số epoch; không chạy tiếp lẫn lộn.')
        model.load_state_dict(tt['state_dict'])
        optimizer.load_state_dict(tt['optimizer'])
        scaler.load_state_dict(tt['scaler'])
        bat_dau, best_diem, best_epoch = tt['epoch'] + 1, tt['best_diem'], tt['best_epoch']
        print(f'Chạy tiếp từ epoch {bat_dau} (best hiện tại: epoch {best_epoch}, điểm {best_diem:+.5f})', flush=True)
    else:
        if (run / 'history.jsonl').exists():
            raise SystemExit(f'{run} đã có history.jsonl. Dùng --resume, hoặc chọn --run khác (không ghi đè lần chạy cũ).')
        # epoch 0: model xuất phát phải cho đúng số của mốc (kiểm tra cách đo trong bộ nhớ khớp kiem_hoi_quy.py)
        ss0 = kiem_epoch(model, device, GOC, bo_list, kq_moc, nguong, toi_da_nhan, 32)
        lech = max(abs(ss['chi_so'][k]['chenh']) for ss in ss0.values() for k in CHI_SO)
        print(f'EPOCH 0 (xuất phát): lệch lớn nhất so với mốc = {lech:.2e}', flush=True)
        if sha_init == sha_moc and lech > 1e-4:
            raise SystemExit('Đo trong bộ nhớ không khớp kiem_hoi_quy.py trên chính mốc: dừng để tìm lỗi đo trước.')

    print(f'V14 gộp trên {device} | {len(sampler)} ảnh/epoch từ {len(TRON)} bộ | L2-SP={a.l2sp} (corner x{a.l2sp_goc}) '
          f'| LR thân/SDF/góc = {a.trunk_lr}/{a.sdf_lr}/{a.corner_lr} | {a.epochs} epoch', flush=True)
    t_bat_dau = time.monotonic()
    tat_ca_tham_so = nhom_chinh + nhom_sdf + nhom_goc
    for epoch in range(bat_dau, a.epochs + 1):
        he_so = _he_so_lr(epoch - 1, a.epochs)
        for g, l in zip(optimizer.param_groups, lr0):
            g['lr'] = l * he_so
        sampler.set_epoch(epoch)
        model.train()
        tong, dem = np.zeros(5), 0
        t0 = time.monotonic()
        for x, yw in loader:
            x, yw = x.to(device, non_blocking=True), yw.to(device, non_blocking=True)
            y, cmap = yw[:, 0:1], yw[:, 1:2]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                sdf, clogit = model(x)
            loss, parts = loss_fn_v12(sdf.float(), clogit.float(), y, cmap, (kx, ky), [], l2sp_alpha=0.0)
            ln = l_neo()
            scaler.scale(loss + ln).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(tat_ca_tham_so, 1.0)
            scaler.step(optimizer)
            scaler.update()
            n = len(x)
            tong += np.array([float(loss), parts[0], parts[1], parts[2], float(ln)]) * n
            dem += n
        t_train = time.monotonic() - t0

        ss = kiem_epoch(model, device, GOC, bo_list, kq_moc, nguong, toi_da_nhan, 32)
        giam, co_the, nhom = tom_tat_ss(ss)
        dat_cong = not giam
        diem = diem_chon(ss)
        # Chọn epoch: qua cổng và điểm hơn best hiện tại quá a.chon_hon; chênh nhỏ hơn thì giữ epoch sớm hơn
        # (gần mốc hơn, quy_tac_huan_luyen.md mục 4).
        chon = dat_cong and diem > best_diem + (a.chon_hon if best_epoch else 0.0)
        ck = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
              'model_config': MODEL_CONFIG_V10, 'epoch': epoch, 'revision': 'v14-gop-tu-v12',
              'init_sha256': sha_init, 'moc_sha256': sha_moc}
        torch.save(ck, run / f'ep_{epoch:02d}.pt')
        torch.save(ck, run / 'last.pt')
        if chon:
            best_diem, best_epoch = diem, epoch
            torch.save(ck, run / 'best.pt')
        (run / f'hoi_quy_ep{epoch:02d}.json').write_text(json.dumps(ss, ensure_ascii=False, indent=1), encoding='utf-8')
        rec = {'epoch': epoch, 'he_so_lr': he_so, 'so_anh': dem,
               'loss': dict(zip(('tong', 'geo', 'thang', 'dinh_goc', 'neo'), (tong / max(1, dem)).tolist())),
               'tap': {t: {k: {kk: v[kk] for kk in ('moi', 'chenh', 'ci95', 'ket_luan')} for k, v in s['chi_so'].items()}
                       for t, s in ss.items()},
               'giam_that': giam, 'co_the_giam': co_the, 'nhom_giam': nhom,
               'dat_cong': dat_cong, 'diem_chon': diem, 'duoc_chon': chon,
               'giay_train': round(t_train, 1), 'giay': round(time.monotonic() - t0, 1)}
        with (run / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        torch.save({'state_dict': ck['state_dict'], 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                    'epoch': epoch, 'best_diem': best_diem, 'best_epoch': best_epoch, 'sha_init': sha_init,
                    'epochs': a.epochs}, trang_thai)

        def _c(t, k):
            return ss[t]['chi_so'][k]['chenh'] if t in ss else float('nan')
        print(f"V14_EP {epoch}/{a.epochs} loss={rec['loss']['tong']:.4f} neo={rec['loss']['neo']:.5f} | "
              f"blur iou {_c('v11_blur', 'mask_iou'):+.4f} góc {_c('v11_blur', 'corner_peak_nms_f1'):+.4f} | "
              f"v8 góc {_c('v8', 'corner_peak_nms_f1'):+.4f} | negf_r2 góc {_c('negfonts_r2', 'corner_peak_nms_f1'):+.4f} | "
              f"điểm {diem:+.5f} cổng={'ĐẠT' if dat_cong else 'TRƯỢT ' + str(giam[:3])} best={best_epoch} "
              f"({rec['giay']:.0f}s)", flush=True)

    so_font = json.loads((GOC / 'hoc_huan_luyen' / 'so_font.json').read_text(encoding='utf-8'))
    summary = {
        'status': 'completed' if best_epoch else 'khong_epoch_nao_dat_cong',
        'epochs_run': a.epochs, 'best_epoch': best_epoch, 'best_diem_chon': best_diem,
        'chon_theo': (f'qua cổng (không GIAM_THAT trên {len(bo_list)} tập của bo_kiem_hoi_quy so với mốc) và điểm cao '
                      f'nhất = trung bình chênh 3 chỉ số trên {list(TAP_CHON)}; chênh dưới {a.chon_hon} thì giữ epoch sớm hơn. '
                      'Chọn cuối cùng còn phải xét số trên SVG cuối và ca khóa (BH-005).'),
        'init_checkpoint': str(init), 'init_sha256': sha_init,
        'moc_neo': str(moc), 'moc_sha256': sha_moc,
        'best_checkpoint_sha256': _sha_file(run / 'best.pt') if best_epoch else None,
        'phien_ban_so_font': so_font.get('phien_ban'),
        'du_lieu': [{'ten': t, 'cache': c, 'anh_moi_epoch': so_moi_bo[i], 'so_anh_train': int(ds.offset[i + 1] - ds.offset[i]),
                     'dau_van_tay': dau_van_tay_cache(GOC / c, 'train')} for i, (t, c, _) in enumerate(TRON)],
        'bo_kiem_hoi_quy': [b['ten'] for b in bo_list], 'tap_chon': list(TAP_CHON),
        'bo_khong_on_lai': KHONG_ON_LAI,
        'sieu_tham_so': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        'bao_cao_hoi_quy_moi_epoch': 'hoi_quy_epXX.json trong thư mục run',
        'test_used_for_selection': False,
        'seconds': round(time.monotonic() - t_bat_dau, 1),
    }
    (run / 'training_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('V14_TRAIN_SUMMARY ' + json.dumps({k: summary[k] for k in ('status', 'best_epoch', 'best_diem_chon')}), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, default=Path('v14_multi/run_v14'))
    ap.add_argument('--init', default='v12_multi/run_v12/best.pt')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--trunk-lr', type=float, default=1.4e-5)
    ap.add_argument('--sdf-lr', type=float, default=4.0e-5)
    ap.add_argument('--corner-lr', type=float, default=8.0e-5)
    ap.add_argument('--l2sp', type=float, default=150.0)
    ap.add_argument('--l2sp-goc', type=float, default=0.5, help='lực neo corner head trên mỗi phần tử, so với thân')
    ap.add_argument('--chon-hon', type=float, default=0.0005, help='điểm phải hơn best bấy nhiêu mới đổi sang epoch sau')
    ap.add_argument('--so-anh', nargs='*', default=[], help='đổi số ảnh mỗi epoch của một bộ, vd v8=6000 v11_blur=9000')
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--thu', action='store_true', help='chạy thử: 48 ảnh mỗi bộ, kiểm 16 nhãn mỗi tập')
    main(ap.parse_args())
