"""Bộ kiểm tra hồi quy cố định: so checkpoint mới với MỐC CỐ ĐỊNH trên mọi tập val trong cau_hinh.json.

- Tính chỉ số từng ảnh (mask_iou, thin_gap_iou, corner_peak_nms_f1) đúng như evaluate() của train_v12_gpu.py.
- Gộp theo nhãn (mỗi nhãn có nhiều ảnh gần giống nhau) rồi bootstrap cặp đôi -> khoảng tin cậy 95% của độ chênh.
- Kết luận 'giảm thật' chỉ khi độ chênh vượt sàn VÀ khoảng tin cậy nằm hẳn dưới 0.
- Kết quả từng checkpoint được lưu đệm theo sha256 checkpoint + dấu vân tay cache, nên mốc chỉ phải tính một lần.

Ví dụ (dùng python có torch CUDA, xem python_gpu trong cau_hinh.json):
  python kiem_hoi_quy.py --checkpoint negfonts=v12_multi/run_v12_negfonts/best.pt
  python kiem_hoi_quy.py --checkpoint a=... --checkpoint b=... --bo v11_blur v12 --toi-da-nhan 200
  python kiem_hoi_quy.py --checkpoint moi=... --json hoc_huan_luyen/bao_cao/hoi_quy_moi.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from _chung import dau_van_tay_cache, doc_cau_hinh, sha256_file, tim_goc

CHI_SO = ('mask_iou', 'thin_gap_iou', 'corner_peak_nms_f1')


def _torch():
    import torch
    from torch.nn import functional as F
    return torch, F


def chi_so_tung_anh(sdf, clogit, y, corner_map, F, torch):
    """Bản sao theo từng ảnh của evaluate() trong v12_multi/train_v12_gpu.py (giữ nguyên ngưỡng)."""
    sdf_f = sdf.float()
    p, t = sdf_f > 0, y > 0
    iou = (p & t).sum((1, 2, 3)).float() / (p | t).sum((1, 2, 3)).float().clamp_min(1)

    local_abs_peak = F.max_pool2d(y.abs(), kernel_size=5, stride=1, padding=2)
    thin_zone = (y.abs() < 0.22) & (local_abs_peak <= 0.26)
    tp_thin = ((p & t) & thin_zone).sum((1, 2, 3)).float()
    un_thin = ((p | t) & thin_zone).sum((1, 2, 3)).float()
    thin_iou = torch.where(un_thin > 0, tp_thin / un_thin.clamp_min(1.0), iou)

    prob = torch.sigmoid(clogit.float())
    ct = corner_map >= 0.42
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
    return {'mask_iou': iou, 'thin_gap_iou': thin_iou, 'corner_peak_nms_f1': nms_f1}


def chon_anh(cache, split, toi_da_nhan, seed=0):
    idx = np.load(cache / f'{split}_indices.npy')
    cats_p = cache / f'{split}_cats.json'
    cats = json.loads(cats_p.read_text(encoding='utf-8')) if cats_p.exists() else [split] * len(idx)
    nhan = np.unique(idx)
    if toi_da_nhan and toi_da_nhan < len(nhan):
        nhan = np.sort(np.random.default_rng(seed).choice(nhan, size=toi_da_nhan, replace=False))
    keep = np.isin(idx, nhan)
    li = np.nonzero(keep)[0]
    return li, idx, cats


def danh_gia_bo(model, device, cache, split, toi_da_nhan, batch, torch, F):
    li_all, idx, cats = chon_anh(cache, split, toi_da_nhan)
    x_mm = np.load(cache / f'{split}_x.npy', mmap_mode='r')
    yw_mm = np.load(cache / f'{split}_yw.npy', mmap_mode='r')
    per_img = {k: [] for k in CHI_SO}
    use_amp = device.type == 'cuda'
    with torch.inference_mode():
        for s in range(0, len(li_all), batch):
            li = li_all[s:s + batch]
            x = torch.from_numpy(np.asarray(x_mm[li], dtype=np.float32)).to(device)
            yw = torch.from_numpy(np.asarray(yw_mm[idx[li]], dtype=np.float32)).to(device)
            y, cmap = yw[:, 0:1], yw[:, 1:2]
            with torch.amp.autocast('cuda', enabled=use_amp):
                sdf, clogit = model(x)
            m = chi_so_tung_anh(sdf, clogit, y, cmap, F, torch)
            for k in CHI_SO:
                per_img[k].extend(m[k].cpu().tolist())
    nhan = idx[li_all]
    out = {'so_anh': int(len(li_all)), 'trung_binh_anh': {k: float(np.mean(v)) for k, v in per_img.items()}}
    uniq, inv = np.unique(nhan, return_inverse=True)
    out['nhan'] = uniq.tolist()
    for k in CHI_SO:
        arr = np.asarray(per_img[k])
        out[k] = (np.bincount(inv, weights=arr) / np.bincount(inv)).tolist()
    first = {}
    for pos, n in zip(li_all, nhan):
        first.setdefault(int(n), cats[int(pos)])
    out['nhom'] = [first[int(n)] for n in uniq]
    return out


def _nap_ckpt(path, torch):
    ck = torch.load(path, weights_only=False, map_location='cpu')
    sd = ck.get('state_dict') or ck.get('model') or ck if isinstance(ck, dict) else ck
    return ck, sd


def dau_van_tay_trong_so(path, torch):
    """sha256 của riêng các tensor trọng số (bỏ metadata), để phát hiện hai file khác tên nhưng cùng trọng số."""
    import hashlib
    _, sd = _nap_ckpt(path, torch)
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        if hasattr(v, 'detach'):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _epoch(path, torch):
    ck, _ = _nap_ckpt(path, torch)
    return ck.get('epoch') if isinstance(ck, dict) else None


def ket_qua_co_dem(goc, cfg, ten_ckpt, ckpt_path, bo_list, toi_da_nhan, batch, device, torch, F, lam_moi):
    """Trả về {ten_bo: ket_qua}; dùng lại kết quả đã tính nếu checkpoint và cache không đổi."""
    sha = sha256_file(ckpt_path)[:16]
    dem_dir = goc / 'hoc_huan_luyen' / 'dem_ket_qua' / sha
    dem_dir.mkdir(parents=True, exist_ok=True)
    model = None
    res = {}
    for bo in bo_list:
        cache = goc / bo['cache']
        vt = dau_van_tay_cache(cache, bo['split'])
        # thiết bị nằm trong khóa: GPU (AMP) và CPU (fp32) lệch nhau ~0.001 ở corner F1, không được so lẫn
        f = dem_dir / f"{bo['ten']}_{bo['split']}_{vt}_n{toi_da_nhan or 'all'}_{device.type}.json"
        if f.exists() and not lam_moi:
            res[bo['ten']] = json.loads(f.read_text(encoding='utf-8'))
            continue
        if model is None:
            sys.path.insert(0, str(goc / 'v12_multi'))
            from model_v10 import load_v10_model
            model = load_v10_model(torch.load(ckpt_path, weights_only=True, map_location='cpu'), device=device)
            model.eval()
        t0 = time.monotonic()
        r = danh_gia_bo(model, device, cache, bo['split'], toi_da_nhan, batch, torch, F)
        r['checkpoint'] = str(ckpt_path)
        r['checkpoint_sha16'] = sha
        r['giay'] = round(time.monotonic() - t0, 1)
        f.write_text(json.dumps(r), encoding='utf-8')
        res[bo['ten']] = r
        print(f"  [{ten_ckpt}] {bo['ten']}: {r['so_anh']} ảnh, {len(r['nhan'])} nhãn, {r['giay']}s", flush=True)
    return res


def so_sanh(ref, moi, nguong, n_boot, seed=0):
    common, ia, ib = np.intersect1d(np.asarray(ref['nhan']), np.asarray(moi['nhan']), return_indices=True)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    out = {'so_nhan': int(len(common)), 'chi_so': {}, 'nhom_giam': []}
    for k in CHI_SO:
        a = np.asarray(ref[k])[ia]
        b = np.asarray(moi[k])[ib]
        d = b - a
        bm = d[boot_idx].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        san = nguong['san'].get(k, 0.0)
        if d.mean() < -san and hi < 0:
            kl = 'GIAM_THAT'
        elif d.mean() < -san:
            kl = 'co_the_giam'
        elif d.mean() > san and lo > 0:
            kl = 'tang_that'
        else:
            kl = 'on_dinh'
        out['chi_so'][k] = {'moc': float(a.mean()), 'moi': float(b.mean()), 'chenh': float(d.mean()),
                            'ci95': [float(lo), float(hi)], 'san': san, 'ket_luan': kl}
    san_nhom = nguong.get('san_theo_nhom', {}).get('mask_iou', 0.004)
    cats = np.asarray(ref['nhom'])[ia]
    a = np.asarray(ref['mask_iou'])[ia]
    b = np.asarray(moi['mask_iou'])[ib]
    for c in sorted(set(cats.tolist())):
        m = cats == c
        if m.sum() < 15:
            continue
        dc = float((b[m] - a[m]).mean())
        if dc < -san_nhom:
            out['nhom_giam'].append({'nhom': c, 'so_nhan': int(m.sum()), 'chenh_mask_iou': dc})
    out['nhom_giam'].sort(key=lambda r: r['chenh_mask_iou'])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--goc')
    ap.add_argument('--checkpoint', action='append', required=True, help='ten=duong_dan (lặp lại được)')
    ap.add_argument('--moc', help='checkpoint mốc; mặc định lấy moc_so_sanh trong cau_hinh.json')
    ap.add_argument('--bo', nargs='*', help='chỉ chạy các tập này (tên trong bo_kiem_hoi_quy)')
    ap.add_argument('--toi-da-nhan', type=int, default=0, help='lấy tối đa N nhãn mỗi tập (0 = tất cả)')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lam-moi', action='store_true', help='bỏ qua kết quả đã lưu đệm')
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()

    torch, F = _torch()
    goc = tim_goc(args.goc)
    cfg = doc_cau_hinh(goc)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print('CẢNH BÁO: đang chạy trên CPU, sẽ chậm. Nên dùng python_gpu trong cau_hinh.json.', flush=True)
    bo_list = [b for b in cfg['bo_kiem_hoi_quy'] if not args.bo or b['ten'] in args.bo]
    thieu = [b['ten'] for b in bo_list if not (goc / b['cache'] / f"{b['split']}_x.npy").exists()]
    if thieu:
        raise SystemExit(f'Thiếu cache cho các tập: {thieu}')

    moc_path = goc / (args.moc or cfg['moc_so_sanh']['checkpoint'])
    sha_ghi = cfg['moc_so_sanh'].get('sha256')
    if not args.moc and sha_ghi:
        sha_that = sha256_file(moc_path)
        if sha_that != sha_ghi:
            raise SystemExit(f'Mốc {moc_path} đã bị thay: sha256 {sha_that[:16]}… khác giá trị ghi trong '
                             f'cau_hinh.json ({sha_ghi[:16]}…). Không so với mốc trôi (BH-003). '
                             'Khôi phục file mốc, hoặc nếu cố ý đổi mốc thì sửa moc_so_sanh và ghi lý do.')
    print(f'Mốc: {moc_path}  | thiết bị: {device} | {len(bo_list)} tập', flush=True)
    ket_qua_moc = ket_qua_co_dem(goc, cfg, 'moc', moc_path, bo_list, args.toi_da_nhan, args.batch,
                                 device, torch, F, args.lam_moi)

    bao_cao = {'moc': str(moc_path), 'thiet_bi': str(device), 'toi_da_nhan': args.toi_da_nhan, 'checkpoint': {}}
    # BH-015: file khác nhau (metadata khác) nhưng trọng số có thể y hệt, vd run_v11_blur/best.pt = v10 ở epoch 0.
    van_tay = {'mốc': (dau_van_tay_trong_so(moc_path, torch), moc_path)}
    for spec in args.checkpoint:
        ten, _, p = spec.partition('=')
        ckpt = goc / p if p else goc / ten
        vt, ep = dau_van_tay_trong_so(ckpt, torch), _epoch(ckpt, torch)
        for ten2, (vt2, p2) in van_tay.items():
            if vt == vt2:
                print(f'CẢNH BÁO: {ten} ({ckpt}) có trọng số Y HỆT {ten2} ({p2}). Số đo của hai bản sẽ trùng nhau. '
                      'Thường do best.pt được lưu ở epoch 0 vì bộ chọn best không chấm trên tập mục tiêu.', flush=True)
        if ep == 0:
            print(f'CẢNH BÁO: {ten} được lưu ở epoch 0, có thể chưa học gì so với checkpoint xuất phát.', flush=True)
        van_tay[ten] = (vt, ckpt)
    co_giam = False
    for spec in args.checkpoint:
        ten, _, p = spec.partition('=')
        ckpt = goc / p if p else goc / ten
        kq = ket_qua_co_dem(goc, cfg, ten, ckpt, bo_list, args.toi_da_nhan, args.batch, device, torch, F, args.lam_moi)
        bao_cao['checkpoint'][ten] = {'duong_dan': str(ckpt), 'tap': {}}
        print(f'\n=== {ten}  so với mốc ===')
        print(f"{'tập':10s} {'chỉ số':20s} {'mốc':>8s} {'mới':>8s} {'chênh':>8s} {'CI95':>20s}  kết luận")
        for bo in bo_list:
            ss = so_sanh(ket_qua_moc[bo['ten']], kq[bo['ten']], cfg['nguong'], cfg['nguong'].get('so_lan_bootstrap', 1000))
            bao_cao['checkpoint'][ten]['tap'][bo['ten']] = ss
            for k, v in ss['chi_so'].items():
                co_giam |= v['ket_luan'] == 'GIAM_THAT'
                ci = f"[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]"
                print(f"{bo['ten']:10s} {k:20s} {v['moc']:8.4f} {v['moi']:8.4f} {v['chenh']:+8.4f} {ci:>20s}  {v['ket_luan']}")
            for g in ss['nhom_giam'][:5]:
                print(f"{'':10s}   nhóm giảm: {g['nhom']} ({g['so_nhan']} nhãn) {g['chenh_mask_iou']:+.4f}")
    bao_cao['co_giam_that'] = co_giam
    print('\nKẾT LUẬN:', 'CÓ tập/chỉ số GIẢM THẬT so với mốc -> không đạt cổng.' if co_giam
          else 'Không có chỉ số nào giảm thật so với mốc.')
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(bao_cao, ensure_ascii=False, indent=1), encoding='utf-8')
        print('Đã ghi', args.json)
    return 1 if co_giam else 0


if __name__ == '__main__':
    raise SystemExit(main())
