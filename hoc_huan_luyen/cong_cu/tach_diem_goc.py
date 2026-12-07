"""Tách điểm bắt góc (corner_peak_nms_f1) thành phần: bắn thừa hay bắn sót, và thử hiệu chỉnh mức tự tin.

Vì sao cần (BH-019): corner F1 của một checkpoint mới tụt trên tập cũ chưa chắc là "quên". V14 (07/12/2026) tụt corner F1
trên v8/v9/v11_blur vì corner head bắn THỪA khoảng 9% đỉnh (bắt được nhiều góc thật hơn mốc, nhưng độ chính xác giảm),
và hiện tượng có ngay từ epoch 1; ôn thêm ảnh cũ không gỡ được. Trước khi kết luận quên, chạy công cụ này.

Cho từng checkpoint (kể cả mốc), từng tập trong bo_kiem_hoi_quy (hoặc --bo), từng độ lệch b cộng vào logit góc:
- F1 theo nhãn (đúng cách của kiem_hoi_quy.py) và kết luận so với mốc ở b=0 (GIAM_THAT / co_the_giam / tang_that);
- số đỉnh bắn ra (tỉ lệ so với mốc), độ chính xác (đỉnh trúng / đỉnh bắn), độ bắt được (góc thật có đỉnh gần / góc thật).
b < 0 là bớt tự tin. Chỉ chọn b theo TỈ LỆ SỐ ĐỈNH trên tập cũ so với mốc, không theo F1 của chính tập cổng
(chọn theo F1 là tối ưu trên chính tập dùng để chấm). Hiệu chỉnh xong phải đo lại SVG (do_svg.py) và ca khóa
(chay_ca_khoa.py): hậu xử lý V13 dùng xác suất góc ở nhiều ngưỡng (0,03 / 0,07 / 0,18 / 0,22 / 0,34).
Mã thoát luôn 0 (công cụ chẩn đoán, không phải cổng).

Chạy (env invsr_gpu):
  python hoc_huan_luyen/cong_cu/tach_diem_goc.py --checkpoint v14b=v14_multi/run_v14b/ep_08.pt --bo v8 v9 v11_blur
  python hoc_huan_luyen/cong_cu/tach_diem_goc.py --checkpoint v14b=... --lech 0 -0.2 -0.4 -0.6 --json ra.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parents[2]
for _p in (GOC / '.claude' / 'skills' / 'glyph-huan-luyen-hoc' / 'scripts', GOC / 'v12_multi'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
KH = {'GIAM_THAT': '!', 'co_the_giam': '?', 'tang_that': '+', 'on_dinh': ' '}


def do_mot(model, cache, split, lech, torch, F, K, dev):
    li_all, idx, _ = K.chon_anh(cache, split, 0)
    x_mm = np.load(cache / f'{split}_x.npy', mmap_mode='r')
    yw_mm = np.load(cache / f'{split}_yw.npy', mmap_mode='r')
    rows = {b: [] for b in lech}
    with torch.inference_mode():
        for s in range(0, len(li_all), 32):
            li = li_all[s:s + 32]
            x = torch.from_numpy(np.asarray(x_mm[li], dtype=np.float32)).to(dev)
            cmap = torch.from_numpy(np.asarray(yw_mm[idx[li]], dtype=np.float32)).to(dev)[:, 1:2]
            with torch.amp.autocast('cuda', enabled=dev.type == 'cuda'):
                _, clogit = model(x)
            gt_peak = (cmap >= F.max_pool2d(cmap, 3, stride=1, padding=1) - 1e-6) & (cmap >= 0.42)
            gt_band = F.max_pool2d(gt_peak.float(), 5, stride=1, padding=2) > 0.5
            ngt = gt_peak.sum((1, 2, 3)).float()
            for b in lech:
                prob = torch.sigmoid(clogit.float() + b)
                is_peak = (prob >= F.max_pool2d(prob, 3, stride=1, padding=1) - 1e-6) & (prob >= 0.42)
                pr_band = F.max_pool2d(is_peak.float(), 5, stride=1, padding=2) > 0.5
                npk = is_peak.sum((1, 2, 3)).float()
                tp = (is_peak & gt_band).sum((1, 2, 3)).float()
                hit = (gt_peak & pr_band).sum((1, 2, 3)).float()
                f1 = torch.where(ngt > 0, (2 * tp / (npk + ngt).clamp_min(1)).clamp_max(1),
                                 torch.where(npk == 0, torch.ones_like(tp), torch.zeros_like(tp)))
                rows[b].append(torch.stack([npk, ngt, tp, hit, f1], 1).cpu().numpy())
    nhan = idx[li_all]
    uniq, inv = np.unique(nhan, return_inverse=True)
    out = {}
    for b in lech:
        a = np.concatenate(rows[b])
        npk, ngt, tp, hit, f1 = a.T
        out[b] = {'nhan': uniq.tolist(), 'f1_nhan': (np.bincount(inv, weights=f1) / np.bincount(inv)).tolist(),
                  'dinh': float(npk.sum()), 'goc_that': float(ngt.sum()),
                  'chinh_xac': float(tp.sum() / max(1.0, npk.sum())), 'bat_duoc': float(hit.sum() / max(1.0, ngt.sum()))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', action='append', required=True, help='ten=duong_dan (lặp lại được)')
    ap.add_argument('--moc', help='mặc định moc_so_sanh trong cau_hinh.json')
    ap.add_argument('--bo', nargs='*', help='tên tập trong bo_kiem_hoi_quy (mặc định: tất cả)')
    ap.add_argument('--lech', nargs='*', type=float, default=[0.0], help='các độ lệch cộng vào logit góc, vd 0 -0.2 -0.4')
    ap.add_argument('--json', type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')

    import torch
    from torch.nn import functional as F
    import kiem_hoi_quy as K
    from model_v10 import load_v10_model
    cfg = K.doc_cau_hinh(GOC)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bo_list = [b for b in cfg['bo_kiem_hoi_quy'] if not a.bo or b['ten'] in a.bo]
    lech = sorted(set(a.lech) | {0.0}, reverse=True)
    ds = [('mốc', a.moc or cfg['moc_so_sanh']['checkpoint'])] + [tuple(s.split('=', 1)) for s in a.checkpoint]
    kq = {}
    for ten, p in ds:
        model = load_v10_model(torch.load(GOC / p, weights_only=True, map_location='cpu'), device=dev).eval()
        for bo in bo_list:
            kq[(ten, bo['ten'])] = do_mot(model, GOC / bo['cache'], bo['split'], lech if ten != 'mốc' else [0.0],
                                          torch, F, K, dev)
        print(f'  đã đo {ten}', flush=True)

    bao_cao = {'moc': ds[0][1], 'lech': lech, 'ket_qua': {}}
    for ten, p in ds[1:]:
        print(f'\n=== {ten} ({p}) so với mốc; F1 theo nhãn; ! giảm thật, ? có thể giảm, + tăng thật')
        print(f"{'tập':12s} {'b':>5s} {'F1 chênh':>10s} {'đỉnh/mốc':>9s} {'chính xác':>16s} {'bắt được':>16s}")
        for bo in bo_list:
            m = kq[('mốc', bo['ten'])][0.0]
            for b in lech:
                r = kq[(ten, bo['ten'])][b]
                ref = {'nhan': m['nhan'], 'nhom': ['x'] * len(m['nhan']), 'mask_iou': [0.0] * len(m['nhan']),
                       'thin_gap_iou': [0.0] * len(m['nhan']), 'corner_peak_nms_f1': m['f1_nhan']}
                moi = dict(ref, nhan=r['nhan'], corner_peak_nms_f1=r['f1_nhan'])
                v = K.so_sanh(ref, moi, cfg['nguong'], cfg['nguong'].get('so_lan_bootstrap', 1000))['chi_so']['corner_peak_nms_f1']
                ti_le = r['dinh'] / max(1.0, m['dinh'])
                print(f"{bo['ten']:12s} {b:5.2f} {v['chenh']:+9.4f}{KH[v['ket_luan']]} {ti_le:9.3f} "
                      f"{m['chinh_xac']:7.4f}->{r['chinh_xac']:.4f} {m['bat_duoc']:7.4f}->{r['bat_duoc']:.4f}")
                bao_cao['ket_qua'].setdefault(ten, {}).setdefault(bo['ten'], {})[str(b)] = {
                    'chenh_f1': v['chenh'], 'ci95': v['ci95'], 'ket_luan': v['ket_luan'], 'ti_le_dinh': ti_le,
                    'chinh_xac': [m['chinh_xac'], r['chinh_xac']], 'bat_duoc': [m['bat_duoc'], r['bat_duoc']]}
    if a.json:
        a.json.write_text(json.dumps(bao_cao, ensure_ascii=False, indent=1), encoding='utf-8')
        print('Đã ghi', a.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
