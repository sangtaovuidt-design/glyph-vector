"""Đo trên SVG CUỐI (BH-005, BH-009): model + hậu xử lý V13 (export_v13), so checkpoint với MỐC theo cặp nhãn.

Điểm pixel đã bão hòa; cái người dùng thấy là SVG. Công cụ này lấy N nhãn mỗi tập (cùng cách chọn với kiem_hoi_quy.py:
seed 0, ảnh đầu tiên của mỗi nhãn), chạy đúng chuỗi của v13_multi/evaluate_v13.py (export_v13 + render + compare +
topology) và báo cho từng tập:
- iou, sai lệch biên trung bình (px), p99 sai lệch biên (px): chênh so với mốc + khoảng tin cậy 95% (bootstrap cặp đôi);
- số ảnh fallback (legacy_fallback), lỗi tay nắm Bézier (handle_triangle_violations), số ảnh đúng topology;
- topology: số nhãn mốc đúng mà mới sai, và ngược lại.
Kết luận 'kem_that'/'tot_that' chỉ dựa trên khoảng tin cậy (chưa có sàn đã hiệu chỉnh cho số SVG; xem BH-017).

Lưu đệm theo sha256 checkpoint + dấu vân tay cache + dấu vân tay MÃ NGUỒN hậu xử lý (mọi file .py của dự án mà
exporter_v13 nạp, và export_config.json), nên đổi hậu xử lý thì tự đo lại, và hai checkpoint luôn được so trên cùng
một bộ hậu xử lý.

Chạy (env invsr_gpu, cần GPU như kiem_hoi_quy):
  python hoc_huan_luyen/cong_cu/do_svg.py --checkpoint geoprim=v13_multi/run_v13_geoprim/best.pt
  python hoc_huan_luyen/cong_cu/do_svg.py --checkpoint a=... --checkpoint b=... --bo v11_blur negfonts_r2 --so-nhan 80
  python hoc_huan_luyen/cong_cu/do_svg.py --checkpoint moi=... --split test --json hoc_huan_luyen/bao_cao/svg_moi.json
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parents[2]
for _p in (GOC / '.claude' / 'skills' / 'glyph-huan-luyen-hoc' / 'scripts', GOC / 'v12_multi', GOC / 'v13_multi'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
# cấu hình xuất mặc định = hậu xử lý đang dùng, như infer_v13.py / evaluate_v13.py (từ 07/12/2026: v6 + làm trơn
# điểm nối). Hậu xử lý cũ: --cau-hinh-xuat v6_multi/run_v6/export_config.json
CAU_HINH_XUAT = GOC / 'v13_multi' / 'export_config_noi_tron.json'
PHIEN_BAN_DO = 1  # tăng khi đổi cách đo từng mẫu trong _xu_ly (nằm trong khóa lưu đệm)
TAP_MAC_DINH = ('v8', 'v9', 'v11_blur', 'v12', 'cyrpack_r2', 'embassy_r2', 'knockout_r2', 'negfonts_r2')
LIEN_TUC = (('iou', +1), ('tb_px', -1), ('p99_px', -1))  # (chỉ số, chiều tốt: +1 cao là tốt, -1 thấp là tốt)

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8')
    except Exception:  # noqa: BLE001
        pass


def _xu_ly(task):
    """Một mẫu: field + corner prob -> SVG -> ảnh -> số đo. Chạy trong tiến trình con."""
    from PIL import Image
    from exporter_v13 import export_v13
    from metrics import compare, render, topology
    nhan, nhom, field, cprob, config, target, luu = task
    svg, info = export_v13(field, config, corner_prob=cprob)
    anh = render(svg)
    tgt = Image.fromarray(target, mode='L')
    m = compare(anh, tgt)
    if luu is not None:
        luu.parent.mkdir(parents=True, exist_ok=True)
        luu.write_text(svg, encoding='utf-8')
    return {'nhan': int(nhan), 'nhom': nhom, 'iou': m['iou'], 'tb_px': m['mean_boundary_distance_px'],
            'p99_px': m['boundary_distance_p99_px'], 'fallback': bool(info['legacy_fallback']),
            'tay_nam': int(info.get('handle_triangle_violations', 0)), 'topo_dung': topology(anh) == topology(tgt),
            'diem_neo': int(info['anchor_points'])}


def van_tay_hau_xu_ly(cau_hinh_xuat=CAU_HINH_XUAT):
    """sha256 nội dung mọi file .py trong dự án mà exporter_v13 + metrics nạp, cộng file cấu hình xuất."""
    import exporter_v13  # noqa: F401
    import metrics  # noqa: F401
    tep = set()
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if not f or not Path(f).is_absolute():  # vd torch._classes khai __file__ tương đối, không có file thật
            continue
        p = Path(f).resolve()
        if p.suffix == '.py' and p.exists() and p.is_relative_to(GOC) and '.claude' not in p.parts \
                and 'cong_cu' not in p.parts:
            tep.add(p)
    tep = sorted(tep)
    h = hashlib.sha256()
    for p in tep + [Path(cau_hinh_xuat)]:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12], [str(p.relative_to(GOC)) for p in tep]


def chon_nhan(cache, split, so_nhan, seed=0):
    idx = np.load(cache / f'{split}_indices.npy')
    nhan = np.unique(idx)
    if so_nhan and so_nhan < len(nhan):
        nhan = np.sort(np.random.default_rng(seed).choice(nhan, size=so_nhan, replace=False))
    dau = {}
    for li, n in enumerate(idx):
        dau.setdefault(int(n), li)
    cats_p = cache / f'{split}_cats.json'
    cats = json.loads(cats_p.read_text(encoding='utf-8')) if cats_p.exists() else [split] * len(idx)
    return [(int(n), dau[int(n)], cats[dau[int(n)]]) for n in nhan]


def do_mot_bo(model, device, cache, split, so_nhan, config, workers, thu_muc_svg, torch):
    chon = chon_nhan(cache, split, so_nhan)
    x = np.load(cache / f'{split}_x.npy', mmap_mode='r')
    yw = np.load(cache / f'{split}_yw.npy', mmap_mode='r')
    tasks = []
    with torch.inference_mode():
        for s in range(0, len(chon), 32):
            lo = chon[s:s + 32]
            bx = torch.from_numpy(np.asarray(x[[li for _, li, _ in lo]], dtype=np.float32)).to(device)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                sdf, clogit = model(bx)
            f = sdf[:, 0].float().cpu().numpy()
            c = torch.sigmoid(clogit[:, 0].float()).cpu().numpy()
            for j, (n, _, cat) in enumerate(lo):
                tgt = np.where(np.asarray(yw[n, 0], dtype=np.float32) > 0, 0, 255).astype(np.uint8)
                luu = (thu_muc_svg / f'{cat}_{n:05d}.svg') if thu_muc_svg is not None and s + j < 24 else None
                tasks.append((n, cat, f[j], c[j], config, tgt, luu))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        return list(pool.map(_xu_ly, tasks, chunksize=4))


def do_co_dem(ten, ckpt, bo_list, so_nhan, split_ep, config, vt_hxl, workers, device, torch, lam_moi, luu_svg):
    from _chung import dau_van_tay_cache, sha256_file
    sha = sha256_file(ckpt)[:16]
    dem = GOC / 'hoc_huan_luyen' / 'dem_ket_qua' / sha
    dem.mkdir(parents=True, exist_ok=True)
    model, res = None, {}
    for bo in bo_list:
        split = split_ep or bo['split']
        cache = GOC / bo['cache']
        f = dem / (f"svg_{bo['ten']}_{split}_{dau_van_tay_cache(cache, split)}_n{so_nhan}_hxl{vt_hxl}"
                   f"_do{PHIEN_BAN_DO}_{device.type}.json")
        if f.exists() and not lam_moi:
            res[bo['ten']] = json.loads(f.read_text(encoding='utf-8'))
            continue
        if model is None:
            from model_v10 import load_v10_model
            model = load_v10_model(torch.load(ckpt, weights_only=True, map_location='cpu'), device=device)
            model.eval()
        t0 = time.monotonic()
        thu_muc = (GOC / 'hoc_huan_luyen' / 'dem_ket_qua' / 'svg_mau' / ten / f"{bo['ten']}_{split}") if luu_svg else None
        mau = do_mot_bo(model, device, cache, split, so_nhan, config, workers, thu_muc, torch)
        r = {'checkpoint': str(ckpt), 'sha16': sha, 'split': split, 'hau_xu_ly': vt_hxl, 'mau': mau,
             'giay': round(time.monotonic() - t0, 1)}
        f.write_text(json.dumps(r), encoding='utf-8')
        res[bo['ten']] = r
        print(f"  [{ten}] {bo['ten']}/{split}: {len(mau)} SVG, {r['giay']}s", flush=True)
    return res


def _ci(d, n_boot, rng):
    bm = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return [float(v) for v in np.percentile(bm, [2.5, 97.5])]


def so_sanh_svg(ref, moi, n_boot=1000, seed=0):
    a = {m['nhan']: m for m in ref['mau']}
    b = {m['nhan']: m for m in moi['mau']}
    chung = sorted(set(a) & set(b))
    rng = np.random.default_rng(seed)
    out = {'so_nhan': len(chung), 'chi_so': {}, 'dem': {}}
    for k, chieu in LIEN_TUC:
        x = np.array([a[n][k] for n in chung])
        y = np.array([b[n][k] for n in chung])
        d = y - x
        lo, hi = _ci(d, n_boot, rng)
        tot = (lo > 0) if chieu > 0 else (hi < 0)
        kem = (hi < 0) if chieu > 0 else (lo > 0)
        out['chi_so'][k] = {'moc': float(x.mean()), 'moi': float(y.mean()), 'chenh': float(d.mean()), 'ci95': [lo, hi],
                            'ket_luan': 'tot_that' if tot else 'kem_that' if kem else 'on_dinh'}
        out['chi_so'][k]['trung_vi_moc'] = float(np.median(x))
        out['chi_so'][k]['trung_vi_moi'] = float(np.median(y))
    for k in ('fallback', 'tay_nam', 'topo_dung'):
        out['dem'][k] = {'moc': int(sum(a[n][k] for n in chung)), 'moi': int(sum(b[n][k] for n in chung))}
    # ảnh hỏng hẳn (vd SVG rỗng: compare trả sai lệch 256 px) làm méo trung bình; đếm riêng
    out['dem']['hong'] = {'moc': int(sum(a[n]['iou'] < 0.5 for n in chung)), 'moi': int(sum(b[n]['iou'] < 0.5 for n in chung))}
    out['dem']['topo_moi_sai_moc_dung'] = int(sum(a[n]['topo_dung'] and not b[n]['topo_dung'] for n in chung))
    out['dem']['topo_moi_dung_moc_sai'] = int(sum(b[n]['topo_dung'] and not a[n]['topo_dung'] for n in chung))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', action='append', required=True, help='ten=duong_dan (lặp lại được)')
    ap.add_argument('--moc', help='mặc định moc_so_sanh trong cau_hinh.json')
    ap.add_argument('--bo', nargs='*', default=list(TAP_MAC_DINH), help='tên tập trong bo_kiem_hoi_quy')
    ap.add_argument('--split', help='đo trên split này thay cho split trong cấu hình (vd test để nghiệm thu)')
    ap.add_argument('--so-nhan', type=int, default=50)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--luu-svg', action='store_true', help='lưu 24 SVG đầu mỗi tập vào dem_ket_qua/svg_mau để xem')
    ap.add_argument('--lam-moi', action='store_true')
    ap.add_argument('--json', type=Path)
    ap.add_argument('--cau-hinh-xuat', type=Path, default=CAU_HINH_XUAT,
                    help='file cấu hình xuất cho các checkpoint (mặc định v13_multi/export_config_noi_tron.json; '
                         'hậu xử lý cũ: v6_multi/run_v6/export_config.json)')
    ap.add_argument('--cau-hinh-xuat-moc', type=Path,
                    help='file cấu hình xuất cho MỐC (mặc định như --cau-hinh-xuat). Đặt khác để so hai bộ hậu xử lý '
                         'trên cùng checkpoint, theo cặp nhãn')
    a = ap.parse_args()

    import torch
    from _chung import doc_cau_hinh, sha256_file
    cfg = doc_cau_hinh(GOC)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bo_list = [b for b in cfg['bo_kiem_hoi_quy'] if b['ten'] in a.bo]
    if len(bo_list) != len(a.bo):
        raise SystemExit(f"Tập không có trong bo_kiem_hoi_quy: {sorted(set(a.bo) - {b['ten'] for b in bo_list})}")
    moc = GOC / (a.moc or cfg['moc_so_sanh']['checkpoint'])
    if not a.moc and sha256_file(moc) != cfg['moc_so_sanh']['sha256']:
        raise SystemExit(f'Mốc {moc} đã bị thay (BH-003).')
    chx = a.cau_hinh_xuat if a.cau_hinh_xuat.is_absolute() else GOC / a.cau_hinh_xuat
    chx_moc = a.cau_hinh_xuat_moc or chx
    chx_moc = chx_moc if chx_moc.is_absolute() else GOC / chx_moc
    config = json.loads(chx.read_text(encoding='utf-8'))
    config_moc = json.loads(chx_moc.read_text(encoding='utf-8'))
    vt_hxl, tep_hxl = van_tay_hau_xu_ly(chx)
    vt_hxl_moc = van_tay_hau_xu_ly(chx_moc)[0]
    if chx_moc != chx:
        print(f'Mốc dùng cấu hình xuất {chx_moc} (hậu xử lý {vt_hxl_moc}); checkpoint dùng {chx}', flush=True)
    print(f'Mốc: {moc} | {device} | hậu xử lý {vt_hxl} ({len(tep_hxl)} file) | {a.so_nhan} nhãn mỗi tập', flush=True)
    kq_moc = do_co_dem('moc', moc, bo_list, a.so_nhan, a.split, config_moc, vt_hxl_moc, a.workers, device, torch, a.lam_moi,
                       a.luu_svg)
    bao_cao = {'moc': str(moc), 'hau_xu_ly': {'van_tay': vt_hxl, 'tep': tep_hxl, 'cau_hinh_xuat': str(chx),
                                             'van_tay_moc': vt_hxl_moc, 'cau_hinh_xuat_moc': str(chx_moc)},
               'so_nhan': a.so_nhan,
               'split': a.split or 'theo cấu hình', 'checkpoint': {}}
    for spec in a.checkpoint:
        ten, _, p = spec.partition('=')
        ckpt = GOC / p
        kq = do_co_dem(ten, ckpt, bo_list, a.so_nhan, a.split, config, vt_hxl, a.workers, device, torch, a.lam_moi,
                       a.luu_svg)
        bao_cao['checkpoint'][ten] = {'duong_dan': str(ckpt), 'tap': {}}
        print(f'\n=== {ten} so với mốc, trên SVG cuối ===')
        print(f"{'tập':12s} {'iou':>16s} {'tb_px':>16s} {'p99_px':>16s} p99 trung vị  hỏng  fallback  tay_nắm  "
              "topo đúng (mới sai/mới đúng)")
        for bo in bo_list:
            ss = so_sanh_svg(kq_moc[bo['ten']], kq[bo['ten']])
            bao_cao['checkpoint'][ten]['tap'][bo['ten']] = ss
            o = []
            for k, _ in LIEN_TUC:
                v = ss['chi_so'][k]
                dau = {'tot_that': '+', 'kem_that': '!', 'on_dinh': ' '}[v['ket_luan']]
                o.append(f"{v['moi']:7.4f}({v['chenh']:+.4f}){dau}")
            d = ss['dem']
            p99 = ss['chi_so']['p99_px']
            print(f"{bo['ten']:12s} {' '.join(o)} {p99['trung_vi_moc']:5.2f}->{p99['trung_vi_moi']:<5.2f} "
                  f"{d['hong']['moc']:>2d}->{d['hong']['moi']:<2d} {d['fallback']['moc']:>3d}->{d['fallback']['moi']:<3d} "
                  f"{d['tay_nam']['moc']:>3d}->{d['tay_nam']['moi']:<4d} {d['topo_dung']['moc']:>3d}->{d['topo_dung']['moi']:<3d}"
                  f" ({d['topo_moi_sai_moc_dung']}/{d['topo_moi_dung_moc_sai']})")
    print("\nDấu: '+' tốt hơn mốc thật (khoảng tin cậy không chứa 0), '!' kém hơn mốc thật. Chưa có sàn đã hiệu chỉnh.")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(bao_cao, ensure_ascii=False, indent=1), encoding='utf-8')
        print('Đã ghi', a.json)


if __name__ == '__main__':
    main()
