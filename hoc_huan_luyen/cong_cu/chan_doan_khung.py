"""Chẩn đoán điểm khựng (gãy 8-45°) trên trang SVG của một ca khóa: mỗi điểm nối khựng sinh ra ở tầng nào của hậu xử lý V13.

Chạy lại infer_v13.vectorize_image_v13 với các hàm trong chuỗi được bọc để ghi lại, cho từng đường bao:
- điểm góc mà detect_corners_v13 + unround_corner_points_poisson_v13 đặt (đầu mỗi mảnh);
- các đoạn TRƯỚC bước dọn (cleanup_contour_v13) và SAU bước dọn (= kết quả).
Rồi đổi tọa độ về trang (dời/thu như exporter_v13 và infer_v13) và xếp mỗi điểm khựng trên trang vào một loại:
  goc_bat   : trùng điểm góc do bước bắt góc đặt (bắt nhầm, hoặc góc thật nhưng bị bo trong ảnh gốc)
  tu_khop   : đã có ở kết quả khớp đường cong trước bước dọn (split_straight_and_fit / fit / smooth_refit)
  tu_don    : chỉ xuất hiện sau bước dọn
  fallback  : vùng dùng đường dự phòng legacy (không qua chuỗi V13)
kèm kiểu nối (L-C, C-L, C-C, L-L).
Dùng (env invsr_gpu):
  python hoc_huan_luyen/cong_cu/chan_doan_khung.py gemini_m8w7 moc=v12_multi/run_v12/best.pt
  python hoc_huan_luyen/cong_cu/chan_doan_khung.py sdasdascx moc=v12_multi/run_v12/best.pt --cau-hinh-xuat v6_multi/run_v6/export_config.json --json ra.json   (hậu xử lý cũ, không làm trơn)
Ghi chú 07/12/2026: trên mốc v12, mọi điểm khựng FR (33) và SDASDASCX (105) đều thuộc tu_khop/tu_don, không cái nào ở
điểm góc đã bắt; xem hoc_huan_luyen/bao_cao/noi_tron_2026-12-07.md.
"""
import argparse
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chay_ca_khoa as C  # noqa: E402  (đã thêm v12_multi, v13_multi vào sys.path)

import compact_curves_v13 as CC  # noqa: E402
import exporter_v13 as EX  # noqa: E402
import infer_v13 as INF  # noqa: E402
from exporter_v12 import _parse_svg_contours  # noqa: E402

NS = '{http://www.w3.org/2000/svg}'
S = {'attempts': None, 'contour': None, 'pending': None, 'region': [], 'page': []}


def _tt(q, cuoi):
    return C._tiep_tuyen(q, cuoi)


def noi_cua(segs):
    out = []
    for i, (op, q) in enumerate(segs):
        pop, pq = segs[i - 1]
        a, b = _tt(pq, True), _tt(q, False)
        out.append((float(q[0][0]), float(q[0][1]), float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))), f'{pop}-{op}'))
    return out


_orig_unround = CC.unround_corner_points_poisson_v13
_orig_cleanup = CC.cleanup_contour_v13
_orig_contour = CC.contour_segments_v13
_orig_f2s = EX.field_to_svg_v13
_orig_single = EX._export_single_region_v13
_orig_shift = EX._shift_path_d
_orig_scale = INF._scale_and_shift_path_d


def p_unround(ring, corners, delta):
    pieces = _orig_unround(ring, corners, delta)
    if S['contour'] is not None:
        S['contour']['goc'] = [np.asarray(p[0], float) for p in pieces]
        S['contour']['goc_ring'] = [np.asarray(ring[c], float) for c in corners]
    return pieces


def p_cleanup(segs, **kw):
    if S['contour'] is not None:
        S['contour']['tho'] = [(op, np.array(q, float)) for op, q in segs]
    return _orig_cleanup(segs, **kw)


def p_contour(points, *a, **kw):
    rec = {'goc': [], 'goc_ring': [], 'tho': None}
    S['contour'] = rec
    out = _orig_contour(points, *a, **kw)
    S['contour'] = None
    rec['cuoi'] = [(op, np.array(q, float)) for op, q in out] if out else []
    cp, nm, ow, oh = kw.get('corner_prob'), kw.get('nms_map'), kw.get('out_w'), kw.get('out_h')
    rec['xs'] = [CC._sample_prob_and_nms(cp, nm, q[0][0], q[0][1], ow, oh, radius=2) if cp is not None else (None, None)
                 for _, q in rec['cuoi']]
    if rec['tho'] is None:
        rec['tho'] = rec['cuoi']
    if S['attempts'] is not None and rec['cuoi']:
        S['attempts'][-1]['contours'].append(rec)
    return out


def p_f2s(field, *a, **kw):
    if S['attempts'] is not None:
        S['attempts'].append({'contours': []})
    svg, info = _orig_f2s(field, *a, **kw)
    if S['attempts'] is not None:
        S['attempts'][-1]['d'] = _d(svg)
    return svg, info


def _d(svg):
    p = ET.fromstring(svg).find('.//' + NS + 'path')
    return p.attrib.get('d', '').strip() if p is not None else ''


def p_single(sub_field, config, out_w, out_h, **kw):
    S['attempts'] = []
    svg, info = _orig_single(sub_field, config, out_w, out_h, **kw)
    d = _d(svg)
    chon = next((at for at in S['attempts'] if at.get('d') == d), None)
    S['attempts'] = None
    S['pending'] = {'contours': chon['contours'] if chon else None, 'fallback': chon is None or bool(info.get('legacy_fallback')),
                    'w': out_w, 'h': out_h, 'dx': 0.0, 'dy': 0.0}
    S['region'].append(S['pending'])
    return svg, info


def p_shift(d, dx, dy):
    if S['region']:
        S['region'][-1]['dx'], S['region'][-1]['dy'] = dx, dy
    return _orig_shift(d, dx, dy)


def p_scale(d, sx, sy, dx, dy):
    for r in S['region']:
        r['page'] = (sx, sy, dx, dy)
        S['page'].append(r)
    S['region'] = []
    return _orig_scale(d, sx, sy, dx, dy)



TK = {}
_orig_ltn = CC.lam_tron_noi


def p_ltn(segs, *a, **kw):
    out, tk = _orig_ltn(segs, *a, **kw)
    for k, v in tk.items():
        TK[k] = TK.get(k, 0) + v
    return out, tk


CC.lam_tron_noi = p_ltn
CC.unround_corner_points_poisson_v13 = p_unround
CC.cleanup_contour_v13 = p_cleanup
CC.contour_segments_v13 = p_contour
EX.field_to_svg_v13 = p_f2s
EX._export_single_region_v13 = p_single
EX._shift_path_d = p_shift
INF._scale_and_shift_path_d = p_scale


def ve_trang(r, xy):
    sx, sy, dx, dy = r['page']
    return np.array([(xy[0] + r['dx']) * sx + dx, (xy[1] + r['dy']) * sy + dy])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ca')
    ap.add_argument('ckpt')
    ap.add_argument('--json', type=Path)
    ap.add_argument('--cau-hinh-xuat', type=Path,
                    help='file cấu hình xuất (mặc định như chay_ca_khoa: v13_multi/export_config_noi_tron.json)')
    a = ap.parse_args()
    import torch
    from PIL import Image
    from model_v10 import load_v10_model
    ten, p = a.ckpt.split('=', 1)
    cfg = json.loads((C.GOC / 'hoc_huan_luyen' / 'ca_khoa.json').read_text(encoding='utf-8'))
    ca = next(c for c in cfg['ca'] if c['id'] == a.ca)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_v10_model(torch.load(C.GOC / p, weights_only=True, map_location='cpu'), device=dev)
    chx = C.CAU_HINH_XUAT
    if a.cau_hinh_xuat:
        chx = a.cau_hinh_xuat if a.cau_hinh_xuat.is_absolute() else C.GOC / a.cau_hinh_xuat
    config = json.loads(chx.read_text(encoding='utf-8'))
    with Image.open(C.anh_nguon(ca)) as im:
        page_svg, _, info = INF.vectorize_image_v13(model, dev, im, config)

    # điểm nối trên trang, đúng cách của chay_ca_khoa
    with tempfile.NamedTemporaryFile('w', suffix='.svg', delete=False, encoding='utf-8') as f:
        f.write(page_svg)
    J, _ = C.phan_tich(Path(f.name))
    Path(f.name).unlink(missing_ok=True)
    # điểm nối đã ghi, đổi về trang
    ghi, goc_pts, fb_boxes = [], [], []
    for r in S['page']:
        if r['contours'] is None or r['fallback']:
            a0 = ve_trang(r, (0, 0))
            a1 = ve_trang(r, (r['w'], r['h']))
            fb_boxes.append((a0[0], a0[1], a1[0], a1[1]))
            continue
        for c in r['contours']:
            goc = [ve_trang(r, g) for g in c['goc']]
            goc_pts.extend(goc)
            tho = [(ve_trang(r, (x, y)), ang, k) for x, y, ang, k in noi_cua(c['tho'])]
            for (x, y, ang, kieu), (pr, nm) in zip(noi_cua(c['cuoi']), c['xs']):
                P = ve_trang(r, (x, y))
                dg = min((np.linalg.norm(P - g) for g in goc), default=99.0)
                cung_tho = [t for t in tho if np.linalg.norm(t[0] - P) <= 0.6]
                ghi.append({'xy': P, 'goc_do': ang, 'kieu': kieu, 'cach_goc': dg,
                            'tho_do': max((t[1] for t in cung_tho), default=None), 'xs': pr, 'nms': nm})
    G = np.array([g['xy'] for g in ghi]) if ghi else np.zeros((0, 2))
    dem, ds = {}, []
    for x, y, ang in J:
        if not (8 < ang < 45):
            continue
        k = None
        if len(G):
            dd = np.hypot(G[:, 0] - x, G[:, 1] - y)
            i = int(dd.argmin())
            if dd[i] <= 0.05:
                g = ghi[i]
                if g['cach_goc'] <= 0.6:
                    loai = 'goc_bat'
                elif g['tho_do'] is not None and g['tho_do'] > 6:
                    loai = 'tu_khop'
                else:
                    loai = 'tu_don'
                k = f"{loai}|{g['kieu']}"
        if k is None:
            k = 'fallback' if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in fb_boxes) else 'khong_khop'
        dem[k] = dem.get(k, 0) + 1
        g = ghi[i] if k not in ('fallback', 'khong_khop') else {}
        ds.append({'x': float(x), 'y': float(y), 'do': float(ang), 'loai': k,
                   'xs': None if g.get('xs') is None else float(g['xs']), 'nms': None if g.get('nms') is None else float(g['nms'])})
    tong = sum(dem.values())
    print(f'{a.ca} [{ten}, {chx.name}]: {len(J)} điểm nối, {tong} khựng (8-45°), {len(goc_pts)} điểm góc do bước bắt góc đặt, '
          f'{len(fb_boxes)} vùng fallback')
    for k, v in sorted(dem.items(), key=lambda kv: -kv[1]):
        print(f'  {k:22s} {v}')
    if TK:
        print('  thống kê làm trơn (mọi lần thử):', TK)
    con = np.array([k['do'] for k in ds if not k['loai'].endswith('L-L')])
    print('  còn lại (không L-L) theo độ gãy 8-15/15-25/25-30/30-45:', np.histogram(con, [8, 15, 25, 30, 45])[0].tolist())
    if a.json:
        a.json.write_text(json.dumps({'ca': a.ca, 'ckpt': p, 'cau_hinh_xuat': str(chx), 'dem': dem, 'lam_tron': TK,
                                      'khung': ds}, ensure_ascii=False, indent=1),
                          encoding='utf-8')


if __name__ == '__main__':
    main()
