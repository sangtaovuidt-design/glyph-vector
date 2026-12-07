"""Chạy các ca khóa (ảnh thật của người dùng) cho một hay nhiều checkpoint, chấm từng vùng kiểm, xuất ảnh so cạnh nhau.

Ca và vùng kiểm khai báo ở hoc_huan_luyen/ca_khoa.json (tọa độ pixel ảnh gốc). Với mỗi checkpoint, công cụ chạy đúng
v13_multi/infer_v13.vectorize_image_v13 (hậu xử lý V13) trên ảnh gốc, lưu SVG trang vào dem_ket_qua/ca_khoa (đệm theo
sha256 checkpoint + dấu vân tay mã nguồn hậu xử lý + sha256 ảnh), rồi:
- tính độ gãy tiếp tuyến ở MỌI điểm nối của đường bao (cách đo của outputs/Gemini_m8w7_qc/qc_corners.py);
- chấm từng vùng kiểm theo loại (muot / thang_va_goc / bo / con_nhon, xem ca_khoa.json);
- đếm toàn trang: số đoạn, số điểm nối 'khựng' (gãy 8–45°: không liền mạch mà cũng không phải góc rõ), lỗi tay nắm,
  thành phần phải fallback;
- xuất ảnh: mỗi vùng kiểm một hàng (ảnh gốc | từng bản), khoanh đỏ điểm nối làm trượt; ca chưa có vùng kiểm thì xuất
  cả trang thu nhỏ để xem bằng mắt.
Đạt mọi phép kiểm KHÔNG đủ để coi ca là đã sửa: người dùng phải xem và đồng ý (SKILL.md mục C.5).

Chạy (env invsr_gpu):
  python hoc_huan_luyen/cong_cu/chay_ca_khoa.py --checkpoint geoprim=v13_multi/run_v13_geoprim/best.pt
  python hoc_huan_luyen/cong_cu/chay_ca_khoa.py --checkpoint moc=v12_multi/run_v12/best.pt --checkpoint v14=v14_multi/run_v14/best.pt
  python hoc_huan_luyen/cong_cu/chay_ca_khoa.py --svg v12emb=gemini_m8w7:outputs/Gemini_m8w7_v12/Gemini_m8w7_v12_embassy_page.svg
Mã thoát 1 nếu có phép kiểm trượt.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

GOC = Path(__file__).resolve().parents[2]
if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')
for _p in (GOC / 'v12_multi', GOC / 'v13_multi'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
NS = '{http://www.w3.org/2000/svg}'
DEM = GOC / 'hoc_huan_luyen' / 'dem_ket_qua' / 'ca_khoa'
# mặc định = hậu xử lý đang dùng, như infer_v13.py (từ 07/12/2026: v6 + làm trơn điểm nối); đổi bằng --cau-hinh-xuat
CAU_HINH_XUAT = GOC / 'v13_multi' / 'export_config_noi_tron.json'
ANH_CHEP = GOC / 'hoc_huan_luyen' / 'ca_khoa_anh'  # bản chép ảnh nguồn (gitignore), phòng khi Downloads bị dọn

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8')
    except Exception:  # noqa: BLE001
        pass


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def anh_nguon(ca):
    """Đường dẫn ảnh đúng sha256: ảnh gốc, hoặc bản chép trong hoc_huan_luyen/ca_khoa_anh."""
    goc = Path(ca['anh'])
    chep = ANH_CHEP / goc.name
    for p in (goc, chep):
        if p.exists() and _sha(p) == ca['sha256']:
            if p == goc and not chep.exists():
                ANH_CHEP.mkdir(parents=True, exist_ok=True)
                shutil.copy2(goc, chep)
            return p
    raise SystemExit(f"{ca['id']}: không tìm thấy ảnh đúng sha256 ({goc} hoặc {chep}).")


def van_tay_hau_xu_ly(cau_hinh=None):
    import infer_v13  # noqa: F401
    tep = set()
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if not f or not Path(f).is_absolute():
            continue
        p = Path(f).resolve()
        if p.suffix == '.py' and p.exists() and p.is_relative_to(GOC) and '.claude' not in p.parts \
                and 'cong_cu' not in p.parts:
            tep.add(p)
    h = hashlib.sha256()
    for p in sorted(tep) + [Path(cau_hinh or CAU_HINH_XUAT)]:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def svg_tu_checkpoint(ten, ckpt, ca, anh, vt_hxl, cache_model, cau_hinh=None):
    """Chạy infer_v13 (có đệm). Trả về (đường dẫn svg trang, info)."""
    sha_ck = _sha(ckpt)[:16]
    d = DEM / f'{sha_ck}_hxl{vt_hxl}'
    svg_p, info_p = d / f"{ca['id']}_page.svg", d / f"{ca['id']}.json"
    if svg_p.exists() and info_p.exists():
        return svg_p, json.loads(info_p.read_text(encoding='utf-8'))
    import torch
    from infer_v13 import vectorize_image_v13
    from model_v10 import load_v10_model
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if ckpt not in cache_model:
        cache_model[ckpt] = load_v10_model(torch.load(ckpt, weights_only=True, map_location='cpu'), device=dev)
    config = json.loads(Path(cau_hinh or CAU_HINH_XUAT).read_text(encoding='utf-8'))
    with Image.open(anh) as im:
        page_svg, _, info = vectorize_image_v13(cache_model[ckpt], dev, im, config)
    d.mkdir(parents=True, exist_ok=True)
    svg_p.write_text(page_svg, encoding='utf-8')
    info = {k: v for k, v in info.items() if k != 'optimizer'}
    info.update({'checkpoint': str(ckpt), 'checkpoint_sha16': sha_ck, 'hau_xu_ly': vt_hxl})
    info_p.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'  [{ten}] {ca["id"]}: đã vector hóa ({info["anchor_points"]} điểm neo)', flush=True)
    return svg_p, info


def _tiep_tuyen(q, cuoi):
    ung = q[-1] - q[-2::-1] if cuoi else q[1:] - q[0]
    return next((v / np.linalg.norm(v) for v in ung if np.linalg.norm(v) > 1e-9), np.array([1.0, 0.0]))


def phan_tich(svg_p):
    """Mọi điểm nối: x, y, độ gãy; và mọi đoạn: loại, điểm (để đo võng / lệch ngang dọc)."""
    from exporter_v12 import _parse_svg_contours
    noi, doan = [], []
    for p in ET.parse(svg_p).getroot().findall('.//' + NS + 'path'):
        for segs in _parse_svg_contours(p.attrib.get('d', '')):
            for i, (kind, q) in enumerate(segs):
                a, b = _tiep_tuyen(segs[i - 1][1], True), _tiep_tuyen(q, False)
                noi.append((float(q[0][0]), float(q[0][1]), float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))))
                doan.append((kind, q))
    return np.array(noi).reshape(-1, 3), doan


def _trong(xy, v):
    return (xy[..., 0] >= v[0]) & (xy[..., 0] <= v[2]) & (xy[..., 1] >= v[1]) & (xy[..., 1] <= v[3])


def cham(kiem, noi, doan, ng):
    v = kiem['vung']
    m = _trong(noi[:, :2], v)
    J = noi[m]
    out = {'so_diem_noi': int(m.sum()), 'gay_lon_nhat': float(J[:, 2].max()) if len(J) else 0.0, 'diem_truot': []}
    loai = kiem['loai']
    if loai == 'muot':
        bad = J[J[:, 2] > ng['muot_toi_da_do']]
        out['diem_truot'] = bad.tolist()
        out['dat'] = len(bad) == 0
    elif loai == 'bo':
        bad = J[J[:, 2] > ng['bo_toi_da_do']]
        out['diem_truot'] = bad.tolist()
        out['dat'] = len(bad) == 0
    elif loai == 'con_nhon':
        n = int((J[:, 2] >= ng['goc_that_tu_do']).sum())
        out['so_goc_that'] = n
        out['dat'] = n >= kiem['it_nhat']
    elif loai == 'thang_va_goc':
        lung = J[(J[:, 2] > ng['thang_toi_da_do']) & (J[:, 2] < ng['goc_that_tu_do'])]
        n_goc = int((J[:, 2] >= ng['goc_that_tu_do']).sum())
        vong, lech = [], []
        for kind, q in doan:
            if not _trong(q, v).all():
                continue
            chord = q[-1] - q[0]
            L = float(np.linalg.norm(chord))
            if kind == 'C' and L > 1e-6:
                nrm = np.array([-chord[1], chord[0]]) / L
                d = float(max(abs((q[1] - q[0]) @ nrm), abs((q[2] - q[0]) @ nrm)))
                if d > ng['cong_vong_toi_da_px']:
                    vong.append([float(q[0][0]), float(q[0][1]), round(d, 2)])
            if kind == 'L' and L > 4.0:
                g = abs(np.degrees(np.arctan2(chord[1], chord[0]))) % 90.0
                g = min(g, 90.0 - g)
                # nghiêng thấy được: lệch góc quá ngưỡng VÀ lệch ngang trên cả đoạn quá cong_vong_toi_da_px
                if g > ng['lech_ngang_doc_toi_da_do'] and L * np.sin(np.radians(g)) > ng['cong_vong_toi_da_px']:
                    lech.append([float(q[0][0]), float(q[0][1]), round(g, 2)])
        out.update({'so_goc_that': n_goc, 'doan_cong_vong': vong, 'doan_lech': lech, 'diem_truot': lung.tolist()})
        out['dat'] = not len(lung) and not vong and not lech and n_goc == kiem['so_goc']
    else:
        raise SystemExit(f'Loại kiểm lạ: {loai}')
    return out


def tong_trang(noi, doan, info, ng):
    khung = int(((noi[:, 2] > ng['khung_tu_do']) & (noi[:, 2] < ng['khung_den_do'])).sum()) if len(noi) else 0
    return {'so_doan': len(doan), 'so_C': sum(k == 'C' for k, _ in doan), 'so_L': sum(k == 'L' for k, _ in doan),
            'diem_noi_khung_8_45': khung,
            'loi_tay_nam': (info or {}).get('handle_triangle_violations'),
            'fallback_thanh_phan': (info or {}).get('legacy_fallback_components')}


def _ve(svg_p, hop, w, h):
    import cairosvg
    el = ET.parse(svg_p).getroot()
    x0, y0, x1, y1 = hop
    el.set('viewBox', f'{x0} {y0} {x1 - x0} {y1 - y0}')
    el.set('width', str(w))
    el.set('height', str(h))
    return Image.open(io.BytesIO(cairosvg.svg2png(bytestring=ET.tostring(el), background_color='white'))).convert('RGB')


def anh_so_sanh(ca, anh, ban, kq, ra):
    """ban: [(ten, svg_p)]; kq[ten][ten_kiem] = kết quả chấm. Một hàng mỗi vùng kiểm, hoặc cả trang nếu không có."""
    src = Image.open(anh).convert('L').convert('RGB')
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 15) if Path('C:/Windows/Fonts/segoeui.ttf').exists() \
        else ImageFont.load_default()
    hang = []
    kiem_list = ca['kiem'] or [{'ten': 'ca_trang', 'vung': [0, 0, src.width, src.height],
                                'phong': min(1.0, 800 / max(src.width, src.height))}]
    for k in kiem_list:
        x0, y0, x1, y1 = k['vung']
        pad = 4 if ca['kiem'] else 0
        hop = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        s = k.get('phong', 4)
        w, h = int((hop[2] - hop[0]) * s), int((hop[3] - hop[1]) * s)
        o = [src.crop(hop).resize((w, h), Image.Resampling.BICUBIC)] + [_ve(p, hop, w, h) for _, p in ban]
        nhan = ['ẢNH GỐC'] + [t for t, _ in ban]
        row = Image.new('RGB', (w * len(o), h + 44), 'white')
        d = ImageDraw.Draw(row)
        for i, im in enumerate(o):
            row.paste(im, (i * w, 44))
            tieu = nhan[i]
            if i and ca['kiem']:
                r = kq[nhan[i]][k['ten']]
                tieu += f"  {'ĐẠT' if r['dat'] else 'TRƯỢT'}"
                if k['loai'] in ('muot', 'bo'):
                    tieu += f"  gãy lớn nhất {r['gay_lon_nhat']:.1f}°"
                for px, py, *_ in r.get('diem_truot', []) + r.get('doan_cong_vong', []) + r.get('doan_lech', []):
                    cx, cy = i * w + (px - hop[0]) * s, 44 + (py - hop[1]) * s
                    d.ellipse((cx - 11, cy - 11, cx + 11, cy + 11), outline='#e8340c', width=3)
            d.text((i * w + 6, 2), tieu, fill='black', font=font)
        if ca['kiem']:
            d.text((6, 22), f"{k['ten']} ({k['loai']})", fill='#1a5fb4', font=font)
        hang.append(row)
    W = max(r.width for r in hang)
    tong = Image.new('RGB', (W, sum(r.height + 6 for r in hang)), (225, 225, 225))
    y = 0
    for r in hang:
        tong.paste(r, (0, y))
        y += r.height + 6
    ra.parent.mkdir(parents=True, exist_ok=True)
    tong.save(ra, optimize=True)
    return ra


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', action='append', default=[],
                    help='ten=duong_dan hoặc ten=duong_dan@cau_hinh_xuat.json (lặp lại được)')
    ap.add_argument('--svg', action='append', default=[], help='ten=ca_id:duong_dan_svg_trang (SVG có sẵn, để đối chứng)')
    ap.add_argument('--ca', nargs='*', help='chỉ chạy các ca này (id trong ca_khoa.json)')
    ap.add_argument('--ra', type=Path, default=DEM / 'anh', help='thư mục ảnh so sánh')
    ap.add_argument('--json', type=Path)
    ap.add_argument('--cau-hinh-xuat', type=Path,
                    help='file cấu hình xuất (mặc định v13_multi/export_config_noi_tron.json; hậu xử lý cũ: '
                         'v6_multi/run_v6/export_config.json)')
    a = ap.parse_args()

    cfg = json.loads((GOC / 'hoc_huan_luyen' / 'ca_khoa.json').read_text(encoding='utf-8'))
    ng = cfg['nguong']
    ds_ca = [c for c in cfg['ca'] if not a.ca or c['id'] in a.ca]
    ch_chung = CAU_HINH_XUAT
    if a.cau_hinh_xuat:
        ch_chung = a.cau_hinh_xuat if a.cau_hinh_xuat.is_absolute() else GOC / a.cau_hinh_xuat
    ds_ck = []  # (tên, checkpoint, file cấu hình xuất, vân tay hậu xử lý); dạng ten=ckpt hoặc ten=ckpt@cau_hinh.json
    for spec in a.checkpoint:
        ten, _, p = spec.partition('=')
        p, _, chp = p.partition('@')
        chp = (Path(chp) if Path(chp).is_absolute() else GOC / chp) if chp else ch_chung
        ds_ck.append((ten, GOC / p, chp, van_tay_hau_xu_ly(chp)))
    vt_hxl = {t: v for t, _, _, v in ds_ck} or None
    svg_san = {}
    for spec in a.svg:
        ten, _, rest = spec.partition('=')
        ca_id, _, p = rest.partition(':')
        svg_san.setdefault(ten, {})[ca_id] = GOC / p
    ten_ban = [s.partition('=')[0] for s in a.checkpoint] + list(svg_san)
    bao_cao = {'hau_xu_ly': vt_hxl, 'nguong': ng, 'ca': {}}
    co_truot, cache_model = False, {}
    for ca in ds_ca:
        anh = anh_nguon(ca)
        ban, kq, tong = [], {}, {}
        for ten, ck, chp, vt in ds_ck:
            svg_p, info = svg_tu_checkpoint(ten, ck, ca, anh, vt, cache_model, chp)
            ban.append((ten, svg_p, info))
        for ten, m in svg_san.items():
            if ca['id'] in m:
                ban.append((ten, m[ca['id']], None))
        if not ban:
            continue
        print(f"\n=== {ca['id']}" + (f" ({ca['ca_lam_sai']})" if ca.get('ca_lam_sai') else ''))
        for ten, svg_p, info in ban:
            noi, doan = phan_tich(svg_p)
            kq[ten] = {k['ten']: cham(k, noi, doan, ng) for k in ca['kiem']}
            tong[ten] = tong_trang(noi, doan, info, ng)
            co_truot |= any(not r['dat'] for r in kq[ten].values())
        if ca['kiem']:
            print(f"{'vùng kiểm':22s} " + ' '.join(f'{t:>22s}' for t, *_ in ban))
            for k in ca['kiem']:
                o = []
                for t, *_ in ban:
                    r = kq[t][k['ten']]
                    if k['loai'] == 'thang_va_goc':
                        so = len(r['diem_truot']) + len(r['doan_cong_vong']) + len(r['doan_lech'])
                        mo_ta = f"{so} lỗi {r['so_goc_that']}/{k['so_goc']}góc"
                    elif k['loai'] == 'con_nhon':
                        mo_ta = f"{r['so_goc_that']}/{k['it_nhat']}góc"
                    else:
                        mo_ta = f"{r['gay_lon_nhat']:5.1f}°"
                    o.append(f"{'ĐẠT' if r['dat'] else 'TRƯỢT'} {mo_ta}".rjust(22))
                print(f"{k['ten']:22s} " + ' '.join(o))
        print(f"{'toàn trang':22s} " + ' '.join(
            f"{tong[t]['so_doan']}đoạn {tong[t]['diem_noi_khung_8_45']}khựng".rjust(22) for t, *_ in ban))
        ra = anh_so_sanh(ca, anh, [(t, p) for t, p, _ in ban], kq, a.ra / f"{ca['id']}__{'_'.join(t for t, *_ in ban)}.png")
        print(f'ảnh so sánh: {ra}')
        bao_cao['ca'][ca['id']] = {'ban': {t: {'svg': str(p), 'kiem': kq[t], 'toan_trang': tong[t]} for t, p, _ in ban},
                                   'anh_so_sanh': str(ra)}
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(bao_cao, ensure_ascii=False, indent=1), encoding='utf-8')
        print('Đã ghi', a.json)
    if not ten_ban:
        print('Chưa chọn bản nào: dùng --checkpoint hoặc --svg.')
    return 1 if co_truot else 0


if __name__ == '__main__':
    raise SystemExit(main())
