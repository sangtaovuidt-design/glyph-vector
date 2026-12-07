"""Sổ font chung: mỗi nhóm thiết kế thuộc đúng một phần (train / val / test / khong_dung).

File người dùng sửa: hoc_huan_luyen/so_font.json (mục 'nhom').
File tự sinh:       hoc_huan_luyen/so_font_tep.json (từng file font, sha256, họ, hệ chữ hỗ trợ).

Lệnh:
  python so_font.py cap-nhat            # quét thư mục font, khớp họ -> nhóm, ghi so_font_tep.json
  python so_font.py dem [--toi-thieu 3] # đếm số NHÓM có font trên máy theo loại x phần; báo val/test thiếu
  python so_font.py tra "Bodoni"        # tra một file hoặc họ thuộc nhóm nào, phần nào
  python so_font.py chep                # chép font của mọi nhóm vào thu_muc_kho (kèm sha256), không đưa lên git
  python so_font.py mau --moi           # bảng mẫu chữ các nhóm mới: BẮT BUỘC xem mặt chữ trước khi xếp (BH-014)
"""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

from _chung import FONT_EXT, chuan_hoa, ho_font, sha256_file, tim_goc

PHAN = ('train', 'val', 'test', 'khong_dung')


def nap_so_font(goc):
    """Trả về (so, ho_map, tep). ho_map: họ đã chuẩn hóa -> nhóm. tep: dict tên file thường -> list bản ghi (có thể rỗng)."""
    p = goc / 'hoc_huan_luyen' / 'so_font.json'
    if not p.exists():
        return None, {}, {}
    so = json.loads(p.read_text(encoding='utf-8'))
    ho_map = {}
    for n in so['nhom']:
        if n['phan'] not in PHAN:
            raise SystemExit(f"Nhóm {n['id']}: phần '{n['phan']}' không hợp lệ (phải là {PHAN})")
        for h in n['ho']:
            k = chuan_hoa(h)
            if k in ho_map and ho_map[k]['id'] != n['id']:
                raise SystemExit(f"Họ '{h}' nằm ở hai nhóm: {ho_map[k]['id']} và {n['id']}")
            ho_map[k] = n
    tep = defaultdict(list)
    pt = goc / 'hoc_huan_luyen' / 'so_font_tep.json'
    if pt.exists():
        for r in json.loads(pt.read_text(encoding='utf-8'))['tep']:
            tep[r['file'].lower()].append(r)
    return so, ho_map, tep


def _he_chu(path):
    try:
        from fontTools.ttLib import TTFont
        cm = TTFont(str(path), fontNumber=0, lazy=True).getBestCmap() or {}
    except Exception:  # noqa: BLE001
        return {}
    return {
        'latin': all(c in cm for c in range(0x41, 0x5B)),
        'vi': sum(c in cm for c in (0x1EA0, 0x1EBF, 0x1EDD, 0x01A1, 0x01B0, 0x0111, 0x1EF9)) >= 6,
        'cyr': sum(c in cm for c in range(0x410, 0x450)) >= 60,
        'cjk': sum(c in cm for c in range(0x4E00, 0x4F00)) >= 200,
        'arap': sum(c in cm for c in range(0x627, 0x64B)) >= 30,
    }


def _quet(goc, so):
    files = []
    for d in so['thu_muc_quet']:
        d = Path(d) if Path(d).is_absolute() else goc / d
        if d.exists():
            files += [p for p in d.rglob('*') if p.suffix.lower() in FONT_EXT]
    return files


def cap_nhat(goc, args):
    so, ho_map, _ = nap_so_font(goc)
    dem_dir = goc / 'hoc_huan_luyen' / 'dem_ket_qua'
    dem_dir.mkdir(parents=True, exist_ok=True)
    dem_p = dem_dir / 'ho_font.json'
    dem = json.loads(dem_p.read_text(encoding='utf-8')) if dem_p.exists() else {}
    tep, khong_khop = [], defaultdict(int)
    for p in _quet(goc, so):
        st = p.stat()
        key = f'{p}|{st.st_size}|{int(st.st_mtime)}'
        if key not in dem:
            dem[key] = {'ho': ho_font(p)}
        ho = dem[key]['ho']
        n = ho_map.get(chuan_hoa(ho)) if ho else None
        if not n:
            khong_khop[ho or '?'] += 1
            continue
        if 'sha256' not in dem[key]:
            dem[key]['sha256'] = sha256_file(p)
            dem[key]['he_chu'] = _he_chu(p)
        tep.append({'file': p.name, 'duong_dan': str(p).replace('\\', '/'), 'ho': ho, 'nhom': n['id'], 'phan': n['phan'],
                    'sha256': dem[key]['sha256'], 'kich_thuoc': st.st_size, 'he_chu': dem[key]['he_chu']})
    dem_p.write_text(json.dumps(dem, ensure_ascii=False), encoding='utf-8')
    tep.sort(key=lambda r: (r['nhom'], r['file'].lower(), r['duong_dan']))
    theo_sha = defaultdict(list)
    for r in tep:
        theo_sha[r['sha256']].append(r['file'])
    for r in tep:
        cung = [f for f in theo_sha[r['sha256']] if f != r['file']]
        if cung:
            r['trung_noi_dung_voi'] = sorted(set(cung))
    out = {'ghi_chu': 'TỰ SINH bởi so_font.py cap-nhat từ so_font.json. Không sửa tay.',
           'phien_ban_so': so.get('phien_ban'), 'tep': tep}
    (goc / 'hoc_huan_luyen' / 'so_font_tep.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=0), encoding='utf-8')
    co = {r['nhom'] for r in tep}
    thieu = [n['id'] for n in so['nhom'] if n['id'] not in co]
    print(f"Đã ghi so_font_tep.json: {len(tep)} file thuộc {len(co)}/{len(so['nhom'])} nhóm.")
    if thieu:
        print('Nhóm KHÔNG có file nào trên máy (tên họ sai hoặc chưa cài):', ', '.join(thieu))
    return 1 if thieu else 0


def dem_loai(goc, args):
    so, _, tep = nap_so_font(goc)
    co = {r['nhom'] for rs in tep.values() for r in rs}
    bang = defaultdict(lambda: defaultdict(list))
    for n in so['nhom']:
        if n['id'] in co and not n.get('co_dinh', '').endswith('(chỉ cache v7)'):
            for lo in n['loai']:
                bang[lo][n['phan']].append(n['id'])
    print(f"{'loại':18s} {'train':>6s} {'val':>6s} {'test':>6s}   (số NHÓM thiết kế có font trên máy; bỏ các nhóm chỉ của cache v7)")
    thieu = []
    for lo in so['loai_hop_le']:
        r = bang.get(lo, {})
        print(f"{lo:18s} {len(r.get('train', [])):6d} {len(r.get('val', [])):6d} {len(r.get('test', [])):6d}")
        for ph in ('val', 'test'):
            if 0 < len(r.get('train', [])) and len(r.get(ph, [])) < args.toi_thieu:
                thieu.append((lo, ph, r.get(ph, [])))
    if thieu:
        print(f'\nThiếu (dưới {args.toi_thieu} nhóm):')
        for lo, ph, ds in thieu:
            print(f"  {lo:18s} {ph:5s} có {len(ds)}: {', '.join(ds) or '-'}")
    return 0


def tra(goc, args):
    so, ho_map, tep = nap_so_font(goc)
    q = args.ten.lower()
    hit = False
    for n in so['nhom']:
        if q in n['id'].lower() or any(q in h.lower() for h in n['ho']):
            print(f"nhóm {n['id']:22s} phần {n['phan']:6s} họ: {', '.join(n['ho'])}")
            hit = True
    for f, rs in tep.items():
        if q in f:
            for r in rs:
                print(f"file {r['file']:40s} -> {r['nhom']} ({r['phan']})  {r['duong_dan']}")
                hit = True
    if not hit:
        print('Không có trong sổ font.')


def chep(goc, args):
    so, _, tep = nap_so_font(goc)
    kho = goc / so['thu_muc_kho']
    kho.mkdir(parents=True, exist_ok=True)
    ds, moi, da_dung = [], 0, {}
    for rs in tep.values():
        for r in rs:
            dich = kho / r['phan'] / r['nhom'] / r['file']
            # Cùng tên file ở hai thư mục nguồn: cùng nội dung thì giữ một bản, khác nội dung thì tách thư mục con.
            if dich in da_dung and da_dung[dich] != r['sha256']:
                dich = kho / r['phan'] / r['nhom'] / f"_{r['sha256'][:8]}" / r['file']
            if da_dung.get(dich) == r['sha256']:
                continue
            da_dung[dich] = r['sha256']
            if not (dich.exists() and dich.stat().st_size == r['kich_thuoc'] and sha256_file(dich) == r['sha256']):
                dich.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(r['duong_dan'], dich)
                moi += 1
            ds.append({'file': r['file'], 'kho': str(dich.relative_to(goc)).replace('\\', '/'), 'goc': r['duong_dan'],
                       'sha256': r['sha256'], 'nhom': r['nhom'], 'phan': r['phan']})
    (kho / 'kho.json').write_text(json.dumps({'phien_ban_so': so.get('phien_ban'), 'tep': ds}, ensure_ascii=False, indent=0),
                                  encoding='utf-8')
    tong = sum(Path(goc / d['kho']).stat().st_size for d in ds)
    print(f'Kho font: {len(ds)} file ({moi} file mới chép), {tong / 1e6:.0f} MB tại {kho}')


def mau(goc, args):
    """Bảng mẫu chữ: mỗi nhóm một dòng (file đầu tiên dạng Regular/Roman/Book nếu có). Xem mặt chữ trước khi xếp nhóm."""
    from PIL import Image, ImageDraw, ImageFont
    so, _, tep = nap_so_font(goc)
    chon = [n for n in so['nhom'] if (args.nhom and n['id'] in args.nhom) or (args.moi and n.get('moi'))
            or (args.ngo and n.get('ngo')) or not (args.nhom or args.moi or args.ngo)]
    theo_nhom = defaultdict(list)
    for rs in tep.values():
        for r in rs:
            theo_nhom[r['nhom']].append(r)
    win = Path('C:/Windows/Fonts')
    lab = ImageFont.truetype(str(win / 'segoeui.ttf'), 18) if (win / 'segoeui.ttf').exists() else ImageFont.load_default()
    ROW, LW = 58, 380
    img = Image.new('L', (1500, max(1, len(chon)) * ROW + 10), 255)
    d = ImageDraw.Draw(img)
    for i, n in enumerate(chon):
        y = 5 + i * ROW
        d.line([(0, y), (1500, y)], fill=210)
        rs = sorted(theo_nhom.get(n['id'], []), key=lambda r: (not any(k in r['file'].lower() for k in ('regular', 'roman', 'book')),
                                                                  len(r['file'])))
        d.text((8, y + 6), f"{n['id']} [{n['phan']}]", font=lab, fill=0)
        d.text((8, y + 30), ', '.join(n['loai']), font=lab, fill=110)
        if not rs:
            d.text((LW, y + 16), '(không có file trên máy)', font=lab, fill=0)
            continue
        r = rs[0]
        vi = r['he_chu'].get('vi')
        try:
            f = ImageFont.truetype(r['duong_dan'], 38)
            d.text((LW, y + 6), 'Hamburgefonstiv RQGag 2026' + (' Đường phở' if vi else ''), font=f, fill=0)
        except Exception as e:  # noqa: BLE001
            d.text((LW, y + 16), f"(không vẽ được {r['file']}: {e})", font=lab, fill=0)
    out = args.ra or goc / 'hoc_huan_luyen' / 'bao_cao' / 'so_font_mau.png'
    img.save(out, optimize=True)
    print(f'Đã vẽ {len(chon)} nhóm vào {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--goc')
    sub = ap.add_subparsers(dest='lenh', required=True)
    sub.add_parser('cap-nhat')
    d = sub.add_parser('dem')
    d.add_argument('--toi-thieu', type=int, default=3)
    t = sub.add_parser('tra')
    t.add_argument('ten')
    sub.add_parser('chep')
    m = sub.add_parser('mau', help='vẽ bảng mẫu chữ để xem mặt chữ trước khi xếp nhóm')
    m.add_argument('--nhom', nargs='*', help='các id nhóm cần vẽ')
    m.add_argument('--moi', action='store_true', help='chỉ các nhóm đánh dấu "moi": true')
    m.add_argument('--ngo', action='store_true', help='chỉ các nhóm còn ghi chú "ngo"')
    m.add_argument('--ra', type=Path, help='file PNG ra (mặc định hoc_huan_luyen/bao_cao/so_font_mau.png)')
    args = ap.parse_args()
    goc = tim_goc(args.goc)
    return {'cap-nhat': cap_nhat, 'dem': dem_loai, 'tra': tra, 'chep': chep, 'mau': mau}[args.lenh](goc, args) or 0


if __name__ == '__main__':
    raise SystemExit(main())
