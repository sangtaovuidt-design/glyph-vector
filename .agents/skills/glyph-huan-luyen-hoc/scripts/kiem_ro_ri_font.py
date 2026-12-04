"""Kiểm tra rò rỉ font giữa train / val / test trên MỌI nguồn dữ liệu (manifest + script sinh dữ liệu).

So theo 3 mức: cùng file, cùng họ font (đọc bảng name trong file), cùng nhóm thiết kế (khai báo tay trong cau_hinh.json).
Thoát mã 1 nếu có xung đột mức 'nặng' (cả hai phía đều thuộc nguồn đang dùng để train model chính).

Ví dụ:
  python kiem_ro_ri_font.py
  python kiem_ro_ri_font.py --json hoc_huan_luyen/bao_cao/ro_ri_font.json
  python kiem_ro_ri_font.py --liet-ke-ho        # in họ font của từng file để khai báo nhóm thiết kế
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from _chung import chuan_hoa, doc_cau_hinh, ho_font, lam_phang_font, nap_module_co_stub, tim_goc

SPLITS = ('train', 'val', 'test')


def _lay_bien(mod, ten):
    obj = mod
    for part in ten.split('.'):
        obj = obj[part] if isinstance(obj, dict) else getattr(obj, part)
    return obj


def _tim_file(ten, thu_muc_font):
    p = Path(ten)
    if p.is_absolute():
        return p if p.exists() else None
    for d in thu_muc_font:
        q = Path(d) / ten
        if q.exists():
            return q
    return None


def thu_thap(goc, cfg):
    """Trả về danh sách mục: {nguon, muc, split, ten_file, duong_dan, co_tren_may}."""
    muc_list, loi = [], []
    tmf = cfg.get('thu_muc_font', [])
    for src in cfg['nguon_font']:
        f = goc / src['file']
        if not f.exists():
            loi.append(f"Nguồn {src['ten']}: không thấy {src['file']}")
            continue
        if src['loai'] == 'manifest':
            data = json.loads(f.read_text(encoding='utf-8'))
            data = data if isinstance(data, list) else data.get('fonts', data.get('entries', []))
            loc = set(src.get('loc_ho') or [])
            for e in data:
                if loc and e.get('family') not in loc:
                    continue
                if e.get('split') not in SPLITS:
                    continue
                p = Path(e['path'])
                muc_list.append({'nguon': src['ten'], 'muc': src['muc'], 'split': e['split'],
                                 'ten_file': p.name, 'duong_dan': str(p), 'co_tren_may': p.exists()})
        else:
            try:
                mod = nap_module_co_stub(f, extra_paths=[goc / 'v12_multi'])
            except Exception as ex:  # noqa: BLE001
                loi.append(f"Nguồn {src['ten']}: không nạp được {src['file']}: {ex}")
                continue
            for split, ten_bien_list in src['bien'].items():
                for ten_bien in ten_bien_list:
                    try:
                        val = _lay_bien(mod, ten_bien)
                    except Exception as ex:  # noqa: BLE001
                        loi.append(f"Nguồn {src['ten']}: thiếu biến {ten_bien}: {ex}")
                        continue
                    for item in lam_phang_font(val):
                        p = _tim_file(item, tmf)
                        muc_list.append({'nguon': src['ten'], 'muc': src['muc'], 'split': split,
                                         'ten_file': Path(item).name, 'duong_dan': str(p or item),
                                         'co_tren_may': p is not None})
    return muc_list, loi


def gan_nhom(muc_list, cfg):
    """Gán khóa so sánh cho từng mục: file, họ, nhóm thiết kế."""
    ho_cache = {}
    nhom_map = {}
    for i, nhom in enumerate(cfg.get('nhom_thiet_ke', {}).get('nhom', [])):
        for ten in nhom:
            nhom_map[chuan_hoa(ten)] = f'nhom#{i}:' + nhom[0]
    for m in muc_list:
        key_file = m['ten_file'].lower()
        if m['co_tren_may']:
            if m['duong_dan'] not in ho_cache:
                ho_cache[m['duong_dan']] = ho_font(m['duong_dan'])
            ho = ho_cache[m['duong_dan']]
        else:
            ho = None
        m['ho'] = ho
        m['khoa_file'] = key_file
        m['khoa_ho'] = chuan_hoa(ho) if ho else 'file:' + key_file
        m['khoa_nhom'] = (nhom_map.get(chuan_hoa(ho)) if ho else None) or nhom_map.get(chuan_hoa(m['ten_file'])) \
            or nhom_map.get(chuan_hoa(Path(m['ten_file']).stem)) or m['khoa_ho']
    return muc_list


DANG_DUNG = ('chinh', 'thu_nghiem')  # 'to_tien' = chỉ còn ảnh hưởng qua checkpoint cũ


def _cung_muc(items, khoa):
    """True nếu có một khóa (file hoặc họ) xuất hiện ở cả train lẫn val/test."""
    by = defaultdict(set)
    for m in items:
        by[m[khoa]].add('train' if m['split'] == 'train' else 'danh_gia')
    return any(len(v) == 2 for v in by.values())


def tim_xung_dot(muc_list):
    """Gom theo nhóm thiết kế (rộng nhất, đã bao gồm họ và file), báo mỗi nhóm một lần.

    nặng: cả phía train lẫn phía val/test đều thuộc nguồn đang dùng (chinh/thu_nghiem).
    nhẹ : một phía chỉ là nguồn tổ tiên, hoặc chỉ trùng giữa val và test.
    """
    theo_nhom = defaultdict(list)
    for m in muc_list:
        theo_nhom[m['khoa_nhom']].append(m)
    ket_qua = []
    for k, items in theo_nhom.items():
        train = [m for m in items if m['split'] == 'train']
        danh_gia = [m for m in items if m['split'] in ('val', 'test')]
        if not train or not danh_gia:
            if len({m['split'] for m in items}) >= 2:
                cap, nang = 'val-vs-test', 'nhe'
            else:
                continue
        else:
            cap = 'train-vs-danhgia'
            dang_dung = any(m['muc'] in DANG_DUNG for m in train) and any(m['muc'] in DANG_DUNG for m in danh_gia)
            nang = 'nang' if dang_dung else 'nhe'
        if _cung_muc(items, 'khoa_file'):
            muc_do = 'cung_file'
        elif _cung_muc(items, 'khoa_ho'):
            muc_do = 'cung_ho'
        else:
            muc_do = 'cung_nhom_thiet_ke'
        ket_qua.append({
            'nhom': k, 'cap': cap, 'nghiem_trong': nang, 'muc_do': muc_do,
            'ho': sorted({m['ho'] for m in items if m['ho']}),
            'nguon_lien_quan': sorted({m['nguon'] for m in items}),
            'cac_muc': sorted({(m['split'], m['nguon'], m['ten_file']) for m in items}),
        })
    thu_tu = {'nang': 0, 'nhe': 1}
    md = {'cung_file': 0, 'cung_ho': 1, 'cung_nhom_thiet_ke': 2}
    ket_qua.sort(key=lambda r: (thu_tu[r['nghiem_trong']], md[r['muc_do']], r['nhom']))
    return ket_qua


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--goc')
    ap.add_argument('--json', type=Path, help='ghi báo cáo JSON ra file này')
    ap.add_argument('--liet-ke-ho', action='store_true', help='in họ font của từng file rồi thoát')
    args = ap.parse_args()

    goc = tim_goc(args.goc)
    cfg = doc_cau_hinh(goc)
    muc_list, loi = thu_thap(goc, cfg)
    muc_list = gan_nhom(muc_list, cfg)

    if args.liet_ke_ho:
        seen = {}
        for m in muc_list:
            seen.setdefault(m['ten_file'].lower(), (m['ten_file'], m['ho'], m['nguon']))
        for _, (f, ho, src) in sorted(seen.items(), key=lambda kv: (str(kv[1][1]), kv[0])):
            print(f'{str(ho):40s} {f:50s} {src}')
        return 0

    xung_dot = tim_xung_dot(muc_list)
    thieu = sorted({(m['nguon'], m['split'], m['ten_file']) for m in muc_list if not m['co_tren_may']})

    print(f'Đã đọc {len(muc_list)} mục font từ {len(cfg["nguon_font"])} nguồn.')
    for e in loi:
        print('LỖI NGUỒN:', e)
    so_nang = sum(r['nghiem_trong'] == 'nang' for r in xung_dot)
    print(f'Xung đột: {len(xung_dot)} (nặng {so_nang}, nhẹ {len(xung_dot) - so_nang})')
    for r in xung_dot:
        ho = ', '.join(r['ho']) or r['nhom']
        print(f"\n[{r['nghiem_trong'].upper()}] {r['cap']} ({r['muc_do']}): {ho}")
        for split, src, fn in r['cac_muc']:
            print(f'    {split:5s}  {src:22s} {fn}')
    if thieu:
        print(f'\nFont khai báo nhưng KHÔNG có trên máy ({len(thieu)}). Script dùng _pick_existing sẽ âm thầm bỏ qua chúng:')
        for src, split, fn in thieu:
            print(f'    {split:5s}  {src:22s} {fn}')

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({'xung_dot': xung_dot, 'font_thieu': thieu, 'loi_nguon': loi},
                                        ensure_ascii=False, indent=1), encoding='utf-8')
        print('\nĐã ghi', args.json)
    return 1 if so_nang or loi else 0


if __name__ == '__main__':
    raise SystemExit(main())
