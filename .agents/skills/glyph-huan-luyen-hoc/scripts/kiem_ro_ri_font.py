"""Kiểm tra rò rỉ font giữa train / val / test trên MỌI nguồn dữ liệu (manifest + script sinh dữ liệu).

So theo 3 mức: cùng file, cùng họ font (đọc bảng name trong file), cùng nhóm thiết kế (sổ font chung
hoc_huan_luyen/so_font.json nếu có, rồi tới nhom_thiet_ke trong cau_hinh.json).

Khi có sổ font chung, kiểm thêm:
  - lech_so : script đặt font vào phần khác với phần của nhóm trong sổ (vd Bodoni ở train trong khi sổ ghi val);
  - chua_xep: script dùng font chưa có trong sổ;
  - bi_loc  : font có tên trong mã nguồn script nhưng không có trong biến đã nạp (bị lọc âm thầm vì thiếu file).
Thoát mã 1 nếu có bất kỳ lỗi mức 'nặng' nào (liên quan nguồn đang dùng) hoặc có font bị lọc.

Ví dụ:
  python kiem_ro_ri_font.py
  python kiem_ro_ri_font.py --json hoc_huan_luyen/bao_cao/ro_ri_font.json
  python kiem_ro_ri_font.py --liet-ke-ho        # in họ font của từng file để khai báo nhóm thiết kế
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from _chung import chuan_hoa, doc_cau_hinh, ho_font, lam_phang_font, nap_module_co_stub, tim_goc
from so_font import nap_so_font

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


def gan_nhom(muc_list, cfg, so_ho=None, so_tep=None):
    """Gán khóa so sánh cho từng mục: file, họ, nhóm thiết kế.

    Nếu có sổ font chung (so_ho: họ chuẩn hóa -> nhóm), nhóm trong sổ được ưu tiên; m['so'] = nhóm trong sổ hoặc None.
    """
    so_ho, so_tep = so_ho or {}, so_tep or {}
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
        so = so_ho.get(chuan_hoa(ho)) if ho else None
        if so is None and so_tep.get(key_file):
            ids = {r['nhom'] for r in so_tep[key_file]}
            if len(ids) == 1:
                so = next(n for n in so_ho.values() if n['id'] in ids)
        m['so'] = so
        m['khoa_nhom'] = ('so:' + so['id'] if so else None) \
            or (nhom_map.get(chuan_hoa(ho)) if ho else None) or nhom_map.get(chuan_hoa(m['ten_file'])) \
            or nhom_map.get(chuan_hoa(Path(m['ten_file']).stem)) or m['khoa_ho']
    return muc_list


def doi_chieu_so(muc_list):
    """So từng mục với sổ font chung: phần khác sổ (lech_so) hoặc chưa có trong sổ (chua_xep)."""
    lech, chua = [], []
    for m in muc_list:
        nang = 'nang' if m['muc'] in DANG_DUNG else 'nhe'
        if m['so'] is None:
            chua.append({'nghiem_trong': nang, 'nguon': m['nguon'], 'split': m['split'], 'file': m['ten_file'], 'ho': m['ho']})
        elif m['split'] != m['so']['phan']:
            lech.append({'nghiem_trong': nang, 'nguon': m['nguon'], 'split': m['split'], 'file': m['ten_file'],
                         'nhom': m['so']['id'], 'phan_trong_so': m['so']['phan']})
    key = lambda r: (r['nghiem_trong'] != 'nang', r['nguon'], r['split'], r['file'])  # noqa: E731
    uniq = lambda rs: sorted({json.dumps(r, ensure_ascii=False, sort_keys=True): r for r in rs}.values(), key=key)  # noqa: E731
    return uniq(lech), uniq(chua)


_RE_FONT = re.compile(r"""['"]([^'"\n]+?\.(?:ttf|otf|ttc))['"]""", re.IGNORECASE)


def font_bi_loc(goc, cfg, muc_list):
    """Font có tên trong mã nguồn script nhưng không có trong biến đã nạp.

    Thường do _pick_existing / _resolve_fonts âm thầm bỏ file không tồn tại (BH-006), hoặc biến chứa nó chưa khai báo
    trong cau_hinh.json. Bộ kiểm chỉ thấy biến SAU khi script đã lọc, nên phải đọc thẳng mã nguồn.
    """
    da_nap = defaultdict(set)
    for m in muc_list:
        da_nap[m['nguon']].add(m['ten_file'].lower())
    out = []
    for src in cfg['nguon_font']:
        if src['loai'] != 'script' or src.get('muc') not in DANG_DUNG:
            continue
        f = goc / src['file']
        if not f.exists():
            continue
        for ten in sorted({Path(x).name for x in _RE_FONT.findall(f.read_text(encoding='utf-8'))}):
            if ten.lower() not in da_nap[src['ten']]:
                out.append({'nguon': src['ten'], 'file': ten})
    return out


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
    ap.add_argument('--bo-qua-so', action='store_true', help='không dùng sổ font chung (so như trước 07/12/2026)')
    args = ap.parse_args()

    goc = tim_goc(args.goc)
    cfg = doc_cau_hinh(goc)
    muc_list, loi = thu_thap(goc, cfg)
    so, so_ho, so_tep = (None, {}, {}) if args.bo_qua_so else nap_so_font(goc)
    muc_list = gan_nhom(muc_list, cfg, so_ho, so_tep)

    if args.liet_ke_ho:
        seen = {}
        for m in muc_list:
            seen.setdefault(m['ten_file'].lower(), (m['ten_file'], m['ho'], m['nguon']))
        for _, (f, ho, src) in sorted(seen.items(), key=lambda kv: (str(kv[1][1]), kv[0])):
            print(f'{str(ho):40s} {f:50s} {src}')
        return 0

    xung_dot = tim_xung_dot(muc_list)
    thieu = sorted({(m['nguon'], m['split'], m['ten_file']) for m in muc_list if not m['co_tren_may']})
    lech, chua = doi_chieu_so(muc_list) if so else ([], [])
    bi_loc = font_bi_loc(goc, cfg, muc_list)

    print(f'Đã đọc {len(muc_list)} mục font từ {len(cfg["nguon_font"])} nguồn.'
          + (f" Sổ font: {so.get('phien_ban')}." if so else ' KHÔNG dùng sổ font chung.'))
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

    if so:
        nang_lech = sum(r['nghiem_trong'] == 'nang' for r in lech)
        print(f'\nLệch sổ font: {len(lech)} mục (nặng {nang_lech}). Script đặt font vào phần khác với sổ:')
        for r in lech:
            print(f"    [{r['nghiem_trong']}] {r['nguon']:16s} {r['split']:5s} {r['file']:42s} -> sổ: {r['nhom']} ({r['phan_trong_so']})")
        nang_chua = sum(r['nghiem_trong'] == 'nang' for r in chua)
        print(f'\nChưa có trong sổ font: {len(chua)} mục (nặng {nang_chua}):')
        for r in chua:
            print(f"    [{r['nghiem_trong']}] {r['nguon']:16s} {r['split']:5s} {r['file']:42s} họ: {r['ho']}")
    else:
        nang_lech = nang_chua = 0
    if bi_loc:
        print(f'\nFont có trong mã nguồn nhưng KHÔNG có trong biến đã nạp ({len(bi_loc)}): bị lọc âm thầm hoặc biến chưa khai báo:')
        for r in bi_loc:
            print(f"    {r['nguon']:16s} {r['file']}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({'so_font': so.get('phien_ban') if so else None, 'xung_dot': xung_dot,
                                         'lech_so': lech, 'chua_xep': chua, 'bi_loc': bi_loc,
                                         'font_thieu': thieu, 'loi_nguon': loi},
                                        ensure_ascii=False, indent=1), encoding='utf-8')
        print('\nĐã ghi', args.json)
    return 1 if so_nang or loi or nang_lech or nang_chua or bi_loc else 0


if __name__ == '__main__':
    raise SystemExit(main())
