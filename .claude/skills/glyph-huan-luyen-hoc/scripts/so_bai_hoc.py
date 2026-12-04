"""Sổ bài học và sổ ca làm sai cho quy trình huấn luyện / vector hóa glyph.

Sổ bài học: hoc_huan_luyen/so_bai_hoc.jsonl. Mỗi dòng là một bài học:
  chuyện gì xảy ra, bằng chứng (số đo, file), nguyên nhân, bài học (quy tắc), cách chặn (lệnh/cổng/test),
  trạng thái: mo (chưa có cách chặn) | co_kiem (đã có lệnh kiểm, chưa bắt buộc) | da_chan (đã gắn vào quy trình) | bo.
Sổ ca làm sai: hoc_huan_luyen/ca_lam_sai.jsonl. Mỗi dòng là một kết quả sai người dùng chỉ ra (hoặc tự phát hiện).

Ví dụ:
  python so_bai_hoc.py tom-tat
  python so_bai_hoc.py xem --trang-thai mo
  python so_bai_hoc.py them --loai du_lieu --tieu-de "..." --chuyen "..." --bang-chung "..." \
      --nguyen-nhan "..." --bai-hoc "..." [--cach-chan "..."] [--lien-quan BH-001]
  python so_bai_hoc.py cap-nhat BH-002 --trang-thai da_chan --cach-chan "kiem_hoi_quy.py là cổng bắt buộc"
  python so_bai_hoc.py ca-them --anh "..." --loi "..." --mong-muon "..." --phien-ban "V13 + negfonts"
  python so_bai_hoc.py ca-xem
  python so_bai_hoc.py ca-cap-nhat CA-001 --trang-thai da_sua --ghi-chu "..."
"""
import argparse
import datetime as dt
import json
from pathlib import Path

from _chung import tim_goc

LOAI = ('quy_trinh', 'du_lieu', 'danh_gia', 'cau_hinh', 'lam_sai', 'cong_cu')
TRANG_THAI = ('mo', 'co_kiem', 'da_chan', 'bo')
TRANG_THAI_CA = ('chua_sua', 'dang_sua', 'da_sua', 'khong_sua')


def _doc(p):
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]


def _ghi(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def _id_moi(rows, tien_to):
    n = max([int(r['id'].split('-')[1]) for r in rows if r.get('id', '').startswith(tien_to)] or [0])
    return f'{tien_to}-{n + 1:03d}'


def _hom_nay():
    return dt.date.today().isoformat()


def in_bai(r, day_du=False):
    print(f"{r['id']} [{r['trang_thai']}] ({r['loai']}) {r['ngay']}  {r['tieu_de']}")
    if day_du:
        for k, nhan in (('chuyen', 'Chuyện'), ('bang_chung', 'Bằng chứng'), ('nguyen_nhan', 'Nguyên nhân'),
                        ('bai_hoc', 'Bài học'), ('cach_chan', 'Cách chặn'), ('lien_quan', 'Liên quan')):
            v = r.get(k)
            if v:
                print(f'    {nhan}: {v if isinstance(v, str) else ", ".join(v)}')


def in_ca(c, day_du=False):
    print(f"{c['id']} [{c['trang_thai']}] {c['ngay']}  {c['loi']}")
    if day_du:
        for k, nhan in (('anh', 'Ảnh'), ('mong_muon', 'Mong muốn'), ('phien_ban', 'Phiên bản'),
                        ('ket_qua', 'Kết quả sai'), ('chan_doan', 'Chẩn đoán'), ('bai_hoc', 'Bài học'),
                        ('ghi_chu', 'Ghi chú')):
            v = c.get(k)
            if v:
                print(f'    {nhan}: {v if isinstance(v, str) else ", ".join(v)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--goc')
    sub = ap.add_subparsers(dest='lenh', required=True)

    sub.add_parser('tom-tat', help='đọc đầu mỗi việc: bài học còn mở + ca làm sai chưa sửa')

    x = sub.add_parser('xem')
    x.add_argument('--trang-thai', choices=TRANG_THAI)
    x.add_argument('--loai', choices=LOAI)
    x.add_argument('--tim', help='lọc theo chữ trong tiêu đề/bài học')
    x.add_argument('--day-du', action='store_true')

    t = sub.add_parser('them')
    t.add_argument('--loai', choices=LOAI, required=True)
    t.add_argument('--tieu-de', required=True)
    t.add_argument('--chuyen', required=True, help='chuyện gì đã xảy ra')
    t.add_argument('--bang-chung', required=True, help='số đo, file, lệnh tái hiện')
    t.add_argument('--nguyen-nhan', required=True)
    t.add_argument('--bai-hoc', required=True, help='quy tắc rút ra, viết sao cho lần sau làm theo được')
    t.add_argument('--cach-chan', default='', help='lệnh/cổng/test giữ cho lỗi không lặp lại')
    t.add_argument('--trang-thai', choices=TRANG_THAI)
    t.add_argument('--lien-quan', nargs='*', default=[])

    c = sub.add_parser('cap-nhat')
    c.add_argument('id')
    c.add_argument('--trang-thai', choices=TRANG_THAI)
    c.add_argument('--cach-chan')
    c.add_argument('--them-bang-chung')
    c.add_argument('--lien-quan', nargs='*')

    ct = sub.add_parser('ca-them')
    ct.add_argument('--anh', required=True, help='ảnh nguồn (đường dẫn)')
    ct.add_argument('--loi', required=True, help='lỗi, tốt nhất bằng lời của người dùng')
    ct.add_argument('--mong-muon', required=True)
    ct.add_argument('--phien-ban', required=True, help='model + checkpoint + hậu xử lý đã cho ra kết quả sai')
    ct.add_argument('--ket-qua', nargs='*', default=[], help='file SVG/PNG kết quả sai')
    ct.add_argument('--chan-doan', default='')
    ct.add_argument('--bai-hoc', nargs='*', default=[], help='id bài học liên quan')

    cx = sub.add_parser('ca-xem')
    cx.add_argument('--trang-thai', choices=TRANG_THAI_CA)
    cx.add_argument('--day-du', action='store_true')

    cc = sub.add_parser('ca-cap-nhat')
    cc.add_argument('id')
    cc.add_argument('--trang-thai', choices=TRANG_THAI_CA)
    cc.add_argument('--chan-doan')
    cc.add_argument('--ghi-chu')
    cc.add_argument('--bai-hoc', nargs='*')

    a = ap.parse_args()
    goc = tim_goc(a.goc)
    p_bh = goc / 'hoc_huan_luyen' / 'so_bai_hoc.jsonl'
    p_ca = goc / 'hoc_huan_luyen' / 'ca_lam_sai.jsonl'
    bh, ca = _doc(p_bh), _doc(p_ca)

    if a.lenh == 'tom-tat':
        dem = {s: sum(r['trang_thai'] == s for r in bh) for s in TRANG_THAI}
        print(f"Sổ bài học: {len(bh)} bài (mở {dem['mo']}, có lệnh kiểm {dem['co_kiem']}, đã chặn {dem['da_chan']}).")
        for r in bh:
            if r['trang_thai'] in ('mo', 'co_kiem'):
                in_bai(r)
                print(f"    -> {r['bai_hoc']}")
        chua = [x for x in ca if x['trang_thai'] in ('chua_sua', 'dang_sua')]
        print(f'\nCa làm sai chưa xong: {len(chua)}/{len(ca)}')
        for x in chua:
            in_ca(x)
        return 0

    if a.lenh == 'xem':
        for r in bh:
            if a.trang_thai and r['trang_thai'] != a.trang_thai:
                continue
            if a.loai and r['loai'] != a.loai:
                continue
            if a.tim and a.tim.lower() not in (r['tieu_de'] + r['bai_hoc']).lower():
                continue
            in_bai(r, a.day_du)
        return 0

    if a.lenh == 'them':
        r = {'id': _id_moi(bh, 'BH'), 'ngay': _hom_nay(), 'loai': a.loai, 'tieu_de': a.tieu_de,
             'chuyen': a.chuyen, 'bang_chung': a.bang_chung, 'nguyen_nhan': a.nguyen_nhan,
             'bai_hoc': a.bai_hoc, 'cach_chan': a.cach_chan,
             'trang_thai': a.trang_thai or ('co_kiem' if a.cach_chan else 'mo'), 'lien_quan': a.lien_quan}
        bh.append(r)
        _ghi(p_bh, bh)
        print('Đã thêm:')
        in_bai(r, True)
        return 0

    if a.lenh == 'cap-nhat':
        for r in bh:
            if r['id'] == a.id:
                if a.trang_thai:
                    r['trang_thai'] = a.trang_thai
                if a.cach_chan is not None:
                    r['cach_chan'] = a.cach_chan
                if a.them_bang_chung:
                    r['bang_chung'] = (r.get('bang_chung', '') + f' | {_hom_nay()}: ' + a.them_bang_chung).strip(' |')
                if a.lien_quan is not None:
                    r['lien_quan'] = sorted(set(r.get('lien_quan', [])) | set(a.lien_quan))
                r['cap_nhat'] = _hom_nay()
                _ghi(p_bh, bh)
                in_bai(r, True)
                return 0
        raise SystemExit(f'Không có {a.id}')

    if a.lenh == 'ca-them':
        r = {'id': _id_moi(ca, 'CA'), 'ngay': _hom_nay(), 'anh': a.anh, 'loi': a.loi, 'mong_muon': a.mong_muon,
             'phien_ban': a.phien_ban, 'ket_qua': a.ket_qua, 'chan_doan': a.chan_doan,
             'bai_hoc': a.bai_hoc, 'trang_thai': 'chua_sua'}
        ca.append(r)
        _ghi(p_ca, ca)
        print('Đã thêm ca:')
        in_ca(r, True)
        return 0

    if a.lenh == 'ca-xem':
        for x in ca:
            if a.trang_thai and x['trang_thai'] != a.trang_thai:
                continue
            in_ca(x, a.day_du)
        return 0

    if a.lenh == 'ca-cap-nhat':
        for x in ca:
            if x['id'] == a.id:
                if a.trang_thai:
                    x['trang_thai'] = a.trang_thai
                if a.chan_doan:
                    x['chan_doan'] = a.chan_doan
                if a.ghi_chu:
                    x['ghi_chu'] = (x.get('ghi_chu', '') + f' | {_hom_nay()}: ' + a.ghi_chu).strip(' |')
                if a.bai_hoc is not None:
                    x['bai_hoc'] = sorted(set(x.get('bai_hoc', [])) | set(a.bai_hoc))
                x['cap_nhat'] = _hom_nay()
                _ghi(p_ca, ca)
                in_ca(x, True)
                return 0
        raise SystemExit(f'Không có {a.id}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
