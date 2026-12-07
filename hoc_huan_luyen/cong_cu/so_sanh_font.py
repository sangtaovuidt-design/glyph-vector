"""Đo hai font có cùng thiết kế hay không, bằng chồng hình từng chữ, có cặp mốc để hiệu chỉnh thang.

Dùng khi quyết gộp hay tách nhóm thiết kế trong sổ font (BH-014, BH-017). Số đo chỉ là bằng chứng
phụ cho mắt người: ca nằm giữa hai ngưỡng thì phải xem bảng chồng hình và hỏi người dùng.

Cách đo, cho mỗi chữ trong A-Z a-z 0-9:
- vẽ hai font ở cùng chiều cao chữ hoa H (90 px), cùng chân chữ, căn giữa theo khung chữ;
- dò độ dời tốt nhất ±5 px (khung chữ lệch vì chân serif, lề trái phải);
- F có dung sai 2 px (khoảng 2% chiều cao chữ hoa): phần nét của font này nằm trong 2 px của font kia, hai chiều.
"Tỷ lệ chữ lệch" = phần trăm chữ có F < 0.9. Đây là số dùng để kết luận.

Mốc ngày 07/12/2026:
  cùng thiết kế:  Times/Dutch801 2%, Palatino/Book Antiqua 0%
  khác thiết kế:  Arial/Verdana 11%, Times/Georgia 18%
Ngưỡng: <= 3% cùng thiết kế; >= 10% khác thiết kế; ở giữa là ngờ, xem mắt.
Chỉ có 4 cặp mốc: ngưỡng còn thô. Thêm mốc khi gặp cặp đã biết chắc.

Giới hạn: chỉ so được hai font cùng độ rộng (thường với thường, hẹp với hẹp) và độ đậm gần nhau.
Font chỉ có chữ hoa (Copperplate, Engravers) thì chữ thường là chữ hoa nhỏ, số đo lệch lên.

Ví dụ:
  python hoc_huan_luyen/cong_cu/so_sanh_font.py --moc
  python hoc_huan_luyen/cong_cu/so_sanh_font.py --cap arial.ttf "Swis721 BT Roman.ttf" --cap century century751 --json ra.json
  (tên có thể là đường dẫn, tên file trong sổ font / thư mục font hệ thống, hoặc id nhóm trong so_font.json)
Cần Pillow, numpy; có fontTools thì chọn file đại diện của nhóm theo thuộc tính trong file (đứng, đậm gần 400).
"""
import argparse
import json
import string
import sys
from collections import defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8')
    except Exception:  # noqa: BLE001
        pass

KYTU = string.ascii_uppercase + string.ascii_lowercase + string.digits
DAI = 'RGQJKMagtyek157'  # chữ đưa vào dải chồng hình
CAP = 90
O = 160
BASE = 125
DOI = 5
DUNG_SAI = 2
NGUONG_CUNG = 0.03
NGUONG_KHAC = 0.10
MOC = [
    ('times.ttf', 'dutch.ttf', 'mốc cùng thiết kế'),
    ('pala.ttf', 'BKANT.TTF', 'mốc cùng thiết kế'),
    ('arial.ttf', 'verdana.ttf', 'mốc khác thiết kế'),
    ('times.ttf', 'georgia.ttf', 'mốc khác thiết kế'),
]
THU_MUC_HE_THONG = (Path('C:/Windows/Fonts'), Path.home() / 'AppData/Local/Microsoft/Windows/Fonts')


def tim_goc():
    for start in (Path.cwd(), Path(__file__).resolve()):
        for p in [start, *start.parents]:
            if (p / 'hoc_huan_luyen' / 'so_font.json').exists():
                return p
    raise SystemExit('Không tìm thấy hoc_huan_luyen/so_font.json')


def nap_so(goc):
    tep = defaultdict(list)
    pt = goc / 'hoc_huan_luyen' / 'so_font_tep.json'
    if pt.exists():
        for r in json.loads(pt.read_text(encoding='utf-8'))['tep']:
            tep[r['file'].lower()].append(r)
    so = json.loads((goc / 'hoc_huan_luyen' / 'so_font.json').read_text(encoding='utf-8'))
    return tep, {n['id'] for n in so['nhom']}


def thuoc_tinh(path):
    """(nghiêng?, độ đậm) đọc từ chính file font, không đoán theo tên nếu đọc được."""
    try:
        from fontTools.ttLib import TTFont
        f = TTFont(str(path), fontNumber=0, lazy=True)
        nghieng = bool(f['OS/2'].fsSelection & 1) or abs(float(f['post'].italicAngle)) > 0.5
        return nghieng, int(f['OS/2'].usWeightClass)
    except Exception:  # noqa: BLE001
        ten = Path(path).name.lower()
        return ('italic' in ten or 'oblique' in ten), (700 if 'bold' in ten else 400)


def chon_dai_dien(ban_ghi):
    """File đại diện của một nhóm: đứng (không nghiêng), độ đậm gần 400 nhất, rồi tên ngắn nhất."""
    def khoa(r):
        nghieng, dam = thuoc_tinh(r['duong_dan'])
        return (nghieng, abs(dam - 400), len(r['file']))
    co = [r for r in ban_ghi if Path(r['duong_dan']).exists()]
    return min(co, key=khoa) if co else None


def tim_font(ten, tep, nhom_ids):
    p = Path(ten)
    if p.exists():
        return p, p.name
    rs = tep.get(ten.lower())
    if rs:
        return Path(rs[0]['duong_dan']), f"{rs[0]['ho']} [{rs[0]['nhom']} · {rs[0]['phan']}]"
    if ten in nhom_ids:
        r = chon_dai_dien([r for v in tep.values() for r in v if r['nhom'] == ten])
        if r:
            return Path(r['duong_dan']), f"{r['file']} [{r['nhom']} · {r['phan']}]"
        raise SystemExit(f'Nhóm {ten} không có file nào trên máy')
    for d in THU_MUC_HE_THONG:
        if (d / ten).exists():
            return d / ten, f'{ten} [chưa có trong sổ]'
    raise SystemExit(f'Không tìm thấy font "{ten}" (đường dẫn, tên file hay id nhóm)')


class Do:
    def __init__(self):
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        self.np, self.Image, self.ImageDraw, self.ImageFont = np, Image, ImageDraw, ImageFont
        self._f = {}

    def font(self, p):
        if p not in self._f:
            f = self.ImageFont.truetype(str(p), 100)
            b = f.getbbox('H')
            self._f[p] = self.ImageFont.truetype(str(p), max(8, round(100 * CAP / max(1, b[3] - b[1]))))
        return self._f[p]

    def mat_na(self, p, ch):
        im = self.Image.new('L', (O * 2, O), 0)
        d = self.ImageDraw.Draw(im)
        b = d.textbbox((0, BASE), ch, font=self.font(p), anchor='ls')
        if b[2] <= b[0]:
            return None
        d.text((O - (b[0] + b[2]) / 2, BASE), ch, font=self.font(p), fill=255, anchor='ls')
        m = self.np.array(im) > 127
        return m if m.any() else None

    def gian(self, m, r):
        np = self.np
        out = m.copy()
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                out |= np.roll(np.roll(m, dy, 0), dx, 1)
        return out

    def cap(self, pa, pb):
        """{chữ: (IoU sau khi dời tốt nhất, F dung sai 2px, mặt nạ a, mặt nạ b đã dời)}."""
        np = self.np
        kq = {}
        for ch in KYTU:
            a, b = self.mat_na(pa, ch), self.mat_na(pb, ch)
            if a is None or b is None:
                continue
            best, bb = -1.0, b
            for dy in range(-DOI, DOI + 1):
                for dx in range(-DOI, DOI + 1):
                    s = np.roll(np.roll(b, dy, 0), dx, 1)
                    v = (a & s).sum() / (a | s).sum()
                    if v > best:
                        best, bb = float(v), s
            ga, gb = self.gian(a, DUNG_SAI), self.gian(bb, DUNG_SAI)
            p = (a & gb).sum() / a.sum()
            r = (bb & ga).sum() / bb.sum()
            kq[ch] = (best, float(2 * p * r / (p + r + 1e-9)), a, bb)
        return kq

    def dai(self, kq):
        np = self.np
        cells = []
        for ch in DAI:
            if ch not in kq:
                continue
            a, b = kq[ch][2][:, O // 2: O // 2 + O], kq[ch][3][:, O // 2: O // 2 + O]
            rgb = np.full((O, O, 3), 255, np.uint8)
            rgb[a & ~b] = (225, 30, 30)
            rgb[b & ~a] = (30, 60, 230)
            rgb[a & b] = (0, 0, 0)
            cells.append(rgb)
        return np.concatenate(cells, axis=1)


def ket_luan(ty_le):
    if ty_le <= NGUONG_CUNG:
        return 'cùng thiết kế'
    if ty_le >= NGUONG_KHAC:
        return 'khác thiết kế'
    return 'ngờ: xem mắt, hỏi người dùng'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cap', nargs=2, action='append', metavar=('A', 'B'), help='một cặp cần so (lặp lại được)')
    ap.add_argument('--moc', action='store_true', help='chạy kèm 4 cặp mốc (mặc định khi không có --cap)')
    ap.add_argument('--ra', type=Path, help='PNG chồng hình (mặc định hoc_huan_luyen/bao_cao/so_sanh_font.png)')
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()
    goc = tim_goc()
    tep, nhom_ids = nap_so(goc)
    cap = [(a, b, '') for a, b in (args.cap or [])]
    if args.moc or not cap:
        cap = list(MOC) + cap
    do = Do()
    np = do.np
    ket_qua, dai = [], []
    for a, b, nhan in cap:
        pa, ta = tim_font(a, tep, nhom_ids)
        pb, tb = tim_font(b, tep, nhom_ids)
        kq = do.cap(pa, pb)
        iou = np.array([v[0] for v in kq.values()])
        f2 = np.array([v[1] for v in kq.values()])
        ty_le = float((f2 < 0.9).mean())
        xau = sorted(((c, v[1]) for c, v in kq.items()), key=lambda kv: kv[1])[:6]
        r = {'a': ta, 'b': tb, 'file_a': str(pa), 'file_b': str(pb), 'ghi_chu': nhan, 'so_chu': len(kq),
             'iou_tb': round(float(iou.mean()), 3), 'f_dung_sai_2px_tb': round(float(f2.mean()), 3),
             'ty_le_chu_lech': round(ty_le, 3), 'ket_luan': ket_luan(ty_le),
             'chu_lech_nhat': [[c, round(v, 2)] for c, v in xau]}
        ket_qua.append(r)
        dai.append((f'{ta}  /  {tb}', r, do.dai(kq)))
        print(f"{ty_le:5.0%} chữ lệch  IoU {r['iou_tb']:.3f}  F2px {r['f_dung_sai_2px_tb']:.3f}  "
              f"{r['ket_luan']:<28} {ta} / {tb}" + (f'  ({nhan})' if nhan else ''))
    ra = args.ra or goc / 'hoc_huan_luyen' / 'bao_cao' / 'so_sanh_font.png'
    seg = Path('C:/Windows/Fonts/segoeui.ttf')
    lab = do.ImageFont.truetype(str(seg), 24) if seg.exists() else do.ImageFont.load_default()
    W = max(c.shape[1] for *_, c in dai) + 20
    out = do.Image.new('RGB', (W, len(dai) * (O + 44)), 'white')
    d = do.ImageDraw.Draw(out)
    for i, (nhan, r, cells) in enumerate(dai):
        y = i * (O + 44)
        d.text((10, y + 6), f"{nhan}   {r['ty_le_chu_lech']:.0%} chữ lệch, {r['ket_luan']}   "
                            f"(đỏ = font đầu, xanh = font sau, đen = trùng)", font=lab, fill=(30, 30, 30))
        out.paste(do.Image.fromarray(cells), (10, y + 40))
    out.save(ra, optimize=True)
    print(f'Bảng chồng hình: {ra}')
    if args.json:
        args.json.write_text(json.dumps({'cach_do': __doc__, 'nguong': [NGUONG_CUNG, NGUONG_KHAC],
                                         'ket_qua': ket_qua}, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'JSON: {args.json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
