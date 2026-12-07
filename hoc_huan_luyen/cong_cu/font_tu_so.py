"""Lấy font cho script sinh dữ liệu từ sổ font chung (hoc_huan_luyen/so_font.json).

Quy tắc (BH-001, BH-006, BH-013; kế hoạch tuần 07–11/12/2026, việc thứ 3):
- Script chỉ khai báo MỘT danh sách font, không chia phần. Phần train/val/test của từng font do sổ quyết.
- Dừng (LoiSoFont) nếu: sổ chưa duyệt; font không có trong sổ; không có bản sao trong kho; sha256 của bản sao
  khác sổ; font thuộc nhóm 'khong_dung' hoặc có cờ 'khong_dung_cho_du_lieu_moi'; một cặp font (cyrpack) nằm ở
  hai nhóm khác nhau; một (phần, loại mẫu) có ít nhóm hơn mức tối thiểu.
- Trả về đường dẫn bản sao trong hoc_huan_luyen/font_kho, để sinh lại ra y hệt dù font trên Windows đổi.

Cách dùng trong script:
    from font_tu_so import chia_font
    CHIA = chia_font([(WIN / 'arial.ttf', 'neg_sans'), ...], nguon='negfonts', so_nhom_toi_thieu={'val': 2, 'test': 2})
    TRAIN = CHIA.danh_sach('train')        # [(đường_dẫn_kho, 'neg_sans'), ...]
    CHIA.nhom_cua(duong_dan)               # id nhóm, để ghi meta từng mẫu
    CHIA.in_bang()                         # bảng phủ: phần x loại -> số nhóm / số file

Bộ dữ liệu cần một bộ chữ riêng thì truyền ky_tu_can (vd. KIRIN_CO_BAN cho cyrpack): font nào thiếu dù một ký tự
cũng dừng, vì script sinh dữ liệu thay ký tự thiếu bằng dấu cách mà không báo (BH-018: Futura BT không có Kirin).
"""
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

GOC = Path(__file__).resolve().parents[2]
_DA_KIEM_ENV = 'FONT_TU_SO_DA_KIEM'  # tiến trình con (spawn) không phải băm lại
PHAN = ('train', 'val', 'test')
KIRIN_CO_BAN = ''.join(chr(c) for c in range(0x410, 0x450))  # А..я, 64 chữ


class LoiSoFont(RuntimeError):
    pass


def _chuan(p):
    return str(p).replace('\\', '/').lower()


_cache = {}


def nap_so(goc=GOC):
    if 'so' in _cache:
        return _cache['so']
    so = json.loads((goc / 'hoc_huan_luyen' / 'so_font.json').read_text(encoding='utf-8'))
    if not str(so.get('trang_thai', '')).startswith('ĐÃ DUYỆT'):
        raise LoiSoFont(f"Sổ font chưa duyệt (trang_thai: {so.get('trang_thai')!r}). Không sinh dữ liệu.")
    tep = json.loads((goc / 'hoc_huan_luyen' / 'so_font_tep.json').read_text(encoding='utf-8'))
    kho = json.loads((goc / so['thu_muc_kho'] / 'kho.json').read_text(encoding='utf-8'))
    if kho.get('phien_ban_so') != so.get('phien_ban') or tep.get('phien_ban_so') != so.get('phien_ban'):
        raise LoiSoFont(f"Sổ font phiên bản {so.get('phien_ban')} nhưng so_font_tep.json là {tep.get('phien_ban_so')}, "
                        f"kho.json là {kho.get('phien_ban_so')}. Chạy so_font.py cap-nhat rồi chep.")
    nhom = {n['id']: n for n in so['nhom']}
    theo_goc = {_chuan(r['duong_dan']): r for r in tep['tep']}
    theo_ten = defaultdict(list)
    for r in tep['tep']:
        theo_ten[r['file'].lower()].append(r)
    kho_theo = {(r['nhom'], r['sha256']): r['kho'] for r in kho['tep']}
    _cache['so'] = (so, nhom, theo_goc, theo_ten, kho_theo)
    return _cache['so']


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def tra_font(ten, goc=GOC):
    """Một font -> {'file','goc','kho','nhom','phan','loai','sha256','he_chu'}. Dừng nếu không hợp lệ."""
    so, nhom, theo_goc, theo_ten, kho_theo = nap_so(goc)
    r = theo_goc.get(_chuan(ten))
    if r is None:
        ung_vien = theo_ten.get(Path(str(ten)).name.lower(), [])
        if len({x['sha256'] for x in ung_vien}) == 1:
            r = ung_vien[0]
        elif ung_vien:
            raise LoiSoFont(f'{ten}: tên file trùng ở nhiều nơi khác nội dung ({[x["duong_dan"] for x in ung_vien]}); '
                            'ghi đường dẫn đầy đủ.')
        else:
            raise LoiSoFont(f'{ten}: không có trong sổ font (so_font_tep.json). Thêm vào sổ, hoặc bỏ khỏi script.')
    n = nhom[r['nhom']]
    if n['phan'] == 'khong_dung':
        raise LoiSoFont(f"{ten}: nhóm {n['id']} đang ở phần 'khong_dung'.")
    if n.get('khong_dung_cho_du_lieu_moi'):
        raise LoiSoFont(f"{ten}: nhóm {n['id']} có cờ khong_dung_cho_du_lieu_moi ({n.get('duyet', '')}). Bỏ khỏi script.")
    k = kho_theo.get((r['nhom'], r['sha256']))
    if k is None:
        raise LoiSoFont(f'{ten}: chưa có bản sao trong kho font. Chạy so_font.py chep.')
    p = goc / k
    if not p.exists():
        raise LoiSoFont(f'{ten}: thiếu file trong kho: {p}')
    if p.name.lower() != r['file'].lower():
        # Kho chỉ giữ một bản cho các file cùng nội dung (vd 'NewsGoth BT Roman.ttf' và bản sao 'tt0049m_.ttf' của
        # Windows), có khi giữ nhầm tên mã số. Dùng file gốc đúng tên; sha256 vẫn được kiểm ở chia_font, nên nội dung
        # vẫn y hệt bản trong kho. Sửa tận gốc: so_font.py chep giữ một bản cho mỗi tên file.
        pg = Path(r['duong_dan'])
        if not pg.exists():
            raise LoiSoFont(f'{ten}: bản trong kho mang tên khác ({p.name}) và không còn file gốc {pg}.')
        p = pg
    return {'file': r['file'], 'goc': r['duong_dan'], 'kho': str(p), 'nhom': n['id'], 'phan': n['phan'],
            'loai': n['loai'], 'sha256': r['sha256'], 'he_chu': r.get('he_chu', {})}


def thieu_ky_tu(duong_dan, ky_tu):
    """Các ký tự trong ky_tu mà font không có trong cmap (font đầu tiên nếu là .ttc)."""
    from fontTools.ttLib import TTFont
    cmap = TTFont(str(duong_dan), fontNumber=0, lazy=True).getBestCmap() or {}
    if not isinstance(cmap, dict):  # fontTools giả (stub của kiem_ro_ri_font khi máy không có fontTools)
        raise ImportError('fontTools không dùng được')
    return ''.join(ch for ch in dict.fromkeys(ky_tu) if not ch.isspace() and ord(ch) not in cmap)


class ChiaFont:
    def __init__(self, muc, nguon, phien_ban, ky_tu_can=''):
        self.muc = muc            # list dict: {'fonts': [info...], 'them': tuple, 'phan': str}
        self.nguon = nguon
        self.phien_ban = phien_ban
        self.ky_tu_can = ky_tu_can
        self._nhom = {}
        for m in muc:
            for f in m['fonts']:
                self._nhom[_chuan(f['kho'])] = f['nhom']

    def danh_sach(self, phan):
        """[(kho_1, ..., kho_k, *them)] của một phần, giữ thứ tự khai báo."""
        return [tuple(f['kho'] for f in m['fonts']) + tuple(m['them']) for m in self.muc if m['phan'] == phan]

    def nhom_cua(self, duong_dan):
        return self._nhom.get(_chuan(duong_dan))

    def bang_phu(self, chi_so_loai=0):
        """{phan: {loai_mau: (so_nhom, so_muc)}}; loai_mau = them[chi_so_loai] nếu có, không thì '*'."""
        nhom, dem = defaultdict(set), defaultdict(int)
        for m in self.muc:
            lm = m['them'][chi_so_loai] if len(m['them']) > chi_so_loai else '*'
            nhom[(m['phan'], lm)].add(m['fonts'][0]['nhom'])
            dem[(m['phan'], lm)] += 1
        out = defaultdict(dict)
        for (ph, lm), s in nhom.items():
            out[ph][lm] = (len(s), dem[(ph, lm)])
        return out

    def in_bang(self, chi_so_loai=0):
        bang = self.bang_phu(chi_so_loai)
        loai = sorted({lm for ph in bang.values() for lm in ph})
        print(f'[font_tu_so] {self.nguon}: sổ font {self.phien_ban}; số nhóm / số mục theo phần x loại mẫu')
        for lm in loai:
            print('   ' + f'{lm:<26}' + '  '.join(f'{ph}={bang[ph].get(lm, (0, 0))[0]}/{bang[ph].get(lm, (0, 0))[1]}'
                                                   for ph in PHAN))

    def meta_font(self):
        """Ghi vào prep_summary: danh sách font từng phần kèm nhóm, sha256, nguồn gốc."""
        return {'phien_ban_so_font': self.phien_ban, 'nguon': self.nguon, 'ky_tu_can': self.ky_tu_can,
                'font':{ph: [{'file': [f['file'] for f in m['fonts']], 'nhom': m['fonts'][0]['nhom'],
                               'sha256': [f['sha256'] for f in m['fonts']], 'goc': [f['goc'] for f in m['fonts']],
                               'them': list(m['them'])} for m in self.muc if m['phan'] == ph] for ph in PHAN}}


def chia_font(danh_sach, nguon, so_font_moi_muc=1, so_nhom_toi_thieu=None, chi_so_loai=0, ky_tu_can='', goc=GOC):
    """danh_sach: mỗi mục là đường dẫn, hoặc tuple (font_1, ..., font_k, *them) với k = so_font_moi_muc.

    Các font trong một mục (cặp đậm/thường của cyrpack) phải cùng nhóm. so_nhom_toi_thieu: {'val': 2, 'test': 2}
    áp cho mọi loại mẫu (them[chi_so_loai]) có mặt ở train. ky_tu_can: mọi font phải có đủ các ký tự này.
    """
    so = nap_so(goc)[0]
    # Tiến trình con (spawn) thừa hưởng biến môi trường có PID của tiến trình cha đã kiểm: khỏi băm lại.
    pid_cha = os.environ.get(_DA_KIEM_ENV)
    kiem_sha = not (pid_cha and pid_cha != str(os.getpid()))
    muc, loi = [], []
    da_kiem = _cache.setdefault('da_kiem', set())
    for item in danh_sach:
        item = tuple(item) if isinstance(item, (tuple, list)) else (item,)
        fonts_raw, them = item[:so_font_moi_muc], item[so_font_moi_muc:]
        try:
            fonts = [tra_font(f, goc) for f in fonts_raw]
        except LoiSoFont as e:
            loi.append(str(e))
            continue
        if len({f['nhom'] for f in fonts}) > 1:
            loi.append(f"{[f['file'] for f in fonts]}: các font của một mục nằm ở nhiều nhóm "
                       f"({[f['nhom'] for f in fonts]}); cặp phải cùng một mặt chữ.")
            continue
        if kiem_sha:
            for f in fonts:
                if f['kho'] not in da_kiem and _sha(f['kho']) != f['sha256']:
                    loi.append(f"{f['kho']}: sha256 khác sổ. Chạy lại so_font.py chep.")
                da_kiem.add(f['kho'])
        if ky_tu_can and kiem_sha:
            try:
                for f in fonts:
                    thieu = thieu_ky_tu(f['kho'], ky_tu_can)
                    if thieu:
                        loi.append(f"{f['file']}: thiếu {len(thieu)} ký tự bộ dữ liệu cần ({thieu[:12]}...). "
                                   'Script sẽ thay chúng bằng dấu cách mà không báo; bỏ font khỏi script.')
            except ImportError:
                print(f'[font_tu_so] {nguon}: không có fontTools, chưa kiểm được bộ chữ cần.')
        muc.append({'fonts': fonts, 'them': them, 'phan': fonts[0]['phan']})
    if loi:
        raise LoiSoFont(f'{nguon}: {len(loi)} lỗi font\n  - ' + '\n  - '.join(loi))
    chia = ChiaFont(muc, nguon, so.get('phien_ban'), ky_tu_can)
    if so_nhom_toi_thieu:
        bang = chia.bang_phu(chi_so_loai)
        thieu = [f'{ph}/{lm}: {bang[ph].get(lm, (0, 0))[0]} nhóm (cần {can})'
                 for ph, can in so_nhom_toi_thieu.items() for lm in bang.get('train', {})
                 if bang[ph].get(lm, (0, 0))[0] < can]
        if thieu:
            chia.in_bang(chi_so_loai)
            raise LoiSoFont(f'{nguon}: thiếu nhóm font ở val/test:\n  - ' + '\n  - '.join(thieu))
    if kiem_sha:
        os.environ[_DA_KIEM_ENV] = str(os.getpid())
    return chia


def ghi_meta_jsonl(path, dong):
    """Ghi meta từng mẫu: mỗi dòng một đích (target) theo thứ tự trong {split}_yw.npy."""
    with open(path, 'w', encoding='utf-8') as f:
        for d in dong:
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
