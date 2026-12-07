"""Đếm mẫu mà font không có đủ ký tự của chữ được vẽ (BH-018), theo meta từng mẫu của cache sinh từ sổ font.

Script sinh dữ liệu thay ký tự thiếu bằng dấu cách hoặc vẽ ô trống mà không báo, nên chạy lệnh này sau mỗi lần sinh.
Cần {split}_meta.jsonl có 'font' và 'text', và prep_summary.json có so_font (font_tu_so.meta_font()).
Thử trên ca biết trước (07/12/2026): Futura Md BT + 'ДАТА' -> thiếu ДАТА; Arial + 'Ngày SX ДАТА' -> không thiếu.

Chạy: <python_gpu> hoc_huan_luyen/cong_cu/kiem_thieu_chu.py v12_multi/data_cache_negfonts_r2 [cache khác ...]
Mã thoát 1 nếu có mẫu thiếu ký tự.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from fontTools.ttLib import TTFont

sys.stdout.reconfigure(encoding='utf-8')
cmaps = {}


def cmap_cua(p):
    if p not in cmaps:
        cmaps[p] = TTFont(p, fontNumber=0, lazy=True).getBestCmap() or {}
    return cmaps[p]


co_loi = False
for arg in sys.argv[1:]:
    c = Path(arg)
    s = json.loads((c / 'prep_summary.json').read_text(encoding='utf-8'))
    duong = {f: g for ds in s['so_font']['font'].values() for e in ds for f, g in zip(e['file'], e['goc'])}
    print(f'=== {c}')
    for sp in ('train', 'val', 'test'):
        p = c / f'{sp}_meta.jsonl'
        if not p.exists():
            continue
        meta = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
        co_chu = [m for m in meta if m.get('text') and m.get('font')]
        loi, so_mau = defaultdict(Counter), Counter()
        for m in co_chu:
            cm = cmap_cua(duong[m['font']])
            thieu = [ch for ch in m['text'] if not ch.isspace() and ord(ch) not in cm]
            if thieu:
                so_mau[m['font']] += 1
                loi[m['font']].update(thieu)
        tong = sum(so_mau.values())
        co_loi |= tong > 0
        ghi_chu = '' if co_chu else ' (meta không ghi chữ được vẽ: chưa kiểm được)'
        print(f'  {sp}: {len(co_chu)} mẫu có chữ, {tong} mẫu font thiếu ký tự{ghi_chu}')
        for f, n in so_mau.most_common():
            print(f'     {n:4d}  {f}: {"".join(k for k, _ in loi[f].most_common(15))}')
sys.exit(1 if co_loi else 0)
