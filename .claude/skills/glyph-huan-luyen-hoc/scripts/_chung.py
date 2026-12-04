"""Phần dùng chung cho các lệnh của skill glyph-huan-luyen-hoc."""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8')
    except Exception:
        pass

FONT_EXT = ('.ttf', '.otf', '.ttc')


def tim_goc(goc=None):
    """Thư mục gốc dự án: tham số --goc, biến GLYPH_GOC, hoặc đi ngược lên tới khi gặp hoc_huan_luyen/cau_hinh.json."""
    if goc:
        return Path(goc).resolve()
    if os.environ.get('GLYPH_GOC'):
        return Path(os.environ['GLYPH_GOC']).resolve()
    for start in (Path.cwd(), Path(__file__).resolve()):
        for p in [start, *start.parents]:
            if (p / 'hoc_huan_luyen' / 'cau_hinh.json').exists():
                return p
    raise SystemExit('Không tìm thấy hoc_huan_luyen/cau_hinh.json. Chạy từ trong dự án hoặc truyền --goc.')


def doc_cau_hinh(goc):
    return json.loads((goc / 'hoc_huan_luyen' / 'cau_hinh.json').read_text(encoding='utf-8'))


def nap_module_co_stub(path, extra_paths=()):
    """Nạp một script Python (vd prepare_*.py) chỉ để đọc hằng số, thay thư viện vẽ còn thiếu bằng stub."""
    path = Path(path).resolve()
    for p in [path.parent, *map(Path, extra_paths)]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    name = f'_hl_{path.stem}'
    for _ in range(40):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            return mod
        except ModuleNotFoundError as e:
            if not e.name or e.name in sys.modules:
                raise
            sys.modules[e.name] = MagicMock()
    raise RuntimeError(f'Không nạp được {path}')


def lam_phang_font(obj):
    """Lấy mọi đường dẫn/tên file font trong một cấu trúc lồng nhau (list, tuple, dict, Path, str)."""
    out = []
    if isinstance(obj, (str, Path)):
        if str(obj).lower().endswith(FONT_EXT):
            out.append(str(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out += lam_phang_font(v)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            out += lam_phang_font(v)
    return out


def ho_font(path):
    """Tên họ font đọc từ bảng name (ưu tiên nameID 16, rồi 1). Trả None nếu không đọc được."""
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        return None
    try:
        f = TTFont(str(path), fontNumber=0, lazy=True)
        name = f['name']
        for nid in (16, 1):
            for rec in name.names:
                if rec.nameID == nid and rec.platformID == 3 and rec.langID in (0x409, 0):
                    return rec.toUnicode().strip()
            rec = name.getName(nid, 3, 1) or name.getName(nid, 1, 0)
            if rec:
                return rec.toUnicode().strip()
    except Exception:
        return None
    return None


def chuan_hoa(s):
    return ''.join(ch for ch in s.lower() if ch.isalnum())


def sha256_file(path, limit=None):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        if limit:
            h.update(f.read(limit))
        else:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
    return h.hexdigest()


def dau_van_tay_cache(cache_dir, split):
    """Dấu vân tay rẻ của một cache: kích thước + thời gian sửa của các file split (không đọc hết GB dữ liệu)."""
    parts = []
    for suffix in ('_x.npy', '_yw.npy', '_indices.npy', '_cats.json'):
        p = Path(cache_dir) / f'{split}{suffix}'
        if p.exists():
            st = p.stat()
            parts.append(f'{p.name}:{st.st_size}:{int(st.st_mtime)}')
    return hashlib.sha256('|'.join(parts).encode()).hexdigest()[:16]
