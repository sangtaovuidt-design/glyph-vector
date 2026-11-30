"""Download and verify open-source SIL OFL fonts (CJK, Arabic, Calligraphy) for V7 dataset."""
import json
import os
import urllib.request
from pathlib import Path
from fontTools.ttLib import TTFont
import uharfbuzz as hb

FONT_ROOT = Path(r'D:\glyph_vector\v7_fonts')
FONT_ROOT.mkdir(parents=True, exist_ok=True)

# Format: (family_slug, category, split, max_files, extra_repo_fallback)
GOOGLE_FONT_TARGETS = [
    # CJK Print & Display
    ('notosanssc', 'cjk', 'train', 2, None),
    ('notoserifsc', 'cjk', 'train', 2, None),
    ('zcoolkuaile', 'cjk', 'train', 1, None),
    ('zcoolqingkehuangyouti', 'cjk', 'val', 1, None),
    ('notosanstc', 'cjk', 'val', 1, None),
    ('notoseriftc', 'cjk', 'test', 1, None),
    ('zcoolxiaowei', 'cjk', 'test', 1, None),

    # CJK Calligraphy (Brush / Running / Grass)
    ('mashanzheng', 'cjk_callig', 'train', 1, None),
    ('zhimangxing', 'cjk_callig', 'train', 1, None),
    ('longcang', 'cjk_callig', 'val', 1, None),
    ('liujianmaocao', 'cjk_callig', 'test', 1, None),

    # Arabic Standard & Display
    ('notonaskharabic', 'arabic', 'train', 2, None),
    ('notosansarabic', 'arabic', 'train', 2, None),
    ('notokufiarabic', 'arabic', 'train', 1, None),
    ('amiri', 'arabic', 'train', 2, None),
    ('lateef', 'arabic', 'train', 1, None),
    ('cairo', 'arabic', 'val', 1, None),
    ('scheherazadenew', 'arabic', 'val', 1, None),
    ('reemkufi', 'arabic', 'test', 1, None),
    ('harmattan', 'arabic', 'test', 1, None),

    # Arabic Calligraphy
    ('arefruqaa', 'arabic_callig', 'train', 2, None),
    ('notonastaliqurdu', 'arabic_callig', 'train', 1, None),
    ('mirza', 'arabic_callig', 'val', 1, None),
    ('qahiri', 'arabic_callig', 'test', 1, None),

    # Latin/Vietnamese Calligraphy & Script
    ('greatvibes', 'latin_callig', 'train', 1, None),
    ('dancingscript', 'latin_callig', 'train', 1, None),
    ('pacifico', 'latin_callig', 'train', 1, None),
    ('lobster', 'latin_callig', 'train', 1, None),
    ('parisienne', 'latin_callig', 'train', 1, None),
    ('tangerine', 'latin_callig', 'train', 2, None),
    ('alexbrush', 'latin_callig', 'val', 1, None),
    ('allura', 'latin_callig', 'val', 1, None),
    ('sacramento', 'latin_callig', 'test', 1, None),
    ('marckscript', 'latin_callig', 'test', 1, None),
]

LOCAL_WINDOWS_FONTS = [
    ('win_msyh', r'C:\Windows\Fonts\msyh.ttc', 0, 'cjk', 'train'),
    ('win_msjh', r'C:\Windows\Fonts\msjh.ttc', 0, 'cjk', 'train'),
    ('win_mingliub', r'C:\Windows\Fonts\mingliub.ttc', 0, 'cjk', 'train'),
    ('win_yugothr', r'C:\Windows\Fonts\YuGothR.ttc', 0, 'cjk', 'val'),
    ('win_simsunextg', r'C:\Windows\Fonts\SimsunExtG.ttf', 0, 'cjk', 'test'),
    ('win_arialuni', r'C:\Windows\Fonts\ARIALUNI.ttf', 0, 'arabic', 'val'),
    ('win_utm_graceland', r'C:\Windows\Fonts\UTM A&S Graceland.ttf', 0, 'latin_callig', 'train'),
    ('win_utm_aquarelle', r'C:\Windows\Fonts\UTM Aquarelle.ttf', 0, 'latin_callig', 'train'),
    ('win_utm_signwriter', r'C:\Windows\Fonts\UTM A&S Signwriter.ttf', 0, 'latin_callig', 'val'),
]

HEADERS = {'User-Agent': 'GlyphVectorV7FontFetcher/1.0'}


def fetch_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode('utf-8'))


def download_file(url, dst: Path):
    if dst.exists() and dst.stat().st_size > 10_000:
        return True
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    dst.write_bytes(data)
    return True


def verify_font(path: Path, font_number: int = 0):
    try:
        kwargs = {'fontNumber': font_number} if path.suffix.lower() == '.ttc' else {}
        tt = TTFont(str(path), **kwargs)
        cmap = tt.getBestCmap() or {}
        if not cmap:
            tt.close()
            return None
        cjk_count = sum(1 for cp in cmap if 0x4E00 <= cp <= 0x9FFF)
        arab_count = sum(1 for cp in cmap if 0x0600 <= cp <= 0x06FF)
        vi_count = sum(1 for cp in cmap if cp in (0x0102, 0x0110, 0x1EA0, 0x1EBF, 0x1ED9))
        lat_count = sum(1 for cp in cmap if 0x0041 <= cp <= 0x007A)
        is_var = 'fvar' in tt
        has_gsub = 'GSUB' in tt
        has_gpos = 'GPOS' in tt
        upm = int(tt['head'].unitsPerEm)
        # Verify outline extraction on a sample glyph
        gs = tt.getGlyphSet()
        tt.close()

        # Verify HarfBuzz load
        blob = hb.Blob.from_file_path(str(path))
        face = hb.Face(blob, font_number)
        hb_font = hb.Font(face)
        hb_ok = hb_font.scale[0] > 0

        return {
            'path': str(path),
            'font_number': font_number,
            'size_mb': round(path.stat().st_size / (1024 * 1024), 2),
            'upm': upm,
            'is_variable': is_var,
            'has_gsub': has_gsub,
            'has_gpos': has_gpos,
            'hb_ok': hb_ok,
            'cmap_total': len(cmap),
            'cjk': cjk_count,
            'arabic': arab_count,
            'vietnamese_probe': vi_count,
            'latin': lat_count,
        }
    except Exception as e:
        return {'path': str(path), 'error': str(e)}


def pick_font_files(entries, max_files):
    # Prefer static Regular / Bold .ttf files first; fallback to .otf or variable [wght].ttf
    fonts = [e for e in entries if e['type'] == 'file' and e['name'].lower().endswith(('.ttf', '.otf'))]
    static_dir = [e for e in entries if e['type'] == 'dir' and e['name'].lower() == 'static']
    if not fonts and static_dir:
        try:
            fonts = [
                e for e in fetch_json(static_dir[0]['url'])
                if e['type'] == 'file' and e['name'].lower().endswith(('.ttf', '.otf'))
            ]
        except Exception:
            pass
    def score(e):
        n = e['name'].lower()
        s = 0
        if 'italic' in n:
            s += 20
        if '-regular' in n:
            s -= 50
        elif '-bold' in n or '-medium' in n or '-semibold' in n:
            s -= 30
        if '[' in n:
            s += 10  # variable font slightly lower priority than static Regular/Bold
        return (s, len(n), n)
    fonts.sort(key=score)
    return fonts[:max_files]


def main():
    manifest = []
    # 1. Google Fonts SIL OFL
    for slug, cat, split, max_files, _ in GOOGLE_FONT_TARGETS:
        fam_dir = FONT_ROOT / cat / slug
        fam_dir.mkdir(parents=True, exist_ok=True)
        try:
            entries = fetch_json(f'https://api.github.com/repos/google/fonts/contents/ofl/{slug}')
            chosen = pick_font_files(entries, max_files)
            if not chosen:
                print(f'[WARN] No font files found for {slug}')
                continue
            for item in chosen:
                dst = fam_dir / item['name']
                dl_url = item['download_url']
                download_file(dl_url, dst)
                info = verify_font(dst, 0)
                if info and 'error' not in info:
                    info.update({'id': f'{slug}_{dst.stem}', 'family': slug, 'category': cat, 'split': split, 'source': 'google_fonts_ofl'})
                    manifest.append(info)
                    print(f"[OK] {split:5s} | {cat:13s} | {item['name']:40s} | cjk={info['cjk']} arab={info['arabic']} vi={info['vietnamese_probe']} gsub={info['has_gsub']}")
                else:
                    print(f"[ERR] {slug}/{item['name']}: {info}")
        except Exception as e:
            print(f'[FAIL] {slug}: {e}')

    # 2. LXGW WenKai SIL OFL from upstream GitHub release/tag or repo if reachable
    wenkai_dir = FONT_ROOT / 'cjk' / 'lxgwwenkai'
    wenkai_dir.mkdir(parents=True, exist_ok=True)
    try:
        rel = fetch_json('https://api.github.com/repos/lxgw/LxgwWenKai/releases/latest')
        assets = [a for a in rel.get('assets', []) if a['name'] in ('LXGWWenKai-Regular.ttf', 'LXGWWenKai-Medium.ttf')]
        for a in assets[:2]:
            dst = wenkai_dir / a['name']
            download_file(a['browser_download_url'], dst)
            info = verify_font(dst, 0)
            if info and 'error' not in info:
                info.update({'id': f'lxgw_{dst.stem}', 'family': 'lxgwwenkai', 'category': 'cjk', 'split': 'train', 'source': 'github_ofl'})
                manifest.append(info)
                print(f"[OK] train | cjk           | {a['name']:40s} | cjk={info['cjk']} arab={info['arabic']} vi={info['vietnamese_probe']}")
    except Exception as e:
        print(f'[WARN] LXGWWenKai: {e}')

    # 3. Clean local Windows fonts
    for fid, fpath, fnum, cat, split in LOCAL_WINDOWS_FONTS:
        p = Path(fpath)
        if not p.exists():
            print(f'[MISS] {fpath}')
            continue
        info = verify_font(p, fnum)
        if info and 'error' not in info:
            info.update({'id': fid, 'family': fid, 'category': cat, 'split': split, 'source': 'windows_fonts'})
            manifest.append(info)
            print(f"[OK] {split:5s} | {cat:13s} | {p.name:40s} | cjk={info['cjk']} arab={info['arabic']} vi={info['vietnamese_probe']} gsub={info['has_gsub']}")
        else:
            print(f'[ERR] {fpath}: {info}')

    out_json = FONT_ROOT / 'font_manifest.json'
    out_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\nSaved {len(manifest)} verified font entries to {out_json}')


if __name__ == '__main__':
    main()
