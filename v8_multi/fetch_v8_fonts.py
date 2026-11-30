"""Download and verify V8 rounded/fillet/serif fonts (SIL OFL + clean Windows fonts) split strictly by family."""
import json
import urllib.request
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

FONT_ROOT = Path(r'D:\glyph_vector\v8_fonts')
FONT_ROOT.mkdir(parents=True, exist_ok=True)
INST_DIR = FONT_ROOT / 'instanced'
INST_DIR.mkdir(parents=True, exist_ok=True)

GOOGLE_FONTS_V8 = [
    # Rounded & Semi-Rounded (outer/inner micro-fillets, round terminals)
    ('mplusrounded1c', 'rounded_cjk', 'train', ['MPLUSRounded1c-Regular.ttf', 'MPLUSRounded1c-Bold.ttf']),
    ('varelaround', 'rounded_lat', 'train', ['VarelaRound-Regular.ttf']),
    ('nunito', 'rounded_lat', 'train', ['Nunito[wght].ttf']),
    ('rubik', 'micro_fillet_lat', 'train', ['Rubik[wght].ttf']),
    ('tajawal', 'rounded_arab', 'train', ['Tajawal-Regular.ttf', 'Tajawal-Bold.ttf']),
    ('baloobhaijaan2', 'rounded_arab', 'val', ['BalooBhaijaan2[wght].ttf']),
    ('fredoka', 'rounded_lat', 'test', ['Fredoka[wdth,wght].ttf']),

    # Bracketed Serif / Ball terminals / High-contrast thin-to-round
    ('playfairdisplay', 'serif_detail', 'train', ['PlayfairDisplay[wght].ttf']),
    ('cormorantgaramond', 'serif_detail', 'val', ['CormorantGaramond[wght].ttf']),
]

LOCAL_WINDOWS_V8 = [
    ('win_simsun_0', r'C:\Windows\Fonts\simsun.ttc', 0, 'serif_cjk', 'train'),
    ('win_times', r'C:\Windows\Fonts\times.ttf', 0, 'serif_detail', 'train'),
    ('win_timesbd', r'C:\Windows\Fonts\timesbd.ttf', 0, 'serif_detail', 'train'),
    ('win_gara', r'C:\Windows\Fonts\GARA.TTF', 0, 'serif_detail', 'train'),
    ('win_bookos', r'C:\Windows\Fonts\BOOKOS.TTF', 0, 'serif_detail', 'train'),
    ('win_bodoni', r'C:\Windows\Fonts\Bodoni Bk BT Book.ttf', 0, 'serif_detail', 'val'),
    ('win_utm_centur', r'C:\Windows\Fonts\UTM Centur.ttf', 0, 'serif_detail', 'val'),
    ('win_georgia', r'C:\Windows\Fonts\georgia.ttf', 0, 'serif_detail', 'test'),
    ('win_century', r'C:\Windows\Fonts\CENTURY.TTF', 0, 'serif_detail', 'test'),
]

HEADERS = {'User-Agent': 'GlyphVectorV8Fetcher/1.0'}


def fetch_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode('utf-8'))


def download_file(url, dst: Path):
    if dst.exists() and dst.stat().st_size > 10_000:
        return
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        dst.write_bytes(r.read())


def probe_font(path: Path, font_number: int = 0):
    kwargs = {'fontNumber': font_number} if path.suffix.lower() == '.ttc' else {}
    tt = TTFont(str(path), **kwargs)
    cmap = tt.getBestCmap() or {}
    cjk = sum(1 for cp in cmap if 0x4E00 <= cp <= 0x9FFF)
    arab = sum(1 for cp in cmap if 0x0600 <= cp <= 0x06FF)
    vi = sum(1 for cp in cmap if cp in (0x0102, 0x0110, 0x1EA0, 0x1EBF, 0x1ED9))
    is_var = 'fvar' in tt
    tt.close()
    return {'cmap_total': len(cmap), 'cjk': cjk, 'arabic': arab, 'vi': vi, 'is_variable': is_var}


def main():
    manifest = []

    for slug, cat, split, wanted_names in GOOGLE_FONTS_V8:
        fam_dir = FONT_ROOT / cat / slug
        fam_dir.mkdir(parents=True, exist_ok=True)
        try:
            entries = fetch_json(f'https://api.github.com/repos/google/fonts/contents/ofl/{slug}')
            by_name = {e['name']: e for e in entries if e['type'] == 'file'}
            for name in wanted_names:
                if name not in by_name:
                    # fallback check /static/
                    static_e = [e for e in entries if e['type'] == 'dir' and e['name'] == 'static']
                    if static_e:
                        sub_entries = {e['name']: e for e in fetch_json(static_e[0]['url']) if e['type'] == 'file'}
                        by_name.update(sub_entries)
                if name not in by_name:
                    print(f'[MISS] {slug}/{name}')
                    continue
                dst = fam_dir / name
                download_file(by_name[name]['download_url'], dst)
                info = probe_font(dst, 0)
                if info['is_variable']:
                    tt = TTFont(str(dst))
                    axes = {a.axisTag: (a.minValue, a.defaultValue, a.maxValue) for a in tt['fvar'].axes}
                    tt.close()
                    weights = [400, 700] if split == 'train' else [400, 600]
                    for w in weights:
                        loc = {}
                        if 'wght' in axes:
                            mn, _, mx = axes['wght']
                            loc['wght'] = max(mn, min(mx, float(w)))
                        out_p = INST_DIR / f'{slug}_{dst.stem}_w{w}.ttf'
                        if not out_p.exists():
                            tt2 = TTFont(str(dst))
                            inst = instantiateVariableFont(tt2, loc)
                            inst.save(str(out_p))
                            tt2.close()
                            inst.close()
                        i2 = probe_font(out_p, 0)
                        manifest.append({
                            'id': f'{slug}_w{w}', 'family': slug, 'category': cat, 'split': split,
                            'path': str(out_p), 'font_number': 0, **i2, 'is_variable': False,
                        })
                        print(f'[OK] {split:5s} | {cat:16s} | {out_p.name} cjk={i2["cjk"]} arab={i2["arabic"]} vi={i2["vi"]}')
                else:
                    manifest.append({
                        'id': f'{slug}_{dst.stem}', 'family': slug, 'category': cat, 'split': split,
                        'path': str(dst), 'font_number': 0, **info,
                    })
                    print(f'[OK] {split:5s} | {cat:16s} | {dst.name} cjk={info["cjk"]} arab={info["arabic"]} vi={info["vi"]}')
        except Exception as e:
            print(f'[ERR] {slug}: {e}')

    for fid, fpath, fnum, cat, split in LOCAL_WINDOWS_V8:
        p = Path(fpath)
        if not p.exists():
            print(f'[MISS] {fpath}')
            continue
        try:
            info = probe_font(p, fnum)
            manifest.append({
                'id': fid, 'family': fid, 'category': cat, 'split': split,
                'path': str(p), 'font_number': fnum, **info,
            })
            print(f'[OK] {split:5s} | {cat:16s} | {p.name} cjk={info["cjk"]} arab={info["arabic"]} vi={info["vi"]}')
        except Exception as e:
            print(f'[ERR] {fpath}: {e}')

    out_path = FONT_ROOT / 'font_manifest_v8.json'
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Saved {len(manifest)} V8 font entries -> {out_path}')


if __name__ == '__main__':
    main()
