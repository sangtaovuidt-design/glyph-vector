"""Instantiate static weights from variable fonts and copy V6 helper modules into v7_multi."""
import json
import shutil
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
import uharfbuzz as hb


def main():
    v6 = Path(r'D:\glyph_vector\v6_multi')
    v7 = Path(r'D:\glyph_vector\v7_multi')
    for fn in ['model_v6.py', 'metrics.py', 'compact_curves_v6.py', 'smooth_join_fit_v6.py', 'vectorize_legacy_v6.py', 'exporter_v6.py']:
        shutil.copy2(v6 / fn, v7 / fn)

    manifest_path = Path(r'D:\glyph_vector\v7_fonts\font_manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    inst_dir = Path(r'D:\glyph_vector\v7_fonts\instanced')
    inst_dir.mkdir(parents=True, exist_ok=True)

    expanded = []
    for entry in manifest:
        p = Path(entry['path'])
        if entry['id'] in ('win_simsunextg', 'win_mingliub'):
            print('Skip rare CJK Ext:', entry['id'])
            continue
        if entry.get('is_variable'):
            tt = TTFont(str(p))
            axes = {a.axisTag: (a.minValue, a.defaultValue, a.maxValue) for a in tt['fvar'].axes}
            tt.close()
            weights = [400, 700] if entry['split'] == 'train' else [400, 600]
            if 'wght' not in axes:
                weights = [None]
            for w in weights:
                loc = {}
                if w is not None:
                    mn, df, mx = axes['wght']
                    loc['wght'] = max(mn, min(mx, float(w)))
                suffix = f'_w{int(w)}' if w else '_static'
                eid = entry['id']
                out_p = inst_dir / f'{eid}{suffix}.ttf'
                if not out_p.exists():
                    tt2 = TTFont(str(p))
                    inst = instantiateVariableFont(tt2, loc)
                    inst.save(str(out_p))
                    tt2.close()
                    inst.close()
                e2 = dict(entry)
                e2['id'] = f'{eid}{suffix}'
                e2['path'] = str(out_p)
                e2['is_variable'] = False
                expanded.append(e2)
                print(f'Instanced {e2["id"]} -> {out_p.name}', flush=True)
        else:
            expanded.append(entry)

    # Test HarfBuzz Arabic shaping across all Arabic fonts
    for e in expanded:
        if e['category'] in ('arabic', 'arabic_callig'):
            b = hb.Blob.from_file_path(e['path'])
            f = hb.Font(hb.Face(b, e.get('font_number', 0)))
            buf = hb.Buffer()
            buf.add_str('السلام عليكم لا كتاب مُحَمَّد')
            buf.guess_segment_properties()
            hb.shape(f, buf)
            assert buf.direction == 'rtl' and len(buf.glyph_infos) > 0, f'HB failed on {e["id"]}'
    print('HarfBuzz RTL Arabic shaping check passed for all Arabic fonts!')

    out_exp = Path(r'D:\glyph_vector\v7_fonts\font_manifest_expanded.json')
    out_exp.write_text(json.dumps(expanded, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Total expanded fonts:', len(expanded))
    for split in ('train', 'val', 'test'):
        cats = {}
        for e in expanded:
            if e['split'] == split:
                cats[e['category']] = cats.get(e['category'], 0) + 1
        print(f'  {split}: {cats}')


if __name__ == '__main__':
    main()
