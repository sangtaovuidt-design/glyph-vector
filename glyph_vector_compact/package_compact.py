import csv
import hashlib
import json
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import torch
from PIL import Image

from make_b_comparison import anchors


def main():
    root=Path(__file__).resolve().parent;run=root/'run_v3'
    new=torch.load(run/'best.pt',weights_only=True,map_location='cpu')
    old=torch.load(root/'parent_v2.pt',weights_only=True,map_location='cpu')
    metrics=json.loads((run/'evaluation/test_metrics.json').read_text())
    b=json.loads((root/'demo_b/b_model_v3_compact.json').read_text())
    sha=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()
    assert sha==metrics['checkpoint_sha256']==b['checkpoint_sha256']
    assert any(not torch.equal(v,old['state_dict'][k]) for k,v in new['state_dict'].items())
    assert all(torch.isfinite(v).all() for v in new['state_dict'].values())
    with (run/'evaluation/per_sample_metrics.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==1176
    for row in rows:
        path=run/row['prediction'];svg=path.read_text()
        tree=ET.fromstring(svg)
        assert not tree.findall('.//{http://www.w3.org/2000/svg}image')
        assert not tree.findall('.//{http://www.w3.org/2000/svg}text')
        assert len(anchors(svg))==int(row['new_anchors']),row['sample_id']
        with Image.open(path.with_suffix('.png')) as im:
            assert im.size==(256,256) and im.getextrema()[0]<128
    assert len(anchors((root/'demo_b/b_model_v3_compact.svg').read_text()))==25
    assert (run/'checks/test_console.log').read_text().rstrip().endswith('OK')
    audit={'status':'PASS','new_weights_match_evaluation_and_b_demo':True,'weights_updated_from_parent':True,
           'all_weight_tensors_finite':True,'svg_files_and_actual_anchor_counts_verified':1176,
           'test_png_files_verified':1176,'b_anchor_count':25,'unit_tests_passed':5,
           'embedded_raster_images_in_test_svgs':0}
    (root/'artifact_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    source_files=['model.py','data.py','geometric_targets.py','refine_train.py','compact_curves.py','smooth_join_fit.py',
                  'vectorize_legacy.py','exporter.py','metrics.py','infer.py','calibrate_export.py','evaluate_compact.py',
                  'make_b_comparison.py','make_report.py','test_compact.py','package_compact.py',
                  'README.md','REFINEMENT_REPORT.md','requirements.txt','model_card.json','artifact_audit.json','parent_v2.pt']
    paths=[root/name for name in source_files]
    for directory in (root/'demo_b',run):
        for path in sorted(directory.rglob('*')):
            if not path.is_file():continue
            relative=path.relative_to(root)
            if any(part in ('targets','cache','__pycache__') for part in relative.parts):continue
            paths.append(path)
    paths=sorted(set(paths))
    sums=root/'SHA256SUMS.txt'
    sums.write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(root).as_posix()+'\n' for p in paths))
    archive=root.parent/'glyph_vector_compact_v3.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in paths+[sums]:z.write(path,root.name+'/'+path.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for line in z.read(root.name+'/SHA256SUMS.txt').decode().splitlines():
            expected,name=line.split('  ',1)
            assert hashlib.sha256(z.read(root.name+'/'+name)).hexdigest()==expected
    print(json.dumps({'archive':str(archive),'MiB':round(archive.stat().st_size/1024**2,2),'files':len(paths)+1,'audit':audit},indent=2))


if __name__=='__main__':main()
