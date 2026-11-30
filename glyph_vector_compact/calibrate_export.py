import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from model import GlyphBoundaryNet
from compact_curves import field_to_svg
from vectorize_legacy import field_to_svg as legacy_svg
from metrics import render,compare,topology


@torch.inference_mode()
def main(args):
    root=Path(__file__).resolve().parent
    run=args.run;oldroot=args.parent_run
    data=args.data;cache=args.cache or oldroot/'cache'
    torch.set_num_threads(2)
    old=GlyphBoundaryNet();old.load_state_dict(torch.load(oldroot/'best.pt',weights_only=True)['state_dict']);old.eval()
    new=GlyphBoundaryNet();new.load_state_dict(torch.load(run/'best.pt',weights_only=True)['state_dict']);new.eval()
    rows=json.loads((cache/'val_rows.json').read_text())
    features=np.load(cache/'val_x.npy',mmap_mode='r')
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups[row['font_id']].append(row['group_id'])
    rng=np.random.default_rng(44);selected=set()
    for font,members in groups.items():selected.update(rng.choice(list(dict.fromkeys(members)),16,replace=False).tolist())
    indices=[i for i,row in enumerate(rows) if row['group_id'] in selected]
    candidates=[{'tolerance':tol,'smoothing':.8,'corner_angle':55} for tol in (.15,.25,.35,.45)]
    values=[[] for _ in candidates];old_values=[]
    for k,index in enumerate(indices):
        row=rows[index];x=torch.from_numpy(features[index].astype('float32'))[None]
        old_field=old(x)[0,0].numpy();new_field=new(x)[0,0].numpy()
        gt=row['vector'].replace('/vectors/','/images/').replace('.svg','__clean_256.png')
        with Image.open(data/gt) as im:target=im.convert('L').copy()
        svg,info=legacy_svg(old_field);before=render(svg)
        old_values.append({'sample_id':row['sample_id'],**compare(before,target),'anchors':info['cubic_segments']})
        for j,config in enumerate(candidates):
            svg,info=field_to_svg(new_field,**config);after=render(svg)
            values[j].append({'sample_id':row['sample_id'],**compare(after,target),'anchors':info['anchor_points'],
                              'same_source_topology':topology(after)==topology(target)})
        if (k+1)%16==0:print(f'Calibration {k+1}/{len(indices)} validation images',flush=True)
    old_summary={key:float(np.mean([x[key] for x in old_values])) for key in ('iou','mean_boundary_distance_px','anchors')}
    summaries=[]
    for config,results in zip(candidates,values):
        summary={'config':config,**{key:float(np.mean([x[key] for x in results])) for key in ('iou','mean_boundary_distance_px','anchors')},
            'topology_matches':sum(x['same_source_topology'] for x in results)}
        summary['eligible']=summary['iou']>=old_summary['iou']-.0015 and summary['mean_boundary_distance_px']<=old_summary['mean_boundary_distance_px']+.02
        summaries.append(summary)
    eligible=[s for s in summaries if s['eligible']]
    if not eligible:raise RuntimeError('No compact configuration met validation quality budget')
    selected=min(eligible,key=lambda s:s['anchors'])
    report={'split':'validation only','seed':44,'glyph_groups':len({rows[i]['group_id'] for i in indices}),
            'images':len(indices),'baseline':old_summary,'candidates':summaries,'selected':selected,
            'selection_rule':'Fewest mean anchors with mean IoU loss <=0.15 percentage points and mean boundary distance increase <=0.02 SVG pixel versus parent pipeline.'}
    (run/'export_calibration.json').write_text(json.dumps(report,indent=2)+'\n')
    (run/'export_config.json').write_text(json.dumps(selected['config'],indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=Path(__file__).resolve().parent/'run_v3')
    parser.add_argument('--parent-run',type=Path,default=Path('/workspace/glyph_vector_training/run_v2'))
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--data',type=Path,default=Path('/workspace/glyph_vector_dataset'))
    main(parser.parse_args())
