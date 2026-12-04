"""Factorial ground-truth SDF/corner ablation on known rounded geometry."""
import argparse
import io
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if os.name=='nt':os.add_dll_directory(r'C:\Program Files\Inkscape\bin')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v12_multi'))
import cairosvg
import numpy as np
import torch
from PIL import Image,ImageDraw
from compact_curves_v12 import field_to_svg
from exporter_v12 import _parse_svg_contours
from model_v10 import load_v10_model,predict_tiled_dual
from smooth_data import rounded_rect,labels,svg_for,input_from_gray,tangent


def measure(svg,r):
    bad=[];correct=[]
    for p in ET.fromstring(svg).findall('.//{http://www.w3.org/2000/svg}path'):
        for segs in _parse_svg_contours(p.get('d','')):
            pts=np.vstack([q for _,q in segs]);lo,hi=pts.min(0),pts.max(0)
            if not (40<lo[0]<80 and 180<hi[0]<220 and 40<lo[1]<90 and 170<hi[1]<220):continue
            for i,(_,q) in enumerate(segs):
                angle=float(np.degrees(np.arccos(np.clip(tangent(segs[i-1][1],True)@tangent(q,False),-1,1))))
                if angle>15:bad.append(angle)
                if angle>30:correct.append(q[0].tolist())
    return {'false_sharp_joins' if r else 'detected_sharp_joins':len(bad),
            'tangent_jumps_deg':bad}


def main(args):
    torch.set_num_threads(4);args.out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_v10_model(torch.load(args.checkpoint,map_location='cpu',weights_only=True),device)
    records=[]
    for inverse in (False,True):
        for r in (0,.75,1.5,3,6,12):
            contours=[rounded_rect(60.25,65.25,136,126,r)]
            if inverse:contours=[rounded_rect(10,10,236,236,16)]+contours
            gt=labels(contours);svg=svg_for(contours)
            im=Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(),output_width=768,output_height=768))).convert('L').resize((256,256),Image.Resampling.LANCZOS)
            sdf,cp=predict_tiled_dual(model,input_from_gray(im),device)
            tiles=[im.convert('RGB')]
            for name,field,corner in [('GT_SDF_GT_CP',gt[0],gt[1]),('GT_SDF_PRED_CP',gt[0],cp),
                                      ('PRED_SDF_GT_CP',sdf,gt[1]),('PRED_SDF_PRED_CP',sdf,cp)]:
                output,info=field_to_svg(field,corner_prob=corner,cleanup_mode='full')
                key=f'{"inverse" if inverse else "positive"}_r{r:g}_{name}'
                (args.out/(key+'.svg')).write_text(output)
                records.append({'case':key,'radius':r,'inverse':inverse,'variant':name,
                                **measure(output,r),'anchors':info['anchor_points']})
                tiles.append(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=output.encode()))).convert('RGB'))
            sheet=Image.new('RGB',(256*5,284),'white');d=ImageDraw.Draw(sheet)
            for i,(label,tile) in enumerate(zip(['GT','GT SDF + GT CP','GT SDF + PRED CP','PRED SDF + GT CP','PRED SDF + PRED CP'],tiles)):
                sheet.paste(tile,(i*256,28));d.text((i*256+3,7),label,fill='black')
            sheet.save(args.out/f'{"inverse" if inverse else "positive"}_r{r:g}.png')
    (args.out/'results.json').write_text(json.dumps({'records':records,
        'note':'Direct compact-curve fitter; production fallback is intentionally bypassed to expose errors.'},indent=2)+'\n')
    for v in ['GT_SDF_GT_CP','GT_SDF_PRED_CP','PRED_SDF_GT_CP','PRED_SDF_PRED_CP']:
        rows=[q for q in records if q['variant']==v and q['radius']>=3]
        print(v,'false joins radius >=3:',sum(q['false_sharp_joins'] for q in rows),'/',len(rows),'cases',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path,default=ROOT/'v12_multi/run_v12_embassy/best.pt')
    ap.add_argument('--out',type=Path,default=ROOT/'outputs/Gemini_m8w7_research/oracle')
    main(ap.parse_args())
