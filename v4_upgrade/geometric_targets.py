"""Build continuous geometric targets from the original SVG Bezier outlines."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from matplotlib.path import Path as PolygonPath
from scipy.spatial import cKDTree


def outline_contours(commands):
    contours=[]
    current=[]
    point=None
    start=None
    for command in commands:
        op=command['op']
        values=np.array(command['values'],dtype=float).reshape(-1,2)/2
        if op=='M':
            point=values[0];start=point.copy();current=[point.copy()]
        elif op in ('L','Q','C'):
            controls=np.vstack((point,values))
            length=np.linalg.norm(np.diff(controls,axis=0),axis=1).sum()
            count=max(2,int(math.ceil(length/.25))+1)
            t=np.linspace(0,1,count)[:,None]
            if op=='L': points=(1-t)*point+t*values[0]
            elif op=='Q': points=(1-t)**2*point+2*(1-t)*t*values[0]+t*t*values[1]
            else: points=(1-t)**3*point+3*(1-t)**2*t*values[0]+3*(1-t)*t*t*values[1]+t**3*values[2]
            current.extend(points[1:]);point=values[-1]
        elif op=='Z':
            if np.linalg.norm(point-start)>1e-10:
                count=max(2,int(math.ceil(np.linalg.norm(point-start)/.25))+1)
                current.extend(np.linspace(point,start,count)[1:])
            elif np.linalg.norm(np.asarray(current)[-1]-start)>1e-10:current.append(start.copy())
            contours.append(np.array(current));current=[]
    return contours


def geometric_sdf(commands):
    contours=outline_contours(commands)
    y,x=np.mgrid[:128,:128]
    queries=np.column_stack((x.ravel()+.5,y.ravel()+.5))
    winding=np.zeros(len(queries),dtype=np.int16)
    first,second=[],[]
    for contour in contours:
        if len(contour)<3:continue
        if np.linalg.norm(contour[0]-contour[-1])>1e-10:contour=np.vstack((contour,contour[0]))
        area=np.sum(contour[:-1,0]*contour[1:,1]-contour[1:,0]*contour[:-1,1])/2
        inside=PolygonPath(contour,closed=True).contains_points(queries)
        winding+=inside.astype(np.int16)*(1 if area>0 else -1)
        a,b=contour[:-1],contour[1:]
        valid=np.linalg.norm(b-a,axis=1)>1e-10
        first.extend(a[valid]);second.extend(b[valid])
    first,second=np.array(first),np.array(second)
    centers=(first+second)/2
    tree=cKDTree(centers)
    _,indices=tree.query(queries,k=min(4,len(centers)),workers=1)
    if indices.ndim==1:indices=indices[:,None]
    a,b=first[indices],second[indices]
    direction=b-a
    delta=queries[:,None]-a
    t=np.clip(np.sum(delta*direction,axis=2)/np.sum(direction*direction,axis=2),0,1)
    distance=np.sqrt(np.min(np.sum((delta-t[:,:,None]*direction)**2,axis=2),axis=1))
    sign=np.where(winding!=0,1,-1)
    return np.clip(distance*sign/8,-1,1).reshape(1,128,128).astype(np.float16)


def prepare(data,old_cache,output):
    output.mkdir(parents=True,exist_ok=True)
    reports={}
    for split in ('train','val','test'):
        rows=json.loads((old_cache/f'{split}_rows.json').read_text())
        labels={r['group_id']:r['label'] for r in rows}
        groups=list(dict.fromkeys(r['group_id'] for r in rows))
        target=np.lib.format.open_memmap(output/f'{split}_y.npy',mode='w+',dtype=np.float16,shape=(len(groups),1,128,128))
        for i,group in enumerate(groups):
            label=json.loads((data/labels[group]).read_text())
            target[i]=geometric_sdf(label['commands'])
            if (i+1)%400==0:print(f'Geometric targets {split}: {i+1}/{len(groups)}',flush=True)
        target.flush()
        reports[split]={'images':len(rows),'glyphs':len(groups)}
        print(f'Completed geometric targets {split}: {len(groups)}',flush=True)
    (output/'target_metadata.json').write_text(json.dumps({'method':'Nonzero-winding signed distance to densely sampled source Bezier segments; analytic segment projections, spacing <=0.25 model pixels',
        'model_resolution':[128,128],'scale':8,'splits':reports},indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('/workspace/glyph_vector_dataset'))
    parser.add_argument('--old-cache',type=Path,default=Path('/workspace/glyph_vector_training/run_v2/cache'))
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'run_v3/targets')
    args=parser.parse_args();prepare(args.data,args.old_cache,args.output)
