"""Small native-curve dataset for a corner-head pilot, with disjoint font families.

Labels come from original L/Q/C tangents, never from an AI raster trace. Q is
converted exactly to C. Rasterized white-on-black cards cover the FR failure.
"""
import argparse
import io
import json
import math
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')

if os.name == 'nt':
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')
import cairosvg
import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from matplotlib.path import Path as PolygonPath
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage
from scipy.spatial import cKDTree

SIZE = 256
ROOT = Path(__file__).resolve().parents[1]
WIN_FONTS = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'

import sys  # noqa: E402
sys.path.insert(0, str(ROOT / 'hoc_huan_luyen' / 'cong_cu'))
from font_tu_so import chia_font  # noqa: E402

# MỘT danh sách font; phần train/val/test do sổ font chung quyết (hoc_huan_luyen/so_font.json, BH-001/BH-013).
# Bản r2 (07/12/2026): Segoe UI (val cũ) đã được train ở các bước trước nên theo sổ về train; val mới là
# Trebuchet và Candara; thêm Franklin Gothic vào test. Thiếu font thì dừng (BH-006).
FONT_POOL = [WIN_FONTS / n for n in (
    'arial.ttf', 'arialbd.ttf', 'tahoma.ttf', 'tahomabd.ttf', 'verdana.ttf', 'verdanab.ttf',
    'segoeui.ttf', 'segoeuib.ttf',
    'trebuc.ttf', 'trebucbd.ttf', 'Candara.ttf', 'Candarab.ttf',
    'calibri.ttf', 'calibrib.ttf', 'framd.ttf',
)]
CHIA_FONT = chia_font(FONT_POOL, nguon='v13_corner_pilot', so_nhom_toi_thieu={'val': 2, 'test': 2})
FONT_SPLITS = {ph: [t[0] for t in CHIA_FONT.danh_sach(ph)] for ph in ('train', 'val', 'test')}


class NativePen(BasePen):
    def __init__(self, gs):
        super().__init__(gs)
        self.contours, self.current, self.start, self.pos = [], [], None, None

    def _moveTo(self, p):
        self.start = self.pos = np.array(p, float)
        self.current = []

    def _lineTo(self, p):
        p = np.array(p, float)
        if np.linalg.norm(p-self.pos) > 1e-8:
            self.current.append(('L', np.array([self.pos, p])))
        self.pos = p

    def _curveToOne(self, a, b, c):
        self.current.append(('C', np.array([self.pos, a, b, c], float)))
        self.pos = np.array(c, float)

    def _qCurveToOne(self, a, b):
        a, b = np.array(a, float), np.array(b, float)
        self._curveToOne(self.pos+(a-self.pos)*2/3, b+(a-b)*2/3, b)

    def _closePath(self):
        self._lineTo(self.start)
        if self.current:
            self.contours.append(self.current)
        self.current = []

    def _endPath(self):
        self._closePath()


def unit(v):
    return v/max(np.linalg.norm(v), 1e-12)


def tangent(q, end):
    candidates = q[-1]-q[-2::-1] if end else q[1:]-q[0]
    return next((unit(v) for v in candidates if np.linalg.norm(v)>1e-8), np.zeros(2))


def sample(q):
    n = max(3, int(np.ceil(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()/.15))+1)
    t = np.linspace(0,1,n)[:,None]
    if len(q)==2:
        return (1-t)*q[0]+t*q[-1]
    return (1-t)**3*q[0]+3*(1-t)**2*t*q[1]+3*(1-t)*t*t*q[2]+t**3*q[3]


def rounded_rect(x, y, w, h, r):
    k = .5522847498307936
    if r == 0:
        p = [np.array(v,float) for v in [(x,y),(x+w,y),(x+w,y+h),(x,y+h)]]
        return [('L',np.array([p[i],p[(i+1)%4]])) for i in range(4)]
    return [
        ('L',np.array([[x+r,y],[x+w-r,y]])),
        ('C',np.array([[x+w-r,y],[x+w-r+k*r,y],[x+w,y+r-k*r],[x+w,y+r]])),
        ('L',np.array([[x+w,y+r],[x+w,y+h-r]])),
        ('C',np.array([[x+w,y+h-r],[x+w,y+h-r+k*r],[x+w-r+k*r,y+h],[x+w-r,y+h]])),
        ('L',np.array([[x+w-r,y+h],[x+r,y+h]])),
        ('C',np.array([[x+r,y+h],[x+r-k*r,y+h],[x,y+h-r+k*r],[x,y+h-r]])),
        ('L',np.array([[x,y+h-r],[x,y+r]])),
        ('C',np.array([[x,y+r],[x,y+r-k*r],[x+r-k*r,y],[x+r,y]])),
    ]


def svg_for(contours):
    cmds=[]
    for segs in contours:
        cmds.append('M '+' '.join(map(str,segs[0][1][0])))
        for op,q in segs:
            cmds.append(op+' '+' '.join(f'{v:.6f}' for v in q[1:].ravel()))
        cmds.append('Z')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256">'
            '<rect width="256" height="256" fill="white"/>'
            '<path fill="black" fill-rule="evenodd" d="'+' '.join(cmds)+'"/></svg>')


def labels(contours):
    yy,xx=np.mgrid[:SIZE,:SIZE]
    queries=np.column_stack((xx.ravel()+.5,yy.ravel()+.5))
    inside=np.zeros(SIZE*SIZE,bool)
    samples, kinds, corners=[],[],[]
    for segs in contours:
        ring=[]
        for i,(op,q) in enumerate(segs):
            pts=sample(q)
            ring.extend(pts[:-1])
            samples.extend(pts)
            kinds.extend([0 if op=='L' else 1]*len(pts))
            angle=np.degrees(np.arccos(np.clip(tangent(segs[i-1][1],True)@tangent(q,False),-1,1)))
            if angle>=25:
                corners.append(q[0])
        inside ^= PolygonPath(np.array(ring+[ring[0]]),closed=True).contains_points(queries)
    distance,nearest=cKDTree(np.array(samples)).query(queries)
    sdf=np.clip(distance*np.where(inside,1.,-1.)/12,-1,1).reshape(SIZE,SIZE)
    # A true corner is a tangent discontinuity. Smooth curve tessellation vertices
    # are never promoted to labels, even at very small rounding radii.
    if corners:
        dc=cKDTree(np.array(corners)).query(queries)[0]
        corner=np.exp(-dc**2/(2*1.0**2)).reshape(SIZE,SIZE)
    else:
        corner=np.zeros((SIZE,SIZE))
    near=(distance.reshape(SIZE,SIZE)<2.5)
    safe=(corner<.02)&near
    smooth=safe&(np.array(kinds)[nearest].reshape(SIZE,SIZE)==1)
    straight=safe&~smooth
    return np.stack([sdf,corner,smooth,straight]).astype(np.float32)


def input_from_gray(im):
    ink=1.-np.asarray(im,dtype=np.float32)/255.
    mask=ink>=.5
    d=ndimage.distance_transform_edt(mask)-ndimage.distance_transform_edt(~mask)
    d=d-np.sign(d)*.5+ink-mask.astype(np.float32)
    return np.stack([ink,np.clip(d/12,-1,1)]).astype(np.float32)


def glyph_contours(font, text, height, cx, cy):
    gs=font.getGlyphSet();cmap=font.getBestCmap();adv=font['hmtx'].metrics
    raw=NativePen(gs); x=0.
    for ch in text:
        name=cmap[ord(ch)]
        gs[name].draw(TransformPen(raw,(1,0,0,1,x,0)))
        x+=adv[name][0]
    pts=np.vstack([q for segs in raw.contours for _,q in segs])
    lo,hi=pts.min(0),pts.max(0)
    s=min(height/(hi[1]-lo[1]),200/(hi[0]-lo[0]))
    for segs in raw.contours:
        for _,q in segs:
            q[:]=(q-(lo+hi)/2)*[s,-s]+[cx,cy]
    return raw.contours


def generate(args):
    args.out.mkdir(parents=True,exist_ok=True)
    all_meta={}
    preview=[]
    for split,n,seed in [('train',args.train,1301),('val',args.val,1302),('test',args.test,1303)]:
        rng=np.random.default_rng(seed)
        fonts=[(Path(fp).name,TTFont(fp)) for fp in FONT_SPLITS[split]]
        if not fonts:
            raise RuntimeError(f'No fonts for {split}')
        xs,ys,meta=[],[],[]
        fonts_path=[(Path(fp).name,fp) for fp in FONT_SPLITS[split]]
        fonts_path=dict(fonts_path)
        for i in range(n):
            inverse=bool(i%2)
            if i%4 != 0:
                name,font=fonts[(i//2)%len(fonts)]
                text=['FR','FR','R','F','PBR','R8','EPR'][int(rng.integers(7))]
                height=float(rng.choice([28,40,52,72,104,144]))
                contours=glyph_contours(font,text,height,128+rng.uniform(-6,6),128+rng.uniform(-6,6))
                category='font_inverse' if inverse else 'font_positive'
            else:
                name='analytic';text='rounded_rect'
                r=float(rng.choice([0,.5,1,1.5,2,3,5,8,16]))
                w,h=rng.uniform(60,150),rng.uniform(55,155)
                contours=[rounded_rect(128-w/2,128-h/2,w,h,r)]
                category=f'primitive_r{r:g}'
                # Alternate primitive polarity as well (i%2 alone is always false).
                inverse=bool((i//4)%2)
            if inverse:
                contours=[rounded_rect(12,12,232,232,float(rng.choice([0,8,16,24])))]+contours
            svg=svg_for(contours)
            target=labels(contours)
            ss=3
            clean=Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(),
                    output_width=SIZE*ss,output_height=SIZE*ss))).convert('L').resize((SIZE,SIZE),Image.Resampling.LANCZOS)
            mode=['clean','downscale','blur','jpeg'][int(rng.integers(4))]
            im=clean
            if mode=='downscale':
                low=int(rng.integers(96,193));im=im.resize((low,low),Image.Resampling.LANCZOS).resize((SIZE,SIZE),Image.Resampling.LANCZOS)
            elif mode=='blur':
                im=im.filter(ImageFilter.GaussianBlur(float(rng.uniform(.25,.7))))
            elif mode=='jpeg':
                b=io.BytesIO();im.save(b,format='JPEG',quality=int(rng.integers(65,96)));b.seek(0);im=Image.open(b).convert('L')
            xs.append(input_from_gray(im));ys.append(target)
            meta.append({'font':name,'nhom':(CHIA_FONT.nhom_cua(dict(fonts_path)[name]) if name in fonts_path else None),
                         'text':text,'inverse':inverse,'category':category,'degradation':mode})
            if i<12:
                preview.append((split,im.copy()))
                (args.out/f'{split}_{i:03d}_gt.svg').write_text(svg)
            if (i+1)%32==0:
                print(split,i+1,'/',n,flush=True)
        np.savez_compressed(args.out/f'{split}.npz',x=np.array(xs,dtype=np.float16),y=np.array(ys,dtype=np.float16))
        (args.out/f'{split}_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
        all_meta[split]={'samples':n,'fonts':[name for name,_ in fonts],
                         'inverse_samples':sum(m['inverse'] for m in meta)}
    sheet=Image.new('RGB',(6*192,math.ceil(len(preview)/6)*216),'white');d=ImageDraw.Draw(sheet)
    for i,(split,im) in enumerate(preview):
        x=(i%6)*192;y=(i//6)*216
        sheet.paste(im.resize((192,192)).convert('RGB'),(x,y+24));d.text((x+4,y+6),split,fill='black')
    sheet.save(args.out/'preview.png')
    (args.out/'manifest.json').write_text(json.dumps({'splits':all_meta,'source_user_image_used':False,
        'target_channels':['sdf','true_corner','smooth_curve_band','straight_band'],
        'sdf_distance_note':'distance to native curves sampled at <=0.15 px control-polygon step; approximate',
        'family_split':'theo sổ font chung (hoc_huan_luyen/so_font.json)','so_font':CHIA_FONT.meta_font()},indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'v13_research/data_pilot_r2')
    ap.add_argument('--train',type=int,default=128)
    ap.add_argument('--val',type=int,default=32)
    ap.add_argument('--test',type=int,default=32)
    generate(ap.parse_args())
