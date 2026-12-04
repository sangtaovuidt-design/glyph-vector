"""Bounded corner-head-only fine-tune; never overwrites a production checkpoint.

This tests new native tangent labels and reverse typography. Geometry is frozen.
Model promotion requires a later full SVG/radius/tangent regression gate.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v12_multi'))
from model_v10 import load_v10_model


class PilotDataset(Dataset):
    def __init__(self,cache,split,replay=0):
        data=np.load(cache/f'{split}.npz')
        self.x,self.y=data['x'],data['y']
        self.n=len(self.x)
        self.rx=self.ry=self.ri=None
        self.chosen=[]
        if replay:
            p=ROOT/'v9_multi/data_cache'
            self.rx=np.load(p/f'{split}_x.npy',mmap_mode='r')
            self.ry=np.load(p/f'{split}_yw.npy',mmap_mode='r')
            self.ri=np.load(p/f'{split}_indices.npy')
            self.chosen=np.random.default_rng(1337).choice(len(self.ri),min(replay,len(self.ri)),replace=False)

    def __len__(self):
        return self.n+len(self.chosen)

    def __getitem__(self,i):
        if i<self.n:
            return torch.from_numpy(self.x[i].astype('float32')),torch.from_numpy(self.y[i].astype('float32'))
        j=self.chosen[i-self.n]
        y=np.zeros((4,256,256),np.float32)
        y[:2]=self.ry[self.ri[j]].astype('float32')
        return torch.from_numpy(self.rx[j].astype('float32')),torch.from_numpy(y)


def peaks(arr,threshold=.42):
    mask=(arr>=ndimage.maximum_filter(arr,size=3)-1e-6)&(arr>=threshold)
    labels,n=ndimage.label(mask)
    return np.array(ndimage.center_of_mass(mask,labels,list(range(1,n+1)))).reshape(-1,2) if n else np.zeros((0,2))


@torch.inference_mode()
def evaluate(model,ds,device):
    model.eval()
    tp=fp=fn=smooth_fp=0
    for x,y in DataLoader(ds,batch_size=4):
        _,c=model(x.to(device))
        probs=torch.sigmoid(c.float()).cpu().numpy()[:,0]
        for p,t in zip(probs,y.numpy()):
            pp,tt=peaks(p),peaks(t[1])
            if len(pp) and len(tt):
                dist=np.linalg.norm(pp[:,None]-tt[None,:],axis=2)
                # Penalize invalid matches first, then optimize valid distances.
                cost=np.where(dist<=2.,dist,1e6)
                a,b=linear_sum_assignment(cost)
                matched=int((dist[a,b]<=2).sum())
            else:
                matched=0
            tp+=matched;fp+=len(pp)-matched;fn+=len(tt)-matched
            for py,px in pp:
                if t[2,int(round(py)),int(round(px))]>.5:
                    smooth_fp+=1
    precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
    return {'samples':len(ds),'precision':precision,'recall':recall,
            'f1':2*tp/max(1,2*tp+fp+fn),'false_peaks_per_image':fp/len(ds),
            'smooth_false_peaks_per_image':smooth_fp/len(ds),'tp':tp,'fp':fp,'fn':fn}


def main(args):
    torch.set_num_threads(4);torch.manual_seed(1304);np.random.seed(1304)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda' and not args.allow_cpu:
        raise RuntimeError('Pilot expects CUDA; --allow-cpu explicitly permits a slow CPU run')
    if (args.run/'summary.json').exists() or (args.run/'history.jsonl').exists():
        raise RuntimeError('Use a new --run directory to preserve the earlier experiment')
    args.run.mkdir(parents=True,exist_ok=True)
    bundle=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=load_v10_model(bundle,device)
    params=[]
    for name,p in model.named_parameters():
        p.requires_grad=name.startswith('corner_head.')
        if p.requires_grad:params.append(p)
    original={n:p.detach().cpu().clone() for n,p in model.named_parameters() if not p.requires_grad}
    ds=PilotDataset(args.cache,'train',replay=128)
    val=PilotDataset(args.cache,'val')
    replay=PilotDataset(args.cache,'val',replay=64)
    # Replay-only validation, excluding the new samples from the replay gate.
    replay_val=torch.utils.data.Subset(replay,list(range(replay.n,len(replay))))
    base=evaluate(model,val,device);base_replay=evaluate(model,replay_val,device)
    print('BASE '+json.dumps({'val':base,'replay':base_replay}),flush=True)
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=1e-4)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(1304))
    best_score=base['f1']-.03*base['smooth_false_peaks_per_image']
    best_epoch=0
    torch.save({**bundle,'revision':'v13-corner-pilot-unmodified-baseline','epoch':0},args.run/'best.pt')
    start=time.monotonic()
    for ep in range(1,args.epochs+1):
        model.train();total=0.
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            _,logit=model(x)
            target=y[:,1:2].clamp(0,1)
            near=(y[:,0:1].abs()<.4).float()
            weight=(near+.04)*torch.where(target>=.38,5.,1.)
            # Extra hard negatives only on known smooth native curve interiors.
            weight=weight+3.*y[:,2:3]*(target<.02)
            bce=F.binary_cross_entropy_with_logits(logit.float(),target,reduction='none')
            loss=(bce*weight).mean()+3.5*(bce*target.square()*(near+.04)).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(params,1.)
            optimizer.step();total+=float(loss.detach())*len(x)
        vm=evaluate(model,val,device);rm=evaluate(model,replay_val,device)
        gate=(vm['recall']>=base['recall']-.02 and rm['recall']>=base_replay['recall']-.03
              and rm['f1']>=base_replay['f1']-.02)
        score=vm['f1']-.03*vm['smooth_false_peaks_per_image']
        rec={'epoch':ep,'loss':total/len(ds),'val':vm,'replay':rm,'gate':gate,'score':score,
             'seconds_total':time.monotonic()-start}
        ckpt={**bundle,'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
              'revision':'v13-corner-pilot-experimental','epoch':ep,'pilot_metrics':rec}
        torch.save(ckpt,args.run/'last.pt')
        if gate and score>best_score:
            best_score,best_epoch=score,ep;torch.save(ckpt,args.run/'best.pt')
        with (args.run/'history.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
        print('EPOCH '+json.dumps(rec),flush=True)
    frozen_unchanged=all(torch.equal(p.detach().cpu(),original[n]) for n,p in model.named_parameters() if n in original)
    selected=torch.load(args.run/'best.pt',map_location='cpu',weights_only=True)
    model=load_v10_model(selected,device)
    # Held-out test is used once after selection, never in epoch selection.
    test=evaluate(model,PilotDataset(args.cache,'test'),device)
    summary={'status':'research_pilot_only_not_production','device':str(device),
        'baseline':base,'baseline_replay':base_replay,'selected_epoch':best_epoch,
        'held_out_test':test,'frozen_sdf_and_trunk_unchanged':frozen_unchanged,
        'epochs':args.epochs,'train_samples_including_replay':len(ds),
        'seconds':time.monotonic()-start,'user_image_in_training':False,
        'needs_full_svg_gate':True}
    (args.run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('SUMMARY '+json.dumps(summary),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path,default=ROOT/'v13_research/data_pilot')
    ap.add_argument('--checkpoint',type=Path,default=ROOT/'v12_multi/run_v12_embassy/best.pt')
    ap.add_argument('--run',type=Path,default=ROOT/'v13_research/run_corner_pilot')
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--allow-cpu',action='store_true')
    main(ap.parse_args())
