import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader

from model import GlyphBoundaryNet,MODEL_CONFIG


class GeometricDataset(Dataset):
    def __init__(self,cache,targets,split):
        self.x=np.load(cache/f'{split}_x.npy',mmap_mode='r')
        self.y=np.load(targets/f'{split}_y.npy',mmap_mode='r')
        self.index=np.load(cache/f'{split}_indices.npy')
    def __len__(self):return len(self.x)
    def __getitem__(self,i):return torch.from_numpy(self.x[i].astype('float32')),torch.from_numpy(self.y[self.index[i]].astype('float32'))


def loss_fn(pred,target):
    weights=1+5*torch.exp(-target.abs()*6)
    distance=(F.smooth_l1_loss(pred,target,reduction='none',beta=.05)*weights).mean()
    error=pred-target
    band=(target.abs()<.375).float()
    dx=(error[:,:,:,2:]-error[:,:,:,:-2])/2
    dy=(error[:,:,2:,:]-error[:,:,:-2,:])/2
    gradient=(dx.square()*band[:,:,:,1:-1]).mean()+(dy.square()*band[:,:,1:-1,:]).mean()
    lap=(error[:,:,1:-1,2:]+error[:,:,1:-1,:-2]+error[:,:,2:,1:-1]+error[:,:,:-2,1:-1]-4*error[:,:,1:-1,1:-1])
    curvature=(lap.square()*band[:,:,1:-1,1:-1]).mean()
    return distance+.5*gradient+.1*curvature


@torch.inference_mode()
def evaluate(model,loader):
    model.eval();loss=0.;iou=0.;count=0
    for x,y in loader:
        prediction=model(x);p=prediction>0;t=y>0
        loss+=loss_fn(prediction,y).item()*len(x)
        iou+=((p&t).sum((1,2,3)).float()/(p|t).sum((1,2,3)).float().clamp_min(1)).sum().item()
        count+=len(x)
    return {'geometric_loss':loss/count,'mask_iou':iou/count}


def main(args):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.manual_seed(43);np.random.seed(43);random.seed(43)
    args.run.mkdir(parents=True,exist_ok=True)
    parent=torch.load(args.parent,weights_only=True,map_location='cpu')
    model=GlyphBoundaryNet();model.load_state_dict(parent['state_dict'])
    train=DataLoader(GeometricDataset(args.cache,args.targets,'train'),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(43))
    val=DataLoader(GeometricDataset(args.cache,args.targets,'val'),batch_size=64)
    baseline=evaluate(model,val)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=args.lr*.1)
    config={'architecture':MODEL_CONFIG,'revision':'v3-geometric-finetune','parent_checkpoint_sha256':hashlib.sha256(args.parent.read_bytes()).hexdigest(),
        'parent_epoch':parent['epoch'],'additional_epochs_planned':args.epochs,'learning_rate':args.lr,'seed':43,
        'loss':'Weighted continuous geometric SDF Smooth L1 plus gradient and Hessian residual matching',
        'selection':'Lowest validation geometric loss subject to mask IoU no more than 0.002 below parent on the same geometric targets',
        'baseline_validation':baseline,'source_training_images':4677,'source_validation_images':1166,
        'test_used_for_selection':False,'cache_path':str(args.cache),'target_path':str(args.targets)}
    (args.run/'run_config.json').write_text(json.dumps(config,indent=2)+'\n')
    print('BASELINE '+json.dumps(baseline),flush=True)
    best=float('inf');stale=0;start=time.monotonic();history=[];best_epoch=None
    for epoch in range(1,args.epochs+1):
        model.train();total=0.;count=0;t0=time.monotonic()
        for x,y in train:
            optimizer.zero_grad(set_to_none=True);pred=model(x);loss=loss_fn(pred,y)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            total+=loss.item()*len(x);count+=len(x)
        metrics=evaluate(model,val)
        record={'additional_epoch':epoch,'train_geometric_loss':total/count,'val_geometric_loss':metrics['geometric_loss'],
            'val_mask_iou':metrics['mask_iou'],'seconds':time.monotonic()-t0,'elapsed_seconds':time.monotonic()-start}
        history.append(record)
        checkpoint={'state_dict':model.state_dict(),'model_config':MODEL_CONFIG,'epoch':parent['epoch']+epoch,
            'additional_epoch':epoch,'parent_epoch':parent['epoch'],'revision':'v3-geometric-finetune','val_metrics':metrics,
            'parent_checkpoint_sha256':config['parent_checkpoint_sha256']}
        if metrics['mask_iou']>=baseline['mask_iou']-.002 and metrics['geometric_loss']<best-1e-7:
            best=metrics['geometric_loss'];best_epoch=epoch;stale=0
            torch.save(checkpoint,args.run/'best.pt')
        else:stale+=1
        torch.save(checkpoint,args.run/'last.pt')
        with (args.run/'history.jsonl').open('a' if epoch>1 else 'w') as stream:stream.write(json.dumps(record)+'\n')
        print('EPOCH '+json.dumps(record),flush=True)
        scheduler.step()
        if stale>=4:break
    if best_epoch is None:raise RuntimeError('No fine-tuned checkpoint passed validation guard; original weights preserved separately.')
    summary={'status':'completed','additional_epochs_run':len(history),'best_additional_epoch':best_epoch,
        'parent_epoch':parent['epoch'],'selected_lineage_epoch':parent['epoch']+best_epoch,'best_val_geometric_loss':best,
        'parent_val_geometric_loss':baseline['geometric_loss'],'seconds':time.monotonic()-start,
        'test_used_for_selection':False,'weights_changed':True}
    (args.run/'training_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('COMPLETED '+json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('/workspace/glyph_vector_training/run_v2/cache'))
    parser.add_argument('--targets',type=Path,default=Path(__file__).resolve().parent/'run_v3/targets')
    parser.add_argument('--parent',type=Path,default=Path('/workspace/glyph_vector_training/run_v2/best.pt'))
    parser.add_argument('--run',type=Path,default=Path(__file__).resolve().parent/'run_v3')
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--lr',type=float,default=.0003)
    main(parser.parse_args())
