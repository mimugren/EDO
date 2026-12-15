"""Train the CSG heightmap bottleneck and export reproducible CPU decoder outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
import numpy as np
import torch
from csg_latent_model import CSGAutoencoder,objective,load

def save(path,obj):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2),encoding='utf-8');temp.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--epochs',type=int,default=120);p.add_argument('--batch',type=int,default=64);p.add_argument('--threads',type=int,default=4);p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if torch.version.cuda is not None:raise RuntimeError('CPU-only build required')
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(20261120);torch.use_deterministic_algorithms(True)
    a.run.mkdir(parents=True,exist_ok=a.resume)
    ds=np.load(a.dataset/'heightmaps.npy',mmap_mode='r');splits=dict(np.load(a.dataset/'splits.npz'));manifest=json.loads((a.dataset/'manifest.json').read_text())
    joined=np.concatenate(list(splits.values()));assert np.array_equal(np.sort(joined),np.arange(len(ds)))
    with (a.dataset/'heightmaps.npy').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==manifest['sha256']
    train=torch.from_numpy(np.array(ds[splits['train']],copy=True));val=torch.from_numpy(np.array(ds[splits['validation']],copy=True))
    model=CSGAutoencoder(ds.shape[-1],128)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=8,min_lr=2e-5)
    best=float('inf');stale=0;start_epoch=1;history=[];best_epoch=0
    if a.resume:
        s=torch.load(a.run/'latest.pt',weights_only=True,map_location='cpu');assert s['dataset_sha256']==manifest['sha256']
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);scheduler.load_state_dict(s['scheduler'])
        history=s['history'];best=s['best'];best_epoch=s['best_epoch'];stale=s['stale'];start_epoch=s['epoch']+1
    else:
        prov=a.run/'provenance';prov.mkdir()
        for name in ('csg_shapes.py','csg_latent_model.py','train_csg_latent.py'):shutil.copy2(Path(__file__).parent/name,prov/name)
        save(a.run/'config.json',{'dataset':str(a.dataset.resolve()),'resolution':ds.shape[-1],'latent_dim':128,'epochs':a.epochs,'batch':a.batch,'threads':a.threads,'seed':20261120,'latent_noise_std':.01,'mask_threshold':.5,'height_gate':.05,'device':'cpu','torch':str(torch.__version__)})
    began=time.perf_counter()
    with (a.run/'training.log').open('a',encoding='utf-8',buffering=1) as log:
        for epoch in range(start_epoch,a.epochs+1):
            tic=time.perf_counter();model.train();total=0
            order=torch.randperm(len(train),generator=torch.Generator().manual_seed(20261120+epoch))
            for i in range(0,len(train),a.batch):
                x=train[order[i:i+a.batch]];opt.zero_grad(set_to_none=True)
                heads,z=model(x,noise=.01);loss=objective(heads,x)
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total+=float(loss.detach())*len(x)
            model.eval();vl=0;ious=0;mae=0
            with torch.inference_mode():
                for i in range(0,len(val),a.batch):
                    x=val[i:i+a.batch];heads,z=model(x);vl+=float(objective(heads,x))*len(x)
                    y=torch.where((heads[0]>=0)&(heads[1]>=.05),heads[1],0);m=x>=.05;n=y>=.05
                    ious+=float(((m&n).sum((1,2,3))/(m|n).sum((1,2,3)).clamp_min(1)).sum());mae+=float((x-y).abs().mean())*len(x)
            vl/=len(val);scheduler.step(vl)
            if vl<best:best=vl;best_epoch=epoch;stale=0
            else:stale+=1
            row={'epoch':epoch,'train_loss':total/len(train),'val_loss':vl,'val_iou':ious/len(val),'val_mae':mae/len(val),'seconds':time.perf_counter()-tic,'lr':opt.param_groups[0]['lr']};history.append(row)
            state={'model':model.state_dict(),'resolution':ds.shape[-1],'latent_dim':128,'dataset_sha256':manifest['sha256'],'epoch':epoch,'best':best,'best_epoch':best_epoch,'mask_threshold':.5,'height_gate':.05}
            if epoch==best_epoch:torch.save(state,a.run/'best.pt')
            torch.save({**state,'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'stale':stale,'history':history},a.run/'latest.pt')
            save(a.run/'history.json',history);save(a.run/'status.json',{'status':'training','epoch':epoch,'best_epoch':best_epoch,'validation_iou':row['val_iou'],'validation_mae':row['val_mae'],'session_seconds':time.perf_counter()-began,'device':'cpu'})
            message=f"epoch={epoch:03d} loss={vl:.4f} IoU={row['val_iou']:.4f} MAE={row['val_mae']:.4f} sec={row['seconds']:.1f} best={best_epoch}"
            log.write(message+'\n')
            if epoch<=3 or epoch%5==0:print(message,flush=True)
            if stale>=30:break
    save(a.run/'status.json',{'status':'trained','epoch':epoch,'best_epoch':best_epoch,'best_validation_loss':best,'device':'cpu','session_seconds':time.perf_counter()-began})
    print(json.dumps({'status':'trained','best_epoch':best_epoch,'run':str(a.run)}),flush=True)

if __name__=='__main__':main()
