"""CPU AE + learned deblurring, supervised on final continuous heights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from model import DeblurredHeightmapAE, HeightmapAE, load_model
from train import save_json, checkpoint, errors, utc
from generate import gate_height


def mask_loss(y,x,cfg):
    """Differentiable occupancy supervision at the application gate."""
    threshold=cfg['threshold'];temperature=cfg['temperature']
    if temperature<=0 or not 0<threshold<=1:raise ValueError('Invalid mask temperature/threshold')
    target=(x>=threshold).to(y.dtype)
    logits=(y-threshold)/temperature
    bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,target)
    soft=torch.sigmoid(logits)
    axes=(1,2,3)
    dice=1-((2*(soft*target).sum(axes)+1e-6)/(soft.sum(axes)+target.sum(axes)+1e-6)).mean()
    return cfg['bce_weight']*bce+cfg['dice_weight']*dice


def loss_fn(y,x,cfg):
    dx=(y[:,:,:,1:]-y[:,:,:,:-1])-(x[:,:,:,1:]-x[:,:,:,:-1])
    dy=(y[:,:,1:,:]-y[:,:,:-1,:])-(x[:,:,1:,:]-x[:,:,:-1,:])
    # Weight actual height variation, not binary occupancy or a sharpened target.
    loss=(y-x).abs().mean()+cfg['mse_weight']*(y-x).square().mean()+cfg['gradient_weight']*(dx.abs().mean()+dy.abs().mean())/2
    if cfg.get('mask_loss'):loss=loss+mask_loss(y,x,cfg['mask_loss'])
    return loss


def extended_errors(x,y,gate):
    result=errors(x,y,gate)
    gradients=[]; edge_errors=[]
    for axis in (2,3):
        actual=np.diff(x,axis=axis); delta=np.abs(np.diff(y,axis=axis)-actual)
        gradients.append(float(delta.mean()))
        mask=np.abs(actual)>.05
        edge_errors.append((float(delta[mask].sum()),int(mask.sum())))
    result['gradient_mae']=sum(gradients)/2
    result['target_edge_gradient_mae']=sum(v for v,n in edge_errors)/max(sum(n for v,n in edge_errors),1)
    return result


def predict(model,x,batch,intermediate=False):
    result=[]
    with torch.inference_mode():
        for begin in range(0,len(x),batch):
            t=torch.from_numpy(np.array(x[begin:begin+batch],copy=True))
            y=model.ae(t) if intermediate else model(t)
            result.append(y.numpy())
    return np.concatenate(result)


def plots(out,x,baseline,before,after,positions,history,names=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=names or ['Straight / angular','Curved ribbons','Branching ridges','Stepped platforms','Smooth relief','Mixed','Prior worst case']
    for count,filename in [(3,'comparison_preview.png'),(len(positions),'comparison_all.png')]:
        fig,axs=plt.subplots(count,4,figsize=(10,2.35*count),layout='constrained')
        for row,pos in enumerate(positions[:count]):
            for col,a in enumerate([x,baseline,before,after]):
                axs[row,col].imshow(a[pos,0],vmin=0,vmax=1,cmap='viridis',origin='lower',interpolation='nearest')
                axs[row,col].set_xticks([]);axs[row,col].set_yticks([])
                if row==0:axs[row,col].set_title(['Original','Previous AE','Fine-tuned AE raw','After deblurring'][col],fontsize=10)
            axs[row,0].set_ylabel(names[row],fontsize=9)
        fig.savefig(out/filename,dpi=110);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3),layout='constrained')
    for key in ('train_loss','val_loss'):axs[0].plot([h['epoch'] for h in history],[h[key] for h in history],label=key)
    axs[1].plot([h['epoch'] for h in history],[h['val_mae'] for h in history],label='Validation MAE')
    for ax in axs:ax.legend();ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    fig.savefig(out/'training_curve.png',dpi=130);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','dataset','baseline','baseline-output','run','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();cfg=json.loads(args.config.read_text(encoding='utf-8'));dc=cfg['deblur'];tc=cfg['training']
    if torch.version.cuda is not None or tc['device']!='cpu':raise ValueError('CPU-only build required')
    if dc.get('mask_loss') and dc['mask_loss']['threshold']!=cfg['application']['height_gate']:
        raise ValueError('Mask training threshold must match application gate')
    torch.set_num_threads(tc['threads']);torch.set_num_interop_threads(1);torch.manual_seed(tc['seed']);torch.use_deterministic_algorithms(True)
    run=args.run.resolve();out=args.output.resolve()
    if run.exists() or out.exists():raise FileExistsError('Preserving existing results')
    run.mkdir(parents=True);out.mkdir(parents=True)
    started=time.perf_counter();state={'status':'running','started_utc':utc(),'device':'cpu','cuda_build':torch.version.cuda,'config':cfg}
    save_json(run/'status.json',state);save_json(run/'config.json',cfg)
    log=(run/'training.log').open('w',encoding='utf-8',buffering=1)
    def note(s):print(s,flush=True);log.write(s+'\n')
    try:
        ds=args.dataset;manifest=json.loads((ds/'manifest.json').read_text(encoding='utf-8'))
        with (ds/'heightmaps.npy').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=manifest['data_sha256']:raise ValueError('Dataset hash mismatch')
        base=torch.load(args.baseline,map_location='cpu',weights_only=True)
        if base['dataset_sha256']!=digest or base['config']['dataset']!=cfg['dataset']:raise ValueError('Baseline dataset mismatch')
        data=np.load(ds/'heightmaps.npy',mmap_mode='r');split=dict(np.load(ds/'splits.npz'))
        joined=np.concatenate(list(split.values()))
        if len(joined)!=len(data) or not np.array_equal(np.sort(joined),np.arange(len(data))):raise ValueError('Invalid splits')
        if not np.array_equal(split['test'],np.load(args.baseline_output/'test_indices.npy')):raise ValueError('Test split differs from baseline')
        train=torch.from_numpy(np.array(data[split['train']],copy=True));val=torch.from_numpy(np.array(data[split['validation']],copy=True))
        model=DeblurredHeightmapAE(data.shape[-1],tc['latent_dim'],dc['channels']);model.ae.load_state_dict(base['model'])
        model.ae.requires_grad_(False)
        optimizer=torch.optim.AdamW(model.refiner.parameters(),lr=dc['refiner_lr'],weight_decay=tc['weight_decay'])
        history=[];best=float('inf');best_epoch=0;stale=0
        prov=run/'provenance';prov.mkdir()
        for f in Path(__file__).parent.glob('*.py'):shutil.copy2(f,prov/f.name)
        shutil.copy2(args.config,prov/'config.json');shutil.copy2(ds/'manifest.json',prov/'dataset_manifest.json')
        save_json(prov/'baseline.json',{'path':str(args.baseline.resolve()),'epoch':base['epoch'],'dataset_sha256':digest})
        note('CPU only; final-output supervised deblurring; no input-to-refiner skip; 128-dimensional bottleneck')
        for epoch in range(1,dc['epochs']+1):
            if epoch==dc['warmup_epochs']+1:
                model.ae.requires_grad_(True)
                optimizer=torch.optim.AdamW([{'params':model.ae.parameters(),'lr':dc['ae_lr']},{'params':model.refiner.parameters(),'lr':dc['refiner_lr']}],weight_decay=tc['weight_decay'])
            model.train();total=0.;batch=tc['batch_size']
            order=torch.randperm(len(train),generator=torch.Generator().manual_seed(tc['seed']+epoch))
            for begin in range(0,len(train),batch):
                x=train[order[begin:begin+batch]];optimizer.zero_grad(set_to_none=True)
                loss=loss_fn(model(x),x,dc)
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                loss.backward();optimizer.step();total+=float(loss.detach())*len(x)
            model.eval();vl=0.;mae=0.;val_iou=0.;val_mask_loss=0.
            with torch.inference_mode():
                for begin in range(0,len(val),batch):
                    x=val[begin:begin+batch];y=model(x);vl+=float(loss_fn(y,x,dc))*len(x);mae+=float((y-x).abs().mean())*len(x)
                    a=x>=cfg['application']['height_gate'];b=y>=cfg['application']['height_gate']
                    val_iou+=float(((a&b).sum((1,2,3))/(a|b).sum((1,2,3)).clamp_min(1)).sum())
                    if dc.get('mask_loss'):val_mask_loss+=float(mask_loss(y,x,dc['mask_loss']))*len(x)
            vl/=len(val);mae/=len(val)
            row={'epoch':epoch,'stage':'refiner_only' if epoch<=dc['warmup_epochs'] else 'joint','train_loss':total/len(train),'val_loss':vl,'val_mae':mae,'elapsed_seconds':time.perf_counter()-started};history.append(row)
            row.update(val_mask_iou=val_iou/len(val),val_weighted_mask_loss=val_mask_loss/len(val))
            content={'model_type':'ae_with_deblur','model':model.state_dict(),'resolution':data.shape[-1],'config':cfg,'epoch':epoch,'dataset_sha256':digest}
            if vl<best:best=vl;best_epoch=epoch;stale=0;checkpoint(run/'best.pt',content)
            else:stale+=1
            checkpoint(run/'latest.pt',{**content,'optimizer':optimizer.state_dict(),'history':history})
            save_json(run/'history.json',history);state.update(epoch=epoch,best_epoch=best_epoch,elapsed_seconds=row['elapsed_seconds']);save_json(run/'status.json',state)
            note(f'Epoch {epoch:03d} {row["stage"]}: train={row["train_loss"]:.6f} val={vl:.6f} MAE={mae:.6f} mask_IoU={row["val_mask_iou"]:.4f} seconds={row["elapsed_seconds"]:.1f}')
            if epoch>dc['warmup_epochs'] and stale>=dc['patience']:break
        model=load_model(torch.load(run/'best.pt',map_location='cpu',weights_only=True));model.eval()
        x=np.array(data[split['test']],copy=True);baseline=np.load(args.baseline_output/'test_reconstructed_raw.npy')
        before=predict(model,x,batch,True);after=predict(model,x,batch);gate=cfg['application']['height_gate']
        results={'previous_ae':extended_errors(x,baseline,gate),'fine_tuned_ae_before_deblur':extended_errors(x,before,gate),'after_deblur':extended_errors(x,after,gate),'gated_final_vs_gated_input':extended_errors(gate_height(x,gate),gate_height(after,gate),gate)}
        records=[json.loads(s) for s in (ds/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
        families={}
        for family in cfg['dataset']['families']:
            ids=np.array([j for j,i in enumerate(split['test']) if records[int(i)]['family']==family])
            families[family]={'previous_ae':extended_errors(x[ids],baseline[ids],gate),'after_deblur':extended_errors(x[ids],after[ids],gate)}
        for name,a in [('test_indices',split['test']),('test_before_deblur',before),('test_reconstructed_raw',after),('test_reconstructed_gated',gate_height(after,gate))]:np.save(out/(name+'.npy'),a)
        latents=[]
        with torch.inference_mode():
            for begin in range(0,len(data),batch):latents.append(model.encode(torch.from_numpy(np.array(data[begin:begin+batch],copy=True))).numpy())
        np.save(out/'latent_codes.npy',np.concatenate(latents))
        positions=np.load(args.baseline_output/'displayed_examples.npz')['test_positions']
        plots(out,x,baseline,before,after,positions,history,
              [f.replace('_',' ') for f in cfg['dataset']['families']]+['Prior worst case'])
        metrics={'status':'completed','device':'cpu','torch_version':torch.__version__,'cuda_build':torch.version.cuda,'best_epoch':best_epoch,'epochs_run':history[-1]['epoch'],'test_samples':len(x),'latent_dim':tc['latent_dim'],'parameters':sum(p.numel() for p in model.parameters()),'gate':gate,'metrics':results,'per_family':families,'displayed_test_positions':positions.tolist(),'dataset_sha256':digest,'total_elapsed_seconds':time.perf_counter()-started,'method':'Learned residual deblurring CNN, warmup then joint AE fine-tuning; no assumed blur kernel; final-output L1 + MSE + gradient supervision','comparison_limit':'Additional training and a changed loss also contribute; this comparison does not isolate the benefit of adding a deblurring head.'}
        metrics['mask_loss']=dc.get('mask_loss')
        if dc.get('mask_loss'):metrics['method']+=' + occupancy BCE and soft Dice supervision'
        save_json(out/'metrics.json',metrics);state.update(status='completed',finished_utc=utc(),elapsed_seconds=metrics['total_elapsed_seconds']);save_json(run/'status.json',state);note(json.dumps(metrics,indent=2))
    except BaseException as exc:
        state.update(status='failed',error=str(exc));save_json(run/'status.json',state);log.write(traceback.format_exc());raise
    finally:log.close()


if __name__=='__main__':main()
