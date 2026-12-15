"""Train and evaluate a heightmap AE entirely on CPU. No CFD or BO is performed."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2]/'.tools/matplotlib'))
import numpy as np
import torch
from model import HeightmapAE,reconstruction_loss
from generate import gate_height


def utc():return datetime.now(timezone.utc).isoformat()


def save_json(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def checkpoint(path,content):
    temp=path.with_suffix('.tmp');torch.save(content,temp);temp.replace(path)


def errors(actual,predicted,gate):
    difference=predicted-actual
    a=actual>=gate;b=predicted>=gate
    intersection=np.logical_and(a,b).sum(axis=(1,2,3));union=np.logical_or(a,b).sum(axis=(1,2,3))
    return {'mae':float(np.abs(difference).mean()),'rmse':float(np.sqrt(np.square(difference).mean())),
            'height_error_p95':float(np.quantile(np.abs(difference),.95)),
            'mean_occupied_iou_at_gate':float(np.mean(intersection/np.maximum(union,1)))}


def make_plots(out,dataset,split,actual,pred,gated,history,records,per_sample):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    axes[0].plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='Train objective')
    axes[0].plot([r['epoch'] for r in history],[r['val_loss'] for r in history],label='Validation objective')
    axes[1].plot([r['epoch'] for r in history],[r['val_mae'] for r in history],label='Validation height MAE')
    for ax in axes:ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend()
    fig.savefig(out/'training_curve.png',dpi=160);plt.close(fig)
    families=list(dict.fromkeys(r['family'] for r in records))
    fig,axes=plt.subplots(len(families),5,figsize=(10,2*len(families)),layout='constrained')
    for row,family in enumerate(families):
        candidates=[r['index'] for r in records if r['family']==family][:5]
        for col,idx in enumerate(candidates):
            axes[row,col].imshow(dataset[idx,0],vmin=0,vmax=1,cmap='viridis',origin='lower')
            axes[row,col].set_title(f'#{idx}',fontsize=9);axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
        axes[row,0].set_ylabel(family.replace('_','\n'),fontsize=9)
    fig.suptitle('Synthetic single-channel heightmaps: common scale 0 to 1')
    fig.savefig(out/'dataset_examples.png',dpi=150);plt.close(fig)
    selected=[]; descriptions=[]
    for family in families:
        positions=np.array([j for j,i in enumerate(split['test']) if records[int(i)]['family']==family])
        ranked=positions[np.argsort(per_sample[positions])]
        selected.append(int(ranked[len(ranked)//2]));descriptions.append(family+' (median)')
    selected.append(int(np.argmax(per_sample)));descriptions.append('Highest test MAE')
    fig,axes=plt.subplots(len(selected),4,figsize=(9,2*len(selected)),layout='constrained')
    for row,(j,label) in enumerate(zip(selected,descriptions)):
        planes=[actual[j,0],pred[j,0],gated[j,0],abs(actual[j,0]-pred[j,0])]
        for col,plane in enumerate(planes):
            axes[row,col].imshow(plane,vmin=0,vmax=1 if col<3 else .5,cmap='viridis' if col<3 else 'magma',origin='lower')
            axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
            if row==0:axes[row,col].set_title(['Input [0,1]','AE raw [0,1]','AE gated [0,1]','Abs. error [0,.5]'][col])
        axes[row,0].set_ylabel(label.replace('_','\n')+f'\nMAE={per_sample[j]:.3f}',fontsize=8)
    fig.suptitle('Held-out test reconstruction: one median per family + worst case')
    fig.savefig(out/'reconstruction_examples.png',dpi=150);plt.close(fig)
    np.savez_compressed(out/'displayed_examples.npz',test_positions=np.array(selected),
                        input=actual[selected],raw=pred[selected],gated=gated[selected])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();config=json.loads(args.config.read_text(encoding='utf-8-sig'))
    cfg=config['training'];run=args.run.resolve();out=args.output.resolve();ds=args.dataset.resolve()
    if cfg['device']!='cpu' or torch.version.cuda is not None:
        raise ValueError('This workflow requires a CPU-only PyTorch build and device=cpu')
    if not args.resume and (run.exists() or out.exists()):raise FileExistsError('Preserving existing run/output')
    if args.resume and not (run/'latest.pt').exists():raise FileNotFoundError('No checkpoint to resume')
    run.mkdir(parents=True,exist_ok=args.resume);out.mkdir(parents=True,exist_ok=args.resume)
    log=(run/'training.log').open('a',encoding='utf-8',buffering=1)
    def note(message):print(message,flush=True);log.write(message+'\n')
    started=time.perf_counter()
    state={'status':'running','started_utc':utc(),'device':'cpu','torch_version':torch.__version__,
           'cuda_build':torch.version.cuda,'threads':cfg['threads'],'dataset':str(ds),'config':config,
           'python':sys.executable,'resume':args.resume}
    save_json(run/'status.json',state);save_json(run/'config.json',config)
    try:
        torch.set_num_threads(cfg['threads']);torch.set_num_interop_threads(1)
        torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
        torch.use_deterministic_algorithms(True)
        dataset=np.load(ds/'heightmaps.npy',mmap_mode='r');split=dict(np.load(ds/'splits.npz'))
        manifest=json.loads((ds/'manifest.json').read_text(encoding='utf-8'))
        if manifest['config']['dataset'] != config['dataset']:
            raise ValueError('Dataset generation configuration differs from training configuration')
        with (ds/'heightmaps.npy').open('rb') as source:
            if hashlib.file_digest(source,'sha256').hexdigest()!=manifest['data_sha256']:
                raise ValueError('Dataset hash mismatch')
        if list(dataset.shape)!=manifest['shape'] or dataset.shape[1]!=1:raise ValueError('Dataset shape mismatch')
        if len(np.unique(np.concatenate(list(split.values()))))!=len(dataset):raise ValueError('Split leakage or missing samples')
        train=torch.from_numpy(np.array(dataset[split['train']],copy=True))
        validation=torch.from_numpy(np.array(dataset[split['validation']],copy=True))
        model=HeightmapAE(dataset.shape[-1],cfg['latent_dim']).to('cpu')
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=6,min_lr=1e-5)
        state['parameters']=sum(p.numel() for p in model.parameters())
        state['compression_ratio_values']=dataset.shape[-1]**2/cfg['latent_dim']
        best=float('inf');best_epoch=0;stale=0;history=[];first_epoch=1
        if args.resume:
            restored=torch.load(run/'latest.pt',map_location='cpu',weights_only=True)
            if restored['config']!=config:raise ValueError('Resume configuration differs from checkpoint')
            model.load_state_dict(restored['model']);optimizer.load_state_dict(restored['optimizer']);scheduler.load_state_dict(restored['scheduler'])
            best=restored['best'];best_epoch=restored['best_epoch'];stale=restored['stale'];history=restored['history'];first_epoch=restored['epoch']+1
        else:
            provenance=run/'provenance';provenance.mkdir()
            for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,provenance/p.name)
            shutil.copy2(args.config,provenance/'config.json')
            save_json(provenance/'packages.json',{d.metadata['Name']:d.version for d in importlib.metadata.distributions()})
            shutil.copy2(ds/'manifest.json',provenance/'dataset_manifest.json')
        batch=cfg['batch_size']
        note(f'Device=CPU; samples={len(train)}/{len(validation)}/{len(split["test"])}; latent={cfg["latent_dim"]}; params={state["parameters"]}')
        for epoch in range(first_epoch,cfg['max_epochs']+1):
            start=time.perf_counter();model.train();total=0
            permutation=torch.randperm(len(train),generator=torch.Generator().manual_seed(cfg['seed']+epoch))
            for begin in range(0,len(train),batch):
                x=train[permutation[begin:begin+batch]]
                optimizer.zero_grad(set_to_none=True);pred=model(x)
                loss=reconstruction_loss(pred,x,cfg['gradient_loss_weight'])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                loss.backward();optimizer.step();total+=float(loss.detach())*len(x)
            model.eval();val_loss=0;val_mae=0;val_mse=0
            with torch.inference_mode():
                for begin in range(0,len(validation),batch):
                    x=validation[begin:begin+batch];pred=model(x)
                    val_loss+=float(reconstruction_loss(pred,x,cfg['gradient_loss_weight']))*len(x)
                    val_mae+=float((pred-x).abs().mean())*len(x);val_mse+=float((pred-x).square().mean())*len(x)
            val_loss/=len(validation);val_mae/=len(validation);val_mse/=len(validation)
            improved=val_loss<best
            if improved:best=val_loss;best_epoch=epoch;stale=0
            else:stale+=1
            scheduler.step(val_loss)
            row={'epoch':epoch,'train_loss':total/len(train),'val_loss':val_loss,'val_mae':val_mae,
                 'val_rmse':val_mse**.5,'learning_rate':optimizer.param_groups[0]['lr'],'elapsed_seconds':time.perf_counter()-start}
            history.append(row)
            content={'model':model.state_dict(),'config':config,'resolution':dataset.shape[-1],
                     'epoch':epoch,'best':best,'best_epoch':best_epoch,'dataset_sha256':manifest['data_sha256']}
            if improved:checkpoint(run/'best.pt',content)
            checkpoint(run/'latest.pt',{**content,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'stale':stale,'history':history})
            save_json(run/'history.json',history)
            state.update(epoch=epoch,best_epoch=best_epoch,best_validation_loss=best,elapsed_seconds=time.perf_counter()-started)
            save_json(run/'status.json',state)
            note(f'Epoch {epoch:03d}: train={row["train_loss"]:.6f} val={val_loss:.6f} val_MAE={val_mae:.5f} seconds={row["elapsed_seconds"]:.1f} best={best_epoch}')
            if stale>=cfg['patience']:
                note('Early stopping on validation objective');break
        state['status']='evaluating';save_json(run/'status.json',state)
        restored=torch.load(run/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(restored['model']);model.eval()
        actual=np.array(dataset[split['test']],copy=True);predictions=[]
        with torch.inference_mode():
            for begin in range(0,len(actual),batch):predictions.append(model(torch.from_numpy(actual[begin:begin+batch])).numpy())
        pred=np.concatenate(predictions);gate=config['application']['height_gate'];gated=gate_height(pred,gate);target_gated=gate_height(actual,gate)
        np.save(out/'test_reconstructed_raw.npy',pred);np.save(out/'test_reconstructed_gated.npy',gated);np.save(out/'test_indices.npy',split['test'])
        latents=[]
        with torch.inference_mode():
            for begin in range(0,len(dataset),batch):latents.append(model.encode(torch.from_numpy(np.array(dataset[begin:begin+batch],copy=True))).numpy())
        np.save(out/'latent_codes.npy',np.concatenate(latents))
        per_sample=np.abs(pred-actual).mean(axis=(1,2,3));records=[json.loads(line) for line in (ds/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
        families={}
        for family in config['dataset']['families']:
            positions=np.array([i for i,idx in enumerate(split['test']) if records[int(idx)]['family']==family])
            families[family]=errors(actual[positions],pred[positions],gate)
        train_mean=train.numpy().mean(axis=0,keepdims=True)
        metrics={'status':'completed','representation':'single_channel_2d_heightmap','device':'cpu','torch_version':torch.__version__,'cuda_build':torch.version.cuda,
                 'resolution':dataset.shape[-1],'latent_dim':cfg['latent_dim'],'value_compression_ratio':state['compression_ratio_values'],
                 'parameters':state['parameters'],'best_epoch':best_epoch,'epochs_run':history[-1]['epoch'],
                 'test_samples':len(actual),'split_sizes':manifest['split_sizes'],'raw_test':errors(actual,pred,gate),
                 'gated_test_against_gated_input':errors(target_gated,gated,gate),'gate_threshold':gate,
                 'per_family_raw':families,'per_sample_mae_quantiles':{str(q):float(np.quantile(per_sample,q)) for q in (0,.5,.9,.95,1)},
                 'train_mean_baseline_test_mae':float(np.abs(actual-train_mean).mean()),'zero_baseline_test_mae':float(actual.mean()),
                 'dataset_sha256':manifest['data_sha256'],'best_checkpoint':str(run/'best.pt'),
                 'scope':'AE reconstruction on held-out samples from the same synthetic procedural families; no CFD, GP, BO, or latent sampling experiments.'}
        save_json(out/'metrics.json',metrics)
        make_plots(out,dataset,split,actual,pred,gated,history,records,per_sample)
        metrics['total_elapsed_seconds']=time.perf_counter()-started;save_json(out/'metrics.json',metrics)
        state.update(status='completed',finished_utc=utc(),elapsed_seconds=metrics['total_elapsed_seconds'],metrics=str(out/'metrics.json'))
        save_json(run/'status.json',state)
        note(json.dumps(metrics,indent=2));return 0
    except BaseException as exc:
        state.update(status='failed',error=str(exc),finished_utc=utc());save_json(run/'status.json',state)
        log.write(traceback.format_exc());raise
    finally:log.close()


if __name__=='__main__':raise SystemExit(main())
