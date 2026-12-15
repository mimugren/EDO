"""Export actual decoder(z) outputs and traceable z/shape pairs, CPU only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from model import load_model
from generate import gate_height
from train import save_json


def decode_batches(model,z,batch_size=128):
    with torch.inference_mode():
        for begin in range(0,len(z),batch_size):
            t=torch.from_numpy(np.array(z[begin:begin+batch_size],dtype=np.float32,copy=True))
            yield begin,model.decode(t).numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','latents','dataset','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if torch.version.cuda is not None:raise ValueError('CPU-only PyTorch required')
    torch.set_num_threads(4)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True);model=load_model(state).eval()
    z=np.load(args.latents,allow_pickle=False)
    if z.ndim!=2 or z.shape[1]!=state['config']['training']['latent_dim'] or not np.isfinite(z).all():raise ValueError('Invalid latent array')
    manifest=json.loads((args.dataset/'manifest.json').read_text(encoding='utf-8'))
    if state['dataset_sha256']!=manifest['data_sha256']:raise ValueError('Dataset/checkpoint mismatch')
    records=[json.loads(s) for s in (args.dataset/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(z)!=len(records):raise ValueError('Expected one latent per dataset row')
    splits=dict(np.load(args.dataset/'splits.npz'));split_names={int(i):k for k,ids in splits.items() for i in ids}
    source=np.load(args.dataset/'heightmaps.npy',mmap_mode='r');gate=state['config']['application']['height_gate']
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);np.save(out/'z.npy',z)
    shape=(len(z),1,state['resolution'],state['resolution'])
    raw=np.lib.format.open_memmap(out/'decoder_raw.npy',mode='w+',dtype=np.float32,shape=shape)
    gated=np.lib.format.open_memmap(out/'decoder_gated.npy',mode='w+',dtype=np.float32,shape=shape)
    for begin,y in decode_batches(model,z):
        if not np.isfinite(y).all() or y.min()<0 or y.max()>1:raise ValueError('Invalid decoder output')
        raw[begin:begin+len(y)]=y;gated[begin:begin+len(y)]=gate_height(y,gate)
    raw.flush();gated.flush()
    # Confirm saved latents belong to this model and dataset, not an older AE.
    check_ids=np.array([int(splits[k][0]) for k in ('train','validation','test')]+[int(i) for i in np.linspace(0,len(z)-1,9)])
    with torch.inference_mode():
        encoded=model.encode(torch.from_numpy(np.array(source[check_ids],copy=True))).numpy()
    latent_error=float(np.abs(encoded-z[check_ids]).max())
    if not np.allclose(encoded,z[check_ids],atol=1e-5,rtol=1e-5):raise ValueError('Latents do not correspond to checkpoint/source')
    reload_z=np.load(out/'z.npy');reload_model=load_model(torch.load(args.checkpoint,map_location='cpu',weights_only=True)).eval()
    max_error=0.
    for begin,y in decode_batches(reload_model,reload_z[check_ids]):
        expected=np.asarray(raw[check_ids[begin:begin+len(y)]])
        max_error=max(max_error,float(abs(y-expected).max()))
        if not np.allclose(y,expected,atol=1e-5,rtol=1e-5):raise ValueError('Decoder pair verification failed')
    rows=[]
    for i,record in enumerate(records):
        rows.append({'pair_index':i,'source_index':i,'source_family':record['family'],'split':split_names[i],
            'source_seed':record['seed'],'gate':gate,'occupied_fraction':float((gated[i,0]>0).mean()),
            'mean_height':float(gated[i].mean()),'max_height':float(gated[i].max()),
            'z_sha256':hashlib.sha256(z[i].tobytes()).hexdigest(),
            'decoded_gated_sha256':hashlib.sha256(gated[i].tobytes()).hexdigest()})
    (out/'index.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')
    shutil.copy2(args.checkpoint,out/'decoder.pt')
    provenance=out/'provenance';provenance.mkdir()
    for name in ('export_latent_pairs.py','decode_latents.py','model.py','generate.py'):
        shutil.copy2(Path(__file__).parent/name,provenance/name)
    with (out/'decoder.pt').open('rb') as f:checkpoint_hash=hashlib.file_digest(f,'sha256').hexdigest()
    selected=[]
    for f in state['config']['dataset']['families']:
        selected.extend([int(i) for i in splits['test'] if records[int(i)]['family']==f][:2])
    np.savez_compressed(out/'examples.npz',pair_indices=np.array(selected),z=z[selected],source=source[selected],raw=raw[selected],gated=gated[selected])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(6,3,figsize=(8,12),layout='constrained')
    for row,idx in enumerate(selected[::2]):
        for col,a in enumerate((source,raw,gated)):
            axs[row,col].imshow(a[idx,0],origin='lower',vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
            axs[row,col].set_xticks([]);axs[row,col].set_yticks([])
            if row==0:axs[row,col].set_title(['Source','Decoder(z)','Applied gate'][col])
        axs[row,0].set_ylabel(records[idx]['family'].replace('_','\n')+f'\npair #{idx}',fontsize=9)
    fig.savefig(out/'pairs_preview.png',dpi=100);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(10,6.4),layout='constrained')
    for ax,idx in zip(axs.flat,selected[::2]):
        ax.imshow(gated[idx,0],origin='lower',vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
        ax.set_xticks([]);ax.set_yticks([]);ax.set_title(records[idx]['family'].replace('_',' ')+f'\npair #{idx}',fontsize=10)
    fig.suptitle('Actual decoder(z) shapes after gate; fixed first test sample per family')
    fig.savefig(out/'decoded_gallery.png',dpi=110);plt.close(fig)
    result={'status':'completed','pairs':len(z),'latent_shape':list(z.shape),'heightmap_shape':list(raw.shape),
        'representation':'single-channel normalized extra height above base','gate':gate,'checkpoint_sha256':checkpoint_hash,
        'dataset_sha256':state['dataset_sha256'],'model_type':state.get('model_type','ae'),
        'mapping':'row i of z.npy -> decoder_raw.npy[i] -> gate -> decoder_gated.npy[i]; source shape is not the paired output',
        'latent_origin':'Encoded dataset rows, no BO and no claim that arbitrary latent coordinates are valid',
        'device':'cpu','cuda_build':torch.version.cuda,'latent_source_check_max_abs_error':latent_error,
        'reloaded_decoder_check_max_abs_error':max_error,'verified_indices':check_ids.tolist(),'displayed_indices':selected,
        'empty_gated_shapes':sum(r['occupied_fraction']==0 for r in rows),'unique_gated_shapes':len(set(r['decoded_gated_sha256'] for r in rows)),
        'scope':'Organized geometry prior; no thermal performance or fabrication validation.'}
    save_json(out/'manifest.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
