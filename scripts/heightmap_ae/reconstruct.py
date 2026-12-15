"""Reconstruct a user heightmap with a trained CPU AE; keep raw and gated outputs."""
import argparse,json,os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from model import load_model
from generate import gate_height


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gate',type=float,default=None)
    args=p.parse_args()
    if torch.version.cuda is not None:raise ValueError('CPU-only PyTorch required')
    torch.set_num_threads(4)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    x=np.load(args.input,allow_pickle=False).astype(np.float32)
    if x.ndim==2:x=x[None,None]
    elif x.ndim==3:x=x[:,None]
    resolution=state['resolution']
    if x.ndim!=4 or x.shape[1:]!=(1,resolution,resolution):raise ValueError(f'Expected (N,1,{resolution},{resolution}) or a single heightmap')
    if not np.isfinite(x).all() or x.min()<0 or x.max()>1:raise ValueError('Height values must be finite and inside [0,1]')
    threshold=state['config']['application']['height_gate'] if args.gate is None else args.gate
    if not 0<=threshold<=1:raise ValueError('Gate must be in [0,1]')
    model=load_model(state);model.eval()
    predictions=[];latents=[]
    with torch.inference_mode():
        for start in range(0,len(x),128):
            z=model.encode(torch.from_numpy(x[start:start+128]));latents.append(z.numpy());predictions.append(model.decode(z).numpy())
    raw=np.concatenate(predictions);gated=gate_height(raw,threshold)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    np.save(out/'input.npy',x);np.save(out/'latent.npy',np.concatenate(latents))
    np.save(out/'reconstructed_raw.npy',raw);np.save(out/'reconstructed_gated.npy',gated)
    (out/'metadata.json').write_text(json.dumps({'checkpoint':str(args.checkpoint.resolve()),'shape':list(x.shape),
        'gate':threshold,'device':'cpu','height_unit':'normalized to [0,1]; no per-image rescaling',
        'mae':float(np.abs(raw-x).mean())},indent=2),encoding='utf-8')
    print(out)


if __name__=='__main__':main()
