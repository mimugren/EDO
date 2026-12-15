"""Decode saved or supplied latent vectors directly into heightmaps on CPU."""
import argparse
import json
import os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from model import load_model
from generate import gate_height


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','latents','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if torch.version.cuda is not None:raise ValueError('CPU-only build required')
    torch.set_num_threads(4);state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=load_model(state).eval();z=np.load(args.latents,allow_pickle=False).astype(np.float32)
    if z.ndim==1:z=z[None]
    if z.ndim!=2 or not len(z) or z.shape[1]!=state['config']['training']['latent_dim'] or not np.isfinite(z).all():raise ValueError('Expected finite (N,latent_dim) or (latent_dim,) values')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    shape=(len(z),1,state['resolution'],state['resolution'])
    raw=np.lib.format.open_memmap(out/'decoder_raw.npy',mode='w+',dtype=np.float32,shape=shape)
    gated=np.lib.format.open_memmap(out/'decoder_gated.npy',mode='w+',dtype=np.float32,shape=shape)
    gate=state['config']['application']['height_gate']
    with torch.inference_mode():
        for i in range(0,len(z),128):
            y=model.decode(torch.from_numpy(z[i:i+128])).numpy()
            if not np.isfinite(y).all():raise ValueError('Latent coordinates produced nonfinite heights')
            raw[i:i+len(y)]=y;gated[i:i+len(y)]=gate_height(y,gate)
    raw.flush();gated.flush();np.save(out/'z.npy',z)
    (out/'metadata.json').write_text(json.dumps({'checkpoint':str(args.checkpoint.resolve()),'shape':list(shape),'gate':gate,'device':'cpu'},indent=2),encoding='utf-8')
    print(out)


if __name__=='__main__':main()
