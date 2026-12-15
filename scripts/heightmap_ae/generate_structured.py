"""Spatially organized heightmap families with shared geometry fields (CPU)."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from generate import HeightPainter

FAMILIES=('parallel_ribs','curved_ribs','branching_ribs','radial_fins','graded_pin_field','warped_lattice')


def generate_sample(resolution,family,seed):
    if family not in FAMILIES:raise ValueError(family)
    r=np.random.default_rng(seed);p=HeightPainter(resolution,seed)
    angle=float(r.uniform(-.22,.22));c,s=np.cos(angle),np.sin(angle)
    u=c*p.x+s*p.y;v=-s*p.x+c*p.y
    maximum=float(r.uniform(.45,.95));slope=float(r.uniform(-.22,.22))
    bulge=float(r.uniform(0,.3));phase=float(r.uniform(-np.pi,np.pi))
    shared=maximum*np.clip(.78+slope*u+bulge*np.exp(-2.5*(u*u+v*v)),.35,1)
    meta={'angle':angle,'maximum_height':maximum,'height_slope':slope,'height_bulge':bulge,'phase':phase}
    extent=.79
    if family in ('parallel_ribs','curved_ribs'):
        count=int(r.integers(4,8));pitch=1.4/(count-1);width=float(pitch*r.uniform(.3,.48))
        amplitude=0. if family=='parallel_ribs' else float(r.uniform(.07,.16))
        cycles=float(r.uniform(.55,1.0));warp=amplitude*np.sin(np.pi*cycles*u+phase)
        centers=np.linspace(-.7,.7,count)
        # A single smoothly varying width field applies to every rib.
        widths=width*(1+.15*np.sin(2*u+phase))
        mask=np.min(abs((v-warp)[...,None]-centers),axis=-1)<=widths/2
        mask &= abs(u)<=extent
        h=np.where(mask,shared,0)
        meta.update(count=count,pitch=pitch,width=width,warp_amplitude=amplitude,warp_cycles=cycles)
    elif family=='branching_ribs':
        count=int(r.integers(3,6));trunk_width=float(r.uniform(.095,.15));branch_width=float(r.uniform(.075,.11))
        lean=float(r.uniform(.12,.3));curve=float(r.uniform(-.08,.08))
        def points(a,b):
            return np.column_stack((c*a-s*b,s*a+c*b))
        t=np.linspace(-extent,extent,37);mid=.05*np.sin(2*t+phase)
        p.ribbon(points(t,mid),trunk_width,np.ones_like(t))
        for anchor in np.linspace(-.58,.46,count):
            for direction in (-1,1):
                t=np.linspace(0,1,20);a=anchor+lean*t+curve*np.sin(np.pi*t);b=.05*np.sin(2*anchor+phase)+direction*.72*t
                p.ribbon(points(a,b),branch_width*(1-.15*t),np.ones_like(t))
        h=np.where(p.h>0,shared,0)
        meta.update(branch_pairs=count,trunk_width=trunk_width,branch_width=branch_width,lean=lean,curve=curve)
    elif family=='radial_fins':
        count=int(r.integers(7,12));width=float(r.uniform(.075,.115));twist=float(r.uniform(-.42,.42))
        radius=np.sqrt(u*u+v*v);azimuth=np.arctan2(v,u)
        phi=azimuth-twist*radius*radius-phase
        nearest_angle=np.arctan2(np.sin(count*phi),np.cos(count*phi))/count
        mask=(radius*np.abs(np.sin(nearest_angle))<=width/2)&(radius<=.83)
        mask|=radius<=.16
        h=np.where(mask,shared,0)
        meta.update(count=count,width=width,twist=twist,hub_radius=.16,outer_radius=.83)
    elif family=='graded_pin_field':
        count=int(r.integers(4,7));pitch=1.42/(count-1)
        width=float(pitch*r.uniform(.40,.62));stretch=float(r.uniform(.7,1.25));shear=float(r.uniform(-.09,.09))
        # Rows share the same deformation. Pin sizes and heights vary smoothly.
        vv=v-shear*np.sin(2.5*u+phase)
        centers=np.linspace(-.71,.71,count)
        du=np.min(abs(u[...,None]-centers),axis=-1)
        dv=np.min(abs(vv[...,None]-centers),axis=-1)
        localwidth=width*(1+.15*u)
        mask=(du<=localwidth/2)&(dv<=localwidth*stretch/2)
        h=np.where(mask,shared,0)
        meta.update(rows=count,columns=count,pitch=pitch,width=width,stretch=stretch,shear=shear)
    else:
        count=int(r.integers(4,7));pitch=1.4/(count-1);width=float(r.uniform(.065,.095))
        amplitude=float(r.uniform(.04,.12));skew=float(r.uniform(-.15,.15))
        uu=u+amplitude*np.sin(2.5*v+phase);vv=v+skew*u+amplitude*np.sin(2*u-phase)
        centers=np.linspace(-.7,.7,count)
        a=np.min(abs(uu[...,None]-centers),axis=-1)<=width/2
        b=np.min(abs(vv[...,None]-centers),axis=-1)<=width/2
        mask=(a|b)&(abs(u)<=.81)&(abs(v)<=.81)
        h=np.where(mask,shared,0)
        meta.update(count_per_direction=count,pitch=pitch,width=width,warp_amplitude=amplitude,skew=skew)
    h=np.clip(h,0,1).astype(np.float32)
    h[:3]=0;h[-3:]=0;h[:,:3]=0;h[:,-3:]=0
    return h,meta


def preview(data,records,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(6,4,figsize=(9,12),layout='constrained')
    for row,family in enumerate(FAMILIES):
        ids=[a['index'] for a in records if a['family']==family][:4]
        for col,idx in enumerate(ids):
            axs[row,col].imshow(data[idx,0],origin='lower',vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
            axs[row,col].set_xticks([]);axs[row,col].set_yticks([]);axs[row,col].set_title(f'#{idx}',fontsize=8)
        axs[row,0].set_ylabel(family.replace('_','\n'),fontsize=9)
    fig.suptitle('Shared direction, spacing, curvature and height field; first four samples per family')
    fig.savefig(path,dpi=100);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();config=json.loads(args.config.read_text(encoding='utf-8'));cfg=config['dataset']
    if tuple(cfg['families'])!=FAMILIES:raise ValueError('Unexpected family definitions')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    size=cfg['resolution'];n=len(FAMILIES)*cfg['samples_per_family'];gate=config['application']['height_gate']
    data=np.lib.format.open_memmap(out/'heightmaps.npy',mode='w+',dtype=np.float32,shape=(n,1,size,size))
    rng=np.random.default_rng(cfg['seed']);hashes=set();records=[];split={k:[] for k in ('train','validation','test')}
    for fi,family in enumerate(FAMILIES):
        group=[]
        for j in range(cfg['samples_per_family']):
            idx=fi*cfg['samples_per_family']+j
            for attempt in range(100):
                seed=int(rng.integers(0,2**32-1));h,params=generate_sample(size,family,seed)
                digest=hashlib.sha256(h.tobytes()).hexdigest();occ=float((h>=gate).mean())
                if .08<occ<.70 and digest not in hashes:break
            else:raise RuntimeError('Cannot create unique sample within occupancy range')
            hashes.add(digest);data[idx,0]=h;group.append(idx)
            records.append({'index':idx,'family':family,'seed':seed,'parameters':params,'sha256':digest,'occupied_fraction_at_gate':occ,'mean_height':float(h.mean()),'max_height':float(h.max())})
        rng.shuffle(group);a=int(len(group)*cfg['train_fraction']);b=a+int(len(group)*cfg['validation_fraction'])
        split['train']+=group[:a];split['validation']+=group[a:b];split['test']+=group[b:]
        data.flush();print(f'{family}: {len(group)} samples',flush=True)
    for v in split.values():rng.shuffle(v)
    data.flush();np.savez(out/'splits.npz',**{k:np.array(v,dtype=np.int64) for k,v in split.items()})
    (out/'samples.jsonl').write_text('\n'.join(json.dumps(r) for r in records)+'\n',encoding='utf-8')
    with (out/'heightmaps.npy').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    manifest={'schema_version':2,'representation':'single_channel_continuous_heightmap','shape':list(data.shape),'dtype':'float32','range':[0,1],
        'config':config,'split_sizes':{k:len(v) for k,v in split.items()},'unique_samples':len(hashes),'data_sha256':digest,
        'elapsed_seconds':time.perf_counter()-started,'scope':'Organized procedural design priors, not thermal performance labels or manufacturing validation. Solid columns fill from common base to height; base excluded.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    preview(data,records,out/'preview.png');print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
