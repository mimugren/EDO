"""Deterministic 2-D CSG programs, extruded from a common base (CPU only)."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FAMILIES=('single_composite','composite_grid','composite_rows','radial_composites','mixed_composites','bezier_network')

def frame(x,y,cx=0,cy=0,angle=0,sx=1,sy=1):
    c,s=np.cos(angle),np.sin(angle);x=x-cx;y=y-cy
    return (c*x+s*y)/sx,(-s*x+c*y)/sy

def evaluate(node,x,y):
    kind=node['kind']
    if kind in ('union','intersection','difference'):
        a=evaluate(node['a'],x,y);b=evaluate(node['b'],x,y)
        return a|b if kind=='union' else (a&b if kind=='intersection' else a&~b)
    u,v=frame(x,y,**node.get('transform',{}))
    if kind=='circle':return u*u+v*v<=node['radius']**2
    if kind=='ellipse':return (u/node['a'])**2+(v/node['b'])**2<=1
    if kind=='rectangle':return (abs(u)<=node['a'])&(abs(v)<=node['b'])
    if kind=='halfplane':return u<=node['offset']
    if kind=='bezier':
        p=np.array(node['points']);t=np.linspace(0,1,33)[:,None]
        curve=(1-t)**3*p[0]+3*(1-t)**2*t*p[1]+3*(1-t)*t*t*p[2]+t**3*p[3]
        d=np.full(u.shape,np.inf)
        # Distances to the sampled curve segments, not isolated points.
        for q,r in zip(curve[:-1],curve[1:]):
            delta=r-q;den=float(delta@delta)
            z=np.clip(((u-q[0])*delta[0]+(v-q[1])*delta[1])/max(den,1e-12),0,1)
            d=np.minimum(d,(u-q[0]-z*delta[0])**2+(v-q[1]-z*delta[1])**2)
        return d<=(node['width']/2)**2
    raise ValueError(kind)

def primitive(r,kind=None,offset=0):
    kind=kind or str(r.choice(['circle','ellipse','rectangle','bezier'],p=[.25,.25,.35,.15]))
    node={'kind':kind,'transform':{'cx':float(r.uniform(-offset,offset)),'cy':float(r.uniform(-offset,offset)),'angle':float(r.uniform(-np.pi,np.pi))}}
    if kind=='circle':node['radius']=float(r.uniform(.48,.85))
    if kind in ('ellipse','rectangle'):node.update(a=float(r.uniform(.55,.95)),b=float(r.uniform(.3,.7)))
    if kind=='bezier':node.update(points=[[-.9,0],[-.4,float(r.uniform(-.9,.9))],[.4,float(r.uniform(-.9,.9))],[.9,0]],width=float(r.uniform(.35,.7)))
    return node

def composite(r):
    """Every accepted Boolean node changes a visible part of its parent mask."""
    axis=(np.arange(80)+.5)/80*3.2-1.6;x,y=np.meshgrid(axis,axis)
    node=primitive(r);count=int(r.integers(1,4))
    ops=[]
    for _ in range(count):
        a=evaluate(node,x,y)
        for attempt in range(30):
            op=str(r.choice(['union','intersection','difference'],p=[.40,.25,.35]))
            if op=='intersection':
                b={'kind':'halfplane','offset':float(r.uniform(.0,.55)),'transform':{'angle':float(r.uniform(-np.pi,np.pi))}}
            elif op=='difference':
                b=primitive(r,str(r.choice(['circle','ellipse','rectangle'])),offset=.8)
                b['transform'].update(sx=float(r.uniform(.35,.8)),sy=float(r.uniform(.35,.8)))
            else:b=primitive(r,offset=.65)
            candidate={'kind':op,'a':node,'b':b};mask=evaluate(candidate,x,y)
            area=mask.sum();delta=(mask!=a).sum()
            if 220<area<3300 and delta>35 and area>int(a.sum()*.32):
                node=candidate;ops.append(op);break
    return node,ops

def sample_program(family,seed):
    r=np.random.default_rng(seed);proto,ops=composite(r);bodies=[]
    height=float(r.uniform(.35,.95));rotation=float(r.uniform(-.45,.45))
    def body(cx,cy,sx,sy,angle,tree=None):
        tree=tree or proto
        bodies.append({'tree':tree,'transform':{'cx':float(cx),'cy':float(cy),'sx':float(sx),'sy':float(sy),'angle':float(angle)},
            'height':float(np.clip(height*(1+r.uniform(-.15,.15)),.25,.98)),
            'height_slope':[float(r.uniform(-.08,.08)),float(r.uniform(-.08,.08))]})
    if family=='single_composite':
        body(r.uniform(-.15,.15),r.uniform(-.15,.15),r.uniform(.55,.85),r.uniform(.55,.85),r.uniform(-np.pi,np.pi))
    elif family in ('composite_grid','mixed_composites'):
        nx=int(r.integers(2,6));ny=int(r.integers(2,5));centersx=np.linspace(-.7,.7,nx);centersy=np.linspace(-.65,.65,ny)
        sx=1.4/nx*float(r.uniform(.33,.43));sy=1.3/ny*float(r.uniform(.33,.43));stagger=float(r.uniform(-.12,.12))
        for j,cy in enumerate(centersy):
            for i,cx in enumerate(centersx):
                if family=='mixed_composites' and r.random()<.15:continue
                tree=composite(r)[0] if family=='mixed_composites' else None
                body(cx+(j%2)*stagger,cy,sx,sy,rotation,tree)
    elif family=='composite_rows':
        count=int(r.integers(2,7));pitch=1.4/count
        for cy in np.linspace(-.65,.65,count):body(0,cy,r.uniform(.6,.8),pitch*r.uniform(.24,.37),rotation)
    elif family=='radial_composites':
        count=int(r.integers(4,10));radius=float(r.uniform(.35,.58))
        for angle in np.arange(count)*2*np.pi/count+rotation:
            body(radius*np.cos(angle),radius*np.sin(angle),r.uniform(.2,.32),r.uniform(.12,.2),angle+float(r.uniform(-.25,.25)))
    elif family=='bezier_network':
        tree={'kind':'bezier','points':[[-.85,0],[-.3,float(r.uniform(-.4,.4))],[.3,float(r.uniform(-.4,.4))],[.85,0]],'width':float(r.uniform(.09,.18))}
        if r.random()<.55:
            for anchor in np.linspace(-.5,.5,int(r.integers(2,5))):
                for sign in (-1,1):
                    branch={'kind':'bezier','points':[[float(anchor),0],[float(anchor+.05),sign*.2],[float(anchor+.15),sign*.4],[float(anchor+.25),sign*.65]],'width':float(r.uniform(.07,.13))}
                    tree={'kind':'union','a':tree,'b':branch}
            # A Boolean bite visibly changes the trunk/branches.
            cutter={'kind':'circle','radius':float(r.uniform(.08,.16)),'transform':{'cx':float(r.uniform(-.5,.5)),'cy':0}}
            tree={'kind':'difference','a':tree,'b':cutter}
            body(0,0,1,1,rotation,tree)
        else:
            for cy in np.linspace(-.65,.65,int(r.integers(2,6))):body(0,cy,.95,.8,rotation,tree)
    else:raise ValueError(family)
    return {'family':family,'seed':seed,'bodies':bodies,'prototype_operations':ops}

def render(program,resolution=128):
    axis=(np.arange(resolution)+.5)/resolution*2-1
    x,y=np.meshgrid(axis,axis);h=np.zeros((resolution,resolution),np.float32)
    for b in program['bodies']:
        u,v=frame(x,y,**b['transform']);crop=(abs(u)<1.65)&(abs(v)<1.65)
        mask=np.zeros(h.shape,bool);mask[crop]=evaluate(b['tree'],u[crop],v[crop])
        height=np.clip(b['height']*(1+b['height_slope'][0]*u+b['height_slope'][1]*v),.15,1)
        h=np.maximum(h,np.where(mask,height,0).astype(np.float32))
    h[:3]=0;h[-3:]=0;h[:,:3]=0;h[:,-3:]=0
    return h

def gallery(images,path,titles=None,ncols=6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    nr=(len(images)+ncols-1)//ncols
    fig,axs=plt.subplots(nr,ncols,figsize=(ncols*2,nr*2),squeeze=False,layout='constrained')
    for i,ax in enumerate(axs.flat):
        if i<len(images):
            ax.imshow(np.squeeze(images[i]),origin='lower',vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
            if titles:ax.set_title(titles[i],fontsize=8)
        ax.set_axis_off()
    fig.savefig(path,dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--per-family',type=int,default=1000);p.add_argument('--resolution',type=int,default=128);p.add_argument('--seed',type=int,default=20261120)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    n=args.per_family*len(FAMILIES);data=np.lib.format.open_memmap(out/'heightmaps.npy',mode='w+',dtype=np.float32,shape=(n,1,args.resolution,args.resolution))
    rng=np.random.default_rng(args.seed);seen=set();records=[];splits={k:[] for k in ('train','validation','test')};start=time.perf_counter()
    for fi,family in enumerate(FAMILIES):
        group=[]
        for j in range(args.per_family):
            index=fi*args.per_family+j
            for attempt in range(100):
                seed=int(rng.integers(0,2**32-1));program=sample_program(family,seed);h=render(program,args.resolution)
                digest=hashlib.sha256(h.tobytes()).hexdigest();occ=float((h>0).mean())
                if .035<occ<.65 and digest not in seen:break
            else:raise RuntimeError('Failed to generate unique nonempty CSG')
            seen.add(digest);data[index,0]=h;group.append(index)
            records.append({'index':index,'family':family,'seed':seed,'occupancy':occ,'sha256':digest,'program':program})
        rng.shuffle(group);a=int(len(group)*.8);b=int(len(group)*.9)
        for key,ids in zip(splits,(group[:a],group[a:b],group[b:])):splits[key]+=ids
        data.flush();print(f'{family}: {len(group)}',flush=True)
    for ids in splits.values():rng.shuffle(ids)
    np.savez(out/'splits.npz',**{k:np.array(v,dtype=np.int64) for k,v in splits.items()})
    (out/'programs.jsonl').write_text('\n'.join(json.dumps(r) for r in records)+'\n',encoding='utf-8')
    with (out/'heightmaps.npy').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    manifest={'shape':list(data.shape),'seed':args.seed,'families':FAMILIES,'unique':len(seen),'sha256':digest,'split_sizes':{k:len(v) for k,v in splits.items()},
        'physical_extent_mm':[20,20,10],'scope':'Random deterministic CSG programs; not GA fitness optimization. Base-attached columns. No CFD labels.',
        'elapsed_seconds':time.perf_counter()-start}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    selected=[fi*args.per_family+j for fi in range(len(FAMILIES)) for j in range(6)]
    gallery(data[selected],out/'source_gallery.png',[records[i]['family']+f' #{i}' for i in selected])
    print(json.dumps(manifest),flush=True)

if __name__=='__main__':main()
