"""Seeded, CPU-only single-channel continuous height fields; not 3-D occupancy voxels."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

FAMILIES = ('straight_angular', 'curved_ribbons', 'branching_ridges',
            'stepped_platforms', 'smooth_relief', 'mixed')


def gate_height(values, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError('Height gate must be between zero and one')
    return np.where(values < threshold, 0.0, values).astype(np.float32)


class HeightPainter:
    def __init__(self, resolution, seed):
        self.rng = np.random.default_rng(seed)
        grid = (np.arange(resolution, dtype=np.float32) + .5) / resolution * 2 - 1
        self.x, self.y = np.meshgrid(grid, grid)
        self.h = np.zeros((resolution, resolution), dtype=np.float32)

    def local(self, cx, cy, angle):
        c, s = np.cos(angle), np.sin(angle)
        return c*(self.x-cx)+s*(self.y-cy), -s*(self.x-cx)+c*(self.y-cy)

    def rectangle(self, cx, cy, width, length, angle, height, ramp=0):
        u, v = self.local(cx, cy, angle)
        mask = (abs(u) <= length/2) & (abs(v) <= width/2)
        profile = np.ones_like(u) if not ramp else np.clip(.15 + .85*(u/length+.5), .15, 1)
        self.h = np.maximum(self.h, np.where(mask, height*profile, 0))

    def mound(self):
        r = self.rng
        u, v = self.local(*r.uniform(-.65, .65, 2), r.uniform(0, np.pi))
        radius = (u/r.uniform(.12,.65))**2+(v/r.uniform(.12,.65))**2
        profile = np.maximum(0, 1-radius)**r.uniform(.5,2.0)
        self.h = np.maximum(self.h, r.uniform(.15,.98)*profile)

    def ribbon(self, points, width, heights=None):
        points = np.asarray(points)
        if heights is None:
            heights = self.rng.uniform(.15,.95,len(points))
        widths = np.broadcast_to(width, (len(points),))
        for i, (a,b) in enumerate(zip(points[:-1],points[1:])):
            d=b-a
            t=np.clip(((self.x-a[0])*d[0]+(self.y-a[1])*d[1])/(d@d+1e-12),0,1)
            distance=np.sqrt((self.x-a[0]-t*d[0])**2+(self.y-a[1]-t*d[1])**2)
            w=(1-t)*widths[i]+t*widths[i+1]
            height=(1-t)*heights[i]+t*heights[i+1]
            self.h=np.maximum(self.h,np.where(distance<=w/2,height,0))

    def straight(self):
        r=self.rng
        count=int(r.integers(1,9))
        common_angle=r.uniform(0,np.pi)
        for i in range(count):
            angle=common_angle if r.random()<.5 else common_angle+r.choice([0,np.pi/2,np.pi/4])
            self.rectangle(*r.uniform(-.75,.75,2),r.uniform(.04,.23),r.uniform(.25,1.8),
                           angle,r.uniform(.12,.98),r.random()<.25)
        if r.random()<.45:
            pts=r.uniform(-.8,.8,(int(r.integers(3,6)),2))
            self.ribbon(pts,r.uniform(.04,.16),np.full(len(pts),r.uniform(.2,.9)))

    def curves(self):
        r=self.rng
        for _ in range(int(r.integers(1,5))):
            kind=r.integers(3)
            t=np.linspace(0,1,27)
            if kind==0:
                points=np.column_stack((np.linspace(-.9,.9,len(t)),
                        r.uniform(.12,.5)*np.sin(2*np.pi*r.uniform(.5,1.5)*t+r.uniform(0,6.28))))
            elif kind==1:
                ctrl=r.uniform(-.9,.9,(4,2))
                points=(1-t[:,None])**3*ctrl[0]+3*(1-t[:,None])**2*t[:,None]*ctrl[1]+3*(1-t[:,None])*t[:,None]**2*ctrl[2]+t[:,None]**3*ctrl[3]
            else:
                a=np.linspace(r.uniform(0,2),r.uniform(3.5,6),len(t))
                points=np.column_stack((r.uniform(.2,.75)*np.cos(a),r.uniform(.2,.75)*np.sin(a)))
            angle=r.uniform(0,6.28)
            rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            points=points@rotation.T+r.uniform(-.3,.3,2)
            width=np.linspace(r.uniform(.04,.16),r.uniform(.04,.2),len(t))
            heights=np.linspace(r.uniform(.12,.95),r.uniform(.12,.95),len(t))
            self.ribbon(points,width,heights)

    def branches(self):
        r=self.rng
        root=r.uniform(-.5,.5,2)
        for _ in range(int(r.integers(3,9))):
            angle=r.uniform(0,2*np.pi)
            end=root+r.uniform(.35,1.1)*np.array([np.cos(angle),np.sin(angle)])
            mid=.5*(root+end)+r.uniform(-.15,.15,2)
            self.ribbon([root,mid,end],[r.uniform(.10,.22),r.uniform(.06,.14),r.uniform(.035,.09)],
                        [r.uniform(.5,.95),r.uniform(.3,.8),r.uniform(.12,.6)])
            if r.random()<.6:
                off=mid+r.uniform(.2,.55)*np.array([np.cos(angle+1),np.sin(angle+1)])
                self.ribbon([mid,off],r.uniform(.04,.1),[r.uniform(.3,.8),r.uniform(.15,.6)])

    def steps(self):
        r=self.rng
        for _ in range(int(r.integers(1,4))):
            center=r.uniform(-.5,.5,2)
            angle=r.uniform(0,np.pi)
            width,length=r.uniform(.35,1.3,2)
            levels=int(r.integers(2,6)); maximum=r.uniform(.4,.98)
            for level in range(levels):
                ratio=1-.75*level/levels
                self.rectangle(*center,width*ratio,length*ratio,angle,maximum*(level+1)/levels)

    def relief(self):
        r=self.rng
        if r.random()<.5:
            for _ in range(int(r.integers(2,8))): self.mound()
        else:
            field=np.zeros_like(self.h)
            for _ in range(int(r.integers(3,9))):
                angle=r.uniform(0,6.28); f=r.uniform(1,5)
                field+=r.uniform(.2,1)*np.cos(f*(np.cos(angle)*self.x+np.sin(angle)*self.y)+r.uniform(0,6.28))
            field=(field-field.min())/(np.ptp(field)+1e-8)
            cutoff=r.uniform(.25,.65)
            self.h=np.clip((field-cutoff)/(1-cutoff),0,1)*r.uniform(.3,.98)

    def paint(self, family):
        if family=='straight_angular': self.straight()
        elif family=='curved_ribbons': self.curves()
        elif family=='branching_ridges': self.branches()
        elif family=='stepped_platforms': self.steps()
        elif family=='smooth_relief': self.relief()
        elif family=='mixed':
            self.rng.choice([self.straight,self.curves,self.branches])()
            self.rng.choice([self.steps,self.relief])()
        else: raise ValueError(family)
        # A fixed edge margin leaves the design inside its base footprint.
        self.h[:2,:]=0; self.h[-2:,:]=0; self.h[:,:2]=0; self.h[:,-2:]=0
        return np.clip(self.h,0,1).astype(np.float32)


def generate_sample(resolution, family, seed):
    return HeightPainter(resolution,seed).paint(family)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8-sig'))
    cfg=config['dataset']; out=args.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    n=cfg['samples_per_family']*len(cfg['families']); size=cfg['resolution']
    arrays=np.lib.format.open_memmap(out/'heightmaps.npy',mode='w+',dtype=np.float32,shape=(n,1,size,size))
    rng=np.random.default_rng(cfg['seed']); records=[]; hashes=set(); indices={k:[] for k in ('train','validation','test')}
    start=time.perf_counter()
    for fi,family in enumerate(cfg['families']):
        group=[]
        for j in range(cfg['samples_per_family']):
            idx=fi*cfg['samples_per_family']+j
            for attempt in range(100):
                seed=int(rng.integers(0,2**32-1)); h=generate_sample(size,family,seed)
                digest=hashlib.sha256(h.tobytes()).hexdigest()
                occupancy=float(np.mean(h>=config['application']['height_gate']))
                if .02<occupancy<.88 and digest not in hashes: break
            else: raise RuntimeError('Could not generate a nondegenerate unique sample')
            hashes.add(digest); arrays[idx,0]=h; group.append(idx)
            records.append({'index':idx,'family':family,'seed':seed,'sha256':digest,
                            'mean_height':float(h.mean()),'max_height':float(h.max()),'occupied_fraction_at_gate':occupancy})
        rng.shuffle(group); a=int(len(group)*cfg['train_fraction']); b=a+int(len(group)*cfg['validation_fraction'])
        indices['train']+=group[:a];indices['validation']+=group[a:b];indices['test']+=group[b:]
        arrays.flush(); print(f'{family}: {len(group)} samples; total {len(records)}/{n}',flush=True)
    for values in indices.values():rng.shuffle(values)
    arrays.flush()
    np.savez(out/'splits.npz',**{k:np.array(v,dtype=np.int64) for k,v in indices.items()})
    with (out/'samples.jsonl').open('w',encoding='utf-8') as f:
        for record in records:f.write(json.dumps(record)+'\n')
    manifest={'schema_version':1,'representation':'single_channel_continuous_heightmap',
              'shape':[n,1,size,size],'dtype':'float32','range':[0,1],
              'config':config,'split_sizes':{k:len(v) for k,v in indices.items()},
              'elapsed_seconds':time.perf_counter()-start,'unique_samples':len(hashes),
              'data_sha256':hashlib.file_digest((out/'heightmaps.npy').open('rb'),'sha256').hexdigest(),
              'scope':'Synthetic procedural height fields. No CFD labels, no fabrication validation; shapes have no undercuts by construction.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__':main()
