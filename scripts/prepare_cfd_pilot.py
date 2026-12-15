"""Freeze a geometry-only, family-balanced 10-case CFD pilot before outcomes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.tools/matplotlib'))
import numpy as np
from run_pipeline import save,utc

ROOT=Path(__file__).resolve().parents[1]
FAMILY_COUNTS={'parallel_ribs':2,'curved_ribs':2,'branching_ribs':2,'radial_fins':1,'graded_pin_field':1,'warped_lattice':2}


def descriptors(h):
    """Physical descriptors of the actual quantized CFD columns, no CFD labels."""
    dx=dy=20/h.shape[-1]
    padded=np.pad(h,((1,1),(1,1)))
    sides=float(np.abs(np.diff(padded,axis=0)).sum()*dx+np.abs(np.diff(padded,axis=1)).sum()*dy)
    # Footprint x edges face fluid. Its y edges coincide with channel walls;
    # a fin face there is an external wall, not a fluid-solid interface.
    wall_faces=float((h[0,:].sum()+h[-1,:].sum())*dx)
    return {'fin_volume_mm3':float(h.sum()*dx*dy),'fluid_solid_area_mm2':1200+sides-wall_faces,
            'max_extra_height_mm':float(h.max()),'frontal_projected_area_mm2':float(h.max(axis=1).sum()*dy),
            'occupied_fraction':float((h>0).mean()),'vertical_side_area_mm2':sides}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',default='cfd10_1000_20261109');args=p.parse_args()
    import re
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.batch):raise ValueError('Invalid batch name')
    out=ROOT/'outputs'/args.batch
    if out.exists():raise FileExistsError(out)
    out.mkdir();(out/'configs').mkdir()
    pairs=ROOT/'outputs/heightmap_structured_20261109/pairs';z=np.load(pairs/'z.npy').astype(np.float64)
    pool=np.load(pairs/'decoder_gated.npy',mmap_mode='r')
    records=[json.loads(s) for s in (pairs/'index.jsonl').read_text().splitlines()]
    mean=z.mean(0);scale=z.std(0);scale=np.maximum(scale,1e-8);zs=(z-mean)/scale
    # 128D representation remains unchanged. Scaling is frozen using unlabeled pool.
    np.savez(out/'pool_latent_transform.npz',mean=mean,scale=scale)
    selected=[]
    for family,count in FAMILY_COUNTS.items():
        ids=np.array([r['pair_index'] for r in records if r['source_family']==family and r['split']=='test' and r['pair_index']!=2110])
        centre=zs[ids].mean(0)
        first=int(ids[np.argmin(np.sum((zs[ids]-centre)**2,axis=1))]);chosen=[first]
        if count==2:
            distance=np.sum((zs[ids]-zs[first])**2,axis=1)
            chosen.append(int(ids[np.argmax(distance)]))
        selected.extend(chosen)
    config=json.loads((ROOT/'configs/heightmap_openfoam.json').read_text());config['iterations']=1000
    candidates=[];shapes=[];hashes=set()
    for seq,idx in enumerate(selected):
        h=np.floor(np.asarray(pool[idx,0],dtype=np.float64)*10/.5+.5)*.5
        digest=hashlib.sha256(h.tobytes()).hexdigest()
        if digest in hashes:raise ValueError('Duplicate CFD geometry')
        hashes.add(digest);shapes.append(h)
        run=f'{args.batch}_{seq+1:02d}_p{idx}'
        cfg={**config,'pair_index':idx};path=out/'configs'/f'{run}.json';save(path,cfg)
        candidates.append({'sequence':seq+1,'pair_index':idx,'family':records[idx]['source_family'],'run_name':run,
            'config':str(path),'meshed_shape_sha256':digest,'z_sha256':records[idx]['z_sha256'],
            'decoder_shape_sha256':records[idx]['decoded_gated_sha256'],'descriptors':descriptors(h)})
    shapes=np.array(shapes);np.save(out/'selected_z.npy',z[selected]);np.save(out/'selected_meshed_height_mm.npy',shapes)
    n=len(selected);iou=np.ones((n,n));hd=np.zeros((n,n));zd=np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            a=shapes[i]>0;b=shapes[j]>0;iou[i,j]=(a&b).sum()/(a|b).sum()
            hd[i,j]=np.sqrt(np.mean((shapes[i]-shapes[j])**2));zd[i,j]=np.sqrt(np.mean((zs[selected[i]]-zs[selected[j]])**2))
    np.savez(out/'pairwise_diversity.npz',mask_iou=iou,height_rms_mm=hd,standardized_latent_rms=zd)
    triangles=np.triu_indices(n,1)
    diversity={'families':len(FAMILY_COUNTS),'unique_meshed_shapes':len(hashes),
        'mask_iou_pairwise_min_median_max':np.quantile(iou[triangles],[0,.5,1]).tolist(),
        'height_rms_mm_pairwise_min_median_max':np.quantile(hd[triangles],[0,.5,1]).tolist(),
        'latent_rms_pairwise_min_median_max':np.quantile(zd[triangles],[0,.5,1]).tolist()}
    save(out/'manifest.json',{'batch':args.batch,'created_utc':utc(),'status':'selected_before_new_CFD_outcomes',
        'selection':'Within each family, closest point to unlabeled test-family latent centroid; for four two-sample families add farthest latent point. Exclude previously computed pair 2110. No new CFD outcome used.',
        'family_counts':FAMILY_COUNTS,'iterations':1000,'maximum_concurrent_cases':2,'solver_mode':'CPU serial per case',
        'primary_target':'base_max_C','secondary_target':'pressure_drop_Pa','pairs':str(pairs),'candidates':candidates,'diversity':diversity,
        'surrogate_protocol':{'primary':'128D latent isotropic Matern GP','diagnostics':['unlabeled-pool PCA4 latent GP','4 physical geometry descriptor GP'],
            'validation':'Leave-one-out with target normalization and hyperparameter fitting repeated within each training fold; compare with training-fold mean and nearest-neighbor predictions.',
            'eligibility':'All numerical convergence checks plus solved geometry match. Record boundary-contact advisories separately.',
            'BO':'Rank unevaluated frozen decoder candidates using expected improvement; no extra CFD or validated improvement claimed.'}})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,5,figsize=(13,5.7),layout='constrained')
    for ax,r,h in zip(axs.flat,candidates,shapes):
        ax.imshow(h,origin='lower',vmin=0,vmax=10,cmap='viridis',interpolation='nearest')
        ax.set_title(f'#{r["pair_index"]} {r["family"].replace("_"," ")}\nV={r["descriptors"]["fin_volume_mm3"]:.0f} mm3',fontsize=9)
        ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('10 frozen CFD geometries: actual decoder outputs after gate and height quantization')
    fig.savefig(out/'selected_shapes.png',dpi=120);plt.close(fig)
    print(json.dumps({'manifest':str(out/'manifest.json'),'selected':selected,'diversity':diversity},indent=2))


if __name__=='__main__':main()
