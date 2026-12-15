"""Compare occupied footprints at a fixed height threshold, using saved outputs."""
import argparse
import json
import os
from pathlib import Path
from collections import deque
import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2]/'.tools/matplotlib'))


def topology(mask):
    """8-connected foreground components; holes are enclosed 4-connected background."""
    h,w=mask.shape
    def regions(a,diagonal):
        pending=set(map(int,np.flatnonzero(a)))
        steps=[(-1,0),(1,0),(0,-1),(0,1)]
        if diagonal:steps += [(-1,-1),(-1,1),(1,-1),(1,1)]
        count=0;enclosed=0
        while pending:
            first=pending.pop();q=deque([first]);border=False;count+=1
            while q:
                row,col=divmod(q.popleft(),w)
                border |= row==0 or col==0 or row==h-1 or col==w-1
                for dr,dc in steps:
                    r,c=row+dr,col+dc
                    if 0<=r<h and 0<=c<w:
                        idx=r*w+c
                        if idx in pending:pending.remove(idx);q.append(idx)
            enclosed+=int(not border)
        return count,enclosed
    components,_=regions(mask,True)
    _,holes=regions(~mask,False)
    return components,holes


def expand(mask):
    p=np.pad(mask,1)
    return np.logical_or.reduce([p[i:i+mask.shape[0],j:j+mask.shape[1]] for i in range(3) for j in range(3)])


def boundary(mask):
    # One-pixel inner boundary, four-neighbor definition.
    p=np.pad(mask,1)
    interior=p[1:-1,1:-1]&p[:-2,1:-1]&p[2:,1:-1]&p[1:-1,:-2]&p[1:-1,2:]
    return mask & ~interior


def scores(actual,predicted):
    tp=int((actual&predicted).sum());na=int(actual.sum());nb=int(predicted.sum())
    precision=tp/nb if nb else float(na==0)
    recall=tp/na if na else float(nb==0)
    ba,bp=boundary(actual),boundary(predicted)
    bprecision=float((bp&expand(ba)).sum()/bp.sum()) if bp.any() else float(not ba.any())
    brecall=float((ba&expand(bp)).sum()/ba.sum()) if ba.any() else float(not bp.any())
    return {'iou':tp/(na+nb-tp) if na+nb-tp else 1.,'dice':2*tp/(na+nb) if na+nb else 1.,
            'precision':precision,'recall':recall,'missing_fraction':1-recall,
            'extra_fraction_of_prediction':1-precision,
            'boundary_f1_1px':2*bprecision*brecall/(bprecision+brecall) if bprecision+brecall else 0.}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--threshold',type=float,default=.05)
    parser.add_argument('--reference-output',type=Path)
    parser.add_argument('--candidate-output',type=Path)
    parser.add_argument('--reference-label',default='Previous AE')
    parser.add_argument('--candidate-label',default='Deblurred')
    parser.add_argument('--reference-key',default='previous_ae')
    parser.add_argument('--candidate-key',default='after_deblur')
    args=parser.parse_args()
    if not 0<args.threshold<=1:raise ValueError('Threshold must be in (0,1]')
    root=Path(__file__).resolve().parents[2]
    original=root/'outputs/heightmap_ae_20261109';deblur=root/'outputs/heightmap_ae_deblur_20261109'
    reference=args.reference_output or original
    candidate=args.candidate_output or deblur
    keys=(args.reference_key,args.candidate_key)
    if keys[0]==keys[1]:raise ValueError('Comparison keys must differ')
    indices=np.load(original/'test_indices.npy')
    if not all(np.array_equal(indices,np.load(p/'test_indices.npy')) for p in (reference,candidate)):
        raise ValueError('Comparison splits differ')
    x=np.load(root/'data/heightmaps_20261109/heightmaps.npy',mmap_mode='r')[indices,0]
    old=np.load(reference/'test_reconstructed_raw.npy')[:,0]
    new=np.load(candidate/'test_reconstructed_raw.npy')[:,0]
    if old.shape!=x.shape or new.shape!=x.shape:raise ValueError('Prediction shape mismatch')
    masks=[a>=args.threshold for a in (x,old,new)]
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    records=[json.loads(line) for line in (root/'data/heightmaps_20261109/samples.jsonl').read_text(encoding='utf-8').splitlines()]
    rows=[]
    for j,idx in enumerate(indices):
        ac,ah=topology(masks[0][j]);row={'test_position':j,'dataset_index':int(idx),'family':records[int(idx)]['family'],'original_components':ac,'original_holes':ah}
        for name,mask in zip(keys,masks[1:]):
            pc,ph=topology(mask[j]);s=scores(masks[0][j],mask[j]);s.update(components=pc,holes=ph,
                component_count_match=int(ac==pc),hole_count_match=int(ah==ph),both_counts_match=int(ac==pc and ah==ph),
                absolute_component_count_error=abs(ac-pc),absolute_hole_count_error=abs(ah-ph))
            row[name]=s
        rows.append(row)
        if (j+1)%300==0:print(f'Mask evaluation {j+1}/{len(indices)}',flush=True)
    def aggregate(subset):
        return {name:{key:float(np.mean([r[name][key] for r in subset])) for key in subset[0][name]} for name in keys}
    result={'threshold':args.threshold,'mask_rule':'height >= threshold','test_samples':len(rows),'aggregation':'unweighted mean across samples',
        'foreground_connectivity':8,'background_connectivity':4,'boundary_tolerance':'Chebyshev distance <= 1 pixel',
        'limitations':'Footprint masks discard height above threshold. Equal component/hole counts do not prove branches, locations or connectivity correspondence are preserved. No small components removed.',
        'sources':{keys[0]:str(reference.resolve()),keys[1]:str(candidate.resolve())},
        'overall':aggregate(rows),'per_family':{f:aggregate([r for r in rows if r['family']==f]) for f in dict.fromkeys(r['family'] for r in rows)}}
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (out/'per_sample.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')
    positions=np.load(original/'displayed_examples.npz')['test_positions']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['Straight / angular','Curved ribbons','Branching ridges','Stepped platforms','Smooth relief','Mixed','Prior worst case']
    for n,filename in ((3,'mask_preview.png'),(len(positions),'mask_all.png')):
        fig,axs=plt.subplots(n,4,figsize=(10,2.25*n),layout='constrained')
        for row,pos in enumerate(positions[:n]):
            a,b,c=[m[pos] for m in masks]
            rgb=np.zeros((*a.shape,3),np.float32);rgb[a&c]=[.85,.85,.85];rgb[a&~c]=[1,.2,.15];rgb[~a&c]=[.1,.8,1]
            for col,im in enumerate((a,b,c,rgb)):
                axs[row,col].imshow(im,cmap='gray',vmin=0,vmax=1,origin='lower',interpolation='nearest')
                axs[row,col].set_xticks([]);axs[row,col].set_yticks([])
                if row==0:axs[row,col].set_title(['Original mask',args.reference_label+' mask',args.candidate_label+' mask','Missing: red / Extra: blue'][col],fontsize=9)
                if col in (1,2):axs[row,col].set_xlabel(f'IoU = {rows[int(pos)][keys[col-1]]["iou"]:.3f}',fontsize=9)
            axs[row,0].set_ylabel(names[row],fontsize=9)
        fig.suptitle(f'Identical test samples; mask = height >= {args.threshold}; no cleanup',fontsize=11)
        fig.savefig(out/filename,dpi=110);plt.close(fig)
    fig,axs=plt.subplots(3,3,figsize=(8,7),layout='constrained')
    for row,pos in enumerate(positions[:3]):
        for col,a in enumerate((x,old,new)):
            axs[row,col].imshow(a[pos],vmin=0,vmax=1,cmap='viridis',origin='lower',interpolation='nearest')
            axs[row,col].set_xticks([]);axs[row,col].set_yticks([])
            if row==0:axs[row,col].set_title(['Original',args.reference_label,args.candidate_label][col],fontsize=10)
        axs[row,0].set_ylabel(names[row],fontsize=9)
    fig.savefig(out/'height_preview.png',dpi=110);plt.close(fig)
    print(json.dumps(result['overall'],indent=2))


if __name__=='__main__':main()
