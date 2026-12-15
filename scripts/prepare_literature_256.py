"""Preserve original MTO examples at 256, with geometry-identical DOE grid controls."""
import hashlib
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'.tools/matplotlib')
import numpy as np
from prepare_cfd_pilot import descriptors
from run_pipeline import save,utc

OUT=ROOT/'outputs/literature_benchmarks_256_20261110'
DATA=ROOT/'data/mto2d_full_20261109'


def main():
    if OUT.exists():raise FileExistsError('Preserve frozen benchmark')
    OUT.mkdir();(OUT/'heightmaps').mkdir();(OUT/'configs').mkdir()
    original=json.loads((DATA/'download_manifest.json').read_text())
    x=np.load(DATA/'gamma_5666_half.npy',mmap_mode='r')
    cfg=json.loads((ROOT/'configs/heightmap_openfoam.json').read_text())
    for k in ('pairs','pair_index'):cfg.pop(k)
    cfg['iterations']=1000
    cfg['step_timeout_seconds']=43200  # Refined CPU grid; outer iterations remain exactly 1000.
    rows=[];grids=[];sources=[]
    def add(label,h,source,group):
        path=OUT/'heightmaps'/f'{label}.npy';np.save(path,h.astype(np.float32))
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        config_path=OUT/'configs'/f'{label}.json'
        save(config_path,{**cfg,'heightmap_npy':str(path.relative_to(ROOT)),'heightmap_sha256':sha,'source':source})
        shape=h.astype(float)*10
        rows.append({'sequence':len(rows)+1,'pair_index':len(rows),'source_row':source['source_row'], 'family':group,'group':group,'label':label,
                     'run_name':'literature256_20261110_'+label,'config':str(config_path),'meshed_shape_sha256':hashlib.sha256(shape.tobytes()).hexdigest(),
                     'descriptors':descriptors(shape),'source':source})
        grids.append(shape)
    for idx in (1728,5202,3147):
        a=x[idx];full=np.concatenate([a,a[:,::-1]],axis=1).T;solid=full<.5
        mask=solid.reshape(256,2,256,1).mean((1,3))>=.5
        restored=mask.repeat(2,0)
        source={'source_row':idx,'source_family':'MTO2D numerical source','source':original['source'],'revision':original['revision'],
                'source_half_array_sha256':hashlib.sha256(a.tobytes()).hexdigest(),
                'solid_mask_iou_source_to_grid':float((solid&restored).sum()/(solid|restored).sum()),
                'fluid_mask_iou_source_to_grid':float(((~solid)&(~restored)).sum()/((~solid)|(~restored)).sum()),
                'different_pixel_fraction_source_to_grid':float((solid!=restored).mean()),
                'conversion':'gamma<0.5, mirror left half, transpose to +x flow, 2x1 block majority to 256x256, assign uniform extra height. No hand tracing or smoothing.',
                'resolution':256,'full_footprint_mm':[20,20],'selection':'Original three displayed examples restored; no filtering to fit a coarse grid and no performance selection.',
                'original_reported_objectives_reused':False}
        sources.append(source)
        for height in (2.5,5.):
            add(f'mto_row{idx}_h{str(height).replace(".","p")}',mask.astype(np.float32)*height/10,{**source,'extrusion_height_mm':height},'MTO2D')
    old=json.loads((ROOT/'outputs/cfd10_1000_20261109/manifest.json').read_text())
    for idx in (922,2699):
        row=next(r for r in old['candidates'] if r['pair_index']==idx)
        path=ROOT/'runs'/row['run_name']/'meshed_height_mm.npy'
        h64=np.load(path);h256=h64.repeat(4,0).repeat(4,1)
        if abs(h64.mean()-h256.mean())>1e-12:raise ValueError('Upsampling changed volume')
        add(f'doe_reference_p{idx}',h256/10,{'source_row':idx,'source_family':row['family']+' DOE grid control',
             'source':str(path),'source_array_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'conversion':'Repeat each already-solved 64x64 column into 4x4 identical columns. Physical footprint, step boundaries and heights unchanged.',
             'resolution':256,'original_run_name':row['run_name'],'extrusion_height_mm':float(h64.max()),
             'different_pixel_fraction_source_to_grid':0.,'original_reported_objectives_reused':False},'DOE_grid_control')
    manifest={'batch':OUT.name,'created_utc':utc(),'status':'frozen_pending_CFD','iterations':1000,'maximum_concurrent_cases':2,
              'candidates':rows,'n_cases':8,'n_literature':6,'n_doe_grid_controls':2,'resolution':256,'expected_cells':3334144,
              'geometry_scope':'Original three MTO numerical examples at 256; two original DOE geometries re-evaluated on the identical grid.',
              'comparison_scope':'Same physical conditions; all eight new cases use the same 256 plan grid. Original DOE48 results at 64 shown only as coarse-grid references. Fin volume differs. All external comparisons excluded from the latent GP.',
              'heatgen_status':'Excluded: no public source coordinates retrieved; user rejects figure-digitized approximations.',
              'wait_for_workflow':str(ROOT/'outputs/doe48_1000_20261110/workflow_status.json')}
    save(OUT/'manifest.json',manifest);np.save(OUT/'selected_meshed_height_mm.npy',np.array(grids))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
    for j,s in enumerate(sources):
        idx=s['source_row'];full=np.concatenate([x[idx],x[idx,:,::-1]],axis=1).T
        for ax,a,title in ((axes[0,j],full<.5,f'Original numerical row {idx}'),(axes[1,j],grids[2*j]>0,f'256x256; difference {100*s["different_pixel_fraction_source_to_grid"]:.2f}%')):
            ax.imshow(a,origin='lower',cmap='gray_r',extent=(0,20,0,20),interpolation='nearest');ax.set(title=title,xticks=[],yticks=[])
    fig.suptitle('Preserve the source geometry by refining the grid; black=solid; flow +x')
    fig.savefig(OUT/'source_to_256.png',dpi=150);plt.close(fig)
    print(json.dumps({'output':str(OUT),'n_cases':8,'cells_each':3334144,'source_differences':[s['different_pixel_fraction_source_to_grid'] for s in sources]},indent=2))


if __name__=='__main__':main()
