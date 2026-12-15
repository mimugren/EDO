"""Freeze six MTO-2D numerical-source benchmarks, without figure tracing or performance selection."""
import hashlib
import json
import os
from pathlib import Path
os.environ['MPLCONFIGDIR'] = str(Path(__file__).resolve().parents[1]/'.tools/matplotlib')
import numpy as np
from prepare_cfd_pilot import descriptors
from run_pipeline import save, utc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/literature_benchmarks_20261110_v2'
DATA = ROOT/'data/mto2d_full_20261109'


def main():
    if OUT.exists():
        raise FileExistsError('Preserve the frozen literature comparison')
    OUT.mkdir(); (OUT/'heightmaps').mkdir(); (OUT/'configs').mkdir()
    source_manifest = json.loads((DATA/'download_manifest.json').read_text())
    field_path = DATA/'gamma_5666_half.npy'
    expected = next(r['sha256'] for r in source_manifest['files'] if r['file']==field_path.name)
    with field_path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError('Published numerical field changed')
    x = np.load(field_path, mmap_mode='r', allow_pickle=False)
    # Screen by source-mask preservation, never by reported or new CFD performance.
    screening, accepted, masks = [], [], {}
    for idx, a in enumerate(x):
        b = a < .5
        coarse = b.reshape(64,4,32,8).mean((1,3)) >= .5
        restored = coarse.repeat(4,0).repeat(8,1)
        si = float((b & restored).sum()/(b | restored).sum())
        fi = float(((~b) & (~restored)).sum()/((~b) | (~restored)).sum())
        diff = float((b != restored).mean())
        passed = diff < .05 and min(si,fi) > .85
        screening.append({'source_row':idx, 'pixel_difference':diff, 'solid_iou':si, 'fluid_iou':fi, 'passed':passed})
        if passed:
            accepted.append(idx); masks[idx] = coarse
    if len(accepted)<3:
        raise ValueError('Insufficient source-preserving geometries on the shared grid')
    source_rows = [min(accepted, key=lambda i:screening[i]['pixel_difference'])]
    while len(source_rows)<3:
        source_rows.append(max((i for i in accepted if i not in source_rows),
                              key=lambda i:min(float((masks[i]!=masks[j]).mean()) for j in source_rows)))
    save(OUT/'source_fidelity_screening.json', {'criteria':'pixel difference < 5%; both solid and fluid IoU > 0.85 at gamma 0.5',
                                              'accepted_count':len(accepted), 'selected':source_rows, 'rows':screening})
    cfg = json.loads((ROOT/'configs/heightmap_openfoam.json').read_text())
    for key in ('pairs','pair_index'):
        cfg.pop(key)
    cfg['iterations'] = 1000
    candidates, grids, audits = [], [], []
    for idx in source_rows:
        source = x[idx]
        full = np.concatenate([source, source[:, ::-1]], axis=1)
        # Source image flow is top-to-bottom. Transpose maps that to CFD +x;
        # the source left-right symmetry then becomes the CFD transverse symmetry.
        flow_oriented = full.T
        solid = flow_oriented < .5
        occupancy = solid.reshape(64,8,64,4).mean(axis=(1,3))
        mask = occupancy >= .5
        restored = mask.repeat(8,axis=0).repeat(4,axis=1)
        audit = {'source_row': idx, 'source_half_array_sha256': hashlib.sha256(source.tobytes()).hexdigest(),
                 'solid_mask_iou_source_to_grid': float((solid & restored).sum()/(solid | restored).sum()),
                 'fluid_mask_iou_source_to_grid': float(((~solid) & (~restored)).sum()/((~solid) | (~restored)).sum()),
                 'different_pixel_fraction_source_to_grid': float((solid != restored).mean()),
                 'source_solid_area_fraction': float(solid.mean()), 'grid_solid_area_fraction': float(mask.mean()),
                 'source': source_manifest['source'], 'revision': source_manifest['revision'], 'source_file_sha256': expected,
                 'conversion': 'gamma<0.5 solid, mirror half-domain, transpose so original top-to-bottom flow maps to +x, 8x4 block occupancy >=0.5 on shared 64x64 grid. No smoothing or manual redrawing.',
                 'full_footprint_mm': [20,20], 'source_rows_selection': 'All 5666 rows screened by geometry fidelity; smallest mask error first, then maximize minimum mask difference among passing rows. No performance labels used; not literature-best designs.'}
        save(OUT/f'geometry_audit_row{idx}.json', audit)
        audits.append(audit)
        for height in (2.5, 5.0):
            number = len(candidates)
            label = f'mto_row{idx}_h{str(height).replace(".","p")}'
            h = mask.astype(np.float32)*height/10
            path = OUT/'heightmaps'/f'{label}.npy'; np.save(path,h)
            source_meta = {**audit, 'extrusion_height_mm': height, 'original_reported_objectives_reused': False}
            config = {**cfg, 'heightmap_npy': str(path.relative_to(ROOT)), 'heightmap_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'source': source_meta}
            config_path = OUT/'configs'/f'{label}.json'; save(config_path,config)
            run_name = f'literature_v2_20261110_{label}'
            shape = h.astype(float)*10
            # Integer benchmark ID avoids duplicate audit keys across the two heights;
            # this is not a latent-pool index. Original source_row stays explicit.
            row = {'sequence':number+1, 'pair_index':number, 'source_row':idx, 'family':'MTO2D', 'label':label,
                   'run_name':run_name, 'config':str(config_path), 'meshed_shape_sha256':hashlib.sha256(shape.tobytes()).hexdigest(),
                   'descriptors':descriptors(shape), 'source':source_meta}
            candidates.append(row); grids.append(shape)
    manifest = {'batch': OUT.name, 'created_utc':utc(), 'status':'frozen_pending_CFD', 'iterations':1000, 'maximum_concurrent_cases':2,
                'candidates':candidates, 'n_cases':6, 'source_rows':source_rows, 'heights_mm':[2.5,5.0],
                'geometry_scope':'Published numerical MTO footprints adapted to common 3D air-CFD conditions; no HeatGen figure-derived approximations.',
                'comparison_scope':'Same domain, material, heat load, inlet and grid as DOE48; fin volume reported, not equalized. These points are external evaluation controls, excluded from latent GP training.',
                'heatgen_status':'Not scheduled: public source CAD/control-point files not located; user requires original coordinates.',
                'other_public_STL_candidate':{'url':'https://data.mendeley.com/datasets/ttdtd3m48j/1','status':'Original STL archive identified; not downloaded or simulated. Surface-based 3D structures require a general volumetric mesher, not a heightmap projection.'},
                'wait_for_workflow':str(ROOT/'outputs/doe48_1000_20261110/workflow_status.json')}
    save(OUT/'manifest.json',manifest)
    np.save(OUT/'selected_meshed_height_mm.npy',np.array(grids))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
    for col,(idx,audit) in enumerate(zip(source_rows,audits)):
        full=np.concatenate([x[idx],x[idx,:,::-1]],axis=1).T
        axes[0,col].imshow(full<.5,origin='lower',extent=(0,20,0,20),cmap='gray_r',interpolation='nearest')
        axes[0,col].set(title=f'Published numerical row {idx}',xticks=[],yticks=[])
        axes[1,col].imshow(grids[col*2]>0,origin='lower',extent=(0,20,0,20),cmap='gray_r',interpolation='nearest')
        axes[1,col].set(title=f'CFD grid 64x64; solid IoU {audit["solid_mask_iou_source_to_grid"]:.3f}\nMask difference {100*audit["different_pixel_fraction_source_to_grid"]:.2f}%',xlabel='Flow +x [mm]',ylabel='y [mm]')
    fig.suptitle('Original numerical MTO fields -> shared CFD grid; black=solid\nGeometry-fidelity selection, each at extra heights 2.5 and 5.0 mm; not HeatGen results')
    fig.savefig(OUT/'source_to_cfd_grid.png',dpi=150);plt.close(fig)
    print(json.dumps({'out':str(OUT),'cases':len(candidates),'audits':audits,'volumes_mm3':[r['descriptors']['fin_volume_mm3'] for r in candidates]},indent=2))


if __name__=='__main__':
    main()
