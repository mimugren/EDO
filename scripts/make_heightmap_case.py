"""Convert an actual decoded heightmap into a conformal Cartesian CHT case.

Each source pixel remains a plan-view cell. Height is rounded to the nearest
vertical cell. OpenFOAM supplies the cell ordering through writeCellCentres;
region assignment never assumes blockMesh numbering.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from make_basic_case import generate as generate_baseline,header,write_text
from summarize_basic_case import foam_field

ROOT=Path(__file__).resolve().parents[1]


def load_config(path):
    c=json.loads(path.read_text(encoding='utf-8-sig'))
    expected={'schema_version','pairs','pair_index','footprint_origin_mm','footprint_size_mm','maximum_extra_height_mm','vertical_cell_mm','upstream_cells','downstream_cells','iterations','pressure_max_iterations','step_timeout_seconds','require_pressure_target'}
    if set(c)!=expected or c['schema_version']!=1:raise ValueError('Unexpected heightmap CFD configuration')
    if c['footprint_origin_mm']!=[10.,0.] or c['footprint_size_mm']!=[20.,20.]:
        raise ValueError('Initial converter supports a 20x20 mm footprint at x=10,y=0 in the baseline duct')
    if not 0<c['maximum_extra_height_mm']<=15:raise ValueError('Maximum height must leave headspace')
    dz=c['vertical_cell_mm']
    if dz<=0 or abs(2/dz-round(2/dz))>1e-8 or abs(20/dz-round(20/dz))>1e-8:raise ValueError('Vertical cells must exactly divide base and air height')
    for k in ('pair_index','upstream_cells','downstream_cells','iterations','pressure_max_iterations','step_timeout_seconds'):
        if type(c[k]) is not int or c[k]<int(k!='pair_index'):raise ValueError(f'Invalid {k}')
    if c['iterations']<300 or c['iterations']%100:raise ValueError('Iterations must be >=300 and divisible by 100')
    if type(c['require_pressure_target']) is not bool:raise ValueError('Pressure target option must be bool')
    return c


def mesh_dictionary(c,resolution, *, localized_heater=False, scale=(1,1,1), air_height_mm=None):
    xs=[0,10,30,60];ys=[0,20];zs=[0,2,22]
    nx=[c['upstream_cells'],resolution,c['downstream_cells']]
    ny=[resolution]
    if localized_heater:
        if resolution % 4:
            raise ValueError('The 10 mm heater edges require a resolution divisible by four')
        xs=[0,10,15,25,30,60]
        ys=[0,5,15,20]
        quarter=resolution//4
        nx=[c['upstream_cells'],quarter,2*quarter,quarter,c['downstream_cells']]
        ny=[quarter,2*quarter,quarter]
    nz=[round(2/c['vertical_cell_mm']),round(20/c['vertical_cell_mm'])]
    xs=[x*scale[0] for x in xs]
    ys=[y*scale[1] for y in ys]
    zs=[z*scale[2] for z in zs]
    if air_height_mm is not None:
        zs[-1]=zs[1]+air_height_mm
        nz[-1]=round(air_height_mm/(c['vertical_cell_mm']*scale[2]))
    def v(i,j,k):return i+len(xs)*(j+len(ys)*k)
    points=[f'    ({x} {y} {z})' for z in zs for y in ys for x in xs]
    blocks=[];patches={k:[] for k in ('inlet','outlet','heatedBase','outerWalls')}
    if localized_heater:
        patches['unheatedBase']=[]
    for k in range(2):
        for j in range(len(ny)):
            for i in range(len(nx)):
                vv=[v(i,j,k),v(i+1,j,k),v(i+1,j+1,k),v(i,j+1,k),
                    v(i,j,k+1),v(i+1,j,k+1),v(i+1,j+1,k+1),v(i,j+1,k+1)]
                blocks.append('    hex ('+' '.join(map(str,vv))+f') ({nx[i]} {ny[j]} {nz[k]}) simpleGrading (1 1 1)')
                def face(name,order):patches[name].append(tuple(vv[n] for n in order))
                if i==0:face('inlet' if k else 'outerWalls',(0,4,7,3))
                if i==len(nx)-1:face('outlet' if k else 'outerWalls',(1,2,6,5))
                if j==0:face('outerWalls',(0,1,5,4))
                if j==len(ny)-1:face('outerWalls',(3,7,6,2))
                if k==0:
                    bottom = 'unheatedBase' if localized_heater and (i,j)!=(2,1) else 'heatedBase'
                    face(bottom,(0,3,2,1))
                if k==1:face('outerWalls',(4,5,6,7))
    bd=[]
    for name,faces in patches.items():
        typ='patch' if name in ('inlet','outlet') else 'wall'
        body='\n'.join('            ('+' '.join(map(str,f))+')' for f in faces)
        bd.append(f'    {name}\n    {{ type {typ}; faces\n        (\n{body}\n        );\n    }}')
    text=header('blockMeshDict')+'convertToMeters 0.001;\nvertices\n(\n'+'\n'.join(points)+'\n);\nblocks\n(\n'+'\n'.join(blocks)+'\n);\nedges ();\nboundary\n(\n'+'\n'.join(bd)+'\n);\nmergePatchPairs ();\n'
    xedges=np.concatenate([np.linspace(xs[i],xs[i+1],nx[i]+1)[:-1] for i in range(len(nx))]+[np.array([xs[-1]])])
    edges={'x':xedges.tolist(),'y':np.linspace(0,ys[-1],resolution+1).tolist(),'z':np.linspace(0,zs[-1],sum(nz)+1).tolist()}
    return text,edges


def quantize_height(height,c):
    h=np.asarray(height,dtype=np.float64)*c['maximum_extra_height_mm']
    return np.floor(h/c['vertical_cell_mm']+.5)*c['vertical_cell_mm']


def generate(case,c):
    pairs=(ROOT/c['pairs']).resolve()
    if not pairs.is_relative_to(ROOT):raise ValueError('Pair path outside project')
    manifest=json.loads((pairs/'manifest.json').read_text(encoding='utf-8'))
    all_shapes=np.load(pairs/'decoder_gated.npy',mmap_mode='r');idx=c['pair_index']
    if not 0<=idx<len(all_shapes):raise ValueError('Pair index out of bounds')
    h=np.array(all_shapes[idx,0],copy=True)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or not np.isfinite(h).all() or h.min()<0 or h.max()>1:raise ValueError('Invalid heightmap')
    record=next(json.loads(s) for s in (pairs/'index.jsonl').read_text(encoding='utf-8').splitlines() if json.loads(s)['pair_index']==idx)
    if hashlib.sha256(np.ascontiguousarray(all_shapes[idx]).tobytes()).hexdigest()!=record['decoded_gated_sha256']:raise ValueError('Heightmap hash mismatch')
    z=np.load(pairs/'z.npy',mmap_mode='r')[idx].copy()
    if hashlib.sha256(z.tobytes()).hexdigest()!=record['z_sha256']:raise ValueError('Latent hash mismatch')
    meta=generate_baseline(case,1,c['iterations'],False)
    text,edges=mesh_dictionary(c,h.shape[0]);write_text(case,'system/blockMeshDict',text)
    path=case/'system/fluid/fvSolution';solution=path.read_text(encoding='utf-8').replace('maxIter 100;',f'maxIter {c["pressure_max_iterations"]};')
    write_text(case,'system/fluid/fvSolution',solution)
    # Only keep two complete field snapshots; scalar convergence history is retained.
    path=case/'system/controlDict';control=path.read_text(encoding='utf-8').replace('purgeWrite 0;','purgeWrite 2;')
    write_text(case,'system/controlDict',control)
    mesh_h=quantize_height(h,c)
    if np.any((h>0)&(mesh_h==0)):raise ValueError('Vertical mesh would erase a gated occupied pixel')
    np.save(case/'decoded_heightmap.npy',h);np.save(case/'latent_z.npy',z);np.save(case/'meshed_height_mm.npy',mesh_h)
    solid_base=(len(edges['x'])-1)*h.shape[0]*round(2/c['vertical_cell_mm'])
    solid_fin=int(np.rint(mesh_h/c['vertical_cell_mm']).sum())
    total=(len(edges['x'])-1)*h.shape[0]*(len(edges['z'])-1)
    counts={'solid':solid_base+solid_fin,'fluid':total-solid_base-solid_fin,'total':total}
    cell_area=400/h.size
    v=float((h*c['maximum_extra_height_mm']).sum()*cell_area);vm=float(mesh_h.sum()*cell_area)
    meta.update(generator='edo.make_heightmap_case.v1',model={**meta['model'],'description':f'Decoder heightmap pair {idx} on a heated aluminium base in a closed air duct'})
    meta['geometry_mm']={k:meta['geometry_mm'][k] for k in ('domain_min','domain_max','base_min','base_max')}
    meta['geometry_mm'].update(footprint_origin=c['footprint_origin_mm'],footprint_size=c['footprint_size_mm'],maximum_extra_height=c['maximum_extra_height_mm'],actual_meshed_max_extra_height=float(mesh_h.max()))
    meta['mesh']={'method':'6 Cartesian blockMesh blocks; regions assigned from OpenFOAM cell centres and decoded pixel-column heights',
        'cell_edge_mm':c['vertical_cell_mm'],'cell_edges_mm':edges,'heightmap_pixel_mm':[20/h.shape[1],20/h.shape[0]],
        'vertical_cell_mm':c['vertical_cell_mm'],'expected_cells':counts,
        'height_rounding':'nearest vertical cell, half upwards; plan-view pixels not resampled',
        'max_height_quantization_error_mm':float(abs(mesh_h-h*c['maximum_extra_height_mm']).max()),
        'decoded_fin_volume_mm3':v,'meshed_fin_volume_mm3':vm,'relative_fin_volume_change':(vm-v)/v}
    meta['geometry_source']={'pairs':str(pairs),'pair_index':idx,'source_family':record['source_family'],
        'z_sha256':record['z_sha256'],'heightmap_sha256':record['decoded_gated_sha256'],'decoder_sha256':manifest['checkpoint_sha256'],
        'gate':manifest['gate'],'source':'actual decoder output after gate; not original training input','axis_mapping':'heightmap[row=y,column=x]; x is flow direction'}
    meta['limitations']=['Single decoded geometry, single mesh pipeline demonstration; no mesh independence or optimality claim',
        'Normalized geometry assigned explicit initial dimensions; vertical height quantization recorded',
        'Forced airflow baseline, not a passive-cooling or no-airflow demonstration','Steady laminar, no gravity, no radiation, first-order upwind']
    write_text(case,'metadata.json',json.dumps(meta,indent=2));return meta


def assign_regions(case):
    meta=json.loads((case/'metadata.json').read_text(encoding='utf-8'));n=meta['mesh']['expected_cells']['total']
    centres=foam_field(case/'0/C',n)*1000
    h=np.load(case/'meshed_height_mm.npy');origin=meta['geometry_mm']['footprint_origin'];size=meta['geometry_mm']['footprint_size']
    inside=(centres[:,0]>=origin[0])&(centres[:,0]<origin[0]+size[0])&(centres[:,1]>=origin[1])&(centres[:,1]<origin[1]+size[1])
    top=np.full(n,float(meta['geometry_mm']['base_max'][2]))
    ix=np.floor((centres[inside,0]-origin[0])/size[0]*h.shape[1]).astype(int)
    iy=np.floor((centres[inside,1]-origin[1])/size[1]*h.shape[0]).astype(int)
    top[inside]+=h[iy,ix]
    solid=centres[:,2]<top
    actual={'solid':int(solid.sum()),'fluid':int((~solid).sum()),'total':n}
    if actual!=meta['mesh']['expected_cells']:raise ValueError(f'Region counts disagree: {actual}')
    entries=[]
    for name,mask in (('solid',solid),('fluid',~solid)):
        ids=np.flatnonzero(mask)
        entries.append(f'{name}\n{{\n type cellZone;\n cellLabels List<label>\n{len(ids)}\n(\n'+'\n'.join(map(str,ids))+'\n);\n}')
    write_text(case,'constant/polyMesh/cellZones',header('cellZones','regIOobject','constant/polyMesh')+'2\n(\n'+'\n'.join(entries)+'\n)')
    write_text(case,'region_assignment.json',json.dumps({'counts':actual,'basis':'OpenFOAM writeCellCentres; solid cell centre below base+quantized pixel height','all_cells_assigned_exactly_once':True},indent=2))
    return actual
