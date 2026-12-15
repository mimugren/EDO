"""Author-coordinate HeatGen initial shape and analytic industrial-form baselines."""
import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.tools/matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as Polygon
from prepare_cfd_pilot import descriptors
from run_pipeline import save,utc
OUT=ROOT/'outputs/heatgen_baselines_256_20261110'

def main():
    if OUT.exists():raise FileExistsError('Do not replace frozen inputs')
    OUT.mkdir();(OUT/'heightmaps').mkdir();(OUT/'configs').mkdir()
    old=json.loads((ROOT/'outputs/doe48_1000_20261110/manifest.json').read_text())
    ref=next(r for r in old['candidates'] if r['pair_index']==9846)
    h64=np.load(ROOT/'runs'/ref['run_name']/'meshed_height_mm.npy');reference=h64.repeat(4,0).repeat(4,1)
    target=descriptors(reference)['fin_volume_mm3'];pitch=20/256
    axis=(np.arange(256)+.5)*pitch;x,y=np.meshgrid(axis,axis);xy=np.c_[x.ravel(),y.ravel()]
    cfg=json.loads((ROOT/'configs/heightmap_openfoam.json').read_text())
    for key in ('pair_index','pairs'):cfg.pop(key)
    cfg.update(iterations=1000,step_timeout_seconds=86400)
    candidates=[];maps=[]
    def add(label,h,source):
        seq=len(candidates)+1;path=OUT/'heightmaps'/f'{label}.npy';np.save(path,(h/10).astype(np.float32))
        source={**source,'source_row':seq,'extrusion_height_mm':float(h.max()),'resolution':256,
                'volume_scope':f'Target fin volume {target} mm3, matching unchanged DOE #9846; actual rasterized volume recorded.',
                'scope':source['scope']+' New evaluation under shared EDO air-CFD conditions; not reproduction of published performance.'}
        d=descriptors(h);assert abs(d['fin_volume_mm3']/target-1)<.01
        cp=OUT/'configs'/f'{label}.json';save(cp,{**cfg,'heightmap_npy':str(path.relative_to(ROOT)),'heightmap_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source':source})
        candidates.append({'sequence':seq,'pair_index':seq,'family':source['source_family'],'label':label,'run_name':f'hgb256_20261110_{label}',
                           'config':str(cp),'descriptors':d,'meshed_shape_sha256':hashlib.sha256(h.astype(float).tobytes()).hexdigest(),'source':source})
        maps.append(h)
    # Keep the author's two-fin planform similarity, including relative spacing.
    src=ROOT/'outputs/heatgen_original_coordinates_20261110/initial_coordinates.json';record=json.loads(src.read_text())
    curves=np.array(record['segments']);t=np.linspace(0,1,2001)[:,None]
    w=np.hstack(((1-t)**3,3*(1-t)**2*t,3*(1-t)*t*t,t**3))
    outlines=np.array([np.concatenate([w@s for s in fin]) for fin in curves])
    bounds=outlines.reshape(-1,2);centre=(bounds.min(0)+bounds.max(0))/2
    def heatmask(scale):
        masks=[]
        for p in outlines:
            contour=(p-centre)*scale+[10,10]
            active=np.all((xy>=contour.min(0))&(xy<=contour.max(0)),axis=1)
            flat=np.zeros(len(xy),dtype=bool);flat[active]=Polygon(contour).contains_points(xy[active]);masks.append(flat.reshape(256,256))
        assert not (masks[0]&masks[1]).any()
        return masks[0]|masks[1]
    lo,hi=10.,39.;best=None
    for _ in range(45):
        scale=(lo+hi)/2;mask=heatmask(scale);volume=mask.sum()*pitch*pitch*10
        if best is None or abs(volume-target)<best[0]:best=(abs(volume-target),scale,mask)
        if abs(volume-target)<1e-10:break
        if volume<target:lo=scale
        else:hi=scale
    _,scale,mask=best
    add('heatgen_initial',mask.astype(float)*10,{'source_family':'HeatGen author initial','source':record['source_repository'],'commit':record['commit'],
        'source_coordinate_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'scope':'Author initial coordinates, not optimized HeatGen output.',
        'conversion':'Uniform xy scaling of both fins and spacing together, translation to footprint center, 10 mm extrusion. No image tracing or independent axis distortion.',
        'xy_mm_per_source_unit':scale,'source_center':centre.tolist(),'extrusion_assigned_here':True})
    add('doe_p9846',reference,{'source_family':'DOE graded pin field','source':str(ROOT/'runs'/ref['run_name']/'meshed_height_mm.npy'),
        'original_run_name':ref['run_name'],'scope':'Unchanged DOE #9846 physical geometry on finer mesh.',
        'conversion':'Each solved 64-grid column split into 4x4 identical columns; no geometric rescaling.'})
    # Exact analytic geometries; prototypes of commercial form factors, not copies of products.
    # Equal volume via grid-aware dimensions. No thermal outcome used for parameter selection.
    options=[]
    for nx in range(166,232):
        for ny in range(6,11):
            vol=6*nx*ny*pitch*pitch*10
            options.append((abs(vol-target),abs(nx*pitch-16),nx,ny))
    _,_,nx,ny=min(options)
    plate=np.zeros((256,256));x0=(256-nx)//2
    centers=np.linspace(32,224,6).astype(int)
    for cy in centers:plate[cy-ny//2:cy-ny//2+ny,x0:x0+nx]=10
    add('straight_plate6',plate,{'source_family':'Straight plate fins','source':'Analytic rectangles; conventional extruded-fin form',
        'supporting_source':'https://www.boydcorp.com/thermal/air-cooling/heat-sinks/aluminum-extrusion-profiles.html',
        'scope':'Parameterized conventional baseline; not a named commercial product or optimized plate-fin design.',
        'n_fins':6,'length_mm':nx*pitch,'thickness_mm':ny*pitch,'height_mm':10,'center_y_mm':((centers+.5)*pitch).tolist(),'conversion':'Axis-aligned solid columns on common mesh.'})
    for label,aspect,stagger in [('round_inline',1.,False),('round_staggered',1.,True),('ellipse_staggered',2.,True)]:
        # Flow is +x: successive x-columns must shift in transverse y.
        centers=np.array([(xx,yy+(1.8 if stagger and i%2 else 0)) for i,xx in enumerate((3.5,7.5,11.5,15.5)) for yy in (3.,7.,11.,15.)])
        def pinmask(radius):
            out=np.zeros_like(x,dtype=bool)
            for cx,cy in centers:out|=((x-cx)/(aspect*radius))**2+((y-cy)/radius)**2<=1
            return out
        lo,hi=.2,1.4;best=None
        for _ in range(45):
            r=(lo+hi)/2;mask=pinmask(r);v=mask.sum()*pitch*pitch*10
            if best is None or abs(v-target)<best[0]:best=(abs(v-target),r,mask)
            if v<target:lo=r
            else:hi=r
        _,radius,mask=best
        add(label,mask.astype(float)*10,{'source_family':label,'source':'Analytic circles/ellipses and explicit center coordinates',
            'supporting_source':'https://www.qats.com/cms/wp-content/uploads/2013/09/Qpedia_Dec10_HS-Selection-Application.pdf',
            'scope':'Parameterized conventional pin-fin baseline; not a named commercial product or optimized pin array.',
            'pin_centers_mm':centers.tolist(),'semiaxes_mm':[aspect*radius,radius],'height_mm':10,'conversion':'Long ellipse axis aligned with flow; center-sampled on common mesh.'})
    manifest={'batch':OUT.name,'created_utc':utc(),'status':'frozen_pending_CFD','candidates':candidates,'n_cases':len(candidates),
        'resolution':256,'expected_cells':3334144,'iterations':1000,'maximum_concurrent_cases':2,'target_fin_volume_mm3':target,
        'comparison_scope':'Equal fin material within 1%, same 20x20 mm design envelope and 10 mm height cap, same base/channel/air/heater; CPU only. Initial screening, baseline parameters not yet thermally optimized.',
        'commercial_candidate':{'part':'ATS-50190B-C1-R0','source':'https://www.qats.com/DataSheet/ATS-50190B-C1-R0','status':'Reference only; exact fin CAD not obtained. Flared fins may require non-heightmap geometry. Catalog thermal resistance not directly comparable.'}}
    save(OUT/'manifest.json',manifest)
    fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained');cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#eeeeee')
    for ax,row,h in zip(axes.flat,candidates,maps):
        im=ax.imshow(np.ma.masked_equal(h,0),origin='lower',extent=(10,30,0,20),vmin=0,vmax=10,cmap=cmap,interpolation='nearest')
        ax.set(title=f"{row['label']}\nV={row['descriptors']['fin_volume_mm3']:.2f} mm3",xlabel='x [mm]',ylabel='y [mm]')
    fig.colorbar(im,ax=axes,label='Fin height above base [mm]',shrink=.8)
    fig.suptitle('Common 256 grid / flow +x / equal fin volume / max height 10 mm\nHeatGen INITIAL coordinates, unchanged DOE reference, conventional analytic baselines')
    fig.savefig(OUT/'baseline_geometries.png',dpi=150);plt.close(fig)
    print(json.dumps({'target_volume_mm3':target,'cases':[{k:r[k] for k in ('label','descriptors')} for r in candidates]},indent=2))

if __name__=='__main__':main()
