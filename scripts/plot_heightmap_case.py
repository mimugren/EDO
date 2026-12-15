"""Visualize actual decoded-heightmap OpenFOAM fields on their Cartesian mesh."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(case,out,meta,summary,hist,latest,foam_field,cuboid):
    edges={k:np.asarray(v) for k,v in meta['mesh']['cell_edges_mm'].items()}
    grid_shape=tuple(len(edges[k])-1 for k in ('x','y','z'))
    temperature=np.full(grid_shape,np.nan);velocity=np.full((*grid_shape,3),np.nan)
    def indices(c):return tuple(np.searchsorted(edges[k],c[:,i],side='right')-1 for i,k in enumerate(('x','y','z')))
    for region in ('fluid','solid'):
        n=meta['mesh']['expected_cells'][region]
        coords=foam_field(case/latest/region/'C',n)*1000;ij=indices(coords)
        temperature[ij]=foam_field(case/latest/region/'T',n)-273.15
        if region=='fluid':velocity[ij]=foam_field(case/latest/region/'U',n)
        else:solid_coords=coords
    if not np.isfinite(temperature).all():raise ValueError('Incomplete Cartesian temperature grid')
    h=np.load(case/'meshed_height_mm.npy');source=np.load(case/'decoded_heightmap.npy')
    origin=meta['geometry_mm']['footprint_origin'];base=meta['geometry_mm']['base_max'][2]
    pitch=np.array(meta['mesh']['heightmap_pixel_mm']);row,col=np.nonzero(h>0)
    # Rebuild actual columns from the solved solid-region cell centres.
    active=solid_coords[:,2]>base
    cc=solid_coords[active]
    ix=np.floor((cc[:,0]-origin[0])/pitch[0]).astype(int)
    iy=np.floor((cc[:,1]-origin[1])/pitch[1]).astype(int)
    if not ((ix>=0)&(ix<h.shape[1])&(iy>=0)&(iy<h.shape[0])).all():raise ValueError('Solved fin cells outside design footprint')
    actual_height=np.bincount(iy*h.shape[1]+ix,minlength=h.size).reshape(h.shape)*meta['mesh']['vertical_cell_mm']
    if not np.array_equal(actual_height,h):raise ValueError('Solved solid-region columns differ from saved heightmap geometry')
    import json
    (out/'geometry_validation.json').write_text(json.dumps({'actual_solved_solid_columns_match_saved_heightmap':True,'max_column_height_difference_mm':float(abs(actual_height-h).max()),'above_base_solid_cells':len(cc)},indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':9})
    fig=plt.figure(figsize=(13,8.6),layout='constrained')
    fig.suptitle(f'OpenFOAM 실제 계산 · {meta["geometry_source"]["source_family"]} #{meta["geometry_source"]["pair_index"]}',fontsize=16)
    # All columns are above the plate; explicit collection ordering prevents
    # mplot3d's average-depth sorting from drawing the plate over the fins.
    ax=fig.add_subplot(2,2,1,projection='3d',computed_zorder=False);cuboid(ax,[0,0,0],[60,20,base],'#b6cbd8')
    ax.collections[-1].set_zorder(1)
    bars=ax.bar3d(origin[0]+col*pitch[0],origin[1]+row*pitch[1],np.full(len(row),base),pitch[0],pitch[1],h[row,col],color='#4b9dba',shade=True,linewidth=0)
    bars.set_zorder(2)
    ax.set(xlim=(0,60),ylim=(0,20),zlim=(0,12),xlabel='x [mm]',ylabel='y [mm]',zlabel='z [mm]',title='실제 격자에 반영된 높이 형상')
    ax.set_box_aspect((60,20,12));ax.view_init(27,-64)
    yc=(edges['y'][:-1]+edges['y'][1:])/2;yi=int(np.argmin(abs(yc-10)))
    ax=fig.add_subplot(2,2,2)
    im=ax.pcolormesh(edges['x'],edges['z'],temperature[:,yi,:].T,cmap='inferno',vmin=25,vmax=summary['base_max_C'],shading='flat')
    ax.set(xlabel='x [mm]',ylabel='z [mm]',title=f'계산 온도 · y={yc[yi]:.3f} mm',aspect='equal');fig.colorbar(im,ax=ax,label='온도 [°C]',shrink=.7)
    zc=(edges['z'][:-1]+edges['z'][1:])/2;zi=int(np.argmin(abs(zc-(base+2.5))))
    ax=fig.add_subplot(2,2,3);plane=velocity[:,:,zi];speed=np.linalg.norm(plane,axis=-1)
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#b9c2c9')
    im=ax.pcolormesh(edges['x'],edges['y'],speed.T,cmap=cmap,shading='flat')
    xc=(edges['x'][:-1]+edges['x'][1:])/2;xx,yy=np.meshgrid(xc[::5],yc[::5])
    ax.quiver(xx,yy,plane[::5,::5,0].T,plane[::5,::5,1].T,color='white',scale=25,width=.002)
    ax.set(xlabel='x [mm]',ylabel='y [mm]',title=f'계산 유속 · z={zc[zi]:.2f} mm (회색: 고체)',aspect='equal');fig.colorbar(im,ax=ax,label='속도 [m/s]',shrink=.7)
    ax=fig.add_subplot(2,2,4);ax.plot(hist[:,0],hist[:,1]-273.15,color='#b9502c');ax.set(xlabel='정상상태 반복',ylabel='바닥 평균온도 [°C]',title='실제 수렴 기록');ax.grid(alpha=.2)
    other=ax.twinx();other.plot(hist[:,0],hist[:,3],color='#2863a0');other.set_ylabel('압력손실 [Pa]')
    fig.savefig(out/'heightmap_cfd_results.png',dpi=140);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
    target=source*meta['geometry_mm']['maximum_extra_height'];difference=h-target
    input_label='문헌 수치 형상에 부여한 높이' if meta.get('generator')=='edo.external_numerical_heightmap.v1' else '디코더 높이 × 10 mm'
    for ax,a,title in zip(axs,(target,h,difference),(input_label,'OpenFOAM 격자 높이','높이 격자화 오차')):
        im=ax.imshow(a,origin='lower',extent=(10,30,0,20),vmin=-.25 if a is difference else 0,vmax=.25 if a is difference else 10,cmap='coolwarm' if a is difference else 'viridis',interpolation='nearest')
        ax.set(title=title,xlabel='x [mm]',ylabel='y [mm]');fig.colorbar(im,ax=ax,label='mm',shrink=.7)
    fig.savefig(out/'geometry_conversion.png',dpi=140);plt.close(fig)
