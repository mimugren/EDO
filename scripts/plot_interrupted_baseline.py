from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summarize_basic_case import foam_field

root=Path(__file__).resolve().parents[1]
out=root/'outputs/heatgen_baselines_256_20261110/interim_600'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10})
fig,axs=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for row,(name,title) in enumerate([('heatgen_initial','HeatGen 초기 형상'),('doe_p9846','우리 DOE #9846')]):
 case=root/'runs'/f'hgb256_20261110_{name}'
 meta=json.loads((case/'metadata.json').read_text(encoding='utf-8'))
 edges={k:np.array(v) for k,v in meta['mesh']['cell_edges_mm'].items()};dims=tuple(len(edges[k])-1 for k in ('x','y','z'))
 yc=(edges['y'][:-1]+edges['y'][1:])/2; yi=int(np.argmin(abs(yc-10)))
 zc=(edges['z'][:-1]+edges['z'][1:])/2; zi=int(np.argmin(abs(zc-(meta['geometry_mm']['base_max'][2]+2.5))))
 t=np.full((dims[0],dims[2]),np.nan);speed=np.full((dims[0],dims[1]),np.nan)
 for region in ('fluid','solid'):
  n=meta['mesh']['expected_cells'][region];c=foam_field(case/'0'/region/'C',n)*1000
  idx=[np.searchsorted(edges[k],c[:,i],side='right')-1 for i,k in enumerate(('x','y','z'))]
  mask=idx[1]==yi;values=foam_field(case/'600'/region/'T',n);t[idx[0][mask],idx[2][mask]]=values[mask]-273.15
  if region=='fluid':
   mask=idx[2]==zi;u=foam_field(case/'600'/region/'U',n);speed[idx[0][mask],idx[1][mask]]=np.linalg.norm(u[mask],axis=1)
 h=np.load(case/'meshed_height_mm.npy');im=axs[row,0].imshow(h,origin='lower',extent=(10,30,0,20),vmin=0,vmax=10,cmap='viridis');axs[row,0].set(title=title+' | 핀 높이 [mm]',xlabel='x [mm]',ylabel='y [mm]');fig.colorbar(im,ax=axs[row,0],shrink=.8)
 im=axs[row,1].pcolormesh(edges['x'],edges['z'],t.T,vmin=25,vmax=55,cmap='inferno',shading='flat');axs[row,1].set(title=f'온도 단면 y={yc[yi]:.2f} mm [°C]',xlabel='x [mm]',ylabel='z [mm]',aspect='equal');fig.colorbar(im,ax=axs[row,1],shrink=.8)
 cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#c9c9c9');im=axs[row,2].pcolormesh(edges['x'],edges['y'],speed.T,vmin=0,vmax=3,cmap=cmap,shading='flat');axs[row,2].set(title=f'유속 단면 z={zc[zi]:.2f} mm [m/s]',xlabel='x [mm]',ylabel='y [mm]',aspect='equal');fig.colorbar(im,ax=axs[row,2],shrink=.8)
fig.suptitle('OpenFOAM 중간 결과 | 600 / 1,000회 · 아직 수렴 확인 전',fontsize=17,weight='bold')
fig.savefig(out/'comparison_600.png',dpi=160);print(out/'comparison_600.png')
