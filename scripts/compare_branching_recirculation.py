"""Inspect saved iteration-1000 velocity fields; no solver settings changed."""
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.tools/matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from summarize_basic_case import foam_field

OUT=ROOT/'outputs/doe48_1000_20261110/stability_shape_comparison'

def main():
    m=json.loads((OUT.parent/'manifest.json').read_text())
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axs=plt.subplots(2,2,figsize=(12,9.5),layout='constrained')
    results=[]
    for col,pair in enumerate((5962,4296)):
        row=next(r for r in m['candidates'] if r['pair_index']==pair)
        case=ROOT/'runs'/row['run_name'];out=ROOT/'outputs'/row['run_name']
        meta=json.loads((case/'metadata.json').read_text());summary=json.loads((out/'summary.json').read_text())
        n=meta['mesh']['expected_cells']['fluid']
        coords=foam_field(case/'1000/fluid/C',n)*1000;u=foam_field(case/'1000/fluid/U',n)
        edges={k:np.asarray(v) for k,v in meta['mesh']['cell_edges_mm'].items()}
        centres={k:(v[:-1]+v[1:])/2 for k,v in edges.items()}
        base=meta['geometry_mm']['base_max'][2]
        zi=int(np.argmin(abs(centres['z']-(base+2.5))));z=centres['z'][zi]
        sel=np.isclose(coords[:,2],z)
        plane=np.full((len(centres['y']),len(centres['x']),3),np.nan)
        ix=np.searchsorted(edges['x'],coords[sel,0],side='right')-1
        iy=np.searchsorted(edges['y'],coords[sel,1],side='right')-1
        plane[iy,ix]=u[sel]
        crop=(centres['x']>10)&(centres['x']<30)
        xc=centres['x'][crop];yc=centres['y'];p=plane[:,crop]
        valid=np.isfinite(p[:,:,0]);reverse=p[:,:,0]<-.01
        near=(coords[:,0]>10)&(coords[:,0]<30)&(coords[:,2]>base)&(coords[:,2]<base+10)
        rec={'pair':pair,'slice_z_mm':float(z),'height_above_base_mm':float(z-base),'slice_reverse_threshold_m_s':-.01,
             'slice_reverse_fluid_fraction':float(reverse.sum()/valid.sum()),'slice_min_Ux_m_s':float(np.nanmin(p[:,:,0])),
             'fin_envelope_reverse_fluid_cell_fraction':float(np.mean(u[near,0]<-.01)),
             'scope':'Saved steady iteration 1000. Projected in-plane streamlines, not 3D trajectories or time-resolved vortex shedding.'}
        results.append(rec)
        ax=axs[0,col];cmap=plt.get_cmap('RdBu').copy();cmap.set_bad('#666666')
        im=ax.pcolormesh(xc,yc,np.ma.masked_invalid(p[:,:,0]),cmap=cmap,norm=TwoSlopeNorm(vmin=-.4,vcenter=0,vmax=1.6),shading='nearest')
        ax.streamplot(xc,yc,np.ma.masked_invalid(p[:,:,0]),np.ma.masked_invalid(p[:,:,1]),color='#222222',density=1.65,linewidth=.6,arrowsize=.8)
        ax.set(title=f"#{pair} — {'안정화 기준 미달' if col==0 else '안정화 기준 통과'}\nUx < -0.01 m/s: 단면 유체 셀의 {100*rec['slice_reverse_fluid_fraction']:.1f}%",xlabel='x [mm]',ylabel='y [mm]',aspect='equal')
        hist=np.loadtxt(out/'convergence.csv',delimiter=',',skiprows=1);tail=hist[hist[:,0]>=600]
        ax=axs[1,col];ax.plot(tail[:,0],tail[:,1]-hist[-1,1],color='#bf4935',label='바닥 평균온도')
        ax.set(xlabel='정상상태 반복 (시간 아님)',ylabel='최종값 대비 온도차 [K]',ylim=(-.13,.13));ax.grid(alpha=.2)
        other=ax.twinx();other.plot(tail[:,0],tail[:,3]-hist[-1,3],color='#2566a0');other.set(ylabel='최종값 대비 압력차 차이 [Pa]',ylim=(-.015,.015))
        ax.yaxis.label.set_color('#bf4935');other.yaxis.label.set_color('#2566a0')
    fig.colorbar(im,ax=axs[0,:],label='주 흐름 방향 속도 Ux [m/s] — 빨강: 역류 / 회색: 고체',shrink=.8)
    fig.suptitle(f'실제 저장 속도장 · 반복 1000 · 바닥 위 {z-base:g} mm 단면\n공기: 왼쪽 → 오른쪽  |  선: 단면 내 속도 투영 유선',fontsize=14)
    fig.savefig(OUT/'branching_velocity_comparison.png',dpi=160);plt.close(fig)
    (OUT/'branching_velocity_comparison.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
