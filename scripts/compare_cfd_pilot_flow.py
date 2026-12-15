"""Compare two completed, similar-volume shapes using actual saved CFD fields."""
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.tools/matplotlib'))
import numpy as np
from summarize_basic_case import foam_field
import matplotlib.pyplot as plt


def main():
    out=ROOT/'outputs/cfd10_1000_20261109'
    manifest=json.loads((out/'manifest.json').read_text())
    rows=[r for r in manifest['candidates'] if r['pair_index'] in (2699,10495)]
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(10,5.6),layout='constrained');results=[]
    for ax,row in zip(axes,rows):
        case=ROOT/'runs'/row['run_name'];meta=json.loads((case/'metadata.json').read_text())
        s=json.loads((ROOT/'outputs'/row['run_name']/'summary.json').read_text(encoding='utf-8'))
        n=meta['mesh']['expected_cells']['fluid'];c=foam_field(case/'1000/fluid/C',n)*1000;u=foam_field(case/'1000/fluid/U',n)
        keep=(c[:,0]>=10)&(c[:,0]<30)&(c[:,1]>=0)&(c[:,1]<20)&np.isclose(c[:,2],4.25,atol=1e-6)
        speed=np.linalg.norm(u[keep],axis=1);coords=c[keep];plane=np.full((64,64),np.nan)
        ix=np.floor((coords[:,0]-10)/.3125).astype(int);iy=np.floor(coords[:,1]/.3125).astype(int);plane[iy,ix]=speed
        cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#b9c2c9')
        im=ax.imshow(plane,origin='lower',extent=(10,30,0,20),cmap=cmap,vmin=0,vmax=1.5,interpolation='nearest')
        ax.set(title=f"#{row['pair_index']} {row['family']}\n핀 부피 {row['descriptors']['fin_volume_mm3']:.1f} mm³ / 최고 {s['base_max_C']:.2f}°C",xlabel='x [mm]',ylabel='y [mm]')
        results.append({'pair_index':row['pair_index'],'family':row['family'],**row['descriptors'],
            'base_max_C':s['base_max_C'],'pressure_drop_Pa':s['pressure_drop_Pa'],
            'plane_z_mm':4.25,'fluid_cells_in_plane':int(keep.sum()),'mean_fluid_speed_m_s':float(speed.mean()),
            'mean_fluid_Ux_m_s':float(u[keep,0].mean()),'fraction_fluid_cells_speed_below_0_1_m_s':float((speed<.1).mean())})
    fig.colorbar(im,ax=axes.tolist(),label='실제 계산 유속 크기 [m/s]',shrink=.8)
    fig.suptitle('비슷한 핀 부피의 두 형상 · z=4.25 mm · 회색은 고체 · 유동 →')
    fig.savefig(out/'similar_volume_flow_comparison.png',dpi=150,bbox_inches='tight');plt.close(fig)
    (out/'similar_volume_flow_comparison.json').write_text(json.dumps({'scope':'Descriptive slice of saved CFD fields; not an isolated causal or mesh-independence test. Other geometry properties differ.','results':results},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
