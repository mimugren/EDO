"""Compare actual CFD column geometries, grouped by observed stability checks."""
import hashlib
import json
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.tools/matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from prepare_cfd_pilot import descriptors

OUT=ROOT/'outputs/doe48_1000_20261110/stability_shape_comparison'
FAMILIES={'branching_ribs':'분기형 리브','radial_fins':'방사형 핀'}

def main():
    OUT.mkdir(exist_ok=True)
    font=Path('C:/Windows/Fonts/malgun.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    m=json.loads((OUT.parent/'manifest.json').read_text())
    sources={r['index']:r for r in map(json.loads,(ROOT/'data/heightmaps_structured_20261109/samples.jsonl').read_text().splitlines())}
    pairs={r['pair_index']:r for r in map(json.loads,(ROOT/'outputs/heightmap_structured_20261109/pairs/index.jsonl').read_text().splitlines())}
    result=[]
    for family,label in FAMILIES.items():
        entries=[]
        for row in m['candidates']:
            if row['family']!=family:continue
            case=ROOT/'runs'/row['run_name'];out=ROOT/'outputs'/row['run_name']
            h=np.load(case/'meshed_height_mm.npy')
            assert hashlib.sha256(h.astype(np.float64).tobytes()).hexdigest()==row['meshed_shape_sha256']
            validation=json.loads((out/'geometry_validation.json').read_text())
            assert validation['actual_solved_solid_columns_match_saved_heightmap']
            s=json.loads((out/'summary.json').read_text())
            fail=[k for k,v in s['checks'].items() if not v]
            hist=np.loadtxt(out/'convergence.csv',delimiter=',',skiprows=1)
            tail=hist[hist[:,0]>=hist[-1,0]-200]
            pair=pairs[row['pair_index']];original=sources[pair['source_index']]
            assert original['seed']==pair['source_seed']
            e={'pair':row['pair_index'],'family':family,'failed_checks':fail,'status':'기준 미달' if fail else '통과',
               'source_parameters':original['parameters'],'source_parameter_scope':'Original procedural shape parameters; CFD uses the AE reconstruction shown here.',
               'descriptors':descriptors(h),'last_200_iterations':s['last_200_iterations'],
               'Tmax_span_K':float(np.ptp(tail[:,2])),'Tmean_net_change_K':float(tail[-1,1]-tail[0,1]),
               'Tmax_C':s['base_max_C'],'dp_Pa':s['pressure_drop_Pa'],'height':h}
            entries.append(e)
        entries.sort(key=lambda e:(not bool(e['failed_checks']),e['pair']))
        fig,axs=plt.subplots(2,4,figsize=(14,8.5),layout='constrained')
        cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#f1f4f7')
        for ax,e in zip(axs.flat,entries):
            h=e['height'];d=e['descriptors'];span=e['last_200_iterations']
            color='#bb2d33' if e['failed_checks'] else '#23764d'
            im=ax.imshow(np.ma.masked_equal(h,0),origin='lower',extent=(10,30,0,20),vmin=0,vmax=10,cmap=cmap,interpolation='nearest')
            p=e['source_parameters'];branch=f"원본 가지 {p['count']}개" if family=='radial_fins' else f"원본 가지 {p['branch_pairs']}쌍"
            ax.set_title(f"#{e['pair']}  {e['status']} · {branch}\n부피 {d['fin_volume_mm3']:.0f} mm³ · 높이 ≤{d['max_extra_height_mm']:g} mm",fontsize=10,color=color)
            ax.set_xticks([10,20,30]);ax.set_yticks([0,10,20]);ax.tick_params(labelsize=8)
            ax.set_xlabel(f"ΔT평균 {span['base_mean_span_K']:.3g}°C\nΔ압력차 {span['pressure_drop_span_Pa']:.3g} Pa",fontsize=10)
            for spine in ax.spines.values():spine.set_edgecolor(color);spine.set_linewidth(2.3)
        fig.suptitle(f'{label}: 실제 CFD 형상 8개 — 위에서 본 모습\n공기 흐름: 왼쪽 → 오른쪽  |  회색: 핀 없음(바닥판은 존재)  |  축: mm',fontsize=15)
        cb=fig.colorbar(im,ax=axs,shrink=.8,pad=.02);cb.set_label('바닥판 위 핀 높이 (mm)')
        fig.savefig(OUT/f'{family}.png',dpi=160);plt.close(fig)
        for e in entries:
            if e['failed_checks']:
                comparisons=[]
                for p in entries:
                    if p['failed_checks']:continue
                    a=e['height']>0;b=p['height']>0
                    comparisons.append({'pair':p['pair'],'mask_iou':float((a&b).sum()/(a|b).sum()),'height_RMSE_mm':float(np.sqrt(np.mean((e['height']-p['height'])**2)))})
                e['passing_shape_comparisons']=sorted(comparisons,key=lambda c:c['height_RMSE_mm'])
            e.pop('height');result.append(e)
    (OUT/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Saved {len(result)} verified geometries to {OUT}')

if __name__=='__main__':main()
