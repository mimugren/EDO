"""Validate and plot saved OpenFOAM output; contains no physical solver."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]

def history(case, region, name):
    files = sorted((case/'postProcessing'/region/name).glob('*/surfaceFieldValue.dat'),
                   key=lambda p: float(p.parent.name))
    if not files:
        raise FileNotFoundError(name)
    rows = {}
    for path in files:
        data = np.loadtxt(path, comments='#', ndmin=2)
        for row in data:
            rows[float(row[0])] = row
    return np.array([rows[t] for t in sorted(rows)])

def measured_patch_area(case, name):
    paths = (case/'postProcessing'/'solid'/name).glob('*/surfaceFieldValue.dat')
    areas = []
    for path in paths:
        match = re.search(r'^# Area\s*:\s*(\S+)', path.read_text(encoding='utf-8'), re.M)
        if not match:
            raise ValueError(f'Missing area in {path}')
        areas.append(float(match[1]))
    if not areas or any(area != areas[0] for area in areas):
        raise ValueError(f'Patch area is missing or inconsistent for {name}')
    return areas[0]

def foam_field(path, count=None):
    text = path.read_text(encoding='utf-8')
    found = re.search(r'internalField\s+nonuniform\s+List<(scalar|vector)>\s+(\d+)\s*\((.*?)\)\s*;', text, re.S)
    if found:
        kind, n, values = found.groups()
        array = np.fromstring(values.replace('(', ' ').replace(')', ' '), sep=' ')
        if kind == 'vector':
            array = array.reshape(-1, 3)
        if len(array) != int(n) or (count is not None and len(array) != count):
            raise ValueError(f'Wrong field length: {path}')
        return array
    found = re.search(r'internalField\s+uniform\s+([^;]+);', text)
    if found and count is not None:
        values = np.fromstring(found[1].replace('(', ' ').replace(')', ' '), sep=' ')
        return np.full(count, values[0]) if len(values) == 1 else np.tile(values, (count, 1))
    raise ValueError(f'Unsupported field: {path}')

def cuboid(ax, low, high, color):
    x0,y0,z0 = low; x1,y1,z1 = high
    p = np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                  [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]])
    indices = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
    ax.add_collection3d(Poly3DCollection([p[i] for i in indices], facecolors=color,
                                       edgecolors='#48627c', linewidths=.6, alpha=.96))

def plot(case, out, meta, summary, hist, latest):
    if 'geometry_source' in meta:
        from plot_heightmap_case import plot as plot_heightmap
        return plot_heightmap(case,out,meta,summary,hist,latest,foam_field,cuboid)
    plt.rcParams.update({'font.family':'Malgun Gothic', 'axes.unicode_minus':False,
                         'font.size':10, 'figure.facecolor':'white'})
    cells = meta['mesh']['expected_cells']
    fluid_c = foam_field(case/latest/'fluid'/'C', cells['fluid']) * 1000
    solid_c = foam_field(case/latest/'solid'/'C', cells['solid']) * 1000
    fluid_t = foam_field(case/latest/'fluid'/'T', cells['fluid']) - 273.15
    solid_t = foam_field(case/latest/'solid'/'T', cells['solid']) - 273.15
    fluid_u = foam_field(case/latest/'fluid'/'U', cells['fluid'])
    step = meta['mesh']['cell_edge_mm']
    nx,ny,nz = (round(v/step) for v in (60,20,22))
    tf = np.full((nx,ny,nz), np.nan)
    uf = np.full((nx,ny,nz,3), np.nan)
    for coords, values in ((fluid_c,fluid_t),(solid_c,solid_t)):
        ijk = np.floor(coords/step + 1e-6).astype(int)
        tf[ijk[:,0],ijk[:,1],ijk[:,2]] = values
    ijk = np.floor(fluid_c/step + 1e-6).astype(int)
    uf[ijk[:,0],ijk[:,1],ijk[:,2]] = fluid_u
    if not np.isfinite(tf).all():
        raise ValueError('Incomplete temperature grid')
    fig = plt.figure(figsize=(13,8.8), layout='constrained')
    fig.get_layout_engine().set(rect=(0,.05,1,.95))
    fig.suptitle('OpenFOAM 실제 계산 · 기본 직선 핀 1개', fontsize=20, weight='bold')
    ax = fig.add_subplot(2,2,1, projection='3d')
    geo = meta['geometry_mm']
    cuboid(ax,geo['base_min'],geo['base_max'],'#c4ddf0')
    cuboid(ax,geo['fin_min'],geo['fin_max'],'#76add4')
    ax.quiver(-4,10,7,10,0,0,color='#245e91',arrow_length_ratio=.25,linewidth=2)
    ax.set(xlim=(-5,63),ylim=(0,20),zlim=(0,15),xlabel='흐름 방향 x [mm]',
           ylabel='폭 y [mm]',zlabel='높이 z [mm]', title='입력 형상: 바닥판 60×20×2 mm / 핀 20×2×10 mm')
    ax.set_box_aspect((60,20,15)); ax.view_init(elev=25,azim=-60)
    y_idx = round(9.5/step-.5)
    ax = fig.add_subplot(2,2,2)
    im = ax.pcolormesh(np.arange(nx+1)*step,np.arange(nz+1)*step,tf[:,y_idx,:].T,
                       cmap='inferno',vmin=meta['model']['boundary_conditions']['inlet_temperature_K']-273.15,vmax=summary['base_max_C'],shading='flat')
    for x,z,w,h in ((0,0,60,2),(10,2,20,10)):
        ax.add_patch(Rectangle((x,z),w,h,fill=False,edgecolor='#7edbff',lw=1))
    ax.set(title=f'계산 온도 · y={(y_idx+.5)*step:g} mm 단면',xlabel='x [mm]',ylabel='z [mm]',aspect='equal')
    fig.colorbar(im,ax=ax,label='온도 [°C]',shrink=.8)
    z_idx = round(7.5/step-.5)
    plane = uf[:,:,z_idx,:]
    speed = np.linalg.norm(plane,axis=-1)
    ax = fig.add_subplot(2,2,3)
    im=ax.pcolormesh(np.arange(nx+1)*step,np.arange(ny+1)*step,speed.T,cmap='viridis',shading='flat')
    ax.add_patch(Rectangle((10,9),20,2,facecolor='#c5ced4',edgecolor='#283d4f'))
    xc=(np.arange(nx)+.5)*step; yc=(np.arange(ny)+.5)*step
    stride=max(1,round(3/step)); X,Y=np.meshgrid(xc[::stride],yc[::stride])
    ax.quiver(X,Y,plane[::stride,::stride,0].T,plane[::stride,::stride,1].T,color='white',scale=20,width=.003)
    ax.set(title=f'계산 유속 · z={(z_idx+.5)*step:g} mm 단면',xlabel='x [mm]',ylabel='y [mm]',aspect='equal')
    fig.colorbar(im,ax=ax,label='속도 [m/s]',shrink=.8)
    ax=fig.add_subplot(2,2,4)
    ax.plot(hist[:,0],hist[:,1]-273.15,color='#d05b32',label='바닥 평균온도')
    ax.set(xlabel='정상상태 반복 횟수 (물리적 시간 아님)',ylabel='바닥 평균온도 [°C]',title='실제 계산의 수렴 기록')
    ax.tick_params(axis='y',labelcolor='#d05b32'); ax.grid(alpha=.15)
    ax2=ax.twinx(); ax2.plot(hist[:,0],hist[:,3],color='#3176b1',label='압력손실')
    ax2.set_ylabel('입출구 압력손실 [Pa]',color='#3176b1')
    fig.text(.5,.014,f"1.2 W 가열 · 입구 25°C / 1 m/s · {cells['total']:,}셀 · 정상 층류 · 단일 격자 동작 확인",ha='center',fontsize=10)
    fig.savefig(out/'basic_fin_results.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

def pressure_diagnostics(text, solution):
    block = re.search(r'\bp_rgh\s*\{([^{}]+)\}', solution)
    if not block:
        raise ValueError('Cannot read p_rgh settings from fvSolution')
    def value(key):
        match = re.search(r'\b' + key + r'\s+([\deE.+-]+)\s*;', block[1])
        if not match:
            raise ValueError(f'Missing pressure solver setting: {key}')
        return float(match[1])
    absolute, relative, cap = value('tolerance'), value('relTol'), int(value('maxIter'))
    solves = re.findall(r'Solving for p_rgh, Initial residual = ([\deE.+-]+), Final residual = ([\deE.+-]+), No Iterations (\d+)', text)
    if not solves:
        raise ValueError('No pressure residuals in solver log')
    initial, final, iterations = float(solves[-1][0]), float(solves[-1][1]), int(solves[-1][2])
    def met(a, b):
        return b <= absolute or (relative > 0 and b <= relative*a)
    return {
        'solver': re.search(r'\bsolver\s+(\w+)\s*;', block[1])[1] if re.search(r'\bsolver\s+(\w+)\s*;', block[1]) else 'unspecified',
        'last_initial_residual': initial, 'last_final_residual': final,
        'configured_absolute_tolerance': absolute, 'configured_relative_tolerance': relative,
        'configured_max_iterations': cap, 'last_inner_iterations': iterations,
        'last_target_met': met(initial, final), 'last_absolute_target_met': final <= absolute,
        'last_hit_iteration_cap': iterations >= cap,
        'solves_missing_target': sum(not met(float(a), float(b)) for a,b,_ in solves),
        'solves_total': len(solves),
        'all_targets_met': all(met(float(a), float(b)) for a,b,_ in solves),
        'max_observed_inner_iterations': max(int(n) for _,_,n in solves),
        'solves_hitting_iteration_cap': sum(int(n) >= cap for _,_,n in solves),
        'last_200_solves_max_final_residual': max(float(b) for _,b,_ in solves[-200:]),
        'scope': 'Inner pressure linear solves; does not establish overall nonlinear convergence.',
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--solver-log',default='solver.log')
    parser.add_argument('--require-pressure-target', action='store_true')
    parser.add_argument('--no-plots', action='store_true')
    args=parser.parse_args(); case=args.case.resolve(); out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((case/'metadata.json').read_text(encoding='utf-8'))
    data={n:history(case,r,n) for r,n in [('solid','baseAverage'),('solid','baseMaximum'),
           ('fluid','inletAverage'),('fluid','outletAverage'),('fluid','inletMassFlow'),
           ('fluid','outletMassFlow'),('fluid','inletEnthalpyFlow'),('fluid','outletEnthalpyFlow'),
           ('fluid','inletMassWeighted'),('fluid','outletMassWeighted')]}
    bc=meta['model']['boundary_conditions']
    localized=bc.get('heating_mode') == 'localized'
    if localized:
        for name in ('unheatedBaseAverage', 'unheatedBaseMaximum'):
            data[name]=history(case,'solid',name)
    times=data['baseAverage'][:,0]
    if not all(np.array_equal(a[:,0],times) for a in data.values()):
        raise ValueError('Function-object histories have different iteration keys')
    heater_mean=data['baseAverage'][:,1]; heater_max=data['baseMaximum'][:,1]
    base=heater_mean; maximum=heater_max
    if localized:
        hot_area=measured_patch_area(case,'baseAverage')
        cold_area=measured_patch_area(case,'unheatedBaseAverage')
        base_area=hot_area+cold_area
        if (not np.isclose(hot_area,bc['heated_area_m2'],rtol=1e-8,atol=0)
                or not np.isclose(base_area,bc['base_area_m2'],rtol=1e-8,atol=0)):
            raise ValueError(f'Incorrect heater or base area: {hot_area}, {base_area} m²')
        base=(hot_area*heater_mean+cold_area*data['unheatedBaseAverage'][:,1])/base_area
        maximum=np.maximum(heater_max,data['unheatedBaseMaximum'][:,1])
    dp=data['inletAverage'][:,1]-data['outletAverage'][:,1]
    mi=data['inletMassFlow'][:,1]; mo=data['outletMassFlow'][:,1]
    power=data['inletEnthalpyFlow'][:,1]+data['outletEnthalpyFlow'][:,1]
    hist=np.column_stack((times,base,maximum,dp,mi,mo,power))
    history_header='iteration,base_mean_K,base_max_K,pressure_drop_Pa,inlet_mass_kg_s,outlet_mass_kg_s,net_advective_enthalpy_W'
    if localized:
        hist=np.column_stack((hist,heater_mean,heater_max))
        history_header+=',heater_mean_K,heater_max_K'
    np.savetxt(out/'convergence.csv',hist,delimiter=',',header=history_header,comments='')
    expected=bc['input_power_W']
    tail=times>=times[-1]-200
    log=case/'logs'/args.solver_log
    text=log.read_text(encoding='utf-8')
    execution=json.loads(log.with_suffix(log.suffix+'.json').read_text(encoding='utf-8'))
    latest=max((p.name for p in case.iterdir() if p.is_dir() and re.fullmatch(r'\d+(?:\.\d+)?',p.name)),key=float)
    summary={
        'case':str(case),'latest_iteration':float(latest),'solver':meta['solver'],
        'base_mean_K':float(base[-1]),'base_mean_C':float(base[-1]-273.15),
        'base_max_K':float(maximum[-1]),'base_max_C':float(maximum[-1]-273.15),
        'pressure_drop_Pa':float(dp[-1]),'inlet_mass_flow_kg_s':float(mi[-1]),
        'outlet_mass_flow_kg_s':float(mo[-1]),
        'relative_mass_imbalance':float(abs(mi[-1]+mo[-1])/abs(mi[-1])),
        'outlet_mass_weighted_temperature_K':float(data['outletMassWeighted'][-1,1]),
        'heat_input_W':expected,'net_advective_enthalpy_W':float(power[-1]),
        'heating_metrics':{
            'mode':'localized' if localized else 'uniform',
            'heated_area_mm2':float((hot_area if localized else bc['heated_area_m2'])*1e6),
            'heater_mean_C':float(heater_mean[-1]-273.15),
            'heater_max_C':float(heater_max[-1]-273.15),
            'heater_max_to_inlet_K_W':float((heater_max[-1]-bc['inlet_temperature_K'])/expected),
        },
        'relative_advective_energy_difference':float(abs(expected-power[-1])/expected),
        'energy_check_scope':'Advective sensible-enthalpy outflow minus inflow, compared with prescribed wall heat. Does not include port diffusive heat or kinetic energy.',
        'last_200_iterations':{'base_mean_span_K':float(np.ptp(base[tail])),
                               'pressure_drop_span_Pa':float(np.ptp(dp[tail]))},
        'solver_elapsed_seconds':execution['elapsed_seconds'],
        'cells':meta['mesh']['expected_cells'],
        'verification_scope':f"One geometry on one {meta['mesh']['cell_edge_mm']:g} mm mesh; first-order upwind convection; no mesh independence, experimental validation, generator training, or BO.",
    }
    pressure = pressure_diagnostics(text, (case/'system/fluid/fvSolution').read_text(encoding='utf-8'))
    if 'geometry_source' in meta:
        summary['geometry_source']=meta['geometry_source']
        summary['geometry_mm']=meta['geometry_mm']
        summary['mesh_geometry_conversion']=meta['mesh']
        summary['verification_scope']='One decoded heightmap on one Cartesian mesh, with recorded height quantization; first-order upwind; no mesh independence, experimental validation or optimality claim.'
        if meta.get('generator')=='edo.external_numerical_heightmap.v1':
            summary['verification_scope']='Published numerical footprint adapted to 3D air cooling on the shared Cartesian mesh; discretization error recorded; not reproduction of original paper operating conditions or performance.'
        elif 'verification_scope' in meta:
            summary['verification_scope']=meta['verification_scope']
    summary['pressure_linear_solver'] = pressure
    summary['warnings'] = []
    if not pressure['last_target_met']:
        summary['warnings'].append('Final pressure linear solve missed both absolute and relative targets; inspect residuals before using this result.')
    elif pressure['solves_missing_target']:
        summary['warnings'].append('Some earlier pressure linear solves missed their targets; final pressure solve met its target.')
    checks={
      'solver_exit_zero':execution['exit_code']==0,
      'solver_reached_end':bool(re.search(r'^End\s*$',text,re.M)),
      'configured_iterations_finished':float(latest)==meta['solver_controls']['maximum_iterations'],
      'finite_history':bool(all(np.isfinite(a).all() for a in data.values())),
      'history_reaches_latest_field':bool(times[-1] == float(latest)),
      'complete_200_iteration_window':bool(times[-1]-times[0] >= 200 and np.all(np.diff(times[tail]) == meta['solver_controls']['scalar_write_interval'])),
      'inlet_outlet_flow_directions':bool(mi[-1] < 0 and mo[-1] > 0),
      'pressure_drop_positive':bool(dp[-1]>0),
      'base_warmer_than_inlet':bool(base[-1]>meta['model']['boundary_conditions']['inlet_temperature_K']),
      'mass_imbalance_below_0_01_percent':summary['relative_mass_imbalance']<1e-4,
      'advective_energy_difference_below_2_percent':summary['relative_advective_energy_difference']<.02,
      'base_temperature_stable_within_0_01_K':summary['last_200_iterations']['base_mean_span_K']<.01,
      'pressure_stable_within_0_001_Pa':summary['last_200_iterations']['pressure_drop_span_Pa']<.001,
    }
    for region in ('fluid','solid'):
        meshlog=(case/'logs'/f'checkMesh_{region}.log').read_text(encoding='utf-8')
        checks[f'{region}_mesh_OK']='Mesh OK.' in meshlog
        if 'geometry_source' in meta:
            edge_match=re.search(r'Detected (\d+) bad edges',meshlog)
            point_match=re.search(r'Writing (\d+) conflicting points',meshlog)
            advisories={'boundary_nonmanifold_edges':int(edge_match[1]) if edge_match else 0,
                        'boundary_conflicting_points':int(point_match[1]) if point_match else 0}
            summary.setdefault('mesh_topology_advisories',{})[region]=advisories
            if advisories['boundary_nonmanifold_edges'] or advisories['boundary_conflicting_points']:
                summary['warnings'].append(f'{region}: checkMesh reports boundary edge/point-contact topology advisories despite Mesh OK; inspect mesh_topology_advisories. Not a clean manifold surface certification.')
        n=meta['mesh']['expected_cells'][region]
        tt=foam_field(case/latest/region/'T',n)
        checks[f'{region}_temperature_finite']=bool(np.isfinite(tt).all())
        summary[f'{region}_internal_temperature_min_K']=float(tt.min())
        summary[f'{region}_internal_temperature_max_K']=float(tt.max())
    for name in ('U', 'p'):
        values = foam_field(case/latest/'fluid'/name, meta['mesh']['expected_cells']['fluid'])
        checks[f'fluid_{name}_finite'] = bool(np.isfinite(values).all())
    if args.require_pressure_target:
        checks['final_pressure_linear_target_met'] = pressure['last_target_met']
        checks['all_pressure_linear_targets_met'] = pressure['all_targets_met']
    summary['checks']=checks
    summary['basic_validation_passed']=all(checks.values())
    summary['status'] = ('requires_review' if not all(checks.values()) else
                         'completed_with_warnings' if summary['warnings'] else 'completed')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    records=[]
    for sub in ('0','constant','system'):
        for p in sorted((case/sub).rglob('*')):
            if p.is_file():
                records.append({'path':p.relative_to(case).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    (out/'input_hashes.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    if not args.no_plots:
        plot(case,out,meta,summary,hist,latest)
    (case/'completed.json').write_text(json.dumps({'status':summary['status'],'summary':str(out/'summary.json'),'checks_passed':sum(checks.values()),'checks_total':len(checks)},indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if not all(checks.values()):
        raise SystemExit(1)

if __name__=='__main__':
    main()
