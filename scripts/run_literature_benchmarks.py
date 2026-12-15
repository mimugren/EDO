"""Queue original-numerical-source benchmarks after DOE48, then compare actual CFD."""
import concurrent.futures
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/literature_benchmarks_256_20261110'
os.environ['MPLCONFIGDIR']=str(ROOT/'.tools/matplotlib')
from run_pipeline import save, utc


def execute(row):
    case=ROOT/'runs'/row['run_name']
    if case.exists():
        raise FileExistsError(f'Preserve existing benchmark: {case}')
    cmd=[sys.executable,str(ROOT/'scripts/run_external_heightmap_cfd.py'),'--config',row['config'],'--run-name',row['run_name']]
    with (OUT/'batch_logs'/f'{row["run_name"]}.log').open('x',encoding='utf-8') as stream:
        result=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                              env={**os.environ,'PYTHONUTF8':'1','MKL_NUM_THREADS':'1'},creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state=json.loads((case/'pipeline.json').read_text()) if (case/'pipeline.json').exists() else {}
    return {'label':row['label'],'returncode':result.returncode,'status':state.get('status','no_state'),'error':state.get('error')}


def analyze(manifest):
    from analyze_cfd_pilot import collect, write_csv
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows,histories=collect(manifest,OUT)
    for row,source in zip(rows,manifest['candidates']):
        row.update(group=source['group'],source_row=source['source_row'],extra_height_mm=source['source']['extrusion_height_mm'],
                   label=source['label'],source_pixel_difference=source['source']['different_pixel_fraction_source_to_grid'])
    write_csv(OUT/'literature_results.csv',rows)
    doe_path=ROOT/'outputs/doe48_1000_20261110/cfd_results.csv'
    with doe_path.open(encoding='utf-8-sig',newline='') as f:
        doe=list(csv.DictReader(f))
    for row in doe:row['group']='DOE48'
    write_csv(OUT/'doe48_plus_literature.csv',doe+rows)
    ready=[r for r in rows if r['eligible']]
    prior=[r for r in doe if r['eligible']=='True']
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,xkey,xlabel in zip(axes,('pressure_drop_Pa','fin_volume_mm3'),('Pressure drop [Pa]','Fin volume [mm3]')):
        ax.scatter([float(r[xkey]) for r in prior],[float(r['base_max_C']) for r in prior],label='DOE48: coarse 64 grid reference',color='gray',alpha=.4,s=30)
        for group,label,marker,color in [('MTO2D','MTO numerical sources: 256 grid','D','#ca6328'),('DOE_grid_control','Same DOE geometries: 256 grid','s','#246a9e')]:
            subset=[r for r in ready if r['group']==group]
            ax.scatter([r[xkey] for r in subset],[r['base_max_C'] for r in subset],label=label,marker=marker,color=color,s=65)
        for r in ready:ax.annotate(f"{r['source_row']} / {r['extra_height_mm']:g}mm",(r[xkey],r['base_max_C']),fontsize=7,xytext=(3,3),textcoords='offset points')
        ax.set(xlabel=xlabel,ylabel='Base maximum temperature [C]');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Air-CFD at 1000 iterations; 256-grid literature vs DOE controls; fin volume differs')
    fig.savefig(OUT/'doe48_vs_literature.png',dpi=150);plt.close(fig)
    summary={'completed_utc':utc(),'n_requested':8,'n_literature':6,'n_doe_grid_controls':2,'resolution':256,'n_with_summary':len(histories),'n_eligible':len(ready),
             'failures':[{'label':r['label'],'reason':r['failure_reason']} for r in rows if not r['eligible']],
             'heatgen_included':False,'source':'https://huggingface.co/datasets/IDEALLab/MTO-2D',
             'comparison_scope':manifest['comparison_scope'],
             'final_absolute_pressure_target_misses':[r['label'] for r in ready if not r['pressure_final_absolute_target_met']]}
    save(OUT/'comparison_summary.json',summary)
    grid_checks=[]
    for r in rows:
        if r['group']!='DOE_grid_control' or 'base_max_C' not in r:continue
        old=next(q for q in doe if int(q['pair_index'])==r['source_row'])
        grid_checks.append({'source_pair_index':r['source_row'],'old64_base_max_C':float(old['base_max_C']),'new256_base_max_C':r['base_max_C'],
                            'temperature_change_C':r['base_max_C']-float(old['base_max_C']),
                            'old64_pressure_drop_Pa':float(old['pressure_drop_Pa']),'new256_pressure_drop_Pa':r['pressure_drop_Pa'],
                            'volume_change_mm3':r['fin_volume_mm3']-float(old['fin_volume_mm3']),'eligible256':r['eligible']})
    summary['DOE_grid_checks']=grid_checks
    save(OUT/'comparison_summary.json',summary)
    lines=['# 256 격자의 원본 수치 형상 기반 문헌 비교', '',f"MTO-2D 3개 원본 행 × 높이 2종 = 6건, 동일 형상의 DOE 격자 비교 2건. 요약 확보 {len(histories)}/8, 적격 {len(ready)}/8. CPU, 각 1000회 고정.",'',
           '원본 공개 배열: https://huggingface.co/datasets/IDEALLab/MTO-2D',
           '관련 연구/구현: https://github.com/IDEALLab/VQGAN-TO', '',
           'HeatGen 원본 CAD/제어점 파일을 확인하지 못해 계산에서 제외했다. 그림에서 윤곽을 추정하지 않았다. MTO 원본 배열은 0.5 기준 고체 마스크로 변환하고, 대칭 복사·유동방향 정렬·격자화 후 높이를 부여했다.',
           '이는 원 논문의 수랭 2D 성능 재현이 아니라, 원본 수치 형상에서 유래한 구조를 공통 3D 공랭 조건에서 재평가한 것이다. 원 데이터의 온도/동력손실 라벨을 사용하지 않았다.', '',
           '공통 조건: 평면 20×20mm, 바닥판 60×20×2mm, 알루미늄, 공기 25°C/1m/s, 가열 1.2W, 새 8건은 모두 256×256 평면 격자, 수직 0.5mm, 전체 3,334,144셀. 기존 DOE48은 64격자로 별도 표시한다. 핀 부피는 서로 달라 함께 비교한다.', '',
           '| 원본 행 | 높이 mm | 핀 부피 mm³ | 최고온도 °C | 압력손실 Pa | 적격 |', '|---|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {r['source_row']} | {r['extra_height_mm']} | {r['fin_volume_mm3']:.2f} | {r.get('base_max_C','미확보')} | {r.get('pressure_drop_Pa','미확보')} | {r['eligible']} |")
    lines+=['',f"미수렴/실패: {summary['failures']}",f"적격 중 최종 절대 압력 잔차 1e-9 미충족: {summary['final_absolute_pressure_target_misses']}",'',
            '기존에 표시한 원본 행 1728, 5202, 3147을 유지하고 격자를 늘렸다. 마스크 차이는 각각 1.29%, 2.06%, 2.96%. DOE #922, #2699는 기존 계산 형상의 물리 경계와 높이를 그대로 유지하면서 각 평면 셀을 4×4로 분할했다. 한 번의 격자 비교로 격자 독립성을 주장하지 않는다.',
            f'DOE 격자 비교: {grid_checks}',
            '기존 48개 GP 학습에는 이 외부 형상 결과를 추가하지 않았다. MTO 최적 형상 전체, VQGAN 생성기, HeatGen 방법 자체의 우열을 판정하는 비교가 아니다.', '',
            '![DOE와 문헌 비교](C:/26/EDO/outputs/literature_benchmarks_256_20261110/doe48_vs_literature.png)']
    (ROOT/'docs/LITERATURE_BENCHMARKS_20261110_KO.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


def main():
    if (OUT/'workflow_status.json').exists():
        raise FileExistsError('Benchmark workflow already launched')
    preflight=json.loads((ROOT/'runs/literature256_preflight_20261110/pipeline.json').read_text())
    if preflight['status']!='mesh_ready_not_simulated':
        raise RuntimeError('256-grid preflight must pass before queueing CFD')
    manifest=json.loads((OUT/'manifest.json').read_text())
    if len(manifest['candidates'])!=8 or manifest['iterations']!=1000 or manifest['resolution']!=256:
        raise ValueError('Unexpected scope')
    state={'status':'waiting_for_doe48','started_utc':utc(),'pid':os.getpid(),'results':[]}
    save(OUT/'workflow_status.json',state)
    dependency=Path(manifest['wait_for_workflow'])
    try:
        while True:
            try:d=json.loads(dependency.read_text())
            except (FileNotFoundError,json.JSONDecodeError):d={}
            if d.get('status')=='completed' or str(d.get('status','')).startswith('failed_'):
                break
            time.sleep(10)
        state.update(status='running_cfd',dependency_status=d.get('status'));save(OUT/'workflow_status.json',state)
        (OUT/'batch_logs').mkdir(exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures={pool.submit(execute,row):row for row in manifest['candidates']}
            for future in concurrent.futures.as_completed(futures):
                try:result=future.result()
                except Exception as exc:result={'label':futures[future]['label'],'status':'runner_error','error':str(exc)}
                state['results'].append(result);save(OUT/'workflow_status.json',state)
        state['status']='analyzing';save(OUT/'workflow_status.json',state)
        summary=analyze(manifest)
        state.update(status='completed_with_recorded_caveats',summary=summary,finished_utc=utc());save(OUT/'workflow_status.json',state)
    except BaseException as exc:
        state.update(status='failed',error=str(exc),finished_utc=utc());save(OUT/'workflow_status.json',state)
        raise
    return 0


if __name__=='__main__':
    raise SystemExit(main())
