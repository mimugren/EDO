"""Run frozen six-case baseline comparison, two serial CPU solvers at a time."""
import concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/heatgen_baselines_256_20261110'
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',MPLCONFIGDIR=str(ROOT/'.tools/matplotlib'))
from run_pipeline import utc,save

def execute(row):
    case=ROOT/'runs'/row['run_name']
    if case.exists():raise FileExistsError(f'Preserve {case}')
    cmd=[sys.executable,str(ROOT/'scripts/run_external_heightmap_cfd.py'),'--config',row['config'],'--run-name',row['run_name']]
    with (OUT/'batch_logs'/f"{row['label']}.log").open('x',encoding='utf-8') as log:
        done=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy(),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state=json.loads((case/'pipeline.json').read_text()) if (case/'pipeline.json').exists() else {}
    return {'label':row['label'],'returncode':done.returncode,'pipeline_status':state.get('status','unknown'),'error':state.get('error'),'finished_utc':utc()}

def analyze(m):
    from analyze_cfd_pilot import collect
    rows,_=collect(m,OUT)
    for r,c in zip(rows,m['candidates']):
        r['label']=c['label']
        if 'base_max_C' in r:
            r['Rth_max_K_per_W']=(r['base_max_C']-25)/1.2
            r['hydraulic_power_W']=r['pressure_drop_Pa']*.020*.020*1.
    ref=next(r for r in rows if r['label']=='doe_p9846')
    comparisons=[]
    for r in rows:
        if r['label']==ref['label'] or 'base_max_C' not in r or 'base_max_C' not in ref:continue
        comparisons.append({'baseline':r['label'],'both_eligible':r['eligible'] and ref['eligible'],
            'DOE_minus_baseline_Tmax_C':ref['base_max_C']-r['base_max_C'],
            'DOE_minus_baseline_dp_Pa':ref['pressure_drop_Pa']-r['pressure_drop_Pa'],
            'DOE_relative_Rth_reduction':1-ref['Rth_max_K_per_W']/r['Rth_max_K_per_W']})
    result={'completed_utc':utc(),'cases':rows,'comparisons':comparisons,'scope':m['comparison_scope'],
            'note':'Fixed 1 m/s inlet, not equal pumping power. Baselines not optimized. No result added to latent GP. Screening on one grid, no mesh independence claim.'}
    save(OUT/'comparison_results.json',result)
    print(json.dumps(result,indent=2),flush=True)
    return result

def main():
    path=OUT/'workflow_status.json'
    if path.exists():raise FileExistsError('Do not launch duplicate workflow')
    m=json.loads((OUT/'manifest.json').read_text());assert len(m['candidates'])==6
    (OUT/'batch_logs').mkdir(exist_ok=True)
    state={'status':'running_cfd','started_utc':utc(),'pid':os.getpid(),'n_requested':6,'results':[]};save(path,state)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures={pool.submit(execute,row):row for row in m['candidates']}
            for future in concurrent.futures.as_completed(futures):
                row=futures[future]
                try:result=future.result()
                except Exception as exc:result={'label':row['label'],'pipeline_status':'runner_error','error':str(exc)}
                state['results'].append(result);save(path,state);print(json.dumps(result),flush=True)
        state['status']='analyzing';save(path,state)
        report=analyze(m)
        state.update(status='completed_review_results',n_eligible=sum(r['eligible'] for r in report['cases']),finished_utc=utc());save(path,state)
    except Exception as exc:
        state.update(status='workflow_failed',error=str(exc),finished_utc=utc());save(path,state);raise

if __name__=='__main__':main()
