"""Run independent serial OpenFOAM cases two at a time, with persistent status."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from run_pipeline import utc,save

ROOT=Path(__file__).resolve().parents[1]


def execute(row,out):
    case=ROOT/'runs'/row['run_name'];statefile=case/'pipeline.json'
    if case.exists():
        if statefile.exists():
            state=json.loads(statefile.read_text(encoding='utf-8'))
            if state['status'] not in ('running',):
                return {**row,'status':'finished_existing','pipeline_status':state['status'],'case':str(case),'returncode':None}
        raise RuntimeError(f'Existing case has unfinished state; will not duplicate it: {case}')
    cmd=[sys.executable,str(ROOT/'scripts/run_heightmap_cfd.py'),'--config',row['config'],'--run-name',row['run_name']]
    started=time.perf_counter();log=out/'batch_logs'/f'{row["run_name"]}.log'
    with log.open('x',encoding='utf-8') as stream:
        result=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
            env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','MPLCONFIGDIR':str(ROOT/'.tools/matplotlib'),'PYTHONUTF8':'1'},
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state=json.loads(statefile.read_text(encoding='utf-8')) if statefile.exists() else {}
    return {**row,'status':'finished','pipeline_status':state.get('status','unknown'),'returncode':result.returncode,
            'case':str(case),'elapsed_seconds':time.perf_counter()-started,'finished_utc':utc()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);args=p.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'));out=args.manifest.resolve().parent
    (out/'batch_logs').mkdir(exist_ok=True)
    state={'status':'running','started_utc':utc(),'manifest':str(args.manifest.resolve()),'concurrency':2,'results':[]}
    save(out/'batch_status.json',state)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(execute,row,out):row for row in manifest['candidates']}
        for future in concurrent.futures.as_completed(futures):
            row=futures[future]
            try:result=future.result()
            except BaseException as exc:result={**row,'status':'runner_error','error':str(exc)}
            state['results'].append(result);save(out/'batch_status.json',state)
            print(json.dumps({'finished':len(state['results']),'total':len(futures),'pair_index':row['pair_index'],'pipeline_status':result.get('pipeline_status',result['status'])}),flush=True)
    state.update(status='batch_finished_review_required',finished_utc=utc());save(out/'batch_status.json',state)
    print(out/'batch_status.json')


if __name__=='__main__':main()
