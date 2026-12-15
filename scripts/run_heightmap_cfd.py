"""Run one decoded heightmap through installed serial OpenFOAM CHT."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import openfoam
from run_pipeline import utc,save,check_mesh
from make_heightmap_case import load_config,generate,assign_regions

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/heightmap_openfoam.json')
    p.add_argument('--run-name',required=True);p.add_argument('--mesh-only',action='store_true')
    args=p.parse_args();c=load_config(args.config)
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_name):raise ValueError('Invalid run name')
    case=ROOT/'runs'/args.run_name;out=ROOT/'outputs'/args.run_name
    if case.exists() or out.exists():raise FileExistsError('Existing results preserved; choose new run name')
    case.mkdir();(case/'logs').mkdir()
    state={'status':'running','started_utc':utc(),'case':str(case),'output':str(out),'config':c,'stages':[],'execution_mode':'CPU serial','python':sys.executable}
    save(case/'pipeline.json',state);save(case/'config.json',c)
    def stage(name,fn):
        rec={'name':name,'status':'running','started_utc':utc()};state['stages'].append(rec);save(case/'pipeline.json',state)
        print(f'[{len(state["stages"])}] {name}',flush=True);start=time.perf_counter()
        try:fn();rec['status']='completed'
        except BaseException as exc:rec.update(status='failed',error=str(exc));raise
        finally:rec.update(finished_utc=utc(),elapsed_seconds=time.perf_counter()-start);save(case/'pipeline.json',state)
    def foam(tool,name,*options):
        code=openfoam.run(tool,options,case,case/'logs'/name,c['step_timeout_seconds'])
        if code:raise RuntimeError(f'{tool} failed ({code}): {name}')
    def command(argv,name):
        start=time.perf_counter();log=case/'logs'/name
        with log.open('x',encoding='utf-8') as stream:
            done=subprocess.run(argv,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                env={**os.environ,'PYTHONUTF8':'1','MPLCONFIGDIR':str(ROOT/'.tools/matplotlib'),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
                timeout=c['step_timeout_seconds'],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        save(log.with_suffix('.log.json'),{'command':argv,'exit_code':done.returncode,'elapsed_seconds':time.perf_counter()-start})
        if done.returncode:raise RuntimeError(f'Command failed ({done.returncode}): {name}')
    try:
        def preflight():
            command([shutil.which('pwsh') or 'powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/install_openfoam.ps1'),'-VerifyOnly'],'runtime_verify.log')
            files=[openfoam.BIN/(t+'.exe') for t in ('blockMesh','postProcess','splitMeshRegions','checkMesh','chtMultiRegionSimpleFoam')]+[openfoam.BIN/'libPstream.dll']
            state['runtime_hashes']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        stage('preflight',preflight)
        def inputs():
            generated=case/'generated_inputs';generate(generated,c)
            for f in list(generated.iterdir()):f.rename(case/f.name)
            generated.rmdir()
            meta=json.loads((case/'metadata.json').read_text());meta['case_path']=str(case);save(case/'metadata.json',meta)
            prov=case/'provenance';prov.mkdir()
            for f in (ROOT/'scripts').glob('*.py'):shutil.copy2(f,prov/f.name)
            shutil.copy2(args.config,prov/'heightmap_openfoam.json');shutil.copy2(ROOT/'requirements.lock.txt',prov/'requirements.lock.txt')
        stage('generate_decoded_geometry',inputs)
        stage('blockMesh',lambda:foam('blockMesh','blockMesh.log'))
        stage('unified_cell_centres',lambda:foam('postProcess','unified_cell_centres.log','-func','writeCellCentres','-time','0'))
        stage('assign_regions_from_heightmap',lambda:assign_regions(case))
        stage('splitMeshRegions',lambda:foam('splitMeshRegions','splitMeshRegions.log','-cellZones','-overwrite'))
        meta=json.loads((case/'metadata.json').read_text())
        for region in ('fluid','solid'):
            def check(region=region):
                foam('checkMesh',f'checkMesh_{region}.log','-region',region)
                check_mesh(case/'logs'/f'checkMesh_{region}.log',meta['mesh']['expected_cells'][region])
            stage('checkMesh_'+region,check)
        save(case/'generated_input_hashes.json',[{'path':f.relative_to(case).as_posix(),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for folder in ('0','system','constant') for f in sorted((case/folder).rglob('*')) if f.is_file()])
        if args.mesh_only:state['status']='mesh_ready_not_simulated'
        else:
            stage('solve',lambda:foam('chtMultiRegionSimpleFoam','solver.log'))
            for region in ('fluid','solid'):
                stage('cell_centres_'+region,lambda region=region:foam('postProcess',f'cell_centres_{region}.log','-region',region,'-func','writeCellCentres','-latestTime'))
            argv=[sys.executable,str(ROOT/'scripts/summarize_basic_case.py'),'--case',str(case),'--output',str(out),'--solver-log','solver.log']
            if c['require_pressure_target']:argv+=['--require-pressure-target']
            stage('summarize_and_validate',lambda:command(argv,'summary.log'))
            summary=json.loads((out/'summary.json').read_text(encoding='utf-8'));state.update(status=summary['status'],summary=str(out/'summary.json'))
    except BaseException as exc:
        state.update(status='failed',error=str(exc));print(f'FAILED: {exc}',flush=True);return 1
    finally:
        state['finished_utc']=utc();save(case/'pipeline.json',state)
    print(json.dumps({'status':state['status'],'case':str(case),'output':str(out)}));return 0


if __name__=='__main__':raise SystemExit(main())
