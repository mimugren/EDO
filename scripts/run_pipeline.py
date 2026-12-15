"""Reproducible, CPU-serial pipeline for the fixed baseline heat-sink case."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from make_basic_case import generate
import openfoam

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/basic_fin.json'


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def load_config(path):
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    keys = {'schema_version', 'refine', 'iterations', 'step_timeout_seconds', 'require_pressure_target'}
    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError(f'Config must contain exactly: {sorted(keys)}')
    if type(config['schema_version']) is not int or config['schema_version'] != 1:
        raise ValueError('Unsupported config schema')
    if type(config['refine']) is not int or config['refine'] not in (1, 2):
        raise ValueError('refine must be 1 or 2')
    if type(config['iterations']) is not int or config['iterations'] < 300 or config['iterations'] % 100:
        raise ValueError('iterations must be a multiple of 100, at least 300 for the 200-iteration stability window')
    if type(config['step_timeout_seconds']) is not int or config['step_timeout_seconds'] <= 0:
        raise ValueError('step_timeout_seconds must be a positive integer')
    if type(config['require_pressure_target']) is not bool:
        raise ValueError('require_pressure_target must be boolean')
    return config


def check_mesh(log, count):
    text = log.read_text(encoding='utf-8')
    cells = re.search(r'^\s*cells:\s*(\d+)\s*$', text, re.M)
    if 'Mesh OK.' not in text or not cells or int(cells[1]) != count:
        raise RuntimeError(f'Mesh quality/cell-count check failed: {log}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--run-name', default='basic_fin_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    parser.add_argument('--mesh-only', action='store_true')
    args = parser.parse_args()
    try:
        config = load_config(args.config.resolve())
        if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_name):
            raise ValueError('run-name must contain only letters, numbers, underscores, or hyphens')
        case = (ROOT / 'runs' / args.run_name).resolve()
        out = (ROOT / 'outputs' / args.run_name).resolve()
        if case.parent != (ROOT / 'runs').resolve() or out.parent != (ROOT / 'outputs').resolve():
            raise ValueError('Run paths must stay inside project roots')
        if case.exists() or out.exists():
            raise FileExistsError('Existing results preserved; choose a new run name')
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    case.mkdir(parents=True)
    (case / 'logs').mkdir()
    state = {'schema_version': 1, 'status': 'running', 'started_utc': utc(),
             'case': str(case), 'output': str(out), 'config': config,
             'python': sys.executable, 'python_version': sys.version,
             'execution_mode': 'CPU serial', 'stages': [], 'mesh_only': args.mesh_only}
    state_path = case / 'pipeline.json'
    save(state_path, state)
    save(case / 'config.json', config)
    active = None

    def stage(name, action):
        nonlocal active
        active = {'name': name, 'status': 'running', 'started_utc': utc()}
        state['stages'].append(active)
        save(state_path, state)
        print(f'[{len(state["stages"])}] {name}', flush=True)
        start = time.perf_counter()
        try:
            action()
            active['status'] = 'completed'
        except BaseException as exc:
            active.update(status='failed', error=str(exc) or type(exc).__name__)
            raise
        finally:
            active.update(finished_utc=utc(), elapsed_seconds=time.perf_counter()-start)
            save(state_path, state)

    def command(command, log_name):
        log = case / 'logs' / log_name
        start = time.perf_counter()
        record = {'command': command, 'started_utc': utc()}
        try:
            with log.open('x', encoding='utf-8') as stream:
                process = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                         timeout=config['step_timeout_seconds'],
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                                         env={**os.environ, 'MPLCONFIGDIR': str(ROOT / '.tools/matplotlib'),
                                              'PYTHONUTF8': '1', 'OMP_NUM_THREADS': '1',
                                              'OPENBLAS_NUM_THREADS': '1'})
            record['exit_code'] = process.returncode
        except subprocess.TimeoutExpired:
            record.update(exit_code=124, error='Stage timeout')
        except OSError as exc:
            record.update(exit_code=127, error=str(exc))
        record.update(finished_utc=utc(), elapsed_seconds=time.perf_counter()-start)
        save(log.with_suffix('.log.json'), record)
        if record['exit_code']:
            raise RuntimeError(f'Command failed ({record["exit_code"]}); see {log}')

    def foam(tool, log_name, *options):
        code = openfoam.run(tool, options, case, case/'logs'/log_name, config['step_timeout_seconds'])
        if code:
            raise RuntimeError(f'{tool} failed ({code}); see {case / "logs" / log_name}')

    try:
        def preflight():
            import numpy
            import matplotlib
            state['packages'] = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
            for tool in ('blockMesh', 'splitMeshRegions', 'checkMesh', 'chtMultiRegionSimpleFoam', 'postProcess'):
                if not (openfoam.BIN / (tool+'.exe')).is_file():
                    raise FileNotFoundError(f'Missing {tool}; run scripts/install_openfoam.ps1')
            command([shutil.which('pwsh') or 'powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                     str(ROOT/'scripts/install_openfoam.ps1'), '-VerifyOnly'], 'runtime_verify.log')
            state['runtime_hashes'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [openfoam.BIN/(t+'.exe') for t in
                          ('blockMesh', 'splitMeshRegions', 'checkMesh', 'chtMultiRegionSimpleFoam', 'postProcess')]
                          + [openfoam.BIN/'libPstream.dll']}
        stage('preflight', preflight)
        def inputs():
            # Generate in a fresh temporary child because the run already holds its journal.
            generated = case / 'generated_inputs'
            generate(generated, config['refine'], config['iterations'], False)
            for p in list(generated.iterdir()):
                p.rename(case/p.name)
            generated.rmdir()
            meta = json.loads((case/'metadata.json').read_text(encoding='utf-8'))
            meta['case_path'] = str(case)
            save(case/'metadata.json', meta)
            snapshot = case/'provenance'
            snapshot.mkdir()
            files = [ROOT/'configs/basic_fin.json', ROOT/'requirements.txt', ROOT/'requirements.lock.txt']
            files += list((ROOT/'scripts').glob('*.py')) + list((ROOT/'scripts').glob('*.ps1'))
            for p in files:
                if p.is_file():
                    shutil.copy2(p, snapshot/p.name)
            records = []
            for folder in ('0', 'constant', 'system'):
                for p in sorted((case/folder).rglob('*')):
                    if p.is_file():
                        records.append({'path': p.relative_to(case).as_posix(), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
            save(case/'generated_input_hashes.json', records)
        stage('generate_inputs', inputs)
        stage('blockMesh', lambda: foam('blockMesh', 'blockMesh.log'))
        stage('splitMeshRegions', lambda: foam('splitMeshRegions', 'splitMeshRegions.log', '-cellZones', '-overwrite'))
        meta = json.loads((case/'metadata.json').read_text(encoding='utf-8'))
        for region in ('fluid', 'solid'):
            def mesh(region=region):
                name = f'checkMesh_{region}.log'
                foam('checkMesh', name, '-region', region)
                check_mesh(case/'logs'/name, meta['mesh']['expected_cells'][region])
            stage('checkMesh_' + region, mesh)
        if args.mesh_only:
            state['status'] = 'mesh_ready_not_simulated'
        else:
            stage('solve', lambda: foam('chtMultiRegionSimpleFoam', 'solver.log'))
            for region in ('fluid', 'solid'):
                stage('cell_centres_' + region, lambda region=region: foam('postProcess',
                      f'cell_centres_{region}.log', '-region', region, '-func', 'writeCellCentres', '-latestTime'))
            post = [sys.executable, str(ROOT/'scripts/summarize_basic_case.py'), '--case', str(case),
                    '--output', str(out), '--solver-log', 'solver.log']
            if config['require_pressure_target']:
                post.append('--require-pressure-target')
            stage('summarize_and_validate', lambda: command(post, 'summary.log'))
            summary = json.loads((out/'summary.json').read_text(encoding='utf-8'))
            state['status'] = summary['status']
            state['warnings'] = summary['warnings']
            state['summary'] = str(out/'summary.json')
    except BaseException as exc:
        state.update(status='failed', error=str(exc) or type(exc).__name__)
        print(f'FAILED: {state["error"]}', file=sys.stderr)
        return 1
    finally:
        state['finished_utc'] = utc()
        save(state_path, state)
    print(f'{state["status"]}: {state_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
