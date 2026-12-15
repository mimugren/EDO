"""Run the project-local, official OpenFOAM Windows binaries in serial mode."""
from __future__ import annotations
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
INSTALL = ROOT / '.tools' / 'OpenFOAM-v2606'
FOAM_ROOT = INSTALL / 'msys64/home/ofuser/OpenFOAM/OpenFOAM-v2606'
BIN = FOAM_ROOT / 'platforms/win64MingwDPInt32Opt/bin'

def environment():
    env = os.environ.copy()
    env.update(WM_PROJECT='OpenFOAM', WM_PROJECT_VERSION='v2606',
               WM_PROJECT_DIR=FOAM_ROOT.as_posix(),
               FOAM_ETC=(FOAM_ROOT / 'etc').as_posix(),
               FOAM_APPBIN=BIN.as_posix(), FOAM_LIBBIN=BIN.as_posix(),
               FOAM_SIGFPE='1', FOAM_FILEHANDLER='uncollated')
    env['PATH'] = str(BIN) + os.pathsep + env.get('PATH', '')
    return env

def run(tool, args, case=None, log=None, timeout=None):
    if '-parallel' in args:
        raise ValueError('CPU serial execution only')
    exe = BIN / (tool.removesuffix('.exe') + '.exe')
    if not exe.is_file() or exe.parent != BIN:
        raise ValueError(f'Unknown installed OpenFOAM tool: {tool}')
    command = [str(exe)]
    case = Path(case).resolve() if case else None
    if case:
        command += ['-case', case.as_posix()]
    command += list(args)
    start = time.perf_counter()
    record = {'command': command, 'case': str(case) if case else None,
              'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'parallel': False, 'solver_source_modified': False}
    kwargs = dict(env=environment(), cwd=str(case or ROOT),
                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if log:
        log = Path(log).resolve()
        log.parent.mkdir(parents=True, exist_ok=True)
        if log.exists() or log.with_suffix(log.suffix+'.json').exists():
            raise FileExistsError(f'Preserving existing execution log: {log}')
    try:
        if log:
            with log.open('x', encoding='utf-8') as out:
                completed = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT,
                                           timeout=timeout, **kwargs)
        else:
            completed = subprocess.run(command, timeout=timeout, **kwargs)
        record['exit_code'] = completed.returncode
    except subprocess.TimeoutExpired:
        record.update(exit_code=124, error=f'Timeout after {timeout} seconds')
    except OSError as exc:
        record.update(exit_code=127, error=str(exc))
    record.update(elapsed_seconds=time.perf_counter()-start,
                  finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    if log:
        log.with_suffix(log.suffix+'.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record['exit_code']

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tool')
    parser.add_argument('--case')
    parser.add_argument('--log')
    options, extra = parser.parse_known_args()
    if extra and extra[0] == '--':
        extra = extra[1:]
    raise SystemExit(run(options.tool, extra, options.case, options.log))
