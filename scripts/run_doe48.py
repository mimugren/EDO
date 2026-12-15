"""Run the authorized 38 new CFD cases and automatically analyze the 48-point DOE."""
import json
import os
from pathlib import Path
import subprocess
import sys
from run_pipeline import save, utc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/doe48_1000_20261110'


def main():
    if not (OUT/'frozen_old10_predictions.json').exists():
        raise RuntimeError('Freeze old-10 predictions before launching CFD')
    manifest = json.loads((OUT/'manifest.json').read_text())
    if len(manifest['candidates']) != 48 or sum(not r['reused'] for r in manifest['candidates']) != 38 or manifest['iterations'] != 1000:
        raise ValueError('Unexpected authorized scope')
    state = {'status': 'running_cfd', 'started_utc': utc(), 'pid': os.getpid()}
    save(OUT/'workflow_status.json', state)
    env = {**os.environ, 'PYTHONUTF8': '1', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'MPLCONFIGDIR': str(ROOT/'.tools/matplotlib')}
    for stage, cmd in (
        ('cfd', [sys.executable, str(ROOT/'scripts/run_cfd_pilot.py'), '--manifest', str(OUT/'manifest.json')]),
        ('gp_analysis', [sys.executable, str(ROOT/'scripts/analyze_doe48.py')]),
    ):
        state.update(status='running_'+stage); save(OUT/'workflow_status.json', state)
        result = subprocess.run(cmd, cwd=ROOT, env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode:
            state.update(status='failed_'+stage, returncode=result.returncode, finished_utc=utc()); save(OUT/'workflow_status.json', state)
            return result.returncode
    state.update(status='completed', finished_utc=utc()); save(OUT/'workflow_status.json', state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
