"""Re-evaluate latent128 LOO from delivered CFD labels without running CFD."""
import argparse
import csv
import json
import os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from pilot_gp import loo
from evaluate_doe48_uncertainty import metrics

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/handoff_gp_replay')
    args=p.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    batch=ROOT/'outputs/doe48_1000_20261110'
    with (batch/'cfd_results.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['eligible'].lower()=='true']
    ids=np.array([int(r['pair_index']) for r in rows])
    z=np.load(ROOT/'outputs/heightmap_structured_20261109/pairs/z.npy').astype(float)
    transform=np.load(batch/'pool_latent_transform.npz')
    x=((z-transform['mean'])/transform['scale']/np.sqrt(z.shape[1]))[ids]
    reference=json.loads((batch/'doe_analysis.json').read_text())
    assert len(rows)==reference['n_eligible']==42
    report={'validation':'42-case LOO; fold-specific GP fitting', 'n':len(rows), 'models':{}}
    for target in ('base_max_C','pressure_drop_Pa'):
        y=np.array([float(r[target]) for r in rows]); result=loo(x,y)
        expected=reference['models']['latent128__'+target]['metrics']['loo_rmse']
        actual=result['metrics']['loo_rmse']
        if not np.isclose(actual,expected,atol=1e-6,rtol=1e-6):
            raise AssertionError(f'{target}: RMSE differs: {actual} vs {expected}')
        report['models'][target]={'prediction_metrics':result['metrics'],
            'uncertainty':metrics(y,result['prediction'],result['std']),
            'reference_rmse':expected,'rmse_parity_passed':True}
        np.savez(out/(target+'.npz'),pair_indices=ids,actual=y,prediction=result['prediction'],std=result['std'])
    (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(out),'n':42,'rmse_parity_passed':True}))

if __name__=='__main__':main()
