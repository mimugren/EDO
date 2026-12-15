"""Freeze six unseen CFD cases ranked by expected improvement after DOE48."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from make_heightmap_case import quantize_height
from pilot_gp import expected_improvement, predict
from prepare_cfd_pilot import descriptors
from run_pipeline import save, utc

ROOT = Path(__file__).resolve().parents[1]
DOE = ROOT / 'outputs/doe48_1000_20261110'
OUT = ROOT / 'outputs/bo6_after_doe48_20261120'


def main():
    doe = json.loads((DOE / 'manifest.json').read_text())
    config = json.loads(Path(doe['candidates'][-1]['config']).read_text())
    assert config['iterations'] == 1000
    pairs = Path(doe['pairs'])
    records = [json.loads(line) for line in (pairs/'index.jsonl').read_text().splitlines()]
    z = np.load(pairs/'z.npy').astype(float)
    transform = np.load(DOE/'pool_latent_transform.npz')
    x = (z-transform['mean'])/transform['scale']/np.sqrt(z.shape[1])
    charts = np.load(pairs/'decoder_gated.npy', mmap_mode='r')
    with (DOE/'cfd_results.csv').open() as f:
        training = {int(r['pair_index']): float(r['base_max_C']) for r in csv.DictReader(f) if r['eligible']=='True'}
    initial = {int(r['pair_index']) for r in doe['candidates']}
    assert len(training)==42 and len(initial)==48
    incumbent = min(training.values())
    predictions = []
    for target in ['base_max_C','pressure_drop_Pa']:
        model = dict(np.load(DOE/f'gp_latent128_{target}.npz'))
        ids = model['pair_indices']
        assert set(ids)==set(training) and np.allclose(model['x'], x[ids])
        predictions.extend(predict(model,x))
    temp, temp_sd, dp, dp_sd = predictions
    ei = expected_improvement(temp, temp_sd, incumbent)
    seen = {r['meshed_shape_sha256'] for r in doe['candidates']}
    for file in (ROOT/'runs').glob('*/meshed_height_mm.npy'):
        array = np.load(file)
        seen.add(hashlib.sha256(array.tobytes()).hexdigest())
    out_rows = []
    for i in np.argsort(-ei,kind='stable').tolist():
        if i in initial:
            continue
        raw = charts[i,0]
        shape = quantize_height(raw,config)
        digest = hashlib.sha256(shape.tobytes()).hexdigest()
        if digest in seen or shape.max()<=0 or np.any((raw>0)&(shape==0)):
            continue
        rank = len(out_rows)+1
        name = f'bo6_doe48_20261120_{rank:02}_p{i}'
        out_rows.append(dict(sequence=rank,pair_index=i,family=records[i]['source_family'],run_name=name,
                             config=str(OUT/'configs'/f'{name}.json'), meshed_shape_sha256=digest,
                             predicted_base_max_C=float(temp[i]), function_std_C=float(temp_sd[i]),
                             EI_C=float(ei[i]),predicted_pressure_drop_Pa=float(dp[i]),function_std_Pa=float(dp_sd[i]),
                             descriptors=descriptors(shape)))
        seen.add(digest)
        if rank==6:
            break
    assert len(out_rows)==6
    OUT.mkdir(exist_ok=False)
    (OUT/'configs').mkdir()
    for row in out_rows:
        save(Path(row['config']), {**config,'pair_index':row['pair_index']})
    save(OUT/'manifest.json',dict(created_utc=utc(), iterations=1000,training_ids=sorted(training),
        initial_ids=sorted(initial),initial_best_C=incumbent,
        acquisition='Top six distinct unseen meshed shapes by marginal EI for minimum temperature; pressure and fin volume reported, no specified numerical caps',
        candidates=out_rows))
    print([(r['pair_index'],r['predicted_base_max_C']) for r in out_rows])


if __name__=='__main__':
    main()
