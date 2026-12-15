"""Match frozen recommendations to solved geometry and apply DOE48 QC."""
import hashlib
import json

import numpy as np

from analyze_cfd_pilot import collect, write_csv
from prepare_bo6_doe48 import ROOT, OUT
from run_pipeline import save


def main():
    batch = json.loads((OUT/'manifest.json').read_text())
    for row in batch['candidates']:
        attempts = sorted((ROOT/'runs').glob(row['run_name']+'*'))
        solved = [case for case in attempts if (ROOT/'outputs'/case.name/'summary.json').exists()]
        if len(solved) != 1:
            raise ValueError(f"Expected one solved case for {row['pair_index']}: {solved}")
        case = solved[0]
        heights = np.load(case/'meshed_height_mm.npy')
        assert hashlib.sha256(heights.tobytes()).hexdigest() == row['meshed_shape_sha256']
        row['run_name'] = case.name
    rows, _ = collect(batch, OUT)
    for result, recommendation in zip(rows,batch['candidates'],strict=True):
        assert result['pair_index']==recommendation['pair_index']
        for field in ('EI_C','predicted_base_max_C','predicted_pressure_drop_Pa','function_std_C','function_std_Pa'):
            result[field] = recommendation[field]
        result['initial_best_minus_actual_C'] = batch['initial_best_C']-result['base_max_C']
    write_csv(OUT/'predictions_vs_cfd.csv',rows)
    save(OUT/'validation.json',dict(initial_best_C=batch['initial_best_C'],results=rows))


if __name__=='__main__':
    main()
