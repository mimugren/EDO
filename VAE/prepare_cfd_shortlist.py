"""Freeze a pressure- and volume-based shortlist for the finer external comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch', type=Path)
    p.add_argument('external', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--resolution', type=int, choices=(64, 128), default=128)
    p.add_argument('--best-only', action='store_true', help='Select only the lowest coarse Tmax')
    p.add_argument('--skip', type=Path, help='Manifest of an earlier fine run with the same grid')
    args = p.parse_args()
    manifest = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    records = json.loads((args.batch / 'case_results.json').read_text(encoding='utf-8'))
    alpha = json.loads((args.external / 'manifest.json').read_text(encoding='utf-8'))['rows']
    native = np.load(args.batch / 'grid.npz', allow_pickle=False)['native_height_mm']
    fine_volume = np.floor(native + .5).sum(axis=(1, 2)) * (20 / 64)**2
    eligible = [row for row in manifest['rows'] if row['kind'] == 'vae' and
                records.get(row['id'], {}).get('status') in ('completed', 'completed_with_warnings')]
    selection = {}

    def choose(pool, key, reason):
        if pool:
            row = min(pool, key=lambda row: records[row['id']][key])
            selection.setdefault(row['id'], []).append(reason)

    choose(eligible, 'base_max_C', 'lowest coarse Tmax')
    if not args.best_only:
        choose(eligible, 'pressure_drop_Pa', 'lowest coarse pressure loss')
        for cap in (.75, .90, 1.05, 1.20):
            pool = [row for row in eligible if records[row['id']]['pressure_drop_Pa'] <= cap]
            choose(pool, 'base_max_C', f'lowest coarse Tmax at pressure cap {cap:g} Pa')
        for control in alpha:
            pool = [row for row in eligible if abs(fine_volume[row['index']] / control['fin_volume_mm3'] - 1) <= .05]
            choose(pool, 'base_max_C', f'lowest coarse Tmax within 5% of CFD volume of {control["id"]}')

    if args.skip:
        completed = json.loads(args.skip.read_text(encoding='utf-8'))['rows']
        for row in completed:
            selection.pop(row['id'], None)
    if not selection:
        print('No new shortlist geometries')
        return

    rows, maps = [], []
    for row in eligible:
        if row['id'] not in selection:
            continue
        # Preserve the native plan-view geometry. The solver uses 1 mm layers.
        factor = args.resolution // 64
        grid = np.floor(native[row['index']] + .5).astype(np.uint8).repeat(factor, 0).repeat(factor, 1)
        rows.append({**row, 'index': len(rows), 'selection_reasons': selection[row['id']],
                     'coarse_fin_volume_mm3': row['fin_volume_mm3'],
                     'fin_volume_mm3': float(grid.sum() * (20/args.resolution)**2), 'resolution': args.resolution,
                     'coarse_base_max_C': records[row['id']]['base_max_C'],
                     'coarse_pressure_drop_Pa': records[row['id']]['pressure_drop_Pa'],
                     'geometry_sha256': hashlib.sha256(grid.tobytes()).hexdigest()})
        maps.append(grid)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'manifest.json').write_text(json.dumps(dict(eligible_at_selection=len(eligible), rows=rows), indent=2),
                                            encoding='utf-8')
    np.savez_compressed(args.out / 'grid.npz', cfd_height_mm=maps)
    print(f'{len(rows)} selected, from {len(eligible)} eligible coarse cases')
    for row in rows:
        print(row['id'], row['coarse_base_max_C'], row['coarse_pressure_drop_Pa'], row['selection_reasons'])


if __name__ == '__main__':
    main()
