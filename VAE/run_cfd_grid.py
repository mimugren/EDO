"""Run and summarize a frozen VAE grid in the existing CPU-serial CHT solver."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from sequential_tile_cfd import solve  # noqa: E402
import openfoam  # noqa: E402

SCORES = ('base_max_C', 'base_mean_C', 'pressure_drop_Pa')
VALID = {'completed', 'completed_with_warnings'}
STABILITY_CHECKS = {'base_temperature_stable_within_0_01_K', 'pressure_stable_within_0_001_Pa',
                    'advective_energy_difference_below_2_percent'}


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def run_case(row, height, run_name, initial_iterations):
    attempts = []
    try:
        budgets = (initial_iterations, 1000) if initial_iterations < 1000 else (initial_iterations,)
        for iterations in budgets:
            result = solve(height, f'{run_name}_{row["id"]}_i{iterations}', iterations=iterations)
            failed = [name for name, passed in result['checks'].items() if not passed]
            attempts.append(dict(iterations=iterations, run_name=result['run_name'],
                                 status=result['status'], failed_checks=failed))
            if not STABILITY_CHECKS.intersection(failed):
                break
        return {**{key: result[key] for key in (*SCORES, 'status', 'summary_path', 'warnings',
                                                'solver_elapsed_seconds', 'iterations',
                                                'relative_mass_imbalance', 'relative_advective_energy_difference')},
                'failed_checks': failed, 'attempts': attempts}
    except Exception as exc:
        return dict(status='failed', error=str(exc), attempts=attempts)


def dominates(a, b):
    a_pair = a['base_max_C'], a['pressure_drop_Pa']
    b_pair = b['base_max_C'], b['pressure_drop_Pa']
    return a_pair != b_pair and all(v <= w for v, w in zip(a_pair, b_pair))


def summarize(out, manifest, records):
    rows = [{**row, **records.get(row['id'], {'status': 'pending'})} for row in manifest['rows']]
    valid = [row for row in rows if row['status'] in VALID]
    vae = [row for row in valid if row['kind'] == 'vae']
    controls = [row for row in valid if row['kind'] == 'conventional']
    benchmarks = [row for row in valid if row['kind'] == 'benchmark']
    for row in rows:
        row['pareto'] = row['status'] in VALID and not any(dominates(other, row) for other in valid)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (out / 'results.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)

    comparisons = []
    for control in benchmarks or controls:
        material = [row for row in vae if abs(row['fin_volume_mm3'] / control['fin_volume_mm3'] - 1) <= .05]
        comparisons.append(dict(control=control['id'], n_vae_within_5pct_volume=len(material),
                                n_vae_dominate_unrestricted=sum(dominates(row, control) for row in vae),
                                matched_vae_dominating=[row['id'] for row in material if dominates(row, control)],
                                matched_vae_dominated=[row['id'] for row in material if dominates(control, row)]))
    reference = benchmarks or controls
    reference_frontier = [r for r in reference if not any(dominates(other, r) for other in reference)]
    vae_frontier = [r for r in vae if not any(dominates(other, r) for other in vae)]
    within_caps = []
    for cap in (.60, .65, .70, .75, .80, .90, 1., 1.1, 1.2, 1.4, 1.6):
        entry = {'pressure_cap_Pa': cap}
        for name, group in [('vae', vae), ('benchmark', reference)]:
            active = [r for r in group if r['pressure_drop_Pa'] <= cap]
            if active:
                best = min(active, key=lambda r: r['base_max_C'])
                entry[name] = {key: best[key] for key in ('id', 'fin_volume_mm3', *SCORES)}
        within_caps.append(entry)
    write_json(out / 'comparison.json', dict(
        planned=len(rows), finished=len(records), eligible=len(valid), eligible_vae=len(vae),
        eligible_controls=len(controls), eligible_benchmarks=len(benchmarks),
        with_warnings=sum(r['status'] == 'completed_with_warnings' for r in rows),
        requires_review=[r for r in rows if r['status'] == 'requires_review'],
        execution_failures=[r for r in rows if r['status'] == 'failed'],
        eligible_objective_spans={kind: {key: [min(r[key] for r in group), max(r[key] for r in group)]
                                        for key in SCORES} for kind, group in [('vae', vae), ('conventional', controls),
                                                                              ('benchmark', benchmarks)] if group},
        pareto=[r for r in valid if r['pareto']], benchmark_frontier=reference_frontier,
        vae_frontier=vae_frontier, best_under_pressure_caps=within_caps, reference_comparison=comparisons))
    if not valid:
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6), layout='constrained')
    if vae:
        scatter = ax.scatter([r['pressure_drop_Pa'] for r in vae], [r['base_max_C'] for r in vae],
                             c=[r['fin_volume_mm3'] for r in vae], cmap='viridis', s=18, alpha=.65, label='C3 VAE')
        fig.colorbar(scatter, ax=ax, label='VAE fin volume [mm³]')
    for family, marker in [('parallel_plate', 's'), ('inline_circular', 'o'),
                           ('staggered_circular', '^'), ('staggered_elliptic', 'D')]:
        group = [r for r in controls if r['family'] == family]
        if group:
            ax.scatter([r['pressure_drop_Pa'] for r in group], [r['base_max_C'] for r in group],
                       marker=marker, facecolors='none', edgecolors='black', s=58, label=family.replace('_', ' '))
    for family, marker, label in [('prior_edo_cfd', 'P', 'Previous EDO CFD leaders'),
                                  ('published_mto_extrusion', 'X', 'Published MTO, adapted to air'),
                                  ('alpha_external_cad', 'D', 'Alpha Novatech original CAD'),
                                  ('size_optimized_plate', 's', 'Plate-fin size sweep'),
                                  ('size_optimized_staggered_pins', '^', 'Pin-fin size sweep')]:
        group = [r for r in benchmarks if r['family'] == family]
        if group:
            ax.scatter([r['pressure_drop_Pa'] for r in group], [r['base_max_C'] for r in group],
                       marker=marker, facecolors='none', edgecolors='black', s=58, label=label)
    frontier = sorted((r for r in valid if r['pareto']), key=lambda r: r['pressure_drop_Pa'])
    ax.plot([r['pressure_drop_Pa'] for r in frontier], [r['base_max_C'] for r in frontier],
            color='#b54532', linewidth=1.1, label='Pareto front')
    ax.set(xlabel='Pressure drop [Pa]', ylabel='Maximum base temperature [°C]',
           title=f'OpenFOAM sanity check ({len(valid)} of {len(rows)} cases eligible)')
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(out / 'cfd_comparison.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--initial-iterations', type=int, default=400)
    parser.add_argument('--run-prefix', help='Reuse case names from an existing run of the same manifest and solver settings')
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--benchmark', type=Path, help='Merge the VAE results with a separate strong benchmark run')
    parser.add_argument('--add-vae', type=Path, action='append', default=[], help='Include another VAE batch on the same comparison grid')
    parser.add_argument('--comparison-output', type=Path, help='Destination for the merged comparison')
    args = parser.parse_args()
    if args.initial_iterations < 300 or args.initial_iterations % 100:
        parser.error('--initial-iterations must be a multiple of 100 and at least 300')
    out = args.out.resolve()
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    maps = np.load(out / 'grid.npz', allow_pickle=False)['cfd_height_mm']
    rows = manifest['rows']
    if len(rows) != len(maps):
        raise ValueError('Geometry count differs from manifest')
    for row, height in zip(rows, maps, strict=True):
        if hashlib.sha256(height.tobytes()).hexdigest() != row['geometry_sha256']:
            raise ValueError(f'Geometry changed for {row["id"]}')

    record_file = out / 'case_results.json'
    records = json.loads(record_file.read_text(encoding='utf-8')) if record_file.exists() else {}
    if args.benchmark:
        if not args.summarize:
            parser.error('--benchmark requires --summarize')
        benchmark = args.benchmark.resolve()
        bench_manifest = json.loads((benchmark / 'manifest.json').read_text(encoding='utf-8'))
        bench_results = benchmark / 'case_results.json'
        if bench_results.exists():
            records |= json.loads(bench_results.read_text(encoding='utf-8'))
        combined_vae = [row for row in rows if row['kind'] == 'vae']
        for extra in args.add_vae:
            extra_manifest = json.loads((extra / 'manifest.json').read_text(encoding='utf-8'))
            combined_vae.extend(row for row in extra_manifest['rows'] if row['kind'] == 'vae')
            records |= json.loads((extra / 'case_results.json').read_text(encoding='utf-8'))
        manifest['rows'] = combined_vae + bench_manifest['rows']
        selected = {row['id'] for row in manifest['rows']}
        if len(selected) != len(manifest['rows']):
            raise ValueError('Duplicate case IDs in the merged comparison')
        records = {key: value for key, value in records.items() if key in selected}
        combined = args.comparison_output or (out / 'strong_comparison')
        combined.mkdir(exist_ok=True, parents=True)
        summarize(combined, manifest, records)
        return
    if args.summarize:
        summarize(out, manifest, records)
        return
    if openfoam.run('blockMesh', ('-help',), timeout=30):
        raise SystemExit('OpenFOAM preflight failed before case scheduling')
    # Controls and a spatially distributed candidate set produce an early, usable comparison.
    pilot = {'g02c02', 'g02c19', 'g10c10', 'g19c02', 'g19c19'}
    order = sorted(rows, key=lambda r: (r['kind'] == 'vae', r.get('family') != 'prior_edo_cfd',
                                       r['id'] not in pilot, (r['index'] * 137) % 401))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, row, maps[row['index']], args.run_prefix or out.name, args.initial_iterations): row for row in order
                   if row['id'] not in records}
        for task in as_completed(futures):
            row = futures[task]
            result = task.result()
            records[row['id']] = result
            write_json(record_file, records)
            print(f'{len(records):3d}/{len(rows)} {row["id"]}: {result["status"]} '
                  f'{result.get("base_max_C", "-")} C, {result.get("pressure_drop_Pa", "-")} Pa', flush=True)
    summarize(out, manifest, records)


if __name__ == '__main__':
    main()
