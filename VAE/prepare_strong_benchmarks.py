"""Freeze high-performing EDO, published MTO, and size-optimization CFD controls."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RES = 32
PITCH = 20 / RES
VAE_OUT = ROOT / 'outputs/vae_grid_cfd_20261209'
BENCHMARK_OUT = ROOT / 'outputs/vae_strong_benchmarks_20261209'


def resize(height):
    ratio = len(height) // RES
    mean = height.reshape(RES, ratio, RES, ratio).mean(axis=(1, 3))
    return np.floor(mean + .5).astype(np.uint8)


def historical():
    all_rows = []
    for batch in ('doe48_1000_20261110', 'bo6_after_doe48_20261120'):
        with (ROOT / 'outputs' / batch / 'cfd_results.csv').open(newline='', encoding='utf-8-sig') as f:
            all_rows.extend(row for row in csv.DictReader(f) if row['eligible'] == 'True')
    # Take the best prior temperature at each pressure budget. Include the
    # low-pressure endpoint and the lowest-temperature design in the VAE volume range.
    bounds = (.73, .8, .9, 1.05, 1.15, 1.23, 1.4, float('inf'))
    selected = {}
    for bound in bounds:
        eligible = [r for r in all_rows if float(r['pressure_drop_Pa']) <= bound]
        if eligible:
            best = min(eligible, key=lambda r: float(r['base_max_C']))
            selected[best['run_name']] = best
    for low, high in ((430, 520), (520, 640), (640, 720)):
        best = min((r for r in all_rows if low <= float(r['fin_volume_mm3']) <= high),
                   key=lambda r: float(r['base_max_C']))
        selected[best['run_name']] = best
    for name, row in selected.items():
        source = ROOT / 'runs' / name / 'meshed_height_mm.npy'
        yield resize(np.load(source, allow_pickle=False)), dict(
            id=f'edo_p{row["pair_index"]}', kind='benchmark', family='prior_edo_cfd',
            source=str(source.relative_to(ROOT)), prior_fin_volume_mm3=float(row['fin_volume_mm3']),
            prior_base_max_C=float(row['base_max_C']), prior_pressure_drop_Pa=float(row['pressure_drop_Pa']))
    source = ROOT / 'outputs/pattern256_20261208/learned_sequence/final_height_mm.npy'
    prior = json.loads(source.with_name('final_result.json').read_text(encoding='utf-8'))
    yield resize(np.load(source, allow_pickle=False)), dict(
        id='edo_learned_seq', kind='benchmark', family='prior_edo_cfd',
        source=str(source.relative_to(ROOT)), prior_base_max_C=prior['base_max_C'],
        prior_pressure_drop_Pa=prior['pressure_drop_Pa'])


def published():
    path = ROOT / 'data/mto2d_full_20261109'
    conditions = np.load(path / 'inp_paras_5666.npy')
    objective = np.load(path / 'meanT_5666.npy')
    power = np.load(path / 'dissP_5666.npy')
    designs = np.load(path / 'gamma_5666_half.npy', mmap_mode='r')
    # Use three local operating ranges, rank by original thermal objective,
    # and require the original dissipation limit and a high-fidelity raster.
    selections = []
    for velocity, limit, fluid in ((.045, 55, .50), (.060, 62.5, .50), (.075, 70, .50)):
        mask = ((abs(-conditions[:, 0] - velocity) <= .005) & (abs(conditions[:, 1] - limit) <= 5) &
                (abs(conditions[:, 2] - fluid) <= .10) & (power <= 1.02 * conditions[:, 1]))
        index = np.flatnonzero(mask)
        for idx in index[np.argsort(objective[index])]:
            half = designs[idx] < .5
            full = np.concatenate((half, half[:, ::-1]), axis=1).T
            coarse = full.reshape(RES, 16, RES, 8).mean(axis=(1, 3)) >= .5
            restoration = coarse.repeat(16, 0).repeat(8, 1)
            ious = [float((a & b).sum() / (a | b).sum()) for a, b in [(full, restoration), (~full, ~restoration)]]
            if min(ious) >= .85:
                selections.append((idx, coarse, ious, len(index)))
                break
    for idx, mask, ious, n in selections:
        for target_volume in (480, 612):
            h = int(np.clip(np.round(target_volume / (mask.sum() * PITCH**2)), 1, 10))
            yield mask.astype(np.uint8) * h, dict(
                id=f'mto_{idx}_v{target_volume}', kind='benchmark', family='published_mto_extrusion',
                source='https://huggingface.co/datasets/IDEALLab/MTO-2D',
                revision='72b4b00b5f1b5942537317214a4d8536c07fb5c8', source_row=int(idx), source_pool_size=int(n),
                original_case='2D water cooling; values below are original labels, not air CFD',
                original_mean_temperature_C=float(objective[idx]), original_fluid_dissipation_factor=float(power[idx]),
                original_conditions=conditions[idx].tolist(), solid_iou=ious[0], fluid_iou=ious[1],
                extrusion_height_mm=h, target_fin_volume_mm3=target_volume)


def size_search():
    axis = (np.arange(RES) + .5) * PITCH
    y, x = np.meshgrid(axis, axis, indexing='ij')
    for count in (5, 7, 9, 11):
        rows = np.floor((np.arange(count) + .5) * RES / count).astype(int)
        for thick in (1, 2):
            plate = np.zeros((RES, RES), np.uint8)
            for row in rows:
                plate[row:row + thick, :] = 1
            for height in (5, 8, 10):
                yield plate * height, dict(id=f'size_plate_n{count}_t{thick}_h{height}', kind='benchmark',
                                           family='size_optimized_plate', fin_count=count,
                                           thickness_mm=PITCH*thick, height_mm=height)
    # Streamwise ellipses. The published optimum was near void fraction 0.70
    # and aspect ratio 8.2 in that study's mixed-convection apparatus. Scan
    # analogous broad ranges here and select by our own air CFD outcomes.
    for n in (5, 7, 9):
        pitch = 18 / n
        for axis_ratio in (1.0, 1.5):
            mask = np.zeros_like(y, dtype=bool)
            minor_d = .56 * pitch / np.sqrt(axis_ratio)
            major_d = minor_d * axis_ratio
            for i in range(n):
                cx = 1 + (i + .5) * pitch
                for j in range(n - i % 2):
                    cy = 1 + (j + .5 + .5 * (i % 2)) * pitch
                    mask |= ((x - cx) / (major_d / 2))**2 + ((y - cy) / (minor_d / 2))**2 <= 1
            for height in (7, 10):
                yield mask.astype(np.uint8) * height, dict(id=f'size_pin_n{n}_r{int(axis_ratio*10)}_h{height}',
                      kind='benchmark', family='size_optimized_staggered_pins', pitch_mm=pitch,
                      diameter_x_mm=major_d, diameter_y_mm=minor_d, height_mm=height)


def main():
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else BENCHMARK_OUT
    seen = set()
    rows, maps = [], []
    for height, row in (*historical(), *published(), *size_search()):
        digest = hashlib.sha256(height.tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        row.update(index=len(rows), geometry_sha256=digest, fin_volume_mm3=float(height.sum() * PITCH**2),
                   height_max_mm=int(height.max()))
        rows.append(row)
        maps.append(height)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'grid.npz', cfd_height_mm=maps)
    (out / 'manifest.json').write_text(json.dumps(dict(
        rows=rows, cfd_grid='same 32×32 horizontal and 1 mm vertical mesh as VAE candidates',
        prior_edo_selection='Minimum previous Tmax within preselected pressure budgets and volume bands; rerun on common grid',
        published_selection='Original conditional temperature minima with power limit check (2% numerical tolerance) and both raster IoU >= 0.85',
        sizing_sources=['https://backend.orbit.dtu.dk/ws/files/146463945/Haertel_et_al_2018.pdf',
                        'https://doi.org/10.1016/j.expthermflusci.2013.05.005'],
        sizing_scope='Use same-case CFD sweep to select the best achievable family performance; adapt dimensions to study envelope'),
        indent=2), encoding='utf-8')
    from collections import Counter
    print(Counter(r['family'] for r in rows))


if __name__ == '__main__':
    main()
