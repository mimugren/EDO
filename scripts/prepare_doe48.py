"""Freeze 48 geometry-only DOE points, preserving the previous 10 CFD cases."""
import hashlib
import json
import os
from pathlib import Path
import shutil
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from make_heightmap_case import quantize_height, load_config
from prepare_cfd_pilot import descriptors
from pilot_gp import distances
from run_pipeline import save, utc

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'outputs/cfd10_1000_20261109'
OUT = ROOT / 'outputs/doe48_1000_20261110'


def main():
    if OUT.exists():
        raise FileExistsError('Preserve frozen DOE; do not reselect it.')
    old = json.loads((OLD / 'manifest.json').read_text())
    pairs = Path(old['pairs'])
    records = [json.loads(line) for line in (pairs / 'index.jsonl').read_text().splitlines()]
    raw_z = np.load(pairs / 'z.npy')
    z = raw_z.astype(float)
    pool = np.load(pairs / 'decoder_gated.npy', mmap_mode='r')
    transform = np.load(OLD / 'pool_latent_transform.npz')
    zs = (z - transform['mean']) / transform['scale'] / np.sqrt(z.shape[1])
    config = load_config(ROOT / 'configs/heightmap_openfoam.json')
    config['iterations'] = 1000
    families = list(old['family_counts'])
    old_ids = [r['pair_index'] for r in old['candidates']]
    if any(r['pair_index'] != i for i, r in enumerate(records)):
        raise ValueError('Pool row indices changed')
    shapes, hashes, volume, eligible = [], [], [], []
    for i, h in enumerate(pool):
        shape = quantize_height(h[0], config)
        shapes.append(shape)
        hashes.append(hashlib.sha256(shape.tobytes()).hexdigest())
        volume.append(float(shape.sum() * 400 / shape.size))
        eligible.append(bool(np.isfinite(h).all() and h.min() >= 0 and h.max() <= 1 and shape.max() > 0 and not np.any((h[0] > 0) & (shape == 0))))
    volume = np.asarray(volume)
    eligible = np.asarray(eligible)
    for r in old['candidates']:
        i = r['pair_index']
        saved = np.load(ROOT / 'runs' / r['run_name'] / 'meshed_height_mm.npy')
        if hashes[i] != r['meshed_shape_sha256'] or not np.array_equal(saved, shapes[i]):
            raise ValueError('Existing solved geometry no longer matches pool')
        if hashlib.sha256(raw_z[i].tobytes()).hexdigest() != r['z_sha256']:
            raise ValueError('Existing latent coordinate changed')
        old_config = json.loads(Path(r['config']).read_text())
        if {k: v for k, v in old_config.items() if k != 'pair_index'} != {k: v for k, v in config.items() if k != 'pair_index'}:
            raise ValueError('CFD conditions differ from the 10-case baseline')
    # Common absolute volume bins avoid defining 'small' differently per family.
    edges = np.quantile(volume[eligible], [1/3, 2/3])
    bins = np.searchsorted(edges, volume, side='right')
    selected = list(old_ids)
    used_hashes = {hashes[i] for i in old_ids + [2110]}
    annotations = {i: {'selection_role': 'reused_original', 'volume_bin': int(bins[i])} for i in old_ids}
    pool_family = np.array([r['source_family'] for r in records])
    for family in families:
        family_ids = np.flatnonzero((pool_family == family) & eligible)
        chosen = [i for i in selected if pool_family[i] == family]
        # Six dispersed points per family, including its existing observations.
        while len(chosen) < 6:
            available = np.array([i for i in family_ids if i not in selected and hashes[i] not in used_hashes])
            counts = np.bincount(bins[chosen], minlength=3)
            deficit = 2 - counts
            priority = max(deficit[b] for b in np.unique(bins[available]))
            candidates = available[deficit[bins[available]] == priority]
            d = distances(zs[candidates], zs[chosen]).min(axis=1)
            idx = int(candidates[np.argmax(d)])
            annotations[idx] = {'selection_role': 'volume_stratified_farthest', 'volume_bin': int(bins[idx]), 'nearest_existing_family_latent_distance': float(d.max())}
            selected.append(idx); chosen.append(idx); used_hashes.add(hashes[idx])
        # Two distinct local neighbors; choose under-represented volume bins first.
        broad = chosen.copy()
        paired = set()
        for _ in range(2):
            counts = np.bincount(bins[chosen], minlength=3)
            anchors = [i for i in broad if i not in paired]
            anchor = min(anchors, key=lambda i: (counts[bins[i]], i))
            available = np.array([i for i in family_ids if i not in selected and hashes[i] not in used_hashes and bins[i] == bins[anchor]])
            if not len(available):
                raise ValueError('No distinct neighbor within anchor volume bin')
            d = distances(zs[available], zs[[anchor]])[:, 0]
            idx = int(available[np.argmin(d)])
            annotations[idx] = {'selection_role': 'local_neighbor', 'anchor_pair_index': anchor, 'volume_bin': int(bins[idx]), 'anchor_latent_distance': float(d.min()), 'shape_rms_difference_mm': float(np.sqrt(np.mean((shapes[idx] - shapes[anchor])**2)))}
            selected.append(idx); chosen.append(idx); used_hashes.add(hashes[idx]); paired.add(anchor)
    if len(selected) != 48 or len({hashes[i] for i in selected}) != 48:
        raise ValueError('DOE must contain 48 unique solved-grid geometries')
    OUT.mkdir(); (OUT / 'configs').mkdir()
    candidates = []
    old_by_id = {r['pair_index']: r for r in old['candidates']}
    for seq, idx in enumerate(selected, 1):
        if idx in old_by_id:
            row = dict(old_by_id[idx])
        else:
            run = f'doe48_1000_20261110_{seq:02d}_p{idx}'
            path = OUT / 'configs' / f'{run}.json'
            save(path, {**config, 'pair_index': idx})
            row = {'pair_index': idx, 'family': records[idx]['source_family'], 'run_name': run, 'config': str(path),
                   'meshed_shape_sha256': hashes[idx], 'z_sha256': records[idx]['z_sha256'],
                   'decoder_shape_sha256': records[idx]['decoded_gated_sha256'], 'descriptors': descriptors(shapes[idx])}
        row.update(sequence=seq, reused=idx in old_by_id, **annotations[idx])
        candidates.append(row)
    np.save(OUT / 'selected_z.npy', z[selected])
    np.save(OUT / 'selected_meshed_height_mm.npy', np.array([shapes[i] for i in selected]))
    shutil.copyfile(OLD / 'pool_latent_transform.npz', OUT / 'pool_latent_transform.npz')
    diversity = {'families': 6, 'unique_meshed_shapes': 48, 'volume_bin_edges_mm3': edges.tolist(),
                 'family_volume_bin_counts': {f: np.bincount(bins[[i for i in selected if pool_family[i] == f]], minlength=3).tolist() for f in families}}
    manifest = {**old, 'batch': OUT.name, 'created_utc': utc(), 'status': 'frozen_before_38_new_CFD_outcomes',
                'selection': 'Original 10 preserved; 6 broad + 2 local neighbors per family. Greedy maximin standardized latent distance within common volume bins. Geometry-only selection from all 12000 frozen decoder outputs; source AE split is not a CFD evaluation split. Exclude pair 2110 and duplicate meshed geometries.',
                'family_counts': {f: 8 for f in families}, 'candidates': candidates, 'diversity': diversity,
                'old_manifest': str(OLD / 'manifest.json'), 'n_reused': 10, 'n_new': 38,
                'comparison_protocol': 'Freeze 10-point GP predictions of new 38 before CFD. Compare against leave-one-out predictions from all eligible DOE points on those same new cases; each target held out from its fit. Also report full DOE LOO. Model and hyperparameter grid unchanged.',
                'source_sha256': {name: hashlib.sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() for name in ('make_basic_case.py', 'make_heightmap_case.py', 'run_heightmap_cfd.py', 'pilot_gp.py', 'prepare_doe48.py')}}
    save(OUT / 'manifest.json', manifest)
    # Plot all 48 in family rows, preserving the selection and local pair identities.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(6, 8, figsize=(17, 13), layout='constrained')
    for rownum, family in enumerate(families):
        rows = [r for r in candidates if r['family'] == family]
        for ax, r in zip(axs[rownum], rows):
            ax.imshow(shapes[r['pair_index']], origin='lower', vmin=0, vmax=10, interpolation='nearest')
            role = 'OLD' if r['reused'] else ('NEAR' if r['selection_role'] == 'local_neighbor' else 'NEW')
            ax.set(title=f"#{r['pair_index']} {role}\nV={r['descriptors']['fin_volume_mm3']:.0f}", xticks=[], yticks=[])
        axs[rownum, 0].set_ylabel(family.replace('_', ' '))
    fig.suptitle('48 frozen DOE shapes: 10 reused + 38 new; each family 6 broad + 2 local; volume [mm3]')
    fig.savefig(OUT / 'selected_shapes.png', dpi=120); plt.close(fig)
    print(json.dumps({'output': str(OUT), 'n_new': 38, 'diversity': diversity}, indent=2))


if __name__ == '__main__':
    main()
