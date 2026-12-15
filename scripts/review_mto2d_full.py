"""CPU-only audit of downloaded geometries and illustrative constant-height extrusion."""
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR'] = str(ROOT / '.tools/matplotlib')
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import inspect_mto2d as sample_review

DATA = ROOT / 'data/mto2d_full_20261109'
OUT = ROOT / 'outputs/mto2d_full_20261109'


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def quantiles(values):
    return np.quantile(values, [0, .05, .5, .95, 1]).tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x_raw = np.load(DATA / 'gamma_5666_half.npy', mmap_mode='r', allow_pickle=False)
    x = x_raw.reshape(5666, 256, 256)
    params = np.load(DATA / 'inp_paras_5666.npy', allow_pickle=False).reshape(5666, 3)
    hashes, mask_hashes, occupancy = [], [], []
    n_nonfinite = n_gray = n_outside = 0
    minimum, maximum = np.inf, -np.inf
    for i, row in enumerate(x):
        n_nonfinite += int((~np.isfinite(row)).sum())
        n_gray += int(((row > .05) & (row < .95)).sum())
        n_outside += int(((row < 0) | (row > 1)).sum())
        minimum, maximum = min(minimum, float(row.min())), max(maximum, float(row.max()))
        hashes.append(hashlib.sha256(row.tobytes()).hexdigest())
        fluid = row >= .5
        mask_hashes.append(hashlib.sha256(np.packbits(fluid).tobytes()).hexdigest())
        occupancy.append(float(fluid.mean()))
        if (i + 1) % 1000 == 0:
            print(f'Audited {i+1}/5666 shapes', flush=True)
    if n_nonfinite:
        raise ValueError('Non-finite geometry values')
    summary = {
        'source': json.loads((DATA / 'download_manifest.json').read_text()),
        'n_shapes': len(x), 'stored_shape': list(x_raw.shape), 'interpreted_half_shape': list(x.shape),
        'dtype': str(x.dtype), 'value_min_max': [minimum, maximum],
        'nonfinite_count': n_nonfinite, 'outside_0_1_count': n_outside,
        'gray_fraction_between_0_05_and_0_95': n_gray / x.size,
        'exact_unique_arrays': len(set(hashes)), 'unique_binary_masks_at_0_5': len(set(mask_hashes)),
        'fluid_pixel_fraction_min_p5_median_p95_max': quantiles(occupancy),
        'parameter_min': params.min(0).tolist(), 'parameter_max': params.max(0).tolist(),
    }
    write(OUT / 'full_audit.json', summary)
    np.savez(OUT / 'all_shape_features.npz', fluid_fraction=occupancy)

    # Reuse the explicitly sample-scoped comparison and gallery implementation.
    sample_dir = OUT / 'sample_review_inputs'
    sample_dir.mkdir(exist_ok=True)
    ids = np.sort(np.random.default_rng(20261109).choice(len(x), 128, replace=False))
    np.save(sample_dir / 'sample_indices.npy', ids)
    np.save(sample_dir / 'gamma_sample.npy', x[ids])
    for name in ('inp_paras_5666.npy', 'meanT_5666.npy', 'dissP_5666.npy', 'index_5666.npy'):
        shutil.copyfile(DATA / name, sample_dir / name)
    write(sample_dir / 'download_manifest.json', {
        'source': summary['source']['source'], 'revision': summary['source']['revision'],
        'all_geometry_rows_downloaded': True, 'sample_count_for_pairwise_analysis': 128,
        'sampling': 'Uniform without replacement, numpy default_rng seed 20261109',
    })
    sample_review.DATA, sample_review.OUT = sample_dir, OUT
    sample_review.analyze()

    # Three samples at low, middle and high fluid-fraction conditions, from the random subset.
    sorted_ids = ids[np.argsort(params[ids, 2])]
    selected = sorted_ids[[12, 64, 115]]
    size = 128
    pixel = (np.arange(size) + .5) * 20 / size
    xx, yy = np.meshgrid(pixel, pixel)
    heights = []
    fig = plt.figure(figsize=(12, 7.5), layout='constrained')
    for col, idx in enumerate(selected):
        solid = x[idx] < .5
        full_solid = np.concatenate([solid, solid[:, ::-1]], axis=1)
        yi = np.floor((np.arange(size) + .5) * full_solid.shape[0] / size).astype(int)
        xi = np.floor((np.arange(size) + .5) * full_solid.shape[1] / size).astype(int)
        height = full_solid[np.ix_(yi, xi)].astype(np.float32) * 10
        heights.append(height)
        ax = fig.add_subplot(2, 3, col + 1)
        ax.imshow(full_solid, cmap='Greys', vmin=0, vmax=1, extent=(0, 20, 0, 20), interpolation='nearest')
        ax.set(title=f'원본 row {idx} · 고체 면적 {solid.mean()*100:.1f}%', xlabel='mm', ylabel='mm')
        ax3 = fig.add_subplot(2, 3, col + 4, projection='3d')
        # Mesh-cell bars preserve flat binary tops and vertical walls; downsample only rendering.
        render = height[::2, ::2]
        pitch = 20 / render.shape[0]
        rr, cc = np.nonzero(render)
        ax3.bar3d(0, 0, 0, 20, 20, 2, color='#a9b9c6', shade=True, linewidth=0)
        ax3.bar3d(cc*pitch, (render.shape[0]-1-rr)*pitch, np.full(len(rr), 2), pitch, pitch, render[rr, cc], color='#4e8ba1', shade=True, linewidth=0)
        ax3.set(xlim=(0, 20), ylim=(0, 20), zlim=(0, 13), xlabel='x [mm]', ylabel='y [mm]', zlabel='z [mm]')
        ax3.set_box_aspect((20, 20, 13))
        ax3.view_init(elev=36, azim=-60)
    fig.suptitle('고체 영역에 높이 부여 · 바닥판 2 mm + 돌출 높이 10 mm\n20×20 mm 영역에 맞춘 예시, CFD 미실행 · 3D 그림만 64×64로 표시')
    fig.savefig(OUT / 'extruded_height_examples.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    np.savez(OUT / 'extruded_height_examples.npz', source_row_indices=selected, height_mm=np.asarray(heights), normalized_height=np.asarray(heights)/10)
    write(OUT / 'height_mapping.json', {
        'source_row_indices': selected.tolist(), 'rule': 'h=10 mm if gamma<0.5; h=0 otherwise. Add a continuous 2 mm base.',
        'full_footprint_mm': [20, 20], 'stored_heightmap_resolution': [128, 128],
        'symmetry': 'Mirror the supplied left half before mapping onto the square footprint.',
        'resampling': 'Nearest-neighbor pixel-center sampling; thin features can be lost. Source arrays retained unchanged.',
        '3d_plot_resolution_only': [64, 64], 'purpose': 'Illustrative geometry conversion; no CFD or model training performed.',
        'source_objectives_apply_to_extruded_shapes': False,
    })
    print('Full audit, sample comparisons and extrusion examples complete.', flush=True)


if __name__ == '__main__':
    main()
