"""Decode a 20×20 VAE latent grid and build same-grid conventional controls."""

import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from statistics import NormalDist

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODE = HERE / 'share/code25'
CHECKPOINT = HERE / 'share/results25/train_c3/proposed_s0.pt'
N = 20
RES = 32
PITCH = 20 / RES


def decode_grid():
    torch.set_num_threads(4)
    # Import the exact training architecture through the script's own CLI.
    old_cwd, argv = Path.cwd(), sys.argv[:]
    try:
        os.chdir(CODE)
        sys.argv = [str(CODE / '20_train.py'), '--latent', '64', '--tag', 'train_c3']
        training = runpy.run_path(str(CODE / '20_train.py'))
    finally:
        os.chdir(old_cwd)
        sys.argv = argv
    model = training['VAE'](64).cpu()
    model.load_state_dict(torch.load(CHECKPOINT, map_location='cpu', weights_only=True))
    model.eval()

    quantiles = np.array([NormalDist().inv_cdf((i + .5) / N) for i in range(N)])
    # Draw a power-of-two Sobol block, then take the first 400 points.
    u = torch.quasirandom.SobolEngine(62, scramble=True, seed=1209).draw_base2(9)[:N*N]
    z = torch.empty((N*N, 64))
    z[:, 0] = torch.from_numpy(np.tile(quantiles, N))
    z[:, 1] = torch.from_numpy(np.repeat(quantiles, N))
    z[:, 2:] = (2 * u.clamp(1e-6, 1 - 1e-6) - 1).erfinv() * np.sqrt(2)
    with torch.inference_mode():
        decoded = torch.cat([model.decode(batch)[:, 0].cpu() for batch in z.split(32)])
    native_mm = torch.round(decoded * 20).numpy().astype(np.uint8) * .5
    block_mean = native_mm.reshape(-1, RES, 2, RES, 2).mean(axis=(2, 4))
    meshed_mm = np.floor(block_mean + .5).astype(np.uint8)
    return z.numpy(), native_mm, meshed_mm, quantiles


def conventional_masks():
    axis = (np.arange(RES) + .5) * PITCH
    y, x = np.meshgrid(axis, axis, indexing='ij')
    for count in (4, 5, 6, 7, 8):
        for width in (1.25, 1.875, 2.5):
            centers = (np.arange(count) + .5) * 20 / count
            mask = (np.min(abs(y[..., None] - centers), axis=-1) < width / 2) & (x >= 1) & (x <= 19)
            yield 'parallel_plate', mask, dict(fin_count=count, thickness_mm=width, length_mm=18)

    for family in ('inline_circular', 'staggered_circular', 'staggered_elliptic'):
        for count in (4, 5, 6):
            pitch = 18 / count
            for short_d in (.45*pitch, .55*pitch, .65*pitch):
                long_d = short_d * (1.4 if family == 'staggered_elliptic' else 1)
                mask = np.zeros_like(y, dtype=bool)
                pins = 0
                for row in range(count):
                    cx = 1 + (row + .5) * pitch
                    offset = .5 if row % 2 and family != 'inline_circular' else 0
                    for col in range(count):
                        cy = 1 + (col + .5 + offset) * pitch
                        if cy + short_d / 2 <= 19:
                            mask |= ((x - cx) / (long_d / 2))**2 + ((y - cy) / (short_d / 2))**2 <= 1
                            pins += 1
                yield family, mask, dict(pin_count=pins, pitch_mm=pitch, diameter_x_mm=long_d, diameter_y_mm=short_d)


def baseline_grid(volumes):
    controls = []
    grid = []
    candidates = list(conventional_masks())
    targets = np.percentile(volumes, [25, 50, 75])
    for quantile, target in zip((25, 50, 75), targets):
        for family in dict.fromkeys(family for family, _, _ in candidates):
            _, _, mask, dimensions, height = min((
                (abs(mask.sum() * PITCH**2 * height - target), abs(height - 5), mask, dimensions, height)
                for name, mask, dimensions in candidates if name == family
                for height in range(3, 9)
            ), key=lambda row: row[:2])
            h = mask.astype(np.uint8) * height
            controls.append(dict(id=f'{family}_q{quantile}', kind='conventional', family=family,
                                 target_fin_volume_mm3=target, fin_height_mm=height, **dimensions))
            grid.append(h)
    return np.array(grid), controls


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Usage: prepare_cfd_grid.py OUTPUT_DIRECTORY')
    out = Path(sys.argv[1]).resolve()
    heights = decode_grid()
    z, native, meshed, quantiles = heights
    controls, control_records = baseline_grid(meshed.sum(axis=(1, 2)) * PITCH**2)
    maps = np.concatenate([meshed, controls])
    rows = [dict(id=f'g{r+1:02d}c{c+1:02d}', kind='vae', row=r+1, column=c+1,
                 z0=float(z[r*N+c, 0]), z1=float(z[r*N+c, 1])) for r in range(N) for c in range(N)]
    rows += control_records
    for i, (row, h) in enumerate(zip(rows, maps, strict=True)):
        row.update(index=i, fin_volume_mm3=float(h.sum() * PITCH**2), height_max_mm=int(h.max()),
                   footprint_fraction=float(np.count_nonzero(h) / h.size),
                   geometry_sha256=hashlib.sha256(h.tobytes()).hexdigest())
        if i < N*N:
            row['native_fin_volume_mm3'] = float(native[i].sum() * (20 / 64)**2)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'grid.npz', latent=z, native_height_mm=native, cfd_height_mm=maps)
    manifest = dict(checkpoint=str(CHECKPOINT.relative_to(ROOT)),
                    checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
                    grid_shape=[N, N], axis_quantiles=quantiles.tolist(),
                    generation='C3 proposed seed 0, CPU; z0 and z1 normal quantile grid, z2-z63 scrambled Sobol normals',
                    conversion='64x64 height quantized at 0.5 mm; average 2x2 blocks, then round half-up to 1 mm',
                    controls='Geometries adapted to 20 mm footprint and candidate volume quartiles, selected by volume error before CFD',
                    rows=rows)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mosaic = native.reshape(N, N, 64, 64).transpose(0, 2, 1, 3).reshape(N*64, N*64)
    fig, ax = plt.subplots(figsize=(13, 13), layout='constrained')
    img = ax.imshow(mosaic, cmap='viridis', vmin=0, vmax=10, interpolation='nearest')
    starts = np.arange(N) * 64 - .5
    ax.set(xticks=starts+32, yticks=starts+32, xticklabels=range(1, N+1), yticklabels=range(1, N+1),
           xlabel='Grid column (z0)', ylabel='Grid row (z1)', title='400 C3 VAE fin heightmaps')
    ax.set_xticks(starts, minor=True)
    ax.set_yticks(starts, minor=True)
    ax.grid(which='minor', color='white', linewidth=.35)
    fig.colorbar(img, ax=ax, label='Fin height [mm]', shrink=.75)
    fig.savefig(out / 'heightmap_grid.png', dpi=170)
    print(f'{len(rows)} shapes; {len({r["geometry_sha256"] for r in rows})} unique CFD grids; candidate volume quartiles '
          f'{np.percentile(meshed.sum(axis=(1, 2)) * PITCH**2, [25, 50, 75])}')


if __name__ == '__main__':
    main()
