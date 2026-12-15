"""Read a solved upstream velocity plane and describe a candidate continuation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from summarize_basic_case import foam_field


def read_inlet(case: Path, x_boundary_mm: float, ny: int = 16) -> dict:
    """Area-average fluid velocities in y; z remains on the original mesh.

    `velocity` is [z, y, component] in m/s. Empty bins have NaN velocity.
    `areas_mm2` measures only the open part of each bin. Positions z_mm and
    z_edges_mm are heights above the base; x coordinates are in world mm.
    """
    case = Path(case)
    meta = json.loads((case / 'metadata.json').read_text(encoding='utf-8'))
    edges = {axis: np.asarray(values, dtype=float)
             for axis, values in meta['mesh']['cell_edges_mm'].items()}
    if ny <= 0 or not np.isfinite(x_boundary_mm):
        raise ValueError('Expected a positive number of y bins and finite boundary x')
    xe, ye, ze = (edges[k] for k in 'xyz')
    # Require a cell face: selecting an arbitrary mid-cell plane would sample
    # a control volume that extends downstream of the requested boundary.
    face = np.flatnonzero(np.isclose(xe, x_boundary_mm, rtol=0, atol=1e-6))
    if len(face) != 1 or face[0] == 0:
        raise ValueError('Requested x must be a mesh face with an upstream cell')
    xf = int(face[0]); sample_x = float((xe[xf-1] + xe[xf]) * .5)
    base_z = float(meta['geometry_mm']['base_max'][2])
    base = np.flatnonzero(np.isclose(ze, base_z, rtol=0, atol=1e-6))
    if len(base) != 1:
        raise ValueError('Base top must coincide with a z mesh face')
    zi = int(base[0]); z_edges = ze[zi:] - base_z
    times = [p for p in case.iterdir() if p.is_dir() and p.name.replace('.', '', 1).isdigit()
             and float(p.name) > 0 and (p/'fluid'/'U').is_file()]
    if not times:
        raise ValueError(f'No saved positive-time OpenFOAM velocity field in {case}')
    time = max(times, key=lambda p: float(p.name))
    count = meta['mesh']['expected_cells']['fluid']
    coords = foam_field(time / 'fluid' / 'C', count) * 1000.0
    mask = (coords[:, 0] >= xe[xf-1]) & (coords[:, 0] < xe[xf]) & (coords[:, 2] > base_z)
    yz = coords[mask, 1:]; speed = foam_field(time / 'fluid' / 'U', count)[mask]
    if not len(yz) or not np.isfinite(speed).all() or not np.allclose(coords[mask, 0], sample_x, atol=2e-5, rtol=0):
        raise ValueError('Expected a nonempty plane of aligned, finite velocity measurements')
    iy = np.searchsorted(ye, yz[:, 0], side='right') - 1
    iz = np.searchsorted(ze, yz[:, 1], side='right') - 1 - zi
    nz = len(z_edges)-1; native_ny = len(ye)-1
    if (iy < 0).any() or (iy >= native_ny).any() or (iz < 0).any() or (iz >= nz).any():
        raise ValueError('Fluid centres fall outside the plane geometry')
    if len(np.unique(iz * native_ny + iy)) != len(iy):
        raise ValueError('Duplicate native cells in upstream x plane')
    native = np.zeros((nz, native_ny, 3)); native[iz, iy] = speed
    open_cells = np.zeros((nz, native_ny)); open_cells[iz, iy] = 1
    target_y = np.linspace(ye[0], ye[-1], ny+1)
    # A native y bin can overlap multiple requested bins. Use the exact
    # interval overlap to preserve signed volume flow across the plane.
    overlap = np.maximum(0, np.minimum(ye[1:, None], target_y[None, 1:]) -
                         np.maximum(ye[:-1, None], target_y[None, :-1]))
    fluid_width = open_cells @ overlap
    binned_sum = np.einsum('zyc,yb->zbc', native, overlap)
    velocity = np.full_like(binned_sum, np.nan)
    np.divide(binned_sum, fluid_width[:, :, None], out=velocity, where=fluid_width[:, :, None]>0)
    area = fluid_width * np.diff(z_edges)[:, None]
    return {'velocity': velocity, 'areas_mm2': area, 'y_edges_mm': target_y, 'z_edges_mm': z_edges,
            'y_mm': (target_y[1:] + target_y[:-1]) / 2, 'z_mm': (z_edges[1:] + z_edges[:-1]) / 2,
            'sample_x_mm': sample_x, 'x_boundary_mm': float(x_boundary_mm), 'iteration': float(time.name),
            'source_case': str(case.resolve()), 'base_z_mm': base_z,
            'signed_flow_m3_s': float(np.nansum(velocity[:, :, 0]*area)*1e-6)}


FEATURE_NAMES = ('mean_height_over_duct', 'peak_blockage', 'lateral_height_variation',
                 'streamwise_height_variation', 'incoming_flux_intercepted', 'peak_incoming_flux_intercepted')


def tile_features(tile_mm: np.ndarray, inlet: dict) -> np.ndarray:
    """Candidate geometry and its vertical overlap with measured forward flow.

    The last two quantities describe how much of the *incoming* axial flux
    projects into each solid profile (average and maximum across x). They
    are geometric descriptors, not predicted flow losses or thermal scores.
    """
    h = np.asarray(tile_mm, dtype=float)
    z = np.asarray(inlet['z_edges_mm'], dtype=float)
    y = np.asarray(inlet['y_edges_mm'], dtype=float)
    area = np.asarray(inlet['areas_mm2'], dtype=float)
    u = np.asarray(inlet['velocity'], dtype=float)
    if h.ndim != 2 or min(h.shape) < 1 or h.shape[0] != len(y)-1 or not np.isfinite(h).all():
        raise ValueError('Expected finite tile heights indexed [inlet y, tile x]')
    if np.min(h)<0 or np.max(h)>z[-1] or z[0]!=0 or area.shape!=(len(z)-1, len(y)-1) or u.shape!=(*area.shape, 3):
        raise ValueError('Tile or inlet incompatible with duct geometry')
    axial_flux = np.where(area>0, np.maximum(0, u[:, :, 0])*area, 0)
    total_flux = axial_flux.sum()
    if not np.isfinite(total_flux) or total_flux <= 0:
        raise ValueError('No positive incoming flux on the sampled plane')
    dz = np.diff(z); dy = np.diff(y); height = z[-1]
    frac = np.clip((h[None, :, :] - z[:-1, None, None]) / dz[:, None, None], 0, 1)
    intercepted = np.einsum('zy,zyx->x', axial_flux, frac) / total_flux
    blockage = np.average(h, axis=0, weights=dy) / height
    lateral = np.abs(np.diff(h, axis=0)).mean() / height if h.shape[0]>1 else 0.
    streamwise = np.abs(np.diff(h, axis=1)).mean() / height if h.shape[1]>1 else 0.
    return np.array([blockage.mean(), blockage.max(), lateral, streamwise,
                     intercepted.mean(), intercepted.max()])
