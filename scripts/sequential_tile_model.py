"""Conditional next-tile retrieval for 16-row top-view heightmaps.

The training set provides geometry sequences. The incoming OpenFOAM velocity
plane reweights their continuations using a kinematic compatibility heuristic.
That heuristic is a proposal prior; CFD supplies all performance observations.
"""
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data/cvae_heightmaps_7classes_20261201"
ROWS = 16
WIDTH = 4
PITCH_MM = 20 / ROWS


def coarse_mm(raw):
    """Average each 4x4 footprint block, scale to 10 mm and round to 1 mm."""
    raw = np.asarray(raw)
    if raw.shape[-2:] != (64, 64):
        raise ValueError("Source maps must have shape (...,64,64)")
    blocks = raw.reshape(*raw.shape[:-2], ROWS, 4, ROWS, 4)
    return np.floor(10 * blocks.mean(axis=(-3, -1)) + 0.5).astype(np.uint8)


def load_source_mm(source_index, data=DATA):
    maps = np.load(Path(data) / "heightmaps.npy", mmap_mode="r")
    return coarse_mm(maps[source_index, 0])


def flow_intercept_fraction(tiles, inlet_u, z_mm):
    """Fraction of positive x-flux whose incoming direction meets a solid.

    Straight rays use the measured velocity at the entrance and visit the
    three free columns after the fixed seam. This does not model downstream
    acceleration, pressure, heating, or the actual streamline curvature.
    """
    u = np.asarray(inlet_u, dtype=float)
    if u.ndim != 3 or u.shape[1:] != (ROWS, 3):
        raise ValueError("Expected velocity [z,16,3], with NaN in solid cells")
    z = np.arange(len(u)) + 0.5 if z_mm is None else np.asarray(z_mm, dtype=float)
    if z.shape != (len(u),) or not np.isfinite(z).all() or np.any(np.diff(z) <= 0):
        raise ValueError("Expected increasing z cell centres above the base in mm")
    if len(z) < 2:
        raise ValueError("Need at least two vertical flow cells")
    valid = np.isfinite(u).all(axis=2) & (u[:, :, 0] > 1e-8)
    iz, iy = np.nonzero(valid)
    if not len(iz):
        raise ValueError("No forward inlet air flux")
    velocity = u[valid]
    flux = velocity[:, 0] * np.gradient(z)[iz]
    touched = np.zeros((len(tiles), len(iz)), dtype=bool)
    for col in range(1, WIDTH):
        # The observed face is immediately upstream of tile column zero.
        dx = (col + 0.5) * PITCH_MM
        x_velocity = velocity[:, 0]
        projected_y = (iy + 0.5) + (dx / PITCH_MM) * velocity[:, 1] / x_velocity
        projected_z = z[iz] + dx * velocity[:, 2] / x_velocity
        inside = (projected_y >= 0) & (projected_y < ROWS) & (projected_z >= 0)
        lateral = np.floor(np.clip(projected_y, 0, ROWS - 1)).astype(int)
        touched |= inside & (tiles[:, lateral, col] > projected_z)
    return np.sum(touched * flux, axis=1) / flux.sum()


class TileModel:
    def __init__(self, training_indices, maps_mm):
        self.training_indices = training_indices
        self.maps_mm = maps_mm

    @classmethod
    def fit(cls, data=DATA):
        """Fit an empirical sequence library from the original training IDs only."""
        directory = Path(data)
        with np.load(directory / "splits.npz") as splits:
            ids = np.sort(splits["train"])
        maps = np.load(directory / "heightmaps.npy", mmap_mode="r")
        coarse = np.empty((len(ids), ROWS, ROWS), dtype=np.uint8)
        for start in range(0, len(ids), 256):
            group = ids[start:start + 256]
            coarse[start:start + len(group)] = coarse_mm(maps[group, 0])
        return cls(ids, coarse)

    def propose(self, history_mm, inlet_u, n=8, *, z_mm=None):
        """Return diverse (16x4 tile in mm, source/conditioning metadata) pairs."""
        prefix = np.asarray(history_mm, dtype=np.float32)
        if prefix.ndim != 2 or prefix.shape[0] != ROWS:
            raise ValueError("Expected history [16, number of committed columns]")
        start = prefix.shape[1]
        if not 1 <= start <= ROWS - WIDTH or n < 1:
            raise ValueError("Expected a nonempty prefix with room for a 4-column tile")
        if not np.isfinite(prefix).all() or prefix.min() < 0 or prefix.max() > 10:
            raise ValueError("Prefix heights must be finite values in [0,10] mm")

        # Compare every committed column; additionally emphasize the local seam.
        distance = np.abs(self.maps_mm[:, :, :start] - prefix).mean(axis=(1, 2))
        seam = prefix[:, -1]
        source_tiles = self.maps_mm[:, :, start:start + WIDTH]
        seam_distance = np.abs(source_tiles[:, :, 0] - seam).mean(axis=1)
        geometry_cost = (distance + seam_distance) / 20
        pool = np.argsort(geometry_cost, kind="stable")[:max(512, 16*n)]
        tiles = source_tiles[pool].astype(np.float32)
        tiles[:, :, 0] = seam
        intercept = flow_intercept_fraction(tiles, inlet_u, z_mm)
        costs = geometry_cost[pool] + intercept
        ranked = np.argsort(costs, kind="stable")

        # Sample the high-ranked group without returning near-identical options.
        shortlist = ranked[:max(32, 6*n)]
        choices = []
        novelty = np.full(len(shortlist), np.inf)
        selected = 0
        while len(choices) < n:
            j = shortlist[selected]
            i = int(pool[j])
            meta = {
                "source_index": int(self.training_indices[i]),
                "source_start_col": start,
                "prefix_mae_mm": float(distance[i]),
                "left_seam_adjustment_mae_mm": float(seam_distance[i]),
                "intercepted_positive_flux_fraction_heuristic": float(intercept[j]),
                "proposal_cost": float(costs[j]),
            }
            tile = tiles[j].copy()
            choices.append((tile, meta))
            difference = np.abs(tiles[shortlist] - tile).mean(axis=(1, 2))
            novelty = np.minimum(novelty, difference)
            available = novelty > 1e-8
            if not available.any():
                break
            # With heights in mm, discount 0.035 cost units per mm of novelty.
            rank_cost = np.where(available, costs[shortlist] - 0.035*novelty, np.inf)
            selected = int(np.argmin(rank_cost))
        return choices
