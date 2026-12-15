"""Procedural heightmap families for the initial labelled dataset.

Map indexing is [y, x]; positive x is the nominal flow direction. Each value
is normalized height above the base, not a physical dimension. Shapes here are
parameterized examples, not CFD predictions or manufacturing certifications.
"""
from __future__ import annotations

import numpy as np


FAMILIES = ("straight_ribs", "curved_wavy_ribs", "segmented_ribs", "pin_array")
_Y, _X = np.mgrid[0:64, 0:64].astype(np.float32)
_INTERIOR = (_X >= 4) & (_X < 60) & (_Y >= 4) & (_Y < 60)


def _rib_layout(rng: np.random.Generator) -> tuple[int, np.ndarray, float, float]:
    count = int(rng.integers(4, 8))
    centers = np.linspace(10.0, 53.0, count, dtype=np.float32)
    pitch = float(centers[1] - centers[0])
    width = float(rng.uniform(2.6, min(4.5, pitch * 0.64)))
    height = float(rng.uniform(0.50, 0.95))
    return count, centers, width, height


def _continuous_ribs(family: str, rng: np.random.Generator, grid) -> tuple[np.ndarray, dict]:
    y, x, interior = grid
    count, centers, width, height = _rib_layout(rng)
    slope = float(rng.uniform(-0.045, 0.045))
    phase = float(rng.uniform(-np.pi, np.pi))
    amplitude = float(rng.uniform(1.8, 3.3)) if family == "curved_wavy_ribs" else 0.0
    cycles = float(rng.uniform(0.65, 1.5)) if amplitude else 0.0
    displacement = slope * (x - 31.5) + amplitude * np.sin(2 * np.pi * cycles * (x - 4) / 56 + phase)
    result = np.zeros(x.shape, dtype=np.float32)
    rib_heights = np.clip(height * rng.uniform(0.91, 1.0, count), 0, 1)
    for center, local_height in zip(centers, rib_heights):
        mask = (np.abs(y - (center + displacement)) <= width / 2) & interior
        result[mask] = local_height
    return result, {"rib_count": count, "width_pixels": width, "height": height,
                    "slope": slope, "wave_amplitude_pixels": amplitude,
                    "wave_cycles": cycles, "wave_phase": phase}


def _segmented_ribs(rng: np.random.Generator, grid) -> tuple[np.ndarray, dict]:
    y, x, interior = grid
    count, centers, width, height = _rib_layout(rng)
    period = float(rng.uniform(14.5, 21.0))
    gap = float(rng.uniform(3.0, 5.0))
    staggered = bool(rng.integers(0, 2))
    start_phase = float(rng.uniform(0, period))
    result = np.zeros(x.shape, dtype=np.float32)
    number_segments = 0
    for row, center in enumerate(centers):
        shift = start_phase + (period * 0.5 if staggered and row % 2 else 0.0)
        first = 4.0 - shift
        for j in range(-1, 7):
            begin = max(4.0, first + j * period)
            end = min(60.0, first + j * period + period - gap)
            # Avoid tiny disconnected boundary remnants after clipping.
            if end - begin < 5.0:
                continue
            mask = (x >= begin) & (x < end) & (np.abs(y - center) <= width / 2) & interior
            result[mask] = float(np.clip(height * rng.uniform(0.92, 1.0), 0, 1))
            number_segments += 1
    return result, {"rib_rows": count, "segment_count": number_segments,
                    "width_pixels": width, "height": height,
                    "period_pixels": period, "gap_pixels": gap,
                    "staggered": staggered, "phase_pixels": start_phase}


def _pin_array(rng: np.random.Generator, grid) -> tuple[np.ndarray, dict]:
    y, x, interior = grid
    nx, ny = int(rng.integers(3, 7)), int(rng.integers(3, 7))
    xs = np.linspace(9.0, 54.0, nx)
    ys = np.linspace(9.0, 54.0, ny)
    rx, ry = float(rng.uniform(1.8, 3.1)), float(rng.uniform(1.8, 3.1))
    height = float(rng.uniform(0.5, 0.95))
    staggered = bool(rng.integers(0, 2))
    round_pins = bool(rng.integers(0, 2))
    result = np.zeros(x.shape, dtype=np.float32)
    for row, cy in enumerate(ys):
        for cx in xs:
            dx = float(rng.uniform(-0.7, 0.7)) + (1.7 if staggered and row % 2 else 0.0)
            dy = float(rng.uniform(-0.7, 0.7))
            u, v = (x - (cx + dx)) / rx, (y - (cy + dy)) / ry
            mask = (u * u + v * v <= 1.0) if round_pins else ((np.abs(u) <= 1.0) & (np.abs(v) <= 1.0))
            mask &= interior
            result[mask] = float(np.clip(height * rng.uniform(0.90, 1.0), 0, 1))
    return result, {"columns": nx, "rows": ny, "radius_x_pixels": rx,
                    "radius_y_pixels": ry, "height": height,
                    "staggered": staggered, "pin_cross_section": "ellipse" if round_pins else "rectangle"}


def generate(family: str, rng: np.random.Generator, *, coordinates=None) -> tuple[np.ndarray, dict]:
    """Render at optional (y,x) sample coordinates in original 64-grid units."""
    if coordinates is None:
        grid = (_Y, _X, _INTERIOR)
    else:
        y, x = coordinates
        grid = (y, x, (x >= 4) & (x < 60) & (y >= 4) & (y < 60))
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; choose from {FAMILIES}")
    if family in ("straight_ribs", "curved_wavy_ribs"):
        return _continuous_ribs(family, rng, grid)
    if family == "segmented_ribs":
        return _segmented_ribs(rng, grid)
    return _pin_array(rng, grid)
