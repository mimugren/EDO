"""Parametric 64x64 top-view height maps for three heat-sink families.

Rows are y, columns are x (the nominal flow direction). A nonzero pixel is a
solid column from the shared base to that height; 0 is the exposed base. These
are schematic training shapes, not CFD results or manufacturing guarantees.
"""
from __future__ import annotations

import numpy as np

SIDE = 64
MARGIN = 3
Y, X = np.mgrid[:SIDE, :SIDE].astype(np.float32)
DOMAIN = (X >= MARGIN) & (X < SIDE - MARGIN) & (Y >= MARGIN) & (Y < SIDE - MARGIN)
FAMILIES = ("rib_pin_hybrid", "v_angled_ribs", "herringbone_grooves")


def _height_field(rng: np.random.Generator, grid) -> tuple[np.ndarray, dict]:
    y, x, domain = grid
    height = float(rng.uniform(0.63, 0.95))
    x_slope = float(rng.uniform(-0.07, 0.07))
    y_slope = float(rng.uniform(-0.05, 0.05))
    field = np.clip(height * (1 + x_slope * (x - 31.5) / 28 + y_slope * (y - 31.5) / 28), 0, 1)
    return field, {"height": height, "height_x_slope": x_slope, "height_y_slope": y_slope}


def _hybrid(rng: np.random.Generator, grid) -> tuple[np.ndarray, dict]:
    y, x, domain = grid
    field, params = _height_field(rng, grid)
    n_ribs = int(rng.integers(3, 6))
    # Distribute the longitudinal walls evenly, then place pins between them.
    rib_centers = np.linspace(8.0, 55.0, n_ribs, dtype=np.float32)
    rib_half_width = float(rng.uniform(1.05, 1.65))
    pin_radius = float(rng.uniform(1.20, 1.85))
    pin_count = int(rng.integers(4, 8))
    shift = float(rng.uniform(-1.3, 1.3))
    ribs = np.zeros(x.shape, dtype=bool)
    pins = np.zeros_like(ribs)
    for y0 in rib_centers:
        ribs |= np.abs(y - y0) <= rib_half_width
    for row, (left, right) in enumerate(zip(rib_centers[:-1], rib_centers[1:])):
        y0 = float((left + right) / 2) + float(rng.uniform(-0.5, 0.5))
        x_centers = np.linspace(8.0, 55.0, pin_count) + (shift if row % 2 else -shift)
        for x0 in x_centers:
            x0 += float(rng.uniform(-0.35, 0.35))
            pins |= (x - x0) ** 2 + (y - y0) ** 2 <= pin_radius ** 2
    pin_ratio = float(rng.uniform(0.72, 1.0))
    h = np.maximum(np.where(ribs, field, 0), np.where(pins, field * pin_ratio, 0))
    params.update(rib_count=n_ribs, rib_width_pixels=2 * rib_half_width,
                  pin_count_per_channel=pin_count, pin_radius_pixels=pin_radius,
                  alternating_offset_pixels=shift, pin_height_ratio=pin_ratio)
    return np.where(domain, h, 0).astype(np.float32), params


def _chevrons(rng: np.random.Generator, grid) -> tuple[np.ndarray, dict]:
    y, x, domain = grid
    field, params = _height_field(rng, grid)
    count = int(rng.integers(4, 8))
    slope = float(rng.uniform(0.18, 0.38))
    half_width = float(rng.uniform(1.00, 1.65))
    sign = int(rng.choice([-1, 1]))
    center_y = float(rng.uniform(29.0, 34.0))
    # Each wall has a chevron ridge x=x0 +/- slope*|y-y0|. Fin geometry is
    # continuous, rather than random patches; clipping only removes edge parts.
    positions = np.linspace(9.0, 54.0, count)
    ridge = np.zeros(x.shape, dtype=bool)
    for x0 in positions:
        wall = x0 + sign * slope * np.abs(y - center_y)
        ridge |= np.abs(x - wall) <= half_width
    params.update(count=count, slope_x_per_y=slope, flow_orientation_sign=sign,
                  fin_width_pixels=2 * half_width, center_y_pixels=center_y)
    return np.where(domain & ridge, field, 0).astype(np.float32), params


def _herringbone(rng: np.random.Generator, grid) -> tuple[np.ndarray, dict]:
    y, x, domain = grid
    field, params = _height_field(rng, grid)
    n_ribs = int(rng.integers(4, 8))
    centers = np.linspace(7.0, 56.0, n_ribs)
    half_width = float(rng.uniform(1.8, 2.6))
    rib_mask = np.zeros(x.shape, dtype=bool)
    for y0 in centers:
        rib_mask |= np.abs(y - y0) <= half_width

    # Chevrons cut across the fins from above. The groove preserves a positive
    # height, so it remains connected at the base; there are no invented voids.
    groove_count = int(rng.integers(3, 6))
    groove_half_width = float(rng.uniform(0.9, 1.45))
    groove_slope = float(rng.uniform(0.25, 0.45))
    depth_fraction = float(rng.uniform(0.45, 0.82))
    sign = int(rng.choice([-1, 1]))
    center_y = float(rng.uniform(30.0, 33.0))
    groove_mask = np.zeros(x.shape, dtype=bool)
    for x0 in np.linspace(7.0, 56.0, groove_count):
        groove_line = x0 + sign * groove_slope * np.abs(y - center_y)
        groove_mask |= np.abs(x - groove_line) <= groove_half_width
    h = np.where(rib_mask, field, 0.0)
    h = np.where(groove_mask & rib_mask, h * (1.0 - depth_fraction), h)
    params.update(rib_count=n_ribs, rib_width_pixels=2 * half_width,
                  groove_count=groove_count, groove_width_pixels=2 * groove_half_width,
                  groove_slope_x_per_y=groove_slope, groove_depth_fraction=depth_fraction,
                  groove_flow_orientation_sign=sign, center_y_pixels=center_y)
    return np.where(domain, h, 0).astype(np.float32), params


def generate(family: str, rng: np.random.Generator, *, coordinates=None) -> tuple[np.ndarray, dict]:
    """Render at optional (y,x) sample coordinates in original 64-grid units."""
    if coordinates is None:
        grid = (Y, X, DOMAIN)
    else:
        y, x = coordinates
        grid = (y, x, (x >= MARGIN) & (x < SIDE - MARGIN) & (y >= MARGIN) & (y < SIDE - MARGIN))
    if family == "rib_pin_hybrid":
        return _hybrid(rng, grid)
    if family == "v_angled_ribs":
        return _chevrons(rng, grid)
    if family == "herringbone_grooves":
        return _herringbone(rng, grid)
    raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
