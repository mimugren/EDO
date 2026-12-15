"""Rasterize the original Alpha Novatech STEP fin faces onto common CFD grids."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.path import Path as Polygon


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/vae_external_benchmarks_20261209'
SOURCES = BASE / 'sources'
sys.path.insert(0, str(ROOT / '.tools/cad-reader'))
import gmsh  # noqa: E402


def top_faces(source):
    gmsh.clear()
    gmsh.model.add(source.stem)
    [(dim, solid)] = gmsh.model.occ.importShapes(str(source))
    if dim != 3:
        raise ValueError(f'{source.name} does not contain a single solid')
    gmsh.model.occ.synchronize()
    bbox = np.array(gmsh.model.occ.getBoundingBox(3, solid)).reshape(2, 3)
    lengths = np.round(bbox[1] - bbox[0], 5)
    height_axis = int(lengths.argmin())
    horizontal = [axis for axis in range(3) if axis != height_axis]
    total_height = lengths[height_axis]
    if not (np.all(lengths[horizontal] == 19) and total_height in (10, 12)):
        raise ValueError(f'Unexpected STEP geometry envelope: {bbox}')
    polygons = []
    area = 0.0
    for _, face in gmsh.model.getBoundary([(3, solid)], oriented=False):
        bounds = np.array(gmsh.model.occ.getBoundingBox(2, face)).reshape(2, 3)
        if not np.allclose(bounds[:, height_axis], bbox[1, height_axis], atol=1e-5):
            continue
        loops, nested_edges = gmsh.model.occ.getCurveLoops(face)
        if len(loops) != 1:
            raise ValueError(f'Expected a single outline at fin tip, got {len(loops)}')
        points = []
        for edge in nested_edges[0]:
            low, high = gmsh.model.getParametrizationBounds(1, int(edge))
            params = np.linspace(low.item(), high.item(), 32)
            points.append(gmsh.model.getValue(1, int(edge), params).reshape(-1, 3)[:, horizontal])
        points = np.unique(np.round(np.concatenate(points), decimals=9), axis=0)
        center = points.mean(axis=0)
        theta = np.arctan2(*(points - center).T[::-1])
        polygons.append(points[theta.argsort()])
        area += gmsh.model.occ.getMass(2, face)
    if not polygons:
        raise ValueError(f'No fins found in {source.name}')
    spans = np.mean([np.ptp(p, axis=0) for p in polygons], axis=0)
    # Align the long direction of each oblong fin with the streamwise x-axis.
    orientation = int(spans[1] > spans[0])
    if orientation:
        polygons = [p[:, ::-1] for p in polygons]
    return polygons, int(total_height - 2), area, f'cad_{"xyz"[horizontal[orientation]]}', bbox


def raster(polygons, resolution):
    supersample = resolution * 16
    axis = (np.arange(supersample) + .5) * 20 / supersample - 10
    mask = np.zeros((supersample, supersample), dtype=bool)
    for polygon in polygons:
        lo, hi = polygon.min(axis=0), polygon.max(axis=0)
        xi, yi = [np.flatnonzero((axis >= a) & (axis <= b)) for a, b in zip(lo, hi)]
        x, y = np.meshgrid(axis[xi], axis[yi])
        closed = np.vstack((polygon, polygon[0]))
        occupied = Polygon(closed).contains_points(np.column_stack((x.ravel(), y.ravel())))
        mask[np.ix_(yi, xi)] |= occupied.reshape(x.shape)
    coverage = mask.reshape(resolution, 16, resolution, 16).mean(axis=(1, 3))
    grid = coverage >= .5
    restored = grid.repeat(16, 0).repeat(16, 1)
    return grid, float((mask & restored).sum() / (mask | restored).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--resolution', type=int, choices=(32, 64, 128), required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    rows, maps = [], []
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    try:
        for source in sorted(SOURCES.glob('*.step')):
            model = source.stem.removesuffix('stp')
            polygons, height, area, direction, bbox = top_faces(source)
            mask, iou = raster(polygons, args.resolution)
            grid = mask.astype(np.uint8) * height
            actual = float(mask.sum() * (20 / args.resolution)**2)
            row = dict(id=f'alpha_{model.replace("-", "_")}', kind='benchmark', family='alpha_external_cad',
                       index=len(rows), fin_height_mm=height, fin_volume_mm3=actual*height,
                       cad_fin_volume_mm3=area*height, raster_area_error_pct=100*(actual/area-1),
                       raster_solid_iou=iou, source_fin_count=len(polygons),
                       source_cad_bbox_mm=bbox.tolist(), cad_streamwise_axis=direction,
                       resolution=args.resolution, source_cad=str(source.relative_to(ROOT)),
                       source_archive=f'https://www.alphanovatech.com/dxf/{source.stem}.zip',
                       source_archive_sha256=hashlib.sha256(source.with_suffix('.zip').read_bytes()).hexdigest(),
                       geometry_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
                       datasheet=('https://www.alphanovatech.com/dxf/UB.pdf#page=5' if model.startswith('ub')
                                  else 'https://www.alphanovatech.com/dxf/LPD.pdf#page=4'))
            print(model, f'{len(polygons)} fins, IoU {iou:.3f}, area error {row["raster_area_error_pct"]:.1f}%', flush=True)
            rows.append(row)
            maps.append(grid)
    finally:
        gmsh.finalize()
    if len(rows) != 4:
        raise ValueError(f'Expected four manufacturer STEP models, found {len(rows)}')
    out.mkdir(parents=True)
    (out / 'manifest.json').write_text(json.dumps(dict(rows=rows, geometry_scope=
        'Original STEP fin-tip outlines with the native 19 mm footprint centered on the common project base; '
        'oblong fins aligned with the stream; 16x16 area sampling per CFD pixel and majority occupancy.'),
        indent=2), encoding='utf-8')
    np.savez_compressed(out / 'grid.npz', cfd_height_mm=maps)


if __name__ == '__main__':
    main()
