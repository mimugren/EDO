"""Import a traceable numerical literature heightmap into the existing CFD grid."""
import hashlib
import json
from pathlib import Path
import numpy as np
from make_basic_case import generate as generate_baseline, write_text
from make_heightmap_case import mesh_dictionary, quantize_height, load_config as load_standard

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    c = json.loads(path.read_text(encoding='utf-8'))
    standard = load_standard(ROOT/'configs/heightmap_openfoam.json')
    required = (set(standard) - {'pairs', 'pair_index'}) | {'heightmap_npy', 'heightmap_sha256', 'source'}
    if set(c) != required or c['schema_version'] != 1 or c['iterations'] != 1000:
        raise ValueError('Unexpected external comparison configuration')
    for key in ('footprint_origin_mm', 'footprint_size_mm', 'vertical_cell_mm', 'upstream_cells', 'downstream_cells', 'pressure_max_iterations', 'require_pressure_target'):
        if c[key] != standard[key]:
            raise ValueError(f'External benchmark changed shared CFD setting: {key}')
    path = (ROOT/c['heightmap_npy']).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('External heightmap must be inside project')
    if hashlib.sha256(path.read_bytes()).hexdigest() != c['heightmap_sha256']:
        raise ValueError('Frozen source heightmap changed')
    return c


def generate(case, c):
    h = np.load(ROOT/c['heightmap_npy'], allow_pickle=False)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or h.shape[0] not in (64,128,256) or not np.isfinite(h).all() or h.min() < 0 or h.max() > 1:
        raise ValueError('Expected finite square heightmap at 64, 128 or 256 resolution')
    resolution=h.shape[0]
    mesh_h = quantize_height(h, c)
    if not mesh_h.any() or np.any((h > 0) & (mesh_h == 0)):
        raise ValueError('Height quantization erased occupied cells')
    meta = generate_baseline(case, 1, c['iterations'], False)
    text, edges = mesh_dictionary(c, h.shape[0])
    write_text(case, 'system/blockMeshDict', text)
    path = case/'system/fluid/fvSolution'
    write_text(case, 'system/fluid/fvSolution', path.read_text().replace('maxIter 100;', f'maxIter {c["pressure_max_iterations"]};'))
    path = case/'system/controlDict'
    write_text(case, 'system/controlDict', path.read_text().replace('purgeWrite 0;', 'purgeWrite 2;'))
    # Legacy filename is shared with the generic plotter; metadata identifies the true source.
    np.save(case/'decoded_heightmap.npy', h)
    np.save(case/'meshed_height_mm.npy', mesh_h)
    base_count = (len(edges['x'])-1)*resolution*round(2/c['vertical_cell_mm'])
    fin_count = int(np.rint(mesh_h/c['vertical_cell_mm']).sum())
    total = (len(edges['x'])-1)*resolution*(len(edges['z'])-1)
    counts = {'solid': base_count+fin_count, 'fluid': total-base_count-fin_count, 'total': total}
    v = float((h*c['maximum_extra_height_mm']).sum()*400/h.size)
    vm = float(mesh_h.sum()*400/h.size)
    meta['generator'] = 'edo.external_numerical_heightmap.v1'
    meta['model']['description'] = 'Traceable numerical footprint evaluated on the shared heated aluminium base in a closed air duct'
    meta['geometry_mm'] = {k:meta['geometry_mm'][k] for k in ('domain_min','domain_max','base_min','base_max')}
    meta['geometry_mm'].update(footprint_origin=c['footprint_origin_mm'], footprint_size=c['footprint_size_mm'], maximum_extra_height=c['maximum_extra_height_mm'], actual_meshed_max_extra_height=float(mesh_h.max()))
    meta['mesh'] = {'method': 'Shared Cartesian CHT grid; external footprint columns assigned using OpenFOAM cell centres',
                    'cell_edge_mm': c['vertical_cell_mm'], 'cell_edges_mm': edges, 'heightmap_pixel_mm': [20/resolution,20/resolution],
                    'vertical_cell_mm': c['vertical_cell_mm'], 'expected_cells': counts,
                    'height_rounding': 'nearest vertical cell, half upwards',
                    'max_height_quantization_error_mm': float(abs(mesh_h-h*c['maximum_extra_height_mm']).max()),
                    'decoded_fin_volume_mm3': v, 'meshed_fin_volume_mm3': vm, 'relative_fin_volume_change': (vm-v)/v}
    meta['geometry_source'] = {**c['source'], 'source_family': c['source'].get('source_family','MTO2D numerical source'), 'pair_index': c['source']['source_row'],
                              'source_description': 'Traceable numerical source adapted to the stated grid; see source conversion record',
                              'heightmap_sha256': c['heightmap_sha256'], 'has_latent_coordinate': False}
    meta['limitations'] = [c['source'].get('scope','Source is water-cooled 2D topology optimization; this is a new 3D air-CFD evaluation, not reproduction of reported paper performance'),
                           f'{resolution}x{resolution} plan grid and 0.5mm vertical grid; source-to-grid mask error recorded',
                           'External benchmark is evaluated directly; not added to the 48-point latent GP',
                           c['source'].get('volume_scope','Different fin volumes; no claim of superiority at equal material amount'),
                           'Steady laminar, no gravity or radiation, first-order upwind, no mesh independence']
    write_text(case, 'metadata.json', json.dumps(meta, indent=2))
    return meta
