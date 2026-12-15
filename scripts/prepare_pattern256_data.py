"""Re-render the original procedural seeds at native 256x256 sample centres."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from cvae_exploration import dataset_families_a as shapes_a, dataset_families_b as shapes_b


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/cvae_heightmaps_7classes_20261201"
OUT = ROOT / "outputs/pattern256_20261208/data"
AXIS = (np.arange(256, dtype=np.float32) + 0.5) / 4.0 - 0.5
COORDINATES = tuple(np.meshgrid(AXIS, AXIS, indexing="ij"))


def source_records():
    with (SOURCE / "samples.jsonl").open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def render(row, *, native=True):
    generator = shapes_a if row["family"] in shapes_a.FAMILIES else shapes_b
    rng = np.random.default_rng(row["seed"])
    return generator.generate(row["family"], rng, coordinates=COORDINATES if native else None)[0]


def as_uint8(height):
    return np.rint(255 * height).astype(np.uint8)


def seed_only(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    seed = rows[1003]
    assert seed["index"] == 1003 and seed["split"] == "test"
    if hashlib.sha256(render(seed, native=False).tobytes()).hexdigest() != seed["map_sha256"]:
        raise ValueError("Original #1003 failed 64x64 reproduction")
    height = render(seed)
    np.save(OUT / "seed_1003_height_mm.npy", height * np.float32(10))


def main():
    rows = source_records()
    seed_only(rows)
    assert len(rows) == 7000
    cache_path = OUT / "heightmaps_uint8.npy"
    temp_path = OUT / "heightmaps_in_progress.npy"
    if cache_path.exists():
        raise FileExistsError("A completed 256 heightmap cache already exists")
    original = np.load(SOURCE / "heightmaps.npy", mmap_mode="r", allow_pickle=False)
    with np.load(SOURCE / "splits.npz", allow_pickle=False) as original_splits:
        splits = {key: set(map(int, original_splits[key])) for key in original_splits.files}
    cache = np.lib.format.open_memmap(temp_path, mode="w+", dtype=np.uint8, shape=(len(rows), 256, 256))
    all_hashes = set()
    block_changed = []
    for i, row in enumerate(rows):
        if i != row["index"] or i not in splits[row["split"]]:
            raise ValueError(f"Source ID or split mismatch at {i}")
        low = render(row, native=False)
        if not np.array_equal(low, original[i, 0]) or hashlib.sha256(low.tobytes()).hexdigest() != row["map_sha256"]:
            raise ValueError(f"Original 64x64 seed failed at {i}")
        h = render(row)
        if h.shape != (256, 256) or not np.isfinite(h).all() or h.min() < 0 or h.max() > 1:
            raise ValueError(f"Invalid native geometry {i}")
        field = as_uint8(h)
        cache[i] = field
        all_hashes.add(hashlib.sha256(field.tobytes()).hexdigest())
        repeat = np.repeat(np.repeat(as_uint8(low), 4, axis=0), 4, axis=1)
        block_changed.append(int(np.count_nonzero(field != repeat)))
        if (i + 1) % 1000 == 0:
            cache.flush()
            print(f"Verified and rendered {i+1}/{len(rows)}", flush=True)
    cache.flush()
    del cache
    if min(block_changed) == 0:
        raise ValueError("Unexpected native geometry identical to the nearest-neighbour raster")
    os.replace(temp_path, cache_path)
    np.testing.assert_array_equal(np.load(cache_path, mmap_mode="r")[1003], as_uint8(render(rows[1003])))
    shutil.copyfile(SOURCE / "splits.npz", OUT / "splits.npz")
    shutil.copyfile(SOURCE / "labels.csv", OUT / "labels.csv")
    manifest = {"source": str(SOURCE), "resolution": [256, 256], "samples": len(rows),
                "file": cache_path.name, "axis_order": "original_source_id,y,x",
                "quantization": "round(255 * normalized height), physical height in mm = uint8 * 10/255",
                "xy_centres": "original 64-grid coordinate = (native_pixel + 0.5)/4 - 0.5",
                "native_render": "same source family and RNG seed; analytic geometry evaluated at sample centres",
                "splits": {k: len(v) for k, v in splits.items()},
                "bitwise_64_reproductions": len(rows), "distinct_native_hashes": len(all_hashes),
                "native_maps_different_from_nearest_neighbour": sum(n > 0 for n in block_changed),
                "minimum_changed_pixels_vs_nearest_neighbour": min(block_changed),
                "source_file_hashes": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in (SOURCE / "samples.jsonl", SOURCE / "splits.npz", Path(shapes_a.__file__),
                              Path(shapes_b.__file__), Path(__file__))}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
