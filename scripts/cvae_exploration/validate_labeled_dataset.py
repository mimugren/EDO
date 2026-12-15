"""Verify labeled heightmap files without training or running CFD."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    root = args.directory
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (root / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    maps = np.load(root / "heightmaps.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(root / "labels.npy", allow_pickle=False)
    with np.load(root / "splits.npz", allow_pickle=False) as data:
        splits = {key: data[key] for key in ("train", "validation", "test")}
    n = len(records)
    if tuple(maps.shape) != (n, 1, 64, 64) or labels.shape != (n,):
        raise ValueError("Unexpected array shape")
    flattened = np.concatenate(list(splits.values()))
    if len(flattened) != n or not np.array_equal(np.sort(flattened), np.arange(n)):
        raise ValueError("Splits overlap or do not cover the dataset")
    split_map = np.full(n, "", dtype="U10")
    for name, indices in splits.items():
        split_map[indices] = name
    totals = {entry["name"]: {"train": 0, "validation": 0, "test": 0} for entry in manifest["classes"]}
    unique_maps, unique_pngs = set(), set()
    herringbone_count = herringbone_visible = herringbone_quantized = 0
    yy, xx = np.mgrid[:64, :64]
    for index, rec in enumerate(records):
        if rec["index"] != index or rec["label_id"] != int(labels[index]) or rec["split"] != split_map[index]:
            raise ValueError(f"Label, row, or split mismatch at index {index}")
        if manifest["classes"][int(labels[index])]["name"] != rec["family"]:
            raise ValueError(f"Class mismatch at index {index}")
        h = np.asarray(maps[index, 0])
        if not np.isfinite(h).all() or h.min() < 0 or h.max() > 1 or h.max() <= 0:
            raise ValueError(f"Invalid map at index {index}")
        expected = np.rint(h * 255).astype(np.uint8)
        with Image.open(root / rec["image"]) as image:
            actual = np.asarray(image.convert("L"))
        if not np.array_equal(expected, actual):
            raise ValueError(f"PNG does not match heightmap at index {index}")
        mh, ph = hashlib.sha256(h.tobytes()).hexdigest(), hashlib.sha256(actual.tobytes()).hexdigest()
        if mh != rec["map_sha256"] or ph != rec["png_pixels_sha256"]:
            raise ValueError(f"Hash mismatch at index {index}")
        if mh in unique_maps or ph in unique_pngs:
            raise ValueError(f"Exact duplicate at index {index}")
        unique_maps.add(mh)
        unique_pngs.add(ph)
        totals[rec["family"]][rec["split"]] += 1
        if rec["family"] == "herringbone_grooves":
            par = rec["parameters"]
            field = np.clip(par["height"] * (1 + par["height_x_slope"] * (xx-31.5)/28 +
                                            par["height_y_slope"] * (yy-31.5)/28), 0, 1)
            solid = h > 0
            lower = solid & (h < field * (1 - 0.5 * par["groove_depth_fraction"]))
            herringbone_count += 1
            herringbone_visible += int(lower.any())
            # Illustrative 10 mm height / 0.5 mm bins; not an actual mesh or CFD.
            herringbone_quantized += int(np.any(lower & (np.rint(field*20) > np.rint(h*20))))
    report = {"status": "passed", "samples": n, "class_split_counts": totals,
              "unique_float_maps": len(unique_maps), "unique_8bit_pixel_arrays": len(unique_pngs),
              "png_array_and_label_consistency": "passed", "split_coverage_no_overlap": "passed",
              "herringbone_samples": herringbone_count, "herringbone_with_lowered_solid": herringbone_visible,
              "herringbone_with_at_least_one_lowered_pixel_in_example_0_5mm_bins": herringbone_quantized,
              "quantization_note": "Uses an illustrative maximum height of 10 mm and 0.5 mm bins; does not validate CFD mesh or manufacturing.",
              "limitations": "Exact hashes do not test near duplicates; procedural source labels do not prove physical performance or new-class generalization."}
    (root / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
