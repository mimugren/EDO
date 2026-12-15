"""Create labeled procedural heightmaps on CPU; does not train a model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

import dataset_families_a
import dataset_families_b

FAMILIES = (
    "straight_ribs", "curved_wavy_ribs", "segmented_ribs", "pin_array",
    "rib_pin_hybrid", "v_angled_ribs", "herringbone_grooves",
)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preview(maps: np.ndarray, records: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(FAMILIES), 5, figsize=(11, 15), constrained_layout=True)
    for row, family in enumerate(FAMILIES):
        family_records = [r for r in records if r["family"] == family]
        for col, rec in enumerate(family_records[:5]):
            ax = axes[row, col]
            img = ax.imshow(maps[rec["index"], 0], origin="lower", cmap="viridis",
                            vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f'#{rec["index"]}', fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(family.replace("_", "\n"), fontsize=9)
    fig.suptitle("Procedural heightmaps — first five per source family; +x flow right")
    fig.colorbar(img, ax=axes, label="Normalized height above base", shrink=0.8)
    fig.savefig(output, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory; never overwritten")
    parser.add_argument("--per-family", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    if args.per_family < 10:
        parser.error("--per-family must be at least 10 for train/validation/test splits")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    n = len(FAMILIES) * args.per_family
    maps = np.lib.format.open_memmap(out / "heightmaps.npy", mode="w+", dtype=np.float32,
                                     shape=(n, 1, 64, 64))
    labels = np.empty(n, dtype=np.int64)
    records = []
    map_hashes, png_hashes = set(), set()
    splits = {key: [] for key in ("train", "validation", "test")}
    master = np.random.default_rng(args.seed)
    for family_id, family in enumerate(FAMILIES):
        image_dir = out / "images" / family
        image_dir.mkdir(parents=True)
        group = []
        fn = dataset_families_a.generate if family_id < 4 else dataset_families_b.generate
        for local_index in range(args.per_family):
            index = family_id * args.per_family + local_index
            for _ in range(100):
                seed = int(master.integers(0, 2**32, dtype=np.uint64))
                h, params = fn(family, np.random.default_rng(seed))
                h = np.asarray(h, dtype=np.float32)
                if h.shape != (64, 64) or not np.isfinite(h).all() or h.min() < 0 or h.max() > 1:
                    raise ValueError(f"Invalid heightmap for {family} at seed {seed}")
                if h.max() <= 0:
                    continue
                pixels = np.rint(h * 255).astype(np.uint8)
                map_digest = hashlib.sha256(h.tobytes()).hexdigest()
                pixel_digest = hashlib.sha256(pixels.tobytes()).hexdigest()
                if map_digest not in map_hashes and pixel_digest not in png_hashes:
                    break
            else:
                raise RuntimeError(f"Could not produce a unique sample in {family}")
            map_hashes.add(map_digest)
            png_hashes.add(pixel_digest)
            maps[index, 0] = h
            labels[index] = family_id
            relative_image = Path("images") / family / f"{local_index:04d}.png"
            Image.fromarray(pixels, mode="L").save(out / relative_image)
            records.append({"index": index, "label_id": family_id, "family": family,
                            "local_index": local_index, "image": relative_image.as_posix(),
                            "seed": seed, "parameters": params, "map_sha256": map_digest,
                            "png_pixels_sha256": pixel_digest, "mean_height": float(h.mean()),
                            "max_height": float(h.max()), "occupied_fraction_at_0_05": float((h >= 0.05).mean())})
            group.append(index)
        master.shuffle(group)
        n_train, n_val = int(args.per_family * 0.8), int(args.per_family * 0.1)
        splits["train"].extend(group[:n_train])
        splits["validation"].extend(group[n_train:n_train+n_val])
        splits["test"].extend(group[n_train+n_val:])
        maps.flush()
        print(f"{family}: {args.per_family} images", flush=True)
    np.save(out / "labels.npy", labels, allow_pickle=False)
    np.savez(out / "splits.npz", **{name: np.asarray(indices, dtype=np.int64) for name, indices in splits.items()})
    split_by_index = {}
    for name, indices in splits.items():
        split_by_index.update({index: name for index in indices})
    with (out / "samples.jsonl").open("x", encoding="utf-8", newline="\n") as file:
        for rec in records:
            rec["split"] = split_by_index[rec["index"]]
            file.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    with (out / "labels.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["index", "image", "label_id", "family", "split", "seed"])
        writer.writeheader()
        writer.writerows({key: rec[key] for key in writer.fieldnames} for rec in records)
    scripts = [Path(__file__), Path(dataset_families_a.__file__), Path(dataset_families_b.__file__)]
    manifest = {"description": "Procedural labeled heightmaps; labels indicate generation rule, not verified performance or manufacturing feasibility.",
                "shape": [n, 1, 64, 64], "dtype": "float32", "range": [0, 1],
                "representation": "height from base; 0 is no added solid; row=y, column=x, +x is right",
                "png_representation": "8-bit grayscale round(height*255); PNG row 0 corresponds to heightmap row 0",
                "classes": [{"id": i, "name": family, "count": args.per_family} for i, family in enumerate(FAMILIES)],
                "splits": {name: len(indices) for name, indices in splits.items()},
                "seed": args.seed, "unique_float_maps": len(map_hashes), "unique_8bit_images": len(png_hashes),
                "heightmaps_file_sha256": file_hash(out / "heightmaps.npy"),
                "script_sha256": {p.name: file_hash(p) for p in scripts},
                "elapsed_seconds_before_preview": time.perf_counter()-started,
                "scope": "CPU procedural geometry only: no model training, CFD, BO, physical performance or manufacturing validation."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    preview(maps, records, out / "preview.png")
    print(f"Completed {n} labeled images: {out}", flush=True)


if __name__ == "__main__":
    main()
