"""Pack height maps and explicitly selected conditions for a CPU cVAE.

This utility prepares data only; it does not train a model or run CFD/BO.
Conditions are descriptive inputs, not guarantees about a generated shape.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _names(value: str) -> list[str]:
    names = [part.strip() for part in value.split(",")]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Condition names must be nonempty and unique")
    return names


def _indices(values: np.ndarray, n: int, name: str) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{name} indices must be a one-dimensional integer array")
    if np.any(values < 0) or np.any(values >= n):
        raise ValueError(f"{name} contains an out-of-range index")
    return values.astype(np.int64, copy=False)


def load_split(path: Path | None, n: int, seed: int) -> np.ndarray:
    if path is None:
        if n < 3:
            raise ValueError("At least three samples are needed for train/validation/test")
        indices = np.random.default_rng(seed).permutation(n)
        n_train = max(1, min(n - 2, int(n * 0.8)))
        n_val = max(1, min(n - n_train - 1, int(n * 0.1)))
        split = np.empty(n, dtype=np.int8)
        split[indices[:n_train]] = 0
        split[indices[n_train:n_train + n_val]] = 1
        split[indices[n_train + n_val:]] = 2
        return split
    with np.load(path, allow_pickle=False) as archive:
        if "split" in archive.files:
            split = np.asarray(archive["split"])
            if split.shape != (n,) or not np.issubdtype(split.dtype, np.integer):
                raise ValueError("split must be an integer vector with one value per map")
            if not np.isin(split, [0, 1, 2]).all():
                raise ValueError("split labels must be 0, 1, or 2")
            split = split.astype(np.int8, copy=False)
        else:
            required = ("train", "validation", "test")
            if not all(key in archive.files for key in required):
                raise ValueError("Split archive must contain split or train/validation/test")
            split = np.full(n, -1, dtype=np.int8)
            for label, name in enumerate(required):
                idx = _indices(archive[name], n, name)
                if np.unique(idx).size != idx.size or np.any(split[idx] != -1):
                    raise ValueError("Split indices contain duplicates or overlap")
                split[idx] = label
            if np.any(split == -1):
                raise ValueError("Split indices must cover all maps")
    if any(not np.any(split == label) for label in (0, 1, 2)):
        raise ValueError("All three splits must be nonempty")
    return split


def prepare(args: argparse.Namespace) -> None:
    maps = np.load(args.maps, allow_pickle=False, mmap_mode="r")
    if maps.ndim == 3:
        maps = maps[:, None, :, :]
    if maps.ndim != 4 or maps.shape[1] != 1 or maps.shape[0] < 3:
        raise ValueError("maps must have shape (N,H,W) or (N,1,H,W), with N >= 3")
    if maps.shape[2:] != (64, 64):
        raise ValueError("The current model expects 64x64 height maps")
    if maps.dtype.kind not in "iuf" or not np.isfinite(maps).all():
        raise ValueError("maps must contain finite numeric values")
    if np.any(maps < 0) or np.any(maps > 1):
        raise ValueError("maps must contain normalized heights in [0, 1]")
    n = len(maps)
    if args.conditions is not None:
        if not args.condition_names:
            raise ValueError("--condition-names is required with --conditions")
        names = _names(args.condition_names)
        conditions = np.load(args.conditions, allow_pickle=False)
        if conditions.ndim == 1:
            conditions = conditions[:, None]
        if conditions.ndim != 2 or conditions.shape != (n, len(names)):
            raise ValueError("conditions must have shape (N, number of condition names)")
    else:
        if args.condition_names:
            raise ValueError("--condition-names is only used with --conditions")
        names = _names(args.features)
        supported = {"mean_height", "max_height", "occupied_fraction"}
        if not set(names).issubset(supported):
            raise ValueError(f"Available map features: {', '.join(sorted(supported))}")
        if "occupied_fraction" in names and args.threshold is None:
            raise ValueError("occupied_fraction requires an explicit --threshold")
        if args.threshold is not None and not 0.0 < args.threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        feature_values = {
            "mean_height": lambda: maps.mean(axis=(1, 2, 3)),
            "max_height": lambda: maps.max(axis=(1, 2, 3)),
            "occupied_fraction": lambda: (maps >= args.threshold).mean(axis=(1, 2, 3)),
        }
        conditions = np.stack([feature_values[name]() for name in names], axis=1)
    if conditions.dtype.kind not in "iuf" or not np.isfinite(conditions).all():
        raise ValueError("conditions must contain finite numeric values")
    if np.any(np.abs(conditions) > np.finfo(np.float32).max):
        raise ValueError("conditions exceed the representable float32 range")
    # Conditions may be continuous or explicitly encoded by the user.  No category
    # semantics, physical units, or unknown class behavior is inferred here.
    split = load_split(args.splits, n, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez_compressed(output, maps=np.asarray(maps, dtype=np.float32),
                            conditions=np.asarray(conditions, dtype=np.float32),
                            split=split, condition_names=np.asarray(names, dtype=np.str_),
                            feature_threshold=np.asarray(args.threshold if
                                args.features and "occupied_fraction" in names else np.nan))
    print(f"Prepared {n} maps, {len(names)} conditions and split counts "
          f"{[int(np.sum(split == i)) for i in range(3)]}: {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, required=True, help="Numpy .npy height maps")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--conditions", type=Path, help="Explicit (N,C) condition .npy array")
    source.add_argument("--features", help="Comma-separated explicit map-derived features")
    parser.add_argument("--condition-names", help="Comma-separated names for --conditions")
    parser.add_argument("--threshold", type=float, help="Height threshold for occupied_fraction")
    parser.add_argument("--splits", type=Path, help="Existing .npz split or train/validation/test indices")
    parser.add_argument("--seed", type=int, default=20261110, help="Split seed when --splits is omitted")
    parser.add_argument("--output", type=Path, required=True, help="New output .npz; never overwritten")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
