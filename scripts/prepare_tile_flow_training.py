"""Create split-respecting next-tile training pairs using solved prefix-only geometry."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import traceback

import numpy as np

from run_pipeline import save, utc
from sequential_tile_cfd import solve
from sequential_tile_flow import read_inlet
from sequential_tile_model import DATA, ROWS, WIDTH, coarse_mm, load_source_mm


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/trained_sequential_tiles_20261208/flow_data"
SEED = 20261208
SPLITS = ("train", "validation", "test")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sampling_plan():
    with (DATA / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with np.load(DATA / "splits.npz", allow_pickle=False) as source:
        original = {k: set(map(int, source[k])) for k in SPLITS}
    family_names = sorted({r["family"] for r in rows})
    rng = np.random.default_rng(SEED)
    entries = []
    seen_full, seen_prefix = set(), set()
    for fi, family in enumerate(family_names):
        for si, (split, count) in enumerate(zip(SPLITS, (4, 1, 1))):
            pool = [int(r["index"]) for r in rows if r["family"] == family and r["split"] == split
                    and int(r["index"]) != 1003]
            ids = iter(rng.permutation(sorted(pool)).tolist())
            for j in range(count):
                width = 8 if (fi + si + j) % 2 == 0 else 12
                for idx in ids:
                    if idx not in original[split]:
                        raise ValueError(f"Conflicting source split for {idx}")
                    h = load_source_mm(idx)
                    geom = digest(h)
                    prefix = digest(h[:, :width])
                    if geom not in seen_full and prefix not in seen_prefix:
                        break
                else:
                    raise ValueError("Insufficient unique geometries in stratum")
                seen_full.add(geom)
                seen_prefix.add(prefix)
                entries.append({"source_index": idx, "prefix_width": width, "split": split,
                                "family": family, "source_coarse_sha256": geom,
                                "prefix_sha256": prefix, "within_stratum": j})
    # Early completed records cover train, validation and test without mixing their uses.
    return sorted(entries, key=lambda r: (r["within_stratum"], r["family"], SPLITS.index(r["split"])))


def process_entry(row):
    idx, w = row["source_index"], row["prefix_width"]
    h = load_source_mm(idx)
    source = h[:, w:w + WIDTH].copy()
    padded = np.zeros_like(h)
    padded[:, :w] = h[:, :w]
    assert not padded[:, w:].any() and digest(padded[:, :w]) == row["prefix_sha256"]
    name = f"tflow_20261208_{idx}_w{w}"
    result = solve(padded, name)
    if not all(result["checks"].values()):
        result = solve(padded, name + "_2000", iterations=2000)
    if not all(result["checks"].values()):
        raise ValueError(f"Numerical checks failed in {result['case']}: {result['checks']}")
    case = Path(result["case"])
    np.testing.assert_array_equal(np.load(case / "meshed_height_mm.npy"), padded)
    flow = read_inlet(case, 10 + w * 20 / ROWS, ny=ROWS)
    target = source.copy()
    target[:, 0] = h[:, w - 1]
    area = flow["areas_mm2"]
    assert np.isfinite(flow["velocity"][area > 0]).all() and flow["signed_flow_m3_s"] > 0
    path = OUT / f"source_{idx:04d}_w{w}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, source_index=idx, prefix_width=w, split=row["split"],
                        prefix_mm=h[:, :w], source_tile_mm=source, target_tile_mm=target,
                        **{k: flow[k] for k in ("velocity", "areas_mm2", "z_mm", "y_mm",
                            "z_edges_mm", "y_edges_mm", "sample_x_mm", "x_boundary_mm")})
    os.replace(tmp, path)
    return {**row, "flow_npz": str(path), "case": str(case), "case_signature": result["input_signature"],
            "summary_path": result["summary_path"], "status": result["status"],
            "checks": result["checks"], "warnings": result["warnings"], "iterations": result["iterations"],
            "signed_flow_m3_s": flow["signed_flow_m3_s"],
            "sample_x_mm": flow["sample_x_mm"], "x_boundary_mm": flow["x_boundary_mm"],
            "solver_elapsed_seconds": result["solver_elapsed_seconds"]}


def audit_splits(plan):
    held = [r for r in plan if r["split"] != "train"]
    full = {r["source_coarse_sha256"]: r["source_index"] for r in held}
    widths = sorted({r["prefix_width"] for r in held})
    prefixes = {w: {r["prefix_sha256"]: r["source_index"] for r in held
                    if r["prefix_width"] == w} for w in widths}
    with np.load(DATA / "splits.npz", allow_pickle=False) as parts:
        train_ids = parts["train"].copy()
    maps = np.load(DATA / "heightmaps.npy", mmap_mode="r", allow_pickle=False)
    duplicates = []
    for start in range(0, len(train_ids), 256):
        selected = train_ids[start:start+256]
        for idx, h in zip(selected, coarse_mm(maps[selected, 0])):
            same = full.get(digest(h))
            if same is not None:
                duplicates.append([int(idx), same, "full"])
            for w in widths:
                same = prefixes[w].get(digest(h[:, :w]))
                if same is not None:
                    duplicates.append([int(idx), same, f"prefix_{w}"])
    report = {"selected_distinct_ids": len({r["source_index"] for r in plan}),
              "heldout_ids": [r["source_index"] for r in held],
              "original_training_ids_checked": len(train_ids),
              "exact_training_collisions_full_or_same_width_prefix": duplicates}
    save(OUT / "split_audit.json", report)
    if duplicates or report["selected_distinct_ids"] != len(plan):
        raise ValueError("Duplicate original IDs or geometry split leakage")


def audit_records():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    plan = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    actual = sorted((r["source_index"], r["prefix_width"]) for r in manifest["records"])
    expected = sorted((r["source_index"], r["prefix_width"]) for r in plan)
    if manifest["failures"] or actual != expected:
        raise ValueError("Dataset coverage incomplete")
    warnings, counts = 0, 0
    for row in manifest["records"]:
        w = row["prefix_width"]
        h = load_source_mm(row["source_index"])
        assert all(row["checks"].values())
        counts += len(row["checks"])
        warnings += bool(row["warnings"])
        sampled_mesh = np.load(Path(row["case"]) / "meshed_height_mm.npy", allow_pickle=False)
        np.testing.assert_array_equal(sampled_mesh[:, :w], h[:, :w])
        assert not sampled_mesh[:, w:].any()
        with np.load(row["flow_npz"], allow_pickle=False) as pair:
            np.testing.assert_array_equal(pair["prefix_mm"], h[:, :w])
            np.testing.assert_array_equal(pair["source_tile_mm"], h[:, w:w + WIDTH])
            np.testing.assert_array_equal(pair["target_tile_mm"][:, 1:], h[:, w+1:w + WIDTH])
            np.testing.assert_array_equal(pair["target_tile_mm"][:, 0], h[:, w-1])
            open_cell = pair["z_mm"][:, None] > h[None, :, w-1]
            np.testing.assert_array_equal(pair["areas_mm2"] > 0, open_cell)
            np.testing.assert_array_equal(np.isfinite(pair["velocity"]).all(axis=-1), open_cell)
            np.testing.assert_allclose(pair["areas_mm2"], np.where(open_cell, 1.25, 0))
            assert (pair["sample_x_mm"] < pair["x_boundary_mm"]
                    and pair["x_boundary_mm"] == 10.0 + 20.0 * w / ROWS)
    save(OUT / "record_audit.json", {"verified_records": len(actual), "counts": manifest["counts"],
         "passed_numerical_checks": counts, "cases_with_warnings": warnings,
         "inspections": ["solved mesh prefix equals source and every future column is empty",
                         "upstream plane open-area and velocity finite mask equal original last prefix profile",
                         "suffix label and projected seam match original source",
                         "record IDs and widths cover prescribed plan exactly"]})


def main(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    plan = sampling_plan()
    save(OUT / "plan.json", plan)
    audit_splits(plan)
    records, failures = [], []
    manifest = {"sampling_seed": SEED, "source": str(DATA), "excluded_ids": [1003],
                "scope": "Each CFD duct contains only the original committed prefix. Its future columns are zero. "
                         "Velocity is sampled at the upstream cell centre nearest the new tile face. "
                         "source_tile_mm is recorded separately as the label. target_tile_mm projects "
                         "its first column onto the fixed seam. Targets did not enter the CFD solver.",
                "workers": workers, "started_utc": utc(), "planned": len(plan)}
    def persist():
        save(OUT / "manifest.json", {**manifest, "updated_utc": utc(),
             "counts": {s: sum(r["split"] == s for r in records) for s in SPLITS},
             "records": sorted(records, key=lambda r: r["source_index"]), "failures": failures})
    persist()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_entry, row): row for row in plan}
        for future in as_completed(futures):
            row = futures[future]
            try:
                records.append(future.result())
                print(f"Completed {len(records)}/{len(plan)} original ID {row['source_index']}", flush=True)
            except Exception as exc:
                failures.append({**row, "reason": str(exc), "trace": traceback.format_exc()})
                print(f"FAILED ID {row['source_index']}: {exc}", flush=True)
            persist()
    if failures:
        raise SystemExit(f"{len(failures)} prefix cases failed")
    audit_records()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    main(p.parse_args().workers)
