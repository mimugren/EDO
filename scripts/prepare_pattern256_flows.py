"""Build real prefix-only inlet conditions for 256-resolution, 16-overlap patterns."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import traceback

import numpy as np

from prepare_pattern256_data import OUT as DATA, as_uint8, render, source_records
from prepare_tile_flow_training import digest
from run_pipeline import save, utc
from sequential_tile_cfd import solve
from sequential_tile_flow import read_inlet


OUT = DATA.parent / "flows"
WIDTHS = (64, 112, 160, 208)
SPLITS = ("train", "validation", "test")
OVERLAP = 16
PATTERN_WIDTH = 64
EXCLUDED = {1003}


def mesh_mm(height_u8):
    """Native 256 to physical solver cells: area mean then nearest 1 mm."""
    if height_u8.shape != (256, 256) or height_u8.dtype != np.uint8:
        raise ValueError("Expected canonical native uint8 height map")
    sums = height_u8.reshape(16,16,16,16).sum(axis=(1,3), dtype=np.int64)
    # Half-ups exact in integer arithmetic.
    return ((2 * sums * 10 + (255*256)) // (2*255*256)).astype(np.uint8)


def build_plan(rows, read):
    rng = np.random.default_rng(2561208)
    train_patterns = {w:set() for w in WIDTHS}
    train_id_count = 0
    for row in rows:
        if row["split"] == "train":
            train_id_count += 1
            h = mesh_mm(read(row["index"]))
            for width in WIDTHS:
                train_patterns[width].add(h[:, :width//16].tobytes())
    if train_id_count != 5600:
        raise ValueError("Training split size differs from original source")
    seen_ids = set(); seen_prefixes = {w:set() for w in WIDTHS}; seen_full = set()
    plan = []
    for family_id, family in enumerate(sorted({r["family"] for r in rows})):
        for split_index, split in enumerate(SPLITS):
            candidates = sorted(r["index"] for r in rows if r["family"] == family
                                and r["split"] == split and r["index"] not in EXCLUDED)
            candidates = iter(rng.permutation(candidates).tolist())
            for j in range(4 if split == "train" else 1):
                w = WIDTHS[(family_id+split_index+j) % len(WIDTHS)]
                for idx in candidates:
                    native = read(idx)
                    mesh = mesh_mm(native)
                    prefix = mesh[:, :w//16].tobytes()
                    whole = mesh.tobytes()
                    if (idx in seen_ids or whole in seen_full or prefix in seen_prefixes[w] or
                            (split != "train" and prefix in train_patterns[w])):
                        continue
                    break
                else:
                    raise RuntimeError(f"No new qualifying {split} {family} candidate for width {w}")
                seen_ids.add(idx); seen_full.add(whole); seen_prefixes[w].add(prefix)
                plan.append({"source_index":idx,"family":family,"split":split,"prefix_width":w,
                             "source_native_u8_sha256":digest(native),
                             "native_prefix_sha256":digest(native[:,:w]),
                             "source_seed":rows[idx]["seed"],"within_family":j})
    return sorted(plan, key=lambda r:(r["within_family"],r["family"],SPLITS.index(r["split"])))


def generate(row, read):
    idx, width = row["source_index"], row["prefix_width"]
    native = read(idx)
    if digest(native) != row["source_native_u8_sha256"]:
        raise ValueError("Native source changed after planning")
    # Apply the cutoff on the native geometry itself, before area averaging.
    limited = np.zeros_like(native)
    limited[:, :width] = native[:, :width]
    mesh = mesh_mm(limited); cells = width//16
    if mesh[:, cells:].any():
        raise ValueError("Future geometry leaked into the CFD input")
    run_name = f"p256flow_20261208_i{idx}_w{width}"
    result = solve(mesh, run_name)
    if not all(result["checks"].values()):
        result = solve(mesh, run_name+"_2000", iterations=2000)
    if not all(result["checks"].values()):
        raise ValueError(f"CFD acceptance checks failed in {result['case']}")
    case = Path(result["case"])
    np.testing.assert_array_equal(np.load(case/"meshed_height_mm.npy"), mesh)
    x_boundary = 10 + 20*width/256
    flow = read_inlet(case, x_boundary_mm=x_boundary, ny=16)
    valid = flow["z_mm"][:,None] > mesh[None,:,cells-1]
    np.testing.assert_array_equal(np.isfinite(flow["velocity"]).all(axis=-1), valid)
    np.testing.assert_allclose(flow["areas_mm2"], np.where(valid,1.25,0.))
    if flow["velocity"].shape != (20,16,3) or flow["signed_flow_m3_s"] <= 0:
        raise ValueError("Invalid solved inlet")
    pattern = native[:, width-OVERLAP:width-OVERLAP+PATTERN_WIDTH]
    if pattern.shape != (256,64):
        raise ValueError("Incorrect target shape")
    np.testing.assert_array_equal(pattern[:,:OVERLAP], limited[:,width-OVERLAP:width])
    path = OUT/f"source_{idx}_w{width}.npz"
    tmp = path.with_suffix(".tmp.npz")
    keys = ("velocity","areas_mm2","z_mm","y_mm","z_edges_mm","y_edges_mm","sample_x_mm","x_boundary_mm")
    np.savez_compressed(tmp, **{k:flow[k] for k in keys}, source_index=idx, prefix_width=width,
                        split=row["split"], prefix_mesh_mm=mesh[:,:cells],
                        target_pattern_u8=pattern, overlap_pixels=OVERLAP)
    os.replace(tmp,path)
    return {**row, "flow_npz":str(path),"case":str(case),"case_signature":result["input_signature"],
            "cfd_height_mm_sha256":digest(mesh),"target_pattern_u8_sha256":digest(pattern),
            "status":result["status"],"checks":result["checks"],"warnings":result["warnings"],
            "iterations":result["iterations"],"sample_x_mm":flow["sample_x_mm"],
            "x_boundary_mm":x_boundary,"signed_flow_m3_s":flow["signed_flow_m3_s"],
            "solver_elapsed_seconds":result["solver_elapsed_seconds"],"summary_path":result["summary_path"]}


def main(workers):
    rows=source_records()
    path=DATA/"heightmaps_uint8.npy"
    maps=np.load(path,mmap_mode="r",allow_pickle=False) if path.exists() else None
    def read(idx):
        return maps[idx] if maps is not None else as_uint8(render(rows[idx]))
    OUT.mkdir(parents=True,exist_ok=True)
    plan=build_plan(rows,read)
    save(OUT/"plan.json",plan)
    records=[]; failures=[]
    meta={"started_utc":utc(),"source":str(path),"seed":2561208,"planned":len(plan),
          "split_counts_planned":{"train":28,"validation":7,"test":7},
          "widths":list(WIDTHS),"pattern_shape_yx":[256,64],"overlap_pixels":16,"free_columns":48,
          "split_audit":"Original disjoint source IDs. All 14 validation/test prefixes differ on the actual CFD mesh from all 5600 original training source prefixes at the corresponding width. Design #1003 excluded.",
          "observation":"Native pixel cache uint8 * 10/255 mm. Zero all uncommitted columns before 16x16 area pooling and nearest-1-mm height rounding. The 20x20-mm design uses this CFD mesh. Read U in the immediate upstream cell column of the prefix-only solved duct. U has shape [20 z,16 y,3] in m/s and NaN solid cells. Target native pattern [width-16,width+48) is kept separately for learning.",
          "solver":"OpenFOAM-v2606, steady serial CPU CHT, 25 C / 1 m/s duct inlet, 1.2 W heating."}
    def persist():
        save(OUT/"manifest.json",{**meta,"updated_utc":utc(),"counts":{s:sum(r["split"]==s for r in records) for s in SPLITS},
                                  "records":sorted(records,key=lambda r:r["source_index"]),"failures":failures})
    persist()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(generate,row,read):row for row in plan}
        for task in as_completed(pending):
            row=pending[task]
            try:
                records.append(task.result())
                print(f"{len(records)}/{len(plan)} ID {row['source_index']} w={row['prefix_width']}",flush=True)
            except Exception as exc:
                failures.append({**row,"error":str(exc),"traceback":traceback.format_exc()})
                print(f"FAILED {row['source_index']}: {exc}",flush=True)
            persist()
    if failures or len(records)!=42:
        raise RuntimeError("Incomplete native-pattern flow dataset")
    save(OUT/"verified.json",{"completed_utc":utc(),"cases":len(records),
                             "families":len(set(r["family"] for r in records)),
                             "distinct_source_ids":len(set(r["source_index"] for r in records)),
                             "cases_passing_all_numerical_checks":sum(all(r["checks"].values()) for r in records),
                             "cases_with_mesh_warnings":sum(bool(r["warnings"]) for r in records),
                             "source_id_1003_excluded":all(r["source_index"]!=1003 for r in records)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=(1,2,3),default=3)
    main(parser.parse_args().workers)
