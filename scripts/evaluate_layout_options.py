"""Compare geometry alternatives for one committed prefix using serial CHT."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np

from pilot_gp import distances, fit, predict
from run_pattern256 import (ADVANCE, OUT, OVERLAP, ROOT, SCREEN, VERIFY, append, describe,
                            extension, mesh_input, nondominated, physical, save, seed_map)
from run_sequential_tile_poc import OBJECTIVES, ehvi
from sequential_tile_flow import FEATURE_NAMES, read_inlet


LAYOUTS = OUT / "layout_search"
MORPHOLOGY = ("occupied_fraction", "new_occupied_vs_straight", "cleared_vs_straight",
              "mean_transverse_solid_runs", "mean_streamwise_solid_runs",
              "lateral_centroid_motion_mm")
CONNECTIVITY = ("ending_entry_bands", "splitting_components", "merging_components",
                "independent_components")


def mesh_connectivity(grid, committed_width):
    """Retain only the final incoming column and the new region, on the CFD grid."""
    resolution = len(grid)
    begin = committed_width*resolution//256-1
    end = (committed_width+ADVANCE)*resolution//256
    mask = grid[:, begin:end] > 0
    height, width = mask.shape
    labels = np.zeros_like(mask, dtype=int)
    number = 0
    for y0,x0 in np.argwhere(mask):
        if labels[y0,x0]:
            continue
        number += 1
        labels[y0,x0] = number
        work = [(y0,x0)]
        while work:
            y,x = work.pop()
            for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if (0 <= yy < height and 0 <= xx < width and mask[yy,xx]
                        and not labels[yy,xx]):
                    labels[yy,xx] = number
                    work.append((yy,xx))
    def bands(x):
        occupied = mask[:,x]
        starts = occupied & ~np.r_[False,occupied[:-1]]
        return np.bincount(labels[starts,x], minlength=number+1)[1:]
    entry, exit_ = bands(0), bands(-1)
    return [int(entry[exit_ == 0].sum()), int(((entry > 0) & (exit_ > 1)).sum()),
            int(((entry > 1) & (exit_ > 0)).sum()), int((entry == 0).sum())]


def shape_features(tile, straight):
    free, base = tile[:, OVERLAP:], straight[:, OVERLAP:]
    filled, baseline = free >= .5, base >= .5
    runs_y = filled[0].astype(int) + (filled[1:] & ~filled[:-1]).sum(axis=0)
    runs_x = filled[:, 0].astype(int) + (filled[:, 1:] & ~filled[:, :-1]).sum(axis=1)
    y = (np.arange(256) + .5) * (20.0 / 256)
    totals = free.sum(axis=0, dtype=float)
    nonempty = totals > 0
    centre = (y @ free[:, nonempty]) / totals[nonempty]
    travel = float(np.abs(np.diff(centre)).sum()) if len(centre) > 1 else 0.0
    return [filled.mean(), (filled & ~baseline).mean(), (baseline & ~filled).mean(),
            runs_y.mean(), runs_x.mean(), travel]


def measured_prefix(prefix, execute):
    grid = mesh_input(prefix, SCREEN)
    tag = hashlib.sha256(np.ascontiguousarray(grid, dtype="<f8").tobytes()).hexdigest()[:16]
    for summary in sorted((ROOT / "runs").glob(f"p256_g{SCREEN}_{tag}_i*/tile_result.json")):
        result = json.loads(summary.read_text(encoding="utf-8"))
        case = Path(result["case"])
        if (all(result["checks"].values()) and (case / str(result["iterations"]) / "fluid" / "U").exists()
                and np.array_equal(np.load(case / "meshed_height_mm.npy"), grid)):
            return result
    if execute:
        return physical(prefix, SCREEN)
    raise ValueError("Committed prefix has no measured SCREEN32 field yet; --execute can solve it")


def controls(prefix, straight, execute):
    if prefix.shape[1] != 64:
        return measured_prefix(prefix, execute), None
    records = json.loads((OUT / "first_step" / "controls.json").read_text(encoding="utf-8"))
    for row, joined in ((records["prefix_64"], prefix),
                        (records["straight_112"], append(prefix, straight))):
        if not all(row["checks"].values()):
            raise ValueError(f"Invalid saved control {row['case']}")
        np.testing.assert_array_equal(np.load(Path(row["case"]) / "meshed_height_mm.npy"),
                                      mesh_input(joined, SCREEN))
    return records["prefix_64"], records["straight_112"]


def prepare(directory, table="families.json", execute=False):
    path = directory / "prefix.npy"
    prefix = np.load(path, allow_pickle=False) if path.is_file() else seed_map()
    width = prefix.shape[1] if prefix.ndim == 2 else 0
    if prefix.shape != (256, width) or width not in (64,112,160,208):
        raise ValueError("Expected a native committed prefix [256,64|112|160|208]")
    np.testing.assert_array_equal(prefix[:, :64], seed_map())
    reference = extension(prefix)
    tiles = np.load(directory / "candidates.npy", allow_pickle=False)
    names = json.loads((directory / table).read_text(encoding="utf-8"))
    if tiles.ndim != 3 or tiles.shape[1:] != (256, 64) or not np.isfinite(tiles).all():
        raise ValueError("Expected finite [n,256,64] native heightmaps in mm")
    if np.any((tiles < 0) | (tiles > 10)) or len(tiles) == 0:
        raise ValueError("Empty proposals or height outside 0..10 mm")
    if not isinstance(names, list) or len(names) != len(tiles) or not all(isinstance(k, str) and k for k in names):
        raise ValueError("Expected one nonempty family string per tile")
    seed_run, reference_run = controls(prefix, reference, execute)
    inlet = read_inlet(Path(seed_run["case"]), 10+20*width/256, ny=16)
    # Negative one is the control. The supplied candidate IDs remain their array indices.
    family = {-1: "straight control", **dict(enumerate(names))}
    pool = {-1: reference, **dict(enumerate(tiles))}
    canonical, aliases, features, assemblies = {}, {}, {}, {}
    fine_topology = {}
    for i, tile in pool.items():
        full = append(prefix, tile)  # Asserts all 4096 overlap heights.
        np.testing.assert_array_equal(full[:, :width], prefix)
        assemblies[i] = full
        screen_grid = mesh_input(full, SCREEN)
        grid_key = screen_grid.tobytes()
        canonical.setdefault(grid_key, i)
        aliases[i] = canonical[grid_key]
        features[i] = [*describe(tile, inlet).tolist(), *shape_features(tile, reference),
                       *mesh_connectivity(screen_grid, width)]
        fine_topology[i] = mesh_connectivity(mesh_input(full, VERIFY), width)
    ids = list(canonical.values())
    if len(ids) < 2:
        raise ValueError("All generated options collapse to the straight control on the screening grid")
    raw = np.array([features[i] for i in ids])
    sd = raw.std(axis=0)
    x = (raw - raw.mean(axis=0)) / np.where(sd > 1e-10, sd, 1.0)
    sep = distances(x, x)
    represented, initial = set(), [0]
    # Reserve at least two physically distinct options for adaptive acquisition.
    count = min(len(ids)-2, max(3, min(9, 1+len(set(family[i] for i in ids[1:])))))
    while len(initial) < count:
        left = [j for j in range(1, len(ids)) if j not in initial]
        new_family = [j for j in left if family[ids[j]] not in represented]
        j = max(new_family or left, key=lambda j: sep[j, initial].min())
        initial.append(j)
        represented.add(family[ids[j]])
    if len(ids) < 5:
        initial = list(range(len(ids)))
    sha = hashlib.sha256()
    if width != 64:
        sha.update(np.ascontiguousarray(prefix).tobytes())
    sha.update((directory / "candidates.npy").read_bytes())
    sha.update((directory / table).read_bytes())
    record = {"inputs_sha256": sha.hexdigest(), "source_index": 1003, "prefix_width": width,
              "overlap": OVERLAP, "advance": ADVANCE, "assembled_width": width+ADVANCE,
              "occupied_threshold_mm_for_morphology": 0.5,
              "feature_names": [*FEATURE_NAMES, *MORPHOLOGY, *("screen_" + k for k in CONNECTIVITY)],
              "fine_grid_topology_names": list(CONNECTIVITY), "fine_grid_topology": fine_topology,
              "features": features, "families": family, "unique_screen_ids": ids,
              "screen_canonical_id": aliases, "initial_ids": [ids[j] for j in initial],
              "screen_search": "exhaustive" if len(ids)<5 else "initial_family_coverage_then_EHVI",
              "screen_resolution": SCREEN, "refined_resolution": VERIFY, "control_id": -1,
              "inlet_case": seed_run["case"], "x_boundary_mm": inlet["x_boundary_mm"],
              "sample_x_mm": inlet["sample_x_mm"], "objectives": list(OBJECTIVES),
              "material_volume_mm3": {i: float(a.sum(dtype=float))*(20/256)**2 for i,a in assemblies.items()},
              "all_overlap_pixels_equal": 4096, "scope": "Same prefix and one continuation; bare base downstream. "
              "32 and 64 refer to footprint grids. Actual steady whole-duct CHT provides both measured objectives."}
    return ids, x, assemblies, reference_run, record


def export_next_conditions(directory, record):
    """Store the measured upstream condition and the exact overlap after each verified choice."""
    width = record["assembled_width"]
    if width == 256:
        return
    prefix = np.load(directory / "prefix.npy")
    tiles = np.load(directory / "candidates.npy", mmap_mode="r")
    fields = {}
    ids = sorted(int(i) for i in record["fine_observations"])
    fields["candidate_ids"] = ids
    for i in ids:
        key = str(i)
        observations = record["observations"]
        screen = observations[key] if key in observations else observations[i]
        tile = extension(prefix) if i == -1 else tiles[i]
        proposal = append(prefix, tile)
        case = Path(screen["case"])
        np.testing.assert_array_equal(mesh_input(proposal, SCREEN), np.load(case / "meshed_height_mm.npy"))
        inlet = read_inlet(case, 10+20*width/256, ny=16)
        fields[f"{key}_geometry_mm"] = proposal[:, -OVERLAP:]
        for prop in ("velocity", "areas_mm2", "y_edges_mm", "z_edges_mm", "x_boundary_mm", "sample_x_mm", "source_case"):
            fields[f"{key}_{prop}"] = inlet[prop]
    path = directory / "evaluation/next_inputs.npz"
    temp = path.with_suffix(".part.npz")
    np.savez_compressed(temp, **fields)
    temp.replace(path)


def run(directory, execute, refine_all=False, substitute=None):
    ids, x, assemblies, straight, record = prepare(directory, execute=execute)
    deferred = set()
    if substitute is not None:
        previous, replacement = substitute
        if (previous not in record["initial_ids"] or replacement not in ids or replacement in record["initial_ids"]
                or record["families"][previous] != record["families"][replacement]):
            raise ValueError("Initial substitute must be unused and in the same family")
        record["initial_ids"] = [replacement if i == previous else i for i in record["initial_ids"]]
        record["initial_substitute"] = {"deferred": previous, "replacement": replacement,
                                        "reason": "Waiting on CFD convergence at the original location"}
        deferred.add(previous)
    print(f"Native alternatives: {len(assemblies)-1}. Distinct screening grids including control: {len(ids)}. "
          f"Initial IDs: {record['initial_ids']}", flush=True)
    if not execute:
        return
    folder = directory / "evaluation"
    folder.mkdir(exist_ok=True)
    progress = folder / ("recovery_progress.json" if deferred else "progress.json")
    decision = folder / ("recovery_decision.json" if deferred else "decision.json")
    if decision.exists():
        old = json.loads(decision.read_text(encoding="utf-8"))
        if old["inputs_sha256"] == record["inputs_sha256"] and old.get("refine_all") == refine_all:
            if not (folder / "next_inputs.npz").exists():
                export_next_conditions(directory, old)
            print(f"Completed decision already exists: {decision}", flush=True)
            return
        raise ValueError("Prior decision uses different inputs or refinement settings; use a new directory")
    if progress.exists():
        old = json.loads(progress.read_text(encoding="utf-8"))
        if old["inputs_sha256"] != record["inputs_sha256"]:
            raise ValueError("Prior output used different candidates; use a new layout directory")
    obs = {-1: straight} if straight is not None else {}
    fine = {}
    rejected = {SCREEN: {}, VERIFY: {}}
    queries = []
    record.update(observations=obs, fine_observations=fine, acquisition=queries, refine_all=refine_all,
                  rejected_after_cfd_checks=rejected)
    save(progress, record)
    def measure(i, grid):
        result = physical(assemblies[i], grid)
        np.testing.assert_array_equal(np.load(Path(result["case"]) / "meshed_height_mm.npy"),
                                      mesh_input(assemblies[i], grid))
        if not all(result["checks"].values()):
            raise RuntimeError(f"Numerical verification failed for {i} on {grid}")
        print(f"grid {grid}, candidate {i}: {result['base_max_C']:.5f} C, "
              f"{result['pressure_drop_Pa']:.7f} Pa", flush=True)
        return result
    def batch(group, grid, observed):
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(measure, i, grid): i for i in group if i not in observed}
            for future in as_completed(futures):
                i = futures[future]
                try:
                    observed[i] = future.result()
                except RuntimeError as exc:
                    if not str(exc).startswith("No validated CFD result") or i == -1:
                        raise
                    rejected[grid][i] = str(exc)
                    print(f"Excluded {i} at grid {grid} after configured CFD retries: {exc}", flush=True)
                save(progress, record)
    batch(record["initial_ids"], SCREEN, obs)
    def collect_deferred():
        for i in tuple(deferred):
            grid = mesh_input(assemblies[i], SCREEN)
            tag = hashlib.sha256(np.asarray(grid,dtype="<f8").tobytes()).hexdigest()[:16]
            for f in sorted((ROOT / "runs").glob(f"p256_g{SCREEN}_{tag}_i*/tile_result.json")):
                r = json.loads(f.read_text(encoding="utf-8"))
                np.testing.assert_array_equal(np.load(Path(r["case"]) / "meshed_height_mm.npy"), grid)
                if all(r["checks"].values()):
                    obs[i] = r
                    deferred.remove(i)
                    break
                elif r["iterations"] >= 4000:
                    rejected[SCREEN][i] = {"case": r["case"], "failed_checks":[k for k,v in r["checks"].items() if not v]}
                    deferred.remove(i)
                    break
    for first in record["initial_ids"]:
        if first not in rejected[SCREEN]:
            continue
        family = record["families"][first]
        for other in ids:
            if any(record["families"][i] == family for i in obs):
                break
            if other not in obs and other not in rejected[SCREEN] and record["families"][other] == family:
                batch([other], SCREEN, obs)
    if len(obs) < 2:
        raise RuntimeError("No generated geometry with validated screening measurements")
    adaptive_goal = min(3, len(ids)-len(obs)-len(rejected[SCREEN]))
    while sum(q.get("accepted", True) for q in queries) < adaptive_goal:
        collect_deferred()
        remaining = [j for j,i in enumerate(ids) if i not in obs and i not in deferred and i not in rejected[SCREEN]]
        if not remaining:
            break
        measured = sorted(obs)
        positions = [ids.index(i) for i in measured]
        y = np.array([[obs[i][k] for k in OBJECTIVES] for i in measured])
        predictions = [predict(fit(x[positions], col), x) for col in y.T]
        avg, sd = [np.column_stack([v[j] for v in predictions]) for j in (0, 1)]
        gain = ehvi(avg, sd, y)
        j = max(remaining, key=lambda j: gain[j])
        i = ids[j]
        queries.append({"id": i, "conditioned_on": measured, "ehvi_normalized": float(gain[j]),
                        "predicted_Tmax_C_dp_Pa": avg[j].tolist(),
                        "posterior_sd_Tmax_C_dp_Pa": sd[j].tolist()})
        batch([i], SCREEN, obs)
        queries[-1]["accepted"] = i in obs
        save(progress, record)
    # Preserve the screen front and the baseline. Also include at least two
    # generated options in case the coarse ordering changes after refinement.
    collect_deferred()
    record["pareto_ids"] = sorted(nondominated(obs))
    verify_every = refine_all or record["screen_search"] == "exhaustive"
    refine = set(obs) if verify_every else {-1, *record["pareto_ids"]}
    if not verify_every:
        for obj in OBJECTIVES:
            refine.add(min((i for i in obs if i != -1), key=lambda i: obs[i][obj]))
        if len(refine) < min(3, len(obs)):
            refine.add(min((i for i in obs if i not in refine), key=lambda i: obs[i]["base_max_C"]))
    record["refined_ids"] = sorted(refine)
    record["refinement_rule"] = ("All measured options" if verify_every else
        "Straight control, all measured coarse Pareto options, and both generated objective extremes "
        "(at least two generated options); fine front describes only refined subset.")
    batch(sorted(refine), VERIFY, fine)
    record.update(fine_pareto_ids=sorted(nondominated(fine)),
                  queried_ids=[q["id"] for q in queries], status="complete")
    save(progress, record)
    export_next_conditions(directory, record)
    save(decision, record)


def supplemental_fine(directory, ids):
    pool, _, assemblies, _, record = prepare(directory)
    if len(set(ids)) != len(ids) or any(i not in pool for i in ids):
        raise ValueError("Supplemental IDs must be unique screening-canonical options")
    out = directory / "evaluation"
    out.mkdir(exist_ok=True)
    path = out / "supplemental_fine.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "inputs_sha256": record["inputs_sha256"], "fine_observations": {}}
    if data["inputs_sha256"] != record["inputs_sha256"]:
        raise ValueError("Input set differs from saved supplemental records")
    plan_file = out / "supplemental_plan.json"
    scheduled = json.loads(plan_file.read_text(encoding="utf-8")) if plan_file.exists() else {
        "inputs_sha256": record["inputs_sha256"], "requested_ids": []}
    if scheduled["inputs_sha256"] != record["inputs_sha256"]:
        raise ValueError("Supplemental plan belongs to a different candidate set")
    scheduled["requested_ids"] = sorted(set(scheduled["requested_ids"]).union(ids))
    save(plan_file, scheduled)
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = {workers.submit(physical, assemblies[i], VERIFY): i for i in ids
                   if str(i) not in data["fine_observations"]}
        for future in as_completed(futures):
            i = futures[future]
            result = future.result()
            np.testing.assert_array_equal(np.load(Path(result["case"]) / "meshed_height_mm.npy"),
                                          mesh_input(assemblies[i], VERIFY))
            if not all(result["checks"].values()):
                raise ValueError(f"Unvalidated finer run for {i}")
            data["fine_observations"][str(i)] = result
            save(path, data)
            print(f"Supplemental grid {VERIFY} ID {i}: "
                  f"{result['base_max_C']:.5f} C, {result['pressure_drop_Pa']:.7f} Pa", flush=True)


def finalize_measured(directory):
    """Join already verified finer measurements; do not run a physics calculation."""
    folder = directory / "evaluation"
    recovery = folder / "recovery_decision.json"
    source = recovery if recovery.is_file() else folder / "decision.json"
    decision = json.loads(source.read_text(encoding="utf-8"))
    extra = folder / "supplemental_fine.json"
    if extra.is_file():
        supplemental = json.loads(extra.read_text(encoding="utf-8"))
        if supplemental["inputs_sha256"] != decision["inputs_sha256"]:
            raise ValueError("Supplemental studies belong to different candidate geometries")
        tiles = np.load(directory / "candidates.npy", mmap_mode="r")
        prefix = np.load(directory / "prefix.npy")
        for i, result in supplemental["fine_observations"].items():
            if i not in decision["observations"] or not all(result["checks"].values()):
                raise ValueError(f"Supplemental candidate {i} did not pass both grids")
            merged = append(prefix, tiles[int(i)]) if int(i) >= 0 else append(prefix, extension(prefix))
            np.testing.assert_array_equal(np.load(Path(result["case"]) / "meshed_height_mm.npy"),
                                          mesh_input(merged, VERIFY))
            decision["fine_observations"][i] = result
        decision["supplemental_fine_ids"] = sorted(map(int, supplemental["fine_observations"]))
    plan = folder / "supplemental_plan.json"
    if plan.exists():
        requested = json.loads(plan.read_text(encoding="utf-8"))
        if requested["inputs_sha256"] != decision["inputs_sha256"]:
            raise ValueError("Supplemental plan inputs have changed")
        pending = [i for i in requested["requested_ids"] if str(i) not in decision["fine_observations"]]
        audit = {}
        tiles = np.load(directory / "candidates.npy", mmap_mode="r")
        prefix = np.load(directory / "prefix.npy")
        for i in pending:
            grid = mesh_input(append(prefix, tiles[i]), VERIFY)
            tag = hashlib.sha256(grid.astype("<f8").tobytes()).hexdigest()[:16]
            attempts = []
            for f in (ROOT / "runs").glob(f"p256_g{VERIFY}_{tag}_i*/tile_result.json"):
                r = json.loads(f.read_text(encoding="utf-8"))
                if all(r["checks"].values()) and str(i) in decision["observations"]:
                    np.testing.assert_array_equal(np.load(Path(r["case"]) / "meshed_height_mm.npy"), grid)
                    decision["fine_observations"][str(i)] = r
                    break
                attempts.append({"case": r["case"], "iterations": r["iterations"],
                                 "status": r["status"], "failed_checks":[k for k,v in r["checks"].items() if not v]})
            if str(i) not in decision["fine_observations"]:
                audit[str(i)] = sorted(attempts, key=lambda r:r["iterations"])
        decision["supplemental_fine_unverified_attempts"] = audit
        decision["supplemental_fine_ids"] = sorted(i for i in requested["requested_ids"]
                                                    if str(i) in decision["fine_observations"])
        if "stopping_rule" in requested:
            decision["supplemental_stopping_rule"] = requested["stopping_rule"]
    decision["refined_ids"] = sorted(map(int, decision["fine_observations"]))
    decision["fine_pareto_ids"] = sorted(map(int, nondominated(decision["fine_observations"])))
    export_next_conditions(directory, decision)
    save(folder / "progress.json", decision)
    save(folder / "decision.json", decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-dir", type=Path, default=LAYOUTS)
    parser.add_argument("--execute", action="store_true", help="Start CFD. Default only verifies input geometry.")
    parser.add_argument("--refine-all", action="store_true", help="Recheck all screened options on the finer grid.")
    parser.add_argument("--supplemental-fine", nargs="+", type=int, help="Explicitly selected extra finer runs.")
    parser.add_argument("--initial-substitute", type=int, nargs=2, metavar=("DEFER", "USE"),
                        help="Recover concurrent initial coverage with a same-family candidate.")
    parser.add_argument("--finalize-measured", action="store_true", help="Merge existing verified results and export next inputs.")
    args = parser.parse_args()
    if args.finalize_measured:
        finalize_measured(args.layout_dir)
    elif args.supplemental_fine is None:
        run(args.layout_dir, args.execute, args.refine_all, args.initial_substitute)
    elif args.execute:
        supplemental_fine(args.layout_dir, args.supplemental_fine)
    else:
        parser.error("--supplemental-fine requires --execute")
