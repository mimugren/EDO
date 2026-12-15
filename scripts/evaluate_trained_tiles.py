"""Fixed-checkpoint comparison of next-tile geometry on the original test split."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np

from sequential_tile_model import DATA, TileModel, coarse_mm


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DESIGN = 1003  # previously used as the sequential design demonstration
STARTS = (8, 12)


def snapshot_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def uniform_condition(prefix):
    """Same low-information observation for every method in the geometry test."""
    z = np.arange(20, dtype=float) + .5
    open_cells = z[:, None] > prefix[:, -1][None, :]
    velocity = np.full((len(z), len(prefix), 3), np.nan)
    velocity[open_cells] = (1, 0, 0)
    return velocity, z


def flow_controls(velocity, areas, source_index, width):
    """Keep exact fluid/solid mask and the same components for every model."""
    valid = np.isfinite(velocity).all(axis=-1)
    if not np.array_equal(valid, areas > 0) or not valid.any():
        raise ValueError("Velocity/area mask mismatch in held-out CFD field")
    mixed = np.isnan(velocity).any(axis=-1) & ~np.isnan(velocity).all(axis=-1)
    if mixed.any():
        raise ValueError("Partially missing CFD velocity vector")
    matched_uniform = np.full_like(velocity, np.nan)
    matched_uniform[valid] = np.average(velocity[valid], axis=0, weights=areas[valid])
    # Permute complete vectors within each height band. Preserve valid cells,
    # cross-plane velocity profiles and all component values in each band.
    shuffled = velocity.copy()
    rng = np.random.default_rng(np.random.SeedSequence([20261208, int(source_index), int(width)]))
    for level in range(len(velocity)):
        indices = np.flatnonzero(valid[level])
        shuffled[level, indices] = velocity[level, rng.permutation(indices)]
    return matched_uniform, shuffled


def score(predicted, target, seam):
    predicted = np.asarray(predicted, dtype=float)
    if predicted.shape != (16, 4) or not np.isfinite(predicted).all():
        raise ValueError("Expected a complete finite 16x4 prediction")
    if not np.array_equal(predicted[:, 0], seam):
        raise ValueError("Predicted tile violated the supplied seam")
    # Exclude the first tile column: every method copies that same column.
    observed = np.asarray(target[:, 1:], dtype=float)
    free = predicted[:, 1:]
    error = free - observed
    return dict(n=error.size, total_abs=float(np.abs(error).sum()), total_sq=float((error**2).sum()),
                intersection=int(np.sum((free>0) & (observed>0))),
                union=int(np.sum((free>0) | (observed>0))))


def summaries(records):
    aggregated = defaultdict(lambda: defaultdict(float))
    for rec in records:
        for method, scores in rec["scores"].items():
            for key, value in scores.items():
                aggregated[method][key] += value
    metrics = {}
    for method, a in aggregated.items():
        metrics[method] = dict(mae_mm=a["total_abs"]/a["n"], rmse_mm=float(np.sqrt(a["total_sq"]/a["n"])),
                               occupied_iou=a["intersection"]/a["union"] if a["union"] else None,
                               evaluated_pixels=int(a["n"]))
    return {"n_shapes":len(set(r["source_index"] for r in records)), "n_prefixes":len(records), "methods":metrics}


def grouped(records):
    return {"combined":summaries(records),
            "by_prefix_width":{str(w):summaries([r for r in records if r["prefix_width"]==w])
                               for w in sorted(set(r["prefix_width"] for r in records))},
            "by_family":{f:summaries([r for r in records if r["family"]==f])
                         for f in sorted(set(r["family"] for r in records))}}


def straight(prefix):
    return np.repeat(prefix[:, -1:], 4, axis=1)


def compact(rec):
    return {k:v for k,v in rec.items() if k != "scores"} | {
        "mae_mm":{name:v["total_abs"]/v["n"] for name,v in rec["scores"].items()}}


def paired_cases(records, method):
    """Summarize sign of paired MAE differences on the same held-out cases."""
    reference = [r["scores"][method]["total_abs"] for r in records]
    detail = {}
    for other in records[0]["scores"]:
        if other == method:
            continue
        delta = np.subtract(reference, [r["scores"][other]["total_abs"] for r in records])
        detail[other] = {"lower_mae":int(sum(delta<0)), "equal_mae":int(sum(delta==0)),
                         "higher_mae":int(sum(delta>0)), "mean_mae_difference_mm":float(delta.mean()/48)}
    return detail


def original_geometry_test(test_ids, maps, classes, labels, model, geometry_model, retrieval):
    train_full = {h.tobytes() for h in retrieval.maps_mm}
    train_prefixes = {w:{h[:, :w].tobytes() for h in retrieval.maps_mm} for w in STARTS}
    rows = []
    for group in np.array_split(test_ids, 14):
        for source_index, height in zip(group, coarse_mm(maps[group, 0])):
            for width in STARTS:
                prefix = height[:, :width]
                target = height[:, width:width+4]
                velocity, z = uniform_condition(prefix)
                lookup = retrieval.propose(prefix, velocity, n=1, z_mm=z)[0][0]
                predictions = {"trained_uniform":model.predict(prefix, velocity, z_mm=z),
                               "trained_geometry_only":geometry_model.predict(prefix, None, z_mm=z),
                               "previous_top1_uniform":lookup, "straight":straight(prefix)}
                rows.append({"source_index":int(source_index), "family":classes[int(labels[source_index])],
                             "prefix_width":width, "full_geometry_matches_training":height.tobytes() in train_full,
                             "prefix_matches_training":prefix.tobytes() in train_prefixes[width],
                             "scores":{key:score(pred, target, prefix[:, -1]) for key,pred in predictions.items()}})
        print(f"Geometry prefixes evaluated: {len(rows)}/{2*len(test_ids)}", flush=True)
    return rows


def heldout_flow_test(records, data_root, maps, test_ids, model, geometry_model, retrieval):
    test_ids = set(test_ids)
    results = []
    for record in records:
        idx = int(record["source_index"]); width = int(record["prefix_width"])
        if idx not in test_ids or idx == EXCLUDED_DESIGN or record["split"] != "test" or width not in STARTS:
            raise ValueError(f"Invalid independent flow source {idx}, width {width}")
        source = Path(record["flow_npz"])
        with np.load(source if source.is_absolute() else data_root/source) as data:
            u, z, area = data["velocity"], data["z_mm"], data["areas_mm2"]
            prefix, target = data["prefix_mm"], data["source_tile_mm"]
        original = coarse_mm(maps[idx, 0])
        if not np.array_equal(prefix, original[:, :width]) or not np.array_equal(target, original[:, width:width+4]):
            raise ValueError("Held-out CFD file disagrees with the original design geometry")
        uniform, shuffled = flow_controls(u, area, idx, width)
        predictions = {"trained_measured":model.predict(prefix, u, z_mm=z),
                       "trained_matched_uniform":model.predict(prefix, uniform, z_mm=z),
                       "trained_shuffled":model.predict(prefix, shuffled, z_mm=z),
                       "trained_geometry_only":geometry_model.predict(prefix, None, z_mm=z),
                       "previous_top1_measured":retrieval.propose(prefix, u, n=1, z_mm=z)[0][0],
                       "straight":straight(prefix)}
        base = np.asarray(predictions["trained_measured"])[:, 1:]
        changes = {name:float(np.mean(np.abs(base.astype(float)-np.asarray(predictions[name], dtype=float)[:,1:])))
                   for name in ("trained_matched_uniform", "trained_shuffled", "trained_geometry_only")}
        results.append({"source_index":idx, "family":record["family"], "prefix_width":width,
                        "mean_change_in_prediction_mm":changes,
                        "scores":{key:score(pred,target,prefix[:, -1]) for key,pred in predictions.items()}})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs/trained_sequential_tiles_20261208")
    parser.add_argument("--expect-flow-test", type=int, default=7)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from train_conditional_tiles import ConditionalTiles
    torch.set_num_threads(1)
    out = args.out
    conditioned_ckpt = out/"model/conditioned.pt"; geometry_ckpt = out/"model/geometry.pt"
    digest = snapshot_hash(conditioned_ckpt); geometry_digest = snapshot_hash(geometry_ckpt)
    data_root = out/"flow_data"
    manifest = json.loads((data_root/"manifest.json").read_text(encoding="utf-8"))
    flow_records = [r for r in manifest["records"] if r["split"] == "test"]
    if len(flow_records)!=args.expect_flow_test or len({(r['source_index'],r['prefix_width']) for r in flow_records})!=len(flow_records):
        raise ValueError("Incomplete or duplicated CFD test records")
    flow_test_shapes = {r["source_index"] for r in flow_records}
    if flow_test_shapes & {r["source_index"] for r in manifest["records"] if r["split"] != "test"}:
        raise ValueError("CFD train/validation and test share a source design")
    with np.load(DATA/"splits.npz") as splits:
        test_ids = np.sort(splits["test"])
        train_ids = set(splits["train"]); val_ids = set(splits["validation"])
    if len(set(test_ids))!=700 or set(test_ids)&(train_ids | val_ids):
        raise ValueError("Original test size or split separation failed")
    maps = np.load(DATA/"heightmaps.npy", mmap_mode="r")
    labels = np.load(DATA/"labels.npy")
    source_manifest = json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
    classes = {r["id"]:r["name"] for r in source_manifest["classes"]}
    model = ConditionalTiles.load(conditioned_ckpt)
    geometry_model = ConditionalTiles.load(geometry_ckpt)
    retrieval = TileModel.fit()
    if set(retrieval.training_indices)!=train_ids:
        raise ValueError("Retrieval baseline uses an unexpected training split")
    with torch.inference_mode():
        rows = original_geometry_test(test_ids, maps, classes, labels, model, geometry_model, retrieval)
        actual = heldout_flow_test(flow_records, data_root, maps, test_ids, model, geometry_model, retrieval)
    if digest != snapshot_hash(conditioned_ckpt) or geometry_digest != snapshot_hash(geometry_ckpt):
        raise RuntimeError("A checkpoint changed during independent testing")
    independent = [r for r in rows if r["source_index"] != EXCLUDED_DESIGN]
    dedup = [r for r in independent if not (r["full_geometry_matches_training"] or r["prefix_matches_training"])]
    overlap = {(r["source_index"], r["prefix_width"]) for r in independent if
               r["full_geometry_matches_training"] or r["prefix_matches_training"]}
    if any((r["source_index"], r["prefix_width"]) in overlap for r in actual):
        raise ValueError("An independently sampled CFD test geometry or prefix exactly matches training")
    flow_control_changes = {key:float(np.mean([r["mean_change_in_prediction_mm"][key] for r in actual]))
                            for key in actual[0]["mean_change_in_prediction_mm"]}
    result = {
        "scope":"Single deterministic next-tile prediction per source and stage, evaluated on 3 free columns (48 heights). "
                "Truth is original procedural design geometry. Geometric prediction error does not measure cooling performance.",
        "conditioned_checkpoint_sha256":digest, "geometry_checkpoint_sha256":geometry_digest,
        "target":"16x4 tile; first column constrained to the last committed column, comparison uses only source[:,width+1:width+4].",
        "uniform_condition":"1 m/s +x at every open cell, original prefix ends determine the solid mask",
        "condition_ablation":"Matched uniform is the actual plane's open-area-weighted mean vector at every open cell. "
                             "Shuffle permutes complete measured velocity vectors within each z band, keeping solid positions.",
        "prior_design_example_excluded_from_independent":EXCLUDED_DESIGN,
        "geometry_original_test_including_demonstration":grouped(rows),
        "geometry_original_split_excluding_demonstration":grouped(independent),
        "geometry_training_disjoint":grouped(dedup),
        "excluded_exact_train_overlap":[{k:r[k] for k in ("source_index","prefix_width","full_geometry_matches_training",
                                                          "prefix_matches_training")} for r in independent
                                         if (r["source_index"],r["prefix_width"]) in overlap],
        "heldout_cfd_conditioned":grouped(actual),
        "heldout_cfd_trained_measured_paired_vs":paired_cases(actual, "trained_measured"),
        "heldout_cfd_mean_absolute_change_in_predicted_free_columns_mm":flow_control_changes,
        "heldout_cfd_individual":[compact(r) for r in actual]
    }
    target=out/"independent_test_metrics.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(target)
    print(json.dumps({"geometry":result["geometry_training_disjoint"]["combined"],
                      "flow":result["heldout_cfd_conditioned"]["combined"],"prediction_changes_mm":flow_control_changes},indent=2))


if __name__ == "__main__":
    main()
