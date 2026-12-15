"""Two sequential heightmap decisions with measured inlet flow and whole-duct CHT."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from pilot_gp import distances, expected_improvement, fit, metadata, predict
from sequential_tile_cfd import solve
from sequential_tile_flow import FEATURE_NAMES, read_inlet, tile_features
from sequential_tile_model import DATA, TileModel, load_source_mm


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "sequential_tile_poc_20261208"
SEED_ID = 1003
N_CANDIDATES = 16
OBJECTIVES = ("base_max_C", "pressure_drop_Pa")


def write_json(out, name, value):
    path = out / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def ehvi(means, deviations, observations):
    """Exact 2-D EHVI for independent Gaussian posteriors and minimization."""
    origin = observations.min(axis=0)
    scale = np.maximum(np.ptp(observations, axis=0), [0.01, 0.001])
    front = (observations-origin)/scale
    ref = front.max(axis=0) + 0.1
    m = (means-origin)/scale
    s = deviations/scale
    gain = np.zeros(len(m))
    previous_x_integral = np.zeros(len(m))
    upper_y = ref[1]
    # Integrate P(Yx<x, Yy<y) over the part of the reference rectangle
    # not dominated by an existing observation. EI is an integrated normal CDF.
    for x, y in sorted(front.tolist()) + [[ref[0], -np.inf]]:
        x_integral = expected_improvement(m[:, 0], s[:, 0], x)
        gain += (x_integral - previous_x_integral) * expected_improvement(m[:, 1], s[:, 1], upper_y)
        previous_x_integral = x_integral
        upper_y = min(upper_y, y)
    return np.maximum(0, gain)


def with_tail(prefix, mode):
    remaining = 16 - prefix.shape[1]
    tail = np.repeat(prefix[:, -1:], remaining, axis=1)
    if mode == "open":
        tail.fill(0)
    return np.concatenate([prefix, tail], axis=1)


def flow_condition_check(model, prefix, inlet, proposals):
    """Change only the inlet velocity distribution, preserving area and throughflow."""
    speed = np.zeros_like(inlet["velocity"])
    open_cells = inlet["areas_mm2"] > 0
    speed[~open_cells] = np.nan
    speed[..., 0][open_cells] = inlet["signed_flow_m3_s"] * 1e6 / inlet["areas_mm2"].sum()
    uniform = model.propose(prefix, speed, n=N_CANDIDATES, z_mm=inlet["z_mm"])
    actual_tiles = {tile.tobytes() for tile, _ in proposals}
    uniform_tiles = {tile.tobytes() for tile, _ in uniform}
    check = {"actual_count":len(proposals), "uniform_count":len(uniform),
            "shared_candidates": len(actual_tiles.intersection(uniform_tiles)),
            "same_first_proposal": np.array_equal(proposals[0][0], uniform[0][0])}
    if proposals and "source_index" in proposals[0][1]:
        check.update(actual_sources=[info["source_index"] for _, info in proposals],
                     uniform_sources=[info["source_index"] for _, info in uniform])
    return check


def main(*, guard_dominance=True, checkpoint=None):
    out = OUT if guard_dominance else OUT/"acquisition_only"
    if checkpoint is None:
        model = TileModel.fit()
        method = {"model": "training-set tile retrieval with geometric flow reranking",
                  "train_shapes": len(model.training_indices)}
    else:
        from train_conditional_tiles import ConditionalTiles
        checkpoint = Path(checkpoint).resolve(strict=True)
        model = ConditionalTiles.load(checkpoint)
        out = ROOT / "outputs" / "trained_sequential_tiles_20261208" / "design"
        method = {"model": "CPU-trained conditional tile generator with frozen weights",
                  "checkpoint": str(checkpoint),
                  "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    out.mkdir(parents=True, exist_ok=True)
    with np.load(DATA / "splits.npz") as splits:
        assert SEED_ID in splits["test"] and SEED_ID not in splits["train"]
    initial = load_source_mm(SEED_ID)[:, :8].astype(float)
    evaluated = {}

    def evaluate(height, name):
        key = np.ascontiguousarray(height, dtype=float).tobytes()
        if key not in evaluated:
            print(f"CFD {name}", flush=True)
            # The starting map and the full straight comparator are identical
            # in both experiments. Reuse their hash-checked CHT results.
            shared = checkpoint is None or name in ("seed", "s1_c00")
            tag = "stile_20261208_" if shared else "arlearn_20261208_"
            result = solve(height, tag + name)
            if not all(result["checks"].values()):
                raise RuntimeError(f"CFD checks failed for {result['case']}: {result['checks']}")
            evaluated[key] = result
            print(f"  {result['base_max_C']:.4f} C, {result['pressure_drop_Pa']:.6f} Pa", flush=True)
        return evaluated[key]

    seed_map = with_tail(initial, "open")
    np.save(out/"seed_height_mm.npy", seed_map)
    prefix = initial
    current = evaluate(seed_map, "seed")
    report = {
        "source_index": SEED_ID, **method,
        "source_data": str(DATA), "seed_result": current, "feature_names": FEATURE_NAMES,
        "objectives_minimized": list(OBJECTIVES), "stages": [],
        "partial_flow_geometry": "Committed prefix followed by a bare base, fixed full duct",
        "candidate_evaluation": "Whole footprint, uncommitted tail extrudes candidate's terminal column",
        "acquisition": "Independent Matern-5/2 GPs, 2-D analytic expected hypervolume improvement; reference 0.1 above observed normalized worst per objective",
        "decision": ("Evaluate the acquisition maximizer first. Keep it if nondominated. If measured alternatives dominate it, commit the coolest dominator, breaking ties by lowest pressure drop."
                     if guard_dominance else "Commit the acquisition maximizer directly."),
        "step_axis": "Design step, with a steady CHT solve per geometry",
    }
    write_json(out, "progress.json", report)
    for stage in (1, 2):
        width = prefix.shape[1]
        x_face = 10 + 20*width/16
        inlet = read_inlet(Path(current["case"]), x_face)
        np.testing.assert_array_equal(inlet["areas_mm2"] > 0, inlet["z_mm"][:, None] > prefix[:, -1])
        np.savez_compressed(out/f"stage{stage}_condition.npz", prefix_mm=prefix, **inlet)
        proposals = model.propose(prefix, inlet["velocity"], n=N_CANDIDATES, z_mm=inlet["z_mm"])
        straight = np.repeat(prefix[:, -1:], 4, axis=1)
        options = [(straight, {"source": "straight boundary extrusion"})]
        for tile, info in proposals:
            np.testing.assert_array_equal(tile[:, 0], prefix[:, -1])
            if not any(np.array_equal(prev, tile) for prev, _ in options):
                options.append((tile, info))
        if len(options) < 4:
            raise RuntimeError("Too few distinct boundary-compatible continuations")
        features = np.stack([tile_features(tile, inlet) for tile, _ in options])
        scales = features.std(axis=0)
        x = (features-features.mean(axis=0))/np.where(scales > 1e-10, scales, 1.)
        separations = distances(x, x)
        warm = [0]
        while len(warm) < 3:
            score = separations[:, warm].min(axis=1)
            score[warm] = -np.inf
            warm.append(int(np.argmax(score)))

        def full_design(i):
            return with_tail(np.column_stack([prefix, options[i][0]]), "extrude")

        observations = [evaluate(full_design(i), f"s{stage}_c{i:02}") for i in warm]
        y = np.array([[r[k] for k in OBJECTIVES] for r in observations])
        gps = [fit(x[warm], column) for column in y.T]
        predictions = [predict(gp, x) for gp in gps]
        mean = np.column_stack([p[0] for p in predictions])
        sd = np.column_stack([p[1] for p in predictions])
        gains = ehvi(mean, sd, y)
        eligible = [i for i in range(len(options)) if i not in warm]
        queried = max(eligible, key=lambda i: gains[i])
        print(f"Stage {stage}: BO evaluates candidate {queried} from {len(eligible)} untested", flush=True)
        queried_result = evaluate(full_design(queried), f"s{stage}_bo{queried:02}")
        measured = dict(zip(warm, observations))
        measured[queried] = queried_result
        q = np.array([queried_result[k] for k in OBJECTIVES])
        dominators = [i for i, yi in zip(warm, y) if np.all(yi <= q) and np.any(yi < q)]
        chosen = queried
        if guard_dominance and dominators:
            chosen = min(dominators, key=lambda i: tuple(measured[i][k] for k in OBJECTIVES))
        selected_result = measured[chosen]
        print(f"Stage {stage}: commit {chosen}, CFD dominators of queried option: {dominators}", flush=True)
        rows = []
        for i, (_, info) in enumerate(options):
            rows.append({"index": i, "source": info, "features": features[i].tolist(),
                         "predicted_mean": mean[i].tolist(), "predicted_sd": sd[i].tolist(),
                         "ehvi": float(gains[i]), "evaluated_initially": i in warm})
        part = {
            "stage": stage, "width_before": width, "face_x_mm": x_face,
            "inlet_case": current["case"], "upstream_sample_x_mm": inlet["sample_x_mm"],
            "inlet_flux_m3_s": inlet["signed_flow_m3_s"], "candidate_count": len(options),
            "warm_indices": warm, "warm_results": observations, "baseline_result": observations[0],
            "selected_index": chosen, "selected_result": selected_result,
            "bo_query_index": queried, "bo_query_result": queried_result, "query_dominators": dominators,
            "gp_models": [metadata(gp) for gp in gps], "candidates": rows,
            "flow_condition_check": flow_condition_check(model, prefix, inlet, proposals),
            "seam_mismatched_pixels": int(np.count_nonzero(prefix[:, -1] != options[chosen][0][:, 0])),
        }
        report["stages"].append(part)
        np.savez_compressed(out/f"stage{stage}_candidates.npz", tiles_mm=np.stack([c[0] for c in options]), features=features)
        np.save(out/f"stage{stage}_selected.npy", options[chosen][0])
        write_json(out, "progress.json", report)
        prefix = np.column_stack([prefix, options[chosen][0]])
        current = evaluate(with_tail(prefix, "open"), "after_stage1") if stage == 1 else selected_result

    np.save(out/"final_height_mm.npy", prefix)
    np.testing.assert_array_equal(np.load(Path(current["case"])/"meshed_height_mm.npy"), prefix)
    report["final_result"] = current
    report["straight_from_seed"] = report["stages"][0]["baseline_result"]
    report["unique_geometries_solved"] = len(evaluated)
    report["final_solid_above_base_mm3"] = float(prefix.sum()*1.25**2)
    report["straight_solid_above_base_mm3"] = float(with_tail(initial, "extrude").sum()*1.25**2)
    for part in report["stages"]:
        final_inlet = read_inlet(Path(current["case"]), part["face_x_mm"])
        with np.load(out/f"stage{part['stage']}_condition.npz") as old:
            areas = old["areas_mm2"]
            valid = areas > 0
            np.testing.assert_allclose(areas, final_inlet["areas_mm2"])
            diff = final_inlet["velocity"][valid]-old["velocity"][valid]
            part["final_vs_prefix_velocity_rms_m_s"] = float(np.sqrt(np.average(np.sum(diff**2, axis=1), weights=areas[valid])))
    write_json(out, "summary.json", report)
    write_json(out, "progress.json", report)
    from sequential_tile_plot import render
    render(out)
    print(f"Completed {len(evaluated)} physical designs: {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition-only", action="store_true",
                        help="Reproduce the first run that committed the BO query without comparing the measured outcomes.")
    parser.add_argument("--checkpoint", type=Path, help="Frozen CPU-trained conditional tile model")
    args = parser.parse_args()
    if args.checkpoint and args.acquisition_only:
        parser.error("--acquisition-only is for the first retrieval experiment")
    main(guard_dominance=not args.acquisition_only, checkpoint=args.checkpoint)
