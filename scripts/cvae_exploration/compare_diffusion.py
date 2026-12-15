"""Development comparison of a frozen cVAE and its diffusion refiner, on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from model import ConditionalVAE
from diffusion_refiner import load_refiner, refine


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(truth: np.ndarray, pred: np.ndarray, gate: float) -> dict:
    absolute = np.abs(truth - pred).mean(axis=(1, 2, 3))
    truth_mask = truth >= gate
    pred_mask = pred >= gate
    intersection = (truth_mask & pred_mask).sum(axis=(1, 2, 3))
    union = (truth_mask | pred_mask).sum(axis=(1, 2, 3))
    iou = np.divide(intersection, union, out=np.ones(len(union), dtype=np.float64), where=union > 0)
    return {"mae": float(absolute.mean()), "iou_at_gate": float(iou.mean()),
            "occupancy_at_gate": float(pred_mask.mean()), "count": len(truth)}


def groove_masks(original: np.ndarray, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Use the known procedural generation recipe, solely for paired evaluation."""
    y, x = np.mgrid[:64, :64]
    in_groove = np.zeros((64, 64), dtype=bool)
    for x0 in np.linspace(7.0, 56.0, int(params["groove_count"])):
        line = x0 + params["groove_flow_orientation_sign"] * params["groove_slope_x_per_y"] * np.abs(y - params["center_y_pixels"])
        in_groove |= np.abs(x-line) <= params["groove_width_pixels"] / 2
    solid = original > 0
    groove = in_groove & solid
    surrounding = (~in_groove) & solid
    if not groove.any() or not surrounding.any():
        raise ValueError("Missing groove or surrounding rib pixels")
    return groove, surrounding


def plot_panels(visuals: np.ndarray, labels: list[str], titles: list[str], title: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, cols = visuals.shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(cols*1.45+1, rows*1.5), squeeze=False, constrained_layout=True)
    for r in range(rows):
        for col in range(cols):
            axes[r, col].imshow(visuals[r, col], cmap="viridis", origin="lower", vmin=0, vmax=1, interpolation="nearest")
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            if r == 0:
                axes[r, col].set_title(titles[col], fontsize=7)
        axes[r, 0].set_ylabel(labels[r].replace("_", "\n"), fontsize=8)
    fig.suptitle(title)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--cvae", required=True, type=Path)
    p.add_argument("--refiner", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--count-per-class", type=int, default=10)
    p.add_argument("--generated-per-class", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--noise-seed", type=int, default=20261201)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--strength", type=float, default=1.0,
                   help="SDEdit noise strength: 1.0 uses full noise; smaller values start with less noise")
    p.add_argument("--gate", type=float, default=0.05)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if (min(args.count_per_class, args.generated_per_class, args.steps, args.threads) < 1
            or not 0 < args.gate < 1 or not 0 < args.strength <= 1):
        p.error("Counts, steps and threads must be positive; gate and strength must be in (0,1] (gate excludes 1)")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    cvae_ckpt = torch.load(args.cvae, map_location="cpu", weights_only=True)
    if sha256(args.data) != cvae_ckpt["dataset_sha256"]:
        raise ValueError("Development data do not match the cVAE training dataset")
    with np.load(args.data, allow_pickle=False) as data:
        maps = np.asarray(data["maps"], dtype=np.float32)
        conditions = np.asarray(data["conditions"], dtype=np.float32)
        split = np.asarray(data["split"])
        names = data["condition_names"].tolist()
    if names != cvae_ckpt["condition_names"] or maps.ndim != 4 or maps.shape[1:] != (1, 64, 64):
        raise ValueError("Unexpected condition names or map format")
    if conditions.shape != (len(maps), len(names)) or not np.isin(conditions, [0, 1]).all() or not np.all(conditions.sum(axis=1) == 1):
        raise ValueError("Expected one-hot conditions")
    with args.records.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    if len(records) != len(maps):
        raise ValueError("Record count does not match data")
    rng = np.random.default_rng(args.seed)
    chosen_by_class = []
    for cls in range(len(names)):
        candidates = np.flatnonzero((split == 1) & (conditions[:, cls] == 1))
        if len(candidates) < args.count_per_class:
            raise ValueError(f"Too few validation samples in {names[cls]}")
        chosen_by_class.append(np.sort(rng.choice(candidates, size=args.count_per_class, replace=False)))
    selected = np.concatenate(chosen_by_class)
    for index in selected:
        rec = records[index]
        if rec["index"] != int(index) or rec["family"] != names[int(conditions[index].argmax())] or rec["map_sha256"] != hashlib.sha256(maps[index, 0].tobytes()).hexdigest():
            raise ValueError(f"Record does not match source data at index {index}")
    means = np.asarray(cvae_ckpt["condition_mean"], dtype=np.float32)
    scales = np.asarray(cvae_ckpt["condition_scale"], dtype=np.float32)
    c_norm = (conditions[selected] - means) / scales
    truth = maps[selected]
    cvae = ConditionalVAE(**cvae_ckpt["model_config"]).cpu().eval()
    cvae.load_state_dict(cvae_ckpt["model_state"])
    refiner, refiner_ckpt = load_refiner(args.refiner, args.cvae)
    if refiner_ckpt["condition_names"] != names:
        raise ValueError("Refiner condition names differ")
    started = time.perf_counter()
    with torch.inference_mode():
        coarse, _, _, _ = cvae(torch.from_numpy(truth), torch.from_numpy(c_norm), sample=False)
        refined = refine(refiner, refiner_ckpt, coarse, torch.from_numpy(c_norm), seed=args.noise_seed, steps=args.steps,
                         strength=args.strength)
    coarse = coarse.numpy()
    refined = refined.numpy()
    elapsed_reconstruction = time.perf_counter() - started
    if refined.shape != truth.shape or not np.isfinite(refined).all():
        raise ValueError("Invalid refiner output")
    class_results = {}
    for cls, name in enumerate(names):
        sl = slice(cls * args.count_per_class, (cls + 1) * args.count_per_class)
        class_results[name] = {"cvae": metrics(truth[sl], coarse[sl], args.gate),
                               "refined": metrics(truth[sl], refined[sl], args.gate)}
    groove_results = []
    for row, index in enumerate(selected):
        if records[index]["family"] != "herringbone_grooves":
            continue
        g, r = groove_masks(truth[row, 0], records[index]["parameters"])
        target_contrast = float(truth[row, 0][r].mean() - truth[row, 0][g].mean())
        item = {"index": int(index), "target_contrast": target_contrast}
        for label, pred in (("cvae", coarse), ("refined", refined)):
            values = pred[row, 0]
            contrast = float(values[r].mean() - values[g].mean())
            item[label] = {"groove_height_mae": float(np.abs(values[g] - truth[row, 0][g]).mean()),
                           "contrast": contrast, "contrast_abs_error": abs(contrast-target_contrast)}
        groove_results.append(item)
    def avg(key: str, field: str) -> float:
        return float(np.mean([x[key][field] for x in groove_results]))
    if not groove_results:
        raise ValueError("No herringbone samples in selected validation rows")
    groove_summary = {"count": len(groove_results),
                      "target_mean_contrast": float(np.mean([x["target_contrast"] for x in groove_results])),
                      "cvae": {k: avg("cvae", k) for k in ("groove_height_mae", "contrast", "contrast_abs_error")},
                      "refined": {k: avg("refined", k) for k in ("groove_height_mae", "contrast", "contrast_abs_error")},
                      "definition": "Known source groove pixels and remaining rib pixels; mean rib height minus mean groove height. Locations are known only for paired reconstruction evaluation."}
    z = np.random.default_rng(args.seed + 1).standard_normal((args.generated_per_class, cvae_ckpt["model_config"]["latent_dim"])).astype(np.float32)
    gen_coarse = np.empty((len(names), args.generated_per_class, 1, 64, 64), dtype=np.float32)
    gen_refined = np.empty_like(gen_coarse)
    with torch.inference_mode():
        for cls in range(len(names)):
            c = np.zeros((args.generated_per_class, len(names)), dtype=np.float32)
            c[:, cls] = 1
            norm = torch.from_numpy((c-means)/scales)
            raw = cvae.decode(torch.from_numpy(z), norm)
            gen_coarse[cls] = raw.numpy()
            gen_refined[cls] = refine(refiner, refiner_ckpt, raw, norm, seed=args.noise_seed, steps=args.steps,
                                     strength=args.strength).numpy()
    recon_show = min(args.count_per_class, 3)
    recon_images = np.empty((len(names), recon_show*3, 64, 64), dtype=np.float32)
    for cls in range(len(names)):
        for j in range(recon_show):
            idx = cls*args.count_per_class+j
            recon_images[cls, j*3:j*3+3] = [truth[idx, 0], coarse[idx, 0], refined[idx, 0]]
    gen_images = np.empty((len(names), args.generated_per_class*2, 64, 64), dtype=np.float32)
    for cls in range(len(names)):
        for j in range(args.generated_per_class):
            gen_images[cls, j*2] = gen_coarse[cls, j, 0]
            gen_images[cls, j*2+1] = gen_refined[cls, j, 0]
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"scope": "Development comparison on selected validation rows; not an independent final test.",
              "data_sha256": sha256(args.data), "records_sha256": sha256(args.records),
              "cvae_sha256": sha256(args.cvae), "refiner_sha256": sha256(args.refiner),
              "cvae_epoch": cvae_ckpt.get("epoch"), "refiner_epoch": refiner_ckpt.get("epoch"),
              "selection_seed": args.seed, "noise_seed": args.noise_seed, "steps": args.steps,
              "strength": args.strength,
              "selected_validation_indices": selected.tolist(), "gate": args.gate,
              "reconstruction_inference_seconds": elapsed_reconstruction,
              "overall": {"cvae": metrics(truth, coarse, args.gate), "refined": metrics(truth, refined, args.gate)},
              "classes": class_results, "herringbone_groove": groove_summary,
              "limitations": "Reconstruction is paired; random z generation has no ground-truth map. Same procedural training distribution, no CFD or new-class generalization evaluated. Fixed noise does not demonstrate diffusion is helpful or physically valid."}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (args.output / "herringbone_per_sample.json").write_text(json.dumps(groove_results, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(args.output / "examples.npz", selected_indices=selected, truth=truth, coarse=coarse,
                        refined=refined, z=z, generated_coarse=gen_coarse, generated_refined=gen_refined,
                        condition_names=np.asarray(names))
    plot_panels(recon_images, names, ["input", "cVAE", "refined"]*recon_show,
                "Development validation: matched input, cVAE and diffusion", args.output / "reconstruction_comparison.png")
    plot_panels(gen_images, names, [f"z{j+1} {x}" for j in range(args.generated_per_class) for x in ("cVAE", "refined")],
                "Same z and c: cVAE vs diffusion (no ground truth)", args.output / "generation_comparison.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
