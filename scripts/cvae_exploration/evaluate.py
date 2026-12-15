"""Evaluate a one-hot conditional VAE on a held-out split using CPU only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import ConditionalVAE


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def panel(maps: np.ndarray, labels: list[str], output: Path, *, title: str, column_titles: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, cols = maps.shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5 + 1, rows * 1.55), squeeze=False,
                             constrained_layout=True)
    for row in range(rows):
        for col in range(cols):
            axes[row, col].imshow(maps[row, col], cmap="viridis", origin="lower", vmin=0, vmax=1,
                                  interpolation="nearest")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(column_titles[col], fontsize=8)
        axes[row, 0].set_ylabel(labels[row].replace("_", "\n"), fontsize=8)
    fig.suptitle(title)
    fig.savefig(output, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--count-per-class", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--split", choices=("test", "all"), default="test",
                        help="Evaluate held-out test rows or all rows in the provided dataset")
    parser.add_argument("--allow-external-data", action="store_true",
                        help="Allow a dataset whose hash differs from the training dataset")
    args = parser.parse_args()
    if not 0 <= args.gate <= 1 or args.count_per_class < 2 or args.threads < 1:
        parser.error("gate must be in [0,1]; count >= 2 and threads >= 1")
    torch.set_num_threads(args.threads)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    data_hash = file_hash(args.data)
    if ckpt["dataset_sha256"] != data_hash and not args.allow_external_data:
        raise ValueError("Checkpoint and evaluation dataset hashes differ")
    with np.load(args.data, allow_pickle=False) as archive:
        maps = archive["maps"].astype(np.float32)
        conditions = archive["conditions"].astype(np.float32)
        split = archive["split"]
        condition_names = archive["condition_names"].tolist()
    if condition_names != ckpt["condition_names"]:
        raise ValueError("Condition names differ")
    if maps.ndim == 3:
        maps = maps[:, None]
    classes = len(condition_names)
    if conditions.shape != (len(maps), classes) or not np.allclose(conditions.sum(1), 1) or not np.isin(conditions, [0, 1]).all():
        raise ValueError("This evaluation expects one-hot classes")
    test_ids = np.flatnonzero(split == 2) if args.split == "test" else np.arange(len(maps))
    if not len(test_ids):
        raise ValueError("No test data")
    c_mean = np.array(ckpt["condition_mean"], dtype=np.float32)
    c_scale = np.array(ckpt["condition_scale"], dtype=np.float32)
    model = ConditionalVAE(**ckpt["model_config"]).cpu().eval()
    model.load_state_dict(ckpt["model_state"])
    reconstructed = np.empty_like(maps[test_ids])
    with torch.inference_mode():
        for start in range(0, len(test_ids), 64):
            ids = test_ids[start:start + 64]
            pred, _, _, _ = model(torch.from_numpy(maps[ids]),
                                  torch.from_numpy((conditions[ids] - c_mean) / c_scale), sample=False)
            reconstructed[start:start + len(ids)] = pred.numpy()
    truth = maps[test_ids]
    truth_mask, pred_mask = truth >= args.gate, reconstructed >= args.gate
    intersections = (truth_mask & pred_mask).sum(axis=(1, 2, 3))
    unions = (truth_mask | pred_mask).sum(axis=(1, 2, 3))
    iou = np.divide(intersections, unions, out=np.ones_like(intersections, dtype=np.float64), where=unions > 0)
    l1 = np.abs(truth - reconstructed).mean(axis=(1, 2, 3))
    classes_test = conditions[test_ids].argmax(1)
    stats = {}
    pairs = np.empty((classes, 6, maps.shape[-2], maps.shape[-1]), dtype=np.float32)
    selected = []
    for cls, name in enumerate(condition_names):
        ids = np.flatnonzero(classes_test == cls)
        if len(ids) < 3:
            raise ValueError(f"Need at least 3 test examples for {name}")
        selected.append(test_ids[ids[:3]].tolist())
        for j, row in enumerate(ids[:3]):
            pairs[cls, 2*j] = truth[row, 0]
            pairs[cls, 2*j+1] = reconstructed[row, 0]
        stats[name] = {"test_count": int(len(ids)), "reconstruction_mae": float(l1[ids].mean()),
                       "reconstruction_iou_at_gate": float(iou[ids].mean()),
                       "source_occupancy_at_gate": float(truth_mask[ids].mean()),
                       "reconstructed_occupancy_at_gate": float(pred_mask[ids].mean())}
    z = np.random.default_rng(args.seed).standard_normal((args.count_per_class, ckpt["model_config"]["latent_dim"])).astype(np.float32)
    generated = np.empty((classes, args.count_per_class, *maps.shape[1:]), dtype=np.float32)
    with torch.inference_mode():
        for cls in range(classes):
            condition = np.zeros((args.count_per_class, classes), dtype=np.float32)
            condition[:, cls] = 1
            generated[cls] = model.decode(torch.from_numpy(z), torch.from_numpy((condition-c_mean)/c_scale)).numpy()
    for cls, name in enumerate(condition_names):
        pairs_l1 = [np.abs(generated[cls, i] - generated[cls, j]).mean()
                    for i in range(args.count_per_class) for j in range(i+1, args.count_per_class)]
        stats[name]["generated_occupancy_at_gate"] = float((generated[cls] >= args.gate).mean())
        stats[name]["generated_pairwise_heightmap_l1"] = float(np.mean(pairs_l1))
        stats[name]["generated_max_height_mean"] = float(generated[cls].max(axis=(1,2,3)).mean())
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": file_hash(args.checkpoint),
              "training_data_sha256": ckpt["dataset_sha256"], "evaluation_data_sha256": data_hash,
              "same_dataset_as_training": data_hash == ckpt["dataset_sha256"],
              "evaluation_split": args.split, "checkpoint_epoch": ckpt["epoch"], "device": "cpu",
              "reconstruction_method": "posterior mean; selected evaluation rows", "test_count": len(test_ids),
              "reconstruction_mae": float(l1.mean()), "reconstruction_iou_at_gate": float(iou.mean()),
              "gate": args.gate, "classes": stats, "example_test_indices": selected,
              "generated_per_class": args.count_per_class, "generated_seed": args.seed,
              "generation_method": "same independent standard-normal z samples for each class; one-hot c",
              "limitations": "Independence depends on the evaluation dataset provenance, not just its hash. Gate IoU is sensitive to the chosen threshold. Pairwise L1 is not proof of meaningful diversity. Generated class fidelity, physical validity, noise reduction, unseen-class generalization and CFD performance are not verified."}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(args.output / "examples.npz", generated=generated, z=z, reconstruction_pairs=pairs,
                        selected_test_indices=np.asarray(selected), condition_names=np.asarray(condition_names))
    panel(pairs, condition_names, args.output / "reconstructions.png",
          title="Evaluation inputs and deterministic reconstructions", column_titles=["input", "recon"] * 3)
    panel(generated[:, :, 0], condition_names, args.output / "generated.png",
          title="Samples from N(0,I); same z values across classes", column_titles=[f"z {i+1}" for i in range(args.count_per_class)])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
