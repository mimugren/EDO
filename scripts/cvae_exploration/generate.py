"""Generate CPU heightmaps from a frozen cVAE checkpoint; no CFD is run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import ConditionalVAE


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--conditions", type=float, nargs="+", required=True,
                        help="Raw condition values, in the order saved in the checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New .npz file")
    parser.add_argument("--z-file", type=Path, help="Optional .npy of shape (latent_dim,) or (N, latent_dim)")
    parser.add_argument("--count", type=int, help="Number to draw; defaults to 1 or the number of input z rows")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must end in .npz")
    if args.count is not None and args.count < 1 or args.threads < 1:
        parser.error("--count and --threads must be positive")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    config = checkpoint["model_config"]
    condition = np.asarray(args.conditions, dtype=np.float32)
    if condition.shape != (config["condition_dim"],) or not np.isfinite(condition).all():
        raise ValueError("Conditions must be finite and match checkpoint condition_dim")
    mean = np.asarray(checkpoint["condition_mean"], dtype=np.float32)
    scale = np.asarray(checkpoint["condition_scale"], dtype=np.float32)
    low = np.asarray(checkpoint["condition_min"], dtype=np.float32)
    high = np.asarray(checkpoint["condition_max"], dtype=np.float32)
    if any(v.shape != condition.shape or not np.isfinite(v).all() for v in (mean, scale, low, high)) or np.any(scale <= 0):
        raise ValueError("Invalid condition statistics in checkpoint")
    if args.z_file:
        z = np.asarray(np.load(args.z_file, allow_pickle=False), dtype=np.float32)
        if z.ndim == 1:
            z = z[None, :]
        if z.ndim != 2 or z.shape[1] != config["latent_dim"] or not np.isfinite(z).all():
            raise ValueError("Invalid latent coordinates")
        if args.count is not None and args.count != len(z):
            raise ValueError("--count must match the rows in --z-file")
    else:
        z = np.random.default_rng(args.seed).standard_normal((args.count or 1, config["latent_dim"])).astype(np.float32)
    normalized = (condition - mean) / scale
    conditions = np.broadcast_to(condition, (len(z), len(condition))).copy()
    c_normalized = np.broadcast_to(normalized, conditions.shape).copy()
    model = ConditionalVAE(**config).cpu().eval()
    model.load_state_dict(checkpoint["model_state"])
    with torch.no_grad():
        maps = model.decode(torch.from_numpy(z), torch.from_numpy(c_normalized)).numpy()
    outside = ((condition < low) | (condition > high)).tolist()
    metadata = {
        "checkpoint_sha256": sha256(args.checkpoint),
        "model_config": config,
        "condition_names": checkpoint["condition_names"],
        "outside_per_condition_training_range": outside,
        "range_check_note": "Per-condition bounds only; they do not establish that a combination was represented in training.",
        "seed": args.seed if args.z_file is None else None,
        "z_file_sha256": sha256(args.z_file) if args.z_file else None,
        "device": "cpu",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez_compressed(output, maps=maps, conditions=conditions, z=z,
                            metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    print(f"Wrote {len(z)} raw heightmaps to {args.output}")
    if any(outside):
        print("Warning: at least one condition is outside its training range; see metadata.")


if __name__ == "__main__":
    main()
