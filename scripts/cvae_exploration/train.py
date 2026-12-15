"""Train a conditional heightmap VAE on CPU. Does not run CFD or BO.

NPZ: maps (N,H,W) or (N,1,H,W), conditions (N,C), optional split (0/1/2),
optional condition_names (C unicode strings). Example only, not an execution:
python scripts/cvae_exploration/train.py --data DATA.npz --run RUN_DIRECTORY
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import ConditionalVAE, LatentDiscriminator, loss_terms


def read_data(path: Path, seed: int):
    with np.load(path, allow_pickle=False) as data:
        if "maps" not in data or "conditions" not in data:
            raise ValueError("NPZ must contain maps and conditions")
        maps = np.asarray(data["maps"], dtype=np.float32)
        conditions = np.asarray(data["conditions"], dtype=np.float32)
        split = np.asarray(data["split"]) if "split" in data else None
        names = data["condition_names"].tolist() if "condition_names" in data else None
    if maps.ndim == 3:
        maps = maps[:, None, :, :]
    if maps.ndim != 4 or maps.shape[1] != 1 or maps.shape[2] != maps.shape[3]:
        raise ValueError("maps must be (N,H,W) or (N,1,H,W), with square maps")
    if conditions.ndim != 2 or conditions.shape[0] != len(maps) or conditions.shape[1] < 1:
        raise ValueError("conditions must have shape (N,C), C >= 1")
    if len(maps) < 10 or not np.isfinite(maps).all() or not np.isfinite(conditions).all():
        raise ValueError("At least 10 samples and finite map and condition values are required")
    if maps.min() < 0 or maps.max() > 1:
        raise ValueError("Normalized map heights must lie within [0,1]")
    if names is None:
        names = [f"condition_{i}" for i in range(conditions.shape[1])]
    if not isinstance(names, list) or len(names) != conditions.shape[1] or any(
            not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("condition_names must contain one unique nonempty string per column")
    if split is None:
        # Split by shape before fitting any condition statistics.
        order = np.random.default_rng(seed).permutation(len(maps))
        split = np.zeros(len(maps), dtype=np.int8)
        split[order[int(0.8 * len(maps)):int(0.9 * len(maps))]] = 1
        split[order[int(0.9 * len(maps)):]] = 2
        split_source = "seeded random 80/10/10"
    else:
        if split.ndim != 1 or len(split) != len(maps) or not np.isin(split, [0, 1, 2]).all():
            raise ValueError("split must be a length-N vector of 0=train, 1=validation, 2=test")
        split = split.astype(np.int8)
        split_source = "input NPZ"
    if any(not (split == value).any() for value in (0, 1, 2)):
        raise ValueError("training, validation, and test splits must each be nonempty")
    return maps, conditions, split, names, split_source


def save_json(path: Path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path: Path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Input NPZ with maps, conditions and optional split")
    parser.add_argument("--run", type=Path, required=True, help="New directory; an existing directory is never overwritten")
    parser.add_argument("--seed", type=int, default=2609)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--reconstruction-mode", choices=("l1", "balanced"), default="l1",
                        help="balanced gives foreground and background equal per-sample weight")
    parser.add_argument("--foreground-threshold", type=float, default=0.05,
                        help="Target height >= threshold is foreground for balanced reconstruction")
    parser.add_argument("--kl-weight", type=float, default=0.001)
    parser.add_argument("--adv-weight", type=float, default=0.01,
                        help="Latent prior adversarial weight; set 0 to disable. Not a shape-noise guarantee.")
    parser.add_argument("--adv-warmup", type=int, default=5,
                        help="Number of initial epochs with no adversarial updates")
    parser.add_argument("--tv-weight", type=float, default=0.0,
                        help="Optional output TV penalty; may erase small fins or grooves")
    args = parser.parse_args()
    if min(args.threads, args.latent_dim, args.base_channels, args.batch_size, args.epochs, args.patience) < 1:
        parser.error("threads, dimensions, batch size, epochs, and patience must be positive")
    if (not np.isfinite([args.learning_rate, args.kl_weight, args.adv_weight, args.tv_weight,
                         args.foreground_threshold]).all()
            or args.learning_rate <= 0 or min(args.kl_weight, args.adv_weight, args.tv_weight) < 0
            or args.adv_warmup < 0 or not 0 <= args.foreground_threshold <= 1):
        parser.error("learning rate must be positive; weights and warmup nonnegative; threshold in [0,1]")
    if args.adv_weight > 0 and args.epochs <= args.adv_warmup:
        parser.error("epochs must exceed adversarial warmup when adversarial learning is enabled")
    maps, conditions, split, names, split_source = read_data(args.data, args.seed)
    train_conditions = conditions[split == 0].astype(np.float64)
    mean = train_conditions.mean(axis=0)
    deviation = train_conditions.std(axis=0)
    constant = deviation < 1e-8
    scale = np.where(constant, 1.0, deviation)
    normalized = ((conditions.astype(np.float64) - mean) / scale).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Condition normalization produced nonfinite values")
    model_config = {"resolution": int(maps.shape[-1]), "condition_dim": int(conditions.shape[1]),
                    "latent_dim": args.latent_dim, "base_channels": args.base_channels}
    if model_config["resolution"] < 16 or model_config["resolution"] % 8:
        raise ValueError("Map resolution must be at least 16 and divisible by 8")
    args.run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    model = ConditionalVAE(**model_config).to(device)
    discriminator = LatentDiscriminator(args.latent_dim).to(device) if args.adv_weight > 0 else None
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    disc_optimizer = (torch.optim.Adam(discriminator.parameters(), lr=args.learning_rate)
                      if discriminator is not None else None)
    bce = nn.BCEWithLogitsLoss()
    loaders = {}
    for code, name in ((0, "train"), (1, "validation")):
        indices = np.flatnonzero(split == code)
        dataset = TensorDataset(torch.from_numpy(maps[indices]), torch.from_numpy(normalized[indices]))
        generator = torch.Generator().manual_seed(args.seed)
        loaders[name] = DataLoader(dataset, batch_size=args.batch_size, shuffle=(code == 0),
                                   num_workers=0, generator=generator)
    digest = hashlib.sha256()
    with args.data.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    run_config = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    provenance = {"format_version": 1, "model_config": model_config, "condition_names": names,
                  "condition_mean": mean.tolist(), "condition_scale": scale.tolist(),
                  "condition_min": train_conditions.min(axis=0).tolist(),
                  "condition_max": train_conditions.max(axis=0).tolist(),
                  "condition_constant_mask": constant.tolist(),
                  "constant_condition_names": [name for name, is_constant in zip(names, constant) if is_constant],
                  "dataset_sha256": digest.hexdigest(), "split_source": split_source,
                  "seed": args.seed, "run_config": run_config}
    if constant.any():
        print("WARNING: Constant training conditions cannot teach the effect of varying these values: " +
              ", ".join(provenance["constant_condition_names"]), flush=True)
    save_json(args.run / "run_config.json", {**provenance, "device": "cpu",
              "split_sizes": {str(k): int((split == k).sum()) for k in (0, 1, 2)},
              "note": "Latent adversarial prior matching does not evaluate shape or guarantee noise reduction."})
    np.save(args.run / "split.npy", split, allow_pickle=False)
    history = []
    best = float("inf")
    stale = 0
    started = time.perf_counter()
    status = {"status": "running", "device": "cpu"}
    save_json(args.run / "status.json", status)
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            sums = {key: 0.0 for key in ("reconstruction", "mae", "kl", "tv", "adversarial", "discriminator")}
            count = 0
            for x, c in loaders["train"]:
                x, c = x.to(device), c.to(device)
                prediction, mu, logvar, z = model(x, c)
                active = discriminator is not None and epoch > args.adv_warmup
                disc_loss = torch.zeros((), device=device)
                if active:
                    discriminator.train()
                    disc_optimizer.zero_grad(set_to_none=True)
                    real_logits = discriminator(torch.randn_like(z))
                    encoded_logits = discriminator(z.detach())
                    disc_loss = (bce(real_logits, torch.ones_like(real_logits)) +
                                 bce(encoded_logits, torch.zeros_like(encoded_logits))) / 2
                    disc_loss.backward()
                    disc_optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                terms = loss_terms(prediction, x, mu, logvar, reconstruction_mode=args.reconstruction_mode,
                                   foreground_threshold=args.foreground_threshold)
                adv_loss = torch.zeros((), device=device)
                if active:
                    # Gradients flow through D into z, but D is not updated by this step.
                    for parameter in discriminator.parameters():
                        parameter.requires_grad_(False)
                    encoded_logits = discriminator(z)
                    adv_loss = bce(encoded_logits, torch.ones_like(encoded_logits))
                loss = (terms["reconstruction"] + args.kl_weight * terms["kl"] +
                        args.tv_weight * terms["tv"] + args.adv_weight * adv_loss)
                if not torch.isfinite(loss) or not torch.isfinite(disc_loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                if active:
                    for parameter in discriminator.parameters():
                        parameter.requires_grad_(True)
                batch = len(x)
                count += batch
                for key, value in terms.items():
                    sums[key] += float(value.detach()) * batch
                sums["adversarial"] += float(adv_loss.detach()) * batch
                sums["discriminator"] += float(disc_loss.detach()) * batch
            model.eval()
            val = {key: 0.0 for key in ("reconstruction", "mae", "kl", "tv")}
            val_count = 0
            with torch.inference_mode():
                for x, c in loaders["validation"]:
                    pred, mu, logvar, _ = model(x.to(device), c.to(device), sample=False)
                    terms = loss_terms(pred, x, mu, logvar, reconstruction_mode=args.reconstruction_mode,
                                       foreground_threshold=args.foreground_threshold)
                    val_count += len(x)
                    for key, value in terms.items():
                        val[key] += float(value) * len(x)
            val = {key: value / val_count for key, value in val.items()}
            score = val["reconstruction"] + args.kl_weight * val["kl"] + args.tv_weight * val["tv"]
            if not np.isfinite(score):
                raise RuntimeError("Nonfinite validation loss")
            eligible = discriminator is None or epoch > args.adv_warmup
            row = {"epoch": epoch, "train": {key: value / count for key, value in sums.items()},
                   "validation": val, "validation_selection_score": score,
                   "adversarial_active": bool(discriminator is not None and epoch > args.adv_warmup),
                   "eligible_for_best": eligible}
            history.append(row)
            state = {**provenance, "model_state": model.state_dict(), "epoch": epoch,
                     "validation_selection_score": score}
            save_checkpoint(args.run / "latest.pt", state)
            if eligible and score < best:
                best, stale = score, 0
                save_checkpoint(args.run / "best.pt", state)
            elif eligible:
                stale += 1
            save_json(args.run / "history.json", history)
            status.update(epoch=epoch, best_validation_score=best if np.isfinite(best) else None,
                          elapsed_seconds=time.perf_counter() - started)
            save_json(args.run / "status.json", status)
            print(f"epoch={epoch} val_reconstruction={val['reconstruction']:.6f} "
                  f"val_mae={val['mae']:.6f} val_score={score:.6f}", flush=True)
            if stale >= args.patience:
                break
        status.update(status="completed", elapsed_seconds=time.perf_counter() - started)
        save_json(args.run / "status.json", status)
    except Exception as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}",
                      elapsed_seconds=time.perf_counter() - started)
        save_json(args.run / "status.json", status)
        raise


if __name__ == "__main__":
    main()
