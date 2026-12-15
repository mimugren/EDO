"""CPU conditional diffusion refiner for a frozen cVAE; no CFD, BO or PatchGAN.

Training pairs each input map with the frozen cVAE's posterior-mean reconstruction.
The diffusion network learns epsilon from a noised target, the coarse map, t and c.
Unseen conditions and reconstruction of information lost by cVAE are not guaranteed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from model import ConditionalVAE
from train import read_data, save_checkpoint, save_json


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


class Refiner(nn.Module):
    """Small 2-level CNN; t and normalized c are global input channels."""
    def __init__(self, condition_dim: int, channels: int = 16):
        super().__init__()
        if condition_dim < 1 or channels < 2:
            raise ValueError("Invalid dimensions")
        self.condition_dim = condition_dim
        self.input = nn.Sequential(nn.Conv2d(condition_dim + 3, channels, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU())
        self.down = nn.Sequential(nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1), nn.SiLU(),
                                  nn.Conv2d(channels * 2, channels * 2, 3, padding=1), nn.SiLU())
        self.mid = nn.Sequential(nn.Conv2d(channels * 2, channels * 2, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(channels * 2, channels * 2, 3, padding=1), nn.SiLU())
        self.out = nn.Sequential(nn.Conv2d(channels * 3, channels, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(channels, 1, 3, padding=1))

    def forward(self, x_t: torch.Tensor, coarse: torch.Tensor, c: torch.Tensor,
                time_fraction: torch.Tensor) -> torch.Tensor:
        n, _, height, width = x_t.shape
        cond = c.reshape(n, self.condition_dim, 1, 1).expand(-1, -1, height, width)
        time_plane = time_fraction.reshape(n, 1, 1, 1).expand(-1, 1, height, width)
        skip = self.input(torch.cat((x_t, coarse, time_plane, cond), dim=1))
        hidden = self.mid(self.down(skip))
        hidden = F.interpolate(hidden, size=(height, width), mode="nearest")
        return self.out(torch.cat((skip, hidden), dim=1))


def cosine_alpha_bars(steps: int) -> torch.Tensor:
    if steps < 2:
        raise ValueError("diffusion steps must be >= 2")
    t = torch.linspace(0, steps, steps + 1, dtype=torch.float64) / steps
    f = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
    f = f / f[0]
    betas = (1 - f[1:] / f[:-1]).clamp(1e-5, 0.999)
    return torch.cumprod(1 - betas, dim=0).float()


def load_refiner(refiner_path: Path | str, cvae_path: Path | str):
    """Load CPU refiner and verify the exact cVAE checkpoint used for training."""
    checkpoint = torch.load(refiner_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("type") != "conditional_diffusion_refiner":
        raise ValueError("Unsupported refiner checkpoint")
    if sha256(Path(cvae_path)) != checkpoint["cvae_sha256"]:
        raise ValueError("cVAE checkpoint SHA256 does not match refiner training source")
    model = Refiner(**checkpoint["model_config"]).cpu().eval()
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint


@torch.no_grad()
def refine(model: Refiner, checkpoint: dict, coarse: torch.Tensor, c_normalized: torch.Tensor,
           *, seed: int = 20261201, steps: int = 10, strength: float = 1.0) -> torch.Tensor:
    """Deterministic eta=0 DDIM; identical fixed initial noise for every candidate.

    coarse: CPU (N,1,H,W), values [0,1]; c_normalized: CPU (N,C).
    strength < 1 starts from the coarse map with partial forward noise (SDEdit
    style); 1 preserves the original full-noise start. This is not guaranteed to
    preserve or recover fine geometry. Changing model, cVAE, seed, steps,
    strength, schedule or preprocessing changes the map.
    """
    if coarse.ndim != 4 or coarse.shape[1] != 1 or c_normalized.ndim != 2:
        raise ValueError("Expected coarse (N,1,H,W) and c_normalized (N,C)")
    if (len(coarse) != len(c_normalized) or c_normalized.shape[1] != model.condition_dim or
            coarse.device.type != "cpu" or c_normalized.device.type != "cpu" or
            not torch.isfinite(coarse).all() or not torch.isfinite(c_normalized).all()):
        raise ValueError("Mismatched, nonfinite or non-CPU inference input")
    total = int(checkpoint["diffusion_steps"])
    if not math.isfinite(strength) or not 0 < strength <= 1:
        raise ValueError("strength must be finite and in (0,1]")
    start_index = max(0, min(total - 1, math.ceil(strength * total) - 1))
    if not 1 <= steps <= start_index + 1:
        raise ValueError("DDIM steps must be between 1 and start_index + 1 for the chosen strength")
    indices = torch.linspace(start_index, 0, steps, dtype=torch.float64).round().long().tolist()
    alpha_bars = cosine_alpha_bars(total)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((1, 1, coarse.shape[2], coarse.shape[3]), generator=rng,
                        dtype=coarse.dtype, device="cpu")
    context = coarse * 2 - 1
    if strength == 1.0:
        x = noise.expand_as(coarse).clone()
    else:
        start_alpha = alpha_bars[start_index].to(coarse.dtype)
        x = torch.sqrt(start_alpha) * context + torch.sqrt(1 - start_alpha) * noise
    model.eval()
    for index, t in enumerate(indices):
        alpha = alpha_bars[t].to(coarse.dtype)
        frac = torch.full((len(coarse),), t / (total - 1), dtype=coarse.dtype)
        eps = model(x, context, c_normalized, frac)
        x0 = ((x - torch.sqrt(1 - alpha) * eps) / torch.sqrt(alpha)).clamp(-1, 1)
        next_alpha = alpha_bars[indices[index + 1]].to(coarse.dtype) if index + 1 < len(indices) else x.new_tensor(1)
        x = torch.sqrt(next_alpha) * x0 + torch.sqrt(1 - next_alpha) * eps
    return ((x + 1) / 2).clamp(0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cvae", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Resume from latest.pt inside the same --run directory")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--diffusion-steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1 or min(args.channels, args.diffusion_steps) < 2:
        parser.error("epochs, patience, batch size, threads must be positive; channels and diffusion steps >= 2")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")
    if args.resume is not None:
        if args.resume.name != "latest.pt" or args.resume.resolve().parent != args.run.resolve():
            parser.error("--resume must be latest.pt inside the same --run directory")
        if not args.resume.is_file() or not (args.run / "best.pt").is_file():
            parser.error("resume requires an existing latest.pt and best.pt in --run")
    elif args.run.exists():
        parser.error("--run already exists; choose a new directory or resume its latest.pt")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    source = torch.load(args.cvae, map_location="cpu", weights_only=True)
    if source.get("format_version") != 1 or sha256(args.data) != source["dataset_sha256"]:
        raise ValueError("Data do not match cVAE training dataset / unsupported cVAE checkpoint")
    maps, conditions, split, names, _ = read_data(args.data, source["seed"])
    if names != source["condition_names"] or maps.shape[-1] != source["model_config"]["resolution"]:
        raise ValueError("Data shape or condition names do not match cVAE")
    mean = np.asarray(source["condition_mean"], dtype=np.float32)
    scale = np.asarray(source["condition_scale"], dtype=np.float32)
    c = ((conditions - mean) / scale).astype(np.float32)
    cvae = ConditionalVAE(**source["model_config"]).cpu().eval()
    cvae.load_state_dict(source["model_state"])
    for p in cvae.parameters():
        p.requires_grad_(False)
    loaders = {}
    with torch.inference_mode():
        for label, key in ((0, "train"), (1, "validation")):
            idx = np.flatnonzero(split == label)
            x = torch.from_numpy(maps[idx])
            cond = torch.from_numpy(c[idx])
            coarse_parts = []
            for start in range(0, len(x), args.batch_size):
                xx, cc = x[start:start + args.batch_size], cond[start:start + args.batch_size]
                mu, _ = cvae.encode(xx, cc)
                coarse_parts.append(cvae.decode(mu, cc))
            # clone removes inference-tensor status so the tensor can be used by autograd.
            coarse = torch.cat(coarse_parts).clone()
            data = TensorDataset(x, cond, coarse)
            loaders[key] = DataLoader(data, batch_size=args.batch_size, shuffle=(label == 0),
                                      num_workers=0, generator=torch.Generator().manual_seed(args.seed))
    # Ensure detached coarse maps are ordinary tensors, not inference tensors.
    for key, loader in list(loaders.items()):
        x, cond, coarse = loader.dataset.tensors
        coarse = coarse.clone()
        loaders[key] = DataLoader(TensorDataset(x, cond, coarse), batch_size=args.batch_size,
                                  shuffle=(key == "train"), num_workers=0,
                                  generator=torch.Generator().manual_seed(args.seed))
    model_config = {"condition_dim": int(conditions.shape[1]), "channels": args.channels}
    model = Refiner(**model_config).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    alphas = cosine_alpha_bars(args.diffusion_steps)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    info = {"format_version": 1, "type": "conditional_diffusion_refiner", "model_config": model_config,
            "diffusion_steps": args.diffusion_steps, "schedule": "cosine_s0.008_beta_max0.999",
            "cvae_sha256": sha256(args.cvae), "dataset_sha256": sha256(args.data),
            "condition_names": names, "config": config}
    start_time = time.perf_counter()
    history = []
    best, stale = float("inf"), 0
    first_epoch = 1
    if args.resume is None:
        args.run.mkdir(parents=True, exist_ok=False)
        save_json(args.run / "config.json", info)
    else:
        previous = torch.load(args.resume, map_location="cpu", weights_only=True)
        if previous.get("training_state_version") != 1:
            raise ValueError("This checkpoint lacks complete training state and cannot be resumed")
        for key in ("type", "model_config", "diffusion_steps", "schedule", "cvae_sha256",
                    "dataset_sha256", "condition_names"):
            if previous.get(key) != info[key]:
                raise ValueError(f"Resume checkpoint mismatch: {key}")
        for key in ("batch_size", "channels", "diffusion_steps", "learning_rate", "seed"):
            if previous["config"][key] != config[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        previous_threads = int(previous["config"]["threads"])
        if previous_threads != args.threads:
            print(f"WARNING: CPU threads changed from {previous_threads} to {args.threads}; "
                  "floating-point results may differ despite restored optimizer and RNG states.", flush=True)
        first_epoch = int(previous["epoch"]) + 1
        if args.epochs < first_epoch:
            raise ValueError("--epochs is the total target and must exceed the checkpoint epoch")
        best, stale = float(previous["best_validation_epsilon_mse"]), int(previous["stale_epochs"])
        if stale >= args.patience:
            raise ValueError("Saved early-stopping patience is exhausted; increase --patience to continue")
        history = previous["history"]
        model.load_state_dict(previous["model_state"])
        optimizer.load_state_dict(previous["optimizer_state"])
        torch.set_rng_state(previous["torch_rng_state"])
        loaders["train"].generator.set_state(previous["train_loader_rng_state"])
        loaders["validation"].generator.set_state(previous["validation_loader_rng_state"])
        events_path = args.run / "resume_events.json"
        events = json.loads(events_path.read_text(encoding="utf-8")) if events_path.exists() else []
        events.append({"resumed_from_epoch": int(previous["epoch"]), "target_epochs": args.epochs,
                       "patience": args.patience, "checkpoint_sha256": sha256(args.resume),
                       "previous_threads": previous_threads, "threads": args.threads,
                       "threads_changed": previous_threads != args.threads,
                       "note": "Thread changes can change floating-point results despite restored RNG state."})
        save_json(events_path, events)
    status = {"status": "running", "device": "cpu", "resumed_from_epoch": first_epoch - 1}
    save_json(args.run / "status.json", status)
    try:
        for epoch in range(first_epoch, args.epochs + 1):
            epoch_scores = {}
            for key in ("train", "validation"):
                model.train(key == "train")
                # Hold validation noise and times fixed across epochs.
                rng = torch.Generator().manual_seed(args.seed + 8192) if key == "validation" else None
                total, count = 0.0, 0
                with torch.set_grad_enabled(key == "train"):
                    for x0, cond, coarse in loaders[key]:
                        t = torch.randint(args.diffusion_steps, (len(x0),), generator=rng)
                        epsilon = torch.randn(x0.shape, generator=rng)
                        a = alphas[t].reshape(-1, 1, 1, 1)
                        x_t = torch.sqrt(a) * (x0 * 2 - 1) + torch.sqrt(1 - a) * epsilon
                        prediction = model(x_t, coarse * 2 - 1, cond, t.float() / (args.diffusion_steps - 1))
                        loss = F.mse_loss(prediction, epsilon)
                        if not torch.isfinite(loss):
                            raise RuntimeError("Nonfinite diffusion loss")
                        if key == "train":
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            optimizer.step()
                        total += float(loss.detach()) * len(x0)
                        count += len(x0)
                epoch_scores[key] = total / count
            row = {"epoch": epoch, "train_epsilon_mse": epoch_scores["train"],
                   "validation_epsilon_mse": epoch_scores["validation"]}
            history.append(row)
            content = {**info, "model_state": model.state_dict(), "epoch": epoch,
                       "validation_epsilon_mse": epoch_scores["validation"]}
            if epoch_scores["validation"] < best:
                best, stale = epoch_scores["validation"], 0
                save_checkpoint(args.run / "best.pt", content)
            else:
                stale += 1
            # Save at completed epoch boundaries only, including all RNGs used
            # by the noise sampler and DataLoader shuffle. Changing CPU threads
            # can nevertheless change the floating-point numerical results.
            save_checkpoint(args.run / "latest.pt", {**content, "training_state_version": 1,
                "optimizer_state": optimizer.state_dict(), "torch_rng_state": torch.get_rng_state(),
                "train_loader_rng_state": loaders["train"].generator.get_state(),
                "validation_loader_rng_state": loaders["validation"].generator.get_state(),
                "best_validation_epsilon_mse": best, "stale_epochs": stale, "history": history})
            save_json(args.run / "history.json", history)
            status.update(epoch=epoch, best_validation_epsilon_mse=best,
                          elapsed_seconds=time.perf_counter() - start_time)
            save_json(args.run / "status.json", status)
            print(f"epoch={epoch} val_epsilon_mse={best:.6f}", flush=True)
            if stale >= args.patience:
                break
        status.update(status="completed", elapsed_seconds=time.perf_counter() - start_time)
        save_json(args.run / "status.json", status)
    except BaseException as error:
        status.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}",
                      elapsed_seconds=time.perf_counter() - start_time)
        save_json(args.run / "status.json", status)
        raise


if __name__ == "__main__":
    main()
