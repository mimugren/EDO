"""Propose and verify geometrically different continuations of one observed overlap."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run_pattern256 import OUT, OVERLAP, ADVANCE, append, extension, mesh_input, save, seed_map


STAGES = (64, 112, 160, 208)
GROUPS = ("single_paths", "partial_end", "split", "merge", "detached")


def embedding(strip):
    """Compare observed boundaries using heights and occupation on 4×4 bins."""
    cells = strip.reshape(-1, 64, 4, 4, 4)
    return np.concatenate((cells.mean((2, 4)) / 255., (cells > 0).mean((2, 4))), axis=2)


def donor_bank(data, observed, train):
    boundary = embedding(np.rint(observed * 25.5).astype(np.uint8))[0]
    errors = []
    for start in range(0, len(train), 64):
        maps = data[train[start:start + 64]]
        errors.append(np.stack([np.square(embedding(maps[:, :, w-16:w]) - boundary).mean((1, 2))
                                for w in STAGES], axis=1))
    distance = np.concatenate(errors).ravel()
    ids = np.repeat(train, len(STAGES))
    banks = []
    for source_family in range(7):
        subset = np.flatnonzero(ids // 1000 == source_family)
        banks.append(subset[np.argsort(distance[subset], kind="stable")])
    return banks


def make_guides(prefix, seed, draws):
    data = np.load(OUT / "data/heightmaps_uint8.npy", mmap_mode="r")
    with np.load(OUT / "data/splits.npz") as split:
        train = np.sort(split["train"])
    banks = donor_bank(data, prefix[:, -OVERLAP:], train)
    rng = np.random.default_rng(seed)
    def sample(family):
        bank = banks[family]
        rank = int(rng.integers(0, 96 if rng.random() < .75 else len(bank)))
        idx, pos = divmod(int(bank[rank]), len(STAGES))
        source, x = int(train[idx]), STAGES[pos]
        return data[source, :, x:x+ADVANCE], dict(source=source, x=x, boundary_rank=rank)

    # A crossover locates a change of motif within the *free* strip. No pixel of
    # the observed strip is changed and no future from the fixed test case is read.
    for i in range(draws):
        a, parent = sample(i % len(banks))
        kind = i % 4
        meta = dict(first=parent, operation="single donor")
        if kind:
            b, other = sample(int(rng.integers(len(banks))))
            meta["second"] = other
            guide = a.copy()
            if kind == 1:
                cut = int(rng.integers(10, 35))
                guide[:, cut:] = b[:, cut:]
                meta.update(operation="streamwise crossover", cut=cut)
            elif kind == 2:
                cut = int(rng.integers(65, 192))
                guide[cut:] = b[cut:]
                meta.update(operation="transverse crossover", cut=cut)
            else:
                start, end = int(rng.integers(8, 18)), int(rng.integers(28, 40))
                guide[:, start:end] = np.maximum(a[:, start:end], b[:, start:end])
                guide[:, end:] = b[:, end:]
                meta.update(operation="overlapping motifs", start=start, end=end)
        else:
            guide = a
        yield guide.astype(np.float32) / 25.5, meta


def group_of(row):
    """Label by the realized entrance-to-exit connections, independent of source."""
    merges, splits = row["merge_components"], row["split_components"]
    # Distinct groups facilitate inspecting one change at a time.
    if merges and not splits:
        return "merge"
    if splits and not merges:
        return "split"
    if row["detached_max_area"] >= 128 and (row["large_independent"] >= 2
                                            or row["connected_inputs"] == 0):
        return "detached"
    if merges or splits:
        return None
    if 0 < row["connected_inputs"] < row["n_entry"]:
        return "partial_end"
    if row["n_entry"] and row["connected_inputs"] == row["n_entry"] == row["n_exit"] and not row["large_independent"]:
        return "single_paths"
    return None


def inspect(context, free):
    from audit_layout_options import measure
    return measure(np.column_stack((context, free)), local=False)


def unique_representatives(items, prefix, count):
    """Prioritize visible, mesh-resolved structure, then span dissimilar footprints."""
    if not items:
        return []
    signatures = np.stack([mesh_input(append(prefix, a[0]), 64)[:, prefix.shape[1]//4:(prefix.shape[1]+48)//4]
                           for a in items])
    occupancy = signatures > 0
    eligible = []
    for i, sig in enumerate(occupancy):
        if any(np.array_equal(sig, occupancy[j]) for j in eligible):
            continue
        eligible.append(i)
    seam = np.array([np.mean(abs(t[:, 16] - t[:, 15])) for t, _ in items])
    selected = [min(eligible, key=lambda j: (seam[j], j))]
    while len(selected) < min(count, len(eligible)):
        def separation(i):
            return min(np.logical_xor(occupancy[i], occupancy[j]).mean() for j in selected)
        left = [i for i in eligible if i not in selected]
        selected.append(max(left, key=separation))
    return [items[j] for j in selected]


def starting_geometry(args):
    native_source = getattr(args, "prefix_npy", None)
    if native_source is not None:
        if args.previous is not None or args.choose is not None or args.out is None:
            raise ValueError("Use --prefix-npy with an explicit --out")
        return np.load(native_source), args.out, {"prefix_npy": str(native_source.resolve())}
    if (args.previous is None) != (args.choose is None):
        raise ValueError("Supply --previous and --choose together")
    if args.previous is None:
        return seed_map(), args.out or OUT / "layout_search", None
    previous = args.previous
    decision = json.loads((previous / "evaluation/decision.json").read_text(encoding="utf-8"))
    provenance = json.loads((previous / "proposal_provenance.json").read_text(encoding="utf-8"))
    if provenance["model_sha256"] != hashlib.sha256(args.checkpoint.read_bytes()).hexdigest():
        raise ValueError("Continue with the frozen geometry model used for the preceding step")
    current = np.load(previous / "prefix.npy")
    if current.shape != (256, decision["prefix_width"]):
        raise ValueError("Prefix dimensions differ from the CFD decision")
    i = args.choose
    if str(i) not in decision["fine_observations"]:
        raise ValueError("The selected candidate has no refined CFD result")
    tile = extension(current) if i == -1 else np.load(previous / "candidates.npy", mmap_mode="r")[i]
    joined = append(current, tile)
    result = decision["fine_observations"][str(i)]
    np.testing.assert_array_equal(mesh_input(joined, 64), np.load(Path(result["case"]) / "meshed_height_mm.npy"))
    return joined, args.out or previous / f"commit_{i}", dict(previous=str(previous.resolve()), chosen=i, cfd=result)


def main(args):
    from train_layout_decoder import LayoutDecoder
    import torch
    torch.set_num_threads(2)
    prefix, out, previous = starting_geometry(args)
    out.mkdir(exist_ok=True, parents=True)
    if (out / "evaluation/progress.json").exists():
        raise FileExistsError("An evaluation already exists for these candidates")
    if prefix.shape == (256, 256) and previous is not None:
        np.save(out / "final_height_mm.npy", prefix)
        save(out / "final_result.json", previous)
        return
    if prefix.shape[0] != 256 or prefix.shape[1] not in STAGES:
        raise ValueError("Expected a 256-row prefix at a stage boundary")
    context = prefix[:, -OVERLAP:]
    buckets = {k: [] for k in GROUPS}
    raw_counts = dict.fromkeys(GROUPS, 0)
    rng = np.random.default_rng(args.seed)
    for guide, meta in make_guides(prefix, args.seed, args.draws):
        audit = inspect(context, guide)
        group = group_of(audit)
        if group is None:
            continue
        raw_counts[group] += 1
        records = buckets[group]
        if len(records) < args.per_screen:
            records.append((guide, meta))
        else:
            j = int(rng.integers(raw_counts[group]))
            if j < len(records):
                records[j] = (guide, meta)
    print("Raw guide groups", raw_counts, flush=True)
    net = LayoutDecoder.load(args.checkpoint)
    selected = {k: [] for k in GROUPS}
    geometries = [pair for items in buckets.values() for pair in items]
    for start in range(0, len(geometries), 16):
        pairs = geometries[start:start+16]
        decoded = net.decode(context, np.stack([g for g, _ in pairs]))
        for free, (_, meta) in zip(decoded, pairs, strict=True):
            native = np.column_stack((context, free)).astype(np.float32)
            np.testing.assert_array_equal(native[:, :16], context)
            group = group_of(inspect(context, free))
            if group is None:
                continue
            # Require the same relation on the raster actually used for the 64-grid CFD.
            physical = mesh_input(append(prefix, native), 64)
            x = prefix.shape[1] // 4
            near = physical[:, x-4:x+12].repeat(4, axis=0).repeat(4, axis=1)
            if group != group_of(inspect(near[:, :16], near[:, 16:])):
                continue
            selected[group].append((native, meta))
    retained = {k: unique_representatives(selected[k], prefix, args.per_group) for k in GROUPS}
    if not any(retained.values()):
        raise RuntimeError("No decoded proposals retained their measured connections on the physical grid")
    families, tiles, provenance = [], [], []
    for k, rows in retained.items():
        for native, meta in rows:
            families.append(k)
            tiles.append(native)
            provenance.append(meta)
    print("Retained groups", {k: len(v) for k,v in retained.items()}, flush=True)
    np.save(out / "prefix.npy", prefix)
    np.save(out / "candidates.npy", np.stack(tiles))
    save(out / "families.json", families)
    save(out / "proposal_provenance.json", {
        "seed": args.seed, "guide_draws": args.draws, "decoded_count": len(geometries),
        "train_design_count": 5600, "source_rules": 7,
        "raw_guide_group_counts": raw_counts,
        "native_and_physical64_group_counts_before_selection": {k:len(v) for k,v in selected.items()},
        "selection": "Candidate group determined by thresholded decoded geometry on native and 64-grid; single donor or spatial crossover of training-only motifs, pooled to spatial code. No CFD values used to form this pool.",
        "model_path": str(args.checkpoint), "model_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "candidate_parent_records": provenance, "committed_step": previous
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=OUT / "layout_search/model/layout.pt")
    p.add_argument("--previous", type=Path, help="Preceding evaluated step directory")
    p.add_argument("--prefix-npy", type=Path, help="Exact committed native prefix for an offline step")
    p.add_argument("--choose", type=int, help="Measured candidate selected for the next step")
    p.add_argument("--out", type=Path, help="Defaults to a new subdirectory of the selected step")
    p.add_argument("--draws", type=int, default=2400)
    p.add_argument("--seed", type=int, default=914)
    p.add_argument("--per-screen", type=int, default=96)
    p.add_argument("--per-group", type=int, default=4)
    main(p.parse_args())
