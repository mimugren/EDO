"""Measure next-pattern alternatives for one fixed prefix, with CFD as the oracle."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from pilot_gp import distances, fit, predict
from sequential_tile_cfd import solve
from sequential_tile_flow import read_inlet, tile_features


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/pattern256_20261208"
OVERLAP = 16
ADVANCE = 48
SCREEN = 32
VERIFY = 64


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def seed_map():
    # The float master and quantized training cache share coordinates; use the
    # cache's height precision for both the neural generator and all controls.
    a = np.load(OUT/"data"/"seed_1003_height_mm.npy")
    assert a.shape == (256,256)
    return (np.rint(np.clip(a[:, :64],0,10)*25.5).astype(np.float32)/25.5).copy()


def mesh_input(prefix, resolution):
    side, width = prefix.shape
    scale = 256//resolution
    if side != 256 or 256%resolution or width%scale:
        raise ValueError("The prefix must end on a CFD cell face")
    grid = np.zeros((resolution,resolution), dtype=float)
    h = prefix.reshape(resolution,scale,width//scale,scale).mean(axis=(1,3),dtype=float)
    grid[:, :width//scale] = np.floor(h+.5)
    return grid


def physical(prefix, resolution):
    grid = mesh_input(prefix, resolution)
    tag = hashlib.sha256(np.ascontiguousarray(grid,dtype="<f8").tobytes()).hexdigest()[:16]
    for iterations in (1000,2000,4000):
        name = f"p256_g{resolution}_{tag}_i{iterations}"
        r = solve(grid,name,iterations=iterations)
        if all(r["checks"].values()):
            return r
    raise RuntimeError(f"No validated CFD result for {name}: {r['checks']}")


def extension(prefix):
    return np.column_stack((prefix[:, -OVERLAP:],np.repeat(prefix[:, -1:],ADVANCE,axis=1)))


def append(prefix, pattern):
    assert pattern.shape == (256,64)
    np.testing.assert_array_equal(prefix[:, -OVERLAP:], pattern[:, :OVERLAP])
    return np.column_stack((prefix,pattern[:,OVERLAP:]))


def describe(tile, inlet):
    coarse = tile[:,OVERLAP:].reshape(16,16,ADVANCE).mean(axis=1)
    return tile_features(coarse,inlet)


def nondominated(records):
    ids = list(records)
    obj = np.array([[records[i][k] for k in ("base_max_C","pressure_drop_Pa")] for i in ids])
    return [i for i,row in zip(ids,obj) if not np.any(np.all(obj<=row,axis=1) & np.any(obj<row,axis=1))]


def run_step(checkpoint, previous=None, chosen=None):
    import torch
    from train_pattern256 import PatternModel
    from run_sequential_tile_poc import ehvi
    torch.set_num_threads(2)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if previous is None:
        prefix = seed_map()
        out = OUT/"first_step"
    else:
        previous = Path(previous)
        prior = json.loads((previous/"decision.json").read_text(encoding="utf-8"))
        if prior["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError("Continue with the same frozen geometry model")
        if str(chosen) not in prior["fine_observations"]:
            raise ValueError("The chosen pattern must have a measured, refined-grid CFD result")
        prefix_path = previous/"prefix.npy"
        if not prefix_path.exists() and prior["prefix_width"] == 64:
            prefix_path = previous/"pattern1.npy"
        prefix = append(np.load(prefix_path), np.load(previous/"candidates.npy")[chosen])
        out = previous/f"commit_{chosen:02d}"
    out.mkdir(parents=True,exist_ok=True)
    width = prefix.shape[1]
    if width == 256:
        np.save(out/"final_height_mm.npy",prefix)
        save(out/"final_result.json",{"selected_id":chosen,"decision":str(previous/"decision.json"),
                                      "shape_yx":list(prefix.shape),"cfd":prior["fine_observations"][str(chosen)]})
        return
    if width not in (64,112,160,208):
        raise ValueError("Expected a prefix with one to four committed patterns")
    context = prefix[:, -OVERLAP:].copy()
    model = PatternModel.load(checkpoint)
    proposed = model.propose(context, n=24, seed=120826)
    records = [(extension(prefix), {"role":"straight control"})] + list(proposed)
    tiles = np.stack([a for a,_ in records]).astype(np.float32)
    np.testing.assert_equal(tiles[:, :, :OVERLAP], np.broadcast_to(context,(len(tiles),256,16)))
    if not np.isfinite(tiles).all() or tiles.min()<0 or tiles.max()>10.00001:
        raise ValueError("Invalid native heightmap")
    np.save(out/"prefix.npy",prefix)
    if width == 64:
        np.save(out/"pattern1.npy",prefix)
    np.save(out/"candidates.npy",tiles)

    seed_result = physical(prefix,SCREEN)
    inlet = read_inlet(Path(seed_result["case"]),10+20*width/256,ny=16)
    np.savez_compressed(out/"inlet_condition.npz", **inlet)
    assemblies = [append(prefix, tile) for tile in tiles]
    unique = {}
    for i,joined in enumerate(assemblies):
        key = mesh_input(joined,SCREEN).tobytes()
        unique.setdefault(key, i)
    ids = list(unique.values())
    if len(ids)<5:
        raise ValueError("Fewer than five physically distinct screening geometries")
    features = np.stack([describe(t,inlet) for t in tiles])
    sd = features[ids].std(axis=0)
    x = (features-features[ids].mean(axis=0))/np.where(sd>1.e-10,sd,1.)
    sep = distances(x,x)
    initial = [0,ids[1]]
    initial.append(max((i for i in ids if i not in initial),key=lambda i:sep[i,initial].min()))
    def solve_at(i,grid):
        r=physical(assemblies[i],grid)
        print(f"candidate {i} at {grid}: {r['base_max_C']:.4f} C, {r['pressure_drop_Pa']:.6f} Pa",flush=True)
        return r
    def parallel(ids_to_run,grid):
        with ThreadPoolExecutor(max_workers=3) as pool:
            return dict(zip(ids_to_run,pool.map(lambda i:solve_at(i,grid),ids_to_run)))
    notes = {"seed_id":1003,"seed_result":seed_result,"screen_grid":SCREEN,"fine_grid":VERIFY,
             "prefix_width":width,"pattern_shape_yx":[256,64],"overlap":16,"free":48,"assembled_width":width+48,
             "overlap_equal_per_candidate":4096,"candidate_count":len(proposed),"unique_screen_ids":ids,
             "unique_native_generated":len({t[:,OVERLAP:].tobytes() for t in tiles[1:]}),
             "candidate_metadata":[m for _,m in records],
             "previous_decision":str(previous/"decision.json") if previous is not None else None,
             "committed_candidate":chosen,"checkpoint":str(checkpoint.resolve()),"checkpoint_sha256":checkpoint_hash,
             "sample_x_mm":inlet["sample_x_mm"],"initial_ids":initial,"queried_ids":[],"acquisition_details":[],
             "criteria":"Simultaneous minimization of measured base Tmax and duct pressure loss for the committed prefix and one candidate. Non-dominated measurements retained without assuming a scalar tradeoff.",
             "scope":f"24 conditional geometry samples and a straight control. Surrogate suggests CFD queries; only actual converged OpenFOAM cases supply objectives. Bare base after column {width+48}.",
             "new_material_pixels":[int(np.sum((a[:,OVERLAP:]>0)&(context[:,-1:]==0))) for a in tiles],
             "material_ending_pixels":[int(np.sum((a[:,OVERLAP:]==0)&(context[:,-1:]>0))) for a in tiles]}
    obs=parallel(initial,SCREEN)
    notes["observations"]=obs
    save(out/"progress.json",notes)
    for _ in range(3):
        measured=list(obs)
        remaining=[i for i in ids if i not in obs]
        if not remaining: break
        y=np.array([[obs[i][k] for k in ("base_max_C","pressure_drop_Pa")] for i in measured])
        pred=[predict(fit(x[measured],col),x) for col in y.T]
        mean=np.column_stack([v[0] for v in pred])
        std=np.column_stack([v[1] for v in pred])
        gain=ehvi(mean,std,y)
        i=max(remaining,key=lambda j:gain[j])
        obs[i]=solve_at(i,SCREEN)
        notes["queried_ids"].append(i)
        notes["acquisition_details"].append({"id":i,"expected_hypervolume_improvement":float(gain[i]),
                                               "prediction":mean[i].tolist(),"sd":std[i].tolist()})
        save(out/"progress.json",notes)
    notes["pareto_ids"]=nondominated(obs)
    # Recheck every screened candidate, including the control, to permit ranking changes.
    notes["fine_observations"]=parallel(list(obs),VERIFY)
    notes["fine_pareto_ids"]=nondominated(notes["fine_observations"])
    notes["native_above_base_volume_mm3"]={i:float(assemblies[i].sum(dtype=float)*(20/256)**2) for i in obs}
    notes["verified_overlap_and_prefix"]=True
    for i in obs:
        np.testing.assert_array_equal(assemblies[i][:,:width],prefix)
        np.testing.assert_array_equal(np.load(Path(notes["fine_observations"][i]["case"])/"meshed_height_mm.npy"),
                                      mesh_input(assemblies[i],VERIFY))
    save(out/"decision.json",notes)
    print(f"CFD nondominated candidates on finer grid: {notes['fine_pareto_ids']}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=OUT/"overlap_model"/"geometry.pt")
    p.add_argument("--previous",type=Path,help="Directory with the previous step's CFD decision.json")
    p.add_argument("--choose",type=int,help="Measured candidate to commit from the previous step")
    args=p.parse_args()
    if (args.previous is None)!=(args.choose is None):
        p.error("--previous and --choose must be supplied together")
    run_step(args.checkpoint, args.previous, args.choose)
