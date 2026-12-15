"""Finish the three remaining native layout decisions, using stage-local BO and measured CFD."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from evaluate_layout_options import MORPHOLOGY, CONNECTIVITY, shape_features, mesh_connectivity
from pilot_gp import distances, expected_improvement, fit, predict
from run_pattern256 import OUT, ROOT, SCREEN, VERIFY, append, describe, extension, mesh_input, nondominated, save
from sequential_tile_cfd import solve
from sequential_tile_flow import FEATURE_NAMES, read_inlet


FULL = OUT / "full_design"
FIRST = OUT / "layout_search"
PYTHON_MODEL = ROOT / ".venv-ae" / "Scripts" / "python.exe"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage_inputs(directory, prior):
    prefix = np.load(directory / "prefix.npy")
    source = np.load(directory / "candidates.npy", allow_pickle=False)
    family = {-1: "straight control", **dict(enumerate(load(directory / "families.json")))}
    if len(family) != len(source) + 1 or not np.isfinite(source).all() or source.min()<0 or source.max()>10:
        raise ValueError("Invalid decoded candidates")
    tiles = {-1: extension(prefix), **dict(enumerate(source))}
    width = prefix.shape[1]
    case = Path(prior["case"])
    np.testing.assert_array_equal(mesh_input(prefix, VERIFY), np.load(case / "meshed_height_mm.npy"))
    inlet = read_inlet(case, 10+20*width/256, ny=16)
    np.savez_compressed(directory / "inlet_condition.npz", **inlet)
    canonical, assemblies, raw = {}, {}, {}
    for i,tile in tiles.items():
        full = append(prefix,tile)
        np.testing.assert_array_equal(full[:, :width], prefix)
        assemblies[i] = full
        grid = mesh_input(full, SCREEN)
        canonical.setdefault(grid.tobytes(), i)
        raw[i] = [*describe(tile,inlet).tolist(), *shape_features(tile, tiles[-1]),
                  *mesh_connectivity(grid, width)]
    ids = list(canonical.values())
    if len(ids) < 2:
        raise ValueError("No distinct generated geometry on screening grid")
    a = np.array([raw[i] for i in ids]); scale = a.std(0)
    x = (a-a.mean(0)) / np.where(scale>1e-10, scale, 1)
    # Start with a continuing path having large surface area, then extend
    # coverage to another measured connection class, without using CFD scores.
    def area(i):
        h=tiles[i][:,16:]
        return float(np.abs(np.diff(h,axis=0)).sum() + np.abs(np.diff(h,axis=1)).sum())
    first = max([i for i in ids[1:] if family[i] == "single_paths"] or ids[1:], key=area)
    initial = [-1, first]
    rest = [i for i in ids if i not in initial]
    if rest:
        d=distances(x,x)
        second=max([i for i in rest if family[i]!=family[first]] or rest,
                   key=lambda i:min(d[ids.index(i),ids.index(j)] for j in initial))
        initial.append(second)
    metadata={"prefix_width":width,"assembled_width":width+48,"families":family,
              "feature_names":[*FEATURE_NAMES,*MORPHOLOGY,*("screen_"+n for n in CONNECTIVITY)],
              "features":raw,"unique_screen_ids":ids,"initial_ids":initial,"inlet_case":str(case),
              "sample_x_mm":inlet["sample_x_mm"],"x_boundary_mm":inlet["x_boundary_mm"],
              "overlap":16,"advance":48,"all_overlap_pixels_equal":4096,"screen_resolution":SCREEN,
              "refined_resolution":VERIFY,"control_id":-1,
              "criterion":"Minimum verified fine-grid base maximum temperature; lower pressure loss breaks exact ties.",
              "screen_acquisition":"Expected improvement on base Tmax from the current stage's own CFD observations.",
              "fine_budget":"Control, preselected continuous-path candidate, best measured generated screen candidate and BO-selected candidate, with additional candidates only if verification requires it."}
    return ids,x,initial,assemblies,metadata


def cached_or_solve(grid, resolution, iterations, wait_active=False):
    tag = hashlib.sha256(grid.astype("<f8").tobytes()).hexdigest()[:16]
    name = f"p256_g{resolution}_{tag}_i{iterations}"
    case = ROOT / "runs" / name
    if wait_active:
        deadline = time.monotonic()+900
        while case.is_dir() and not (case / "tile_result.json").is_file() and time.monotonic()<deadline:
            log = case / "pipeline.json"
            if log.is_file() and load(log).get("status")=="failed":
                break
            time.sleep(2)
    return solve(grid, name, iterations=iterations)


def assess(full, resolution, limit, wait_active=False, accelerated=False):
    grid = mesh_input(full, resolution)
    attempts=[]
    schedule=((700 if resolution==SCREEN else 800), 1200) if accelerated else (1000, 2000, 4000)
    for iterations in schedule:
        if iterations>limit:
            break
        result=cached_or_solve(grid,resolution,iterations,wait_active and iterations==1000)
        np.testing.assert_array_equal(np.load(Path(result["case"])/"meshed_height_mm.npy"),grid)
        attempts.append({"case":result["case"],"iterations":iterations,"status":result["status"],
                         "failed_checks":[k for k,v in result["checks"].items() if not v]})
        if all(result["checks"].values()):
            return result, attempts
    return None, attempts


def choose_stage(directory, prior, accelerated=False):
    decision_path=directory/"evaluation"/"decision.json"
    if decision_path.exists():
        record=load(decision_path)
        return record["chosen_id"],record
    ids,x,initial,assemblies,record=stage_inputs(directory,prior)
    evaluation=directory/"evaluation"; evaluation.mkdir(exist_ok=True)
    screened, refined, attempted = {}, {}, {}
    failed = {SCREEN:set(),VERIFY:set()}
    acquisitions=[]
    rec_file=evaluation/"progress.json"
    record.update(observations=screened, fine_observations=refined, acquisition=acquisitions,
                  attempts=attempted, status="running", initial_condition_grid=VERIFY,
                  verification_budget=("Parallel native candidates. 700 screen / 800 fine first-pass iterations. "
                  "Same 21 checks; optional nonconverged results excluded. 1200 allowed for control or recovery. "
                  "Reserve 8 minutes per subsequent decision." if accelerated else "1000 initial iterations"))
    save(rec_file,record)
    with ThreadPoolExecutor(max_workers=6 if accelerated else 5) as workers:
        jobs={}
        def submit(i,res,limit=1000):
            key=(i,res,limit)
            if key not in jobs:
                wait_for_seed=(record["prefix_width"]==112 and i==-1 and res==VERIFY)
                jobs[key]=workers.submit(assess,assemblies[i],res,limit,wait_for_seed,accelerated)
            return jobs[key]
        def accept(i,res,limit=1000):
            target=screened if res==SCREEN else refined
            if i in target:
                return True
            result, attempts=submit(i,res,limit).result()
            attempted[f"{i}_{res}"]=attempts
            if result is None:
                failed[res].add(i)
            else:
                failed[res].discard(i)
                target[i]=result
            print(f"{directory.name}: {res} candidate {i}: "
                  f"{'ineligible' if result is None else (result['base_max_C'],result['pressure_drop_Pa'])}",flush=True)
            save(rec_file,record)
            return result is not None
        # Run early refined checks while 32-grid observations for EI are collected.
        control_cap=1000 if accelerated else 2000
        submit(-1,VERIFY,control_cap)
        submit(initial[1],VERIFY)
        if accelerated and len(initial)>2:
            submit(initial[2],VERIFY)
        for i in initial: submit(i,SCREEN)
        for i in initial: accept(i,SCREEN)
        for i in ids:
            if len(screened)>=min(3,len(ids)): break
            if i not in screened and i not in failed[SCREEN]: accept(i,SCREEN)
        while len(screened)>=2:
            remaining=[i for i in ids if i not in screened and i not in failed[SCREEN]]
            if not remaining: break
            measured=sorted(screened); pos=[ids.index(i) for i in measured]
            y=np.array([screened[i]["base_max_C"] for i in measured])
            mean,sd=predict(fit(x[pos],y),x); ei=expected_improvement(mean,sd,y.min())
            i=max(remaining,key=lambda j:ei[ids.index(j)])
            acquisitions.append({"id":i,"conditioned_on":measured,"EI_K":float(ei[ids.index(i)]),
                                 "predicted_C":float(mean[ids.index(i)]),"posterior_sd_K":float(sd[ids.index(i)])})
            if accelerated:
                submit(i,VERIFY)
            if accept(i,SCREEN): break
        rank=lambda r:(r["base_max_C"],r["pressure_drop_Pa"])
        order=sorted([i for i in screened if i!=-1],key=lambda i:rank(screened[i]))
        if not order: raise RuntimeError("No validated generated 32-grid candidate")
        early=initial if accelerated else [-1,initial[1]]
        shortlist=list(dict.fromkeys(early+[order[0]]+[q["id"] for q in acquisitions if q["id"] in screened]))
        for i in shortlist: submit(i,VERIFY,control_cap if i==-1 else 1000)
        for i in shortlist: accept(i,VERIFY,control_cap if i==-1 else 1000)
        if -1 not in refined:
            if accelerated:
                now=time.time()
                from datetime import datetime, timezone
                deadline=datetime(2026,12,8,9,45,tzinfo=timezone.utc).timestamp()
                reserve=8*60*((256-record["assembled_width"])//48)
                if deadline-now-reserve>=5*60 or len(refined)<2:
                    accept(-1,VERIFY,1200)
                if -1 not in refined:
                    record["straight_fine_status"]="Excluded by unchanged numerical criteria under the per-stage deadline budget."
            elif not accept(-1,VERIFY,4000):
                raise RuntimeError("Straight control could not be validated on 64 grid")
        required=min(2,len(ids)-1)
        for i in order+[j for j in ids if j not in order and j!=-1]:
            if sum(i>=0 for i in refined)>=required: break
            if i not in refined and i not in failed[VERIFY]:
                if i not in screened and i not in failed[SCREEN]: accept(i,SCREEN)
                accept(i,VERIFY)
        if not any(i>=0 for i in refined):
            for i in order:
                if accept(i,VERIFY,2000): break
        if not any(i>=0 for i in refined): raise RuntimeError("No verified fine-grid alternative")
    winner=min(refined,key=lambda i:(*rank(refined[i]),i))
    record.update(status="complete",chosen_id=winner,pareto_ids=sorted(nondominated(screened)),
                  fine_pareto_ids=sorted(nondominated(refined)),refined_ids=sorted(refined),
                  queried_ids=[r["id"] for r in acquisitions],verified_overlap_and_prefix=True,
                  scope="One identical committed prefix and 48 free columns. The unbuilt remainder is bare base.")
    save(rec_file,record);save(decision_path,record)
    return winner,record


def main(accelerated=False):
    FULL.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(ROOT).free < 5*1024**3:
        raise OSError("Less than 5 GiB free for verified CFD footprints")
    directory=FIRST; chosen=0
    first=load(directory/"evaluation/decision.json"); current=first["fine_observations"]["0"]
    stages=[]
    def add(directory,width,i,r):
        stages.append({"directory":str(directory.resolve()),"decision":str(directory/"evaluation/decision.json"),
                       "prefix_width":width-48,"assembled_width":width,"chosen_id":i,
                       "base_max_C":r["base_max_C"],"pressure_drop_Pa":r["pressure_drop_Pa"],"case":r["case"]})
        save(FULL/"trace.json",{"stages":stages,"status":"running"})
    add(directory,112,chosen,current)
    for width in (160,208,256):
        next_dir=FULL/f"stage{width}"
        if not (next_dir/"proposal_provenance.json").exists():
            args=[str(PYTHON_MODEL),str(ROOT/"scripts/propose_layout_options.py"),"--previous",str(directory),
                  "--choose",str(chosen),"--out",str(next_dir),"--draws","1800","--per-screen","64",
                  "--per-group","3","--seed",str(915+(width-160)//48)]
            subprocess.run(args,check=True,cwd=ROOT,env={**os.environ,"CUDA_VISIBLE_DEVICES":"",
                           "OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"})
        directory=next_dir
        chosen,decision=choose_stage(directory,current,accelerated=accelerated and width>=208)
        current=decision["fine_observations"].get(str(chosen),decision["fine_observations"].get(chosen))
        prefix=np.load(directory/"prefix.npy")
        tile=extension(prefix) if chosen==-1 else np.load(directory/"candidates.npy",mmap_mode="r")[chosen]
        joined=append(prefix,tile)
        assert joined.shape==(256,width)
        np.testing.assert_array_equal(mesh_input(joined,VERIFY),np.load(Path(current["case"])/"meshed_height_mm.npy"))
        np.save(directory/"committed_height_mm.npy",joined)
        add(directory,width,chosen,current)
        print(f"COMMITTED {width}: id {chosen} fine Tmax {current['base_max_C']:.5f} C, dP {current['pressure_drop_Pa']:.7f} Pa",flush=True)
    final=FULL/"final_height_mm.npy"; np.save(final,joined)
    save(FULL/"trace.json",{"stages":stages,"final_height_mm":str(final.resolve()),"status":"complete"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline-aware",action="store_true")
    main(parser.parse_args().deadline_aware)
