"""Choose three native continuations offline; validate the one frozen endpoint separately."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

from run_pattern256 import OUT, ROOT, append, extension, mesh_input, save


BASE = OUT / "offline_search"
FIRST = OUT / "layout_search"
FROZEN = FIRST / "model/layout.pt"


def report(message, directory=BASE):
    line = f"{datetime.now(timezone.utc).isoformat()} {message}"
    with (directory/"driver.log").open("a", encoding="utf-8") as f:
        print(line,file=f)
    print(line,flush=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def native_json(value):
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)
    return json.loads(json.dumps(value,default=convert,allow_nan=False))


def archive_condition(directory, inlet):
    keys = ("velocity", "areas_mm2", "y_mm", "z_mm", "y_edges_mm", "z_edges_mm",
            "x_boundary_mm", "sample_x_mm", "signed_flow_m3_s")
    np.savez_compressed(directory / "inlet.npz", **{k:inlet[k] for k in keys if k in inlet})
    meta = {k:v for k,v in inlet.items() if k not in keys and not isinstance(v,np.ndarray)}
    meta = native_json(meta)
    save(directory / "inlet_provenance.json", meta)
    return meta


def candidates(directory, prefix, stage, source):
    if stage == 160:
        original = OUT / "full_design/stage160"
        np.testing.assert_array_equal(prefix,np.load(original / "prefix.npy"))
        for filename in ("prefix.npy", "candidates.npy", "families.json","proposal_provenance.json"):
            shutil.copyfile(original / filename,directory / filename)
    elif not (directory/"proposal_provenance.json").exists():
        from propose_layout_options import main as propose
        args = SimpleNamespace(previous=None, choose=None, prefix_npy=source, out=directory,
                               checkpoint=FROZEN, draws=1600, per_screen=64, per_group=3,
                               seed=915+(stage-160)//48)
        try:
            propose(args)
        except RuntimeError as err:
            if "No decoded proposals retained" not in str(err):
                raise
            report(f"No mesh-resolved proposal at width {stage}; expanding the offline sampling pool")
            args.draws=3600
            args.per_screen=128
            args.seed+=1000
            propose(args)
    np.testing.assert_array_equal(prefix,np.load(directory/"prefix.npy"))
    families = read(directory/"families.json")
    tiles = np.load(directory/"candidates.npy", allow_pickle=False)
    if len(tiles) != len(families) or not families:
        raise ValueError("Missing generated continuations")
    return [-1,*range(len(tiles))], ["straight extension",*families], [extension(prefix),*tiles]


def design():
    from offline_layout_inlet import OfflineInlet
    from offline_tile_scorer import OfflineScorer

    BASE.mkdir(exist_ok=True, parents=True)
    report("Offline selection started from prior committed width 112")
    first = read(FIRST / "evaluation/decision.json")
    current = first["fine_observations"]["0"]
    prefix = append(np.load(FIRST/"prefix.npy"),np.load(FIRST/"candidates.npy")[0])
    np.testing.assert_array_equal(mesh_input(prefix,64),np.load(Path(current["case"])/"meshed_height_mm.npy"))
    source = BASE/"initial_height_mm.npy"
    np.save(source,prefix)
    rows = [{"directory":str(FIRST), "decision":str(FIRST/"evaluation/decision.json"),
             "prefix_width":64,"assembled_width":112,"chosen_id":0,"family":first["families"]["0"],
             "selection":"prior verified first decision","base_max_C":current["base_max_C"],
             "pressure_drop_Pa":current["pressure_drop_Pa"],"case":current["case"]}]
    result={"status":"selecting","stages":rows,"candidate_cfd_calls":0}
    save(BASE/"trace.json",result)
    estimator=OfflineInlet.fit(BASE/"inlet_bank")
    scorer=OfflineScorer.load()
    for stage in (160,208,256):
        directory=BASE/f"stage{stage}"
        directory.mkdir(exist_ok=True)
        width=prefix.shape[1]
        report(f"Generating and scoring width {stage}")
        ids,names,tiles=candidates(directory,prefix,stage,source)
        assemblies=[append(prefix,t) for t in tiles]
        if not all(a.shape==(256,stage) and np.array_equal(a[:,:width],prefix) for a in assemblies):
            raise ValueError("A proposed continuation changed a committed pixel")
        inlet=estimator.estimate(prefix)
        provenance=archive_condition(directory,inlet)
        scores=native_json(scorer.rank(assemblies,inlet=inlet,prefix_width=width))
        if len(scores)!=len(ids) or sorted(int(r["rank"]) for r in scores)!=list(range(1,len(ids)+1)):
            raise ValueError("Expected exactly one rank for every candidate")
        candidates_scored=[{"id":i,"family":name,**r} for i,name,r in zip(ids,names,scores,strict=True)]
        chosen=next(r for r in candidates_scored if r["rank"]==1)
        i=chosen["id"]
        score_file=directory/"ranking.json"
        record={"prefix_width":width,"assembled_width":stage,"chosen_id":i,"selected":chosen,
                "candidate_count":len(ids),"candidates":candidates_scored,"selection":"offline acquisition",
                "inlet_source_kind":provenance.get("source_kind"),"inlet_archive":str(directory/"inlet.npz"),
                "geometry_sha256":digest(prefix),"fixed_overlap_pixel_count":256*16,
                "candidate_cfd_calls":0}
        save(score_file,record)
        prefix=assemblies[ids.index(i)]
        source=directory/"committed_height_mm.npy"
        np.save(source,prefix)
        rows.append({"directory":str(directory),"ranking":str(score_file),"prefix_width":width,
                     "assembled_width":stage,"chosen_id":i,"family":chosen["family"],
                     "selection":"offline acquisition","inlet_source_kind":provenance.get("source_kind"),
                     "predicted_Tmax_C":chosen["predicted_Tmax_C"],"predicted_dp_Pa":chosen["predicted_dp_Pa"],
                     "height_mm":str(source),"geometry_sha256":digest(prefix)})
        save(BASE/"trace.json",result)
        report(f"width {stage}, selected {i} ({chosen['family']}), U {provenance.get('source_kind')}")
    final_file=BASE/"final_height_mm.npy"
    np.save(final_file,prefix)
    np.save(BASE/"final_grid64_height_mm.npy",mesh_input(prefix,64))
    result.update(status="geometry_frozen",final_height_mm=str(final_file),final_sha256=digest(prefix))
    save(BASE/"trace.json",result)


def validate(base=BASE, case_prefix="offline256"):
    from sequential_tile_cfd import solve
    trace=read(base/"trace.json")
    height=np.load(base/"final_height_mm.npy")
    if trace["status"] not in {"geometry_frozen","final_validated","final_requires_review"} or digest(height)!=trace["final_sha256"]:
        raise ValueError("Final native geometry was not committed")
    grid=mesh_input(height,64)
    np.testing.assert_array_equal(grid,np.load(base/"final_grid64_height_mm.npy"))
    name=case_prefix+"_g64_"+digest(grid)[:16]+"_i1200"
    report(f"Starting the frozen endpoint validation: {name}",base)
    res=solve(grid,name,iterations=1200)
    np.testing.assert_array_equal(grid,np.load(Path(res["case"])/"meshed_height_mm.npy"))
    save(base/"final_result.json",res)
    trace.update(status="final_validated" if all(res["checks"].values()) else "final_requires_review",
                 final_cfd=str(base/"final_result.json"),final_case=res["case"])
    save(base/"trace.json",trace)
    report(f"{trace['status']}: {res['base_max_C']:.6f} C; {res['pressure_drop_Pa']:.8g} Pa",base)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["design","validate"])
    mode=p.parse_args().mode
    design() if mode=="design" else validate()
