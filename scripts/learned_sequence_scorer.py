"""Frozen offline next-pattern scorer calibrated on previously solved duct cases."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from offline_tile_scorer import OfflineScorer, STUDY, ROOT, TARGETS, action, diagnostics, geometry, global_prediction, valid
from run_pattern256 import mesh_input, save
from run_pipeline import utc


NAMES=("unshielded_flow_parallel_wall_mm2","upstream_shielded_parallel_wall_mm2",
       "transverse_frontal_rises_mm2","unshielded_top_mm2","occupied_length_fraction",
       "planar_pitch_mm","vertical_step_mm")
ACTION_NAMES=("positive_inlet_flux_intercepted","flux_weighted_surface_clearance_mm")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def surfaces(grid,dz):
    h=np.asarray(grid,dtype=float);n=len(h);pitch=20/n
    # Height of the highest upstream column in each lateral lane. The exposed
    # extent of each y-facing wall has an unobstructed straight path along +x
    # in its lower adjacent lane. This is geometry, not a computed streamline.
    upstream=np.pad(np.maximum.accumulate(h,axis=1)[:,:-1],((0,0),(1,0)))
    hi=np.maximum(h[:-1],h[1:]);lo=np.minimum(h[:-1],h[1:])
    crest=np.where(h[:-1]<h[1:],upstream[:-1],upstream[1:])
    open_side=pitch*np.maximum(0,hi-np.maximum(lo,crest)).sum()
    all_side=pitch*(hi-lo).sum()
    frontal=pitch*np.maximum(np.diff(np.pad(h,((0,0),(1,0))),axis=1),0).sum()
    top=pitch**2*((h>0)&(h>=upstream)).sum()
    length=(np.flatnonzero((h>0).any(axis=0))[-1]+1)/n if h.any() else 0
    return np.array([open_side,all_side-open_side,frontal,top,length,pitch,dz])


def context_registry():
    registry={}
    for decision,plane in ((STUDY/"first_step/decision.json",STUDY/"first_step/inlet_condition.npz"),
                           (STUDY/"layout_search/evaluation/decision.json",STUDY/"first_step/inlet_condition.npz"),
                           (STUDY/"full_design/stage160/evaluation/progress.json",STUDY/"full_design/stage160/inlet_condition.npz")):
        if not decision.is_file() or not plane.is_file():continue
        doc=load_json(decision)
        with np.load(plane,allow_pickle=False) as f: inlet=dict(f)
        for group in ("fine_observations","observations"):
            for result in doc.get(group,{}).values():
                if valid(result):
                    registry[str(Path(result["case"]).resolve())]=(doc["prefix_width"],inlet)
    return registry


def collect():
    registry=context_registry(); rows=[]; rejected=[]; seen=set()
    for path in sorted((ROOT/"runs").glob("*/meshed_height_mm.npy")):
        case=path.parent
        # No label from the new experiment may enter the frozen model.
        if case.name.startswith(("learnedseq","learnedseq256","lseq")):continue
        sp=ROOT/"outputs"/case.name/"summary.json"
        if not sp.exists():continue
        s=load_json(sp);meta=load_json(case/"metadata.json")
        if not valid(s):
            rejected.append({"case":case.name,"reason":"incomplete numerical checks"});continue
        h=np.load(path,allow_pickle=False); n=len(h);dz=meta["mesh"]["vertical_cell_mm"]
        geo=meta["geometry_mm"]; bc=meta["model"]["boundary_conditions"]
        if (n not in (16,32,64) or h.shape!=(n,n) or geo["footprint_origin"]!=[10,0]
                or geo["footprint_size"]!=[20,20] or bc["input_power_W"]!=1.2
                or bc["inlet_velocity_m_s"]!=[1,0,0] or bc["inlet_temperature_K"]!=298.15):
            rejected.append({"case":case.name,"reason":"different physical setup"});continue
        key=(n,dz,digest(np.ascontiguousarray(h,dtype="<f8").tobytes()))
        if key in seen:continue
        seen.add(key)
        row={"case":case.name,"summary":str(sp.resolve()),"grid":n,"dz_mm":dz,"mesh_hash":key[-1],
             "geometry":geometry(h),"surfaces":surfaces(h,dz),"y":[s[q] for q in TARGETS],
             "group_hash":digest(np.floor(h.reshape(16,n//16,16,n//16).mean((1,3))+.5).astype(np.uint8).tobytes()),
             "action":np.zeros(2),"context_width":0,"strict_checks_passed":True,
             "status":s["status"]}
        context=registry.get(str(case.resolve()))
        if context is not None:
            w,plane=context; fine=np.repeat(np.repeat(h,64//n,axis=0),64//n,axis=1)
            row["action"]=action(fine,w,plane)[-2:];row["context_width"]=w
        rows.append(row)
    return rows,rejected


def ridge(x,y,w,penalty):
    center=np.average(x,axis=0,weights=w)
    scale=np.sqrt(np.average((x-center)**2,axis=0,weights=w))
    scale=np.maximum(scale,.01)
    z=np.column_stack([np.ones(len(x)),(x-center)/scale])
    regularization=np.diag([.25]+[penalty]*x.shape[1])
    coef=np.linalg.solve(z.T@(w[:,None]*z)+regularization,z.T@(w[:,None]*y))
    return center,scale,coef


def trend(model,x):
    center,scale,coef=model
    return np.column_stack([np.ones(len(x)),(x-center)/scale])@coef


def linked_native_cases():
    """Fine and screening meshes of one saved native candidate share a split."""
    links=[]
    for relpath in ("first_step/decision.json","layout_search/evaluation/decision.json",
                    "full_design/stage160/evaluation/progress.json"):
        path=STUDY/relpath
        if not path.exists():continue
        doc=load_json(path)
        fine,screen=doc.get("fine_observations",{}),doc.get("observations",{})
        for candidate in fine.keys()|screen.keys():
            links.append({Path(part[candidate]["case"]).name for part in (fine,screen)
                          if candidate in part and part[candidate].get("case")})
    return links


def diagnose_native_holdout(rows,prior):
    links=linked_native_cases()
    hash_cases={}
    for row in rows:
        hash_cases.setdefault(row["group_hash"],set()).add(row["case"])
    links+=list(hash_cases.values())
    observed=[];predicted=[];folds=[]
    for r in rows:
        if (r["grid"],r["dz_mm"],r["context_width"])!=(64,1.,64):continue
        excluded={r["case"]}
        while True:
            original_size=len(excluded)
            for group in links:
                if group & excluded:excluded.update(group)
            if len(excluded)==original_size:break
        others=[s for s in rows if s["case"] not in excluded]
        g,a=calibrate(others,prior)
        base=global_prediction(prior,r["geometry"][None])[0]
        pred=(base+trend(g,r["surfaces"][None])+trend(a,r["action"][None]))[0]
        observed.append(r["y"]);predicted.append(pred)
        folds.append({"tested":r["case"],"excluded":sorted(excluded)})
    metrics=diagnostics(np.array(observed),np.array(predicted)) if len(observed)>2 else {}
    return metrics,folds


def calibrate(rows,prior):
    x=np.array([r["surfaces"] for r in rows]); y=np.array([r["y"] for r in rows])
    base,_=global_prediction(prior,np.array([r["geometry"] for r in rows]))
    weights=np.array([1. if r["grid"]==64 and r["dz_mm"]==1 else
                      .45 if r["grid"]==32 else .35 if r["grid"]==64 else .25 for r in rows])
    general=ridge(x,y-base,weights,12.)
    local=[i for i,r in enumerate(rows) if r["context_width"]]
    a=np.array([rows[i]["action"] for i in local])
    rest=(y-base-trend(general,x))[local]
    # A zero-centred local term shrinks outside the measured prefix regime.
    context=ridge(a,rest,weights[local],16.)
    return general,context


class SequenceScorer:
    def __init__(self,prior,general,context):
        self.prior=prior; self.general=general; self.context=context

    @classmethod
    def load(cls,out_dir):
        folder=Path(out_dir)/"scorer"
        folder.mkdir(exist_ok=True,parents=True)
        archive=folder/"frozen_calibration.npz"
        prior_path=STUDY/"offline_search/model/offline_gp.npz"
        prior=OfflineScorer.load(prior_path.parent).prior
        prior_sha=digest(prior_path.read_bytes())
        if archive.is_file():
            with np.load(archive,allow_pickle=False) as model:
                if model["prior_sha"].item()!=prior_sha:raise ValueError("Historical GP changed")
                return cls(prior,tuple(model[f"g{i}"] for i in range(3)),tuple(model[f"a{i}"] for i in range(3)))
        rows,rejected=collect()
        gen,act=calibrate(rows,prior)
        # Verify conditional ranking only on same-width, same-grid geometries
        # outside the historical GP training set; remove coarsened duplicates
        # (including lower-grid copies) of each left-out geometry.
        cv,folds=diagnose_native_holdout(rows,prior)
        packed={"prior_sha":prior_sha,**{f"g{i}":v for i,v in enumerate(gen)},**{f"a{i}":v for i,v in enumerate(act)}}
        np.savez(archive,**packed)
        provenance=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in row.items()} for row in rows]
        save(folder/"fit.json",{"frozen_utc":utc(),"prior":str(prior_path),"prior_sha256":prior_sha,
             "model":"Previously fitted historical 64-grid geometry GP plus a weighted, ridge-shrunk residual for exposed streamwise surfaces, cross-flow-facing area and fidelity. A separate, more strongly shrunk residual uses measured incoming-flow/added-geometry interactions when observed for training; its influence decays beyond the calibrated prefix widths.",
             "surfaces":NAMES,"action":ACTION_NAMES,"measurement_count":len(rows),"observed_context_count":sum(bool(r['context_width']) for r in rows),
             "fixed_ridge_penalty":{"geometry":12,"action":16},"weights":{"64_dz1":1.,"32_dz1":.45,"64_dz0.5":.35,"16_dz1":.25},
             "case_filter":"Same duct, inlet, 1.2 W, fully accepted numerical checks; duplicates by exact mesh and resolution removed. Completed poor thermal or hydraulic outcomes retained. Previous straight and unsuccessful full layouts are ordinary measurements.",
             "rank_rule":"Minimum predicted base maximum temperature C, then pressure for exact numerical ties. No baseline gate or scalar reference target.",
             "same_width112_refined_group_loo":cv,"same_width112_count":len(folds),"validation_folds":folds,
             "other_width_validation":"Few or no independent matched higher-width choices available; differences in temperature/pressure at wider stages remain predictions.",
             "rows":provenance,"excluded_invalid":rejected})
        return cls(prior,gen,act)

    def rank(self,assemblies,inlet=None,prefix_width=None):
        if inlet is None or prefix_width not in (64,112,160,208):raise ValueError("Supply prefix width and upstream condition")
        grids=[mesh_input(np.asarray(h),64) for h in assemblies]
        if not grids:return []
        geo=np.stack([geometry(g) for g in grids]); features=np.stack([surfaces(g,1.) for g in grids])
        a=np.stack([action(g,prefix_width,inlet)[-2:] for g in grids])
        base,std=global_prediction(self.prior,geo)
        # Only widths with true action conditions were 64 and, if available, 112;
        # smoothly discount a local term on more distant widths.
        context_weight=np.exp(-max(0,prefix_width-112)/96)
        pred=base+trend(self.general,features)+context_weight*trend(self.context,a)
        order=np.lexsort((np.arange(len(pred)),pred[:,1],pred[:,0]))
        rank=np.empty(len(pred),dtype=int);rank[order]=np.arange(1,len(pred)+1)
        return [{"rank":int(rank[j]),"predicted_Tmax_C":float(pred[j,0]),"predicted_dp_Pa":float(pred[j,1]),
                 "historical_gp_std_Tmax_C":float(std[j,0]),"historical_gp_std_dp_Pa":float(std[j,1]),
                 "unshielded_streamwise_wall_mm2":float(features[j,0]),"transverse_rises_mm2":float(features[j,2]),
                 "incident_flux_intercept":float(a[j,0]),"flow_weight":float(context_weight)}
                for j in range(len(pred))]
