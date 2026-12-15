"""Score assembled native patterns with previously measured CFD labels only."""
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"

import numpy as np
from pilot_gp import distances, fit, matern52, predict, ranks


ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/"outputs/pattern256_20261208"
OUT=STUDY/"offline_search/model"
TARGETS=("base_max_C","pressure_drop_Pa")
GLOBAL_NAMES=("volume_mm3","lateral_facing_area_mm2","streamwise_facing_area_mm2",
              "frontal_projection_mm2","max_section_blockage_mm2","occupied_fraction")
LOCAL_NAMES=("built_material_volume_mm3","built_lateral_area_mm2","build_width_fraction",
             "new_mean_height_mm","new_lateral_area_mm2","new_streamwise_area_mm2",
             "forward_flux_intersecting_proposed_solid","flux_weighted_mean_surface_clearance_mm")
CONFIDENCE_WEIGHT=.15


def geometry(grid):
    h=np.asarray(grid,dtype=float)
    pitch=20/len(h)
    lateral=pitch*np.abs(np.diff(h,axis=0)).sum()
    axial=pitch*np.abs(np.diff(np.pad(h,((0,0),(1,1))),axis=1)).sum()
    return np.array([h.sum()*pitch**2,lateral,axial,h.max(axis=1).sum()*pitch,
                     h.sum(axis=0).max()*pitch,(h>0).mean()])


def action(grid,prefix_width,inlet):
    """Use only the committed state's incoming yz plane and the next 48 native columns."""
    start=prefix_width//4
    new=grid[:,start:start+12]
    if new.shape!=(64,12):
        raise ValueError("The decision requires exactly 48 new native columns")
    u=np.asarray(inlet["velocity"],dtype=float)
    z=np.asarray(inlet["z_mm"],dtype=float)
    y=np.asarray(inlet.get("y_mm",(np.arange(u.shape[1])+.5)*20/u.shape[1]))
    area=np.asarray(inlet.get("areas_mm2",np.ones(u.shape[:2])))
    valid=np.isfinite(u).all(axis=2)&np.isfinite(area)&(area>0)&(u[:,:,0]>1e-8)
    iz,iy=np.nonzero(valid)
    if not len(iz):
        raise ValueError("No measured forward inlet flux")
    vec=u[valid]; flux=vec[:,0]*area[valid]; weights=flux/flux.sum()
    hit=np.zeros(len(iz),bool);clearance=np.zeros(len(iz))
    for col in range(12):
        dx=(col+.5)*20/64
        py=y[iy]+dx*vec[:,1]/vec[:,0];pz=z[iz]+dx*vec[:,2]/vec[:,0]
        inside=(py>=0)&(py<20)&(pz>=0)&(pz<=20)
        row=np.clip(np.floor(py*64/20),0,63).astype(int)
        gap=pz-new[row,col]
        hit |= inside & (gap<0)
        clearance+=np.where(inside,gap,0)/12
    g=geometry(grid)
    return np.array([g[0],g[1],(prefix_width+48)/256,new.mean(),
                     (20/64)*np.abs(np.diff(new,axis=0)).sum(),
                     (20/64)*np.abs(np.diff(grid[:,start-1:start+12],axis=1)).sum(),
                     weights@hit,weights@clearance])


def valid(result):
    return result.get("status") in ("completed","completed_with_warnings") and bool(result["checks"]) and all(result["checks"].values())


def load_observations():
    import hashlib
    prior=[]; local=[]
    for mode,group in (("historical",prior),("matched",local)):
        recs=[]
        if mode=="historical":
            for glob in ("cfd10_*","doe48_*","bo6_doe48_*","decoded_2110_*"):
                for case in sorted((ROOT/"runs").glob(glob)):
                    f=ROOT/"outputs"/case.name/"summary.json"
                    if (case/"meshed_height_mm.npy").is_file() and f.is_file():
                        recs.append((case,json.loads(f.read_text(encoding="utf-8")),f))
        else:
            for path in ("first_step/decision.json","layout_search/evaluation/decision.json",
                         "layout_search/evaluation/recovery_decision.json","layout_search/evaluation/supplemental_fine.json"):
                f=STUDY/path
                doc=json.loads(f.read_text(encoding="utf-8"))
                if doc.get("assembled_width",112)!=112:
                    raise ValueError("Offline calibration only accepts the original stage 112")
                for item in doc["fine_observations"].values():
                    recs.append((Path(item["case"]),item,f))
        seen=set()
        for case,result,f in recs:
            if not valid(result):
                continue
            meta=json.loads((case/"metadata.json").read_text(encoding="utf-8"))
            grid=np.load(case/"meshed_height_mm.npy")
            expected_z=.5 if mode=="historical" else 1.
            if grid.shape!=(64,64) or meta["mesh"]["vertical_cell_mm"]!=expected_z:
                raise ValueError("Incorrect domain mesh")
            key=hashlib.sha256(np.ascontiguousarray(grid,dtype="<f8").tobytes()).hexdigest()
            if key in seen:
                continue
            if mode=="matched" and grid[:,28:].any():
                raise ValueError("Only prefix112 CFD observations are permitted")
            seen.add(key)
            entry={"case":str(case),"provenance":str(f),"mesh_sha256":key,"vertical_mm":expected_z,
                   "strict_checks_passed":True,"status":result["status"],
                   "geometry":geometry(grid).tolist(),"targets":[result[t] for t in TARGETS]}
            if mode=="matched":
                with np.load(STUDY/"first_step/inlet_condition.npz") as plane:
                    entry["action"]=action(grid,64,dict(plane)).tolist()
            group.append(entry)
    return prior,local


def train_prior(x,y):
    mean=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),[75,100,30,10,6,.05])
    z=(x-mean)/scale
    design=np.column_stack([np.ones(len(x)),z])
    penalty=np.diag([0.]+[3.]*x.shape[1])
    trend=np.linalg.solve(design.T@design+penalty,design.T@y)
    gps=[fit(z/np.sqrt(x.shape[1]),col) for col in (y-design@trend).T]
    return mean,scale,trend,gps


def global_prediction(prior,x):
    mean,scale,trend,gps=prior
    z=(x-mean)/scale
    predicted=np.column_stack([np.ones(len(x)),z])@trend
    uncertainty=[]
    for j,gp in enumerate(gps):
        adjustment,sd=predict(gp,z/np.sqrt(x.shape[1]),observation_noise=True)
        predicted[:,j]+=adjustment
        uncertainty.append(sd)
    return predicted,np.column_stack(uncertainty)


def train_correction(x,y):
    # A zero-mean local discrepancy tends back to the historical full-design
    # prediction outside the observed geometry/action regime. Fixed scales set
    # physically meaningful lower bounds where only one inlet and width exist.
    center=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),[90.,100.,.12,.35,20.,10.,.025,.3])
    z=(x-center)/scale
    kernel=matern52(distances(z,z)/np.sqrt(x.shape[1]),1.)
    reg=.12
    chol=np.linalg.cholesky(kernel+reg*np.eye(len(x)))
    coef=np.linalg.solve(chol.T,np.linalg.solve(chol,y))
    return center,scale,z,chol,coef,np.sqrt(np.mean(y*y,axis=0))


def adjustment(correction,features):
    center,scale,z,chol,coef,level=correction
    test=(features-center)/scale
    dist=distances(test,z)/np.sqrt(z.shape[1])
    weights=matern52(dist,1.)
    v=np.linalg.solve(chol,weights.T)
    sd=np.sqrt(np.maximum(1.-np.sum(v*v,axis=0),0))[:,None]*level
    return weights@coef,sd,dist.min(axis=1)


class OfflineScorer:
    def __init__(self,prior,correction):
        self.prior=prior
        self.correction=correction

    @classmethod
    def load(cls,folder=OUT):
        folder=Path(folder)
        with np.load(folder/"offline_gp.npz") as d:
            gp=[{key[len(prefix):]:d[key] for key in d.files if key.startswith(prefix)}
                for prefix in ("temp_","press_")]
            prior=(d["geom_center"],d["geom_scale"],d["trend"],gp)
            correction=tuple(d["local_"+k] for k in ("center","scale","z","chol","coef","level"))
        return cls(prior,correction)

    def rank(self,assemblies,inlet=None,prefix_width=None):
        from run_pattern256 import mesh_input
        if inlet is None:
            raise ValueError("Supply measured or explicitly estimated upstream flow as inlet=")
        if not len(assemblies):
            return []
        if prefix_width is None:
            prefix_width=np.asarray(assemblies[0]).shape[1]-48
        if prefix_width not in (64,112,160,208):
            raise ValueError("prefix_width must be 64,112,160,208 native columns")
        geoms=[]; actions=[]
        for a in assemblies:
            a=np.asarray(a)
            if a.shape[0]!=256 or not prefix_width+48<=a.shape[1]<=256 or not np.isfinite(a).all():
                raise ValueError("Invalid native geometry assembly")
            grid=mesh_input(a,64)
            geoms.append(geometry(grid));actions.append(action(grid,prefix_width,inlet))
        m,s=global_prediction(self.prior,np.asarray(geoms))
        adj,extra,nearest=adjustment(self.correction,np.asarray(actions))
        m+=adj
        sd=np.hypot(s,extra)
        acq=-m[:,0]+CONFIDENCE_WEIGHT*sd[:,0]
        order=np.argsort(-acq,kind="stable")
        ranks_=np.empty(len(order),int);ranks_[order]=np.arange(1,len(order)+1)
        return [{"rank":int(ranks_[i]),"predicted_Tmax_C":float(m[i,0]),"std_Tmax_C":float(sd[i,0]),
                 "predicted_dp_Pa":float(m[i,1]),"std_dp_Pa":float(sd[i,1]),"acquisition":float(acq[i]),
                 "normalized_distance_to_calibration":float(nearest[i]),
                 "learned_Tmax_correction_C":float(adj[i,0]),
                 "incident_positive_flux_fraction":float(actions[i][-2])} for i in range(len(m))]


def diagnostics(actual,prediction):
    out={}
    for i,target in enumerate(TARGETS):
        y=actual[:,i];p=prediction[:,i]
        upper=np.triu_indices(len(y),1)
        dy=(y[:,None]-y[None,:])[upper]
        dp=(p[:,None]-p[None,:])[upper]
        mask=dy!=0
        corr=float(np.corrcoef(ranks(y),ranks(p))[0,1]) if np.std(p)>0 else None
        out[target]={"mae":float(np.abs(y-p).mean()),"spearman":corr,
                     "pairwise_correct":float(np.mean((dy[mask]*dp[mask])>0))}
    return out


def train():
    old,local=load_observations()
    if len(old)!=49 or len(local)!=10:
        raise ValueError(f"Unexpected label pool {len(old)} / {len(local)}; inspect provenance")
    x=np.array([r["geometry"] for r in old]);y=np.array([r["targets"] for r in old])
    xc=np.array([r["geometry"] for r in local]);u=np.array([r["action"] for r in local])
    yc=np.array([r["targets"] for r in local])
    prior=train_prior(x,y)
    ref,_=global_prediction(prior,xc)
    residual=yc-ref
    correction=train_correction(u,residual)
    predictions=[]; no_flow=[]
    for i in range(len(local)):
        keep=np.arange(len(local))!=i
        predictions.append(ref[i]+adjustment(train_correction(u[keep],residual[keep]),u[i:i+1])[0][0])
        neutral=u.copy()
        neutral[:,-2:]=0
        no_flow.append(ref[i]+adjustment(train_correction(neutral[keep],residual[keep]),neutral[i:i+1])[0][0])
    historical_cv=[]
    for i in range(len(old)):
        keep=np.arange(len(old))!=i
        historical_cv.append(global_prediction(train_prior(x[keep],y[keep]),x[i:i+1])[0][0])
    bundle={"geom_center":prior[0],"geom_scale":prior[1],"trend":prior[2]}
    for gp,prefix in zip(prior[3],("temp_","press_")):
        bundle.update({prefix+k:v for k,v in gp.items()})
    bundle.update({"local_"+k:v for k,v in zip(("center","scale","z","chol","coef","level"),correction)})
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez(OUT/"offline_gp.npz",**bundle)
    report={"historical_full":old,"matched_stage112":local,"target_names":TARGETS,
            "geometry_feature_names":GLOBAL_NAMES,"inlet_action_feature_names":LOCAL_NAMES,
            "model":"Historical dz0.5 full-design geometry ridge trend + Matern-5/2 GP residual; zero-prior Matern discrepancy learned at current dz1 matched stage112 on geometry and two action-inlet interactions.",
            "acquisition":"Maximize -predicted Tmax + 0.15 * model SD. Pressure reported separately. No new-label updates.",
            "stage112_inlet_source":str(STUDY/"first_step/inlet_condition.npz"),
            "excluded":"All current geometry trials beyond width 112, full straight reference, generated final verification, coarse screen predictions and failed checks.",
            "historical_distinct_shape_LOO":diagnostics(y,np.asarray(historical_cv)),
            "matched_stage112_distinct_shape_LOO":diagnostics(yc,np.asarray(predictions)),
            "matched_stage112_no_flow_feature_LOO":diagnostics(yc,np.asarray(no_flow)),
            "matched_prior_only":diagnostics(yc,ref),"matched_LOO_predictions":np.asarray(predictions).tolist(),
            "limits":"Matched LOO is same prefix/inlet only; candidate geometry varies but no training variation in inlet itself. The flow interaction transfer across inlets or assembled widths is unvalidated. Model SD is not calibrated across fidelities. Fit does not certify optimality or objective values of generated designs."}
    (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if "LOO" in k and k!="matched_LOO_predictions"}))


if __name__=="__main__":
    train()
