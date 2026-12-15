"""Estimate a prefix inlet from earlier solved prefixes without running a solver."""
from pathlib import Path
import json

import numpy as np
from run_pattern256 import OUT, ROOT, mesh_input, save
from sequential_tile_flow import read_inlet


def geometry_signature(grid, w):
    n=len(grid); cells=w*n//256
    return (n,w,np.ascontiguousarray(grid[:,:cells],dtype="<f8").tobytes())


def descriptor(grid,w):
    n=len(grid)
    coarse=grid.reshape(16,n//16,16,n//16).mean((1,3))
    end=w//16
    local=coarse[:,end-4:end]
    return np.r_[local.ravel()/10*np.sqrt(.72/local.size),
                 coarse[:,:end].mean(1)/10*np.sqrt(.20/16), w/256*np.sqrt(.08)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


class OfflineInlet:
    def __init__(self, records):
        self.records=records
        self.approx=[]
        for idx,r in enumerate(records):
            if r["eligible"]:
                self.approx.append(idx)
        self.x=np.stack([r["descriptor"] for r in records])

    @classmethod
    def from_manifest(cls,path):
        """Reload exactly the donor set frozen by the design run."""
        records=[]
        for row in read_json(path)["records"]:
            case=Path(row["case"]);w=row["width"]
            g=np.load(case/"meshed_height_mm.npy",allow_pickle=False)
            if len(g)!=row["resolution"] or g[:,w*len(g)//256:].any():
                raise ValueError("Archived geometry differs from frozen prefix description")
            f=read_inlet(case,10+20*w/256,ny=16)
            records.append({**row,"mesh":g,"field":f,"descriptor":descriptor(g,w)})
        return cls(records)

    @classmethod
    def fit(cls,out_dir):
        """Training-only historical CFD, prior first-step archive, any exact stage160 replay."""
        out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
        records={}
        def add(case,width,eligible,source_id,field=None):
            case=Path(case).resolve()
            key=(str(case),width)
            if key in records:
                return
            if not (case/"tile_result.json").is_file():
                return
            result=read_json(case/"tile_result.json")
            if not result.get("checks") or not all(result["checks"].values()):
                return
            h=np.load(case/"meshed_height_mm.npy")
            res=len(h)
            if h[:,width*res//256:].any():return
            if field is None: field=read_inlet(case,10+20*width/256,ny=16)
            if field["velocity"].shape!=(20,16,3):
                return
            records[key]={"case":str(case),"width":width,"source_id":source_id,"resolution":res,
                          "mesh":h,"field":field,"descriptor":descriptor(h,width),"eligible":eligible}
        old=ROOT/"outputs/trained_sequential_tiles_20261208/flow_data/manifest.json"
        if old.is_file():
            for r in read_json(old)["records"]:
                if r["split"]!="train":continue
                with np.load(r["flow_npz"],allow_pickle=False) as data:
                    f={k:data[k] for k in ("velocity","areas_mm2","z_mm","y_mm","y_edges_mm","z_edges_mm","sample_x_mm","x_boundary_mm")}
                add(r["case"],16*int(r["prefix_width"]),True,f"original_{r['source_index']}",f)
        for folder in (OUT/"first_step",OUT/"layout_search/evaluation",OUT/"full_design/stage160/evaluation"):
            file=folder/"decision.json"
            if not file.exists():file=folder/"progress.json"
            if not file.exists():continue
            d=read_json(file)
            width=d.get("assembled_width",112)
            inlet=d.get("inlet_case",d.get("seed_result",{}).get("case"))
            if inlet:add(inlet,width-48,True,"study_1003")
            for group in ("fine_observations","observations"):
                for rec in d.get(group,{}).values():
                    add(rec["case"],width,width<160,"study_1003")
        if len(records)<2:raise ValueError("Insufficient completed prefix-only flow archives")
        model=cls(list(records.values()))
        info=[{k:r[k] for k in ("case","width","source_id","resolution","eligible")} for r in model.records]
        save(out/"inlet_archive.json",{"records":info,"n_records":len(info),"n_eligible":len(model.approx),
            "method":"First try an identical prefix-only solved CFD mesh, highest resolution first. Otherwise select five nearest unique prefix meshes by the last four 16-grid height columns (weight .72), per-row mean of all committed heights (.20), and width (.08). Interpolate previously solved U using inverse-square distances; use target mesh open area. If every neighbor is solid at a target open bin use flow from same height pooled laterally, or nearest available height. Preserve interpolated signed duct flux. Legacy CFD data uses original training split only. New, unchosen stage-160 comparison cases are eligible only as exact replay."})
        return model

    def estimate(self,prefix_mm):
        h=np.asarray(prefix_mm);w=h.shape[1]
        if h.shape[0]!=256 or w not in (64,112,160,208):
            raise ValueError("Expected native committed 256-row geometry at a decision boundary")
        grids={r:mesh_input(h,r) for r in {row["resolution"] for row in self.records}|{64}}
        x=10+20*w/256
        for r in sorted(self.records,key=lambda row:-row["resolution"]):
            if r["width"]==w and np.array_equal(r["mesh"],grids[r["resolution"]]):
                f=read_inlet(Path(r["case"]),x,ny=16)
                return {**f,"source_kind":"measured","neighbor_records":[dict(case=r["case"],weight=1.0)],
                        "description":"Exact previously solved upstream CFD mesh and sampling face"}
        return self._estimate(grids[64],w,self.approx)

    def _estimate(self,grid,w,indices):
        d=np.linalg.norm(self.x-descriptor(grid,w),axis=1)
        order=sorted(indices,key=lambda j:(d[j],-self.records[j]["resolution"],self.records[j]["case"]))
        donors=[];found=set()
        for j in order:
            r=self.records[j];g=r["mesh"];n=len(g)
            coarse=g.reshape(16,n//16,16,n//16).mean((1,3))
            sig=geometry_signature(coarse,r["width"])
            if sig in found:continue
            donors.append(j);found.add(sig)
            if len(donors)==5:break
        if not donors:raise ValueError("No independent donor remains")
        weights=1/np.maximum(.001,d[donors])**2;weights/=weights.sum()
        fields=[self.records[i]["field"] for i in donors]
        u=np.stack([f["velocity"] for f in fields])
        area=np.stack([f["areas_mm2"] for f in fields])
        assigned=(weights[:,None,None]*area).sum(0)
        flux=np.nansum(weights[:,None,None,None]*area[:,:,:,None]*u,axis=0)
        pred=np.divide(flux,assigned[:,:,None],out=np.zeros_like(flux),where=assigned[:,:,None]>0)
        z=np.asarray(fields[0]["z_mm"]);y=np.asarray(fields[0]["y_mm"])
        ny=len(grid); col=w*ny//256-1
        target_area=(z[:,None]>grid[None,:,col]).reshape(len(z),16,ny//16).mean(2)*1.25
        gaps=(assigned==0)&(target_area>0)
        if gaps.any():
            any_z=np.flatnonzero(assigned.sum(1)>0)
            for iz in np.flatnonzero(gaps.any(1)):
                nearest=any_z[np.argmin(np.abs(any_z-iz))]
                pred[iz,gaps[iz]]=flux[nearest].sum(0)/assigned[nearest].sum()
        pred[target_area==0]=np.nan
        target_flux=float(np.nansum(weights[:,None,None]*area*u[:,:,:,0])*1e-6)
        initial_flux=float(np.nansum(pred[:,:,0]*target_area)*1e-6)
        if initial_flux<=0 or target_flux<=0:raise ValueError("Invalid inferred volume flow")
        pred*=target_flux/initial_flux
        return {"velocity":pred,"z_mm":z,"y_mm":y,"areas_mm2":target_area,"z_edges_mm":fields[0]["z_edges_mm"],
                "y_edges_mm":fields[0]["y_edges_mm"],"sample_x_mm":10+20*w/256-(20/ny)/2,
                "x_boundary_mm":10+20*w/256,"source_kind":"estimated","source_case":"",
                "signed_flow_m3_s":target_flux,"fallback_bins":int(gaps.sum()),
                "neighbor_records":[dict(case=self.records[i]["case"],width=self.records[i]["width"],
                                         weight=float(a),distance=float(d[i])) for i,a in zip(donors,weights)]}

    def validate(self,out_dir):
        """Leave out each original training design, plus any coarsened-geometry duplicate."""
        rows=[]
        for idx,r in enumerate(self.records):
            if not r["source_id"].startswith("original_"):continue
            k=r["width"]; orig=r["mesh"]; n=len(orig)
            et=geometry_signature(orig.reshape(16,n//16,16,n//16).mean((1,3)),k)
            remaining=[]
            for j in self.approx:
                d=self.records[j];g=d["mesh"];m=len(g)
                if d["source_id"]==r["source_id"] or geometry_signature(g.reshape(16,m//16,16,m//16).mean((1,3)),d["width"])==et:continue
                remaining.append(j)
            pred=self._estimate(orig,k,remaining)
            truth=r["field"]["velocity"]; mask=r["field"]["areas_mm2"]>0
            weights=r["field"]["areas_mm2"][mask]
            diff=pred["velocity"][mask]-truth[mask]
            if not np.isfinite(diff).all():raise ValueError("Holdout open-cell mask mismatch")
            rows.append({"source_id":r["source_id"],"width":k,"ux_mae_m_s":float(np.average(abs(diff[:,0]),weights=weights)),
                         "vector_rmse_m_s":float(np.sqrt(np.average(np.sum(diff**2,1),weights=weights))),
                         "uniform_ux_mae_m_s":float(np.average(abs(1-truth[mask,0]),weights=weights))})
        metrics={key:float(np.mean([r[key] for r in rows])) for key in ("ux_mae_m_s","vector_rmse_m_s","uniform_ux_mae_m_s")} if rows else {}
        result={"leave_one_original_design_out_count":len(rows),"mean_per_plane":metrics,"cases":rows,
                "scope":"Historical 16-cell CFD prefix cases at native-equivalent widths 128 and 192; not a direct validation at widths 160 or 208."}
        save(Path(out_dir)/"inlet_validation.json",result)
        return result
