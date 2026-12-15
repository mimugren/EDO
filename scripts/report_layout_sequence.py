"""Independently reconstruct a four-decision native layout and its final CFD comparison."""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

from run_pattern256 import append, extension, mesh_input, save, seed_map
from sequential_tile_flow import read_inlet


ROOT = Path(__file__).resolve().parents[1] / "outputs/pattern256_20261208"
WIDTHS = (64,112,160,208,256)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def checked_cfd(assembly, record, resolution=64):
    if not isinstance(record,dict):
        item=Path(record)
        record=load_json(item/"tile_result.json" if item.is_dir() else item)
    case=Path(record["case"]).resolve()
    saved=load_json(case/"tile_result.json")
    summary=load_json(saved["summary_path"])
    if not summary["checks"] or not all(summary["checks"].values()) or not all(saved["checks"].values()):
        raise ValueError(f"Incomplete numerical checks in {case}")
    measured=np.load(case/"meshed_height_mm.npy",allow_pickle=False)
    expected=mesh_input(assembly,resolution)
    np.testing.assert_array_equal(measured,expected)
    if not saved["verified_solid_height_columns"]:
        raise ValueError(f"CFD mesh geometry failed verification in {case}")
    result={}
    for key in ("base_max_C","pressure_drop_Pa"):
        values=np.array([record[key],saved[key],summary[key]],dtype=float)
        if not np.isfinite(values).all() or not np.allclose(values,values[0],atol=1e-9,rtol=0):
            raise ValueError(f"Inconsistent {key} in {case}")
        result[key]=float(values[0])
    return dict(**result,case=str(case),summary_path=saved["summary_path"],status=summary["status"],
                warnings=summary["warnings"],iterations=saved["iterations"],grid=[resolution,resolution],
                material_volume_mm3=float(measured.sum(dtype=float)*(20/resolution)**2),
                native_volume_mm3=float(assembly.sum(dtype=float)*(20/256)**2),
                meshed_height_sha256=hashlib.sha256(np.ascontiguousarray(measured,dtype="<f8").tobytes()).hexdigest())


def handoff(stage, stage_folder, prefix, previous, choice):
    """Verify the actual conditioning plane against the committed mesh and earlier export."""
    case = Path(stage["inlet_case"]).resolve()
    measured=np.load(case/"meshed_height_mm.npy",allow_pickle=False)
    np.testing.assert_array_equal(mesh_input(prefix,len(measured)), measured)
    x=10 + 20*prefix.shape[1]/256
    np.testing.assert_allclose(x,stage["x_boundary_mm"],atol=1e-7,rtol=0)
    plane=read_inlet(case,x,ny=16)
    np.testing.assert_allclose(plane["sample_x_mm"],stage["sample_x_mm"],atol=1e-7,rtol=0)
    info={"boundary_x_mm":x, "sample_x_mm":plane["sample_x_mm"], "source_case":str(case),
          "source_grid":len(measured), "observed_volume_flow_m3_s":plane["signed_flow_m3_s"],
          "prefix_mesh_equal":True,"same_as_previous_export":None}
    recorded=Path(stage_folder)/"inlet_condition.npz"
    if recorded.is_file():
        with np.load(recorded,allow_pickle=False) as entry:
            if Path(str(entry["source_case"].item())).resolve()!=case:
                raise ValueError("Successor inlet NPZ names a different solver case")
            for key in ("velocity","areas_mm2","y_edges_mm","z_edges_mm","sample_x_mm","x_boundary_mm"):
                if not np.array_equal(entry[key],plane[key],equal_nan=True):
                    raise ValueError(f"Mismatch between successor inlet NPZ and solved upstream {key}")
            info.update(saved_successor_inlet=str(recorded.resolve()),saved_successor_matches_solver=True)
    if previous is not None:
        prior=load_json(Path(previous)/"evaluation/decision.json")
        source=Path(prior["fine_observations"][str(choice)]["case"]).resolve()
        info.update(previous_chosen_64grid_case=str(source),same_as_previous_chosen_64grid_case=case==source)
        if case==source and not recorded.is_file():
            info["saved_successor_matches_solver"]=None
        filename=Path(previous)/"evaluation/next_inputs.npz"
        if filename.is_file():
            with np.load(filename,allow_pickle=False) as fields:
                key=f"{choice}_"
                if key+"source_case" in fields:
                    np.testing.assert_array_equal(fields[key+"geometry_mm"],prefix[:,-16:])
                    same_case=Path(str(fields[key+"source_case"].item())).resolve()==case
                    equal=np.array_equal(fields[key+"velocity"],plane["velocity"],equal_nan=True)
                    area_equal=np.array_equal(fields[key+"areas_mm2"],plane["areas_mm2"])
                    coords_equal=all(np.array_equal(fields[key+prop],plane[prop]) for prop in
                                     ("y_edges_mm","z_edges_mm","sample_x_mm","x_boundary_mm"))
                    info.update(previous_export=str(filename.resolve()),same_source_case=same_case,
                                same_velocity=equal,same_open_area=area_equal,same_sampling_axes=coords_equal,
                                same_as_previous_export=bool(same_case and equal and area_equal and coords_equal))
                    if same_case and not info["same_as_previous_export"]:
                        raise ValueError("Previous export disagrees with reconstructed plane from the identical case")
    return info


def draw(maps, straight, summary, out):
    ink="#163249"; muted="#4c6272"; solid=LinearSegmentedColormap.from_list(
        "height_mm",["#ffffff","#d4e8e8","#85bdc1","#367e89","#153e53"])
    with plt.rc_context({"font.family":["Malgun Gothic","DejaVu Sans"],"font.size":10,
                         "axes.unicode_minus":False,"text.color":ink,"axes.labelcolor":ink,
                         "xtick.color":muted,"ytick.color":muted,"axes.edgecolor":"#bdcdd0"}):
        fig=plt.figure(figsize=(10.6,8.65))
        fig.text(.063,.951,"48열씩 이어 만든 전체 형상과 직선 연장 기준",fontsize=19,weight="bold")
        delta=summary["final_minus_straight"]
        fig.text(.065,.903,f"완성안과 기준의 차이    바닥 최고온도 {delta['base_max_C']:+.2f} °C     압력손실 {delta['pressure_drop_Pa']:+.4f} Pa",
                 fontsize=12,color=ink)
        layout=fig.add_gridspec(2,4,left=.078,right=.93,bottom=.18,top=.815,
                                wspace=.38,hspace=.59,width_ratios=[1,1,1,.065])
        records=[summary["seed"],*summary["stages"],summary["straight_reference"]]
        for ip,(h,record) in enumerate(zip([*maps,straight],records)):
            r,c=divmod(ip,3); ax=fig.add_subplot(layout[r,c])
            right=h.shape[1]*20/256
            pic=ax.imshow(h,origin="lower",extent=(0,right,0,20),interpolation="nearest",
                          aspect="equal",cmap=solid,vmin=0,vmax=10)
            if right<20:
                ax.add_patch(Rectangle((right,0),20-right,20,hatch="//",edgecolor="#ced8dd",facecolor="#f0f3f5",lw=.45))
            if 1<=ip<=4:
                ax.axvline(WIDTHS[ip-1]*20/256,color="#d86620",lw=1.55,ls="--")
            ax.set(xlim=(0,20),ylim=(0,20),xticks=[0,5,10,15,20],yticks=[0,5,10,15,20])
            ax.tick_params(labelsize=8,pad=1.5)
            if c==0: ax.set_ylabel("y (mm)",fontsize=9,labelpad=2)
            ax.set_xlabel("x (mm)",fontsize=9,labelpad=1)
            if ip==0: title="시작 형상 · 64열"
            elif ip==5: title="직선 연장 기준 · 256열"
            else:
                identity="직선" if record["chosen_id"]==-1 else f"#{record['chosen_id']}"
                title=f"{ip}단계 · {h.shape[1]}열 · {identity}"
            ax.set_title(title,loc="left",fontsize=12.5,weight="bold",pad=6)
            cfd=record.get("cfd")
            if cfd:
                ax.text(.5,-.265,f"{cfd['base_max_C']:.2f} °C   |   {cfd['pressure_drop_Pa']:.4f} Pa",
                        transform=ax.transAxes,ha="center",fontsize=9.5,weight="bold",color=ink)
            elif record.get("selection")=="offline":
                inlet_status="기존 CFD 입력" if record["inlet_kind"]=="measured" else "추정 유동 입력"
                ax.text(.5,-.265,"모델 선택 · "+inlet_status,transform=ax.transAxes,
                        ha="center",fontsize=9.2,color=muted)
        fig.colorbar(pic,cax=fig.add_subplot(layout[:,3]),label="바닥 위 높이 (mm)")
        fig.text(.066,.072,"패널 수치는 64 × 64 평면 격자의 전체 덕트 CFD 결과입니다. 왼쪽 값은 바닥 최고온도, 오른쪽 값은 압력손실입니다.",
                 color=muted,fontsize=9.1)
        fig.text(.066,.036,"빗금은 아직 형상을 추가하지 않은 바닥입니다. 주황선은 해당 단계에서 추가한 조각의 시작 위치입니다.",
                 color=muted,fontsize=9.1)
        path=out/"sequence_overview.png"
        fig.savefig(path,dpi=170,facecolor="white")
        plt.close(fig)
    return path


def render_sequence(stage_dirs, chosen_ids, seed64_case=None, straight64_case=None, out=None,
                    *, trace_data=None, straight_height=None):
    if len(stage_dirs)!=4 or len(chosen_ids)!=4:
        raise ValueError("Expected four stage folders and four measured choices")
    out=Path(out) if out is not None else ROOT/"full_sequence"
    out.mkdir(parents=True,exist_ok=True)
    if straight64_case is None: straight64_case=ROOT/"full_length_reference/result.json"
    if straight_height is None: straight_height=ROOT/"full_length_reference/height_mm.npy"
    prefix=seed_map()
    maps=[prefix]
    seed={"width":64,"cfd":checked_cfd(prefix,seed64_case) if seed64_case else None}
    stages=[]; past=None; past_id=None
    for step,(folder,identifier) in enumerate(zip(stage_dirs,chosen_ids),1):
        folder=Path(folder).resolve(); identifier=int(identifier)
        decision=load_json(folder/"evaluation/decision.json")
        stored=np.load(folder/"prefix.npy",allow_pickle=False)
        np.testing.assert_array_equal(prefix,stored)
        w=WIDTHS[step-1]
        if (decision["status"]!="complete" or decision["prefix_width"]!=w or
                decision["assembled_width"]!=w+48 or decision["refined_resolution"]!=64 or decision["overlap"]!=16):
            raise ValueError(f"Unexpected stage dimensions/settings in {folder}")
        tiles=np.load(folder/"candidates.npy",mmap_mode="r",allow_pickle=False)
        if identifier!=int(decision["control_id"]) and not 0<=identifier<len(tiles):
            raise ValueError(f"Invalid candidate ID {identifier}")
        tile=extension(prefix) if identifier==decision["control_id"] else tiles[identifier]
        if tile.shape!=(256,64) or not np.isfinite(tile).all() or np.min(tile)<0 or np.max(tile)>10:
            raise ValueError("Invalid native candidate geometry")
        np.testing.assert_array_equal(prefix[:,-16:],tile[:,:16])
        inlet=handoff(decision,folder,prefix,past,past_id)
        full=append(prefix,tile)
        np.testing.assert_array_equal(full[:,:w],prefix)
        record=checked_cfd(full,decision["fine_observations"][str(identifier)])
        stage={"stage":step,"prefix_width":w,"assembled_width":w+48,"chosen_id":identifier,
               "directory":str(folder),"shared_pixels_equal":4096,"inlet":inlet,"cfd":record}
        if trace_data:
            t=trace_data["stages"][step-1]
            for field in ("prefix_width","assembled_width","chosen_id"):
                if field in t and t[field]!=stage[field]: raise ValueError(f"Trace mismatch for {field}")
            for field in ("base_max_C","pressure_drop_Pa"):
                np.testing.assert_allclose(t[field],record[field],atol=1e-9,rtol=0)
        stages.append(stage);maps.append(full)
        past,past_id,prefix=folder,identifier,full
    if trace_data and trace_data.get("final_height_mm"):
        np.testing.assert_array_equal(maps[-1],np.load(trace_data["final_height_mm"],allow_pickle=False))
    reference=np.concatenate([maps[0],np.repeat(maps[0][:,-1:],192,axis=1)],axis=1)
    np.testing.assert_array_equal(reference,np.load(straight_height,allow_pickle=False))
    ref=checked_cfd(reference,straight64_case);final=stages[-1]["cfd"]
    diffs={k:float(final[k]-ref[k]) for k in ("base_max_C","pressure_drop_Pa","material_volume_mm3")}
    relative={k:100*v/ref[k] for k,v in diffs.items() if k!="base_max_C" and ref[k]!=0}
    summary={"seed":seed,"stages":stages,"widths":list(WIDTHS),"final_cfd":final,"straight_reference":{"cfd":ref},
             "final_minus_straight":diffs,"final_minus_straight_percent":relative,
             "material_volume_basis":"Sum of actually meshed solid heights above the shared base times (20/64 mm)^2.",
             "comparison_scope":"Same seed, 20x20 mm footprint, 64x64 footprint mesh, 1 m/s inlet, 1.2 W bottom heat. "
                                "Each stage solves the full duct with remaining columns as bare base. Different committed widths are different geometries."}
    save(out/"sequence_summary.json",summary)
    return draw(maps,reference,summary,out),summary


def from_trace(trace_path, straight, reference_height, out, seed=None):
    trace=load_json(trace_path);rows=trace["stages"]
    return render_sequence([r["directory"] for r in rows],[r["chosen_id"] for r in rows],
                           seed,straight,out,trace_data=trace,straight_height=reference_height)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace",type=Path,default=ROOT/"full_design/trace.json")
    parser.add_argument("--straight",type=Path,default=ROOT/"full_length_reference/result.json")
    parser.add_argument("--straight-height",type=Path,default=ROOT/"full_length_reference/height_mm.npy")
    parser.add_argument("--seed-case",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"full_sequence")
    args=parser.parse_args()
    image_path,report=from_trace(args.trace,args.straight,args.straight_height,args.out,args.seed_case)
    print(json.dumps({"image":str(image_path),"final_minus_straight":report["final_minus_straight"]},indent=2))
