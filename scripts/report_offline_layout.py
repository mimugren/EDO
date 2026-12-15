"""Validate the model-only design path, frozen inlet fields and final OpenFOAM result."""
from pathlib import Path
import argparse
import hashlib

import numpy as np

from offline_layout_inlet import OfflineInlet
from report_layout_sequence import WIDTHS, checked_cfd, draw, load_json
from run_pattern256 import OUT, append, extension, mesh_input, save, seed_map


def verify_path(base):
    base=Path(base)
    trace=load_json(base/"trace.json")
    rows=trace["stages"]
    if len(rows)!=4 or trace["status"] not in ("geometry_frozen","final_validated","final_requires_review"):
        raise ValueError("Need all four frozen choices")
    bank=OfflineInlet.from_manifest(base/"inlet_bank/inlet_archive.json")
    maps=[seed_map()]; stages=[]
    for j,row in enumerate(rows):
        directory=Path(row["directory"]);prefix=maps[-1];w=WIDTHS[j];i=int(row["chosen_id"])
        assert row["prefix_width"]==w and row["assembled_width"]==w+48
        np.testing.assert_array_equal(np.load(directory/"prefix.npy",allow_pickle=False),prefix)
        if i==-1: tile=extension(prefix)
        else:
            tiles=np.load(directory/"candidates.npy",mmap_mode="r",allow_pickle=False)
            if not 0<=i<len(tiles):raise ValueError("Invalid chosen candidate index")
            tile=tiles[i]
        full=append(prefix,tile)
        np.testing.assert_array_equal(prefix,full[:,:w])
        rec={"stage":j+1,"directory":str(directory),"width":w+48,"chosen_id":i,"family":row["family"],
             "shared_native_pixels_equal":4096}
        if j==0:
            d=load_json(row["decision"]); source=d["fine_observations"][str(i)]
            rec.update(selection="previously measured first design",cfd=checked_cfd(full,source))
            np.testing.assert_array_equal(full,np.load(base/"initial_height_mm.npy"))
        else:
            ranking=load_json(row["ranking"])
            observed=load_json(directory/"inlet_provenance.json")
            if ranking["chosen_id"]!=i or ranking["candidate_cfd_calls"]!=0 or ranking["selected"]["rank"]!=1:
                raise ValueError("Selection is inconsistent with stored offline scores")
            if ranking["geometry_sha256"]!=hashlib.sha256(np.ascontiguousarray(prefix).tobytes()).hexdigest():
                raise ValueError("Offline scoring record names different prefix geometry")
            np.testing.assert_array_equal(full,np.load(directory/"committed_height_mm.npy",allow_pickle=False))
            reconstructed=bank.estimate(prefix)
            if reconstructed["source_kind"]!=observed["source_kind"] or row["inlet_source_kind"]!=observed["source_kind"]:
                raise ValueError("Inlet source label differs from replay")
            replay_donors=[(r["case"],r["weight"]) for r in reconstructed["neighbor_records"]]
            saved_donors=[(r["case"],r["weight"]) for r in observed["neighbor_records"]]
            if replay_donors!=saved_donors:raise ValueError("Different neighbors from the frozen design decision")
            with np.load(directory/"inlet.npz",allow_pickle=False) as fields:
                for key in ("y_edges_mm","z_edges_mm","velocity","areas_mm2","sample_x_mm","x_boundary_mm"):
                    np.testing.assert_allclose(fields[key],reconstructed[key],rtol=1e-12,atol=1e-12,equal_nan=True)
            rec.update(selection="offline",inlet_kind=observed["source_kind"],inlet_replay_matches=True,
                       inlet_source_case=observed.get("source_case"),inlet_neighbors=observed["neighbor_records"],
                       number_ranked=ranking["candidate_count"],candidate_cfd_calls=0,
                       predicted_Tmax_C=ranking["selected"]["predicted_Tmax_C"],
                       predicted_dp_Pa=ranking["selected"]["predicted_dp_Pa"])
        stages.append(rec);maps.append(full)
    np.testing.assert_array_equal(maps[-1],np.load(trace["final_height_mm"],allow_pickle=False))
    if hashlib.sha256(np.ascontiguousarray(maps[-1]).tobytes()).hexdigest()!=trace["final_sha256"]:
        raise ValueError("Final layout differs from the frozen design")
    np.testing.assert_array_equal(mesh_input(maps[-1],64),np.load(base/"final_grid64_height_mm.npy",allow_pickle=False))
    return maps,stages


def render(base):
    base=Path(base); maps,stages=verify_path(base)
    ref_folder=OUT/"full_length_reference"
    straight=np.concatenate([maps[0],np.repeat(maps[0][:,-1:],192,axis=1)],axis=1)
    np.testing.assert_array_equal(straight,np.load(ref_folder/"height_mm.npy",allow_pickle=False))
    reference=checked_cfd(straight,ref_folder/"result.json")
    final=checked_cfd(maps[-1],base/"final_result.json")
    stages[-1]["cfd"]=final
    difference={k:final[k]-reference[k] for k in ("base_max_C","pressure_drop_Pa","material_volume_mm3")}
    summary={"seed":{"width":64,"cfd":None},"stages":stages, "final_cfd":final,
             "straight_reference":{"cfd":reference},"final_minus_straight":difference,
             "final_minus_straight_percent":{k:100*v/reference[k] for k,v in difference.items() if k!="base_max_C"},
             "candidate_cfd_calls_after_first_verified_choice":0,
             "above_base_volume_definition":"Sum of solved heightmap cells above the shared base times (20/64 mm)^2.",
             "scope":"Each decision appended 48 free columns while fixing 16 overlap columns. "
                     "The first decision already had 64-grid CFD. The next three decisions used only predicted scores. "
                     "The design was frozen before endpoint CFD. Shape progression is a design sequence, not a transient CFD solution."}
    dest=base/"report"
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/"sequence_summary.json",summary)
    return draw(maps,straight,summary,dest),summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=OUT/"offline_search")
    args=p.parse_args()
    output,s=render(args.base)
    print(output)
    print(s["final_minus_straight"])
