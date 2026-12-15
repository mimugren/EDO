"""Generate independent next-tile samples, advance one committed design, verify its end."""
import argparse
import hashlib
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
# Keep MKL on the caller's thread while PyTorch owns the OpenMP CPU pool.
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import numpy as np

from run_offline_pattern_path import archive_condition, digest, native_json, read, report, validate
from run_pattern256 import OUT, append, mesh_input, save, seed_map

BASE = OUT/"learned_sequence"


def unique_samples(proposer, prefix, seed, draws=64):
    from propose_layout_options import group_of, inspect
    from audit_layout_options import measure
    native_seen, mesh_seen = set(), set()
    retained = []
    requested = 0
    for batch in range(2):
        # Further sampling, if almost all decoded outputs coincide, is confined to
        # this one committed state and uses an independent reproducible seed.
        actual_seed = seed+10000*batch
        generated = proposer.propose(prefix, n=draws, seed=actual_seed)
        requested += len(generated)
        for sample, (tile, metadata) in enumerate(generated):
            tile = np.asarray(tile, dtype=np.float32)
            if tile.shape!=(256,64) or not np.isfinite(tile).all() or tile.min()<0 or tile.max()>10.00001:
                raise ValueError("Invalid generated tile")
            full = append(prefix,tile)
            physical = mesh_input(full,64)
            native_hash, mesh_hash = digest(tile), digest(physical)
            if native_hash in native_seen or mesh_hash in mesh_seen:
                continue
            native_seen.add(native_hash)
            mesh_seen.add(mesh_hash)
            desc = inspect(tile[:,:16],tile[:,16:])
            family = group_of(desc) or "mixed"
            x = prefix.shape[1]//4
            physical_zoom = physical[:,x-4:x+12].repeat(4,0).repeat(4,1)
            physical_desc = measure(physical_zoom,local=False)
            info = {"sample_index_in_draw":sample,"draw_seed":actual_seed,
                    "native_sha256":native_hash,"meshed_sha256":mesh_hash,
                    "family":family,"physical_family":group_of(physical_desc) or "mixed",
                    "latent":native_json(metadata)}
            retained.append((tile,full,info))
        if len(retained)>=8:
            break
    if not retained:
        raise RuntimeError("The learned proposal model supplied no valid continuations")
    return retained, requested


def design():
    from learned_tile_proposer import LearnedProposer
    from learned_sequence_scorer import SequenceScorer
    from offline_layout_inlet import OfflineInlet
    import torch
    torch.set_num_threads(2)
    BASE.mkdir(exist_ok=True,parents=True)
    trace_file=BASE/"trace.json"
    if trace_file.exists() and read(trace_file).get("status") in {"geometry_frozen","final_validated","final_requires_review"}:
        raise FileExistsError("This learned trajectory is already frozen")
    prefix=seed_map()
    np.save(BASE/"initial_height_mm.npy",prefix)
    estimator=OfflineInlet.fit(BASE/"inlet_bank")
    scorer=SequenceScorer.load(BASE)
    proposer=LearnedProposer.load()
    trace={"status":"selecting","stages":[],"candidate_cfd_calls":0,
           "seed_source_index":1003,"initial_sha256":digest(prefix)}
    trace["model_sha256"] = {
        str(f.relative_to(BASE)): hashlib.sha256(f.read_bytes()).hexdigest()
        for folder in (BASE/"model",BASE/"scorer")
        for f in sorted(folder.iterdir()) if f.suffix in {".pt",".pth",".npz",".json"}
    }
    save(trace_file,trace)
    for num,stage in enumerate((112,160,208,256)):
        directory=BASE/f"stage{stage}"
        directory.mkdir(exist_ok=True)
        width=prefix.shape[1]
        np.save(directory/"prefix.npy",prefix)
        inlet=estimator.estimate(prefix)
        provenance=archive_condition(directory,inlet)
        pool,requested=unique_samples(proposer,prefix,3401+num)
        tiles,assemblies,admissions=zip(*pool,strict=True)
        np.save(directory/"candidates.npy",np.stack(tiles))
        save(directory/"families.json",[a["family"] for a in admissions])
        save(directory/"proposal_provenance.json",{"input_sha256":digest(prefix),
             "requested_samples":requested,"distinct_candidates":len(pool),"samples":admissions})
        scores=native_json(scorer.rank(assemblies,inlet=inlet,prefix_width=width))
        if len(scores)!=len(pool) or sorted(int(r["rank"]) for r in scores)!=list(range(1,len(pool)+1)):
            raise ValueError("Expected one rank for each retained learned sample")
        rows=[{"id":i,"family":admissions[i]["family"],**r} for i,r in enumerate(scores)]
        selected=next(row for row in rows if row["rank"]==1)
        i=int(selected["id"])
        path=directory/"ranking.json"
        save(path,{"prefix_width":width,"assembled_width":stage,"chosen_id":i,"selected":selected,
                  "candidates":rows,"candidate_count":len(rows),"draw_count":requested,
                  "inlet_source_kind":provenance.get("source_kind"),"candidate_cfd_calls":0,
                  "fixed_overlap_pixel_count":4096})
        previous=prefix
        prefix=assemblies[i]
        np.testing.assert_array_equal(prefix[:,:width],previous)
        if prefix.shape!=(256,stage):
            raise ValueError("Incorrect assembled native dimensions")
        saved=directory/"committed_height_mm.npy"
        np.save(saved,prefix)
        trace["stages"].append({"directory":str(directory),"ranking":str(path),"prefix_width":width,
            "assembled_width":stage,"chosen_id":i,"family":selected["family"],"candidate_count":len(rows),
            "selection":"minimum offline calibrated predicted Tmax; pressure breaks temperature ties",
            "inlet_source_kind":provenance.get("source_kind"),"predicted_Tmax_C":selected["predicted_Tmax_C"],
            "predicted_dp_Pa":selected["predicted_dp_Pa"],"geometry_sha256":digest(prefix),
            "height_mm":str(saved)})
        save(trace_file,trace)
        report(f"Committed {stage} columns, learned candidate {i}/{len(rows)}, U {provenance.get('source_kind')}",BASE)
    final=BASE/"final_height_mm.npy"
    np.save(final,prefix)
    np.save(BASE/"final_grid64_height_mm.npy",mesh_input(prefix,64))
    trace.update(status="geometry_frozen",final_height_mm=str(final),final_sha256=digest(prefix))
    save(trace_file,trace)
    report(f"Frozen native endpoint {trace['final_sha256']}",BASE)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["design","validate"])
    if parser.parse_args().mode=="design":
        design()
    else:
        validate(BASE,"learnedseq256")
