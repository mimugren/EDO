"""Solve a physical tile heightmap in the project's heated duct using serial OpenFOAM."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

import openfoam
from gpu_cfd_setup import BOARD_POWER_W, CFM_BY_INLET_C, SCALE, configure_gpu
from make_basic_case import generate as generate_baseline, write_text
from make_heightmap_case import assign_regions, mesh_dictionary
from run_pipeline import check_mesh, save, utc
from summarize_basic_case import foam_field


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"upstream_cells": 5, "downstream_cells": 15, "vertical_cell_mm": 1.0}
SCOPE = ("Single coarse Cartesian grid, steady laminar conjugate heat transfer, "
         "1 m/s and 25 C duct inlet, 1.2 W base heating. All reported "
         "iterations are steady solver iterations. No physical time series.")


def prepare(case, height, iterations, signature, *, localized_heater=False, gpu_inlet_c=None,
            heat_w=None, air_height_mm=None):
    scale = SCALE if gpu_inlet_c is not None else (1, 1, 1)
    height = height * scale[2]
    meta = generate_baseline(case, 1, iterations, False, localized_heater=localized_heater)
    grid, edges = mesh_dictionary(SETTINGS, len(height), localized_heater=localized_heater,
                                  scale=scale, air_height_mm=air_height_mm)
    write_text(case, "system/blockMeshDict", grid)
    for filename, old, new in (
        ("system/fluid/fvSolution", "maxIter 100;", "maxIter 1000;"),
        ("system/controlDict", "purgeWrite 0;", "purgeWrite 2;"),
    ):
        original = (case / filename).read_text(encoding="utf-8")
        if original.count(old) != 1:
            raise ValueError(f"Unexpected baseline setting in {filename}")
        write_text(case, filename, original.replace(old, new))
    np.save(case / "meshed_height_mm.npy", height)
    nx, ny, nz = (len(edges[axis]) - 1 for axis in "xyz")
    base_layers = round(2.0 / SETTINGS["vertical_cell_mm"])
    dz = SETTINGS["vertical_cell_mm"] * scale[2]
    solid = nx * ny * base_layers + int((height / dz).sum())
    cells = {"total": nx * ny * nz, "solid": solid, "fluid": nx * ny * nz - solid}
    geometry = meta["geometry_mm"]
    for key in ("fin_min", "fin_max"):
        geometry.pop(key, None)
    geometry.update(footprint_origin=[10.0, 0.0], footprint_size=[20.0, 20.0],
                    actual_meshed_max_extra_height=float(height.max()))
    for key in ("domain_min", "domain_max", "base_min", "base_max", "footprint_origin", "footprint_size"):
        geometry[key] = [value * factor for value, factor in zip(geometry[key], scale)]
    geometry["domain_max"][2] = edges["z"][-1]
    meta.update(generator="edo.sequential_tile_cfd.v1", verification_scope=SCOPE)
    meta["model"]["description"] = "A physical heightmap on the heated base in the shared duct"
    geometry.pop("fin_count", None)
    if localized_heater:
        meta["verification_scope"] = SCOPE.replace("1.2 W base heating", "1.2 W centered 10×10 mm heater")
    meta["geometry_source"] = {"heightmap_units": "mm above base", "axis_order": "y,x",
                               "input_signature": signature}
    meta["mesh"] = {"method": "blockMesh; cell-centre region assignment from physical tile heights",
                    "expected_cells": cells, "cell_edges_mm": edges,
                    "cell_edge_mm": dz, "vertical_cell_mm": dz,
                    "heightmap_pixel_mm": [width / ny for width in geometry["footprint_size"]]}
    if gpu_inlet_c is not None:
        meta["geometry_source"]["input_to_case_scale_xyz"] = scale
        configure_gpu(case, meta, gpu_inlet_c, heat_w)
    save(case / "metadata.json", meta)
    return cells


def input_signature(height, iterations, localized_heater=False, gpu_inlet_c=None, heat_w=None,
                    air_height_mm=None):
    digest = hashlib.sha256(height.tobytes())
    digest.update(json.dumps([list(height.shape), iterations, SETTINGS], sort_keys=True).encode())
    if localized_heater:
        digest.update(b"localized_heater")
    if gpu_inlet_c is not None:
        digest.update(json.dumps([gpu_inlet_c, heat_w, air_height_mm]).encode())
        digest.update((ROOT / "scripts" / "gpu_cfd_setup.py").read_bytes())
    for name in ("make_basic_case.py", "make_heightmap_case.py", "sequential_tile_cfd.py",
                 "summarize_basic_case.py"):
        digest.update((ROOT / "scripts" / name).read_bytes())
    digest.update((openfoam.BIN / "chtMultiRegionSimpleFoam.exe").read_bytes())
    return digest.hexdigest()


def solve(height_mm, name, *, iterations=1000, localized_heater=False, gpu_inlet_c=None,
          heat_w=None, air_height_mm=None):
    """Run or reuse a matching finished case. Preserve incomplete and failed attempts."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Run name must contain only letters, digits, hyphens or underscores")
    height = np.ascontiguousarray(height_mm, dtype="<f8")
    if (height.ndim != 2 or height.shape[0] != height.shape[1] or len(height) < 2
            or not np.isfinite(height).all() or height.min() < 0 or height.max() >= 20):
        raise ValueError("Expected a finite, square heightmap in mm above the base with headspace")
    if not np.array_equal(height, np.round(height / SETTINGS["vertical_cell_mm"]) * SETTINGS["vertical_cell_mm"]):
        raise ValueError("Heights must lie on the stated vertical mesh; implicit rounding is disabled")
    if not isinstance(iterations, int) or iterations < 300 or iterations % 100:
        raise ValueError("iterations must be a multiple of 100 and at least 300")
    if gpu_inlet_c is not None:
        if gpu_inlet_c not in CFM_BY_INLET_C:
            raise ValueError("Choose a documented GPU inlet temperature")
        localized_heater = True
        heat_w = BOARD_POWER_W if heat_w is None else heat_w
        if not 0 < heat_w <= BOARD_POWER_W:
            raise ValueError("GPU heat must be positive and at most 600 W")
        if air_height_mm is not None:
            dz = SETTINGS["vertical_cell_mm"] * SCALE[2]
            if not height.max() * SCALE[2] < air_height_mm <= 40 or air_height_mm % dz:
                raise ValueError("GPU air height must align to the 2 mm grid and leave headspace")
    elif heat_w is not None or air_height_mm is not None:
        raise ValueError("Specify a GPU inlet temperature to set GPU heat or duct height")
    if localized_heater and len(height) % 4:
        raise ValueError("The 10 mm heater edges require a resolution divisible by four")
    signature = input_signature(height, iterations, localized_heater, gpu_inlet_c, heat_w, air_height_mm)
    attempt = 0
    while True:
        attempt += 1
        run_name = name if attempt == 1 else f"{name}_r{attempt}"
        case = ROOT / "runs" / run_name
        out = ROOT / "outputs" / run_name
        result_path = case / "tile_result.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            fields = case / str(iterations) / "fluid"
            if (result["input_signature"] == signature and (fields / "C").is_file()
                    and (fields / "U").is_file() and (out / "summary.json").is_file()):
                return result
        if out.exists():
            continue
        try:
            case.mkdir()
            break
        except FileExistsError:
            continue

    state = {"run_name": run_name, "case": str(case), "output": str(out),
             "input_signature": signature, "started_utc": utc(), "iterations": iterations,
             "heating_mode": "localized" if localized_heater else "uniform"}
    def run_tool(tool, log, *args):
        log_path = case / "logs" / log
        if openfoam.run(tool, args, case, log_path, timeout=3600):
            raise RuntimeError(f"OpenFOAM stage failed: {log_path}")

    try:
        cells = prepare(case, height, iterations, signature, localized_heater=localized_heater,
                        gpu_inlet_c=gpu_inlet_c, heat_w=heat_w, air_height_mm=air_height_mm)
        (case / "logs").mkdir()
        save(case / "pipeline.json", {**state, "status": "running"})
        run_tool("blockMesh", "blockMesh.log")
        run_tool("postProcess", "all_cell_centres.log", "-func", "writeCellCentres", "-time", "0")
        assign_regions(case)
        run_tool("splitMeshRegions", "splitMeshRegions.log", "-cellZones", "-overwrite")
        for region in ("solid", "fluid"):
            logfile = f"checkMesh_{region}.log"
            run_tool("checkMesh", logfile, "-region", region)
            check_mesh(case / "logs" / logfile, cells[region])
        run_tool("chtMultiRegionSimpleFoam", "solver.log")
        for region in ("solid", "fluid"):
            run_tool("postProcess", f"centres_{region}.log", "-region", region,
                     "-func", "writeCellCentres", "-latestTime")
        xyz = foam_field(case / str(iterations) / "solid" / "C", cells["solid"]) * 1000
        meta = json.loads((case / "metadata.json").read_text(encoding="utf-8"))
        geometry = meta["geometry_mm"]
        raised = xyz[xyz[:, 2] > geometry["base_max"][2]]
        pitch_x, pitch_y = meta["mesh"]["heightmap_pixel_mm"]
        x0, y0 = geometry["footprint_origin"]
        ix = np.floor((raised[:, 0] - x0) / pitch_x).astype(int)
        iy = np.floor((raised[:, 1] - y0) / pitch_y).astype(int)
        if np.any((ix < 0) | (iy < 0) | (ix >= len(height)) | (iy >= len(height))):
            raise ValueError("Raised solid extends outside the design footprint")
        solved_height = np.bincount(iy * len(height) + ix, minlength=height.size).reshape(height.shape)
        np.testing.assert_array_equal(solved_height * meta["mesh"]["vertical_cell_mm"],
                                      np.load(case / "meshed_height_mm.npy", allow_pickle=False))
        summary_argv = [sys.executable, str(ROOT / "scripts" / "summarize_basic_case.py"),
                        "--case", str(case), "--output", str(out), "--require-pressure-target", "--no-plots"]
        with (case / "logs" / "summary.log").open("x", encoding="utf-8") as log:
            checked = subprocess.run(summary_argv, stdout=log, stderr=subprocess.STDOUT,
                                     env={**os.environ, "PYTHONUTF8": "1",
                                          "MPLCONFIGDIR": str(ROOT / ".tools/matplotlib")},
                                     timeout=360)
        if not (case / "completed.json").is_file():
            raise RuntimeError(f"Postprocessor did not finish: {case / 'logs' / 'summary.log'}")
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        if checked.returncode and summary["status"] != "requires_review":
            raise RuntimeError(f"Postprocessor failed: {case / 'logs' / 'summary.log'}")
        keys = ("base_mean_C", "base_max_C", "pressure_drop_Pa", "relative_mass_imbalance",
                "relative_advective_energy_difference", "checks", "warnings", "status",
                "solver_elapsed_seconds", "last_200_iterations", "heating_metrics")
        result = {**state, **{k: summary[k] for k in keys}, "finished_utc": utc(),
                  "summary_path": str(out / "summary.json"), "cells": cells,
                  "verified_solid_height_columns": True}
        save(result_path, result)
        save(case / "pipeline.json", result)
        return result
    except BaseException as exc:
        save(case / "pipeline.json", {**state, "status": "failed", "finished_utc": utc(),
                                      "error": str(exc)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("height_mm", type=Path)
    parser.add_argument("name")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--localized-heater", action="store_true",
                        help="Apply 1.2 W to the central 10 × 10 mm underside patch")
    parser.add_argument("--gpu-inlet-c", type=int, choices=CFM_BY_INLET_C)
    parser.add_argument("--heat-w", type=float)
    parser.add_argument("--gpu-air-height-mm", type=float, help="Air height above the base, default 40 mm")
    args = parser.parse_args()
    result = solve(np.load(args.height_mm, allow_pickle=False), args.name, iterations=args.iterations,
                   localized_heater=args.localized_heater, gpu_inlet_c=args.gpu_inlet_c,
                   heat_w=args.heat_w, air_height_mm=args.gpu_air_height_mm)
    print(json.dumps(result, indent=2, ensure_ascii=False))
