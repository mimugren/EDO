"""Conjugate CFD for a ducted server cooler with explicit fins and heat spreader."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import subprocess

import numpy as np

import openfoam
from gpu_cfd_setup import BOARD_POWER_W, CFM_BY_INLET_C, configure_gpu
from make_basic_case import field, generate, header, write_text
from run_pipeline import check_mesh, save
from summarize_basic_case import foam_field

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 100.0
FIN_LENGTH = 224.0
AIR_HEIGHT = 28.0
SPREADER = 4.0
FIN_LIMIT = 27.0
LEAD = 20.0
LENGTH = FIN_LENGTH + 2 * LEAD
HEATER = ((107.0, 157.0), (25.0, 75.0))
NVIDIA_PRESSURE_INH2O = {25: 1.5, 30: 2.02, 35: 3.12, 40: 4.99, 45: 10.49}


def mesh(heightmap, gap, refinement):
    xs = [0.0, LEAD, HEATER[0][0], HEATER[0][1], LEAD + FIN_LENGTH, LENGTH]
    nx = np.array([4, 16, 16, 16, 4]) * refinement
    if heightmap is None:
        # Fifty explicit 2 mm-pitch parallel fins. Half open channels at both side walls.
        centres = np.arange(1.0, WIDTH, 2.0)
        edges = np.concatenate(([0.0], np.column_stack((centres - (2-gap)/2,
                                                       centres + (2-gap)/2)).ravel(), [WIDTH]))
        ys = sorted(set(edges.tolist()) | set(HEATER[1]))
        ny = [max(1, int(np.ceil((b-a)/0.51))) * refinement for a,b in zip(ys,ys[1:])]
    else:
        ys = [0.0, *HEATER[1], WIDTH]
        ny = [len(heightmap)//4 * refinement, len(heightmap)//2 * refinement, len(heightmap)//4 * refinement]
        # Align every fin column with its decoded pixel boundaries.
        xs = [0.0, *sorted(set(np.linspace(LEAD, LEAD+FIN_LENGTH, heightmap.shape[1]+1)) | set(HEATER[0])), LENGTH]
        nx = [int(np.ceil((b-a)/5.0)) * refinement for a,b in zip(xs,xs[1:])]
    zs = [0.0, SPREADER, SPREADER+FIN_LIMIT, SPREADER+AIR_HEIGHT]
    nz = np.array([2, 12, 1]) * refinement

    def vertex(i,j,k):
        return i + len(xs) * (j + len(ys)*k)

    points = [f"({x:.12g} {y:.12g} {z:.12g})" for z in zs for y in ys for x in xs]
    patches = {name: [] for name in ("inlet", "outlet", "heatedBase", "unheatedBase", "outerWalls")}
    blocks = []
    for k, nzk in enumerate(nz):
        for j, nyj in enumerate(ny):
            for i, nxi in enumerate(nx):
                v = [vertex(i+a,j+b,k+c) for a,b,c in
                     ((0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1))]
                blocks.append(f"hex ({' '.join(map(str,v))}) ({nxi} {nyj} {nzk}) simpleGrading (1 1 1)")

                def face(name, order):
                    patches[name].append("("+" ".join(str(v[index]) for index in order)+")")

                if i == 0:
                    face("inlet" if k else "outerWalls", (0,4,7,3))
                if i == len(nx)-1:
                    face("outlet" if k else "outerWalls", (1,2,6,5))
                if j == 0:
                    face("outerWalls", (0,1,5,4))
                if j == len(ny)-1:
                    face("outerWalls", (3,7,6,2))
                if k == 0:
                    heated = HEATER[0][0] <= xs[i] < HEATER[0][1] and HEATER[1][0] <= ys[j] < HEATER[1][1]
                    face("heatedBase" if heated else "unheatedBase", (0,3,2,1))
                if k == len(nz)-1:
                    face("outerWalls", (4,5,6,7))
    boundary = []
    for name, faces in patches.items():
        kind = "patch" if name in ("inlet","outlet") else "wall"
        boundary.append(f"{name} {{ type {kind}; faces (\n" + "\n".join(faces) + "\n); }")
    return (header("blockMeshDict") + "convertToMeters 0.001;\nvertices (\n" +
            "\n".join(points) + "\n);\nblocks (\n" + "\n".join(blocks) +
            "\n);\nboundary (\n" + "\n".join(boundary) + "\n);\n",
            int(sum(nx)*sum(ny)*sum(nz)), float(FIN_LIMIT/nz[1]))


def prepare_fields(case, meta, inlet_c, k_xy):
    configure_gpu(case, meta, inlet_c, BOARD_POWER_W, heater_bounds=HEATER)
    temp = inlet_c + 273.15
    solid_coupling = ("type compressible::turbulentTemperatureCoupledBaffleMixed;\n"
                      f"Tnbr T;\nkappaMethod solidThermo;\nvalue uniform {temp:.2f};")
    directional_kappa = "kappaMethod directionalSolidThermo;\nalphaAni aniAlpha;"
    spreader_coupling = solid_coupling.replace("kappaMethod solidThermo;", directional_kappa)
    flux = meta["model"]["boundary_conditions"]["bottom_heat_flux_W_m2"]
    write_text(case, "0/solid/T", field("T", "0 0 0 1 0 0 0", f"{temp:.2f}", {
        "heatedBase": (f"type externalWallHeatFluxTemperature;\nmode flux;\nq uniform {flux:g};"
                       f"\n{directional_kappa}\nvalue uniform {temp:.2f};"),
        "unheatedBase": "type zeroGradient;", "outerWalls": "type zeroGradient;",
        "solid_to_fluid": spreader_coupling, "solid_to_fins": spreader_coupling,
    }))
    write_text(case, "0/fins/T", field("T", "0 0 0 1 0 0 0", f"{temp:.2f}", {
        "fins_to_fluid": solid_coupling, "fins_to_solid": solid_coupling, "outerWalls": "type zeroGradient;",
    }))
    write_text(case, "0/fins/p", field("p", "1 -1 -2 0 0 0 0", "101325", {
        "fins_to_solid": "type zeroGradient;", "fins_to_fluid": "type zeroGradient;",
        "outerWalls": "type zeroGradient;",
    }))
    filename = "0/solid/p"
    text = (case/filename).read_text().replace("    solid_to_fluid\n",
        "    solid_to_fins { type zeroGradient; }\n    solid_to_fluid\n")
    write_text(case, filename, text)
    for path in (case/"0/fluid").iterdir():
        text = path.read_text()
        patch = re.search(r"    fluid_to_solid\s*\{[^}]+\}", text)
        if patch is None:
            raise ValueError(f"Missing fluid-to-solid boundary in {path}")
        write_text(case, str(path.relative_to(case)), text[:patch.end()] + "\n" +
                   patch[0].replace("fluid_to_solid","fluid_to_fins") + text[patch.end():])
    for directory, names in (("constant",("thermophysicalProperties","radiationProperties")),
                             ("system",("fvSolution","fvSchemes"))):
        for name in names:
            write_text(case, f"{directory}/fins/{name}", (case/f"{directory}/solid/{name}").read_text())
    thermo = case/"constant/solid/thermophysicalProperties"
    # An equivalent in-plane heat spreader. Fin conductivity remains aluminium.
    text = thermo.read_text().replace("transport constIso;", "transport constAnIso;").replace(
        "kappa 205;", f"kappa ({k_xy:g} {k_xy:g} 205);")
    if "kappa (" not in text:
        raise ValueError("Spreader conductivity was not written")
    write_text(case, str(thermo.relative_to(case)), text +
               "\ncoordinateSystem { type cartesian; origin (0 0 0); "
               "rotation { type axes; e1 (1 0 0); e2 (0 1 0); } }\n")
    write_text(case, "constant/regionProperties", header("regionProperties") +
               "regions (fluid (fluid) solid (solid fins));\n")
    sys = case/"system/fluid/fvSolution"
    write_text(case, str(sys.relative_to(case)), sys.read_text().replace("maxIter 100;", "maxIter 1000;"))
    sys = case/"system/controlDict"
    write_text(case, str(sys.relative_to(case)), sys.read_text().replace("purgeWrite 0;", "purgeWrite 2;"))


def assign(case, total, heightmap, gap, dz):
    xyz = foam_field(case/"0/C", total)*1000
    x,y,z = xyz.T
    xmask = (x >= LEAD) & (x < LEAD+FIN_LENGTH)
    base = z < SPREADER
    if heightmap is None:
        fins = xmask & ~base & (z < SPREADER+FIN_LIMIT) & (abs(y%2.0-1.0) < (2-gap)/2)
    else:
        rows, cols = heightmap.shape
        ix = np.floor((x[xmask]-LEAD)/FIN_LENGTH*cols).astype(int)
        iy = np.floor(y[xmask]/WIDTH*rows).astype(int)
        heights = np.floor(heightmap[iy,ix]*FIN_LIMIT/dz+0.5)*dz
        fins = np.zeros(total, dtype=bool)
        fins[xmask] = ~base[xmask] & (z[xmask] < SPREADER+heights-1e-8)
    counts = {}
    zones = []
    for name, mask in (("solid",base),("fins",fins),("fluid",~(base|fins))):
        ids = np.flatnonzero(mask)
        counts[name] = len(ids)
        zones.append(f"{name} {{ type cellZone; cellLabels List<label> {len(ids)}\n(\n" +
                     "\n".join(map(str,ids)) + "\n); }")
    write_text(case, "constant/polyMesh/cellZones", header("cellZones","regIOobject","constant/polyMesh")+
               "3\n(\n"+"\n".join(zones)+"\n)\n")
    return {**counts,"total":total}


def setup(case, args, foam):
    heightmap = None
    source = {"kind":"explicit parallel channel model", "gap_mm":args.gap, "fin_count":50}
    if args.vae:
        heightmap = np.load(args.vae, allow_pickle=False) / 10.0
        if (heightmap.shape != (32,32) or not np.isfinite(heightmap).all() or
                heightmap.min() < 0 or heightmap.max() > 1 or not heightmap.any()):
            raise ValueError("Use a 32×32 VAE heightmap in mm, with heights in [0, 10]")
        source = {"kind":"VAE", "path":str(args.vae.resolve()),
                  "sha256":hashlib.sha256(args.vae.read_bytes()).hexdigest()}
    meta = generate(case,1,args.iterations,False,localized_heater=True)
    meta["generator"] = "edo.server_cooler_cfd.v1"
    dictionary, total, dz = mesh(heightmap, args.gap, args.refinement)
    write_text(case,"system/blockMeshDict",dictionary)
    meta["geometry_mm"] = {"domain_min":[0,0,0],"domain_max":[LENGTH,WIDTH,SPREADER+AIR_HEIGHT],
                           "base_min":[0,0,0],"base_max":[LENGTH,WIDTH,SPREADER],
                           "fin_footprint_mm":[FIN_LENGTH,WIDTH],"fin_height_limit_mm":FIN_LIMIT}
    meta["geometry_source"] = source
    meta["model"]["description"] = "Fins on a directional heat spreader in a fully ducted GPU-size envelope"
    prepare_fields(case,meta,args.inlet_c,args.spreader_k_xy)
    meta["verification_scope"] = ("One three-region Cartesian CHT mesh with explicit fins and an anisotropic "
                                  "spreader; assumed geometry, first-order upwind.")
    meta["spreader_conductivity_W_mK"] = [args.spreader_k_xy,args.spreader_k_xy,205]
    foam("blockMesh","blockMesh.log")
    foam("postProcess","centres.log","-func","writeCellCentres","-time","0")
    counts = assign(case,total,heightmap,args.gap,dz)
    meta["mesh"] = {"expected_cells":counts,"cell_edge_mm":dz,"fin_vertical_cell_mm":dz,
                    "planar_refinement":args.refinement}
    save(case/"metadata.json",meta)
    foam("splitMeshRegions","splitMeshRegions.log","-cellZonesOnly","-overwrite")
    for region in ("fluid","solid","fins"):
        log = f"checkMesh_{region}.log"
        foam("checkMesh",log,"-region",region)
        check_mesh(case/"logs"/log,counts[region])
    return meta


def restart(case, args):
    prior = ROOT/"runs"/args.restart_from
    meta = json.loads((prior/"metadata.json").read_text(encoding="utf-8"))
    last = meta["solver_controls"]["maximum_iterations"]
    if (not (prior/"completed.json").is_file() or args.iterations-last < 300
            or not (prior/str(last)/"fluid"/"T").is_file()):
        raise ValueError("Restart requires a completed run and at least 300 additional iterations")
    for name in ("0","constant","system",str(last)):
        shutil.copytree(prior/name,case/name)
    (case/"logs").mkdir()
    for region in ("fluid","solid","fins"):
        name = f"checkMesh_{region}.log"
        shutil.copy2(prior/"logs"/name,case/"logs"/name)
    control = case/"system/controlDict"
    text = control.read_text().replace("startFrom startTime;", "startFrom latestTime;")
    write_text(case,"system/controlDict",re.sub(r"endTime\s+\d+;",f"endTime {args.iterations};",text))
    meta.update(case_path=str(case),restart_from=str(prior),restart_at_iteration=last)
    meta["solver_controls"]["maximum_iterations"] = args.iterations
    save(case/"metadata.json",meta)
    return meta


def run(args):
    case, out = ROOT/"runs"/args.name, ROOT/"outputs"/args.name
    if out.exists():
        raise FileExistsError(out)
    case.mkdir()

    def foam(tool, log, *options):
        if openfoam.run(tool, options, case, case/"logs"/log, timeout=3600):
            raise RuntimeError(f"OpenFOAM failed: {case/'logs'/log}")

    meta = restart(case,args) if args.restart_from else setup(case,args,foam)
    counts = meta["mesh"]["expected_cells"]
    source = meta["geometry_source"]
    inlet_c = round(meta["model"]["boundary_conditions"]["inlet_temperature_K"]-273.15)
    foam("chtMultiRegionSimpleFoam","solver.log")
    exe = [sys.executable,str(ROOT/"scripts"/"summarize_basic_case.py"),"--case",str(case),
           "--output",str(out),"--require-pressure-target","--no-plots"]
    with (case/"logs"/"summary.log").open("x",encoding="utf-8") as stream:
        process = subprocess.run(exe, stdout=stream, stderr=subprocess.STDOUT, timeout=360)
    if not (out/"summary.json").exists():
        raise RuntimeError(f"Postprocessing failed: {case/'logs'/'summary.log'}")
    summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
    fin_T = foam_field(case/str(args.iterations)/"fins"/"T", counts["fins"])
    convergence = np.loadtxt(out/"convergence.csv", delimiter=",", skiprows=1, ndmin=2)
    tail = convergence[convergence[:,0] >= args.iterations-200]
    expected_pa = NVIDIA_PRESSURE_INH2O[inlet_c]*249.08891
    evaluation = {
        "geometry_source":source, "inlet_C":inlet_c,"inlet_CFM":CFM_BY_INLET_C[inlet_c],
        "vendor_nominal_dp_Pa":expected_pa,"dp_Pa":summary["pressure_drop_Pa"],
        "relative_dp_error":summary["pressure_drop_Pa"]/expected_pa-1,
        "heater_max_C":summary["heating_metrics"]["heater_max_C"],
        "heater_peak_span_last_200_K":float(np.ptp(tail[:,-1])),
        "dp_span_last_200_Pa":float(np.ptp(tail[:,3])),
        "relative_advective_energy_difference":summary["relative_advective_energy_difference"],
        "fin_max_C":float(fin_T.max()-273.15),"fin_min_C":float(fin_T.min()-273.15),
        "numerical_status":summary["status"], "failed_checks":[k for k,v in summary["checks"].items() if not v],
        "fin_field_finite":bool(np.isfinite(fin_T).all()),"cells":counts,
    }
    save(out/"comparison_point.json",evaluation)
    print(json.dumps(evaluation,indent=2))
    return process.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--inlet-c",type=int,choices=CFM_BY_INLET_C,default=25)
    parser.add_argument("--gap",type=float,default=1.3,help="Parallel channel width in mm")
    parser.add_argument("--vae",type=Path,help="32×32 physical VAE heightmap in mm")
    parser.add_argument("--restart-from",help="Resume a completed run with the same inputs and a new name")
    parser.add_argument("--spreader-k-xy",type=float,default=1600)
    parser.add_argument("--iterations",type=int,default=600)
    parser.add_argument("--refinement",type=int,choices=[1,2],default=1)
    args = parser.parse_args()
    if (not re.fullmatch("[A-Za-z0-9_-]+",args.name) or not 0.5 <= args.gap <= 1.8 or
            not 205 <= args.spreader_k_xy <= 10000 or args.iterations < 300 or args.iterations%100):
        parser.error("Invalid run name, channel width, conductivity or iteration budget")
    if args.restart_from and (args.vae or not re.fullmatch("[A-Za-z0-9_-]+",args.restart_from)):
        parser.error("Specify a simple run name and keep the original geometry when restarting")
    raise SystemExit(run(args))
