"""Run transient CHT with periodic heater power and a fixed airflow solution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil

import numpy as np

import openfoam
from make_basic_case import write_text
from run_pipeline import save
from summarize_basic_case import history

ROOT = Path(__file__).resolve().parents[1]
PERIOD_S = 20
POWER_TIMES_S = [0, 9, 10, 19, 20]
POWER_LEVELS_W = [600, 600, 300, 300, 600]
SOLVER = "chtMultiRegionFoam"


def run(source, case, cycles, dt):
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    bc = metadata["model"]["boundary_conditions"]
    result = json.loads((source / "tile_result.json").read_text(encoding="utf-8"))
    if (bc.get("input_power_W") not in (450, 600) or "inlet_volumetric_flow_CFM" not in bc
            or not all(result["checks"].values())):
        raise ValueError("Use a numerically checked 450 W or 600 W GPU steady case as the initial condition")
    initial = source / str(result["iterations"])
    case.mkdir()
    for directory in ("constant", "system"):
        shutil.copytree(source / directory, case / directory)
    shutil.copytree(initial, case / "0")

    filename = "0/solid/T"
    original = (case / filename).read_text(encoding="utf-8")
    table = " ".join(f"({time} {power})" for time, power in zip(POWER_TIMES_S, POWER_LEVELS_W))
    power_table = f"Q {{ type table; values ({table}); outOfBounds repeat; }}"
    thermal, modes = re.subn(r"\bmode\s+flux;", "mode power;", original)
    thermal, fluxes = re.subn(r"(?m)^([ \t]*)q\s+[^;]+;", rf"\g<1>{power_table}", thermal)
    if (modes, fluxes) != (1, 1):
        raise ValueError("Expected exactly one constant heat-flux patch")
    write_text(case, filename, thermal)

    filename = "system/controlDict"
    control = (case / filename).read_text(encoding="utf-8")
    end = cycles * PERIOD_S
    control = re.sub(r"endTime\s+[^;]+;", f"endTime {end};", control)
    control = control.replace("chtMultiRegionSimpleFoam", SOLVER).replace("deltaT 1;", f"deltaT {dt:g};")
    control = control.replace("writeControl timeStep;\nwriteInterval 100;",
                              "writeControl runTime;\nwriteInterval 20;")
    control = re.sub(r"((?:execute|write)Interval) 10;", r"\g<1> 1;", control)
    write_text(case, filename, control)
    filename = "system/fvSolution"
    solution = (case / filename).read_text().replace("nOuterCorrectors 1;", "nOuterCorrectors 3;")
    write_text(case, filename, solution)
    for region in ("fluid", "solid"):
        filename = f"system/{region}/fvSchemes"
        schemes = (case / filename).read_text().replace("default steadyState;", "default Euler;")
        schemes = schemes.replace("bounded Gauss", "Gauss")
        write_text(case, filename, schemes)
        filename = f"system/{region}/fvSolution"
        solution = (case / filename).read_text()
        controls = "PIMPLE { nNonOrthogonalCorrectors 0;"
        if region == "fluid":
            controls += " frozenFlow true;"
        solution = solution[:solution.index("SIMPLE")] + controls + " }\n"
        insert = solution.index("\n}", solution.index("solvers"))
        if region == "fluid":
            final = '    hFinal { solver PBiCGStab; preconditioner DILU; tolerance 1e-10; relTol 0; }'
        else:
            final = "    hFinal { $h; relTol 0; }"
        write_text(case, filename, solution[:insert] + "\n" + final + solution[insert:])

    setup = {
        "source_case": str(source), "solver": SOLVER, "cycles": cycles, "dt_s": dt,
        "period_s": PERIOD_S, "power_times_s": POWER_TIMES_S, "power_levels_W": POWER_LEVELS_W,
        "inlet_temperature_K": bc["inlet_temperature_K"], "inlet_CFM": bc["inlet_volumetric_flow_CFM"],
        "steady_initial_power_W": bc["input_power_W"],
        "flow_model": "Fixed velocity and mass-flux fields from the steady solution",
        "power_profile_source": "Assumed trapezoidal workload; no measured GPU telemetry",
    }
    save(case / "cycle_setup.json", setup)
    log = case / "logs" / "solver.log"
    if openfoam.run(SOLVER, (), case, log, timeout=1800):
        raise RuntimeError(f"Transient solver failed: {log}")
    text = log.read_text(encoding="utf-8")
    if not re.search(r"^End\s*$", text, re.M) or re.search(r"Solving for (?:Ux|p_rgh|epsilon|k),", text):
        raise ValueError("Expected a completed energy-only transient run")

    time, temperature = history(case, "solid", "baseMaximum").T
    inlet = history(case, "fluid", "inletEnthalpyFlow")
    outlet = history(case, "fluid", "outletEnthalpyFlow")
    for port in (inlet, outlet):
        np.testing.assert_array_equal(time, port[:, 0])
    if len(time) != round(end / dt) or not np.isclose(time[-1], end):
        raise ValueError("The transient history is incomplete")
    power = np.interp(time % PERIOD_S, POWER_TIMES_S, POWER_LEVELS_W)
    enthalpy = inlet[:, 1] + outlet[:, 1]
    np.testing.assert_allclose(np.diff(time), dt, rtol=1e-6, atol=1e-10)
    if not np.isfinite([temperature, enthalpy]).all():
        raise ValueError("Nonfinite transient temperatures or heat flow")
    out = ROOT / "outputs" / case.name
    out.mkdir()
    np.savetxt(out / "cycle_history.csv", np.column_stack((time, power, temperature - 273.15, enthalpy)),
               delimiter=",", header="time_s,heat_input_W,heater_max_C,net_advective_enthalpy_W", comments="")
    steps = round(PERIOD_S / dt)
    last = temperature[-steps:]
    previous = temperature[-2*steps:-steps]
    drift = float(np.max(np.abs(last - previous)))
    heat_difference = float(abs(np.sum(power[-steps:] - enthalpy[-steps:])) / np.sum(power[-steps:]))
    summary = {
        **setup, "last_cycle_max_C": float(last.max() - 273.15),
        "last_cycle_min_C": float(last.min() - 273.15), "last_cycle_swing_K": float(np.ptp(last)),
        "last_two_cycles_max_pointwise_difference_K": drift,
        "last_cycle_advective_heat_difference_fraction": heat_difference,
        "periodic_criteria_met": drift < 0.5 and heat_difference < 0.02,
        "scope": "Idealized duct thermal response; validity requires a calibrated hardware model",
    }
    save(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steady_run")
    parser.add_argument("name")
    parser.add_argument("--cycles", type=int, default=25)
    parser.add_argument("--dt", type=float, default=0.2)
    args = parser.parse_args()
    if (args.cycles < 2 or not 0 < args.dt <= 0.25
            or not np.isclose(1 / args.dt, round(1 / args.dt))):
        parser.error("Use at least two cycles and a step no larger than 0.25 s that divides one second")
    for name in (args.steady_run, args.name):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            parser.error("Use simple run names")
    if (ROOT / "outputs" / args.name).exists():
        parser.error("Choose a new output name")
    run(ROOT / "runs" / args.steady_run, ROOT / "runs" / args.name, args.cycles, args.dt)
