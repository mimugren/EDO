"""Boundary conditions for a fully ducted RTX PRO 6000 Server Edition study."""
from make_basic_case import field, header, write_text

SCALE = (5, 5, 2)
BOARD_POWER_W = 600
CFM_TO_M3_S = 0.0004719474432
# NVIDIA SP-12355-001_v02, Table 3-1. Ports represent fully ducted card flow.
CFM_BY_INLET_C = {25: 43, 30: 51, 35: 65, 40: 84, 45: 125}


def configure_gpu(case, meta, inlet_c, heat_w, *, heater_bounds=((75, 125), (25, 75))):
    cfm = CFM_BY_INLET_C[inlet_c]
    flow = cfm * CFM_TO_M3_S
    _, width_mm, top_mm = meta["geometry_mm"]["domain_max"]
    width = width_mm * 0.001
    air_height = (top_mm - meta["geometry_mm"]["base_max"][2]) * 0.001
    inlet_area = width * air_height
    heater_area = (heater_bounds[0][1]-heater_bounds[0][0]) * (heater_bounds[1][1]-heater_bounds[1][0]) * 1e-6
    speed = flow / inlet_area
    temp = inlet_c + 273.15
    flux = heat_w / heater_area
    for filename, old, new in (
        ("0/fluid/U", "(1 0 0)", f"({speed:.12g} 0 0)"),
        ("0/fluid/T", "298.15", f"{temp:.2f}"),
        ("0/solid/T", "298.15", f"{temp:.2f}"),
        ("0/solid/T", "q uniform 12000;", f"q uniform {flux:.12g};"),
    ):
        source = (case / filename).read_text()
        if old not in source:
            raise ValueError(f"Missing baseline value in {filename}: {old}")
        write_text(case, filename, source.replace(old, new))

    # RANS screening closure. Inlet intensity and length scale are assumptions.
    k = 1.5 * (0.05 * speed)**2
    epsilon = 0.09**0.75 * k**1.5 / 0.004
    for name, dims, value, wall in (
        ("k", "0 2 -2 0 0 0 0", k, "kqRWallFunction"),
        ("epsilon", "0 2 -3 0 0 0 0", epsilon, "epsilonWallFunction"),
        ("nut", "0 2 -1 0 0 0 0", 0, "nutkWallFunction"),
        ("alphat", "1 -1 -1 0 0 0 0", 0, "compressible::alphatWallFunction"),
    ):
        inlet = "fixedValue" if name in ("k", "epsilon") else "calculated"
        outlet = "zeroGradient" if name in ("k", "epsilon") else "calculated"
        wall_bc = f"type {wall};\nvalue uniform {value:.12g};"
        if name == "alphat":
            wall_bc += "\nPrt 0.85;"
        write_text(case, f"0/fluid/{name}", field(name, dims, f"{value:.12g}", {
            "inlet": f"type {inlet};\nvalue uniform {value:.12g};",
            "outlet": f"type {outlet};\nvalue uniform {value:.12g};",
            "outerWalls": wall_bc, "fluid_to_solid": wall_bc,
        }))
    write_text(case, "constant/fluid/turbulenceProperties", header("turbulenceProperties") +
               "simulationType RAS;\nRAS { RASModel kEpsilon; turbulence on; printCoeffs on; }\n")
    filename = "system/fluid/fvSchemes"
    schemes = (case / filename).read_text().replace(
        "    div(phi,U)", "    div(phi,k) bounded Gauss upwind;\n"
        "    div(phi,epsilon) bounded Gauss upwind;\n    div(phi,U)")
    write_text(case, filename, schemes + "\nwallDist { method meshWave; }\n")
    filename = "system/fluid/fvSolution"
    solution = (case / filename).read_text().replace("(U|h|e)", "(U|h|e|k|epsilon)").replace(
        'U 0.5; "(h|e)" 0.8;', 'U 0.5; "(k|epsilon)" 0.5; "(h|e)" 0.8;')
    write_text(case, filename, solution)

    meta["verification_scope"] = ("Steady RANS on one Cartesian grid in an idealized "
                                  "fully ducted GPU-size heat sink. Board power is applied "
                                  "to a single equivalent spreader patch.")
    model = meta["model"]
    model["flow"] = "steady compressible RANS kEpsilon with wall functions, g=0"
    model["boundary_conditions"].update(
        inlet_velocity_m_s=[speed, 0, 0], inlet_temperature_K=temp,
        inlet_area_m2=inlet_area, inlet_volumetric_flow_m3_s=flow,
        inlet_volumetric_flow_CFM=cfm, inlet_turbulence_intensity=0.05,
        inlet_turbulence_length_m=0.004,
        heater_xy_bounds_mm=heater_bounds, heated_area_m2=heater_area,
        base_area_m2=meta["geometry_mm"]["base_max"][0]*width_mm*1e-6,
        input_power_W=heat_w, bottom_heat_flux_W_m2=flux,
    )
    rho = 101325 / (8314.462618 / 28.96 * temp)
    model["inlet_estimates"] = {
        "density_kg_m3": rho,
        "duct_reynolds": rho * speed * (2 * inlet_area / (width + air_height)) / 1.84e-5,
        "bulk_temperature_rise_K": heat_w / (rho * flow * 1005),
    }
