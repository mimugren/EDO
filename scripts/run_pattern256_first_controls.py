"""Run only the 64-column seed and 112-column straight control on the screen grid."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_pattern256 import OUT, SCREEN, append, extension, physical, save, seed_map
from sequential_tile_flow import read_inlet


def main():
    folder = OUT / "first_step"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = seed_map()
    straight = append(prefix, extension(prefix))
    assert prefix.shape == (256, 64) and straight.shape == (256, 112)
    heights = {"prefix_64": prefix, "straight_112": straight}
    records = {"source_id": 1003, "footprint_grid": SCREEN,
               "comparison": "Both solve the full duct. Unbuilt columns have zero added height."}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(physical, h, SCREEN): k for k, h in heights.items()}
        for job in as_completed(jobs):
            key = jobs[job]
            result = job.result()
            boundary = 10 + 20 * heights[key].shape[1] / 256
            plane = read_inlet(Path(result["case"]), boundary, ny=16)
            records[key] = {**result, "prefix_width": heights[key].shape[1],
                            "x_boundary_mm": boundary, "sample_x_mm": plane["sample_x_mm"],
                            "signed_volume_flow_m3_s": plane["signed_flow_m3_s"]}
            save(folder / "controls.json", records)
            print(f"{key}: {result['base_max_C']:.6f} C, {result['pressure_drop_Pa']:.6f} Pa", flush=True)


if __name__ == "__main__":
    main()
