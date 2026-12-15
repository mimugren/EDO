"""Verify and draw the four learned continuations of the held-out starting geometry."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

from audit_layout_options import measure
from report_layout_sequence import checked_cfd
from run_pattern256 import OUT, append, mesh_input, save, seed_map


ROOT = OUT / "learned_sequence"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_path():
    prefix = seed_map()
    stages = []
    maps = []
    trace = load(ROOT / "trace.json")
    if len(trace["stages"]) != 4:
        raise ValueError("Expected four committed choices")
    for width, step in zip((112, 160, 208, 256), trace["stages"], strict=True):
        stage = ROOT / f"stage{width}"
        decision = load(stage / "ranking.json")
        np.testing.assert_array_equal(prefix, np.load(stage / "prefix.npy"))
        candidates = np.load(stage / "candidates.npy", mmap_mode="r")
        i = int(decision["chosen_id"])
        assert step["chosen_id"] == i and 0 <= i < len(candidates)
        same_boundary = np.broadcast_to(prefix[:, -16:], (len(candidates), 256, 16))
        np.testing.assert_array_equal(candidates[:, :, :16], same_boundary)
        full = append(prefix, candidates[i])
        assert full.shape == (256,width) and int(decision["selected"]["rank"]) == 1
        np.testing.assert_array_equal(full, np.load(stage / "committed_height_mm.npy"))
        meta = load(stage / "inlet_provenance.json")
        with np.load(stage / "inlet.npz") as inlet:
            U, areas = inlet["velocity"], inlet["areas_mm2"]
            assert U.shape == (20,16,3) and np.isfinite(U[areas > 0]).all()
            assert np.isclose(float(inlet["x_boundary_mm"]), 10+20*prefix.shape[1]/256)
        stages.append(dict(width=width, candidate_count=len(candidates), candidate_id=i,
                           previous_width=prefix.shape[1], inlet=meta["source_kind"],
                           unchanged_overlap_pixels=4096, topology=measure(candidates[i])))
        maps.append(full)
        prefix = full
    np.testing.assert_array_equal(prefix, np.load(ROOT / "final_height_mm.npy"))
    result = None
    if (ROOT / "final_result.json").exists():
        result = checked_cfd(prefix, ROOT / "final_result.json")
        actual = np.load(Path(result["case"])/"meshed_height_mm.npy")
        np.testing.assert_array_equal(actual, mesh_input(prefix,64))
    return maps, stages, result


def draw(maps, stages, result):
    ink = "#172c36"
    muted = "#47606a"
    accent = "#b85221"
    colors = LinearSegmentedColormap.from_list("metal_height", ["#ffffff", "#c5e2df", "#589997", "#174449"])
    with plt.rc_context({"font.family":["Malgun Gothic","DejaVu Sans"], "axes.unicode_minus":False,
                         "text.color":ink, "axes.edgecolor":"#bac8c9", "xtick.color":muted, "ytick.color":muted}):
        fig = plt.figure(figsize=(10.3,6.6))
        fig.text(.065,.935,"공랭 방열판 순차 설계",weight="bold",fontsize=20)
        if result:
            line = (f"최종 CFD   바닥 최고온도 {result['base_max_C']:.2f} °C"
                    f"     압력손실 {result['pressure_drop_Pa']:.3f} Pa")
        else:
            line = "256 × 256 높이맵 완성"
        fig.text(.065,.865,line,fontsize=13,color=ink)
        grid = fig.add_gridspec(2,4,left=.07,right=.951,bottom=.14,top=.755,
                                width_ratios=[2.5,.90,.90,.09],wspace=.30,hspace=.53)
        hero = fig.add_subplot(grid[:,0])
        img = hero.imshow(maps[-1], origin="lower",extent=(0,20,0,20),interpolation="nearest",vmin=0,vmax=10,cmap=colors)
        hero.set_title("완성 형상",loc="left",weight="bold",pad=8,fontsize=14)
        hero.set(xticks=[0,5,10,15,20],yticks=[0,5,10,15,20],xlabel="유동 방향 x (mm)",ylabel="y (mm)")
        for n,(h,s) in enumerate(zip(maps,stages,strict=True)):
            ax=fig.add_subplot(grid[n//2,1+n%2]); end=20*s["width"]/256; start=20*s["previous_width"]/256
            if end<20:
                ax.add_patch(Rectangle((end,0),20-end,20,facecolor="#e8eeed",edgecolor="none"))
            ax.imshow(h,origin="lower",extent=(0,end,0,20),interpolation="nearest",vmin=0,vmax=10,cmap=colors)
            ax.set(xlim=(0,20),ylim=(0,20),xticks=[],yticks=[])
            ax.axvline(start,color=accent,lw=1,ls="--")
            ax.set_title(f"{n+1}단계 · {s['previous_width']} → {s['width']}열",loc="left",fontsize=10,pad=5)
        fig.colorbar(img,cax=fig.add_subplot(grid[:,3]),label="바닥 위 높이 (mm)")
        fig.text(.07,.045,"각 단계에서 점선 오른쪽에 48열을 추가했습니다. 회색 영역은 이후 단계에서 설계할 부분입니다.",fontsize=9,color=muted)
        path=ROOT/"sequence.png"
        fig.savefig(path,dpi=180,facecolor="white")
        plt.close(fig)
        return path


if __name__ == "__main__":
    geometry, steps, measured = check_path()
    save(ROOT/"sequence_summary.json",dict(stages=steps, final_native_shape=[256,256], final_CFD=measured))
    print(draw(geometry,steps,measured))
