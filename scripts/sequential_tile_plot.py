"""Plot the successive geometry decisions and measured upstream velocity planes."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from matplotlib.patches import Rectangle
import numpy as np


def render(out: Path) -> Path:
    out = Path(out)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    seed = np.load(out / "seed_height_mm.npy")
    final = np.load(out / "final_height_mm.npy")
    tiles = [np.load(out / f"stage{i}_selected.npy") for i in (1, 2)]
    with np.load(out / "stage1_condition.npz") as source:
        first = dict(source)
    with np.load(out / "stage2_condition.npz") as source:
        second = dict(source)
    conditions = (first, second)
    ny, nx = final.shape
    prefix = nx - sum(a.shape[1] for a in tiles)
    maps = [seed[:, :prefix]]
    for tile in tiles:
        if not np.array_equal(tile[:, 0], maps[-1][:, -1]):
            raise ValueError("A reported selected tile has an unmatched seam")
        maps.append(np.concatenate([maps[-1], tile], axis=1))
    if not np.array_equal(maps[-1], final):
        raise ValueError("Selected tiles do not reconstruct the final heightmap")
    if len(summary["stages"]) != 2:
        raise ValueError("This plot expects two recorded decisions")

    navy = "#173046"; gray = "#536474"; orange = "#b9460b"
    height_cmap = LinearSegmentedColormap.from_list(
        "tile_height", ["#ffffff", "#c7e3e6", "#78bac0", "#267e88", "#133f54"])
    u = [np.where(f["areas_mm2"] > 0, f["velocity"][:, :, 0], np.nan) for f in conditions]
    umin = min(float(np.nanmin(v)) for v in u)
    umax = max(float(np.nanmax(v)) for v in u)
    if umin < -0.01:
        velocity_norm = TwoSlopeNorm(vmin=umin, vcenter=0, vmax=max(umax, .01))
        velocity_cmap = plt.get_cmap("RdBu_r").copy()
    else:
        velocity_norm = Normalize(vmin=min(0., umin), vmax=max(.01, umax))
        velocity_cmap = plt.get_cmap("viridis").copy()
    velocity_cmap.set_bad("#b2b8bf")

    with plt.rc_context({"font.family": ["Malgun Gothic", "DejaVu Sans"],
                         "font.size": 10, "axes.unicode_minus": False,
                         "axes.labelcolor": navy, "xtick.color": gray, "ytick.color": gray,
                         "axes.edgecolor": "#b6c3c8", "text.color": navy}):
        fig = plt.figure(figsize=(11.9, 8.35))
        grid = fig.add_gridspec(2, 4, left=.071, right=.925, top=.815, bottom=.11,
                                hspace=.52, wspace=.34, width_ratios=[1, 1, 1, .055])
        fig.text(.07, .947, "높이맵 조각의 단계별 연결과 유입 유동", fontsize=22, weight="bold")
        fig.text(.071, .897, "위에서 본 형상  ·  공기는 오른쪽(+x)으로 흐름  ·  주황선에서 다음 선택에 사용할 속도장을 추출",
                 color=gray, fontsize=12)
        pitch = 20. / nx
        for i, (height, title) in enumerate(zip(maps, ["시작 형상", "첫 조각 연결 후", "둘째 조각 연결 후"])):
            ax = fig.add_subplot(grid[0, i])
            xmax = 10 + height.shape[1] * pitch
            ax.set_facecolor("#f1f3f5")
            picture = ax.imshow(height, origin="lower", interpolation="nearest", extent=(10, xmax, 0, 20),
                                vmin=0, vmax=max(1., np.max(final)), cmap=height_cmap, aspect="equal")
            if xmax < 30:
                ax.add_patch(Rectangle((xmax, 0), 30-xmax, 20, facecolor="#f1f3f5",
                                       edgecolor="#d2d9de", hatch="//", linewidth=0, zorder=0))
            for previous in maps[:i]:
                ax.axvline(10+previous.shape[1]*pitch, color="#577384", lw=1.15, ls=":")
            if i < 2:
                sampled = float(conditions[i].get("sample_x_mm", xmax-pitch/2))
                ax.axvline(sampled, color=orange, lw=1.9, ls="--")
            ax.set(xlim=(10, 30), ylim=(0, 20), xticks=[10, 15, 20, 25, 30],
                   yticks=[0, 5, 10, 15, 20], xlabel="x (mm)")
            if i == 0:
                ax.set_ylabel("y (mm)")
            ax.set_title(title, loc="left", fontsize=14, pad=8, weight="bold")
        cax = fig.add_subplot(grid[0, 3])
        fig.colorbar(picture, cax=cax, label="바닥 위 높이 (mm)")
        for i, (field, plane) in enumerate(zip(conditions, u)):
            ax = fig.add_subplot(grid[1, i])
            actual_x = float(field.get("sample_x_mm", 10+maps[i].shape[1]*pitch-pitch/2))
            flow_pic = ax.pcolormesh(field["y_edges_mm"], field["z_edges_mm"], np.ma.masked_invalid(plane),
                                     cmap=velocity_cmap, norm=velocity_norm, shading="flat")
            ax.set_aspect("equal")
            ax.set(xlabel="y (mm)", xticks=[0, 5, 10, 15, 20], yticks=[0, 5, 10, 15, 20])
            if i == 0:
                ax.set_ylabel("바닥 위 z (mm)")
            ax.set_title(f"{i+1}단계 유입 Ux · x={actual_x:g} mm",
                         loc="left", fontsize=12, pad=9, weight="bold")
        cax = fig.add_subplot(grid[1, 3])
        cb = fig.colorbar(flow_pic, cax=cax, label="계산된 Ux (m/s)")
        if isinstance(velocity_norm, TwoSlopeNorm):
            cb.set_ticks([umin, 0, umax/3, umax*2/3, umax], labels=[f"{v:.2f}" for v in (umin, 0, umax/3, umax*2/3, umax)])
        ax = fig.add_subplot(grid[1, 2])
        ax.axis("off")
        ax.set_title("전체 형상 CFD 결과", loc="left", fontsize=14, pad=9, weight="bold")
        labels = ["설계", "최고온도\n(°C)", "압력손실\n(Pa)"]
        rows = []
        for number, stage in enumerate(summary["stages"], 1):
            for key, name in [("baseline_result", "기준"), ("selected_result", "선택")]:
                values = stage[key]
                rows.append([f"{number}단계 {name}", f"{values['base_max_C']:.2f}",
                             f"{values['pressure_drop_Pa']:.3f}"])
        table = ax.table(cellText=rows, colLabels=labels, cellLoc="center", colLoc="center",
                         bbox=[0, .27, 1, .70], colWidths=[.41, .30, .29])
        table.auto_set_font_size(False); table.set_fontsize(9.6)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#dce6ec" if row == 0 else ("#edf6f5" if row % 2 == 0 else "#f3f5f6"))
            if row == 0 or row % 2 == 0:
                cell.get_text().set_weight("bold")
        ax.text(0, .19, "기준 형상은 직전 끝 열을 출구까지 연장", transform=ax.transAxes,
                fontsize=9, color=gray)
        ax.text(0, .09, "1단계 선택은 남은 4열도 같은 방식으로 완성", transform=ax.transAxes,
                fontsize=9, color=gray)
        fig.text(.071, .041, "단계는 설계 순서입니다. 각 속도장은 해당 단계의 정상상태 OpenFOAM 계산값입니다. 회색 속도 셀은 고체입니다.",
                 color=gray, fontsize=10)
        output = out / "sequential_tile_result.png"
        fig.savefig(output, dpi=160, facecolor="white")
        plt.close(fig)
    return output
