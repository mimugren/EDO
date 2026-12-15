"""Render native overlapping patterns and actual measured OpenFOAM objectives."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


INK = "#203345"
MUTED = "#506375"
SHARED = "#148188"
NEW = "#da7429"
EDGE = "#cad5da"


def render_gallery(out: Path) -> Path:
    """Show every sampled native pattern, including those not queried by BO."""
    out = Path(out)
    seed = np.load(out/"pattern1.npy", allow_pickle=False)
    tiles = np.load(out/"candidates.npy", allow_pickle=False)[1:]
    if tiles.shape != (24,256,64) or not np.all(tiles[:,:,:16] == seed[None,:,-16:]):
        raise ValueError("Expected 24 patterns with identical 16-column overlap")
    cm = LinearSegmentedColormap.from_list("all_heights", ["white","#a8ced0","#438c95","#14394c"])
    with plt.rc_context({"font.family":["Malgun Gothic","DejaVu Sans"],"text.color":INK,
                         "axes.edgecolor":EDGE,"font.size":10}):
        fig, axes = plt.subplots(2,12,figsize=(12,7.3))
        fig.subplots_adjust(left=.045,right=.96,bottom=.11,top=.83,wspace=.33,hspace=.21)
        fig.text(.045,.945,"같은 16열에서 생성한 두 번째 패턴 후보 24개",weight="bold",fontsize=20)
        fig.text(.046,.892,"각 패턴은 64 × 256픽셀입니다. 위쪽 청록색 선은 고정한 16열, 주황색 선은 새로 생성한 48열입니다.",color=MUTED)
        for i,(ax,tile) in enumerate(zip(axes.flat,tiles),1):
            img = ax.imshow(tile,origin="lower",interpolation="nearest",vmin=0,vmax=10,cmap=cm,
                            extent=(0,64,0,256),aspect="equal")
            ax.plot([0,16],[256,256],lw=3,color=SHARED,solid_capstyle="butt",clip_on=False)
            ax.plot([16,64],[256,256],lw=3,color=NEW,solid_capstyle="butt",clip_on=False)
            ax.axvline(16,linewidth=.55,color=SHARED,alpha=.8)
            ax.set(xlim=(0,64),ylim=(0,256),xticks=[],yticks=[])
            ax.set_title(f"#{i}",fontsize=10,weight="bold",pad=5)
        cax=fig.add_axes([.38,.064,.25,.011])
        cbar=fig.colorbar(img,cax=cax,orientation="horizontal",ticks=[0,5,10])
        cbar.ax.tick_params(labelsize=8)
        fig.text(.255,.063,"바닥 위 높이 (mm)",color=MUTED)
        path=out/"pattern2_candidates.png"
        fig.savefig(path,dpi=155,facecolor="white")
        plt.close(fig)
        return path

def observation_map(records):
    result = {}
    for key, item in records.items():
        t, p = float(item["base_max_C"]), float(item["pressure_drop_Pa"])
        if not (np.isfinite(t) and np.isfinite(p)):
            raise ValueError("Expected finite measured objectives")
        result[int(key)] = (t, p)
    return result


def label_points(ax, points):
    """Place labels in display space, including multiple IDs at one exact score."""
    groups = {}
    for key, xy in sorted(points.items()):
        groups.setdefault(xy, []).append(key)
    xy_px = ax.transData.transform(list(groups))
    box = ax.get_window_extent().extents
    label_boxes = []
    scale = ax.figure.dpi / 72
    for (xy, ids), (cx, cy) in zip(groups.items(), xy_px):
        label = ", ".join(f"#{key}" for key in ids)
        w, h = (4.8 * len(label)+3)*scale, 10*scale
        options = []
        for radius in (10, 18, 28, 40, 54):
            for angle in (45, 135, -45, -135, 90, -90, 0, 180):
                theta = np.deg2rad(angle)
                dx, dy = radius*np.cos(theta), radius*np.sin(theta)
                x, y = cx + dx*scale, cy + dy*scale
                rect = np.array([x-w/2, y-h/2, x+w/2, y+h/2])
                outside = int(np.any(rect[:2]<box[:2]+1) or np.any(rect[2:]>box[2:]-1))
                collisions = sum(rect[0]<prev[2] and rect[2]>prev[0] and
                                 rect[1]<prev[3] and rect[3]>prev[1] for prev in label_boxes)
                covered = np.sum((xy_px[:,0]>rect[0]-2) & (xy_px[:,0]<rect[2]+2) &
                                 (xy_px[:,1]>rect[1]-2) & (xy_px[:,1]<rect[3]+2))
                options.append((outside*1000 + collisions*300 + int(covered)*100 + radius,
                                dx, dy, rect))
        _, dx, dy, rect = min(options, key=lambda item:item[0])
        label_boxes.append(rect)
        arrow = dict(arrowstyle="-", color="#81939d", lw=.65, shrinkA=1, shrinkB=4) if np.hypot(dx,dy)>12 else None
        ax.annotate(label, xy, xytext=(dx,dy), textcoords="offset points", ha="center", va="center",
                    fontsize=8.5, color=INK, arrowprops=arrow, zorder=6)


def scatter(ax, scores, pareto, title):
    ax.set_title(title, loc="left", fontsize=12.5, weight="bold", pad=9)
    ax.set_xlabel("바닥 최고온도 (°C)")
    ax.set_ylabel("압력손실 (Pa)")
    ax.grid(color="#e2e8eb", lw=.7)
    ax.set_axisbelow(True)
    for key, (t, p) in sorted(scores.items()):
        marker = "D" if key == 0 else "o"
        ax.scatter(t,p,marker=marker,s=40 if key else 47,color=INK,edgecolors="white",linewidth=.65,zorder=4)
        if key in pareto:
            ax.scatter(t,p,marker=marker,s=123 if key else 140,facecolors="none",
                       edgecolors=SHARED,linewidth=1.5,zorder=3)
    ax.margins(x=.15, y=.21)
    ax.ticklabel_format(style="plain", useOffset=False)


def render(out: Path) -> Path:
    out = Path(out)
    seed = np.load(out/"pattern1.npy", allow_pickle=False)
    candidates = np.load(out/"candidates.npy", allow_pickle=False)
    info = json.loads((out/"decision.json").read_text(encoding="utf-8"))
    if seed.shape!=(256,64) or candidates.ndim!=3 or candidates.shape[1:]!=(256,64):
        raise ValueError("Expected [256,64] starter and [N,256,64] next patterns")
    if not (np.isfinite(seed).all() and np.isfinite(candidates).all() and min(seed.min(),candidates.min())>=0):
        raise ValueError("Expected finite nonnegative physical heights in mm")
    if not np.all(candidates[:,:,:16]==seed[None,:,-16:]):
        raise ValueError("A candidate's left 16 columns differ from the starter's right 16 columns")
    screen = observation_map(info["observations"])
    fine = observation_map(info.get("fine_observations", {}))
    pareto = {int(x) for x in info["pareto_ids"]}
    fine_pareto = {int(x) for x in info.get("fine_pareto_ids", [])}
    if not screen or not pareto.issubset(screen) or not fine_pareto.issubset(fine):
        raise ValueError("Pareto IDs must refer to available CFD measurements")
    if not set(screen).union(fine).issubset(range(len(candidates))):
        raise ValueError("CFD candidate ID is absent from the candidate array")
    # Include baseline, fine-screened examples, and if space permits other measured geometries.
    display_ids = list(dict.fromkeys([0, *sorted(fine_pareto), *sorted(fine), *sorted(pareto),
                                      *(int(x) for x in info["queried_ids"]), *sorted(screen)]))[:4]
    cm = LinearSegmentedColormap.from_list("pattern_height",["#ffffff","#cee7e7","#80bec1","#347d86","#16394c"])
    physical_scale = Normalize(vmin=0, vmax=10)
    with plt.rc_context({"font.family":["Malgun Gothic","DejaVu Sans"], "font.size":10,
                         "axes.unicode_minus":False,"text.color":INK,"axes.labelcolor":INK,
                         "xtick.color":MUTED,"ytick.color":MUTED,"axes.edgecolor":EDGE}):
        fig = plt.figure(figsize=(11.4,8.3))
        fig.text(.073,.945,"첫 패턴 뒤에 연결한 후보와 실제 CFD 결과",fontsize=20.5,weight="bold")
        fig.text(.073,.9,"위에서 본 높이맵  ·  청록 테두리는 공유하는 마지막 16열, 주황 띠는 새 48열  ·  x=0은 설계 영역의 시작점",
                 fontsize=11.2,color=MUTED)
        frame = fig.add_gridspec(2,1, left=.08,right=.94,bottom=.13,top=.82,
                                 height_ratios=[1.22,1],hspace=.53)
        top = frame[0].subgridspec(1, len(display_ids)+2, width_ratios=[.70,*([1]*len(display_ids)),.09],wspace=.31)
        patterns = [seed]+[np.concatenate([seed,candidates[i,:,16:]],axis=1) for i in display_ids]
        pitch = 20/256
        for col,field in enumerate(patterns):
            ax = fig.add_subplot(top[col])
            right = field.shape[1]*pitch
            pic = ax.imshow(field,origin="lower",interpolation="nearest",extent=(0,right,0,20),
                            cmap=cm,norm=physical_scale,aspect="equal")
            ax.add_patch(Rectangle((48*pitch,0),16*pitch,20,facecolor="none",edgecolor=SHARED,lw=1.7,zorder=4))
            ax.plot([48*pitch,64*pitch],[20,20],color=SHARED,lw=4.2,clip_on=False,solid_capstyle="butt")
            if col:
                ax.plot([64*pitch,right],[20,20],color=NEW,lw=4.2,clip_on=False,solid_capstyle="butt")
            ax.set_xlim(0,right)
            ax.set_ylim(0,20)
            ax.set_xticks([0,5] if col==0 else [0,5,right])
            ax.set_xticklabels(["0","5"] if col==0 else ["0","5","8.75"])
            ax.set_yticks([0,5,10,15,20])
            if col==0:
                ax.set_title("선행 패턴",fontsize=11.5,pad=8,weight="bold")
                ax.set_ylabel("y (mm)")
            else:
                candidate = display_ids[col-1]
                ax.set_title("#0 직선 연장" if candidate==0 else f"연결 후보 #{candidate}",fontsize=11.5,pad=8,weight="bold")
                ax.tick_params(labelleft=False)
            ax.tick_params(axis="both", labelsize=8.5)
            ax.set_xlabel("x (mm)",fontsize=9,labelpad=2)
        cax=fig.add_subplot(top[-1])
        cbar=fig.colorbar(pic,cax=cax)
        cbar.set_label("바닥 위 높이 (mm)",fontsize=9)
        bottom=frame[1].subgridspec(1,2 if fine else 1,wspace=.32)
        panels=[]
        left=fig.add_subplot(bottom[0])
        scatter(left,screen,pareto,f"32 × 32 격자에서 계산한 후보 {len(screen)}개")
        panels.append((left,screen))
        if fine:
            right_ax=fig.add_subplot(bottom[1])
            scatter(right_ax,fine,fine_pareto,f"64 × 64 격자에서 다시 계산한 후보 {len(fine)}개")
            panels.append((right_ax,fine))
        legend=[Line2D([],[],ls="none",marker="D",markersize=5,color=INK,label="직선 연장 기준"),
                Line2D([],[],ls="none",marker="o",markersize=8,markerfacecolor="none",markeredgewidth=1.4,
                       markeredgecolor=SHARED,label="해당 격자에서 계산한 후보 중 비지배해")]
        fig.legend(handles=legend,loc="lower right",bbox_to_anchor=(.945,.027),frameon=False,ncol=2,
                   fontsize=9,columnspacing=1.7)
        fig.text(.077,.045,"두 축 모두 낮을수록 유리합니다.",color=MUTED,fontsize=9.5)
        fig.canvas.draw()
        for axis,points in panels:
            label_points(axis,points)
        output=out/"first_pattern_choice.png"
        fig.savefig(output,dpi=175,facecolor="white")
        plt.close(fig)
        return output
