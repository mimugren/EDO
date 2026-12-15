"""Inspect the material connectivity of native 256x64 layout candidates."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
from scipy.ndimage import label


SHARED = 16
PITCH = 20/256
NAMES = {"single_paths":"독립된 띠", "split":"고체 분기", "merge":"고체 합류", "detached":"독립 요소",
         "partial_end":"일부 종료", "mixed":"혼합"}


def _local_events(mask):
    # IDs count separately for each x column. Track overlap of consecutive
    # y-intervals, with horizontal neighbors sharing at least one row.
    starts = mask & ~np.vstack([np.zeros_like(mask[:1]),mask[:-1]])
    bands = np.cumsum(starts, axis=0)
    y,x = np.nonzero(mask[:, :-1] & mask[:, 1:])
    base = mask.shape[0]+1
    ids = np.unique((x*base + bands[y,x])*base + bands[y,x+1])
    splits = np.unique(ids//base,return_counts=True)[1]
    merges = np.unique((ids//(base*base))*base + ids%base,return_counts=True)[1]
    return int((splits>1).sum()),int((merges>1).sum())


def measure(tile, min_area=32, *, local=True):
    """Measure connected *solid* regions adjacent to the 16→48-column seam.

    Each contiguous positive-height interval along y is a boundary band.
    Inputs in the same 4-connected component can reach that component's exits.
    Component area and thresholds apply to newly generated pixels only.
    """
    a = np.asarray(tile)
    if a.shape != (256,64) or min_area < 1 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Expected finite, nonnegative [256,64] heights and positive area threshold")
    mask = a[:, SHARED-1:] > 0
    labels, n = label(mask)  # scipy default in 2D is 4-neighbor connectivity
    def boundary_ids(column):
        present = mask[:,column]
        first = present & ~np.r_[False,present[:-1]]
        return labels[first,column]
    entry_ids,exit_ids = boundary_ids(0),boundary_ids(-1)
    n_in = np.bincount(entry_ids,minlength=n+1)
    n_out = np.bincount(exit_ids,minlength=n+1)
    area = np.bincount(labels[:,1:].ravel(),minlength=n+1)
    area[0] = 0
    independent = (area>0) & (n_in==0)
    detached_areas = np.sort(area[independent])[::-1].tolist()
    links = [(np.flatnonzero(exit_ids==k)+1).tolist() for k in entry_ids]
    branches = int(((n_in>0)&(n_out>1)).sum())
    merges = int(((n_in>1)&(n_out>0)).sum())
    connected = int(sum(bool(o) for o in links))
    ended = len(entry_ids)-connected
    large = int(np.sum(independent & (area>=min_area)))
    classes=[]
    if branches: classes.append("split")
    if merges: classes.append("merge")
    if large: classes.append("detached")
    if ended: classes.append("all_end" if ended==len(entry_ids) else "partial_end")
    if not classes and np.any(n_out[independent]): classes.append("small_detached_exit")
    if not classes:
        classes.append("one_to_one" if len(entry_ids)>0 else "no_boundary_span")
    result={"n_entry":int(len(entry_ids)),"n_exit":int(len(exit_ids)),
            "connected_inputs":connected,"ended_inputs":ended,"split_components":branches,
            "merge_components":merges,"entry_to_exits":links,"independent_areas":detached_areas,
            "large_independent":large,"detached_max_area":int(max(detached_areas,default=0)),
            "independent_exit_bands":int(np.sum(n_out[independent])),
            "new_material_pixels":int(mask[:,1:].sum()),"pixel_classes":classes,
            "detached_components_by_min_area":{str(c):int(np.sum(independent & (area>=c))) for c in (1,16,32,64)}}
    if local:
        s,m=_local_events(mask)
        result.update(local_split_events=s, local_merge_events=m)
    return result


def representative(ids, measurements):
    # Select a central profile by connectivity counts, without using CFD or fit scores.
    metrics = np.array([[measurements[i][k] for k in
                         ("n_exit","ended_inputs","split_components","merge_components","large_independent")]
                        for i in ids],dtype=float)
    distance = np.abs((metrics-np.median(metrics,axis=0)) / np.maximum(1,np.ptp(metrics,axis=0))).sum(1)
    return ids[int(np.argmin(distance))]


def render(out, candidates, summary):
    reps = summary["representative_candidate_ids"]
    n = len(reps)
    cols = min(n,6)
    fig_w = max(7.5,1.78*cols+1.25)
    ink="#173145"; gray="#506475"; shared="#087f86"; fresh="#d8752c"
    cm=LinearSegmentedColormap.from_list("native_height",["white","#c7e2e4","#72b3bb","#307b85","#193f52"])
    with plt.rc_context({"font.family":["Malgun Gothic","DejaVu Sans"],"font.size":10,
                         "axes.unicode_minus":False,"text.color":ink,"axes.labelcolor":ink,
                         "xtick.color":gray,"ytick.color":gray,"axes.edgecolor":"#c3d1d6"}):
        fig = plt.figure(figsize=(fig_w,6.8))
        fig.text(.065,.944,"같은 16열에서 시작한 고체 배치 후보",weight="bold",fontsize=19)
        fig.text(.065,.890,"청록 띠는 공통 16열, 주황 띠는 새 48열입니다. 높이는 바닥 기준이며 x는 오른쪽으로 증가합니다.",
                 color=gray,fontsize=10)
        grid=fig.add_gridspec(1,cols+1,left=.075,right=.93,top=.755,bottom=.33,
                              width_ratios=[1]*cols+[.13],wspace=.42)
        for j,i in enumerate(reps[:cols]):
            row=summary["candidates"][i]
            ax=fig.add_subplot(grid[j])
            pic=ax.imshow(candidates[i],origin="lower",interpolation="nearest",extent=(0,64,0,256),
                          cmap=cm,norm=Normalize(0,10),aspect="equal")
            for x1,x2,color in ((0,16,shared),(16,64,fresh)):
                ax.plot([x1,x2],[256,256],color=color,lw=4,clip_on=False,solid_capstyle="butt")
            ax.axvline(16,color=shared,lw=1.2,ls="--")
            ax.set(xticks=[0,16,64],yticks=[0,64,128,192,256],xlabel="x (픽셀)")
            ax.tick_params(labelsize=8,pad=2)
            if j==0: ax.set_ylabel("y (픽셀)")
            else: ax.tick_params(labelleft=False)
            title=NAMES.get(row["search_family"],row["search_family"])
            ax.set_title(f"{title}  #{i}",fontsize=11,weight="bold",pad=11)
            center = (ax.get_position().x0+ax.get_position().x1)/2
            fig.text(center,.224,f"시작 띠 {row['n_entry']} → 끝 띠 {row['n_exit']}",size=10,ha="center",weight="bold")
            fig.text(center,.174,f"시작 띠 중 {row['connected_inputs']}개 끝에 도달",size=9.2,ha="center")
            fig.text(center,.13,f"독립 요소 {row['large_independent']}개",size=9.2,ha="center")
        cbar=fig.colorbar(pic,cax=fig.add_subplot(grid[-1]))
        cbar.set_label("높이 (mm)",size=9)
        fig.text(.065,.064,"띠의 수는 각 경계에서 높이가 0보다 큰 연속 구간 수입니다. 왼쪽 띠가 오른쪽에 닿는지는 고체 픽셀의 4방향 연결로 검사했습니다.",
                 fontsize=9,color=gray)
        fig.text(.065,.026,"독립 요소는 공통 경계와 떨어진 고체 중 새 영역의 면적이 32픽셀 이상인 부분입니다.",
                 fontsize=9,color=gray)
        dest=out/"layout_connectivity.png"
        fig.savefig(dest,dpi=175,facecolor="white")
        plt.close(fig)
    return dest


def audit(out):
    out=Path(out)
    tiles=np.load(out/"candidates.npy",allow_pickle=False)
    prefix=np.load(out/"prefix.npy",allow_pickle=False)
    groups=json.loads((out/"families.json").read_text(encoding="utf-8"))
    if tiles.ndim!=3 or tiles.shape[1:]!=(256,64) or prefix.ndim!=2 or prefix.shape[0]!=256 or prefix.shape[1]<16:
        raise ValueError("Invalid native input geometry dimensions")
    if len(groups)!=len(tiles) or not groups or not all(isinstance(s,str) for s in groups):
        raise ValueError("Search family list must align with candidate IDs")
    if not np.all(tiles[:,:,:16]==prefix[None,:,-16:]):
        raise ValueError("Native overlap mismatch")
    rows=[{"id":i,"search_family":g,**measure(t)} for i,(g,t) in enumerate(zip(groups,tiles))]
    grouped={g:[i for i,k in enumerate(groups) if k==g] for g in dict.fromkeys(groups)}
    reps=[representative(ids,rows) for ids in grouped.values()][:6]
    counts=Counter(c for row in rows for c in row["pixel_classes"])
    result={"n_candidates":len(tiles),"shared_pixels_per_candidate":4096,
            "free_pixels_per_candidate":12288,
            "conventions":"A positive height is solid; analyze the last shared column and the 48 new columns using 4-neighbor connectivity. Bands are numbered by increasing y. Split/merge at the boundaries counts traversing components touching 2+ exit/entry bands respectively. Local events count a vertical interval fanning out or joining between consecutive columns and can include transient pixel-scale events.",
            "area_limit":"32 free-area pixels = 0.1953125 mm² at 20/256 mm pitch; descriptive size filter, not a manufacturing or flow limit.",
            "n_by_search_label":{k:len(v) for k,v in grouped.items()},
            "n_by_independent_pixel_class":dict(counts),"representative_selection":"Within each search group choose the nearest candidate to median geometry counts, ties by source order; up to 6 groups.",
            "representative_candidate_ids":reps,"candidates":rows}
    (out/"layout_connectivity.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    render(out,tiles,result)
    return result


def render_decision(out):
    """Plot the refined-grid measurements and native geometry at the same decision."""
    from plot_first_pattern_choice import label_points, observation_map
    from run_pattern256 import append, extension, mesh_input
    from matplotlib.lines import Line2D

    out = Path(out)
    decision = json.loads((out/"evaluation/decision.json").read_text(encoding="utf-8"))
    raw = decision["fine_observations"]
    scores = observation_map(raw)
    control = int(decision["control_id"])
    grid_size = int(decision["refined_resolution"])
    ids = sorted(i for i in scores if i != control)
    if control not in scores or not ids or decision["status"] != "complete" or grid_size != 64:
        raise ValueError("Expected finished 64-grid observations for the control and at least one alternative")
    prefix = np.load(out/"prefix.npy",allow_pickle=False)
    options = np.load(out/"candidates.npy",allow_pickle=False)
    gate = prefix.shape[1]
    if gate!=decision["prefix_width"] or gate+48!=decision["assembled_width"]:
        raise ValueError("Inconsistent committed width in decision")
    assembled = {}
    for i in [control,*ids]:
        h=append(prefix, extension(prefix) if i==control else options[i])
        measured=np.load(Path(raw[str(i)]["case"])/"meshed_height_mm.npy",allow_pickle=False)
        np.testing.assert_array_equal(mesh_input(h,grid_size),measured)
        assembled[i]=h
    t0,p0 = scores[control]
    cold = min(ids,key=lambda i:(scores[i][0],scores[i][1],i))
    low_dp = min(ids,key=lambda i:(scores[i][1],scores[i][0],i))
    reasons = {control:["직선 연장 기준"]}
    reasons.setdefault(cold,[]).append("후보 최저온도")
    reasons.setdefault(low_dp,[]).append("후보 최소 압력손실")
    # If a separate option beats the control on both axes, illustrate the
    # lowest source ID having this property. This is not a scalar ranking.
    dominating = [i for i in ids if i not in reasons and scores[i][0]<t0 and scores[i][1]<p0]
    if dominating:
        reasons[dominating[0]]=["두 지표 모두 개선"]
    if len(ids) <= 5:
        families = json.loads((out/"families.json").read_text(encoding="utf-8"))
        for i in ids:
            reasons.setdefault(i,[NAMES.get(families[i],families[i])])
    chosen=list(reasons)
    ink="#193347"; muted="#516774"; accent="#087a85"
    cm=LinearSegmentedColormap.from_list("layout_height",["#ffffff","#cee5e5","#78bac0","#2c7983","#193e52"])
    with plt.rc_context({"font.family":["Malgun Gothic","DejaVu Sans"],"font.size":10,
                         "axes.unicode_minus":False,"text.color":ink,"axes.labelcolor":ink,
                         "xtick.color":muted,"ytick.color":muted,"axes.edgecolor":"#c2d0d5"}):
        fig = plt.figure(figsize=(3.25+1.48*len(chosen)+2.5,5.55))
        fig.text(.055,.94,"다음 패턴에 따른 바닥 최고온도와 압력손실",fontsize=18.5,weight="bold")
        fig.text(.055,.872,f"64 × 64 평면 격자 · 같은 상류 형상 · 점선 오른쪽의 48열만 변경 · 연결된 {gate+48}열 이후는 빈 바닥",fontsize=10.6,color=muted)
        rect=fig.add_gridspec(1,2,left=.066,right=.96,top=.72,bottom=.27,
                              width_ratios=[.8+len(chosen)*.68,2.45],wspace=.35)
        g=rect[0].subgridspec(1,len(chosen),wspace=.37)
        for j,i in enumerate(chosen):
            ax=fig.add_subplot(g[j])
            h=assembled[i]
            ax.imshow(h,origin="lower",extent=(0,h.shape[1],0,256),aspect="equal",interpolation="nearest",
                      cmap=cm,vmin=0,vmax=10)
            ax.axvline(gate,color="#ca5d20",lw=1.5,ls="--")
            ax.set(xticks=[0,gate,h.shape[1]],yticks=[0,128,256],xlabel="x (픽셀)")
            ax.tick_params(labelsize=8,pad=1.5)
            if j==0: ax.set_ylabel("y (픽셀)")
            else: ax.tick_params(labelleft=False)
            ax.set_title("직선 연장" if i==control else f"후보 #{i}",fontsize=11.6,weight="bold",pad=8)
            cx=(ax.get_position().x0+ax.get_position().x1)/2
            reason=" · ".join(reasons[i]) if len(reasons[i])==1 else "후보 두 지표 최저"
            fig.text(cx,.178,reason,fontsize=8.7,ha="center",color=muted)
            t,p=scores[i]
            fig.text(cx,.127,f"{t:.2f} °C\n{p:.4f} Pa",fontsize=9.5,ha="center",va="top")
        ax=fig.add_subplot(rect[1])
        ax.grid(color="#e2e8ea",lw=.7)
        ax.set_axisbelow(True)
        ax.set(xlabel="바닥 최고온도 (°C)",ylabel="압력손실 (Pa)")
        ax.set_title(f"64 × 64 격자에서 계산한 {len(scores)}개 형상",loc="left",fontsize=12,weight="bold",pad=9)
        for i,(t,p) in scores.items():
            ax.scatter(t,p,marker="D" if i==control else "o",s=51 if i==control else 38,
                       c=ink if i==control else accent,edgecolors="white",linewidths=.6,zorder=3)
        ax.margins(x=.14,y=.21); ax.ticklabel_format(style="plain",useOffset=False)
        fig.canvas.draw()
        # The common positioner formats numeric IDs; the control's distinct marker
        # and the baseline legend identify it without assigning it an artificial ID.
        label_points(ax,{i:scores[i] for i in ids})
        handles=[Line2D([],[],marker="D",ls="none",color=ink,ms=5,label="직선 연장 기준"),
                 Line2D([],[],marker="o",ls="none",color=accent,ms=6,label="형상 후보")]
        ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.235),frameon=False,ncol=2,fontsize=9)
        fig.text(.055,.025,"형상의 색은 바닥 위 높이(흰색 0 mm ~ 진한 청록 10 mm)를 나타냅니다. 최고온도와 압력손실은 낮을수록 유리합니다.",
                 color=muted,fontsize=9)
        dest=out/"evaluation/layout_decision.png"
        fig.savefig(dest,dpi=175,facecolor="white")
        plt.close(fig)
        return dest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    result=audit(args.folder)
    if (args.folder/"evaluation/decision.json").is_file():
        render_decision(args.folder)
    print(json.dumps({k:v for k,v in result.items() if k!="candidates"},ensure_ascii=True,indent=2))
