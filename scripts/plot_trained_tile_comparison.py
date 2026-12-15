"""Compare measured two-step CFD designs and one preselected held-out continuation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

from sequential_tile_model import TileModel
from train_conditional_tiles import ConditionalTiles


def main():
    root = Path(__file__).resolve().parents[1]/"outputs"
    current = root/"trained_sequential_tiles_20261208"
    previous = root/"sequential_tile_poc_20261208"
    r = json.loads((current/"design"/"summary.json").read_text(encoding="utf-8"))
    old = json.loads((previous/"summary.json").read_text(encoding="utf-8"))
    actual = json.loads((current/"flow_data"/"manifest.json").read_text(encoding="utf-8"))
    # One predetermined family in the original test split; the choice does not use model errors.
    row = next(q for q in actual["records"] if q["split"] == "test" and q["family"] == "curved_wavy_ribs")
    net = ConditionalTiles.load(current/"model"/"conditioned.pt")
    library = TileModel.fit()
    with np.load(row["flow_npz"]) as data:
        pre = data["prefix_mm"]
        uv = data["velocity"]
        z = data["z_mm"]
        target = data["target_tile_mm"]
        retrieved = library.propose(pre, uv, n=16, z_mm=z)[0][0]
        predicted = net.predict(pre, uv, z_mm=z)
    titles = ["직선 연장", "기존 조각 검색 + BO", "학습한 생성 모델 + BO"]
    results = [r["straight_from_seed"], old["final_result"], r["final_result"]]
    designs = [np.load(Path(v["case"])/"meshed_height_mm.npy") for v in results]
    tiles = [target, retrieved, predicted]
    color = LinearSegmentedColormap.from_list("tile_height", ["#ffffff","#bedddd","#5da5a8","#156269","#173847"])
    with plt.rc_context({"font.family":"Malgun Gothic", "axes.unicode_minus":False,
                         "axes.edgecolor":"#a5b8bc", "text.color":"#193549", "font.size":10}):
        fig = plt.figure(figsize=(10.1,8.6),facecolor="white")
        grid = fig.add_gridspec(2,4,left=.05,right=.92,top=.84,bottom=.115,
                                hspace=.63,wspace=.22,width_ratios=[1,1,1,.055])
        fig.text(.05,.945,"같은 시작 형상에서 완성한 세 설계",size=20,weight="bold")
        fig.text(.05,.895,"위에서 본 20 × 20 mm 영역  ·  흐름은 오른쪽  ·  점선 오른쪽이 새로 결정한 영역",size=11)
        def draw(ax, heights, rows, start):
            pic = ax.imshow(heights, origin="lower", interpolation="nearest", aspect="equal",
                            extent=(0,heights.shape[1],0,rows),vmin=0,vmax=10,cmap=color)
            ax.axvline(start,ls="--",lw=1.25,color="#ca592f")
            ax.set(xticks=[],yticks=[],xlim=(0,16),ylim=(0,16),facecolor="#edf0f2")
            return pic
        for i,(name,height,result) in enumerate(zip(titles,designs,results)):
            ax = fig.add_subplot(grid[0,i])
            pic = draw(ax,height,16,8)
            ax.set_title(name,size=12,weight="bold")
            ax.set_xlabel(f"{result['base_max_C']:.2f} °C    /    {result['pressure_drop_Pa']:.3f} Pa",labelpad=6)
        fig.colorbar(pic,cax=fig.add_subplot(grid[0,3]),label="높이 (mm)")
        fig.text(.05,.475,f"보류한 형상 #{row['source_index']}에서 다음 조각 예측",size=15,weight="bold")
        for i,(name,tile) in enumerate(zip(["실제 다음 조각","검색으로 예측","학습 모델로 예측"],tiles)):
            ax = fig.add_subplot(grid[1,i])
            draw(ax,np.column_stack([pre,tile]),16,pre.shape[1])
            ax.set_title(name,size=12,weight="bold")
            if i:
                mae = np.abs(tile.astype(float)[:,1:]-target.astype(float)[:,1:]).mean()
                ax.set_xlabel(f"새로 예측한 3열 평균 오차  {mae:.2f} mm",labelpad=6)
        fig.text(.05,.041,"위 수치는 방열판 바닥 최고온도와 압력손실입니다. 아래 세 그림은 같은 앞부분과 같은 실제 유입 유동을 사용했습니다.",size=10)
        out = current/"comparison.png"
        fig.savefig(out,dpi=155,facecolor="white")
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
