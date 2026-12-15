import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
out=Path('outputs/team_visual_20261110')
rows=list(csv.DictReader(open('outputs/doe48_1000_20261110/cfd_results.csv')))
a=np.load('outputs/heightmap_structured_20261109/pairs/decoder_gated.npy',mmap_mode='r')
fig,axes=plt.subplots(1,6,figsize=(18,3.5))
families=['parallel_ribs','curved_ribs','branching_ribs','radial_fins','graded_pin_field','warped_lattice']
for ax,f in zip(axes,families):
 r=next(r for r in rows if r['family']==f and r['eligible']=='True'); i=int(r['pair_index']);ax.imshow(a[i,0],vmin=0,vmax=1,cmap='viridis',origin='lower');ax.set_title(f"{f.replace('_',' ')}\n#{i} | {float(r['base_max_C']):.1f} °C\nΔp {float(r['pressure_drop_Pa']):.2f} Pa",fontsize=12);ax.axis('off')
fig.tight_layout();fig.savefig(out/'representative.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(4,2,figsize=(14,7))
metrics=[('Temperature RMSE (°C)',8.073,3.834,10),('Pressure RMSE (Pa)',.384,.182,.48),('Temperature Spearman',.593,.854,1.1),('Pressure Spearman',.672,.897,1.1)]
for row,(label,old,new,lim) in enumerate(metrics):
 for col,(v,color) in enumerate([(old,'#8caeb9'),(new,'#16867e')]):
  ax=axes[row,col];bars=ax.barh([0],[v],color=color,height=.55);ax.bar_label(bars,fmt='%.3f',padding=5,fontsize=13);ax.set_xlim(0,lim);ax.set_yticks([]);ax.set_xticks([]);ax.spines[:].set_visible(False)
  if col==0: ax.set_ylabel(label,fontsize=12,rotation=0,ha='right',va='center',labelpad=8)
  if row==0: ax.set_title(['10 training cases','42 cases: LOO (41 train)'][col],fontsize=16,weight='bold')
fig.tight_layout(w_pad=3,h_pad=1);fig.savefig(out/'gp_bars.png',dpi=180,bbox_inches='tight')

