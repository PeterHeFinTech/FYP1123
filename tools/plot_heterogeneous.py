"""Static experiment figure from the saved evaluation CSV."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/fyp-matplotlib')
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'outputs/heterogeneous_evaluation.csv')
names=['real_repeat','fedavg_sn_long','heterogeneous_full_control','heterogeneous_overlap','heterogeneous_overlap_s43','heterogeneous_sparse']
labels=['Real vs real\n(sampling noise)','Previous FedAvg\nall fields','Local-D control\nall fields','Different schemas\noverlap, seed 42','Different schemas\noverlap, seed 43','Different schemas\nsparse overlap']
colors=['#377eb8','#f39c34','#a7475a']
fig,axes=plt.subplots(2,1,figsize=(12,8),layout='constrained')
for ax,metric,title in zip(axes,['mean_pair_tv','sex_conflict'],['Pairwise distribution error (lower is better)','Contradictory sex fields (lower is better)']):
    for i,(action,label,color) in enumerate(zip([1,2,3],['Originated','Approved, not accepted','Denied'],colors)):
        values=[df.loc[(df.source==name)&(df.action==action),metric].iloc[0] for name in names]
        bars=ax.bar(np.arange(len(names))+(i-1)*.24,values,width=.23,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.3f}' if metric=='mean_pair_tv' else f'{v:.0%}' for v in values],fontsize=8,padding=3)
    ax.set_xticks(np.arange(len(names)),labels,fontsize=9)
    ax.set_title(title,loc='left',fontsize=13,weight='bold')
    ax.set_ylim(0, .26 if metric=='mean_pair_tv' else .40)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
axes[0].legend(ncol=3,loc='upper left',fontsize=9)
axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
fig.suptitle('Different schemas: comparable average fidelity, unresolved consistency errors',fontsize=15,weight='bold')
fig.savefig(root/'docs/heterogeneous_results.png',dpi=170)
plt.close(fig)
