"""Supplementary held-out support and spread diagnostics, excluding sex fields."""
import argparse,sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fedavg_gan import NUMERIC
p=argparse.ArgumentParser();p.add_argument('study',type=Path);a=p.parse_args()
read=lambda p:pd.read_csv(p,dtype=str,keep_default_na=False)
real=read(a.study/'heldout.csv');rows=[]
for run in sorted(a.study.glob('w*_s*')):
 if not run.is_dir():continue
 syn=read(run/'synthetic.csv')
 for label,ref in real.groupby('action_taken'):
  sub=syn[syn.action_taken.eq(label)];n=min(len(ref),len(sub))
  r=ref.sample(n,random_state=91);s=sub.sample(n,random_state=91)
  for col in ref.columns:
   if col=='action_taken' or 'sex' in col:continue
   if col in NUMERIC or col.startswith('tract_'):
    x=pd.to_numeric(r[col],errors='coerce').dropna();y=pd.to_numeric(s[col],errors='coerce').dropna()
    if len(x)<5 or len(y)<5:continue
    lo,hi=x.quantile([.01,.99]);iqr=x.quantile(.75)-x.quantile(.25)
    rows.append(dict(source=run.name,action=label,field=col,n=n,kind='numeric',iqr_ratio=(y.quantile(.75)-y.quantile(.25))/iqr if iqr>0 else np.nan,tail_fraction=((y<lo)|(y>hi)).mean()))
   else:
    counts=r[col].value_counts();support=set(counts.index);rare=set(counts[counts<=max(1,.01*n)].index)
    rows.append(dict(source=run.name,action=label,field=col,n=n,kind='categorical',coverage=len(support&set(s[col]))/len(support),rare_coverage=len(rare&set(s[col]))/len(rare) if rare else np.nan))
pd.DataFrame(rows).to_csv(a.study/'diversity_by_field.csv',index=False)
print('Saved diversity_by_field.csv; descriptive equal-sample diagnostics, not proof of privacy.')
