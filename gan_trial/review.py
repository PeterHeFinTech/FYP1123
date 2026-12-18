from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
root=Path.home()/'Documents/FYP1123'
base=root/'outputs/capacity_study_20261130'
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False)
raw=read(root/'data/raw/hmda_2024_delaware.csv')
train,_=train_test_split(raw,test_size=.35,random_state=1130,stratify=raw.action_taken)
def hashes(d):
    d=d[raw.columns].copy()
    for c in d:
        v=pd.to_numeric(d[c],errors='coerce')
        d[c]=d[c].where(v.isna(),v.astype(str))
    return pd.util.hash_pandas_object(d,index=False)
seen=hashes(train)
rows=[]
def add(name,s,d):
    z=d[['loan_amount','income','property_value']].apply(pd.to_numeric,errors='coerce')
    h=hashes(d)
    rows.append([name,s,h.isin(seen).mean(),h.duplicated().mean(),*z.corr('spearman').to_numpy()[np.triu_indices(3,1)]])
add('test',0,read(base/'heldout.csv'))
for s in [44,45,46]:
    add('original',s,read(base/f'w256_s{s}/synthetic.csv'))
    add('gan',s,read(f's{s}/synthetic.csv'))
r=pd.DataFrame(rows,columns=['source','seed','copies','duplicates','loan_income','loan_property','income_property'])
r.to_csv('checks.csv',index=False)
print(r.groupby('source').mean().round(3).to_string())
