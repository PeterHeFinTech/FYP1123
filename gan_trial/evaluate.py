from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from scipy.stats import ks_2samp
from scipy.spatial import cKDTree
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/'src'))
from evaluation.fidelity.metrics.tstr import calculate_tstr
base=root/'outputs/capacity_study_20261130'
out=Path(__file__).resolve().parent
def read(p): return pd.read_csv(p,dtype=str,keep_default_na=False)
label='action_taken'
nums=['loan_amount','income']
cats=['loan_type','loan_purpose']
extra=['applicant_age','occupancy_type','lien_status','construction_method','preapproval','total_units','business_or_commercial_purpose','open-end_line_of_credit','reverse_mortgage']
def score(d,test,fields,seed):
    schema=dict(field_groups=dict(numeric_measurements=nums,categorical_or_ordinal=fields,identifiers_and_geography=[]),tstr=dict(target=label,mapping={'1':1,'2':1,'3':0}))
    # Pass a one-class placeholder to skip redundant control fits.
    return calculate_tstr(d.iloc[:1],d,test,schema,seed).iloc[1:].copy()
def privacy(d,train,test):
    # Public simulation audit: nearest-synthetic distance for shared predictors + decision
    def enc(x):
        a=x[nums].apply(pd.to_numeric,errors='coerce')
        return np.column_stack([np.arcsinh(a.fillna(0)/[100000,50]),a.isna(),x[cats+[label]].astype(float)])
    tree=cKDTree(enc(d))
    a,b=[tree.query(enc(x))[0] for x in (train,test)]
    return dict(membership_auc=roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],-np.r_[a,b]),train_shared_match=(a==0).mean(),test_shared_match=(b==0).mean())
if __name__=='__main__':
    split=sys.argv[2]
    assert split in ['validation','heldout']
    target=read(base/(split+'.csv'))
    raw=read(root/'data/raw/hmda_2024_delaware.csv')
    train,rest=train_test_split(raw,test_size=.35,random_state=1130,stratify=raw[label])
    val,test=train_test_split(rest,test_size=4/7,random_state=1130,stratify=rest[label])
    assert (val if split=='validation' else test).reset_index(drop=True).equals(target)
    results=[]; audit=[]
    for seed in [44,45,46]:
        old=read(base/f'w256_s{seed}/synthetic.csv')
        new=read(out/f's{seed}/synthetic.csv')
        assert old.shape==new.shape and old[label].equals(new[label])
        for name,d in [('original',old),('gan',new),('real',train.sample(len(old),random_state=seed))]:
            if name!='real':
                audit.append(dict(seed=seed,source=name,**privacy(d,train,target),**{f:ks_2samp(*[pd.to_numeric(x[f],errors='coerce').dropna() for x in [d,target]]).statistic for f in nums}))
            for group,fields in [('shared',cats),('extended',cats+extra)]:
                r=score(d,target,fields,42)
                results.append(r.assign(source=name,seed=seed,group=group,split=split))
        print(seed,flush=True)
    df=pd.concat(results)
    df.to_csv(out/(split+'.csv'),index=False)
    pd.DataFrame(audit).to_csv(out/(split+'_audit.csv'),index=False)
    print(df.groupby(['group','model','source'])[['auc','balanced_accuracy','denied_recall']].mean().round(4))
