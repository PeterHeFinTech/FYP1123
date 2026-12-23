import pandas as pd,numpy as np,json,sys
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
H=Path(__file__).resolve().parents[2]
B=H/'outputs/capacity_study_20261130'
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False)
def load(k,seed=44):
 if k=='hmda':
  g=json.loads((H/'src/evaluation/fidelity/schemas/hmda.json').read_text())['field_groups']
  num=g['numeric_measurements']
  cols=list(dict.fromkeys(num+g['categorical_or_ordinal']+g['identifiers_and_geography']))
  cols=[c for c in cols if c not in g['identifier_or_high_cardinality']+g['exclude_from_default_distribution_figures']]
  return read(B/'validation.csv'),read(H/f'fidelity_lab/mixed/s{seed}/synthetic.csv'),cols,num
 p=Path('..')/k
 d=read(p/'validation.csv')
 return d,read(p/'synthetic.csv'),list(d.columns.drop('target')),json.loads((p/'schema.json').read_text())['numeric']
def diagnose(k,suffix=''):
 a,b,cols,num=load(k)
 if suffix:b=read(k+suffix+'.csv')
 x=pd.concat([s.sample(3000,random_state=44)[cols] for s in [a,b]],ignore_index=True)
 groups=pd.util.hash_pandas_object(x,index=False)
 y=np.repeat([0,1],3000)
 tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.3,random_state=44).split(x,y,groups))
 blocks=[]
 for c in cols:
  if c in num:
   z=pd.to_numeric(x[c].replace(['1111','9999'],np.nan) if k=='hmda' else x[c],errors='coerce')
   blocks.append(z.fillna(z.iloc[tr].median() if z.iloc[tr].notna().any() else 0).values[:,None])
  else:blocks.append(pd.get_dummies(x[c]).values)
 X=np.hstack(blocks).astype('float32')
 m=RandomForestClassifier(n_estimators=120,min_samples_leaf=5,random_state=44,n_jobs=4).fit(X[tr],y[tr])
 def auc(z):return roc_auc_score(y[te],m.predict_proba(z)[:,1])
 z=X[te];base=auc(z);rng=np.random.default_rng(123)
 rows=[];start=0
 for c,v in zip(cols,blocks):
  sl=slice(start,start+v.shape[1]);start+=v.shape[1]
  old=z[:,sl].copy();scores=[]
  if m.feature_importances_[sl].sum()>0:
   for j in range(3):
    z[:,sl]=rng.permutation(old);scores.append(base-auc(z))
   z[:,sl]=old
  rows.append([c,np.mean(scores or [0]),base])
 df=pd.DataFrame(rows,columns=['field','auc_drop','base']).sort_values('auc_drop',ascending=False)
 df.to_csv(k+suffix+'_importance.csv',index=False)
 print(k,df.head(10),flush=True)
if __name__=='__main__':
 for k in ['card','bank','hmda']:diagnose(k,*sys.argv[1:])
