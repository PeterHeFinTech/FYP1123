from diag import *
sys.path.insert(0,str(H/'fidelity_lab'))
from full import det,schema,strict,calculate_tstr,train,val,test
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
import copy
def score(k,version,hold=False):
 rows=[]
 for seed in ([44,45,46] if k=='hmda' else [44]):
  ref,orig,cols,num=load(k,seed)
  if hold:ref=test if k=='hmda' else read(f'../{k}/test.csv')
  d=orig if version=='base' else read(f'{k}_{version}{"" if seed==44 else seed}.csv')
  assert d.shape==orig.shape and list(d)==list(orig)
  out=dict(seed=seed,duplicates=d.duplicated().mean())
  if k=='hmda':
   for mode,config in [('74',strict),('91',schema)]:
    t=calculate_tstr(train.sample(10000,random_state=seed),d,ref,config,42)
    for _,r in t[t.source=='synthetic_train'].iterrows():
     for key in ['auc','balanced_accuracy','denied_recall']:out[mode+r.model+key]=r[key]
   for label in ['det','no_action']:
    sc=copy.deepcopy(schema)
    if label=='no_action':sc['field_groups']['exclude_from_default_distribution_figures'].append('action_taken')
    m=det.calculate_detector(ref,d,sc,3000,seed+100)
    out[label]=m[m.model=='random_forest'].iloc[0].auc
  else:
   d=d[ref.columns].copy()
   for x in [ref,d]:x[num]=x[num].astype(float)
   y=lambda x:(x.target==('yes' if k=='bank' else '1')).astype(int)
   def fit(x,y,m):
    est=LogisticRegression(max_iter=2000,class_weight='balanced') if m=='lr' else RandomForestClassifier(n_estimators=120,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=4)
    return make_pipeline(ColumnTransformer([('num',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore'),[c for c in cols if c not in num])]),est).fit(x,y)
   for m in ['lr','rf']:
    p=fit(d,y(d),m).predict_proba(ref)[:,1]
    out[m+'auc']=roc_auc_score(y(ref),p)
    out[m+'ba']=balanced_accuracy_score(y(ref),p>=.5)
    out[m+'recall']=(p[y(ref)==1]>=.5).mean()
   n=min(3000,len(ref)//2)
   for rs in [42,43,44]:
    data=pd.concat([ref.sample(n*2,random_state=rs).iloc[:n],d.sample(n,random_state=rs)],ignore_index=True)
    z=np.repeat([0,1],n)
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.3,random_state=rs).split(data,z,pd.util.hash_pandas_object(data[cols],index=False)))
    out['det'+str(rs)]=roc_auc_score(z[te],fit(data.iloc[tr],z[tr],'rf').predict_proba(data.iloc[te])[:,1])
   out['det']=np.mean([out['det'+str(rs)] for rs in [42,43,44]])
  rows.append(out)
  print(k,version,seed,np.round(list(out.values()),4),flush=True)
  pd.DataFrame(rows).to_csv(f'{k}_{version}_{"test" if hold else "val"}.csv',index=False)
if __name__=='__main__':
 for k in sys.argv[3:]:
  for v in sys.argv[2].split(','):score(k,v,sys.argv[1]=='test')
