from decoder import decode,read,bank
import numpy as np,pandas as pd,json
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,recall_score
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import ks_2samp
train=read('train.csv')
test=read('test.csv')
numeric=json.loads(Path('schema.json').read_text())['numeric']
cat=[c for c in train if c not in numeric+['target']]
def labels(d):return (d.target==('yes' if bank else '1')).astype(int)
def clf(model):
    estimator=LogisticRegression(max_iter=2000,class_weight='balanced') if model=='logistic' else RandomForestClassifier(n_estimators=120,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=3)
    return make_pipeline(ColumnTransformer([('num',StandardScaler(),numeric),('cat',OneHotEncoder(handle_unknown='ignore'),cat)]),estimator)
def normalize(d):
    d=d[train.columns].copy()
    d[numeric]=d[numeric].astype(float)
    assert np.isfinite(d[numeric]).all().all()
    return d
def hashes(d):return pd.util.hash_pandas_object(normalize(d),index=False)
def detect(d):
    n=min(3000,len(test)//2)
    x=test.sample(n*2,random_state=42)
    y=np.repeat([0,1],n)
    other=x.iloc[n:] if d is None else d.sample(n,random_state=42)
    data=normalize(pd.concat([x.iloc[:n],other],ignore_index=True))
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.3,random_state=42).split(data,y,hashes(data)))
    model=clf('rf').fit(data.iloc[tr],y[tr])
    return roc_auc_score(y[te],model.predict_proba(data.iloc[te])[:,1])
final=decode(json.loads(Path('vocab.json').read_text()),np.load('heads.npz'))
final.to_csv('synthetic.csv',index=False)
results=[]
audit=[]
for name,d in [('real',train.sample(10000,random_state=44)),('initial',read('initial/synthetic.csv')),('tuned',read('tuned/synthetic.csv')),('final',read('synthetic.csv'))]:
    assert d.shape==(10000,len(train.columns)) and set(d)==set(train)
    for m in ['logistic','rf']:
        pred=clf(m).fit(normalize(d),labels(d)).predict_proba(normalize(test))[:,1]
        y=labels(test)
        results.append(dict(source=name,model=m,auc=roc_auc_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred>=.5),positive_recall=recall_score(y,pred>=.5)))
    audit.append(dict(source=name,positive_rate=labels(d).mean(),detector_auc=detect(None if name=='real' else d),duplicate_rate=hashes(d).duplicated().mean(),training_match=hashes(d).isin(hashes(train)).mean() if name!='real' else None,median_ks=np.median([ks_2samp(d[c].astype(float),test[c].astype(float)).statistic for c in numeric])))
for rows,path in [(results,'tstr.csv'),(audit,'audit.csv')]:
    df=pd.DataFrame(rows)
    df.to_csv(path,index=False)
    print(df.round(4).to_string(index=False))
