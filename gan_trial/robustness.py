"""Paired fresh draws. Use identical outcomes, noise and Gumbels in both arms."""
from evaluate import *
from fedavg_gan import networks
import torch
from torch.nn import functional as F
from evaluation.fidelity.metrics.tstr import _prepare_features
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

def sample(path,seed,y):
    ck=torch.load(path/'checkpoint.pt',map_location='cpu',weights_only=False)
    codec,labels=ck['codec'],ck['labels']
    g,_=networks(codec.width,len(labels),256)
    g.load_state_dict(ck['generator'])
    g.eval()
    torch.manual_seed(seed)
    parts=[]
    with torch.no_grad():
        for batch in torch.tensor(pd.Categorical(y,categories=labels).codes.copy(),dtype=torch.long).split(256):
            z=torch.cat([torch.randn(len(batch),64),F.one_hot(batch,len(labels)).float()],1)
            parts.append(codec.decode(codec.activate(g(z)).numpy()))
    d=pd.concat(parts,ignore_index=True)
    d[label]=np.asarray(y)
    return d

def check(d,test,features):
    x,n,c=_prepare_features(d,nums+features,set(nums))
    t,_,_=_prepare_features(test,nums+features,set(nums))
    clf=make_pipeline(ColumnTransformer([('num','passthrough',n),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),c)]),
                      HistGradientBoostingClassifier(max_iter=80,min_samples_leaf=30,class_weight='balanced',random_state=42))
    clf.fit(x,d[label]!='3')
    y=test[label]!='3'
    p=clf.predict_proba(t)[:,1]
    return dict(auc=roc_auc_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p>=.5),denied_recall=recall_score(y,p>=.5,pos_label=False))

if __name__=='__main__':
    torch.set_num_threads(1)
    split=sys.argv[2]
    t=read(base/(split+'.csv'))
    results=[]
    probs=pd.concat([read(p)[label] for p in base.glob('party_*_train.csv')]).value_counts(normalize=True)
    for i in [44,45,46]:
        for draw in [712,913]:
            y=np.random.default_rng(draw).choice(probs.index,10000,p=probs.values)
            for source,path in [('original',base/f'w256_s{i}'),('gan',out/f's{i}')]:
                d=sample(path,draw,y)
                for group,fields in [('shared',cats),('extended',cats+extra)]:
                    results.append(dict(source=source,seed=i,draw=draw,group=group,**check(d,t,fields)))
    df=pd.DataFrame(results)
    df.to_csv(out/f'{split}_fresh.csv',index=False)
    print(df.groupby(['group','source'])[['auc','balanced_accuracy','denied_recall']].mean())
