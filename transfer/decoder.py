"""Dataset-specific output heads for the frozen generator."""
from pathlib import Path
import multiprocessing as mp
from scipy.special import softmax
import pandas as pd
import numpy as np
import json
base=Path.cwd()
bank=base.name=='bank'
age='age' if bank else 'AGE'
parents={age:['target'],'job':['age_band','target'],'education':['job','age_band'],
         'campaign':['contact','target'],'previous':['poutcome','target'],
         'pdays':['poutcome','prior_contact']} if bank else {
    age:['target','SEX'],'LIMIT_BAL':['age_band','target','PAY_0'],
    'MARRIAGE':['age_band','SEX'],'EDUCATION':['age_band','SEX']}
if not bank:
    for i in range(2,7):
        parents[f'PAY_{i}']=[f'PAY_{0 if i==2 else i-1}','target']
    for i in range(1,7):
        parents[f'payment{i}']=[f'PAY_{0 if i==1 else i}','target','limit_band']
fields=set(parents).union(*parents.values())
def encode_numeric(d):
    d['age_band']=(d[age].astype(float)//10).astype(int).astype(str)
    if bank and 'previous' in d:
        d['prior_contact']=(d.previous.astype(float)>0).astype(str)
    if not bank:
        d['limit_band']=(d.LIMIT_BAL.astype(float)//100000).clip(0,5).astype(int).astype(str)
        for i in range(1,7):
            field=f'PAY_AMT{i}'
            if field in d:
                d[f'payment{i}']=np.round(np.log1p(d[field].astype(float).clip(lower=0))*5).astype(int).astype(str)
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False)
def encode(d,cols,vocab):
    arrays=[pd.Categorical(d[c],categories=vocab[c]).codes.astype(int) for c in cols]
    assert min(v.min() for v in arrays)>=0
    return np.ravel_multi_index(arrays,tuple(len(vocab[c]) for c in cols))

def client(pipe,i):
    d=read(base/f'party{i}.csv')
    encode_numeric(d)
    pipe.send((len(d),{c:sorted(d[c].unique()) for c in fields.intersection(d)}))
    vocab=pipe.recv()
    data={}
    for c,cols in parents.items():
        if not set(cols+[c])<=set(d): continue
        # Sufficient quantities for exact local categorical cross-entropy gradients.
        mat=np.zeros((np.prod([len(vocab[k]) for k in cols]),len(vocab[c])),dtype='float32')
        np.add.at(mat,(encode(d,cols,vocab),encode(d,[c],vocab)),1)
        if c.endswith('_bin') and '-999999' in vocab[c]:
            mat[:,vocab[c].index('-999999')]=0
        data[c]=(mat,mat.sum(1,keepdims=True))
    # Local preconditioned gradient steps on one-hot context -> linear softmax heads.
    while (params:=pipe.recv()) is not None:
        updated={}
        for c,(counts,n) in data.items():
            w=params[c]
            prob=softmax(w,axis=1)
            grad=(n*prob-counts)/(n+0.1)
            scale=np.maximum(prob*(1-prob),.002)
            w-=np.clip(.28*grad/scale,-1.5,1.5)
            updated[c]=w
        pipe.send(updated)
    pipe.close()

def fit():
    ctx=mp.get_context('spawn')
    pipes=[];jobs=[]
    for i in range(3):
        a,b=ctx.Pipe()
        job=ctx.Process(target=client,args=(b,i));job.start();b.close()
        jobs.append(job);pipes.append(a)
    try:
        sizes,meta=zip(*(p.recv() for p in pipes))
        vocab={c:sorted(set().union(*(m.get(c,[]) for m in meta))) for c in fields}
        for p in pipes:p.send(vocab)
        params={c:np.zeros((np.prod([len(vocab[k]) for k in cols]),len(vocab[c])),dtype='float32') for c,cols in parents.items()}
        for _ in range(40):
            for p in pipes:p.send(params)
            updates=[p.recv() for p in pipes]
            for c in params:
                owners=[i for i,u in enumerate(updates) if c in u]
                params[c]=np.average([updates[i][c] for i in owners],axis=0,weights=[sizes[i] for i in owners]).astype('float32')
        return vocab,params
    finally:
        for p in pipes:p.send(None);p.close()
        for j in jobs:j.join()

def decode(vocab,params):
    rng=np.random.default_rng(728451)
    d=read(base/'tuned/synthetic.csv')
    columns=d.columns
    numeric=json.loads(Path('schema.json').read_text())['numeric']
    for c in numeric:d[c]=np.rint(d[c].astype(float)).astype('int64').astype(str)
    encode_numeric(d)
    for c,cols in parents.items():
        known=np.logical_and.reduce([d[k].isin(vocab[k]) for k in cols])
        w=np.zeros((len(d),len(vocab[c])),dtype=np.float32)
        w[known]=params[c][encode(d.loc[known],cols,vocab)]
        valid=np.ptp(w,axis=1)>0
        pr=softmax(w[valid].astype(float),axis=1)
        draw=(pr.cumsum(1)<rng.random((len(pr),1))).sum(1)
        d.loc[valid,c]=np.array(vocab[c])[draw]
        if c in [age,'previous','LIMIT_BAL']:encode_numeric(d)
    if not bank:
        for i in range(1,7):
            q=d[f'payment{i}'].astype(float)
            d[f'PAY_AMT{i}']=np.expm1((q+(q!=0)*rng.uniform(-.5,.5,len(d)))/5).round().astype(int)
    return d[columns]
if __name__=='__main__':
    vocab,params=fit()
    Path('vocab.json').write_text(json.dumps(vocab))
    np.savez_compressed('heads.npz',**params)
    if Path('tuned/synthetic.csv').exists():decode(vocab,params).to_csv('synthetic.csv',index=False)
