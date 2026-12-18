"""Second-stage generator heads for the existing three-party HMDA simulation."""
from pathlib import Path
import multiprocessing as mp
import numpy as np, pandas as pd, torch, sys
from itertools import product
from scipy.special import softmax
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'gan_trial'))
from fedavg_gan import networks
base=Path.home()/'Documents/FYP1123/outputs/capacity_study_20261130'
Y='action_taken'
geo=['county_code','derived_msa-md','tract_population','tract_minority_population_percent','ffiec_msa_md_median_family_income','tract_to_msa_income_percentage','tract_owner_occupied_units','tract_one_to_four_family_homes','tract_median_age_of_housing_units']
# A parent list specifies which original GAN outputs a conditional head can use.
parents={c:['census_tract'] for c in geo}
parents.update({'derived_loan_product_type':['loan_type','lien_status'],
'derived_dwelling_category':['construction_method','total_units'],
'applicant_age_above_62':['applicant_age'],'co-applicant_age_above_62':['co-applicant_age'],
'co-applicant_sex':['co-applicant_age','applicant_sex'],
'derived_sex':['applicant_sex','co-applicant_sex'],
'co-applicant_ethnicity-1':['co-applicant_age','applicant_ethnicity-1'],
'co-applicant_race-1':['co-applicant_age','applicant_race-1'],
'derived_ethnicity':['applicant_ethnicity-1','co-applicant_ethnicity-1'],
'derived_race':['applicant_race-1','co-applicant_race-1'],
'co-applicant_credit_score_type':['co-applicant_age',Y,'applicant_credit_score_type'],
'co-applicant_sex_observed':['co-applicant_sex','applicant_sex_observed'],
'co-applicant_ethnicity_observed':['co-applicant_ethnicity-1','applicant_ethnicity_observed'],
'co-applicant_race_observed':['co-applicant_race-1','applicant_race_observed'],
'intro_rate_period':['open-end_line_of_credit','lien_status',Y],
'prepayment_penalty_term':['loan_type',Y]})
from pricing import setup,encode_numeric,output,price
setup(parents)
fields=set(parents).union(*parents.values())
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False)
def encode(d,cols,vocab):
    arrays=[pd.Categorical(d[c],categories=vocab[c]).codes.astype(int) for c in cols]
    assert min(v.min() for v in arrays)>=0
    return np.ravel_multi_index(arrays,tuple(len(vocab[c]) for c in cols))

def client(pipe,i):
    d=read(base/f'party_{i}_train.csv')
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

def generate(seed,vocab,params,draw=None,rows=10000):
    path=here.parent/f'gan_trial/s{seed}'
    state=torch.load(path/'checkpoint.pt',map_location='cpu',weights_only=False)
    codec,labels=state['codec'],state['labels']
    draw=seed if draw is None else draw
    torch.manual_seed(draw)
    g,_=networks(codec.width,len(labels),256)
    g.load_state_dict(state['generator']);g.eval()
    import json
    info=json.loads((path/'report.json').read_text())
    counts=np.array([sum(int(p['outcomes'][l]) for p in info['partitions']) for l in labels])
    codes=np.random.default_rng(draw).choice(len(labels),rows,p=counts/counts.sum())
    parts=[]
    with torch.no_grad():
        for off in range(0,len(codes),256):
            y=codes[off:off+256]
            cond=torch.nn.functional.one_hot(torch.tensor(y),len(labels)).float()
            z=torch.cat([torch.randn(len(y),64),cond],1)
            d=codec.decode(codec.activate(g(z)).numpy())
            d[Y]=np.array(labels)[y]
            parts.append(d)
    d=pd.concat(parts,ignore_index=True)
    columns=d.columns
    encode_numeric(d)
    rng=np.random.default_rng(10000+draw)
    for c,cols in parents.items():
        # Unseen contexts back off to the frozen GAN head.
        known=np.logical_and.reduce([d[k].isin(vocab[k]).to_numpy() for k in cols])
        w=np.zeros((len(d),len(vocab[c])),dtype='float32')
        if known.any(): w[known]=params[c][encode(d.loc[known],cols,vocab)]
        valid=np.ptp(w,axis=1)>0
        if c in geo:valid &= d.census_tract.ne('NA').to_numpy()
        probs=softmax(w[valid].astype(float),axis=1)
        ix=(np.cumsum(probs,1)<rng.random((len(probs),1))).sum(1)
        d.loc[valid,c]=np.array(vocab[c])[ix]
        if c in ['total_bin','orig_bin','rate_bin']:
            q=d[c].astype(int)
            if c=='rate_bin':
                q=pd.Series(np.where(q==-999999,q,np.where(q%2==0,q//2,np.round((q-1)/25))),index=d.index).astype(int)
            d[c.replace('_bin','_group')]=(q//8).astype(str)
    output(d,rng)
    return d[columns]

if __name__=='__main__':
    torch.set_num_threads(1)
    vocab,params=fit()
    dest=here/'mixed'
    dest.mkdir(exist_ok=True)
    torch.save((vocab,{k:torch.from_numpy(v) for k,v in params.items()}),dest/'heads.pt')
    for seed in [44,45,46]:
        d=generate(seed,vocab,params)
        p=dest/f's{seed}';p.mkdir(exist_ok=True)
        d.to_csv(p/'synthetic.csv',index=False)
        old=read(here.parent/f'gan_trial/s{seed}/synthetic.csv')
        assert old[list(old.columns.difference(list(parents)+price+['loan_to_value_ratio']))].equals(read(p/'synthetic.csv')[list(old.columns.difference(list(parents)+price+['loan_to_value_ratio']))])
        print(seed,'verified')
