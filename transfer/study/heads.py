from diag import *
from scipy.special import softmax
def fit_head(parties,c,parents,minimum=12):
 # Sparse context tables. Each local client computes its own categorical head updates.
 owners=[d for d in parties if set(parents+[c])<=set(d)]
 assert owners,(c,parents)
 vocab=sorted(set.union(*(set(d[c]) for d in owners)))
 local=[]
 def key(d):
  return pd.util.hash_pandas_object(d[parents].astype(str),index=False).values
 for d in owners:
  ids,inv,n=np.unique(key(d),return_inverse=True,return_counts=True)
  rows=n>=minimum
  mat=np.zeros((len(ids),len(vocab)),dtype='float32')
  np.add.at(mat,(inv,pd.Categorical(d[c],categories=vocab).codes),1)
  local.append((ids[rows],mat[rows],n[rows,None],len(d)))
 ids=np.unique(np.concatenate([v[0] for v in local]))
 weights=np.zeros((len(ids),1))
 for i,(_,mat,n,size) in enumerate(local):
  ix=np.searchsorted(ids,local[i][0]); weights[ix]+=size
  local[i]=(ix,mat,n,size)
 w=np.zeros((len(ids),len(vocab)),dtype='float32')
 for _ in range(40):
  total=np.zeros_like(w)
  for ix,mat,n,size in local:
   p=softmax(w[ix],axis=1)
   grad=(n*p-mat)/(n+.1)
   total[ix]+=size*(w[ix]-np.clip(.28*grad/np.maximum(p*(1-p),.002),-1.5,1.5))
  w=(total/weights).astype('float32')
 def draw(d,rng):
  ix=pd.Index(ids).get_indexer(key(d));ok=ix>=0
  if ok.any():
   p=softmax(w[ix[ok]].astype(float),axis=1)
   d.loc[ok,c]=np.array(vocab)[(p.cumsum(1)<rng.random((len(p),1))).sum(1)]
 return draw
def number(x):return pd.to_numeric(x,errors='coerce').astype(float)
def band(x,step):return np.floor(number(x)/step).fillna(-999).astype(int).astype(str)
def logcode(x):
 v=number(x)
 return (np.sign(v)*np.ceil(np.log1p(abs(v))*8)).astype(int).astype(str)
def restore(x,rng):
 v=number(x)
 return np.rint(np.sign(v)*np.expm1((abs(v)-rng.random(len(v)))/8)).astype(int).astype(str)
def enrich(k,d):
 if k=='bank':
  d['ageband']=band(d.age,5);d['bal']=logcode(d.balance)
 elif k=='card':
  d['lim']=band(d.LIMIT_BAL,50000)
  for i in range(1,7):
   for t in ['BILL','PAY']:
    c=f'{t}_AMT{i}'
    if c in d:
     d[c+'code']=logcode(d[c])
     d[c+'band']=band(d[c+'code'],6)
 else:
  d['inc']=band(d.income,40)
  d['amt']=band(d.loan_amount,75000)
  if 'loan_to_value_ratio' in d:d['ltv']=band(d.loan_to_value_ratio,10)
  if 'property_value' in d:d['prop']=number(d.property_value).round().astype('Int64').astype(str).where(number(d.property_value).notna(),d.property_value)
 return d
def specs(k):
 if k=='bank':
  return [('bal','target housing loan ageband'),('marital','ageband job target'),('month','contact housing target poutcome'),('day','month contact target'),('campaign','month contact target'),('pdays','poutcome month target')]
 if k=='card':
  jobs=[]
  for i in range(1,7):
   status='PAY_'+str(0 if i==1 else i)
   prev=f'BILL_AMT{i-1}band'
   jobs.append((f'BILL_AMT{i}code',f'{status} lim target' if i==1 else f'{prev} {status} lim target'))
  for i in range(1,7):
   status='PAY_'+str(0 if i==1 else i)
   jobs.append((f'PAY_AMT{i}code',f'BILL_AMT{i}band lim target'))
  return jobs
 return [('loan_amount','loan_purpose action_taken lien_status inc loan_type'),('prop','amt lien_status ltv loan_purpose action_taken'),('aus-1','action_taken open-end_line_of_credit loan_type applicant_credit_score_type')]
def generate(k,tag='v1'):
 parties=[enrich(k,read(B/f'party_{i}_train.csv' if k=='hmda' else Path('..')/k/f'party{i}.csv')) for i in range(3)]
 datasets={}
 for seed in ([44,45,46] if k=='hmda' else [44]):
  d=load(k,seed)[1];cols=d.columns.tolist()
  datasets[seed]=(enrich(k,d),np.random.default_rng(81700+seed))
 for c,context in specs(k):
  parents=context.split()
  levels=[1,len(parents)] if len(parents)==2 else [1,2,len(parents)]
  if k=='hmda' and c=='prop':levels=[2,3,4,5]
  if c=='pdays':
   for d in parties+[x[0] for x in datasets.values()]:
    if 'previous' in d:d['prior']=(number(d.previous)>0).astype(str)
   parents.insert(1,'prior');levels=[2,3,4]
  for level in levels:
   sample=fit_head(parties,c,parents[:level],12 if k!='hmda' else 9)
   for d,rng in datasets.values():sample(d,rng)
  for d,rng in datasets.values():
   if c=='bal':d['balance']=restore(d[c],rng)
   if c.endswith('code'):
    d[c[:-4]]=restore(d[c],rng)
    d[c[:-4]+'band']=band(d[c],6)
   if c=='prop':d['property_value']=d.prop
   if c=='loan_amount':d['amt']=band(d.loan_amount,75000)
 for seed,(d,rng) in datasets.items():
  d[cols].to_csv(f'{k}_{tag}{"" if seed==44 else seed}.csv',index=False)
if __name__=='__main__':
 for k in sys.argv[1:]:generate(k); print(k,flush=True)
