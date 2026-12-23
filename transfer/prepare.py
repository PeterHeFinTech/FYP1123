import sys,io,json,zipfile
sys.path.insert(0,'vendor')
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
def prepare(name,d,y,shared,groups,numeric):
    p=Path(name)
    p.mkdir(exist_ok=True)
    d=d.rename(columns={y:'target'})
    assert not d.isna().any().any()
    assert set(d)==set(shared+sum(groups,[])+['target'])
    d=d.drop_duplicates().reset_index(drop=True)
    train,rem=train_test_split(d,test_size=.35,stratify=d.target,random_state=1130)
    val,test=train_test_split(rem,test_size=4/7,stratify=rem.target,random_state=1130)
    for k,x in [('train',train),('validation',val),('test',test)]:
        x.to_csv(p/(k+'.csv'),index=False)
    a,bc=train_test_split(train,train_size=1/3,stratify=train.target,random_state=44)
    b,c=train_test_split(bc,test_size=.5,stratify=bc.target,random_state=45)
    for i,x in enumerate([a,b,c]):
        x[shared+groups[i]+groups[(i+1)%3]+['target']].to_csv(p/f'party{i}.csv',index=False)
    print(name,len(d),len(train),len(test),d.target.value_counts())
    (p/'schema.json').write_text(json.dumps(dict(shared=shared,groups=groups,numeric=numeric),indent=2))
z=zipfile.ZipFile(io.BytesIO(zipfile.ZipFile('bank.zip').read('bank.zip')))
b=pd.read_csv(io.BytesIO(z.read('bank-full.csv')),sep=';').drop(columns='duration')
prepare('bank',b,'y',['age','balance','housing','loan'],[['job','marital','education','default'],['contact','day','month','campaign'],['pdays','previous','poutcome']],['age','balance','campaign','previous','pdays'])
z=zipfile.ZipFile('card.zip')
d=pd.read_excel(io.BytesIO(z.read(z.namelist()[0])),header=1,engine='xlrd').drop(columns='ID')
d.columns=d.columns.str.strip()
bill=[f'BILL_AMT{i}' for i in range(1,7)]
pay=[f'PAY_AMT{i}' for i in range(1,7)]
prepare('card',d,d.columns[-1],['AGE','LIMIT_BAL','PAY_0','BILL_AMT1'],[['SEX','EDUCATION','MARRIAGE']+[f'PAY_{i}' for i in range(2,7)],bill[1:],pay],['AGE','LIMIT_BAL']+bill+pay)
