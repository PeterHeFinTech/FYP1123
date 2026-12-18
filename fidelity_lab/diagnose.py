from pathlib import Path
import json,sys
import numpy as np,pandas as pd
root=Path.home()/'Documents/FYP1123'
sys.path.insert(0,str(root/'src'))
from evaluation.fidelity.metrics import detector as det
schema=json.loads((root/'src/evaluation/fidelity/schemas/hmda.json').read_text())
def read(p): return pd.read_csv(p,dtype=str,keep_default_na=False)
base=root/'outputs/capacity_study_20261130'
real=read(root/'data/raw/hmda_2024_delaware.csv')
def detect(d,ref=real):return det.calculate_detector(ref,d,schema,3000,42)
if __name__=='__main__':
    res=[]
    for i in [44,45,46]:
        d=read(f'../gan_trial/s{i}/synthetic.csv')
        r=detect(d)
        print(i,r.auc.tolist(),flush=True)
        res.append(r.assign(seed=i))
    pd.concat(res).to_csv('baseline.csv',index=False)
