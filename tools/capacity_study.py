"""Predeclared capacity comparison; all artifacts saved under --out on Spark."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from heterogeneous_fedgan import default_schemas
p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
raw=pd.read_csv(a.raw,dtype=str,keep_default_na=False)
train,remainder=train_test_split(raw,test_size=.35,random_state=1130,stratify=raw.action_taken)
val,test=train_test_split(remainder,test_size=4/7,random_state=1130,stratify=remainder.action_taken)
val.to_csv(a.out/'validation.csv',index=False);test.to_csv(a.out/'heldout.csv',index=False)
schemas=default_schemas(raw.columns)
assignment=train.lei.map(lambda v:int(hashlib.sha256(v.encode()).hexdigest(),16)%3)
paths=[]
for i,cols in enumerate(schemas):
 path=a.out/f'party_{i}_train.csv';train.loc[assignment.eq(i),cols+['action_taken']].to_csv(path,index=False);paths.append(str(path))
protocol=dict(widths=[256,512],seeds=[44,45,46],rounds=100,local_steps=20,split_seed=1130,rows=dict(train=len(train),validation=len(val),test=len(test)),selection='Mean across seeds and outcomes of (pair TV + numeric KS)/2; prefer 256 unless 512 improves by at least 2 percent',sex_fields='Retained in training; excluded from fidelity and selection',limitations='Same historical dataset reused; new split is untouched in this study, not independent external validation. No guarantee against overfitting.')
(a.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
runs=[]
for width in protocol['widths']:
 for seed in protocol['seeds']:
  run=a.out/f'w{width}_s{seed}';runs.append(run)
  command=[sys.executable,str(ROOT/'heterogeneous_fedgan.py'),'--party-csvs',*paths,'--out',str(run),'--hidden',str(width),'--seed',str(seed),'--rounds','100']
  with (a.out/f'{run.name}.log').open('w') as log: subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
  print(f'Completed {run.name}',flush=True)
def evaluate(reference,runs,destination):
 subprocess.run([sys.executable,str(ROOT/'tools/evaluate_fedavg.py'),'--reference',str(reference),'--runs',*[str(r) for r in runs],'--exclude-sex','--out',str(destination)],check=True)
evaluate(a.out/'validation.csv',runs,a.out/'validation_metrics.csv')
m=pd.read_csv(a.out/'validation_metrics.csv');m=m[m.source!='real_repeat'].copy();m['width']=m.source.str.extract(r'w(\d+)').astype(int);m['score']=(m.mean_pair_tv+m.mean_numeric_ks)/2
scores=m.groupby('width').score.mean();winner=512 if scores[512]<.98*scores[256] else 256
(a.out/'selection.json').write_text(json.dumps(dict(selected_width=winner,validation_scores=scores.to_dict()),indent=2))
# Selection is persisted BEFORE the test data is evaluated. No test-based revision.
evaluate(a.out/'heldout.csv',runs,a.out/'test_metrics.csv')
t=pd.read_csv(a.out/'test_metrics.csv');t=t[t.source!='real_repeat'].copy();t['width']=t.source.str.extract(r'w(\d+)').astype(int)
summary=t.groupby(['width','action'])[['mean_pair_tv','mean_numeric_ks','duplicate_fraction']].agg(['mean','std']);summary.to_csv(a.out/'test_summary.csv')
report=f'''# Federated capacity comparison\n\nSelected width: {winner}, fixed using validation only.\n\nThree seeds per width; 100 rounds each; identical different-schema parties. Sex fields excluded from fidelity/selection, retained in generated records. No feature-specific rules added.\n\nValidation scores (lower better):\n{scores.to_string()}\n\nTest metrics, mean and standard deviation across three seeds:\n{summary.to_string()}\n\nAll six datasets and logs are retained. No best seed is selected. This is a controlled capacity test, not proof of generalization: historical data have been used before. Full tail/rare-combination/privacy audits remain necessary.\n'''
(a.out/'REPORT.md').write_text(report);print(report,flush=True)
