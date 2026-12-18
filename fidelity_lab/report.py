import pandas as pd
from pathlib import Path
metrics=['auc','balanced_accuracy','denied_recall','approved_recall']
results=[]
for mode in ['full','reduced']:
    for source in ['gan_trial','mixed']:
        df=pd.read_csv(f'{source}_heldout_{mode}.csv')
        if source=='mixed':df=df.query("source!='real_train'")
        df['method']=df.source.map({'real_train':'Real','synthetic_train':source})
        results.append(df)
r=pd.concat(results)
r.to_csv('paired_tstr.csv',index=False)
summary=r.groupby(['features_used','model','method'])[metrics].mean()
print(summary.round(5).to_string())
print(pd.read_csv('confirm.csv').query("comparison=='real_vs_synthetic'").groupby(['model','source']).auc.mean())
doc=Path('REPORT.md')
with doc.open('w') as f:
    f.write('''# HMDA fidelity and predictive utility

## Evaluation

The 2024 Delaware split uses 22,032 training, 5,084 validation and 6,780 test applications. The existing stratified seed 1130 split was reconstructed and verified against both saved real evaluation files. Each arm trained on 10,000 rows per seed. The complete real training rows are used only in the public simulation benchmark. No bank gains additional columns in training. Actions 1 and 2 count as approved and 3 as denied. The discriminator used in training is separate from the independent random forest detector. The detector scores distinguishability, where chance is 0.5.

The initial TSTR benchmark uses the repository's 91 predictors. Excluded fields are action_taken, lei, census_tract, purchaser_type and four denial reasons. A second 74-field sensitivity check removes pricing, fees, HOEPA status, introductory and penalty terms, underwriting system codes and credit score types. Both include every eligible column in their respective protocols. Neither is a verified application-time feature set. The 91-field task has important outcome proxies. No denied application has a numeric interest rate in the raw data.

## Mean TSTR on the real holdout

The previous model is gan_trial. The candidate is mixed. The rows below average seeds 44, 45 and 46. The same two classifier configurations and same test rows were used for each comparison.

| Fields | Classifier | Training source | AUC | Balanced accuracy | Denied recall | Approved recall |
|---|---|---|---:|---:|---:|---:|
''')
    for key,row in summary.sort_index(ascending=[False,True,True]).iterrows():
        f.write('| '+' | '.join(list(map(str,key))+[f'{v:.5f}' for v in row])+' |\n')
    f.write('''
## Detector

The earlier report samples 3,000 rows per source from the full population and each synthetic dataset. That population includes training records. Confirmation instead uses a real reference drawn only from the test partition and changes the detector split seeds to 144–146. Scores below average three runs.

| Real reference | Old RF AUC | New RF AUC | Real vs real |
|---|---:|---:|---:|
''')
    def auc(d,k='real_vs_synthetic'):
        return d.query('model=="random_forest" and comparison==@k').auc.mean()
    b=pd.read_csv('baseline.csv')
    m=pd.read_csv('mixed/detector.csv').query("block=='full'")
    c=pd.read_csv('confirm.csv')
    assert len(c)==24
    for name,x,y in [('Full population',b,m),('Held-out real',c[c.source=='../gan_trial'],c[c.source=='mixed'])]:
        f.write(f"| {name} | {auc(x):.5f} | {auc(y):.5f} | {auc(x,'real_vs_real'):.5f} |\n")
    f.write('''
## Model and limitations

The original three-client architecture, base generator weights, private discriminators and owner-weighted aggregation are preserved. A second training phase fits additional conditional categorical output heads for the sampling decoder. These are separate from adversarial training. Each participating client fits local softmax updates for fields it owns. The coordinator averages those parameters by client size across owners over 40 rounds. The decoder uses generated parent fields to sample related outputs, including tract attributes, demographic combinations, reporting patterns and discretized prices. The application decision conditions some heads. Parent sets and bins were chosen manually. No test rows are used to fit these parameters. The additional heads require per-field vocabularies and model updates, which can leak information about uncommon categories. This simulation has no formal privacy guarantee.

Validation screened three variants. The first left fees unchanged. The next used coarse price bins, which created unrealistic value grids. The final version distinguishes common point values from fractional values. The full-population detector was inspected during development, and the historical test split has been used in previous work. Results are exploratory. Some auxiliary logistic detectors reached their iteration limit. The random forest comparisons do not depend on their convergence. No exact training copies or duplicate complete synthetic rows were found after normalizing numeric strings. That check does not replace a privacy audit.

## Sampling

Keep the sibling gan_trial directory with its code, reports and checkpoints. From fidelity_lab run the following command with a new output filename.

```bash
python3 sample.py --model 44 --draw 2027 --rows 10000 --out new_samples.csv
```

The final decoder weights are mixed/heads.pt. The original GAN checkpoint alone does not produce the improved data. The sample command has reproduced the seed 44 dataset byte for byte. Training uses extended.py and pricing.py. Run full.py with the dataset directory and split name to repeat TSTR, and use confirm.py to repeat the detector confirmation. Those evaluation scripts expect the local FYP1123 repository in ~/Documents.
''')
