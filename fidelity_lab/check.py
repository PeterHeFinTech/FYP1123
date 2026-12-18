from diagnose import *
from ablate import geo
p=Path(sys.argv[1])
rs=[]
for seed in [44,45,46]:
    d=read(p/f's{seed}/synthetic.csv')
    for block,cols in [('full',d.columns),('geo',geo),('applicant',[c for c in d if c.startswith(('applicant','co-applicant','derived_sex','derived_eth','derived_race'))])]:
        if seed!=44 and block!='full':continue
        r=detect(d[cols])
        print(seed,block,r.auc.tolist(),flush=True)
        rs.append(r.assign(seed=seed,block=block))
        pd.concat(rs).to_csv(p/'detector.csv',index=False)
