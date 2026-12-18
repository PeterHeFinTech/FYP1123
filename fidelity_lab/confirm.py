from full import *
res=[]
for seed in [44,45,46]:
    for name in ['../gan_trial','mixed']:
        d=read(f'{name}/s{seed}/synthetic.csv')
        r=det.calculate_detector(test,d,schema,3000,seed+100)
        res.append(r.assign(seed=seed,source=name))
        pd.concat(res).to_csv('confirm.csv',index=False)
        print(seed,name,r.auc.round(4).tolist(),flush=True)
