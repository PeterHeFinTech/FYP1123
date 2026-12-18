from ablate import *
d=read('../gan_trial/s44/synthetic.csv')
n=schema['field_groups']['numeric_measurements']
a=[c for c in real if c.startswith(('applicant','co-applicant','derived_sex','derived_eth','derived_race'))]
l=[c for c in real if c not in n+geo+a]
rs=[]
for name,cols in [('applicant',a),('loan',l),('num',[c for c in n if c not in geo]),('costs',n[5:10]),('all_cat',a+l),('no_prices',a+l+['income','loan_amount','property_value'])]:
 r=detect(d[cols]);print(name,r.auc.tolist(),flush=True);rs.append(r.assign(block=name));pd.concat(rs).to_csv('blocks.csv',index=False)
