from diagnose import *
tract=[c for c in real if c.startswith('tract_')]
median='ffiec_msa_md_median_family_income'
geo=tract+[median,'county_code','derived_msa-md']
if __name__=='__main__':
    d=read('../gan_trial/s44/synthetic.csv')
    rows=[]
    for group,cols in [('median',[median]),('tract',tract),('geo',geo),('without_median',real.columns.drop(median)),('without_geo',real.columns.drop(geo)),('pricing',['interest_rate','loan_to_value_ratio','rate_spread','intro_rate_period']),('TSTR',['income','loan_amount','loan_type','loan_purpose'])]:
        r=detect(d[cols])
        print(group,r.auc.tolist(),flush=True)
        rows.append(r.assign(block=group))
        pd.concat(rows).to_csv('ablation.csv',index=False)
