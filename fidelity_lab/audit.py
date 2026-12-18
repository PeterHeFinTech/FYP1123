from full import *
from ablate import geo
def fp(d):
    z=d[real.columns].copy()
    for c in z:
        v=pd.to_numeric(z[c],errors='coerce')
        z[c]=z[c].where(v.isna(),v.astype(str))
    return pd.util.hash_pandas_object(z,index=False)
h=fp(train)
def audit(d,name,seed):
    t=fp(d)
    x=pd.to_numeric(d.loan_to_value_ratio,errors='coerce').dropna()
    y=pd.to_numeric(d.interest_rate,errors='coerce').dropna()
    valid=d.census_tract.str.len()==11
    c=d[valid]
    return dict(name=name,seed=seed,copies=t.isin(h).mean(),duplicates=t.duplicated().mean(),
        county_disagreement=(c.census_tract.str[:5]!=c.county_code).mean(),
        fractional_ltv=(x!=x.round()).mean(),fractional_rate_grid=(y*8!=(y*8).round()).mean(),
        geo_income_levels=d.ffiec_msa_md_median_family_income.nunique(),
        reported_interest_denied=pd.to_numeric(d.loc[d.action_taken=='3','interest_rate'],errors='coerce').notna().mean())
rows=[audit(val,'real_validation',0)]
for name in ['../gan_trial','structured','pricing_model','mixed']:
    for seed in [44,45,46]:
        d=read(f'{name}/s{seed}/synthetic.csv')
        rows.append(audit(d,name,seed))
df=pd.DataFrame(rows)
df.to_csv('audit.csv',index=False)
print(df.groupby('name').mean().T.to_string())
