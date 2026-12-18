"""Training-time quantization for continuous pricing heads. No real rows at inference."""
import numpy as np,pandas as pd
price=['interest_rate','rate_spread','total_loan_costs','total_points_and_fees','origination_charges','discount_points','lender_credits']
cost=price[2:]
def setup(parents):
    parents.update({'reporting':['action_taken','open-end_line_of_credit','business_or_commercial_purpose','lien_status'],
        'rate_bin':['action_taken','lien_status','open-end_line_of_credit','loan_purpose'],
        'spread_bin':['rate_group','lien_status','loan_type'],
        'total_bin':['amount_group','lien_status','loan_type'],
        'orig_bin':['total_group','loan_type'],
        'discount_bin':['orig_group','loan_type'],
        'credits_bin':['total_group','loan_type'],
        'points_bin':['loan_type'],
        'ltv_bin':['loan_type','loan_purpose','lien_status','action_taken']})

def encode_numeric(d):
    if not set(price)<=set(d):return
    numeric=lambda c:pd.to_numeric(d[c],errors='coerce')
    codes={'NA':'N','Exempt':'E','':'B'}
    d['reporting']=d[price].apply(lambda x:x.where(pd.to_numeric(x,errors='coerce').isna(),'V').replace(codes)).agg(''.join,axis=1)
    d['amount_group']=np.floor(np.arcsinh(numeric('loan_amount')/100000)*3).clip(0,12).fillna(0).astype(int).astype(str)
    for c,key in zip(price+['loan_to_value_ratio'],['rate','spread','total','points','orig','discount','credits','ltv']):
        x=numeric(c)
        if key in ['total','orig','points','discount','credits']:
            q=np.round(np.arcsinh(x/50)*10)
        else:q=np.round(x*{'rate':8,'spread':20,'ltv':1}[key])
        d[key+'_bin']=q.fillna(-999999).astype(int).astype(str)
        if key in ['total','orig','rate']:
            d[key+'_group']=(q.fillna(-999999)//8).astype(int).astype(str)
def output(d,rng):
    # Status and amount are separate latent tokens. Draw inside the learned bin.
    for j,(c,key) in enumerate(zip(price+['loan_to_value_ratio'],['rate','spread','total','points','orig','discount','credits','ltv'])):
        q=d[key+'_bin'].astype(int).to_numpy()
        valid=q!=-999999
        if key in ['total','orig','points','discount','credits']:
            x=np.round(50*np.sinh((np.where(valid,q,0)+rng.uniform(-.5,.5,len(d))*(q!=0))/10),2)
        elif key=='rate': x=q/8
        elif key=='spread':x=np.round((q+rng.uniform(-.5,.5,len(d)))/20,3)
        else:x=q.astype(float)
        if c in price:
            status=d.reporting.str[j]
            for k,v in [('N','NA'),('E','Exempt'),('B','')]:d.loc[status==k,c]=v
            valid &= status.eq('V').to_numpy()
        else:valid &=pd.to_numeric(d[c],errors='coerce').notna().to_numpy()
        d.loc[valid,c]=x[valid].astype(str)
