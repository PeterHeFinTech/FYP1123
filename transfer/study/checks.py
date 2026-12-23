from diag import *
chosen={'card':'v5','bank':'v3','hmda':'v2'}
def details(k,d):
 f=lambda c:pd.to_numeric(d[c],errors='coerce')
 if k=='hmda':
  return {'median absolute LTV gap (points)':np.nanmedian(abs(f('loan_amount')/f('property_value')*100-f('loan_to_value_ratio'))),'property missing':f('property_value').isna().mean(),'loan above 500k':(f('loan_amount')>500000).mean()}
 if k=='card':
  return {'BILL_AMT5/6 rank correlation':f('BILL_AMT5').corr(f('BILL_AMT6'),method='spearman'),'BILL_AMT6 zero':(f('BILL_AMT6')==0).mean(),'max BILL_AMT1':f('BILL_AMT1').max()}
 return {'balance zero':(f('balance')==0).mean(),'unknown contact in May':(d.loc[d.month=='may','contact']=='unknown').mean(),'maximum balance':f('balance').max()}
if __name__=='__main__':
 rows=[]
 for k,v in chosen.items():
  ref,orig,cols,num=load(k)
  f=read(f'{k}_{v}.csv')
  assert (orig['target' if k!='hmda' else 'action_taken']==f['target' if k!='hmda' else 'action_taken']).all()
  for name,d in [('validation',ref),('base',orig),('new',f)]:
   for metric,val in details(k,d).items():rows.append([k,metric,name,val])
 df=pd.DataFrame(rows,columns=['dataset','metric','source','value']).pivot(index=['dataset','metric'],columns='source',values='value')
 df.to_csv('patterns.csv')
 print(df.to_string())
 for k,v in chosen.items():diagnose(k,'_'+v)
