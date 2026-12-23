import heads as h
def specs(k):
 jobs=[]
 for i in range(1,7):
  status='PAY_'+str(0 if i==1 else i)
  jobs.append((f'BILL_AMT{i}code',f'{status} target lim' if i==1 else f'{status} BILL_AMT{i-1}band target lim'))
 for i in range(1,7):
  jobs.append((f'PAY_AMT{i}code',f'BILL_AMT{i}band target PAY_0 lim' if i==1 else f'BILL_AMT{i}band target PAY_AMT{i-1}band lim'))
 return jobs
h.specs=specs
h.generate('card','v4')
