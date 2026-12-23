import heads as h
import sys
original=h.specs
def specs(k):
 if k=='card':
  jobs=[]
  for i in range(1,7):
   status='PAY_'+str(0 if i==1 else i)
   jobs.append((f'BILL_AMT{i}code',f'{status} lim target' if i==1 else f'{status} BILL_AMT{i-1}band lim target'))
  for i in range(1,7):
   status='PAY_'+str(0 if i==1 else i)
   jobs.append((f'PAY_AMT{i}code',f'{status} BILL_AMT1band target lim' if i==1 else f'{status} PAY_AMT{i-1}band target lim'))
  return jobs
 if k=='bank':
  return [('bal','target housing loan ageband'),('marital','ageband job target'),('month','contact housing target poutcome'),('day','month contact target')]
 return [('loan_amount','loan_purpose action_taken lien_status inc loan_type'),('prop','amt ltv lien_status loan_purpose action_taken'),('aus-1','open-end_line_of_credit loan_type action_taken loan_purpose')]
h.specs=specs
for k in sys.argv[1:]:
 h.generate(k,'v2')
