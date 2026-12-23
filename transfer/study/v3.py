import heads as h
import sys
orig=h.specs
def specs(k):
 if k=='card':
  return [(f'BILL_AMT{i}code', 'PAY_0 lim target' if i==1 else f'PAY_{i} BILL_AMT{i-1}band target lim') for i in range(1,7)]
 if k=='bank':
  return [('bal','target housing loan ageband'),('marital','ageband job target'),('month','contact housing target poutcome'),('day','month contact target'),('campaign','month contact target')]
 return [('loan_amount','loan_purpose action_taken lien_status inc loan_type'),('prop','amt ltv lien_status loan_purpose action_taken'),('aus-1','open-end_line_of_credit loan_type action_taken loan_purpose'),('income','amt action_taken loan_purpose applicant_age')]
h.specs=specs
for k in sys.argv[1:]:h.generate(k,'v3')
