"""Descriptive consistency diagnostics; these checks do not enter training."""
import argparse
from pathlib import Path
import pandas as pd
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("files", nargs="+",type=Path)
parser.add_argument("--out",required=True,type=Path)
args=parser.parse_args()
rows=[]
for path in args.files:
    frame=pd.read_csv(path,dtype=str,keep_default_na=False)
    conflict=((frame.applicant_sex.eq("1") & frame.derived_sex.eq("Female")) |
              (frame.applicant_sex.eq("2") & frame.derived_sex.eq("Male")))
    originated=frame[frame.action_taken.eq("1")]
    denied=frame[frame.action_taken.eq("3")]
    months=pd.to_numeric(frame.loan_term,errors="coerce").dropna()
    regional="ffiec_msa_md_median_family_income"
    rows.append(dict(source=str(path),sex_conflict=conflict.mean(),
        originated_specific_denial=originated["denial_reason-1"].isin([str(i) for i in range(1,10)]).mean(),
        denied_reason_10=denied["denial_reason-1"].eq("10").mean(),
        fractional_term=(months%1!=0).mean(),
        regional_unique=frame[regional].nunique(),
        median_values_per_tract=frame.groupby("census_tract")[regional].nunique().median()))
result=pd.DataFrame(rows)
result.to_csv(args.out,index=False)
print(result.to_string(index=False))
