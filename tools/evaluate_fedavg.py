"""Evaluate generated records against held-out real data without fitting the generator."""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedavg_gan import LABEL, NUMERIC

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument("--runs", type=Path, nargs="+", required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--schema-report", type=Path, help="Heterogeneous run report; stratify pairs by co-observation")
parser.add_argument("--exclude-sex", action="store_true", help="Exclude all sex fields from fidelity metrics")
args = parser.parse_args()
schemas = ([set(p["fields"]) for p in json.loads(args.schema_report.read_text())["partitions"]]
           if args.schema_report else None)
read = lambda path: pd.read_csv(path, dtype=str, keep_default_na=False)
real = read(args.reference)
sources = {path.name: read(path/"synthetic.csv") for path in args.runs}
assert all(set(frame) == set(real) for frame in sources.values())
rows = []
for action, reference in real.groupby(LABEL):
    n = min(1000, len(reference)//2, *(len(f[f[LABEL].eq(action)]) for f in sources.values()))
    if n < 2:
        continue
    shuffled = reference.sample(frac=1,random_state=42)
    frames = {"real_repeat": shuffled.iloc[n:2*n],
              **{name: frame[frame[LABEL].eq(action)].sample(n,random_state=42) for name,frame in sources.items()}}
    frames["reference"] = shuffled.iloc[:n]
    encoded = {}
    numeric_gaps = {name: [] for name in frames}
    for column in real.columns.drop(LABEL):
        if args.exclude_sex and "sex" in column:
            continue
        joined = pd.concat([frame[column] for frame in frames.values()],ignore_index=True)
        if column in NUMERIC or column.startswith("tract_"):
            values = pd.to_numeric(joined,errors="coerce")
            bins = pd.to_numeric(reference[column],errors="coerce").dropna().quantile([.25,.5,.75]).dropna().unique()
            joined = joined.where(values.isna(), np.searchsorted(bins,values).astype(str))
            ref_values = pd.to_numeric(frames["reference"][column],errors="coerce").dropna()
            for name,frame in frames.items():
                candidate = pd.to_numeric(frame[column],errors="coerce").dropna()
                if len(ref_values) and len(candidate):
                    numeric_gaps[name].append(ks_2samp(ref_values,candidate).statistic)
        encoded[column] = pd.factorize(joined)[0].reshape(len(frames),n)
    gaps = {name:[] for name in frames}
    observed_gaps = {name:[] for name in frames}
    unobserved_gaps = {name:[] for name in frames}
    for left,right in combinations(encoded,2):
        keys = encoded[left]*(encoded[right].max()+1)+encoded[right]
        if len(np.unique(keys[-1]))<2:
            continue
        support = int(keys.max())+1
        ref_counts = np.bincount(keys[-1],minlength=support)
        for name,values in zip(frames,keys):
            gap = np.abs(np.bincount(values,minlength=support)-ref_counts).sum()/(2*n)
            gaps[name].append(gap)
            if schemas is not None:
                group = observed_gaps if any({left,right} <= s for s in schemas) else unobserved_gaps
                group[name].append(gap)
    for name in sources.keys() | {"real_repeat"}:
        frame = reference if name=="real_repeat" else sources[name][sources[name][LABEL].eq(action)]
        months = pd.to_numeric(frame.loan_term,errors="coerce").dropna()
        conflicts = (frame.applicant_sex.eq("1") & frame.derived_sex.eq("Female")) | (frame.applicant_sex.eq("2") & frame.derived_sex.eq("Male"))
        rows.append(dict(source=name,action=action,sample_rows=n,
                         mean_pair_tv=np.mean(gaps[name]),
                         observed_pair_count=len(observed_gaps[name]),
                         unobserved_pair_count=len(unobserved_gaps[name]),
                         observed_pair_tv=np.mean(observed_gaps[name]) if observed_gaps[name] else np.nan,
                         unobserved_pair_tv=np.mean(unobserved_gaps[name]) if unobserved_gaps[name] else np.nan,
                         mean_numeric_ks=np.mean(numeric_gaps[name]),
                         duplicate_fraction=frame.duplicated().mean(),sex_conflict=conflicts.mean(),
                         fractional_term=(months%1!=0).mean(),
                         specific_denial_reason=frame["denial_reason-1"].isin([str(i) for i in range(1,10)]).mean(),
                         denial_reason_10=frame["denial_reason-1"].eq("10").mean()))
args.out.parent.mkdir(parents=True,exist_ok=True)
result = pd.DataFrame(rows)
if args.exclude_sex:
    result = result.drop(columns=["sex_conflict"])
result.to_csv(args.out,index=False)
print(result.round(4).to_string(index=False))
