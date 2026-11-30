"""Inspect union coverage and finished outputs; does not access raw bank records."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import pandas as pd

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('runs',type=Path,nargs='+')
args=parser.parse_args()
for run in args.runs:
    report=json.loads((run/'report.json').read_text())
    schemas=[set(p['fields']) for p in report['partitions']]
    fields=set(report['generated_columns'])-{'action_taken'}
    assert set().union(*schemas)==fields
    frame=pd.read_csv(run/'synthetic.csv',dtype=str,keep_default_na=False)
    assert set(frame)==set(report['generated_columns'])
    assert len(frame)==report['settings']['rows']
    losses=pd.read_csv(run/'loss.csv')
    assert len(losses)==report['settings']['rounds']*len(schemas)
    assert losses[['g_loss','d_loss']].notna().all().all()
    covered=sum(any({a,b}<=s for s in schemas) for a,b in combinations(fields,2))
    summary=dict(run=run.name,rows=len(frame),columns=len(frame.columns),
                 client_predictor_counts=[len(s) for s in schemas],
                 all_predictor_pairs=len(fields)*(len(fields)-1)//2,
                 coobserved_pairs=covered,unobserved_pairs=len(fields)*(len(fields)-1)//2-covered,
                 elapsed_seconds=report['elapsed_seconds'],
                 synthetic_outcomes=frame.action_taken.value_counts().to_dict())
    (run/'schema_audit.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
