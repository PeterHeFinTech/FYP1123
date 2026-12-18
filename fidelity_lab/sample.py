"""Generate from trusted local checkpoints. No training files required."""
from extended import generate,here,torch
import argparse
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=int,choices=[44,45,46],default=44)
    p.add_argument('--draw',type=int,required=True)
    p.add_argument('--rows',type=int,default=10000)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.rows<1 or a.draw<0:p.error('Rows must be positive and seed nonnegative')
    torch.set_num_threads(1)
    vocab,w=torch.load(here/'mixed/heads.pt',map_location='cpu',weights_only=True)
    data=generate(a.model,vocab,{k:v.numpy() for k,v in w.items()},draw=a.draw,rows=a.rows)
    assert data.shape==(a.rows,99)
    data.to_csv(a.out,index=False,mode='x')
