"""Reconstruct the exact cut state before each request, using only saved trajectories."""
import sys,numpy as np,pandas as pd
from pathlib import Path
out=Path(sys.argv[2]);base=Path(sys.argv[1])
rows=[]
for p in sorted(base.glob('*.npz')):
 with np.load(p) as a:
  r=a['r'];s=a['S'];y=a['Y'][:152]
  g=np.unique(r,return_inverse=True)[1];u=max(g)+1
  trace=a['trace'][:,:152];calls=a['calls'][:,:152]
  for k,method in enumerate(a['methods']):
   lo=np.zeros(len(y),int);hi=np.full(len(y),u)
   for j in range(24):
    q=trace[k,:,j];live=q>=0;G=g[q];one=y[np.arange(len(y)),q]
    inside=(G>=lo)&(G<hi)&live
    forced=live&~inside;early=forced&(lo<hi)
    empty=live&(lo==hi)
    lo=np.where(live&~one,np.maximum(G+1,lo),lo);hi=np.where(live&one,np.minimum(G,hi),hi)
    hit=(lo>hi)&live
    assert np.all((calls[k]==j+1)==hit) and not np.any(inside&hit)
    rows.append([p.stem,method,j+1,int(live.sum()),int(inside.sum()),int(early.sum()),int((early&hit).sum()),int(empty.sum()),int((empty&hit).sum())])
t=pd.DataFrame(rows,columns='block method query live pivots forced hit1 singleton hit2'.split())
assert (t.live==t.pivots+t.forced+t.singleton).all()
t.to_csv(out/'paths.csv.gz',index=False)
a=t.drop(columns=['block']).groupby(['method','query']).sum();a.to_csv(out/'query.csv')
b=a.reset_index();b=b[b['query']<=8].groupby('method').sum()
print(b.loc[['GateScope','Median','DK','NoEarly','FBI','EC2']])
print(a.loc['GateScope'].head(12))
