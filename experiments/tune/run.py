from gate import *
from test import manifest
import pandas as pd,time
def main(outdir):
 grid=[(),(3,),(4,),(5,),(6,),(7,),(8,),(3,6),(4,7),(5,7),(5,8),(6,8),(3,5,8),(4,6,8),(5,7,9),(5,6,7)]
 rows=[]
 for path in manifest():
  with np.load(path) as a:
   r,S,Y=a['r'],a['sh'],a['Y']; seed=int(path.stem.split('_')[1])
  calls={}
  for sch in grid:
   for tilt,tactic in [(0,'near'),(0,'last'),(.05,'near'),(.05,'risk'),(.10,'risk')]:
    name='-'.join(map(str,sch))+'_'+str(tilt)+'_'+tactic
    o,t=gates(r,S,Y,sch,tilt,tactic,24,seed)
    calls[name]=o
    rows.append([path.stem,name,np.maximum(17-o,0).mean()/15,*[(o<=b).mean() for b in (8,10,12,16)]])
  np.savez_compressed(outdir/path.name,**calls)
  print(path.name,flush=True)
 d=pd.DataFrame(rows,columns=['id','variant','area','d8','d10','d12','d16'])
 d.to_csv(outdir/'summary.csv',index=False)
 print(d.groupby('variant').mean(numeric_only=True).sort_values('area',ascending=False).head(12))
