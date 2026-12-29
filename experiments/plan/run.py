from planner import *
from test import manifest
import pandas as pd
def main(outdir):
 rows=[]
 for path in manifest():
  with np.load(path) as a:r,S,Y=a['r'],a['sh'],a['Y']
  seed=int(path.stem.split('_')[1]);calls={}
  grid=[(rho,width,shift,'joint') for rho in (.42,.65,.85) for width in (.10,.22) for shift in (0.,1.)]+[(.65,.22,1.,'mid'),(.65,.22,1.,'near')]
  for rho,width,shift,mode in grid:
   name=f'{rho}_{width}_{shift}_{mode}'
   o,t=search(r,S,Y,rho,width,shift,24,seed,mode)
   calls[name]=o
   rows.append([path.stem,name,np.maximum(17-o,0).mean()/15,*[(o<=b).mean() for b in (5,8,10,12,16)]])
  np.savez_compressed(outdir/path.name,**calls)
  print(path.name,flush=True)
 d=pd.DataFrame(rows,columns=['id','variant','area','d5','d8','d10','d12','d16'])
 d.to_csv(outdir/'summary.csv',index=False)
 print(d.groupby('variant').mean(numeric_only=True).sort_values('area',ascending=False).round(4).to_string())
