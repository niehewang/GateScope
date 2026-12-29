from pathlib import Path
import numpy as np,pandas as pd,sys
def main(parent,dest):
 out=[]
 for p in sorted(Path(parent).glob("*.npz")):
  with np.load(p) as a:
   y=a['Y'][:152];cs=a['calls'][:,:152]; names=a['methods']
   _,ix,inv=np.unique(y,axis=0,return_index=True,return_inverse=True)
   assert np.all(cs[:,ix[inv]]==cs)
   m=np.maximum(17-cs[:,ix],0).mean(1)/15
   out.append([p.stem,len(ix),*m])
 d=pd.DataFrame(out,columns=['id','n',*names]);assert len(d)==306 and d.n.sum()==40940
 print(d.n.sum(),d[['GateScope','FBI','DK','EC2']].mean())
 d.to_csv(Path(dest)/'unique.csv',index=False)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
