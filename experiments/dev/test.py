from policy import *
from model import project
from itertools import product
def tests():
 r=np.array([.1,.2,.2,.4])
 for y in product([0,1],repeat=4):
  a=np.asarray(y)
  assert contradict(r,a)==(not any(np.array_equal(a,r>=v) for v in [*r,1]))
 assert contradict(r,np.array([0,1,0,1])) and not contradict(r,np.array([0,1,1,1]))
 for n in [8,15,40,256]:
  r=np.arange(n,dtype=float)/n
  Y=np.array([r>=e for e in np.r_[r,1.]])
  inv=Y[1:-1].copy()
  for i in range(n-1):inv[i,i:i+2]=[True,False]
  o,t=policy(r,np.stack([r,r[::-1]]),np.vstack([Y,inv]),'guard',min(14,n))
  assert min(o[:n+1])>min(14,n) and max(o[n+1:])<=np.ceil(np.log2(n+1))+2
 for method in ['guard','fast','fbi','random','tail','soft','gini','disagree','qbc','local','dispersion']:
  r=np.arange(8,dtype=float)//2
  Y=np.array(list(product([False,True],repeat=8)))
  out,trace=policy(r,np.stack([r,r[::-1]]),Y,method,8)
  for y,t,o in zip(Y,trace,out):
   ix=t[t>=0];assert len(ix)==len(set(ix))==min(o,8)
   assert (o<=8)==any(y[i] and not y[j] and r[i]<=r[j] for i in ix for j in ix)
   if o<=8:assert not contradict(r[ix[:-1]],y[ix[:-1]])
 print('Independent enumeration of thresholds, tie conflicts, nulls, adjacent swaps, counts and exact first-witness checks succeeded.')
if __name__=='__main__':
 tests()
 for p in ['groovy','kafka','zeppelin']:
  print(p,project(p,31)[0].shape)
