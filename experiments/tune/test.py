from gate import *
from itertools import product
from pathlib import Path
import hashlib
def manifest():
 home=Path(__file__).parent
 for line in (home/'manifest.csv').read_text().splitlines():
  f,sha=line.split(',');p=home.parent/'dev'/'out'/f
  assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
  yield p
if __name__=='__main__':
 assert len(list(manifest()))==6
 for n in range(3,12):
  Y=np.array(list(product([False,True],repeat=n)))
  r=np.arange(n)
  for a,b,c in [((),0,'near'),((3,5),0,'last'),((4,7),.05,'risk')]:
   z,t=gates(r,np.array([r,r[::-1]]),Y,a,b,c,n)
   for y,i,o in zip(Y,t,z):
    j=i[i>=0];assert len(j)==len(set(j))==min(n,o)
    p=np.flatnonzero(y);q=np.flatnonzero(~y)
    w=max(0,q.max(initial=-1)-p.min(initial=n))
    assert (w>0)==(o<=n)
    if w and b==0:assert o<=np.ceil(np.log2(n+1))+len(a)+2*w
    assert (o>n) or any(not y[h] and y[l] and l<h for h in j for l in j)
 print('Input manifests, exhaustively enumerated one-bit witnesses, null and deadline on 3..11 positions verified.')
