from planner import *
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
 from itertools import product
 rng=np.random.default_rng(1157)
 for n in range(3,10):
  r=np.arange(n,dtype=float)//2
  Y=np.array(list(product([False,True],repeat=n)))
  z,t=search(r,np.stack([r,r[::-1]]),Y,B=n)
  for y,i,o in zip(Y,t,z):
   j=i[i>=0];assert len(j)==len(set(j))==min(n,o)
   assert (o>n)==any(np.array_equal(y,r>=v) for v in [*r,n])
   assert (o>n) or any(not y[h] and y[l] and r[l]<=r[h] for h in j for l in j)
 for case in range(60):
  g=np.array([0,1,2,3,3,4,5,6]);w=rng.dirichlet(np.ones(7));P=rng.random((7,8))
  pivots=np.array([2,3,4,5]);av=np.array([True,False,True,True,True,True,False,True])
  pred=two(P,w,g,2,5,av,pivots)
  for p,val in zip(pivots,pred):
   ex=0
   for y in [0,1]:
    ways=[]
    for q in np.flatnonzero(av):
     if p==q:continue
     mass=0
     for a in [0,1]:
      if not any((g[p]>=t)==y and (g[q]>=t)==a for t in range(2,6)):
       mass+=w@((P[:,p] if y else 1-P[:,p])*(P[:,q] if a else 1-P[:,q]))
     ways.append(mass)
    ex+=max(ways)
   assert abs(ex-val)<1.e-9
 print('60 independent posterior continuations x 4 pivots, all binary strings n=3..9 with tied scores, count conservation and six frozen input hashes passed.')
