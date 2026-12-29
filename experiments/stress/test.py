from run import *
import itertools
assert len(list(sources()))==34
assert local(np.array([0,1,0,1]),1)[2]==1
assert not local(np.array([0,0,1,1]),1)[2]
assert cert.bound(1,5)==0 and cert.bound(2,30)==2
try:cert.query(5,1,lambda i:3)
except ValueError:pass
else:raise ValueError('invalid bit accepted')
assert cert._optimal(2,[(1,0)])==2
assert cert._optimal(3,[])==0
for n in [4,12]:
 r=np.arange(n)/n
 Y=np.stack([r>=.5,r<.5])
 for k in methods:
  o,t=method(dict(r=r,S=np.array([r,r]),Y=Y,labels=Y[0],q=r[:,None]),k,137,n)
  assert o[0]==n+1 and o[1]<=n
print('Verified all inputs, legal and invalid bits, witness and no witness, DP trivial optima, method count bounds.')
