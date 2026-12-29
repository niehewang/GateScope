"""Independent reconstruction from the committed scores, not the search implementation."""
from pathlib import Path
import numpy as np, pandas as pd, hashlib, json, sys
def check(r,y,trace,times):
 # sort positives and passes, compute first rank conflicts using all previous observations
 lengths=(trace!=-1).sum(axis=-1)
 assert np.all(lengths==np.minimum(times,trace.shape[-1]))
 live=trace>=0
 assert ((trace>=-1)&(trace<len(r))).all() and (live==(np.arange(trace.shape[-1])<lengths[...,None])).all()
 s=np.sort(trace,axis=-1)
 assert not np.any((s[...,1:]==s[...,:-1])&(s[...,1:]>=0))
 first=np.full_like(times,trace.shape[-1]+1)
 for j in range(1,trace.shape[-1]):
  p=trace[...,j,None]
  others=trace[...,:j]
  a=y[np.arange(len(y))[None,:,None],p]
  b=y[np.arange(len(y))[None,:,None],others]
  mismatch=((a&~b&(r[p]<=r[others]))|(~a&b&(r[p]>=r[others]))).any(-1)
  first[(p[...,0]>=0)&mismatch]=np.minimum(first[(p[...,0]>=0)&mismatch],j+1)
 assert np.array_equal(first,times)
def tests():
 r=np.array([.1,.2,.2,.8])
 y=np.array([[False,True,False,True],[True,False,False,True],[False,True,True,True]])
 t=np.array([[[0,1,2,-1],[0,1,-1,-1],[0,1,2,3]]])
 calls=np.array([[3,2,5]])
 check(r,y,t,calls)
 for bug in ('time','dup','label','bounds'):
  z=t.copy();w=y.copy();a=calls.copy()
  if bug=='time':a[0,0]+=1
  elif bug=='dup':z[0,0,1]=0
  elif bug=='label':w[0,1]=False
  else:z[0,2,0]=8
  try:check(r,w,z,a)
  except AssertionError:continue
  raise AssertionError(bug+' was not detected')
 print('Controls passed: null, equal-score conflict, inversion, bad time, duplicate, bad label, bounds.')
def verify(path,digest,n):
 files=sorted(path.glob('*.npz'));assert len(files)==n
 ctr=0
 for p in files:
  assert digest[p.name]==hashlib.sha256(p.read_bytes()).hexdigest()
  with np.load(p,allow_pickle=False) as a:
   y=a['Y'];s=a['scores'];t=a['th'];r=a['r'];tr=a['trace'];calls=a['calls']
   assert y.shape==(190,128) and tr.shape==(14,190,24)
   assert np.array_equal(y,(s[:,None,:]>=t[:,:,None]).reshape(y.shape))
   assert not (set(a['ids'])&(set(a['cal'])|set(a['train'])))
   assert np.array_equal(np.stack([(y!=(r>=v)).any(1) for v in np.r_[r,np.inf]]).all(0),a['visible'])
   assert not a['visible'][-38:].any()
   check(r,y,tr,calls)
   ctr+=int((tr>=0).sum())
 print('Files, decisions and individual query events',n,n*14*190,ctr)
if __name__=='__main__':
 tests()
 if len(sys.argv)>1:
  path=Path(sys.argv[1]);digest=json.loads((path/'receipt.json').read_text())['outputs']
  verify(path/'out',digest,int(sys.argv[2]))
