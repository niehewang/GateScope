from pathlib import Path
import hashlib,numpy as np,pandas as pd,time
from controls import search
import cert
class Stop(Exception): pass
def budgeted(r,row,prefix,order,w):
 tr=[];left=-np.inf;right=np.inf
 def ask(idx):
  nonlocal left,right
  j=int(order[idx])
  if j not in tr:
   tr.append(j)
   if row[j]:right=min(right,r[j])
   else:left=max(left,r[j])
   if left>=right or len(tr)==24:raise Stop
  return int(row[j])
 try:
  for i in prefix:
   if i>=0:ask(int(i))
  cert.query(len(r),w,ask)
  # No proof outside the promise. Fill the remaining budget near the surviving boundary.
  lo=np.searchsorted(r[order],left,side='right')
  hi=np.searchsorted(r[order],right,side='left')
  for i in np.argsort(abs(np.arange(len(r))-(lo+hi-1)/2),kind='stable'):
   ask(i)
 except Stop:pass
 return (len(tr) if left>=right else 25),tr+[-1]*(24-len(tr))
variants={'Own':('own',8,.85),'Greedy':('greedy',8,.85),'Split':('split',8,.85),'Fixed':('fixed',8,.85),'One':('joint',1,.85),'Four':('joint',4,.85),'Half':('joint',8,.425),'Double':('joint',8,1.7)}
def evaluate(d,seed):
 r,S,Y=[d[k] for k in ('r','S','Y')]
 calls=[];traces=[];elapsed=[]
 for key,(mode,h,rho) in variants.items():
  start=time.perf_counter()
  o,t=search(r,S[:h],Y,rho,.22,1,24,seed,mode,3)
  elapsed.append(time.perf_counter()-start)
  assert np.all((t>=0).sum(1)==np.minimum(24,o))
  z=np.sort(t);assert not ((z[:,1:]==z[:,:-1])&(z[:,1:]>=0)).any()
  bits=np.take_along_axis(Y,t,1)
  hi=np.minimum.accumulate(np.where((t>=0)&bits,r[t],np.inf),axis=1)
  lo=np.maximum.accumulate(np.where((t>=0)&~bits,r[t],-np.inf),axis=1)
  assert np.array_equal((lo<hi).sum(1)+1,o)
  calls.append(o);traces.append(t)
 names=list(variants)
 order=np.argsort(r,kind='stable');inv=np.argsort(order)
 base=d['trace'][-1,:,:4]
 for w,k in [(1,0),(2,0),(4,0),(2,4)]:
  start=time.perf_counter()
  pairs=[budgeted(r,y,[inv[i] for i in v[:k] if i>=0],order,w) for y,v in zip(Y,base)]
  o,t=map(np.asarray,zip(*pairs))
  elapsed.append(time.perf_counter()-start)
  names.append('Hybrid' if k else 'Cert'+str(w))
  assert (np.minimum(o,24)==(t>=0).sum(1)).all()
  z=np.sort(t);assert not ((z[:,1:]==z[:,:-1])&(z[:,1:]>=0)).any()
  bits=np.take_along_axis(Y,t,1)
  hi=np.minimum.accumulate(np.where((t>=0)&bits,r[t],np.inf),axis=1)
  lo=np.maximum.accumulate(np.where((t>=0)&~bits,r[t],-np.inf),axis=1)
  assert np.array_equal((lo<hi).sum(1)+1,o)
  calls.append(o);traces.append(t)
 return dict(methods=names,calls=np.array(calls,dtype='int16'),trace=np.array(traces,dtype='int16'),seconds=elapsed)
def main(outdir):
 root=Path(__file__).parent
 lines=(root/'manifest.csv').read_text().splitlines();assert len(set(lines))==len(lines)==306
 frames=[]
 for j,line in enumerate(lines):
  name,h=line.split(',')
  path=root.parent/'main'/'out'/name
  assert hashlib.sha256(path.read_bytes()).hexdigest()==h
  with np.load(path) as a:
   res=evaluate(a,int(name.split('_')[2]))
   assert np.all(res['calls'][:,~a['visible']]==25)
   assert res['calls'].shape==(12,190)
   np.savez_compressed(outdir/name,**res)
   frames.append(pd.DataFrame(dict(id=path.stem,row=np.arange(190),**dict(zip(res['methods'],res['calls'])))))
  if j%20==0:print(j,name,flush=True)
 f=pd.concat(frames,ignore_index=True);f.to_csv(outdir/'paired.csv.gz',index=False)
 print(((17-f[f.row<152][list(variants)]).clip(lower=0)/15).mean())
