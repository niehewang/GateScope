from pathlib import Path
import numpy as np,pandas as pd
from algorithms import methods,method
import cert,hashlib
def sources():
 home=Path(__file__).parent
 for line in (home/'manifest.csv').read_text().splitlines():
  f,h=line.split(',');p=home.parent/'main'/'out'/f
  assert hashlib.sha256(p.read_bytes()).hexdigest()==h
  yield p
def local(row,w):
 assert np.isin(row,[0,1]).all()
 row=np.asarray(row,dtype=bool)
 seen=[]
 def ask(i):
  assert 0<=i<len(row) and i not in seen
  seen.append(i)
  return int(row[i])
 q=cert.query(len(row),w,ask)
 assert len(seen)<=cert.bound(len(row),w)
 p=np.flatnonzero(row);z=np.flatnonzero(~row)
 span=max(0,int(z.max(initial=-1)-p.min(initial=len(row))))
 if q:
  assert q[0] in seen and q[1] in seen and q[0]<q[1] and row[q[0]]>row[q[1]]
 assert span>w or (span>0)==bool(q)
 return span,len(seen),int(bool(q)),','.join(map(str,seen))
def evaluate(key,d,condition,outdir):
 y=d['Y'];r=d['r'];n=len(r)
 visible=np.max(np.where(~y,r,-np.inf),axis=1)>=np.min(np.where(y,r,np.inf),axis=1)
 results={};traces=[]
 for algo in methods:
  o,t=method(d,algo,137,24)
  assert not np.any((o<=24)&~visible)
  ix=np.where(t>=0,t,0);v=r[ix];bit=np.take_along_axis(y,ix,axis=1)
  lo=np.maximum.accumulate(np.where((t>=0)&~bit,v,-np.inf),axis=1)
  hi=np.minimum.accumulate(np.where((t>=0)&bit,v,np.inf),axis=1)
  assert np.array_equal((lo<hi).sum(1)+1,o)
  results[algo]=o;traces.append(t)
 np.savez_compressed(outdir/(key+'_'+str(n)+'.npz'),methods=methods,Y=y,trace=np.array(traces,dtype='int16'),condition=condition)
 return pd.DataFrame(dict(id=key,condition=condition,visible=visible,pool=n,**results))
def main(outdir):
 print('GRID START',flush=True)
 h=cert.validate();pd.DataFrame(h).to_csv(outdir/'exact.csv',index=False)
 assert len(h)==55
 stats=[]
 for n in [16,31,64,128,257,512]:
  for w in sorted(set(min(n-1,v) for v in [1,2,4,8,16,32,64])):
   worst=max(local(np.arange(n)>=k,w)[1] for k in range(n+1))
   stats.append([n,w,cert.lower(n,w),cert.bound(n,w),worst])
 pd.DataFrame(stats,columns=['n','w','lower','upper','observed_legal']).to_csv(outdir/'scaling.csv',index=False)
 print('GRID END',len(stats),flush=True)
 frames=[];rank=[]
 for b,path in enumerate(sources()):
  with np.load(path) as a:d={k:a[k] for k in ['r','S','Y','q','labels','th']}
  key=path.stem
  for n in [32,64]:
   sub={k:d[k][:n] for k in ['r','q','labels']}
   sub.update(S=d['S'][:,:n],Y=d['Y'][:152,:n])
   frames.append(evaluate(key,sub,['substitution']*152,outdir))
  r=d['r'];ids=np.unique(r,return_index=True)[1]
  for index,y in enumerate(d['Y'][:152]):
   for w in [1,2,4,8,16,32]:
    rank.append([key,index,len(ids),w,*local(y[ids],w)])
  rng=np.random.default_rng(8031+b)
  base=d['Y'][-38:-19];t=d['th'][-2]
  parts=[np.round(r,2)[None,:]>=t[:,None]];labels=['round']*19
  for _ in range(10):
   v=rng.random(base.shape);gate=rng.random(len(r))<.5
   for p in [.01,.05]:
    parts.append(base^(v<p));labels+=['flip'+str(p)]*19
   for q in [2,5]:
    parts.append(np.where(gate[None,:],base[np.minimum(18,np.arange(19)+q)],base));labels+=['policy'+str(q*5)]*19
  d['Y']=np.vstack(parts)
  frames.append(evaluate(key,d,labels,outdir))
  print(b,key,flush=True)
 assert len(frames)==102
 pd.DataFrame(rank,columns='key row n w span cost found trace'.split()).to_csv(outdir/'ranks.csv.gz',index=False)
 f=pd.concat(frames,ignore_index=True);f.to_csv(outdir/'stress.csv.gz',index=False)
 print(f.assign(g8=f.GateScope<=8,g12=f.GateScope<=12,g24=f.GateScope<=24).groupby(['pool','condition'])[['visible','g8','g12','g24']].mean())
