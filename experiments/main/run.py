from corpora import *
from models import fit
from algorithms import methods,method
from pathlib import Path
from time import perf_counter
def verify(r,Y,out,t,B):
 assert np.all(((t>=0).sum(1)==np.minimum(out,B))) and len(Y)==len(out)
 s=np.sort(np.where(t>=0,t,len(r)),axis=1)
 assert not np.any((s[:,1:]==s[:,:-1])&(s[:,1:]<len(r)))
 v=r[t];p=np.take_along_axis(Y,t,axis=1)
 lo=np.maximum.accumulate(np.where((t>=0)&~p,v,-np.inf),axis=1)
 hi=np.minimum.accumulate(np.where((t>=0)&p,v,np.inf),axis=1)
 assert np.array_equal((lo<hi).sum(1)+1,out)
def block(d,seed,outdir,key,algs=methods,B=24):
 r,Y=d['r'],d['Y'];names=d['names'];K=len(d['cuts'])
 visible=np.max(np.where(~Y,r,-np.inf),axis=1)>=np.min(np.where(Y,r,np.inf),axis=1)
 assert len(Y)==len(names)*K and not visible[-2*K:].any()
 times=[];allcalls=[];traces=[]
 for k in algs:
  start=perf_counter()
  o,t=method(d,k,seed,B)
  times.append(perf_counter()-start)
  verify(r,Y,o,t,B)
  assert np.all(o[~visible]>B)
  allcalls.append(o);traces.append(t)
 np.savez_compressed(outdir/(key+'.npz'),**d,methods=algs,times=times,calls=np.array(allcalls,dtype='int16'),trace=np.array(traces,dtype='int16'),visible=visible)
 print(key,len(Y),round(sum(times),2),'s',flush=True)
def worker(arg):
 import shutil
 outdir,group,p,seed=arg
 assert shutil.disk_usage('.').free>3e9
 key=f'{group}_{p}_{seed}'
 data=split(group,p,128,seed)
 start=perf_counter()
 for ref,d in fit(data,seed,['RF','LR','GB']):
  block(d,seed,outdir,key+'_'+ref)
 return key,round(perf_counter()-start,2)
def main(outdir):
 from concurrent.futures import ProcessPoolExecutor,as_completed
 with ProcessPoolExecutor(max_workers=2) as pool:
  tasks=[pool.submit(worker,(outdir,g,p,s)) for g,p in cohort for s in [137,191,263]]
  for j,future in enumerate(as_completed(tasks)):
   print(j+1,'/',len(tasks),*future.result(),flush=True)
 assert len(list(outdir.glob('*.npz')))==306
 aggregate(outdir)
def aggregate(outdir):
 rows=[]
 for path in sorted(outdir.glob('*.npz')):
  with np.load(path) as a:
   names=a['names'];K=len(a['cuts'])
   for k,z,tm in zip(a['methods'],a['calls'],a['times']):
    for j,v in enumerate(names):
     t=z[j*K:(j+1)*K]
     rows.append([path.stem,k,v,tm,np.maximum(17-t,0).mean()/15,*[(t<=b).mean() for b in (5,8,10,12,16,24)]])
 df=pd.DataFrame(rows,columns=['key','method','alt','time','area','d5','d8','d10','d12','d16','d24'])
 df.to_csv(outdir/'summary.csv',index=False)
 print(df[~df.alt.isin(['null','monotone'])].groupby('method').mean(numeric_only=True).sort_values('area',ascending=False).round(4).to_string())
