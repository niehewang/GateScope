from model import *
from policy import policy,contradict
def main(outdir):
 rows=[]
 for p in ['groovy','kafka','zeppelin']:
  for seed in [31,47]:
   r,sh,Y,names,ids,labels,q=fit(project(p,seed),seed)
   detail=dict(r=r,sh=sh,Y=Y,names=names,ids=ids.astype(str),labels=labels,q=q)
   for method in ['random','gini','qbc','disagree','dispersion','fbi','guard','local','tail','soft','fast']:
    out,trace=policy(r,sh,Y,method,24,seed)
    detail[method]=trace
    for j,(y,t,o) in enumerate(zip(Y,trace,out)):
     ix=t[t>=0]
     assert contradict(r[ix],y[ix])==(o<=24)
     rows.append([p,seed,method,names[j//17],(j%17+1)/20,contradict(r,y),o])
   np.savez_compressed(outdir/f'{p}_{seed}.npz',**detail)
   print(p,seed,len(rows),flush=True)
 df=pd.DataFrame(rows,columns=['project','seed','method','alt','quantile','visible','calls'])
 df.to_csv(outdir/'results.csv',index=False)
 print(df.assign(d8=df.calls<=8,d12=df.calls<=12,d16=df.calls<=16,d24=df.calls<=24).groupby('method')[['d8','d12','d16','d24']].mean().round(3))
