from pathlib import Path
import numpy as np,pandas as pd,sys
base=Path(sys.argv[1])
dest=Path(sys.argv[2]);dest.mkdir(parents=True,exist_ok=True)
blocks=[];timing=[];u=[];cases=[]
for p in sorted(base.glob('*.npz')):
 g,name,seed,ref=p.stem.split('_')
 with np.load(p,allow_pickle=False) as a:
  n=a['Y'].shape[-1]
  y=a['Y'];r=a['r']
  z=a['calls']
  m=a['methods']
  ids=a['ids']
  alts=np.repeat(a['names'],19)
  cuts=np.tile(a['cuts'],10)
  x=pd.DataFrame(z.T,columns=m)
  x['alt']=alts;x['cut']=cuts;x['visible']=a['visible'];x['oneclass']=np.ptp(y.astype(int),axis=1)==0
  x['base']=np.repeat(a['auc'][-2],190);x['auc']=np.repeat(a['auc'],19)
  x['dataset']=g;x['project']=name;x['ref']=ref;x['seed']=int(seed);x['id']=p.stem
  x['unique']=len(np.unique(r));x['n_train']=len(a['train']);x['n_cal']=len(a['cal'])
  x['pos']=y.sum(1);x['raw_difference']=(y!=y[-38:-19][np.arange(len(y))%19]).mean(1)
  idx=np.where(m=='GateScope')[0][0]
  trace=a['trace']; scores=a['scores']; th=a['th']
  for k in range(len(y)):
   if k>=152:break
   indices=trace[idx,k];ix=indices[indices>=0];w=y[k,ix]
   if x['GateScope'].iloc[k]<=24:
    i=ix[w][r[ix[w]].argmin()];j=ix[~w][r[ix[~w]].argmax()];assert r[i]<=r[j]
    cases.append([p.stem,alts[k],cuts[k],len(ix),k,ids[i],ids[j],r[i],r[j],scores[k//19,i],scores[k//19,j],th[k//19,k%19],','.join(map(str,ix)),''.join(map(str,w.astype(int)))])
  blocks.append(x)
  timing.extend([[p.stem,k,t] for k,t in zip(m,a['times'])])
df=pd.concat(blocks,ignore_index=True);df.to_csv(dest/'paired.csv.gz',index=False)
pd.DataFrame(cases,columns='id alt cut queries row block pass b_score p_score b_actual p_actual gate ix reply'.split()).to_csv(dest/'cases.csv.gz',index=False)
timing=pd.DataFrame(timing,columns=['id','method','seconds']);timing.to_csv(dest/'timing.csv',index=False)
f=df[~df.alt.isin(['null','monotone'])].copy()
assert len(f)==306*152 and (df[~df.index.isin(f.index)][m]==25).all().all()
def grid(f):
 resp=f[m]
 d=pd.DataFrame({'area':(17-resp).clip(lower=0).mean()/15,'conditional':(17-resp.loc[f.visible]).clip(lower=0).mean()/15,**{f'q{b}':(resp<=b).mean() for b in range(2,25)}})
 d['ms']=timing.groupby('method').seconds.median()*1000
 return d.sort_values('area',ascending=False)
z=grid(f);z.to_csv(dest/'main.csv');print(z[['area','conditional','q5','q8','q12','q16','q24','ms']].round(4).to_string())
print('total',len(f),'visible',f.visible.sum(),'constant',f.oneclass.sum(),'nulls',len(df)-len(f))
for k in ['dataset','ref','seed','alt','cut','project',['dataset','project'],['dataset','ref']]:
 h=f.groupby(k)
 summary=h.agg(n=('GateScope','size'),detectable=('visible','mean'),flat=('oneclass','mean'),base=('base','mean'),auc=('auc','mean'),q8=('GateScope',lambda x:(x<=8).mean()),q12=('GateScope',lambda x:(x<=12).mean()),q24=('GateScope',lambda x:(x<=24).mean()))
 for method in m:summary[method]=h[method].agg(lambda x:np.maximum(17-x,0).mean()/15)
 summary.to_csv(dest/(('_'.join(k) if isinstance(k,list) else k)+'.csv'))
 if str(k) in ['dataset','ref','alt']:print(summary[['n','detectable','flat','base','auc','GateScope','FBI','DK','q8','q24']].round(4).to_string())
def cluster_ci(grouping):
 groups=f.assign(cluster=grouping).groupby('cluster')
 vals=groups[m].agg(lambda x:np.maximum(17-x,0).mean()/15)
 weights=groups.size().values
 rng=np.random.default_rng(5119);ix=rng.integers(len(vals),size=(10000,len(vals)))
 w=weights[ix];d=vals.GateScope.values[:,None]-vals.values
 boots=(d[ix]*w[:,:,None]).sum(1)/w.sum(1)[:,None]
 a=pd.DataFrame(dict(diff=np.average(d,weights=weights,axis=0),low=np.quantile(boots,.025,axis=0),high=np.quantile(boots,.975,axis=0),win=(d>0).sum(0),loss=(d<0).sum(0),clusters=len(vals)),index=m)
 return a
ci=cluster_ci(f.project);ci.to_csv(dest/'ci.csv');print(ci.round(5).to_string())
cluster_ci(f.project.replace({'jdt':'eclipse','pde':'eclipse'})).to_csv(dest/'familyci.csv')
f.drop_duplicates('id').groupby('dataset').agg(n=('id','size'),blocks=('project','nunique'),meanauc=('base','mean'),medauc=('base','median'),train=('n_train','sum'),cal=('n_cal','sum'),unique=('unique','mean')).to_csv(dest/'groups.csv')
print('saved',dest)
