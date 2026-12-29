"""Use: python analysis/deeper.py <parent of main, stress, replay and probe folders> analysis/stats"""
import sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
base=Path(sys.argv[1]); dest=Path(sys.argv[2])
def get(path):return pd.read_csv(path,keep_default_na=False,na_values=[''])
z=get(dest/'paired.csv.gz')
q=get(base/'probe/out/paired.csv.gz')
assert len(q)==len(z)==58140
z['row']=z.groupby('id').cumcount()
z=z.merge(q,on=['id','row'],validate='one_to_one',how='left',sort=False)
assert z.Own.notna().all()
methods=list(z.columns[:14])+list(q.columns[2:])
assert len(methods)==26 and (z.loc[~z.visible,methods]==25).all().all()
f=z[z.row<152].copy();assert len(f)==46512 and f.visible.sum()==36628
alg=f[methods]
areas=(17-alg).clip(lower=0)/15
def rates(alg):
 return pd.DataFrame(dict(area=(17-alg).clip(lower=0).mean()/15,**{'d'+str(i):(alg<=i).mean() for i in range(2,25)},mean16=alg.clip(upper=16).mean()))
ans=rates(alg)
ps=areas.groupby(f.project).mean()
ans['wins']=(ps.T<ps.GateScope).sum(axis=1)
ans['losses']=(ps.T>ps.GateScope).sum(axis=1)
ans.to_csv(dest/'extended.csv')
print(ans.loc[methods[14:],['area','d8','d12','d24','wins','losses']].round(4))
# One owner cluster for Eclipse, Mylyn, PDE and JDT.
key=f.project.replace({'mylyn':'eclipse','pde':'eclipse','jdt':'eclipse'})
g=areas.groupby(key);counts=g.size().values; a=g.mean();ix=np.random.default_rng(5119).integers(0,len(a),(10000,len(a)))
delta=(a.GateScope-a.FBI).values; xx=(delta[ix]*counts[ix]).sum(1)/counts[ix].sum(1)
print('26',len(a),np.quantile(xx,[.025,.975]),'min',min(delta))
pd.DataFrame({'delta':xx}).to_csv(dest/'eclipse26.csv.gz',index=False)
f['class']=f.alt.replace({'RF':'cross','LR':'cross','ET':'cross','GB':'cross'})
f['sub']=np.select([f['class']=='cross',f.alt.str.startswith('mix')],['Cross-family','Interpolated'],default='Same-family')
f['aucgap']=(f.base-f.auc).abs()
def report(f,group,path):
 g=f.groupby(group)
 out=g.agg(n=('id','size'),visible=('visible','mean'),d8=('GateScope',lambda x:(x<=8).mean()),d12=('GateScope',lambda x:(x<=12).mean()),d24=('GateScope',lambda x:(x<=24).mean()))
 out.join(areas.loc[f.index].groupby([f[a] for a in group]).mean()).to_csv(dest/path)
report(f,['dataset','project','ref'],'contexts.csv')
report(f,['class'],'classes.csv')
report(f,['sub'],'sub.csv')
report(f,['sub','cut'],'sub_cut.csv')
for col in ['dataset','project','ref','seed','cut','alt']:
 report(f,[col],'all_'+col+'.csv')
stats=[]
for name,g in [('All',f),*f.groupby('sub')]:
 for m in ['GateScope','FBI','DK','GBS','Random','AKH','EC2','DeepGini','kCenter','QBC']:
  stats.append([name,m,*[(g[m]<=b).mean() for b in range(2,25)]])
pd.DataFrame(stats,columns=['part','method']+list(range(2,25))).to_csv(dest/'discovery.csv',index=False)
tmp=f.assign(under=f.GateScope<=5,mid=f.GateScope.between(6,8),later=f.GateScope.between(9,12),late=f.GateScope.between(13,24),miss=f.visible&(f.GateScope>24),same=~f.visible&~f.oneclass,constant=f.oneclass)
tmp.groupby('cut')[['under','mid','later','late','miss','same','constant']].mean().to_csv(dest/'components.csv')
print('AUC',len(f[f.aucgap<=.01]),f.loc[f.aucgap<=.01,'visible'].sum(),f.loc[f.aucgap<=.01,'GateScope'].le(8).sum())
print('invisible differs',((~f.visible)&(f.raw_difference>0)).sum(),'total raw diff count',(f.raw_difference>0).sum())
print('seed',f.groupby('seed').visible.mean().to_dict())
print('natural vs synthetic',areas.groupby(f['sub']).mean()[['GateScope','FBI','DK']])
st=get(base/'stress/out/stress.csv.gz')
assert len(st)==36822
ref=f[(f.seed==137)&(f.ref=='RF')].copy()
st=pd.concat([st,ref.assign(pool=128,condition='substitution')[st.columns]],ignore_index=True)
rows=[]
for (pool,t),h in st.groupby(['pool','condition']):
 for m,a0 in rates(h[methods[:14]]).iterrows():
  rows.append([pool,t,m,len(h),h.visible.mean(),*a0.values])
s=pd.DataFrame(rows,columns=['pool','condition','method','n','visible',*ans.columns[:-2]])
s.to_csv(dest/'stress.csv',index=False)
print(s[s.method=='GateScope'][['pool','condition','n','visible','area','d8','d12','d24']].round(4))
r=get(base/'stress/out/ranks.csv.gz')
r['eligible']=r.span<=r.w;r['promised']=(r.span>0)&r.eligible
assert (r.loc[r.eligible,'found']==r.loc[r.eligible,'promised']).all()
r.groupby('w').agg(covered=('eligible','sum'),promised=('promised','sum'),mean=('cost','mean'),max=('cost','max'),total=('found','sum')).to_csv(dest/'rank.csv')
cases=get(dest/'cases.csv.gz')
sel=cases[cases.id.str.startswith('ApacheJIT')&cases.id.str.endswith('RF')&(cases.alt=='refit')&(cases.queries<=8)].copy()
sel['order']=(sel.cut-.5).abs().round(2)
first=sel.sort_values(['id','order','cut']).iloc[0]
assert first.id=='ApacheJIT_activemq_137_RF' and first['row']==8
flags=[]
for name,h in [('hit',f[(f.id==first.id)&(f.row==first.row)]),('miss',f[f.visible&(f.GateScope>24)]),('unidentifiable',f[~f.visible])]:
 v=h.sort_values(['id','row']).iloc[0]
 with np.load(base/'main/out'/(v.id+'.npz')) as a:
  y=a['Y'][v.row];rr=a['r'];t=a['trace'][-1,v.row];active=t[t>=0]
  for j in range(len(y)):
   flags.append([name,v.id,v.row,a['ids'][j],j,rr[j],int(y[j]),int(a['labels'][j]),a['scores'][v.row//19,j],a['th'][v.row//19,v.row%19],list(active).index(j)+1 if j in active else 0])
  print(name,v.id,v.row,len(active),y.sum(),rr[y].min(initial=np.inf),rr[~y].max(initial=-np.inf),v.FBI,v.DK)
pd.DataFrame(flags,columns='case block row item index score reply defect endpoint threshold step'.split()).to_csv(dest/'examples.csv',index=False)
# Inversions that require precisely a tie, witnesses at ties, positive and negative paired outcomes.
ties=[]
for p in sorted((base/'main/out').glob('*.npz')):
 with np.load(p) as a:
  r=a['r']; y=a['Y'][:152];ix=a['trace'][-1,:152]
  lo=np.where(~y,r,-np.inf).max(1);hi=np.where(y,r,np.inf).min(1)
  w=np.take_along_axis(y,ix,axis=1)
  b=np.where(w&(ix>=0),r[ix],np.inf).min(1);c=np.where(~w&(ix>=0),r[ix],-np.inf).max(1)
  ties.append([p.stem,(hi==lo).sum(),(b==c).sum(),(b<=c).sum(),((hi==lo)&(b==c)).sum()])
tr=pd.DataFrame(ties,columns='id only observed all both'.split())
tr.to_csv(dest/'ties.csv',index=False);print('tie counts',tr.iloc[:,1:].sum().to_dict())
for b in [3,8,12,24]:
 print(b,pd.crosstab(alg.GateScope<=b,alg.FBI<=b).values.ravel())
