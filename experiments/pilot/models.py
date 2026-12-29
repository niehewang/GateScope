import numpy as np
from sklearn.ensemble import RandomForestClassifier as RF,ExtraTreesClassifier as ET,GradientBoostingClassifier as GB
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score
def estimator(fam,seed,small=False):
 if fam=='RF':return RF(32 if small else 96,min_samples_leaf=3,random_state=seed,n_jobs=1)
 if fam=='ET':return ET(96,min_samples_leaf=3,random_state=seed,n_jobs=1)
 if fam=='LR':return LR(C=1,max_iter=1000,random_state=seed)
 if fam=='GB':return GB(n_estimators=32 if small else 60,random_state=seed)
 raise ValueError(fam)
def fit(data,seed,refs):
 x,y,c,q,labels,ids,train,cal=data
 X=np.vstack([c,q]);a=len(c)
 def pred(f,s,ix=None,small=False):
  if ix is None:ix=np.arange(len(y))
  return estimator(f,s,small).fit(x[ix],y[ix]).predict_proba(X)[:,1]
 def boot(s):
  rng=np.random.default_rng(s)
  for _ in range(50):
   ix=rng.integers(0,len(y),len(y))
   if len(np.unique(y[ix]))==2:return ix
  raise ValueError('no two classes')
 bank={f:pred(f,seed) for f in ['RF','ET','LR','GB']}
 for ref in refs:
  r=bank[ref];S=np.stack([pred(ref,s,boot(s),True) for s in range(seed+1,seed+9)])
  alt=pred(ref,seed+41,boot(seed+41))
  early=pred(ref,seed+64,np.arange(int(.8*len(y))))
  targets={'refit':alt,'early':early,**{k:v for k,v in bank.items() if k!=ref}}
  for t in [5,20,50]:targets['mix'+str(t)]=r*(1-t/100)+alt*(t/100)
  targets.update(null=r,monotone=r**2)
  cuts=np.arange(1,20)/20
  th=np.stack([np.quantile(z[:a],cuts) for z in targets.values()])
  Y=np.stack([(z[a:][None,:]>=t[:,None]) for t,z in zip(th,targets.values())])
  assert all(np.isfinite(t).all() for t in [r,S,th,*targets.values()])
  auc=[roc_auc_score(labels,z[a:]) if len(np.unique(labels))==2 else np.nan for z in targets.values()]
  yield ref,dict(r=r[a:],S=S[:,a:],Y=Y.reshape(-1,len(q)),names=np.array(list(targets)),ids=ids,train=train,cal=cal,labels=labels,q=q,th=th,auc=np.array(auc),scores=np.stack(list(targets.values()))[:,a:],cuts=cuts)
