import numpy as np, pandas as pd,zipfile
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier as RF,ExtraTreesClassifier as ET,GradientBoostingClassifier as GB
from sklearn.linear_model import LogisticRegression as LR
from sklearn.preprocessing import StandardScaler
def project(p,seed):
 with zipfile.ZipFile('data/apache.zip') as z:
  x=pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('total.csv'))))
 x=x[x.project=='apache/'+p].sort_values(['author_date','commit_id'])
 a,b=int(.6*len(x)),int(.75*len(x))
 ix=np.random.default_rng(seed).choice(np.arange(b,len(x)),256,replace=False)
 assert x.iloc[:a].author_date.max()<=x.iloc[ix].author_date.min()
 assert not set(x.iloc[:a].commit_id)&set(x.iloc[ix].commit_id)
 X=np.log1p(x.loc[:,'la':'asexp'].to_numpy().clip(min=0))
 X=StandardScaler().fit(X[:a]).transform(X)
 Y=x.buggy.to_numpy().astype(int)
 return X[:a],Y[:a],X[a:b],X[ix],Y[ix],x.commit_id.to_numpy()[ix]
def fit(data,seed):
 x,y,c,q,labels,ids=data
 def predict(m):return m.fit(x,y).predict_proba(np.vstack([c,q]))[:,1]
 r=predict(RF(96,min_samples_leaf=3,random_state=seed))
 sh=np.stack([predict(RF(32,min_samples_leaf=3,random_state=seed+i)) for i in range(1,9)])
 alt=predict(RF(96,min_samples_leaf=3,random_state=seed+23))
 targets={'rf':alt,'lr':predict(LR(max_iter=500)),'et':predict(ET(80,min_samples_leaf=3,random_state=seed+25)),'gb':predict(GB(n_estimators=60,random_state=seed+26))}
 for t in [.05,.20,.50]:targets['mix'+str(t)]=r*(1-t)+alt*t
 cuts=np.arange(1,18)/20
 yt=np.stack([(z[len(c):][None,:]>=np.quantile(z[:len(c)],cuts)[:,None]) for z in targets.values()])
 assert np.isfinite(sh).all() and all(np.isfinite(v).all() for v in [r,*targets.values()])
 return r[len(c):],sh[:,len(c):],yt.reshape(-1,len(q)),list(targets),ids,labels,q
