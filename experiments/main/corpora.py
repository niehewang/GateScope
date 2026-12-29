import zipfile,numpy as np,pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from functools import lru_cache
@lru_cache(2)
def archive(k):
 return zipfile.ZipFile('data/'+k+'.zip')
def table(group,stem,sep=','):
 z=archive('benchmark')
 hits=[p for p in z.namelist() if '/'+group+'-' in p and p.endswith('/'+stem+'.csv')]
 assert len(hits)==1,hits
 x=pd.read_csv(z.open(hits[0]),sep=sep,encoding='latin1')
 x.columns=x.columns.str.strip()
 return x
@lru_cache(1)
def apache():
 z=archive('apache')
 df=pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('total.csv'))))
 return df.sort_values(['author_date','commit_id'])
def split(group,p,n,seed):
 rng=np.random.default_rng(seed)
 if group=='ApacheJIT':
  df=apache();df=df[df.project=='apache/'+p].copy()
  X=df.loc[:,'la':'asexp'].to_numpy()
  Y=df.buggy.to_numpy(int);ids=df.commit_id.to_numpy(str)
  a,b=int(.60*len(Y)),int(.75*len(Y))
 elif group=='JIRA':
  frames=[table(group,p+'-'+v) for v in jira[p]]
  X=np.vstack([x.loc[:,'CountDeclMethodPrivate':'MAJOR_LINE'].to_numpy(float) for x in frames])
  Y=np.concatenate([x.RealBug.to_numpy(int) for x in frames]);ids=np.concatenate([np.array([v+'/'+str(k) for k in x.File]) for x,v in zip(frames,jira[p])])
  a,b=len(frames[0]),len(frames[0])+len(frames[1])
 elif group in ('TeraPromise','Eclipse'):
  if group=='TeraPromise':
   versions=promise[p]
   frames=[table(group,p+'-'+v) for v in versions]
   X=np.vstack([x.loc[:,'wmc':'avg_cc'].to_numpy(float) for x in frames])
   Y=np.concatenate([(x.bug>0).to_numpy(int) for x in frames])
   ids=np.concatenate([np.array([v+'/'+str(j)+'/'+str(k) for j,k in enumerate(x.iloc[:,2])]) for v,x in zip(versions,frames)])
  else:
   versions=['2.0','2.1','3.0']
   frames=[table('Zimmermann','eclipse-'+v,';') for v in versions]
   X=np.vstack([x.iloc[:,4:].to_numpy(float) for x in frames])
   Y=np.concatenate([(x.post>0).to_numpy(int) for x in frames])
   ids=np.concatenate([np.array([v+'/'+str(j)+'/'+str(k) for j,k in enumerate(x.filename)]) for v,x in zip(versions,frames)])
  a,b=len(frames[0]),len(frames[0])+len(frames[1])
 elif group in ('AEEEM','NASA'):
  if group=='AEEEM':
   df=table(group,p,';');X=df.iloc[:,1:15].to_numpy(float)
   Y=(df.bugs>0).to_numpy(int);ids=df.classname.to_numpy(str)
  else:
   import io
   z=archive('benchmark')
   name=next(k for k in z.namelist() if "/D''/" in k and k.endswith('/'+p+'.arff'))
   raw=z.read(name).split(b'@data')[1]
   df=pd.read_csv(io.BytesIO(raw),header=None)
   assert set(df.iloc[:,-1])=={'Y','N'}
   X=df.iloc[:,:-1].to_numpy(float);Y=(df.iloc[:,-1]=='Y').to_numpy(int)
   ids=np.array([p+'-'+str(k) for k in range(len(Y))])
  from sklearn.model_selection import train_test_split
  train,rem=train_test_split(np.arange(len(Y)),test_size=.4,random_state=seed,stratify=Y)
  cal,test=train_test_split(rem,test_size=.625,random_state=seed+1,stratify=Y[rem])
  seq=np.r_[train,cal,test];X=X[seq];Y=Y[seq];ids=ids[seq]
  a,b=len(train),len(train)+len(cal)
 else:raise ValueError(group)
 assert len(Y)-b>=n and len(set(ids))==len(Y) and set(Y[:a])=={0,1},(group,p,len(Y)-b,len(set(ids)),len(Y))
 X=np.sign(X)*np.log1p(np.abs(X))
 X=SimpleImputer(strategy='median').fit(X[:a]).transform(X)
 X=StandardScaler().fit(X[:a]).transform(X)
 ix=rng.permutation(np.arange(b,len(Y)))[:n]
 assert np.all(np.isfinite(X))
 return X[:a],Y[:a],X[a:b],X[ix],Y[ix],ids[ix],ids[:a],ids[a:b]
jira={'activemq':['5.2.0','5.3.0','5.8.0'],'camel':['2.9.0','2.10.0','2.11.0'],'hbase':['0.94.0','0.95.0','0.95.2'],'hive':['0.9.0','0.10.0','0.12.0'],'jruby':['1.4.0','1.5.0','1.7.0.preview1'],'lucene':['2.9.0','3.0.0','3.1'],'wicket':['1.3.0-incubating-beta-1','1.3.0-beta2','1.5.3']}
promise={'ant':['1.5','1.6','1.7'],'ivy':['1.1','1.4','2.0'],'jedit':['4.1','4.2','4.3'],'poi':['2.0','2.5','3.0'],'synapse':['1.0','1.1','1.2'],'xalan':['2.5','2.6','2.7'],'xerces':['1.2','1.3','1.4']}
cohort=[(g,p) for g,projects in [('ApacheJIT','activemq camel cassandra flink hbase hive ignite'.split()),('JIRA',jira),('TeraPromise',promise),('AEEEM','jdt lucene mylyn pde'.split()),('Eclipse',['eclipse']),('NASA','JM1 KC1 MC1 PC1 PC2 PC3 PC4 PC5'.split())] for p in projects]
