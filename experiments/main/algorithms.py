from planner import search
import numpy as np
from scipy.spatial.distance import cdist
def method(data,kind,seed,B=24):
 r,S,Y,q,lab=[data[k] for k in ('r','S','Y','q','labels')]
 if kind in ['GateScope','NoShift','Median','NoEarly','Early']:
  return search(r,S,Y,.65 if kind=='Early' else .85,.22,float(kind!='NoShift'),B,seed,'mid' if kind=='Median' else 'joint',0 if kind=='NoEarly' else 3)
 n=len(r);m=len(Y)
 g=np.unique(r,return_inverse=True)[1].ravel();u=g.max()+1
 tie=np.random.default_rng(seed).permutation(n)*1.e-12
 out=np.full(m,B+1,int);trace=np.full((m,B),-1,int)
 if kind in ['Random','DeepGini','AKH','kCenter','QBC']:
  p=(S>=.5).mean(0)
  fixed={'Random':tie,'DeepGini':2*r*(1-r),'AKH':((r>=.5)!=lab).astype(float),'QBC':p*(1-p)}
  if kind=='kCenter':
   idx=[];d=np.full(n,np.inf)
   for j in range(B):
    k=np.argmax(tie) if not j else np.argmax(d+tie)
    idx.append(k);d=np.minimum(d,cdist(q[k:k+1],q)[0]);d[idx]=-np.inf
   idx=np.array(idx)
  else:idx=np.argsort(-(fixed[kind]+tie))[:B]
  z=Y[:,idx];gg=g[idx][None,:]
  bad=np.maximum.accumulate(np.where(z,-1,gg),axis=1)>=np.minimum.accumulate(np.where(z,gg,u),axis=1)
  out=np.where(bad.any(1),1+bad.argmax(1),B+1)
  trace=np.where(np.arange(B)[None,:]<out[:,None],idx[None,:],-1)
  return out,trace
 G=np.stack([np.unique(s,return_inverse=True)[1].ravel() for s in S]);U=G.max(1)+1
 def visit(I,L,H,A,Z,used):
  if not len(I):return
  d=len(used)
  if L>H:out[I]=d;return
  if d==B:return
  mid=(L+H-1)*.5
  score=-np.abs(g-mid)
  if kind!='DK':
   pf=np.clip(g-L+1,0,H-L+1)/(H-L+1)
   tot=np.maximum(0,Z-A+1).sum()
   if tot:
    g1=np.maximum(0,np.minimum(G+1,Z[:,None]+1)-A[:,None]).sum(0)
    pg=g1/tot
    if kind=='FBI':score=-(pg*pf+(1-pg)*(1-pf))
    elif kind=='FBImax':score=-np.maximum(pg*pf,(1-pg)*(1-pf))
    elif kind=='EC2':
     p=(pg*tot+pf*(H-L+1)/(u+1)*(U+1).sum())/(tot+(H-L+1)/(u+1)*(U+1).sum())
     score=-(pg*pf*p+(1-pg)*(1-pf)*(1-p))
    elif kind=='GBS':score=pg*(1-pg)
    else:raise ValueError(kind)
  z=score+tie;z[used]=-np.inf
  j=int(np.argmax(z));trace[I,d]=j
  pos=Y[I,j]
  visit(I[pos],L,min(H,g[j]),A,np.minimum(Z,G[:,j]),used+[j])
  visit(I[~pos],max(L,g[j]+1),H,np.maximum(A,G[:,j]+1),Z,used+[j])
 visit(np.arange(m),0,u,np.zeros(len(S),int),U,[])
 return out,trace
methods=['Random','DeepGini','AKH','kCenter','QBC','FBI','FBImax','EC2','GBS','DK','NoShift','Median','NoEarly','GateScope']
