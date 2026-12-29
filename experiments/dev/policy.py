import numpy as np
def contradict(r,y):
 return r[y==0].max(initial=-np.inf)>=r[y==1].min(initial=np.inf)
def policy(r,sh,Y,kind,B=24,seed=0):
 n=len(r); m=len(Y); ri=np.unique(r,return_inverse=True)[1].ravel(); u=ri.max()+1
 # legal threshold index k=0..u; y=1 iff group >= k
 groups=np.stack([np.unique(s,return_inverse=True)[1].ravel() for s in sh])
 upper=groups.max(1)+1
 rank=groups/np.maximum(1,upper[:,None]-1)
 spread=np.sqrt(np.mean((rank-ri[None,:]/max(1,u-1))**2,axis=0))+.005
 order=np.random.default_rng(seed).permutation(n); tie=np.empty(n); tie[order]=np.arange(n)*1.e-13
 vals=(sh>=.5).mean(0)
 fixed={'gini':2*r*(1-r),'random':tie,'qbc':vals*(1-vals),'disagree':np.mean((sh>=.5)!=(r>=.5),axis=0),'dispersion':spread}
 out=np.full(m,B+1,int); trace=np.full((m,B),-1,int)
 def visit(I,L,H,A,Z,used,depth):
  if not len(I):return
  if L>H:out[I]=depth;return
  if depth==B:return
  low=ri<L;high=ri>=H;outside=low|high
  delta=np.maximum(np.maximum(L-ri-.5,ri-H+.5),0.)
  mid=(L+H-1)*.5
  score=np.where(outside,-1.-delta,1.-np.abs(ri-mid)/(H-L+1))
  valid=Z>=A
  if kind in fixed:score=fixed[kind]
  elif kind=='fbi' and valid.any():
   pf=np.clip(ri-L+1,0,H-L+1)/(H-L+1)
   g1=np.maximum(0,np.minimum(groups+1,Z[:,None]+1)-A[:,None]).sum(0)
   g0=np.maximum(0,Z-A+1).sum()-g1
   score=-(g1*pf+g0*(1-pf))
  elif kind in ('tail','soft','fast','local'):
   gap=(H-L)/u
   w=spread if kind!='local' else np.full(n,.05)
   # exterior uncertainty versus interior shrinkage
   distance=np.abs(ri-mid)/u
   penalty=np.maximum(distance-gap/2,0.)
   score=np.where(outside, w/(w+penalty+gap*.5), .58*(1-2*distance/(gap+1.e-8)))
   if kind=='soft':
    score=np.where(outside,score,score*(.75+np.minimum(1,w/.12)*.45))
   if kind=='fast':score=np.where(outside,score,score*1.44)
  elif kind!='guard' and kind!='fbi':raise ValueError(kind)
  z=score+tie
  z[used]=-np.inf
  j=int(np.argmax(z));trace[I,depth]=j
  pos=Y[I,j]
  visit(I[pos],L,min(H,ri[j]),A,np.minimum(Z,groups[:,j]),used+[j],depth+1)
  visit(I[~pos],max(L,ri[j]+1),H,np.maximum(A,groups[:,j]+1),Z,used+[j],depth+1)
 visit(np.arange(m),0,u,np.zeros(len(sh),int),upper,[],0)
 return out,trace
