import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

def prior(r,S,shift=1):
 n=len(r)
 a=(rankdata(r)-.5)/n
 b=(rankdata(S,axis=1)-.5)/n
 # latent cut and extent of model change
 tau=(np.arange(64)+.5)/64
 grid=[(.08,.006),(.36,.024),(1.,.065),(1.,.18)]
 pred=np.vstack([expit((a[None,:]+lam*shift*(b.mean(axis=0)-a)[None,:]-tau[:,None])/scale) for lam,scale in grid])
 return pred

def two(P,w,g,L,H,avail,pivots):
 # joint masses under two contingent continuations
 J=(P[:,pivots]*w[:,None]).T @ P
 py=w@P
 ix=np.arange(len(g))[None,:]
 legal=avail[None,:] & (ix!=pivots[:,None])
 a=g[None,:];b=g[pivots,None]
 alarm0=np.where(a<=b,py[None,:]-J,np.where(a>=H,1-py[pivots,None]-py[None,:]+J,0))
 alarm1=np.where(a>=b,py[pivots,None]-J,np.where(a<L,J,0))
 return np.where(legal,alarm0,0).max(1)+np.where(legal,alarm1,0).max(1)

def search(r,S,Y,rho=.65,width=.18,shift=1,B=24,seed=0,mode='joint',cap=3):
 n=len(r);m=len(Y)
 g=np.unique(r,return_inverse=True)[1].ravel();u=g.max()+1
 tie=np.random.default_rng(seed).permutation(n)*1.e-12
 P=prior(r,S,shift)
 risk=np.abs(P.mean(0)-(rankdata(r)-.5)/n)
 out=np.full(m,B+1,int);trace=np.full((m,B),-1,int)
 def visit(I,L,H,used,checks,w):
  if not len(I):return
  d=len(used)
  if L>H:out[I]=d;return
  if d==B:return
  lo=g<L;hi=g>=H;ext=lo|hi;dist=np.where(lo,L-1-g,g-H)
  v=np.abs(g-(L+H-1)*.5)
  avail=np.ones(n,dtype=bool);avail[used]=False
  py=w@P
  hit=np.where(lo,py,np.where(hi,1-py,0))
  hit[~avail]=-np.inf
  best=np.argmax(hit+tie)
  if L==H:
   if d>=12 or mode=='near':j=np.argmax(np.where(avail,-dist+tie,-np.inf))
   else:j=best
  elif d>=12:
   j=np.argmax(-v+tie)
  else:
   interior=~ext & avail
   candidates=np.flatnonzero(interior & (v<=max(.5,width*(H-L))))
   if len(candidates)>9:
    shortlist=candidates[np.argsort((risk+tie)[candidates])[-8:]]
    candidates=np.unique(np.r_[np.argmax(-v+tie),shortlist])
   if mode in ['greedy','split','fixed','own']:
    j=np.argmax(-v+tie)
    if mode=='split':j=np.argmax(np.where(interior,py*(1-py)+tie,-np.inf))
    threshold=rho*two(P,w,g,L,H,avail,np.array([j]))[0] if mode=='own' else (.1 if mode=='fixed' else 0.)
   else:
    score=two(P,w,g,L,H,avail,candidates)
    values=score-.11*v[candidates]/(H-L)
    k=np.argmax(values+tie[candidates]);j=candidates[k]
    threshold=rho*score[k]
   if checks<cap and hit[best]>threshold+1.e-10:
    j=best;checks+=1
  assert avail[j]
  trace[I,d]=j
  pos=Y[I,j]
  wp=w*P[:,j];wn=w*(1-P[:,j])
  visit(I[pos],L,min(H,g[j]),used+[j],checks,wp/wp.sum() if wp.sum()>0 else w)
  visit(I[~pos],max(L,g[j]+1),H,used+[j],checks,wn/wn.sum() if wn.sum()>0 else w)
 visit(np.arange(m),0,u,[],0,np.full(len(P),1/len(P)))
 return out,trace
