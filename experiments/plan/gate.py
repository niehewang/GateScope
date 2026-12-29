import numpy as np
def gates(r,S,Y,schedule=(),tilt=0,tactic='near',B=24,seed=0):
 """Batched deterministic replay. Test selection never takes a target score."""
 n=len(r);m=len(Y)
 g=np.unique(r,return_inverse=True)[1].ravel();u=g.max()+1
 tie=np.random.default_rng(seed).permutation(n)*1.e-12
 if tilt or tactic=='risk':
  from scipy.stats import rankdata
  ranks=rankdata(S,axis=1)
  risk=np.sqrt(((ranks-rankdata(r)[None,:])**2).mean(axis=0))
  risk=np.minimum(2.,risk/(np.median(risk)+.0001))
 else:risk=np.zeros(n)
 out=np.full(m,B+1,int);trace=np.full((m,B),-1,int)
 def visit(I,L,H,used,checks):
  if not len(I):return
  d=len(used)
  if L>H:out[I]=d;return
  if d==B:return
  left=g<L;right=g>=H
  ext=left|right
  dist=np.where(left,L-1-g,g-H)
  v=np.abs(g-(L+H-1)*.5)
  # Among equally close forced inputs prefer the side just queried, if requested
  e=-(dist.astype(float))
  if tactic=='last' and used:
   e+=.4*(left if g[used[-1]]<L else right)
  if tactic=='risk':e=e+1.5*risk
  mask=ext.copy(); mask[used]=False
  if L==H or (d+1 in schedule and mask.any()):
   score=np.where(mask,e,-np.inf);checks+=1
  else:
   score=np.where(ext,-np.inf,-v+tilt*(H-L)*risk)
  j=int(np.argmax(score+tie))
  assert j not in used and np.isfinite(score[j])
  trace[I,d]=j; pos=Y[I,j]
  visit(I[pos],L,min(H,g[j]),used+[j],checks)
  visit(I[~pos],max(L,g[j]+1),H,used+[j],checks)
 visit(np.arange(m),0,u,[],0)
 return out,trace
