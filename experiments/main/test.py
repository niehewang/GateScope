from run import *
import subprocess,sys
if __name__=='__main__':
 subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('controls.py'))],check=True)
 assert len(set(cohort))==34
 for group,p in cohort:
  for seed in ([137,191,263] if group in ('AEEEM','NASA') else [137]):
   x,y,c,q,l,i,tr,ca=split(group,p,128,seed)
   assert min(y[:int(len(y)*.8)])==0<max(y[:int(len(y)*.8)]),(group,p)
   assert len(i)==128 and not set(i)&(set(tr)|set(ca))
  print(group,p,len(tr),len(ca),len(i))
 from itertools import product
 r=np.arange(8)/8;r[3]=r[2]
 d=dict(r=r,S=np.stack([r,r[::-1]]),q=r[:,None],labels=r>.4,Y=np.array(list(product([False,True],repeat=8))))
 for k in methods:
  o,t=method(d,k,101,8);verify(r,d['Y'],o,t,8)
  for i,row in enumerate(d['Y']):
   assert (o[i]>8)==any(np.array_equal(row,r>=v) for v in [*r,1])
   if o[i]<=8:
    a=t[i,:o[i]]
    assert any(row[j] and not row[h] and r[j]<=r[h] for j in a for h in a)
  try:verify(r,d['Y'],o+1,t,8)
  except AssertionError:pass
  else:raise ValueError('negative control failed')
 print('Every method checked on all 256 outputs, duplicate and count assertions active; invalid trace lengths rejected.')
