from run import *
rng=np.random.default_rng(3476)
r=rng.random(128);S=rng.random((8,128))
Y=np.stack([r>=.3,r<=.5,r>.6,np.zeros(128,bool),np.arange(128)%2==0])
first=search(r,S,Y,.85,.22,1,24,137,'joint',3)[1]
a=evaluate(dict(r=r,S=S,Y=Y,trace=first[None]),137)
assert len(a['methods'])==12
assert (a['calls'][:,[0,2,3]]==25).all() and (a['calls'][:,4]<=24).all()
# Large out-of-promise reversal. Binary localization may stay in a uniform tail.
assert (a['calls'][:8,1]<=24).all() and (a['calls'][8:11,1]==25).all()
assert len((Path(__file__).parent/'manifest.csv').read_text().splitlines())==306
print('Eight controls, deterministic monotone, inversion and constant checks passed.')
