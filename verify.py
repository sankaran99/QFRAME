# Separate identity using L1 distances for every primary batch.
from scipy.spatial.distance import cdist
from time import perf_counter
cert=[]
for f,ids in enumerate(np.array_split(np.random.default_rng(42).permutation(len(x)),5)):
 A=np.delete(x,ids,0);Y=x[ids];Z,L,W,T,M=transform(A,Y)
 q25,mm,q75=np.quantile(A,[.25,.5,.75],0);scale=q75-q25;scale[scale==0]=1
 z0,z1=[np.log1p(abs((ar-mm)/scale)) for ar in (A,Y)]
 a0,a1,a2=np.quantile(z0,[.50,.75,.90],0)
 width=np.clip((z1-a0)/np.maximum(a1-a0,1e-9),0,1)-np.clip((z1-a1)/np.maximum(a2-a1,1e-9),0,1)
 for group in [g[j]+g[j+1] for j in range(0,8,2)]:width[:,group]/=4*len(group)
 ii,jj=np.triu_indices(32,1)
 for batch in range(105):
  i=ii+32*batch;j=jj+32*batch
  base=(L[i]+L[j]).sum(1)-.35*(Z[i]*Z[j]).sum(1);B=width[i]+width[j]
  t=perf_counter();center=base+B.sum(1)/2
  risk=(center[None,:]-center[:,None]+.5*cdist(B,B,'cityblock')).max(1)
  elapsed=1000*(perf_counter()-t)
  match=ad[(ad.fold==f)&(ad.batch==batch)]
  assert np.allclose(risk[match.pair],match.risk,rtol=0,atol=1e-10)
  cert.append([f,batch,risk.min(),abs(risk.min()-match.bound.iloc[0]),elapsed])
cverify=save(cert,'fold batch optimum discrepancy ms','check')
assert cverify.discrepancy.max()<1e-10
print('Check',cverify.discrepancy.max(),cverify.ms.median())
d=ad[ad.fold<5].pivot(index=['fold','batch'],columns='method',values='risk')
rng=np.random.default_rng(555);idx=rng.integers(0,len(d),(5000,len(d)))
rr=[]
for m in d:
 v=(d[m]-d['Q-FRAME']).values
 rr.append([m,v.mean(),100*v.mean()/d[m].mean(),*np.quantile(v[idx].mean(1),[.025,.975])])
print(save(rr,'method gain percent lower upper','gains'))
