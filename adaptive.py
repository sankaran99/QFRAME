# Exact separation for individual indicator uncertainty. No label use.
import numpy as np,pandas as pd,time
def certificate(a,B,init):
 # Start from shared group shifts. All subsequent cuts are feasible corners.
 V=a[:,None]+B@init.T
 low=gap(V)
 for iteration in range(len(a)+1):
  j=low.argmin()
  diff=B-B[j]
  challenge=a-a[j]+np.maximum(diff,0).sum(1)
  k=challenge.argmax();ub=challenge[k]
  if ub<=low[j]+1e-11:return j,ub,iteration,low[j]
  val=a+B@(diff[k]>0)
  low=np.maximum(low,val.max()-val)
 raise RuntimeError('no convergence')
def unit(Z,L,W,groups):
 res=np.zeros((len(Z),len(groups)))
 for k,items in enumerate(groups):
  res[:,k]=W[:,items].sum(1)
 return res
out=[]
def fine(A,Y,groups,order,number):
 Z,L,W,T,M=transform(A,Y)
 mm=np.median(A,0);v=np.quantile(A,[.25,.75],axis=0);scale=v[1]-v[0];scale[scale==0]=1
 tr=np.log1p(abs((A-mm)/scale));te=np.log1p(abs((Y-mm)/scale))
 q0,q1,q2=np.quantile(tr,[.5,.75,.9],axis=0)
 dd=np.clip((te-q0)/np.maximum(q1-q0,1e-9),0,1)-np.clip((te-q1)/np.maximum(q2-q1,1e-9),0,1)
 u=np.empty(Y.shape[1],int);fine_w=np.zeros_like(te)
 for k,items in enumerate(groups):
  u[items]=k;fine_w[:,items]=dd[:,items]/(4*len(groups[(k//2)*2]+groups[(k//2)*2+1]))
 assert np.allclose(unit(Z,L,fine_w,groups),W)
 init=C[:,u//2];ii,jj=np.triu_indices(32,1)
 for batch,ix in enumerate(order[:len(order)//32*32].reshape(-1,32)):
  i=ix[ii];j=ix[jj]
  a=(L[i]+L[j]).sum(1)-.35*np.einsum('ij,ij->i',Z[i],Z[j])
  B=fine_w[i]+fine_w[j];b8=W[i]+W[j]
  mid=a+B.sum(1)/2;v4=gap(a[:,None]+B@init.T);v8=gap(a[:,None]+b8@H.T)
  clock=time.perf_counter();h,r,c,lb=certificate(a,B,init);dt=time.perf_counter()-clock
  if (number==0 and batch<5) or number==9:
   check=np.array([(a-a[k]+np.maximum(B-B[k],0).sum(1)).max() for k in range(len(a))])
   assert abs(r-check.min())<1e-10
  if number==9:assert abs(r-v8.min())<1e-10
  for name,k in [('Type1',(T[i]+T[j]-.35*np.einsum('ij,ij->i',Z[i],Z[j])).argmax()),('Lower',a.argmax()),('Midpoint',mid.argmax()),('Four groups',v4.argmin()),('Eight groups',v8.argmin()),('Q-FRAME',h)]:
   risk=(a-a[k]+np.maximum(B-B[k],0).sum(1)).max()
   assert risk>=r-1e-10
   out.append([number,batch,name,k,risk,v4[k],v8[k],mid.max()-mid[k],lb,c,dt*1000])
for seed in [42,11,23,53,71]:
 for f,ids in enumerate(np.array_split(np.random.default_rng(seed).permutation(len(x)),5)):
  fine(np.delete(x,ids,0),x[ids],g,np.arange(len(ids)),f if seed==42 else seed*10+f)
 print('verified',seed,flush=True)
g0=g;g=[[i] for i in range(8)]
aa=extract(25000000);bb=extract(25876180)
fine(aa,bb,g,np.random.default_rng(42).permutation(len(bb)),9)
g=g0
ad=save(out,'fold batch method pair risk four eight loss bound cuts ms','adaptive')
for d in [ad[ad.fold<5],ad[ad.fold==9]]:
 print(d.groupby('method')[['risk','four','eight','loss']].mean().to_string())
 mat=d.pivot(index=['fold','batch'],columns='method',values='risk')
 print('strict wins',((mat.sub(mat['Q-FRAME'],axis=0))>1e-10).sum())
 print(d[d.method=='Q-FRAME'].cuts.value_counts(),d.ms.median())
print(ad[ad.fold>9].groupby([ad.fold//10,'method']).risk.mean().unstack().to_string())
