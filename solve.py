# Measure an actual two-pass implementation against direct enumeration.
from time import perf_counter
def screened(alpha,B):
 mid=alpha+B.sum(1)*.5;top=mid.argmax()
 envelope=np.full(16,-np.inf)
 for start in range(0,len(alpha),4096):
  sl=slice(start,start+4096)
  envelope=np.maximum(envelope,(alpha[sl,None]+B[sl]@C.T).max(0))
 upper=max(envelope-alpha[top]-B[top]@C.T)
 keep=np.flatnonzero(mid.max()-mid<=upper+1e-12)
 return (envelope-alpha[keep,None]-B[keep]@C.T).max(1).min(),len(keep)
logs=[]
for f,ids in enumerate(np.array_split(np.random.default_rng(42).permutation(len(x)),5)):
 Z,L,W,_,_=transform(np.delete(x,ids,0),x[ids])
 for n in [8,32,128,512]:
  i,h=np.triu_indices(n,1)
  for k in range(min(105,len(ids)//n)):
   u=i+k*n;v=h+k*n
   alpha=L.sum(1)[u]+L.sum(1)[v]-.35*np.einsum('ij,ij->i',Z[u],Z[v])
   B=pair(W[u]+W[v]);t=perf_counter()
   direct=gap(alpha[:,None]+B@C.T).min();t1=perf_counter()
   res,num=screened(alpha,B);t2=perf_counter()
   assert abs(res-direct)<1e-10
   logs.append([f,k,n,num,direct,res,(t1-t)*1e3,(t2-t1)*1e3])
tim=save(logs,'fold batch size kept direct screened direct_ms screened_ms','timings')
print(tim.groupby('size').median())
