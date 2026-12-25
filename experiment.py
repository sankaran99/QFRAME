from pathlib import Path
import numpy as np,pandas as pd,itertools,hashlib,urllib.request,time
from threadpoolctl import threadpool_limits
threadpool_limits(1)
p=Path('blte.csv')
if not p.exists():urllib.request.urlretrieve('https://raw.githubusercontent.com/salam-ammari/Labeled-Transactions-based-Dataset-of-Ethereum-Network/master/Featuers_Extraction.csv',p)
assert hashlib.sha256(p.read_bytes()).hexdigest()=='5c663b61c75af98772bbde5e5c7da539bc2b7e48b6b89ea0efd4c73cf4f9e771'
df=pd.read_csv(p);X=df.iloc[:,1:-1]
assert X.shape==(73034,23) and df.Address.nunique()==len(X) and np.isfinite(X).all().all()
x=X.drop_duplicates().to_numpy();assert len(x)==16835
print('zeros',sum(X['Total transaction time']==0))
g=[[0,1,2],[3,4],[5,7,9,11],[6,8,10,12],[13,14,15,16],[18,19,20],[17],[21,22]]
assert sorted(sum(g,[]))==list(range(23))
def cube(k):return np.array(list(itertools.product([0.,1.],repeat=k)))
C=cube(4);H=cube(8)
def transform(a,b):
 m=np.median(a,0);q=np.quantile(a,[.25,.75],axis=0);s=q[1]-q[0];s[s==0]=1
 def z(t):return np.log1p(abs((t-m)/s))
 Z=z(b);u,v,w=np.quantile(z(a),[.5,.75,.9],axis=0)
 def ramp(i,j):return np.clip((Z-i)/np.maximum(j-i,1e-9),0,1)
 def agg(T):return np.array([T[:,l].sum(1)/len(g[h//2*2]+g[h//2*2+1])/4 for h,l in enumerate(g)]).T
 L=agg(ramp(v,w));U=agg(ramp(u,v));assert np.all(L<=U+1e-12)
 return Z/np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-12),L,U-L,agg(ramp(u,w)).sum(1),Z.mean(1)
def pair(A):return A.reshape(len(A),4,2).sum(2)
def gap(V):return (V.max(0)-V).max(1)
rows=[];bench=[];qs=[];members=[]
state=np.array(list(itertools.combinations(range(8),2)));D=np.eye(8)[state].sum(1)
e,P=np.linalg.eigh((D@D.T==1).astype(float))
def quantum(r,f,b):
 for seed in (11,23,42,71,101):
  rng=np.random.default_rng(seed);psi=np.ones((28,120),complex)/np.sqrt(28)
  for k in (1,2,3):
   psi*=np.exp(1j*r[:,None]*rng.uniform(0,2*np.pi,120))
   psi=P@(np.exp(-1j*e[:,None]*rng.uniform(0,np.pi,120))*(P.T@psi))
   pr=abs(psi)**2;assert np.allclose(pr.sum(0),1)
   v=pr[:,(r@pr).argmin()];qs.append([f,b,seed,k,r.mean(),r.min(),r@v,r[v.argmax()],v[r<=r.min()+1e-10].sum(),(.98*v+.02/28)@r])
def experiment(ids,j,f,b,n,lam):
 Z,L,W,T,M=[a[j] for a in data]
 i,h=np.triu_indices(n,1);sim=np.einsum('ij,ij->i',Z[i],Z[h])
 a=L.sum(1);base=a[i]+a[h]-lam*sim;B=W[i]+W[h]
 V=base[:,None]+pair(B)@C.T;mid=V.mean(1);r=gap(V)
 idx=mid.argmax();keep=(mid.max()-mid<=r[idx]+1e-12)
 opt=r.argmin()
 assert keep[opt] and abs(r[keep].min()-r.min())<1e-10
 bench.append([f,b,n,lam,len(r),keep.sum(),r[idx],r[opt]])
 if n==8:
  if b<20:quantum(r,f,b)
  return
 if n!=32:return
 R=gap(base[:,None]+B@H.T)
 pick={'Magnitude':(M[i]+M[h]-lam*sim).argmax(),'Type1':(T[i]+T[h]-lam*sim).argmax(),'Lower':base.argmax(),'Upper':V[:,-1].argmax(),'Midpoint':idx,'Two corners':gap(V[:,[0,-1]]).argmin(),'Four groups':opt,'Eight groups':R.argmin()}
 for name,t in pick.items():
  rows.append([f,b,lam,name,ids[j[i[t]]],ids[j[h[t]]],r[t],R[t],mid.max()-mid[t],sim[t],r[t]-r.min()<1e-10,R[t]-R.min()<1e-10])
 if lam==.35:
  members.extend([[f,b,int(z)] for z in ids[j]])
  if f==0 and b==0:pd.DataFrame(V).to_csv('example.csv',index=False)
for f,ids in enumerate(np.array_split(np.random.default_rng(42).permutation(len(x)),5)):
 data=transform(np.delete(x,ids,0),x[ids])
 for n in [8,32,128,512]:
  for b in range(len(ids)//n):
   if n==8 and b>=105:break
   for lam in ([0,.15,.35,.55] if n==32 else [.35]):experiment(ids,np.arange(b*n,(b+1)*n),f,b,n,lam)
 print('fold',f,flush=True)
def save(rows,cols,name):
 t=pd.DataFrame(rows,columns=cols.split());t.to_csv(name+'.csv',index=False);return t
s=save(rows,'fold batch penalty method left right regret stress loss cosine best best8','decisions')
v=save(bench,'fold batch size penalty total retained midpoint optimum','screen')
q=save(qs,'fold batch seed depth uniform exact expected modal mass mixed','circuit')
save(members,'fold batch profile','membership')
print(s[s.penalty==.35].groupby('method').mean(numeric_only=True).iloc[:,5:].to_string())
print(q.groupby('depth').mean())
