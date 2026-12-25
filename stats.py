import numpy as np,pandas as pd
s=pd.read_csv('decisions.csv');z=s[s.penalty==.35]
print(s.groupby(['penalty','method'])[['regret','stress','loss','best','best8']].mean().round(5))
v=pd.read_csv('screen.csv').query('penalty==0.35');print(v.groupby('size').retained.agg(['mean','median','max']))
q=pd.read_csv('circuit.csv');print(q.groupby('depth')[['uniform','exact','expected','modal','mass','mixed']].mean())
def intervals(z):
 rng=np.random.default_rng(555)
 ix=rng.integers(0,len(z)//8,(5000,len(z)//8))
 rows=[]
 for m in ['regret','stress','loss']:
  a=z.pivot(index=['fold','batch'],columns='method',values=m)
  for key in a:
   d=(a[key]-a['Four groups']).values
   rows.append([m,key,d.mean(),*np.quantile(d[ix].mean(1),[.025,.975]),sum(d>1e-10),sum(d< -1e-10)])
 return pd.DataFrame(rows,columns='measure alternative mean low high wins losses'.split())
it=intervals(z);it.to_csv('intervals.csv',index=False);print(it.round(6).to_string(index=False))
