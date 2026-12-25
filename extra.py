# Archived sender features, or regenerated with fetch.py
def extract(first):
 file=Path('senders%d.csv'%first)
 if not file.exists():
  z=pd.read_csv(str(first)+'.csv')
  assert list(sorted(z.block.unique()))==list(range(first,first+32))
  a=z.assign(zero=(z.eth==0).astype(int)).groupby('sender').agg(n=('block','size'),partners=('recipient','nunique'),volume=('eth','sum'),largest=('eth','max'),span=('utc',lambda v:v.max()-v.min()),active=('block','nunique'),zeros=('zero','sum'),fraction=('zero','mean'))
  a.to_csv(file,index=False)
 return pd.read_csv(file).drop_duplicates().to_numpy()
a=extract(25000000);b=extract(25876180);print('external',len(a),len(b))
g0=g;g=[[j] for j in range(8)]
data=transform(a,b)
rows=[];members=[];ids=np.arange(len(b))
for k,j in enumerate(np.random.default_rng(42).permutation(len(b))[:len(b)//32*32].reshape(-1,32)):
 experiment(ids,j,9,k,32,.35)
g=g0
ext=save(rows,'fold batch penalty method left right regret stress loss cosine best best8','transfer')
print(ext.groupby('method')[['regret','stress','loss']].mean().to_string())
# Refit with four additional assignment seeds
rows=[];members=[]
for seed in [11,23,53,71]:
 for f,ids in enumerate(np.array_split(np.random.default_rng(seed).permutation(len(x)),5)):
  data=transform(np.delete(x,ids,0),x[ids])
  for k in range(105):experiment(ids,np.arange(k*32,k*32+32),seed*10+f,k,32,.35)
rr=save(rows,'fold batch penalty method left right regret stress loss cosine best best8','repeat')
print(rr.groupby([rr.fold//10,'method']).stress.mean().unstack().to_string())
