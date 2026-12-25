from pathlib import Path
import pandas as pd,numpy as np
root=Path('.') if Path('adaptive.csv').exists() else Path('results')
a=pd.read_csv(root/'adaptive.csv');d=a[a.fold<5].pivot(index=['fold','batch'],columns='method',values='risk')
assert d.shape==(525,6) and d.notna().all().all()
assert np.allclose(d['Q-FRAME'],d.min(axis=1),atol=1e-10,rtol=0)
assert ((d['Eight groups']-d['Q-FRAME'])>1e-10).sum()==79
assert pd.read_csv(root/'check.csv').discrepancy.max()<1e-10
b=a[a.fold==9].pivot(index='batch',columns='method',values='risk')
assert len(b)==71 and np.allclose(b['Eight groups'],b['Q-FRAME'],rtol=0,atol=1e-10)
print(d.mean(), 'Checks passed')
