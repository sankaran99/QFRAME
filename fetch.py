from pathlib import Path
import pandas as pd, numpy as np, json, urllib.request, hashlib
def acquire(first):
    file=Path(f'{first}.csv')
    if file.exists(): return pd.read_csv(file)
    rows=[]
    for i in range(first,first+32,8):
        batch=[dict(jsonrpc='2.0',id=b,method='eth_getBlockByNumber',params=[hex(b),True]) for b in range(i,i+8)]
        req=urllib.request.Request('https://ethereum-rpc.publicnode.com',json.dumps(batch).encode(),headers={'Content-Type':'application/json','User-Agent':'Mozilla/5.0'})
        blocks=sorted(json.load(urllib.request.urlopen(req,timeout=90)),key=lambda s:s['id'])
        assert len(blocks)==8
        for j,res in enumerate(blocks):
            b=res['result']
            assert int(b['number'],16)==i+j
            for t in b['transactions']:
                rows.append([i+j,int(b['timestamp'],16),b['hash'],t['from'],t.get('to'),int(t['value'],16)/1e18])
    z=pd.DataFrame(rows,columns=['block','utc','hash','sender','recipient','eth'])
    z.to_csv(file,index=False)
    return pd.read_csv(file)
for first in [25000000,25876180]:
    z=acquire(first)
    print(first,len(z),pd.to_datetime(z.utc.min(),unit='s'),z.sender.nunique())
