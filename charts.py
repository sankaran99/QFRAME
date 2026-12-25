import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
Path('fig').mkdir(exist_ok=True)
navy,teal,red,grey='#193857','#008477','#BD532C','#65829D'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A7B7C5','axes.labelcolor':navy,'text.color':navy,'axes.prop_cycle':plt.cycler(color=[teal,navy,red,grey])})
def new():
 global fig,ax
 fig,ax=plt.subplots(figsize=(6.45,2.18),layout='constrained');ax.set_axisbelow(True);ax.grid(axis='y',color='#E0E9EF')
def savefig(i):
 for ext in ['png','pdf']:fig.savefig('fig/F%02d.'%i+ext,dpi=360)
 plt.close(fig)
def leg():ax.legend(frameon=False,fontsize=8,ncol=2)
def read(k):return pd.read_csv(k+'.csv')
s=read('decisions');z=s[s.penalty==.35];vv=read('timings');q=read('circuit');e=read('transfer')
new();ax.axis('off');ax.set(xlim=(0,3),ylim=(0,2))
for i,t in enumerate(['01   Profiles\n23 indicators\nOne row per pattern','02   Fuzzy intervals\nFour groups\nTraining quantiles','03   Policy scenarios\n16 initial corners\nAll eligible pairs','06   Human review\nInventory checks\nNo automatic change','05   Solver gate\nExact certificate\nQAOA audit only','04   Regret\nAdd worst corner\nCheck both bounds']):
 u=i%3+.5;v=1.52-i//3*1.04
 ax.text(u,v,t,ha='center',va='center',linespacing=1.5,bbox=dict(boxstyle='round,pad=.65',facecolor='#E5F4F0' if i in [1,5] else '#EDF3F8',edgecolor=teal if i in [1,5] else grey))
for x1,y1,x2,y2 in [(.9,1.52,1.12,1.52),(1.88,1.52,2.08,1.52),(2.5,1.14,2.5,.86),(2.07,.48,1.9,.48),(1.12,.48,.95,.48)]:
 ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='->',color=navy))
savefig(1)
new();xv=np.arange(1,1+len(pd.read_csv('blte.csv').iloc[:,1:-1].value_counts()));yv=pd.read_csv('blte.csv').iloc[:,1:-1].value_counts().values
ax.loglog(xv,yv,lw=2);ax.set(xlabel='Profile rank by frequency',ylabel='Address count');savefig(2)
new();t=np.linspace(0,1,300);lo=np.clip((t-.75)/.15,0,1);hi=np.clip((t-.5)/.25,0,1)
ax.fill_between(t,lo,hi,color='#C2E7E1');ax.plot(t,hi,label='Upper');ax.plot(t,lo,label='Lower');ax.set(xlabel='Illustrative magnitude with breakpoints 0.50, 0.75 and 0.90',ylabel='Membership');leg();savefig(3)
new();V=read('example').values;gaps=V.max(0)-V;ids=np.argsort(gaps.max(1))[:6];im=ax.imshow(gaps[ids],aspect='auto',cmap='Blues');ax.set(yticks=range(6),yticklabels=ids,xticks=range(16),xlabel='Corner index',ylabel='Pair index');ax.grid(False);fig.colorbar(im,label='Regret');savefig(4)
new();mm=z.groupby('method').regret.mean().sort_values();ax.barh(mm.index,mm,color=[teal]+[grey]*7);ax.invert_yaxis();ax.grid(False);ax.set_xlabel('Mean worst-case regret');savefig(5)
new()
for col,lab in [('regret','Four groups'),('stress','Eight groups')]:
 a=z.pivot(index=['fold','batch'],columns='method',values=col);ax.plot(np.sort(a.Midpoint-a['Four groups']),label=lab,lw=2)
ax.set(xlabel='Batch rank, sorted separately',ylabel='Midpoint − four groups');leg();savefig(6)
new();a=z.pivot(index=['fold','batch'],columns='method',values='stress');b=z[z.method=='Four groups'].loss.values;ax.scatter(b,a.Midpoint-a['Four groups'],s=15,alpha=.65);ax.axhline(0,color=navy,lw=.8);ax.set(xlabel='Midpoint utility forgone',ylabel='Stress regret saved');savefig(7)
new()
for m in ['Four groups','Midpoint','Type1','Two corners']:
 a=s[s.method==m].groupby('penalty').stress.mean();ax.plot(a.index,a,'o-',label=m,markersize=4)
ax.set(xlabel='Similarity penalty',ylabel='Eight-group regret');leg();savefig(8)
new();a=read('repeat');a=pd.concat([a.assign(seed=a.fold//10),z.assign(seed=42)])
for m in ['Four groups','Midpoint','Eight groups']:
 b=a[a.method==m].groupby('seed').stress.mean();ax.plot(b.index.astype(str),b,'o-',label=m)
ax.set(xlabel='Assignment seed',ylabel='Eight-group regret');leg();savefig(9)
new();a=vv.groupby('size').kept.median();ax.semilogy(a.index.astype(str),a.index*(a.index-1)/2,'o-',label='All pairs');ax.semilogy(a.index.astype(str),a,'o-',label='Median retained');ax.set(xlabel='Candidates per batch',ylabel='Pairs (log scale)');leg();savefig(10)
new()
for key,lab in [('direct_ms','Direct'),('screened_ms','Screened')]:
 a=vv.groupby('size')[key].median();ax.semilogy(a.index.astype(str),a,'o-',label=lab)
ax.set(xlabel='Candidates per batch',ylabel='Median ms (log scale)');leg();savefig(11)
new();a=q.groupby('depth').mean()
for col in ['expected','modal','exact']:ax.plot(a.index,a[col],'o-',label=col.capitalize())
ax.set(xlabel='Circuit depth',xticks=[1,2,3],ylabel='Regret');leg();savefig(12)
new();a=q.groupby(['fold','batch','depth']).mass.mean().unstack()
for j in [1,2,3]:ax.plot(np.sort(a[j]),label='Depth '+str(j))
ax.set(xlabel='Instance rank, sorted separately',ylabel='Optimal probability');leg();savefig(13)
new()
for j,d in enumerate([z,e]):
 a=d.groupby('method').stress.mean().loc[['Midpoint','Two corners','Four groups','Eight groups']];ax.bar(np.arange(4)+j*.36,a,.36,label=['BLTE','Block transfer'][j])
ax.set(xticks=np.arange(4)+.18,xticklabels=a.index,ylabel='Eight-group regret',ylim=(0,.165));leg();savefig(14)
ad=read('adaptive');aa=ad[ad.fold<5];a=aa.pivot(index=['fold','batch'],columns='method',values='risk')
new();b=a.mean().sort_values();ax.barh(b.index,b,color=[teal]+[grey]*5);ax.invert_yaxis();ax.set_xlabel('Mean regret under 23 indicator shifts');ax.grid(False);savefig(15)
new();b=aa[aa.method=='Q-FRAME'].cuts.value_counts().sort_index();ax.bar(b.index.astype(str),b,color=teal);ax.set(xlabel='Additional corners before certification',ylabel='Batches');savefig(16)
