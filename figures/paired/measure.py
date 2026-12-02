from pathlib import Path
import numpy as np,csv,zipfile,io,json,hashlib,shutil
s=Path(__file__).parent; data=s/'data';data.mkdir(exist_ok=True)
base=s.parents[1];root=base/'runs'
old=s.parent/'controls/data'
shutil.copy2(old/'cadets_ap_steps.csv',data)
def write(name,head,rows):
 with (data/name).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(head);w.writerows(rows)
rr=[]
for ds in ('streamspot','wget'):
    with np.load(base/'training/data'/ds/'labels.npz') as labels:
        y=labels['labels']
        ids=labels['ids']
    scores=[]
    for name in ('EDAPT-distance','MAGIC-style-matched'):
        records=root/name/ds/'seed0'
        with np.load(records/'TARGET_SCORES.npz') as src:
            assert np.array_equal(ids,src['ids'])
            raw=src['score']
        with np.load(records/'REFERENCE_COMPONENTS.npz') as src:
            tau=np.quantile(src['score'].astype(float),.99)
        metric=json.loads((records/'METRICS.json').read_text(encoding='utf-8'))[0]
        v=raw.astype(float)/tau
        assert ((v>=1)&(y==1)).sum()==metric['tp'] and ((v>=1)&(y==0)).sum()==metric['fp']
        scores.append(v)
    rr.extend(zip([ds]*len(y),ids,y.astype(int),*scores))
y=np.load(base/'training/data/cadets/labels.npz')['labels'].astype(bool)
write('graph_scores.csv',['task','id','label','primary','matched'],rr)
co='Spread-r34-ratio'
r=next(r for r in csv.DictReader((old/'cadets_tie_source_all_scores.csv').open()) if r['cohort']=='C34' and r['seed']=='0')
a=np.load(root/co/'cadets/seed0/TARGET_SCORES.npz')
assert np.array_equal(a['ids'],np.arange(len(y)))
tie=(a['score']==float(r['block_score']))
E=np.load(root/'Spread-r34/cadets/seed0/frozen_vectors/test0.npy',mmap_mode='r')
assert len(E)==len(y) and tie.sum()==12788 and y[tie].all()
assert np.array_equal(np.unique(E[tie],axis=0),E[np.where(tie)[0][:1]])
assert np.sum(np.all(E==E[np.where(tie)[0][0]],axis=1))==12788
# Fit ordinary centered PCA to all targets. Chunked covariance avoids a full float64 copy.
mu=E.mean(axis=0,dtype=np.float64);cov=np.zeros((len(mu),len(mu)))
for start in range(0,len(E),16384):
 chunk=E[start:start+16384].astype(float)-mu;cov+=chunk.T@chunk
ev,vec=np.linalg.eigh(cov);order=np.argsort(ev)[::-1][:2];v=vec[:,order]
for i in range(2):
 if v[np.argmax(abs(v[:,i])),i]<0:v[:,i]*=-1
rng=np.random.default_rng(42)
bg=rng.choice(np.flatnonzero(~y),size=2500,replace=False)
chosen=np.r_[bg,np.flatnonzero(y&~tie),np.flatnonzero(tie)[:1]]
pos=(E[chosen]-mu)@v
write('cadets_projection.csv',['entity','class','pc1','pc2'],zip(chosen,['Negative']*len(bg)+['Other positive']*58+['Tied group'],*pos.T))
vfrac=100*ev[order]/ev.sum()
write('cadets_variance.csv',['pc1','pc2'],[vfrac])
print(E.shape,vfrac,pos.min(0),pos.max(0))
