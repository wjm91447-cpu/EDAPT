from pathlib import Path
import csv,numpy as np
D=Path(__file__).resolve().parent/'data'
def rows(n):
    with (D/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(n,fields,values):
    with (D/n).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(values)
root=D.parents[2]
out=[]
y=np.load(root/'training/data/trace/labels.npz')['labels'].astype(bool)
for index,method in [('Full','EDAPT-full-index'),('Capped','EDAPT-full-index-cap-control')]:
    for seed in range(5):
        d=np.load(root/'analysis/trace'/method/f'seed{seed}'/'scores.npz')
        s,r=d['target_score'],d['reference_score']
        pos,neg=np.sort(s[y]),np.sort(s[~y])
        for permil in range(9900,9991):
            q=permil/10000
            th=np.quantile(r.astype(np.float64),q)
            # Cast cutoff to the stored score precision for the >= comparison.
            v=np.asarray(th,dtype=s.dtype)
            tp=len(pos)-np.searchsorted(pos,v,'left');fp=len(neg)-np.searchsorted(neg,v,'left')
            if index=='Full' and permil in (9900,9990):
                claimed=next(x for x in rows('trace_pairs.csv') if int(x['seed'])==seed and float(x['q'])==q)
                assert (tp,fp)==(int(claimed['TP']),int(claimed['FP'])),(seed,q,tp,fp,claimed)
            out.append([index,seed,q*100,tp,fp,len(pos)-tp,100*2*tp/(len(pos)+tp+fp)])
write('trace_response.csv',['index','seed','percentile','tp','fp','fn','f1'],out)
labs=np.load(root/'training/data/cadets/labels.npz')['labels']
print('labels',labs.shape,labs.dtype,np.unique(labs,return_counts=True))
models=D.parents[2]/'runs'
out=[]
for row in rows('cadets_tie_source_all_scores.csv'):
    seed=int(row['seed']);co=row['cohort'];method='EDAPT-distance' if co=='primary' else 'Spread-r34-ratio'
    d=np.load(models/method/'cadets'/f'seed{seed}'/'TARGET_SCORES.npz')
    v=d['score'];ids=d['ids']
    print(co,seed,ids[:2]) if seed==0 else None
    assert np.array_equal(ids,np.arange(len(ids))) or np.array_equal(np.sort(ids),np.arange(len(ids)))
    y=labs[ids]
    order=np.argsort(-v,kind='stable');scores=v[order]
    ends=np.r_[np.flatnonzero(scores[1:]!=scores[:-1]),len(v)-1]
    positive=np.cumsum(y[order],dtype=np.int64)[ends]; inc=np.diff(np.r_[0,positive]); ranks=ends+1
    ap_inc=100*inc*positive/(ranks*int(y.sum()))
    tied=np.where(scores[ends]==float(row['block_score']))[0].item()
    assert inc[tied]==12788 and ranks[tied]==int(row['block_first_rank'])+12787
    for k in np.flatnonzero(inc):
        out.append([co,seed,ranks[k],ap_inc[k],int(k==tied)])
write('cadets_ap_steps.csv',['cohort','seed','end_rank','ap_increment','dominant'],out)
for c in ('primary','C34'):
    total=sum(r[3] for r in out if r[0]==c)/5;print(c, total)
    assert abs(total-({'primary':27.89,'C34':94.9}[c]))<.01


