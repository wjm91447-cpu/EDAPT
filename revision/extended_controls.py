"""Structural verification, disjoint calibration replay and exact deletion frequencies."""
from pathlib import Path
from itertools import combinations_with_replacement
import json
import sys
import zipfile
import numpy as np
from sklearn.metrics import f1_score, average_precision_score
from diagnostic_ablation import load_array
from ablation_checks import envelope

root = Path(__file__).resolve().parent

def deletion_counts(reference, scores, q):
    """Count the reference deletions that flip each decision via O(1) order-statistic reads."""
    r = np.sort(np.asarray(reference,dtype=np.float64))
    m = len(r)
    if m < 2 or not 0 <= q <= 1 or not np.isfinite(r).all() or not np.isfinite(scores).all():
        raise ValueError('Finite scores, m >= 2 and a quantile in [0,1] required')
    h_full = (m-1)*q
    j_full = int(np.floor(h_full))
    tau = float(r[-1]) if j_full >= m-1 else float((1-(h_full-j_full))*r[j_full]+(h_full-j_full)*r[j_full+1])
    h = (m-2)*q
    k = int(np.floor(h))
    alpha = h - k
    # Deletions in the same rank interval yield the same interpolated cutoff.
    groups = [(0,k+1),(k+1,1),(m-1,m-k-2)]
    base = scores >= tau
    changes = np.zeros(len(scores),dtype=int)
    for index, weight in groups:
        if weight:
            e0 = r[k + (1 if index <= k else 0)]
            if k < m - 2:
                e1 = r[k + 1 + (1 if index <= k + 1 else 0)]
                limit = (1.0 - alpha) * e0 + alpha * e1
            else:
                limit = e0
            changes += weight*((scores>=limit)!=base)
    return changes

def verify(r,s,q):
    counts = deletion_counts(r,s,q)
    reference = np.asarray(r,dtype=float)
    cuts = np.quantile(np.array([np.delete(reference,i) for i in range(len(r))]),q,axis=1)
    truth = np.sum((s[:,None]>=cuts)!=(s[:,None]>=np.quantile(reference,q)),axis=1)
    np.testing.assert_array_equal(counts,truth)
    np.testing.assert_array_equal(counts>0,envelope(reference,s,q))
    return counts

def structural(z):
    lab = load_array(z,'training/data/cadets/labels.npz')
    graph = load_array(z,'training/data/cadets/test0.npz')
    ids, y = lab['ids'], lab['labels'].astype(bool)
    np.testing.assert_array_equal(ids,np.arange(len(y)))
    x = graph['x']
    src,dst = graph['edge_index']
    embedding = load_array(z,'runs/Spread-r34/cadets/seed0/frozen_vectors/test0.npy')
    rows = []
    for seed in range(5):
        run = load_array(z,f'runs/EDAPT-distance/cadets/seed{seed}/TARGET_SCORES.npz')
        np.testing.assert_array_equal(ids, run['ids'])
        s = run['score']
        scores,counts = np.unique(s[y],return_counts=True)
        block = y & (s==scores[counts.argmax()])
        anchor = np.flatnonzero(block)[0]
        same_features = np.all(x==x[anchor],axis=1)
        edges = np.flatnonzero(dst==anchor)
        assert len(edges)==1 and not np.any(src==anchor)
        e = edges[0]
        alike = (src==src[e]) & (graph['etype']==graph['etype'][e])
        same_structure = same_features & (np.bincount(dst[alike],minlength=len(y))==1)
        same_structure &= (np.bincount(dst,minlength=len(y))==1) & (np.bincount(src,minlength=len(y))==0)
        same_embedding = np.all(embedding==embedding[anchor],axis=1)
        rows.append(dict(seed=seed,anchor=int(anchor), positive_count=int(block.sum()),
                         feature_count=int(same_features.sum()), structure_count=int(same_structure.sum()),
                         embedding_count=int(same_embedding.sum()),
                         feature_disagreement=int((same_features!=same_embedding).sum()),
                         structure_disagreement=int((same_structure!=same_embedding).sum()),
                         score_disagreement=int(((s==s[anchor])!=same_embedding).sum())))
    return rows

def native_holdout(task):
    saved = np.load(root/(task+'.npz'))
    rows = []
    for split,(ids,y,s,fit) in enumerate(zip(saved['ids'],saved['labels'],saved['scores'],saved['fit_ids'])):
        # The native split shuffles benign IDs. Use its order, without inspecting scores.
        benign = np.flatnonzero(y==0)
        pool = benign[:len(benign)//2]
        target = np.setdiff1d(np.arange(len(ids)),pool)
        assert len(np.unique(np.r_[fit,ids[pool],ids[target]]))==len(fit)+len(ids)
        r,score,truth = s[pool].astype(float),s[target],y[target]
        tau = np.quantile(r,.99)
        pred = score>=tau
        previous = score>=np.quantile(saved['normal'][split],.99)
        counts = verify(r,score,.99)
        maximum_only = (score>=np.quantile(np.sort(r)[:-1],.99))!=pred
        # Give the distance proxy an oracle budget equal to the true affected set size.
        near = np.zeros(len(target),bool)
        order = np.lexsort((ids[target],np.abs(score-tau)))
        near[order[:np.count_nonzero(counts)]]=True
        rows.append(dict(split=split,reference_n=len(r),target_n=len(score),ap=average_precision_score(truth,score),
                         fitting_f1=f1_score(truth,previous),heldout_f1=f1_score(truth,pred),
                         fp=int(np.sum(pred & (truth==0))),fn=int(np.sum(~pred & (truth==1))),
                         changed=int(sum(previous!=pred)),sensitive=int(sum(counts>0)),
                         nearest_misses=int(sum((counts>0)&~near)),
                         max_only_misses=int(sum((counts>0)&~maximum_only)),
                         flip_pairs=int(counts.sum()), one_deletion_mean=float(counts.sum()/len(r))))
    return dict(means={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='split'},
                runs=rows)

def main():
    boundary = 0
    for m in range(2,8):
        for values in combinations_with_replacement([0.,1.,2.],m):
            for q in [0.,.25,.5,.75,.99,1.]:
                targets = np.unique(np.r_[values,np.quantile(values,q),np.quantile(values[:-1],q),
                                          np.quantile(values[1:],q)])
                verify(values,targets,q)
                boundary += 1
    with zipfile.ZipFile(sys.argv[1]) as z:
        output = dict(cadets=structural(z),boundary=boundary)
    print(output['cadets'][0])
    for task in ['wget','streamspot']:
        output[task] = native_holdout(task)
        print(task,output[task]['means'])
    (root/'extended.json').write_text(json.dumps(output,indent=2),encoding='utf8')

if __name__=='__main__':
    main()
