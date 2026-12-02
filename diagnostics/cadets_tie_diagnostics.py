#!/usr/bin/env python3
"""Locate score-tied annotated-positive blocks from an archived CADETS NPZ.

NPZ required keys: scores (N,), labels (N,) where 1=benchmark positive,
entity_ids (N,). Optional keys: features (N,D), embeddings (N,D), knn_denoms (N,).
Works per seed/checkpoint: never pools dissimilar seeds before diagnosing ties.
"""
import argparse, json
from pathlib import Path
import numpy as np
from audit_helpers import provenance

def unique_rows_count(x):
    if x.ndim!=2: raise ValueError('features/embeddings must have shape N x D')
    return int(np.unique(x,axis=0).shape[0])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--npz',required=True)
    ap.add_argument('--out',required=True)
    a=ap.parse_args()
    with np.load(a.npz,allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    for k in ('scores','labels','entity_ids'):
        if k not in data: raise ValueError('missing key '+k)
    s=np.asarray(data['scores']);y=np.asarray(data['labels']);ids=data['entity_ids']
    if s.ndim!=1 or y.ndim!=1 or ids.ndim!=1 or len(s)!=len(y) or len(s)!=len(ids):raise ValueError('vector shapes incompatible')
    if not np.isfinite(s).all() or not np.isin(y,[0,1]).all():raise ValueError('invalid scores/labels')
    if len(np.unique(ids))!=len(ids):raise ValueError('duplicate IDs')
    if not len(s) or not np.any(y==1):raise ValueError('requires nonempty scores and positive labels')
    positives=s[y==1]
    distinct,counts=np.unique(positives,return_counts=True)
    k=int(np.argmax(counts));score=distinct[k];n=int(counts[k]); mask=(y==1)&(s==score)
    n_ahead=int(np.sum((y==0)&(s>score)))
    n_equal_neg=int(np.sum((y==0)&(s==score)))
    out={'N':len(s),'positives':int(np.sum(y)),'largest_positive_tied_block':n,
         'block_fraction_of_positives':float(n/len(positives)),
         'negative_scores_strictly_above_block':n_ahead,
         'negatives_exactly_equal_to_block':n_equal_neg,
         'score_dtype':str(s.dtype),
         'block_float_hex':float(score).hex()}
    for name in ('features','embeddings'):
        if name in data:
            x=data[name]
            if len(x)!=len(s):raise ValueError(name+' incorrect N')
            out[name+'_n_exact_unique_rows_in_positive_block']=unique_rows_count(x[mask])
            out[name+'_block_dtype']=str(x.dtype)
    if 'knn_denoms' in data:
        d=data['knn_denoms']
        if len(d)!=len(s):raise ValueError('knn_denoms incorrect N')
        out['positive_block_knn_denominator_quantiles']=np.quantile(d[mask],[0,.01,.5,.99,1]).tolist()
        out['positive_block_knn_denominator_nonpositive']=int(np.sum(d[mask]<=0))
    out['provenance']=provenance([a.npz])
    destination=Path(a.out)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
