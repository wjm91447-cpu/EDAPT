#!/usr/bin/env python3
"""Descriptive graph-level resampling of a fixed Wget score archive.

Input CSV columns:
 reference: run_id,reference_id,score
 target:    run_id,target_id,score,label

Requirements: exact graph identity and 20 disjoint normal references per run;
 identical reference-ID sets across runs; no target labels used to set q99.
Only computes new statistics from supplied, real archived scores. Never trains a model.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from audit_helpers import provenance


def f1_at(scores, labels, cutoff):
    pred = scores >= cutoff
    truth = labels.astype(bool)
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    tn = int(np.sum(~pred & ~truth))
    denom = 2 * tp + fp + fn
    return (2 * tp / denom if denom else 0.0), (tp, fp, fn, tn)


def load_csv(path, kind, id_field):
    df = pd.read_csv(path, dtype={'run_id':str, id_field:str})
    fields = {'run_id', id_field, 'score'} | ({'label'} if kind == 'target' else set())
    missing = fields - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing {sorted(missing)}')
    if df[list(fields)].isna().any().any():
        raise ValueError(f'{path}: null required values')
    if df.duplicated(['run_id', id_field]).any():
        raise ValueError(f'{path}: duplicate (run_id,{id_field}) pairs')
    if not np.isfinite(df['score'].to_numpy(float)).all():
        raise ValueError(f'{path}: non-finite scores')
    if kind == 'target' and not df['label'].isin([0, 1]).all():
        raise ValueError('target labels must be 0 or 1')
    return df


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference',required=True)
    ap.add_argument('--target',required=True)
    ap.add_argument('--iterations',type=int,default=1000)
    ap.add_argument('--rng-seed',type=int,default=20261024)
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    if args.iterations < 100:
        ap.error('iterations must be >= 100')
    ref=load_csv(args.reference,'reference','reference_id')
    target=load_csv(args.target,'target','target_id')
    runs=sorted(set(ref.run_id))
    if set(runs) != set(target.run_id):
        raise ValueError('run IDs differ between reference and target')
    ref_ids=sorted(set(ref[ref.run_id==runs[0]].reference_id))
    if len(ref_ids)!=20:
        raise ValueError(f'expected 20 reference graphs, got {len(ref_ids)}')
    records=[]
    target_keys = None
    target_labels = None
    for run in runs:
        subr=ref[ref.run_id==run].set_index('reference_id').loc[ref_ids]
        if len(subr)!=20 or set(ref[ref.run_id==run].reference_id)!=set(ref_ids):
            raise ValueError(f'run {run} has missing/unmatched reference IDs')
        subt=target[target.run_id==run].sort_values('target_id')
        if len(subt)!=50:
            raise ValueError(f'Wget expected 50 targets, got {len(subt)} for {run}')
        if set(subt.target_id) & set(ref_ids):
            raise ValueError('reference and target graph IDs overlap')
        if target_keys is None:
            target_keys = subt.target_id.to_numpy()
            target_labels = subt.label.to_numpy(int)
        if not np.array_equal(target_keys, subt.target_id.to_numpy()):
            raise ValueError('target graph identities differ across runs')
        if not np.array_equal(target_labels, subt.label.to_numpy(int)):
            raise ValueError('target labels differ across runs')
        if set(subt.label) != {0, 1}:
            raise ValueError('targets require both label classes')
        records.append((run, subr.score.to_numpy(float), subt.score.to_numpy(float),subt.label.to_numpy(int)))
    initial=[]
    for run,r,t,y in records:
        tau=float(np.quantile(r,.99,method='linear'))
        f1,counts=f1_at(t,y,tau)
        initial.append({'run':run,'q99':tau,'F1':f1,'TP_FP_FN_TN':counts})
    rng=np.random.default_rng(args.rng_seed)
    samples=[]
    for _ in range(args.iterations):
        take=rng.integers(0,20,20)  # same graph IDs resampled across all runs
        member=[]
        for _,r,t,y in records:
            tau=float(np.quantile(r[take],.99,method='linear'))
            member.append(f1_at(t,y,tau)[0])
        samples.append(float(np.mean(member)))
    samples=np.asarray(samples)
    out={
       'scope':'20-graph reference bootstrap, same original targets and scores',
       'note':'Empirical resampling distribution, not an external deployment CI',
       'n_runs':len(runs),'n_reference_graphs':20,'n_target_graphs_per_run':50,
       'bootstrap_iterations':args.iterations,'seed':args.rng_seed,
       'full_reference_member_results':initial,
       'full_reference_mean_F1_percent':100*float(np.mean([r['F1'] for r in initial])),
       'bootstrap_mean_F1_percent':100*float(samples.mean()),
       'bootstrap_sd_F1_percentage_points':100*float(samples.std(ddof=1)),
       'bootstrap_2p5_97p5_percentiles_F1_percent':(100*np.quantile(samples,[.025,.975])).tolist(),
       'provenance':provenance([args.reference,args.target]),
    }
    destination=Path(args.out)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(out,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
