#!/usr/bin/env python3
"""Audit paired scorer conditions from REAL identity-keyed reference & target scores.

CSV schema:
 task,run_id,condition,split,unit_id,score,label
 'split' is reference or target. Reference label must be blank; target label 0/1.
 One row per unit/condition/run/split. Pair conditions by common task/run and
 explicit unit IDs, never by row position. Scores must be finite.

Outputs one row per task/run/condition and one paired delta row per two
 conditions. This does not reconstruct embeddings or isolate causal changes
 that were not actually held fixed in the experimental procedure.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from audit_helpers import provenance

QUANTILES = [0.5, 0.90, 0.95, 0.99]

def ap_grouped(s, y):
    y = np.asarray(y, dtype=bool)
    order = np.argsort(-s, kind='stable')
    z = np.asarray(s)[order]
    v = y[order]
    ends = np.r_[np.where(z[:-1] != z[1:])[0], len(z)-1]
    cumul = np.cumsum(v)
    hits = cumul[ends] - np.r_[0, cumul[ends[:-1]]]
    return float(np.sum(hits * cumul[ends] / (ends+1)) / np.sum(v)) if np.any(v) else float('nan')

def qvals(x, prefix):
    return {f'{prefix}_q{int(q*100):02d}': float(np.quantile(x,q,method='linear')) for q in QUANTILES}

def assess(r, t, y):
    cutoff = float(np.quantile(r,.99,method='linear'))
    chosen=t>=cutoff
    positive=y==1
    tp=int(np.sum(chosen&positive));fp=int(np.sum(chosen&~positive))
    fn=int(np.sum(~chosen&positive));tn=int(np.sum(~chosen&~positive))
    nneg=fp+tn;npos=tp+fn
    f1=2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.
    rec=tp/npos if npos else float('nan')
    fpr=fp/nneg if nneg else float('nan')
    return {'n_reference':len(r),'n_target':len(t),'n_positive':npos,'n_negative':nneg,
            'q99_cutoff':cutoff,'TP':tp,'FP':fp,'FN':fn,'TN':tn,
            'grouped_AP_pct':100*ap_grouped(t,y),'reference_q99_F1_pct':100*f1,
            'recall_pct':100*rec,'FPR_pct':100*fpr,
            'FP_per_10000_scored_units':10000*fp/len(t),
            'FP_per_10000_negatives':10000*fpr,
            'target_positive_above_cutoff_pct':100*rec,
            'target_negative_above_cutoff_pct':100*fpr,
            **qvals(r,'ref'),**qvals(t[y==0],'target_neg'),**qvals(t[y==1],'target_pos')}

def load(path):
    cols={'task','run_id','condition','split','unit_id','score','label'}
    df=pd.read_csv(path,dtype={'task':str,'run_id':str,'condition':str,'split':str,'unit_id':str})
    if not cols.issubset(df): raise ValueError(f'Missing: {cols-set(df.columns)}')
    if not set(df.split)=={'reference','target'}: raise ValueError('Require reference AND target')
    if df[['task','run_id','condition','split','unit_id','score']].isna().any().any():
        raise ValueError('Missing required value, including explicit unit ID')
    if df.duplicated(['task','run_id','condition','split','unit_id']).any():
        raise ValueError('Duplicate unit IDs in same condition')
    if not np.isfinite(df.score.to_numpy(float)).all():raise ValueError('Non-finite scores')
    if not df[df.split=='reference'].label.isna().all():
        raise ValueError('Reference must not carry target label')
    if not df[df.split=='target'].label.isin([0,1]).all():
        raise ValueError('Target labels require 0 or 1')
    return df

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',required=True);p.add_argument('--output-prefix',required=True)
    a=p.parse_args()
    df=load(a.csv)
    rows=[];pairs=[]
    for (task,run),batch in df.groupby(['task','run_id'],sort=True):
        conds=sorted(batch.condition.unique())
        if len(conds)!=2:raise ValueError(f'{task}/{run}: require exactly 2 paired conditions, got {conds}')
        values={}; ids={}; labs={}
        for cond in conds:
            sub=batch[batch.condition==cond]
            r=sub[sub.split=='reference'].sort_values('unit_id')
            t=sub[sub.split=='target'].sort_values('unit_id')
            if len(r)<2 or len(t)<2: raise ValueError('Requires at least two reference and target scores')
            if set(r.unit_id)&set(t.unit_id):raise ValueError('Reference/target identity overlap')
            y=t.label.to_numpy(int)
            if not (np.any(y==0) and np.any(y==1)):raise ValueError('Target requires both label classes')
            values[cond]=(r.score.to_numpy(float),t.score.to_numpy(float),y)
            ids[cond]=(r.unit_id.to_numpy(),t.unit_id.to_numpy())
            labs[cond]=y
        a0,b0=conds
        if not (np.array_equal(ids[a0][0],ids[b0][0]) and np.array_equal(ids[a0][1],ids[b0][1])
                and np.array_equal(labs[a0],labs[b0])):
            raise ValueError(f'{task}/{run}: identity/label mismatch; stop rather than positional pairing')
        curr={}
        for cond in conds:
            r,t,y=values[cond]
            curr[cond]=assess(r,t,y)
            rows.append({'task':task,'run_id':run,'condition':cond,**curr[cond]})
        pairs.append({'task':task,'run_id':run,'first_condition':a0,'second_condition':b0,
                      **{f'delta_{key}':curr[b0][key]-curr[a0][key]
                         for key in ['grouped_AP_pct','reference_q99_F1_pct','q99_cutoff','TP','FP','FN','TN','FPR_pct']}})
    prefix=Path(a.output_prefix);prefix.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(str(prefix)+'_conditions.csv',index=False)
    pd.DataFrame(pairs).to_csv(str(prefix)+'_paired.csv',index=False)
    manifest={'status':'Computed from supplied input only','input_file':str(a.csv),
              'n_paired_cases':len(pairs),'reference_quantile':'numpy linear',
              'prediction_rule':'score >= reference q99','data_validation':'explicit matching IDs and labels',
              'provenance':provenance([a.csv]),
              'interpretation':'Quantile/threshold associations; not proof of cause without matching experiment controls'}
    Path(str(prefix)+'_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
