"""Recompute both threshold protocols from one frozen, complete prediction set."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score

ROOT=Path(__file__).resolve().parents[1]


def best_threshold(score,y):
    order=np.argsort(-score,kind='stable');s=score[order];v=y[order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tp=np.cumsum(v,dtype=np.int64)[ends];f=2*tp/(ends+1+int(y.sum()))
    return float(s[ends[int(np.argmax(f))]])


def measures(ids,score,y,tau):
    if len(ids)!=len(set(ids.tolist())) or not np.isfinite(score).all():raise ValueError('Identity/score integrity failure')
    alarm=score>=tau;tp=int(np.sum(alarm&(y==1)));fp=int(np.sum(alarm&(y==0)))
    fn=int(y.sum())-tp;tn=len(y)-int(y.sum())-fp
    p=tp/max(tp+fp,1);r=tp/max(tp+fn,1)
    rank=np.lexsort((ids,-score));v=y[rank]
    ap=np.sum(np.cumsum(v)*v/np.arange(1,len(v)+1))/int(y.sum())
    row=dict(units=len(y),positives=int(y.sum()),negatives=len(y)-int(y.sum()),
             grouped_ap=100*average_precision_score(y,score),rank_ap=100*float(ap),
             auc=100*roc_auc_score(y,score),precision=100*p,recall=100*r,
             f1=100*2*p*r/max(p+r,1e-12),fpr=100*fp/max(fp+tn,1),
             accuracy=100*(tp+tn)/len(y),tp=tp,fp=fp,fn=fn,tn=tn,threshold=tau)
    for k in (10,25,50,100,500,1000,10000):
        n=min(k,len(v));hits=int(v[:n].sum());row[f'hits_at_{k}']=hits;row[f'p_at_{k}']=100*hits/n;row[f'r_at_{k}']=100*hits/int(y.sum())
    return row


def evaluate(dataset,seed,variant):
    home=ROOT/'results'/variant/dataset/f'seed{seed}'
    seal=json.loads((home/'SCORE_SEAL.json').read_text(encoding='utf-8'))
    for filename,expected in seal['score_files'].items():
        digest=hashlib.sha256((home/filename).read_bytes()).hexdigest()
        if digest!=expected:raise ValueError('Score/checkpoint seal changed')
    data=np.load(home/'TARGET_SCORES.npz');gold=np.load(ROOT/'data'/dataset/'labels.npz')
    if not np.array_equal(data['ids'],gold['ids']):raise ValueError('Complete identity mapping failed')
    ids,score,y=data['ids'],data['score'],gold['labels']
    rows=[]
    for protocol,tau in [('reference_q99',seal['threshold']),('retrospective_test_max_F1',best_threshold(score,y))]:
        rows.append(dict(dataset=dataset,method=variant,seed=seed,granularity=seal['granularity'],protocol=protocol,
                         evaluated_population='complete frozen target population; no neighborhood dilation',
                         label_definition='historical ThreaTrace benchmark entity labels' if seal['granularity']=='entity' else 'provided graph/batch scenario labels',
                         **measures(ids,score,y,tau)))
    if rows[0]['grouped_ap']!=rows[1]['grouped_ap'] or rows[0]['auc']!=rows[1]['auc']:raise ValueError('Threshold changed ranking metrics')
    (home/'METRICS.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    # All frozen rows retained. Optional MAGIC TRACE population is a separate
    # publication-replay analysis, never substituted for the full population.
    if dataset=='trace':
        manifest=json.loads((ROOT/'data'/dataset/'MANIFEST.json').read_text(encoding='utf-8'))
        test=manifest['split']['test'];graphs={g['tag']:g for g in manifest['graphs']}
        prefix=sum(graphs[tag]['nodes'] for tag in test[:-1]);keep=(ids>=prefix)|(y==1)
        replay=[]
        for protocol,tau in [('reference_q99',seal['threshold']),('retrospective_test_max_F1',best_threshold(score[keep],y[keep]))]:
            replay.append(dict(dataset=dataset,method=variant,seed=seed,protocol=protocol,
                 population='official MAGIC eval.py TRACE rule: last test graph plus labelled positives from earlier graphs',
                 annotation_dependent_population=True,**measures(ids[keep],score[keep],y[keep],tau)))
        (home/'MAGIC_TRACE_POPULATION_REPLAY.json').write_text(json.dumps(replay,indent=2),encoding='utf-8')
    collect()
    print(dataset,variant,seed,'AP',rows[0]['grouped_ap'],'fixed F1',rows[0]['f1'],'retrospective F1',rows[1]['f1'],flush=True)


def collect():
    rows=[]
    for path in sorted((ROOT/'results').glob('*/*/seed*/METRICS.json')):rows.extend(json.loads(path.read_text(encoding='utf-8')))
    if not rows:return
    path=ROOT/'ALL_MEASURED_RESULTS.csv';temporary=path.with_suffix('.csv.tmp')
    with temporary.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    __import__('os').replace(temporary,path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--variant',default='EDAPT')
    a=p.parse_args();evaluate(a.dataset,a.seed,a.variant)
