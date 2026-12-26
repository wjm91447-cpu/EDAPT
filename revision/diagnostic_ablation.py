"""Run paired information ablations on the EDAPT v1 archive and pinned PIDSMaker metrics."""
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from sklearn.metrics import average_precision_score as ap_score, balanced_accuracy_score, confusion_matrix, roc_auc_score

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'analysis'))
from alert_transitions import transitions

def evaluator(repo):
    # Execute exactly the three upstream definitions, avoiding unrelated viz/database imports.
    src = repo/'pidsmaker/detection/evaluation_methods/evaluation_utils.py'
    tree = ast.parse(src.read_text(encoding='utf8'))
    names = {'compute_topk_metrics', 'classifier_evaluation', 'compute_mcc'}
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    assert len(tree.body) == 3
    namespace = dict(globals(), log=print)
    exec(compile(tree, str(src), 'exec'), namespace)
    return namespace['classifier_evaluation'], hashlib.sha256(src.read_bytes()).hexdigest()

def load_array(archive, name):
    return np.load(io.BytesIO(archive.read('EDAPT/'+name)),allow_pickle=False)

def read_csv(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read('EDAPT/analysis/'+name+'.csv').decode('utf-8-sig'))))

def grouped_contributions(scores, positive, subset, *, return_standalone=False):
    """Allocate original AP to a positive subset and its complement."""
    if not np.isfinite(scores).all() or not positive.any() or np.any(subset & ~positive):
        raise ValueError("Require finite scores and a subset of a nonempty positive class.")
    order = np.argsort(-scores, kind='stable')
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(order)-1]
    cumulative = np.cumsum(positive[order])[ends]
    precision = cumulative/(ends+1)
    steps = np.diff(np.r_[0, cumulative])
    inside = np.diff(np.r_[0, np.cumsum(subset[order])[ends]])
    allocation = np.array([inside, steps-inside]) @ precision / positive.sum()
    if not return_standalone:
        return allocation

    # Reuse the sorted score groups. Removing only the specified positives
    # leaves all negatives in place, including negatives tied with the subset.
    remaining = steps - inside
    active = remaining > 0
    standalone = None
    if active.any():
        retained_count = ends + 1 - np.cumsum(inside)
        retained_precision = np.cumsum(remaining)[active] / retained_count[active]
        standalone = float(remaining[active] @ retained_precision / remaining.sum())
    return allocation, standalone


def ranking(archive, seed):
    lab = load_array(archive,'training/data/cadets/labels.npz')
    data = load_array(archive,f'runs/EDAPT-distance/cadets/seed{seed}/TARGET_SCORES.npz')
    assert np.array_equal(lab['ids'],data['ids'])
    y, s = lab['labels'].astype(bool), data['score']
    values, count = np.unique(s[y],return_counts=True)
    block = y & (s==values[count.argmax()])
    assert block.sum()==12788
    above = s>=s[block][0]
    grouped, remainder = 100*grouped_contributions(s,y,block)
    assert np.isclose(grouped,100*block.sum()/y.sum()*y[above].mean())
    assert np.isclose(grouped+remainder,100*ap_score(y,s))
    order = np.lexsort((lab['ids'],-s))
    precision = np.cumsum(y[order])/np.arange(1,len(s)+1)
    canonical = 100*precision[block[order]].sum()/y.sum()
    expected = next(r for r in read_csv(archive,'cadets_ap_contributions')
                    if r['method']=='EDAPT-distance' and int(r['seed'])==seed)
    assert abs(grouped-float(expected['grouped_block_contribution_pp']))<1e-8
    assert abs(canonical-float(expected['rank_block_contribution_pp']))<1e-8
    return dict(grouped=grouped,remainder=remainder,canonical=canonical,reference_pp=float(expected["grouped_block_contribution_pp"]), error_pp=abs(grouped-canonical))

def turnover(archive, task, seed):
    lab = load_array(archive,f'training/data/{task}/labels.npz')
    y = lab['labels']
    decisions = []
    if task=='theia':
        for model in ['EDAPT-U-r34','EDAPT-U-r34-oas']:
            base = f'runs/{model}/theia/seed{seed}/'
            data = load_array(archive,base+'TARGET_SCORES.npz')
            assert np.array_equal(data['ids'],lab['ids'])
            decisions.append(data['score']>=load_array(archive,base+'REFERENCE_COMPONENTS.npz')['threshold'].item())
    else:
        # TRACE score arrays follow the archived target order (as in Table 6).
        for suffix in ['-cap-control','']:
            data = load_array(archive,f'analysis/trace/EDAPT-full-index{suffix}/seed{seed}/scores.npz')
            decisions.append(data['target_score']>=data['threshold'].item())
    a,b = decisions
    assert a.shape==b.shape==y.shape
    enter,leave,*_ = transitions(a,b,y)
    truth = int(np.sum((a!=b)&(y==0)))
    net = abs(int(np.sum(a&(y==0)))-int(np.sum(b&(y==0))))
    assert truth==enter+leave and net==abs(enter-leave)
    return dict(entered=enter,exited=leave,changed=truth,net=net,hidden=truth-net)

def sensitivity(archive,seed,metric):
    def select(name):
        return [r for r in read_csv(archive,'wget_primary_'+name) if r['run_id']==f'EDAPT-distance_seed{seed}']
    targets, refs = select('target'),select('reference')
    assert len({r['target_id'] for r in targets})==50 and len({r['reference_id'] for r in refs})==20
    assert not {r['target_id'] for r in targets} & {r['reference_id'] for r in refs}
    s = np.array([float(r['score']) for r in targets])
    y = np.array([int(r['label']) for r in targets])
    ref = np.array([float(r['score']) for r in refs])
    base = s>=np.quantile(ref,.99)
    stats = metric(y,base,s)
    # Negative control for identity loss: exchange two positive scores, never labels.
    swapped = s.copy()
    first = np.flatnonzero(base & (y==1))[0]
    second = np.flatnonzero(~base & (y==1))[0]
    swapped[first], swapped[second] = s[second], s[first]
    mask = swapped>=np.quantile(ref,.99)
    control = metric(y,mask,swapped)
    assert stats==control and int(sum(mask!=base))==2
    affected = set()
    detail = []
    for i,r in enumerate(refs):
        remaining = np.delete(ref,i)
        changed = s>=np.quantile(remaining,.99)
        # Independent order-statistic check for m=19 and linear q99.
        ordered = sorted(remaining)
        assert np.array_equal(changed, s>=(.18*ordered[-2]+.82*ordered[-1]))
        ids = set(np.flatnonzero(changed!=base))
        affected.update(ids)
        detail.append(dict(omitted=r['reference_id'],flips=len(ids),metrics=metric(y,changed,s)))
    return dict(affected=len(affected),pairs=sum(r['flips'] for r in detail),
                active=sum(r['flips']>0 for r in detail),base=stats,omissions=detail,permuted=control,
                swap_ids=[targets[i]["target_id"] for i in (first,second)])

def collisions(metric):
    # At least 100 observations so the upstream routine includes all three top-K cutoffs.
    y = np.r_[1,1,np.zeros(98,dtype=int)]
    s = np.r_[.95,.88,.75,.52,np.linspace(.4,.01,96)]
    other = s.copy()
    other[1] = other[0]
    swap = s.copy()
    swap[[2,3]] = swap[[3,2]]
    def report(scores,tau):
        return metric(y,scores>=tau,scores)
    def max_contribution(scores):
        return max(float(np.mean(y[scores>=v])*np.sum((scores==v)&(y==1))/sum(y)) for v in set(scores))
    ref_a = np.r_[np.full(19,.45),.65]
    ref_b = np.full(20,np.quantile(ref_a,.99))
    def unstable(r):
        return int(np.sum(np.any([(s>=np.quantile(np.delete(r,i),.99))!=(s>=np.quantile(r,.99))
                                  for i in range(len(r))],axis=0)))
    common = report(s,.6)
    assert common==report(other,.6)==report(swap,.6)==report(s,np.quantile(ref_a,.99))==report(s,np.quantile(ref_b,.99))
    return dict(shared=common,largest_group=[max_contribution(s),max_contribution(other)],
                changed_negatives=[0,int(sum((s>=.6)!=(swap>=.6)))],
                unstable_targets=[unstable(ref_b),unstable(ref_a)])

def main():
    metric,digest = evaluator(Path(sys.argv[2]))
    rows = []
    with zipfile.ZipFile(sys.argv[1]) as archive:
        for seed in range(5):
            rows.append(dict(seed=seed,rank=ranking(archive,seed),theia=turnover(archive,'theia',seed),
                             trace=turnover(archive,'trace',seed),wget=sensitivity(archive,seed,metric)))
    summary = {t:{k:float(np.mean([r[t][k] for r in rows])) for k in rows[0][t] if isinstance(rows[0][t][k], (float,int,np.number))}
               for t in ['rank','theia','trace','wget']}
    report = dict(means=summary,controls=collisions(metric),evaluator_sha256=digest,runs=rows)
    print(summary,report['controls'])
    (here/'diagnostics.json').write_text(json.dumps(report,indent=2,default=int),encoding='utf8')

if __name__=='__main__':
    main()
