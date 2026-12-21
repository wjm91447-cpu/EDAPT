"""Independent checks of influence sets and diagnostic losses, including native MAGIC."""
from pathlib import Path
import json
import itertools
import sys
import zipfile
import numpy as np
from sklearn.metrics import f1_score, average_precision_score
from diagnostic_ablation import read_csv

root = Path(__file__).resolve().parent

def envelope(ref, scores, q):
    # Delete the maximum or the minimum, retaining duplicates.
    r = np.sort(ref)
    lo = np.quantile(r[:-1],q)
    hi = np.quantile(r[1:],q)
    return (scores>=lo) & (scores<hi)

def exhaustive(ref, scores, q):
    baseline = scores>=np.quantile(ref,q)
    thresholds = np.quantile(np.array([np.delete(ref,i) for i in range(len(ref))]),q,axis=1)
    return np.any((scores[:,None]>=thresholds)!=baseline[:,None],axis=1)

def check_boundaries():
    checks = 0
    for m in range(2,8):
        for ref in itertools.combinations_with_replacement([0.,1.,2.],m):
            for q in [0.,.25,.5,.75,.99,1.]:
                scores = np.unique(np.r_[ref,np.quantile(ref,q),np.quantile(ref[1:],q),np.quantile(ref[:-1],q)])
                np.testing.assert_array_equal(envelope(ref,scores,q),exhaustive(ref,scores,q))
                checks += 1
    return checks

def check_magic(task):
    saved = np.load(root/f'{task}.npz')
    report = json.loads((root/f'{task}.json').read_text())
    results = []
    for i,row in enumerate(report['splits']):
        s,y,r,ids,fit = (saved[k][i] for k in ['scores','labels','normal','ids','fit_ids'])
        assert len(np.unique(np.r_[ids,fit]))==len(ids)+len(fit)
        selected = s>=row['selected_tau']
        replay = s>=np.quantile(r,.99)
        np.testing.assert_allclose([average_precision_score(y,s),f1_score(y,selected),f1_score(y,replay)],
                                   [row['ap'],row['selected_f1'],row['q99_f1']])
        marked = envelope(r,s,.99)
        np.testing.assert_array_equal(marked,exhaustive(r,s,.99))
        results.append([row['ap'],row['selected_f1'],row['q99_f1'],sum(selected & ~replay & (y==1)),
                        sum(selected & ~replay & (y==0)), sum(selected!=replay),sum(marked)])
    return {'columns':['AP','selected F1','q99 F1','positive exits','negative exits','changed','sensitive'],
            'means':np.mean(results,axis=0).tolist(),'sd':np.std(results,axis=0,ddof=1).tolist(),
            'deletions':int(saved['normal'].size)}

def check_archive(path):
    metrics = json.loads((root/'diagnostics.json').read_text())
    with zipfile.ZipFile(path) as z:
        refs = read_csv(z,'wget_primary_reference')
        targets = read_csv(z,'wget_primary_target')
    variants = ['all_proxies','minus_rank','minus_transitions','minus_calibration','complete','maximum_only']
    losses = {v: [] for v in variants}
    for row in metrics['runs']:
        def scores(rows):
            return np.array([float(r['score']) for r in rows if r['run_id']==f"EDAPT-distance_seed{row['seed']}"])
        r,s = scores(refs),scores(targets)
        truth = exhaustive(r,s,.99)
        np.testing.assert_array_equal(truth,envelope(r,s,.99))
        assert truth.sum()==row['wget']['affected']
        # A one-sided check tests only the highest-scoring reference.
        maximum_only = (s>=np.quantile(np.sort(r)[:-1],.99))!=(s>=np.quantile(r,.99))
        group = row['rank']
        for variant in variants:
            rank = group['canonical'] if variant in ('minus_rank','all_proxies') else group['grouped']
            estimates = []
            for task in ['theia','trace']:
                counts = row[task]
                if variant in ('minus_transitions','all_proxies'):
                    estimates.append(counts['net'])
                else:
                    estimates.append(counts['entered'] + counts['exited'])
            if variant in ('minus_calibration','all_proxies'):
                flags = np.zeros(s.shape,dtype=bool)
            elif variant=='maximum_only':
                flags = maximum_only
            else:
                flags = envelope(r,s,.99)
            losses[variant].append([abs(rank-group['reference_pp']),
                                    abs(estimates[0]-row['theia']['changed']),
                                    abs(estimates[1]-row['trace']['changed']),
                                    int(sum(flags!=truth))])
    return dict(columns=['CADETS pp','THEIA negatives','TRACE negatives','Wget targets'],
                per_seed_errors=losses,
                mean_errors={k:np.mean(v,axis=0).tolist() for k,v in losses.items()})

if __name__=='__main__':
    result = dict(boundary_cases=check_boundaries(),archive=check_archive(sys.argv[1]),
                  wget=check_magic('wget'),streamspot=check_magic('streamspot'))
    print(result)
    (root/'checks.json').write_text(json.dumps(result,indent=2),encoding='utf8')
