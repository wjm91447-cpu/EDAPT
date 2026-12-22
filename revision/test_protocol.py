"""Exercise the three protocol modes on archived records, including row permutations."""
from pathlib import Path
import json, zipfile, sys
import numpy as np
from quantile_deletion import deletion_sensitivity_exact
from protocol import evaluate, paired, transfer, calibrated
from diagnostic_ablation import load_array, read_csv

root=Path(__file__).resolve().parent
rng=np.random.default_rng(471)
reports=json.loads((root/'pids_nodes.json').read_text())['runs']
checks=json.loads((root/'diagnostics.json').read_text())['runs']
modes={'scoring':0,'calibration':0,'transfer_windows':0,'ranking':0,'omissions':0}
with zipfile.ZipFile(sys.argv[1]) as z:
    for report in reports:
        task,seed=report['task'],report['seed']
        lab=load_array(z,f'training/data/{task}/labels.npz')
        ids,y=lab['ids'],lab['labels']
        results={}
        for m in (['EDAPT-distance'] if task=='cadets' else ['EDAPT-U-r34','EDAPT-U-r34-oas']):
            base=f'runs/{m}/{task}/seed{seed}/'
            score=load_array(z,base+'TARGET_SCORES.npz')
            np.testing.assert_array_equal(ids,score['ids'])
            s=score['score']
            subset=None
            if task=='cadets':
                vals,cts=np.unique(s[y==1],return_counts=True)
                subset=ids[(y==1)&(s==vals[cts.argmax()])]
            for rule in ['mean','max']:
                order=rng.permutation(len(ids))
                r=evaluate(ids[order],y[order],s[order].astype(float),
                           report[m+'_'+rule+'_val_loss']['cutoff'],strict=True,subset_ids=subset)
                if subset is not None:
                    np.testing.assert_allclose(r['allocation'].sum(),r['ap'])
                    np.testing.assert_allclose(r['allocation'][0]*100,report['group_points'])
                    modes['ranking']+=1
                results[m,rule]=r
            matched=paired(results[m,'mean'],results[m,'max'],'calibration')
            assert matched[0]['hidden']==matched[1]['hidden']==0
            modes['calibration']+=1
        if task=='theia':
            for rule in ['mean','max']:
                changes=paired(results['EDAPT-U-r34',rule],results['EDAPT-U-r34-oas',rule],'scoring')
                assert [len(changes[c][k]) for c in (0,1) for k in ('entered','exited')]==report[rule+'_val_loss_scorer_transition'][:4]
                modes['scoring']+=1
    truth={(r['method'],int(r['seed']),r['window']):r for r in read_csv(z,'trace/crosswindow_results')}
    graphs=json.loads(z.read('EDAPT/training/data/trace/MANIFEST.json').decode('utf-8-sig'))['graphs']
    label=load_array(z,'training/data/trace/labels.npz')['labels']
    for seed in range(5):
        def pool(kind):
            return [r for r in read_csv(z,'wget_primary_'+kind) if r['run_id']==f'EDAPT-distance_seed{seed}']
        ref=[float(r['score']) for r in pool('reference')]
        target=pool('target')
        w=calibrated([r['target_id'] for r in target],[int(r['label']) for r in target],
                     [float(r['score']) for r in target],ref,.99)
        assert len(w['sensitive'])==checks[seed]['wget']['affected']
        modes['omissions']+=len(ref)
        for name in ('EDAPT-full-index','EDAPT-full-index-cap-control'):
            data=load_array(z,f'analysis/trace/{name}/seed{seed}/scores.npz')
            scores=data['target_score']
            windows={}
            offset=0
            for g in graphs:
                if not g['tag'].startswith('test'): continue
                end=offset+int(g['nodes'])
                windows[g['tag']]=(np.arange(offset,end),label[offset:end],scores[offset:end])
                offset=end
            assert offset==len(scores)==len(label)
            for key,row in transfer(windows,np.quantile(data['reference_score'],.999)).items():
                expected=truth[name,seed,key]
                assert (row['tp'],row['fp'])==(int(expected['TP']),int(expected['FP']))
                modes['transfer_windows']+=1
    assert modes['transfer_windows']==50
a=evaluate([1,2],[0,1],[.1,.3],.2)
for b in (evaluate([1,3],[0,1],[.1,.3],.2),evaluate([1,2],[1,1],[.1,.3],.2),evaluate([1,2],[0,1],[.2,.3],.2)):
    try: paired(a,b,'calibration')
    except ValueError: continue
    raise AssertionError('Inconsistent pair accepted')
# Check both endpoint conventions, nontrivial ties and the unlabeled path.
for strict, exits, frac in [(False,[1,2],.5),(True,[3],.25)]:
    old=evaluate([1,2,3,4],None,[.5,.5,.75,1],.5,strict=strict)
    new=evaluate([4,3,2,1],None,[1,.75,.5,.5],.75,strict=strict)
    diff=paired(old,new,'calibration')
    np.testing.assert_array_equal(diff['exited'],exits)
    assert diff['m_tie']==frac and not diff['entered'].size
d=paired(evaluate([1,2,3],[0,0,1],[.3,.6,.9],.5),
         evaluate([1,2,3],[0,0,1],[.6,.3,.9],.5),'scoring')
assert d[0]['turnover_bounds']==(0,2) and d[0]['hidden']==2
print(modes)

# Regression: a weighted sum previously put the inclusive cutoff one ULP too high.
for ref in ([0., 2.1, 2.2], [0., 4.1, 4.2], [1., 2.], [2., 2., 2.],
            [-2.1, -1.6, 0., 0., .25, .25, .3, .9], [0.1, 0.4, 1.8, 1.9]):
    for q in (0., .1, .25, .5, .77, .99, .999, 1.):
        full = np.quantile(ref, q)
        cuts = np.array([np.quantile(np.delete(ref, i), q) for i in range(len(ref))])
        edge = np.r_[full, cuts]
        s = np.r_[np.nextafter(edge, -np.inf), edge, np.nextafter(edge, np.inf)]
        actual = calibrated(np.arange(len(s)), None, s, ref, q)
        expected = ((s[:, None] >= cuts) != (s[:, None] >= full)).sum(axis=1)
        assert actual['cutoff'] == full
        np.testing.assert_array_equal(actual['counts'], expected)
        np.testing.assert_array_equal(actual['sensitive'], np.flatnonzero(expected))
        mask, _, _, low, high = deletion_sensitivity_exact(ref, s, q)
        assert low == cuts.min() and high == cuts.max()
        np.testing.assert_array_equal(mask, expected > 0)
assert calibrated([1], None, [2.198], [0., 2.1, 2.2], .99)['counts'][0] == 1
