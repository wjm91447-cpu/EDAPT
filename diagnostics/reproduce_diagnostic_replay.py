"""Recompute retained scalar diagnostics. Requires Python 3.9+ and NumPy 1.22+.

Wget uses genuine per-graph scores. THEIA, TRACE and CADETS checks use
retained summary rows only; their original score arrays are not bundled.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import numpy as np

ROOT = Path(__file__).resolve().parent
CHECKS = 0


def require(condition, message):
    global CHECKS
    CHECKS += 1
    if not condition:
        raise ValueError(message)


def close(a, b, message, atol=1e-8):
    require(bool(np.isclose(float(a), float(b), rtol=0, atol=atol)), message)


def rows(name):
    with (ROOT / 'data' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(scores, labels, cutoff):
    pred = scores >= cutoff
    truth = labels.astype(bool)
    return tuple(int(np.sum(v)) for v in (pred & truth, pred & ~truth, ~pred & truth, ~pred & ~truth))


def rates(tp, fp, fn, tn):
    return {
        'precision': 100 * tp / (tp + fp) if tp + fp else 0.,
        'recall': 100 * tp / (tp + fn) if tp + fn else 0.,
        'f1': 200 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
        'fpr': 100 * fp / (fp + tn) if fp + tn else 0.,
        'accuracy': 100 * (tp + tn) / (tp + fp + fn + tn),
    }


def ranking(scores, labels):
    order = np.argsort(-scores, kind='stable')
    score, truth = scores[order], labels[order]
    require(np.isfinite(score).all() and set(truth) == {0, 1}, 'invalid ranking input')
    ends = np.r_[np.flatnonzero(score[1:] != score[:-1]) + 1, len(score)]
    tp = np.cumsum(truth)[ends - 1]
    group_pos = np.diff(np.r_[0, tp])
    grouped_ap = 100 * np.sum(group_pos / sum(truth) * tp / ends)
    fp = ends - tp
    integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    auc = 100 * integrate(np.r_[0, tp / sum(truth)], np.r_[0, fp / sum(1 - truth)])
    rank_ap = 100 * np.mean((np.cumsum(truth) / np.arange(1, len(truth) + 1))[truth == 1])
    return dict(grouped_ap=float(grouped_ap), rank_ap=float(rank_ap), auc=float(auc))


def check_confusions(records, suffix='', uppercase=False):
    keys = ['TP', 'FP', 'FN', 'TN'] if uppercase else ['tp', 'fp', 'fn', 'tn']
    for r in records:
        c = [int(float(r[k])) for k in keys]
        require(all(v >= 0 for v in c), 'negative confusion count')
        for k, v in rates(*c).items():
            key = ('reference_q99_F1_pct' if uppercase and k == 'f1' else
                   'FPR_pct' if uppercase and k == 'fpr' else k + suffix)
            if key in r:
                close(r[key], v, f'confusion-derived {key} mismatch')
        nkey = 'n_target' if uppercase else 'units'
        pkey = 'n_positive' if uppercase else 'positives'
        negkey = 'n_negative' if uppercase else 'negatives'
        close(sum(c), r[nkey], 'population mismatch', atol=0)
        close(c[0] + c[2], r[pkey], 'positive population mismatch', atol=0)
        close(c[1] + c[3], r[negkey], 'negative population mismatch', atol=0)


def replay_wget(cohort, method, archive):
    rr = rows(f'wget_{cohort}_reference.csv')
    tt = rows(f'wget_{cohort}_target.csv')
    run_ids = sorted({r['run_id'] for r in rr})
    require(len(run_ids) == 5 and set(run_ids) == {r['run_id'] for r in tt}, 'Wget run IDs mismatch')
    ref_ids = sorted(r['reference_id'] for r in rr if r['run_id'] == run_ids[0])
    require(len(ref_ids) == len(set(ref_ids)) == 20, 'Wget needs 20 unique graph references')
    archived_omissions = {(r['method'], r['seed'], r['omitted_reference_graph']): r
                         for r in rows('wget_reference_sensitivity.csv')}
    source_bootstrap = [r for r in rows('wget_bootstrap_cohort_means.csv') if r['method'] == method]
    source_bootstrap.sort(key=lambda r: int(r['replicate']))
    require(len(source_bootstrap) == 1000, 'archived bootstrap outcomes missing')
    rng = np.random.default_rng(20261024)
    take = rng.integers(0, 20, size=(1000, 20))
    members, full, omissions, boot_members = [], [], [], []
    canonical_targets = None
    for run in run_ids:
        rmap = {r['reference_id']: float(r['score']) for r in rr if r['run_id'] == run}
        target = sorted((r for r in tt if r['run_id'] == run), key=lambda r: r['target_id'])
        require(set(rmap) == set(ref_ids), 'reference identities differ across runs')
        tkeys = [r['target_id'] for r in target]
        labels = np.array([int(r['label']) for r in target])
        require(len(tkeys) == len(set(tkeys)) == 50 and sum(labels) == 25, 'invalid Wget target population')
        require(not set(tkeys) & set(ref_ids), 'reference-target graph overlap')
        if canonical_targets is None:
            canonical_targets = (tkeys, labels.copy())
        require(tkeys == canonical_targets[0] and np.array_equal(labels, canonical_targets[1]),
                'target identities/labels differ across runs')
        ref = np.array([rmap[k] for k in ref_ids])
        score = np.array([float(r['score']) for r in target])
        require(np.isfinite(ref).all() and np.isfinite(score).all(), 'non-finite Wget scores')
        cutoff = float(np.quantile(ref, .99, method='linear'))
        metric = rates(*counts(score, labels, cutoff))
        rank = ranking(score, labels)
        seed = run.rsplit('seed', 1)[1]
        original = [r for r in archive if r['dataset'] == 'wget' and r['method'] == method and
                    r['seed'] == seed and r['protocol'] == 'frozen_rule']
        require(len(original) == 1, 'matching archived Wget result missing')
        for k, v in {**metric, **rank}.items():
            close(v, original[0][k], f'Wget score-derived {run} {k} differs from archive')
        require(counts(score, labels, cutoff) == tuple(int(original[0][k]) for k in ['tp','fp','fn','tn']),
                'Wget full-reference counts differ')
        omission_f1 = []
        for i, graph_id in enumerate(ref_ids):
            q = float(np.quantile(np.delete(ref, i), .99, method='linear'))
            c = counts(score, labels, q)
            val = rates(*c)['f1']
            saved = archived_omissions[(method, seed, graph_id)]
            close(q, saved['threshold'], 'Wget omission threshold differs', atol=1e-7)
            close(val, saved['f1_pct'], 'Wget omission F1 differs')
            require(c == tuple(int(saved[k]) for k in ['tp','fp','fn','tn']), 'Wget omission counts differ')
            omission_f1.append(val)
        boot_cutoffs = np.quantile(ref[take], .99, axis=1, method='linear')
        b = [rates(*counts(score, labels, q))['f1'] for q in boot_cutoffs]
        boot_members.append(b)
        omissions.append(omission_f1)
        full.append(metric['f1'])
        members.append(dict(run=run, reference_q99=cutoff, **metric, **rank))
    samples = np.mean(boot_members, axis=0)
    require(np.allclose(samples, [float(r['mean_f1_pct']) for r in source_bootstrap], rtol=0, atol=1e-8),
            'Wget 1000 individual resample means differ from archive')
    expected = json.loads((ROOT/'data/wget_bootstrap_report.json').read_text(encoding='utf8'))['cohorts'][method]
    close(np.mean(full), expected['original_mean_f1_pct'], 'Wget full-reference mean mismatch')
    close(np.mean(samples), expected['resampled_mean_f1_pct'], 'Wget bootstrap mean mismatch')
    require(np.allclose(np.quantile(samples,[.025,.975]), expected['percentile_2p5_97p5_mean_f1_pct'],
                        rtol=0, atol=1e-8), 'Wget bootstrap percentiles mismatch')
    loo_means = np.mean(omissions, axis=0)
    return dict(evidence_level='per-graph score replay', members=members,
                full_reference_mean_F1_pct=float(np.mean(full)),
                leave_one_reference_mean_F1_min_max_pct=[float(loo_means.min()),float(loo_means.max())],
                bootstrap_iterations=1000, bootstrap_seed=20261024,
                bootstrap_mean_F1_pct=float(samples.mean()),
                descriptive_2p5_97p5_F1_percentiles=np.quantile(samples,[.025,.975]).tolist(),
                interpretation='Fixed archived targets and scores; empirical reference resampling, not a deployment confidence interval.')


def replay_summaries(archive):
    check_confusions(archive)
    cond = rows('score_distribution_conditions.csv')
    check_confusions(cond, suffix='_pct', uppercase=True)
    cm = {(r['task'],r['run_id'],r['condition']):r for r in cond}
    pairs = rows('score_distribution_paired.csv')
    for r in pairs:
        a,b = (cm[(r['task'],r['run_id'],r[k])] for k in ['first_condition','second_condition'])
        for name in ['grouped_AP_pct','canonical_rank_AP_pct','ROC_AUC_pct','reference_q99_F1_pct',
                     'q99_cutoff','TP','FP','FN','TN','FPR_pct','recall_pct']:
            close(float(b[name])-float(a[name]),r['delta_'+name], 'saved paired difference mismatch')
        close(float(r['gained_TP'])-float(r['lost_TP']),r['delta_TP'], 'TP gain-loss mismatch')
        close(float(r['gained_FP'])-float(r['lost_FP']),r['delta_FP'], 'FP gain-loss mismatch')
    summary=[]
    for task in sorted({r['task'] for r in pairs}):
        p=[r for r in pairs if r['task']==task]
        summary.append(dict(task=task,runs=len(p),mean_delta_AP_pp=mean(float(r['delta_grouped_AP_pct']) for r in p),
                            mean_delta_F1_pp=mean(float(r['delta_reference_q99_F1_pct']) for r in p),
                            mean_delta_FP=mean(float(r['delta_FP']) for r in p),
                            delta_TP_min_max=[min(int(r['delta_TP']) for r in p),max(int(r['delta_TP']) for r in p)]))
    ap=rows('cadets_ap_contributions.csv')
    for r in ap:
        for kind in ['grouped','rank']:
            close(float(r[kind+'_block_contribution_pp'])+float(r[kind+'_remaining_contribution_pp']),
                  r[kind+'_ap_pct'],'CADETS contribution sum mismatch')
        close(float(r['block_positive_n'])+float(r['remaining_positive_n']),r['positive_n'],
              'CADETS block population mismatch',atol=0)
    threshold=rows('cadets_threshold_decomposition.csv')
    check_confusions(threshold,suffix='_pct')
    for key in {(r['recipe'],r['seed']) for r in threshold}:
        group=[r for r in threshold if (r['recipe'],r['seed'])==key]
        require(len(group)==4,'CADETS four-rule group incomplete')
        for k in ['grouped_ap_pct','auc_pct','units','positives','negatives']:
            require(len({r[k] for r in group})==1,'fixed-score rule group changed ranking/population')
    primary=[]
    for saved in rows('primary_metric_means.csv'):
        group=[r for r in archive if r['dataset']==saved['dataset'] and r['method']==saved['method']
               and r['protocol']=='frozen_rule']
        require(len(group)==int(saved['n'])==5,'primary cohort incomplete')
        out=dict(dataset=saved['dataset'],method=saved['method'],n=5)
        for src,dst in [('grouped_ap','grouped_ap'),('rank_ap','rank_ap'),('f1','f1')]:
            values=[float(r[src]) for r in group]
            out[dst+'_mean_pct']=mean(values);out[dst+'_sample_sd_pct']=stdev(values)
            close(out[dst+'_mean_pct'],saved[dst+'_mean_pct'],'primary mean mismatch')
            close(out[dst+'_sample_sd_pct'],saved[dst+'_sample_sd_pct'],'primary SD mismatch')
        primary.append(out)
    return dict(evidence_level='retained-summary arithmetic only; original score arrays not included',
                archive_rows=len(archive),distribution_conditions=len(cond),paired_records=len(pairs),
                paired_mean_changes=summary,primary_shared_configuration=primary,
                cadets_ap_additive_rows=len(ap),cadets_fixed_score_rule_rows=len(threshold),
                boundary='AP/AUC, score quantiles and feature/embedding identities in these summaries are not independently regenerated here.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='replay_results.json')
    args=parser.parse_args()
    manifest=json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf8'))
    for r in manifest['files']:
        path=(ROOT/r['path']).resolve()
        require(path.is_relative_to(ROOT.resolve()),'manifest path escapes artifact')
        require(sha(path)==r['sha256'],'artifact hash mismatch: '+r['path'])
    archive=rows('verified_results.csv')
    result=dict(artifact='EDAPT minimal local review replay',
                source_files_hash_verified=len(manifest['files']),
                wget_primary=replay_wget('primary','EDAPT-distance',archive),
                wget_teacher=replay_wget('teacher','EDAPT-U-r37-wget',archive),
                retained_summary_checks=replay_summaries(archive))
    result['checks_passed']=CHECKS
    result['scope']='Recorded benchmarks only. No model training, new campaign test or public release is performed.'
    output=Path(args.out)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(dict(passed=True,checks=CHECKS,output=str(output),
                         wget_primary_mean_F1=result['wget_primary']['full_reference_mean_F1_pct'],
                         wget_teacher_mean_F1=result['wget_teacher']['full_reference_mean_F1_pct']),indent=2))


if __name__=='__main__':
    main()
