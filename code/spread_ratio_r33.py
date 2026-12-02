"""R32: local-ratio readout on frozen Spread-r31 vectors with log-domain shift calibration.

Score: local_index/ratio on unique-normal memory (floor 1e-12), same rule as
canonical_r31.py but applied directly to last-layer frozen vectors.
Threshold (predeclared in R33_SPREAD_AMPLIFICATION_PLAN.json, no labels):
    tau = exp( quantile(log R, beta) + lambda_shift * (median(log T) - median(log R)) )
    with beta=0.98, lambda_shift=1 for cadets. Scores sealed before label access.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

from unified import ROOT, guard, sha, dump, forbid_labels
from local_ratio_r12 import local_index, ratio

BETA = 0.98
LAMBDA_SHIFT = 1.0


def run(ds, seed):
    guard(); started = time.monotonic()
    source = ROOT / 'results/Spread-r33' / ds / f'seed{seed}'
    dest = ROOT / 'results/Spread-r33-ratio' / ds / f'seed{seed}'
    if (dest / 'SCORE_SEAL.json').exists():
        print('REUSE_SEALED', ds, seed, flush=True); return
    seal = json.loads((source / 'SCORE_SEAL.json').read_text(encoding='utf-8'))
    for name, expected in seal['score_files'].items():
        if (source / name).exists() and sha(source / name) != expected:
            raise ValueError('Frozen Spread-r33 source modified: ' + name)
    meta = json.loads((ROOT / 'data' / ds / 'MANIFEST.json').read_text(encoding='utf-8'))
    home = source / 'frozen_vectors'
    vectors = {}
    for group in ('fit', 'reference', 'test'):
        vectors[group] = np.concatenate([np.load(home / (tag + '.npy')) for tag in meta['split'][group]])
    fit = vectors['fit']; center = fit.mean(0); scale = fit.std(0); scale[scale < 1e-6] = 1.
    normal, count, local, floor = local_index((fit - center) / scale)
    ref = ratio(normal, count, local, floor, (vectors['reference'] - center) / scale)
    target = ratio(normal, count, local, floor, (vectors['test'] - center) / scale)
    if not np.isfinite(ref).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite readout')
    ids = np.load(source / 'TARGET_SCORES.npz')['ids']
    if len(target) != len(ids):
        raise ValueError('Evaluation population changed')
    log_r = np.log(np.maximum(ref, 1e-300)); log_t = np.log(np.maximum(target, 1e-300))
    threshold = float(np.exp(np.quantile(log_r, BETA) + LAMBDA_SHIFT * (np.median(log_t) - np.median(log_r))))
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / 'TARGET_SCORES.npz', ids=ids, score=target)
    np.savez_compressed(dest / 'REFERENCE_COMPONENTS.npz', score=ref, threshold=np.array(threshold))
    dump(dest / 'READOUT_DEFINITION.json', dict(
        source_checkpoint=str(source / 'checkpoint.pt'), source_checkpoint_sha256=sha(source / 'checkpoint.pt'),
        source_score_seal_sha256=sha(source / 'SCORE_SEAL.json'), method='Spread-r33-ratio', no_retraining=True,
        scoring_labels_read=False,
        threshold_rule='exp(quantile(log ref, 0.98) + median(log target) - median(log ref)); predeclared R32',
        ratio_rule='local_ratio_r12.ratio on unique-normal memory, floor 1e-12, last-layer frozen vectors',
        plan='R33_SPREAD_AMPLIFICATION_PLAN.json', plan_sha256=sha(ROOT / 'R33_SPREAD_AMPLIFICATION_PLAN.json'),
        elapsed_seconds=time.monotonic() - started))
    dump(dest / 'SCORE_SEAL.json', dict(
        dataset=ds, variant='Spread-r33-ratio', seed=seed, granularity=seal['granularity'],
        evaluated_units=len(ids), threshold=threshold, reference_quantile=BETA,
        threshold_domain='log', lambda_shift=LAMBDA_SHIFT,
        config_file=str(ROOT / 'R33_SPREAD_AMPLIFICATION_PLAN.json'), config_sha256=sha(ROOT / 'R33_SPREAD_AMPLIFICATION_PLAN.json'),
        code_sha256=sha(__file__), manifest_sha256=seal['manifest_sha256'],
        score_files={n: sha(dest / n) for n in ('TARGET_SCORES.npz', 'REFERENCE_COMPONENTS.npz', 'READOUT_DEFINITION.json')},
        labels_read=False, model_and_threshold_frozen_before_labels=True, development_only=True,
        original_source_seal=str(source / 'SCORE_SEAL.json')))
    print('R33_RATIO_FROZEN', ds, seed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--dataset', required=True); p.add_argument('--seed', type=int, required=True)
    a = p.parse_args()
    sys.addaudithook(forbid_labels); run(a.dataset, a.seed)
