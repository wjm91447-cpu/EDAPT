"""Replay 20 frozen score conditions / 10 pairs with NumPy only.

Usage: python recompute_paired_panel.py BUNDLE.zip [--output replay.json]
The first argument may also be an extracted bundle directory.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '2'
import numpy as np

QUANTILES = (.5, .9, .95, .99)
METHODS = {'THEIA': ('EDAPT-U-r34', 'EDAPT-U-r34-oas'),
           'TRACE': ('EDAPT-full-index-cap-control', 'EDAPT-full-index')}
DELTA_KEYS = ('grouped_AP_pct', 'canonical_rank_AP_pct', 'ROC_AUC_pct',
              'reference_q99_F1_pct', 'q99_cutoff', 'TP', 'FP', 'FN', 'TN',
              'FPR_pct', 'recall_pct')
SUMMARY_KEYS = ('grouped_AP_pct', 'canonical_rank_AP_pct', 'reference_q99_F1_pct',
                'q99_cutoff', 'TP', 'FP', 'FN', 'TN', 'precision_pct', 'recall_pct',
                'FPR_pct', 'target_negative_zero_score_pct', 'ref_q99', 'target_neg_q99',
                'target_pos_q50')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest_array(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(json.dumps({'dtype': a.dtype.str, 'shape': list(a.shape)}, sort_keys=True).encode('ascii'))
    h.update(memoryview(a).cast('B'))
    return h.hexdigest()


class Bundle:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.zip = zipfile.ZipFile(self.path) if self.path.is_file() else None

    def open(self, name):
        require(not Path(name).is_absolute() and '..' not in Path(name).parts, 'Unsafe bundle path')
        return self.zip.open(name) if self.zip else (self.path / name).open('rb')

    def read(self, name):
        with self.open(name) as h:
            return h.read()

    def json(self, name):
        return json.loads(self.read(name).decode('utf-8-sig'))

    def npz(self, name):
        return np.load(io.BytesIO(self.read(name)), allow_pickle=False)

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.read(name).decode('utf-8-sig'))))

    def verify(self, files):
        for name, expected in files.items():
            h = hashlib.sha256()
            with self.open(name) as src:
                for block in iter(lambda: src.read(8 * 1024 * 1024), b''):
                    h.update(block)
            require(h.hexdigest() == expected, 'Bundle checksum mismatch: ' + name)
        return len(files)


def assess(reference, target, ids, y):
    require(all(v.ndim == 1 and len(v) >= 2 and np.isfinite(v).all() for v in (reference, target)), 'Invalid score arrays')
    require(len(target) == len(ids) == len(y), 'Population mismatch')
    pos = y == 1
    require(np.all((y == 0) | pos) and pos.any() and (~pos).any(), 'Both label classes required')
    tau = float(np.quantile(reference, .99, method='linear'))
    alarm = target >= tau
    tp, fp = int(np.sum(alarm & pos)), int(np.sum(alarm & ~pos))
    fn, tn = int(pos.sum()) - tp, int((~pos).sum()) - fp
    # Explicit ID tie break. Grouped AP/AUC are invariant to order within ties.
    order = np.lexsort((ids, -target))
    score, labels = target[order], y[order]
    cumulative = np.cumsum(labels, dtype=np.int64)
    ends = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score) - 1]
    hits = cumulative[ends]
    positives, negatives = tp + fn, fp + tn
    ap = float(np.sum(np.diff(np.r_[0, hits]) * hits / (ends + 1)) / positives)
    rank_ap = float(np.sum(cumulative * labels / np.arange(1, len(y) + 1)) / positives)
    tpr, fpr = np.r_[0., hits / positives], np.r_[0., (ends + 1 - hits) / negatives]
    auc = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2))
    result = dict(n_reference=len(reference), n_target=len(target), n_positive=positives, n_negative=negatives,
                  q99_cutoff=tau, TP=tp, FP=fp, FN=fn, TN=tn,
                  grouped_AP_pct=100 * ap, canonical_rank_AP_pct=100 * rank_ap, ROC_AUC_pct=100 * auc,
                  precision_pct=100 * tp / (tp + fp) if tp + fp else 0.,
                  reference_q99_F1_pct=200 * tp / (2 * tp + fp + fn), recall_pct=100 * tp / positives,
                  FPR_pct=100 * fp / negatives, accuracy_pct=100 * (tp + tn) / len(y),
                  FP_per_10000_scored_units=10000 * fp / len(y), FP_per_10000_negatives=10000 * fp / negatives)
    for prefix, value in [('ref', reference), ('target_neg', target[~pos]), ('target_pos', target[pos])]:
        result.update({f'{prefix}_q{int(q*100):02}': float(v) for q, v in zip(QUANTILES, np.quantile(value, QUANTILES, method='linear'))})
    for name, value in [('reference', reference), ('target_negative', target[~pos]), ('target_positive', target[pos])]:
        result.update({f'{name}_below_cutoff_pct': 100 * float(np.mean(value < tau)),
                       f'{name}_equal_cutoff_pct': 100 * float(np.mean(value == tau)),
                       f'{name}_above_or_equal_cutoff_pct': 100 * float(np.mean(value >= tau)),
                       f'{name}_zero_score_pct': 100 * float(np.mean(value == 0))})
    require(abs(result['target_negative_above_or_equal_cutoff_pct'] - result['FPR_pct']) < 1e-11, 'Negative tail accounting')
    require(abs(result['target_positive_above_or_equal_cutoff_pct'] - result['recall_pct']) < 1e-11, 'Positive tail accounting')
    return result, alarm


def summaries(conditions):
    rows = []
    for task, methods in METHODS.items():
        for method in methods:
            values = [r for r in conditions if r['task'] == task and r['condition'] == method]
            require(len(values) == 5, 'Five saved seeds required')
            row = dict(task=task, condition=method, runs=5)
            for key in SUMMARY_KEYS:
                v = np.array([r[key] for r in values], dtype=np.float64)
                row.update({key+'_mean': float(v.mean()), key+'_sd': float(v.std(ddof=1)), key+'_min': float(v.min()), key+'_max': float(v.max())})
            rows.append(row)
    return rows


def compare_rows(actual, expected, keys):
    lookup = {tuple(r[k] for k in keys): r for r in actual}
    require(len(lookup) == len(actual) == len(expected), 'Row cardinality/uniqueness differs')
    checks, maximum_error = 0, 0.
    for saved in expected:
        row = lookup[tuple(saved[k] for k in keys)]
        for key, value in saved.items():
            require(key in row, 'Missing replay column: ' + key)
            if isinstance(row[key], (int, float)):
                difference = abs(float(row[key]) - float(value))
                if isinstance(row[key], int):
                    require(difference == 0, 'Count mismatch: ' + key)
                else:
                    require(difference <= 1e-9, 'Metric mismatch: ' + key)
                maximum_error = max(maximum_error, difference)
            else:
                require(row[key] == value, 'Metadata mismatch: ' + key)
            checks += 1
    return dict(fields_checked=checks, count_agreement='exact integer equality', float_absolute_tolerance=1e-9, maximum_absolute_error=maximum_error)


def peak_memory():
    if os.name != 'nt':
        return None
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    p = Counters()
    p.cb = ctypes.sizeof(p)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    require(psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(p), p.cb), 'Windows process-memory query failed')
    return int(p.PeakWorkingSetSize)


def replay(path):
    start = time.perf_counter()
    bundle = Bundle(path)
    manifest = bundle.json('MANIFEST.json')
    checksums = bundle.verify(manifest['file_sha256'])
    require(manifest['condition_count'] == 20 and manifest['pair_count'] == 10, 'Wrong diagnostic cohort')
    receipts = bundle.json('FROZEN_INPUT_RECEIPTS.json')
    conditions, pairs, populations = [], [], []
    for task, methods in METHODS.items():
        ds = task.lower()
        with bundle.npz(f'data/{ds}/labels.npz') as z:
            ids, y = z['ids'], z['labels']
        require(ids.ndim == 1 and np.all(ids[1:] > ids[:-1]), 'IDs must be explicit, unique, sorted')
        populations.append(dict(task=task, target_count=len(ids), positive_count=int(y.sum()), negative_count=len(y)-int(y.sum())))
        for seed in range(5):
            pair = []
            for method in methods:
                key = f'{ds}/{method}/seed{seed}'
                receipt = receipts['conditions'][key]
                require(receipt['canonical_target_ids_sha256'] == digest_array(ids), 'Target ID binding differs')
                require(receipt['canonical_labels_sha256'] == digest_array(y), 'Target label binding differs')
                with bundle.npz(f'data/{key}/scores.npz') as z:
                    target, reference = z['target_score'], z['reference_score']
                    stored_tau = float(z['threshold'])
                require(receipt['target_array_sha256'] == digest_array(target), 'Target array digest differs')
                require(receipt['reference_array_sha256'] == digest_array(reference), 'Reference array digest differs')
                measured, alarms = assess(reference, target, ids, y)
                seal = bundle.json(f'metadata/{key}/SCORE_SEAL.json')
                for field, filename in [('source_target_file_sha256', 'TARGET_SCORES.npz'),
                                        ('source_reference_file_sha256', 'REFERENCE_COMPONENTS.npz')]:
                    require(receipt[field] == seal['score_files'][filename], 'Source receipt/seal differs: '+filename)
                require(receipt['source_manifest_sha256'] == seal['manifest_sha256'], 'Source manifest receipt differs')
                require(receipt['historical_code_sha256'] == seal['code_sha256'], 'Historical code receipt differs')
                require(hashlib.sha256(bundle.read(f'metadata/{ds}/MANIFEST.json')).hexdigest() == seal['manifest_sha256'], 'Original manifest/seal differs')
                require(hashlib.sha256(bundle.read(f'metadata/{key}/SEALED_CONFIG.json')).hexdigest() == seal['config_sha256'], 'Original config/seal differs')
                if task == 'THEIA':
                    readout = bundle.json(f'metadata/{key}/READOUT_DEFINITION.json')
                    require(receipt['checkpoint_sha256'] == readout['source_checkpoint_sha256'], 'THEIA checkpoint/readout receipt differs')
                    require(receipt['historical_vector_hashes_saved'] is False, 'THEIA historical query binding overclaimed')
                else:
                    audit = bundle.json(f'metadata/{key}/INDEX_AUDIT.json')
                    require(receipt['checkpoint_sha256'] == audit['source_checkpoint_sha256'], 'TRACE checkpoint/index receipt differs')
                    require(receipt['fixed_vector_sha256'] == {k:v['sha256'] for k,v in audit['query_vectors'].items()}, 'TRACE historical query receipt differs')
                    require(hashlib.sha256(bundle.read('source/trace_full_index_control.py')).hexdigest() == seal['code_sha256'], 'TRACE same-kernel source/seal differs')
                    require(receipt['index_points'] == audit['normal_index_points'] and receipt['k'] == audit['k'] == 10, 'TRACE index size/k receipt differs')
                require(abs(measured['q99_cutoff'] - stored_tau) <= 1e-12 and abs(stored_tau-seal['threshold']) <= 1e-12, 'Sealed q99 differs')
                require(seal['labels_read'] is False and seal['model_and_threshold_frozen_before_labels'] is True, 'Historical score declaration absent')
                conditions.append(dict(task=task, run_id=f'seed{seed}', condition=method, **measured))
                archived = bundle.json(f'metadata/{key}/METRICS.json')
                archived = next(r for r in archived if r['protocol'] == 'reference_q99') if isinstance(archived, list) else archived
                mapping = {'grouped_AP_pct':'grouped_ap', 'canonical_rank_AP_pct':'rank_ap', 'ROC_AUC_pct':'auc', 'q99_cutoff':'threshold', 'TP':'tp', 'FP':'fp', 'FN':'fn', 'TN':'tn', 'precision_pct':'precision', 'recall_pct':'recall', 'reference_q99_F1_pct':'f1', 'FPR_pct':'fpr', 'accuracy_pct':'accuracy'}
                for new, old in mapping.items():
                    require(abs(measured[new] - archived[old]) <= (0 if isinstance(measured[new], int) else 1e-9), f'Original METRICS mismatch: {key}/{old}')
                pair.append((measured, alarms, receipt))
                del target, reference
            a, b = pair
            require(a[2]['checkpoint_sha256'] == b[2]['checkpoint_sha256'], 'Checkpoint binding differs within pair')
            require(a[2]['fixed_vector_sha256'] == b[2]['fixed_vector_sha256'], 'Fixed vector binding differs within pair')
            if task == 'TRACE':
                require(a[2]['historical_code_sha256'] == b[2]['historical_code_sha256'], 'TRACE kernel source receipt differs')
                require(a[2]['index_points'] == 50000 and b[2]['index_points'] == 1386365, 'Wrong TRACE index conditions')
            gained, lost, positive = ~a[1] & b[1], a[1] & ~b[1], y == 1
            gain = dict(gained_TP=int(np.sum(gained & positive)), lost_TP=int(np.sum(lost & positive)), gained_FP=int(np.sum(gained & ~positive)), lost_FP=int(np.sum(lost & ~positive)))
            require(b[0]['TP']-a[0]['TP'] == gain['gained_TP']-gain['lost_TP'], 'Paired TP transitions differ')
            require(b[0]['FP']-a[0]['FP'] == gain['gained_FP']-gain['lost_FP'], 'Paired FP transitions differ')
            intervention = 'fixed checkpoint; standardized versus OAS distance geometry' if task == 'THEIA' else 'fixed checkpoint, same query vectors and distance kernel; index membership plus its fitted moments change jointly'
            pairs.append(dict(task=task, run_id=f'seed{seed}', first_condition=methods[0], second_condition=methods[1], **{f'delta_{k}':b[0][k]-a[0][k] for k in DELTA_KEYS}, **gain, intervention=intervention))
            del pair, a, b
    summary = summaries(conditions)
    agreement = dict(conditions=compare_rows(conditions, bundle.csv('expected/score_distribution_conditions.csv'), ('task','run_id','condition')),
                     pairs=compare_rows(pairs, bundle.csv('expected/score_distribution_paired.csv'), ('task','run_id')),
                     summaries=compare_rows(summary, bundle.csv('expected/score_distribution_summary.csv'), ('task','condition')))
    paired_statistics = []
    for task in METHODS:
        rows = [r for r in pairs if r['task'] == task]
        result = dict(task=task, saved_seed_pairs=5, interpretation='Descriptive spread across five saved seeds; no independent campaign or deployment confidence interval.')
        for key in ['delta_'+k for k in DELTA_KEYS] + ['gained_TP','lost_TP','gained_FP','lost_FP']:
            v = np.array([r[key] for r in rows], dtype=np.float64)
            result[key] = dict(mean=float(v.mean()), sample_sd=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()), positive=int(np.sum(v>0)), zero=int(np.sum(v==0)), negative=int(np.sum(v<0)))
        paired_statistics.append(result)
    return dict(passed=True, conditions=20, pairs=10, populations=populations, checksummed_payload_files=checksums,
                agreement=agreement, condition_results=conditions, paired_results=pairs, condition_summaries=summary,
                paired_statistics=paired_statistics, elapsed_seconds=time.perf_counter()-start, peak_working_set_bytes=peak_memory(),
                threads_per_numeric_library=2, public_release=False,
                scope='Complete archived score-level replay only. Checkpoint/vector files are not included or regenerated; source-side verified receipts are evidence of archived bindings, not portable training or representation reproduction.',
                reference_identity='No explicit reference IDs were archived. Per-condition reference quantiles/tails are univariate; identity-aligned reference pairing and ensemble alignment are not established.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    proof = replay(a.bundle)
    rendered = json.dumps(proof, indent=2)
    if a.output:
        a.output.write_text(rendered+'\n', encoding='utf8')
    print(rendered)


if __name__ == '__main__':
    main()
