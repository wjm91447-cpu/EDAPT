import os
"""Decompose existing full-population AP by a previously diagnosed positive block.

This is an additive accounting identity, not AP on a filtered/reweighted task.
All entities, labels, scores and canonical tie identities remain unchanged.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(os.environ.get('EDAPT_ARCHIVE_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'results/cadets_ap_attribution'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    inputs = {}

    def record(p):
        p = p.resolve(strict=True)
        inputs[str(p)] = {'sha256': sha(p), 'bytes': p.stat().st_size}
        return p

    record(Path(__file__))
    bp = record(ROOT / 'results/cadets/positive_block_local_ids.npy')
    block = np.load(bp, allow_pickle=False)
    lp = record(ARCHIVE / 'data/cadets/labels.npz')
    with np.load(lp, allow_pickle=False) as z:
        ids, labels = z['ids'].copy(), z['labels'].copy()
    assert len(ids) == len(np.unique(ids)) == 357173
    assert np.isin(labels, [0, 1]).all() and int(labels.sum()) == 12846
    is_block = np.isin(ids, block)
    assert len(block) == len(np.unique(block)) == int(is_block.sum()) == 12788
    assert labels[is_block].all()
    rows = []
    for method in ('EDAPT-distance', 'Spread-r34-ratio'):
        for seed in range(5):
            p = record(ARCHIVE / 'results' / method / 'cadets' / f'seed{seed}' / 'TARGET_SCORES.npz')
            mp = record(p.parent / 'METRICS.json')
            with np.load(p, allow_pickle=False) as z:
                scores = z['score'].copy()
                assert np.array_equal(z['ids'], ids)
            assert np.isfinite(scores).all() and len(scores) == len(labels)
            order = np.lexsort((ids, -scores.astype(np.float64)))
            s, y, b = scores[order], labels[order].astype(np.int64), is_block[order]
            assert np.unique(s[b]).size == 1
            precision = np.cumsum(y) / np.arange(1, len(y) + 1)
            rank_block = float(100 * precision[b].sum() / labels.sum())
            rank_other = float(100 * precision[(y == 1) & ~b].sum() / labels.sum())
            starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
            ends = np.r_[starts[1:] - 1, len(s) - 1]
            pos = np.add.reduceat(y, starts)
            block_pos = np.add.reduceat(b.astype(np.int64), starts)
            group_precision = precision[ends]
            grouped_block = float(100 * np.dot(group_precision, block_pos) / labels.sum())
            grouped_other = float(100 * np.dot(group_precision, pos - block_pos) / labels.sum())
            old = json.loads(mp.read_text(encoding='utf-8'))[0]
            assert np.isclose(grouped_block + grouped_other, float(old['grouped_ap']), atol=1e-8)
            assert np.isclose(rank_block + rank_other, float(old['rank_ap']), atol=1e-8)
            rows.append(dict(method=method, seed=seed, target_n=len(ids), positive_n=int(labels.sum()),
                             block_positive_n=int(is_block.sum()), remaining_positive_n=int(labels.sum() - is_block.sum()),
                             grouped_ap_pct=grouped_block + grouped_other,
                             grouped_block_contribution_pp=grouped_block,
                             grouped_remaining_contribution_pp=grouped_other,
                             rank_ap_pct=rank_block + rank_other,
                             rank_block_contribution_pp=rank_block,
                             rank_remaining_contribution_pp=rank_other))
    for path, info in inputs.items():
        assert sha(Path(path)) == info['sha256'], 'Source changed during read-only analysis'
    csv_path = OUT / 'cadets_ap_contributions.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = {}
    for method in sorted({r['method'] for r in rows}):
        rs = [r for r in rows if r['method'] == method]
        summary[method] = {k: {'mean': float(np.mean([r[k] for r in rs])),
                               'min': float(min(r[k] for r in rs)), 'max': float(max(r[k] for r in rs))}
                           for k in ('grouped_ap_pct', 'grouped_block_contribution_pp',
                                     'grouped_remaining_contribution_pp', 'rank_ap_pct',
                                     'rank_block_contribution_pp', 'rank_remaining_contribution_pp')}
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  interpretation='Additive contributions to AP on the original complete population; not filtered AP, attack-group AP, new performance, or independent replication.',
                  formula='grouped: sum_g precision_after_group * subgroup_positive_count_in_group / total_positive_count; canonical rank: sum precision_at_subgroup_positive_ranks / total_positive_count',
                  label_and_score_values_unchanged=True, originals_rehashed_unchanged=True,
                  source_files=inputs, rows=len(rows), summary=summary,
                  output_sha256=sha(csv_path))
    (OUT / 'AP_ATTRIBUTION.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
