"""Reproduce the three intermediate operating points of Table 10 with strict thresholds."""
from pathlib import Path
import json
import sys
import zipfile

import numpy as np

from diagnostic_ablation import load_array


def replay(archive):
    y = load_array(archive, 'training/data/theia/labels.npz')
    pos = y['labels'].astype(bool)
    rows = []
    for seed in range(5):
        masks = {}
        for model in ('EDAPT-U-r34', 'EDAPT-U-r34-oas'):
            prefix = f'runs/{model}/theia/seed{seed}/'
            target = load_array(archive, prefix+'TARGET_SCORES.npz')
            np.testing.assert_array_equal(target['ids'], y['ids'])
            r = load_array(archive, prefix+'REFERENCE_COMPONENTS.npz')['score'].astype(float)
            s = target['score'].astype(float)
            cuts = [r.mean()+k*r.std(ddof=0) for k in (2,3)] + [np.quantile(r, .99)]
            masks[model] = [s > tau for tau in cuts]
        for rule, a, b in zip(('mu2','mu3','q99'), *masks.values()):
            u = int((~a & b & ~pos).sum())
            v = int((a & ~b & ~pos).sum())
            rows.append(dict(rule=rule, seed=seed, entry=u, exit=v, absolute_net=abs(u-v),
                             total=u+v, hidden=2*min(u,v), fpr0=100*a[~pos].mean(),
                             fpr1=100*b[~pos].mean()))
    summary = {}
    for name in ('mu2','mu3','q99'):
        summary[name] = {k:float(np.mean([p[k] for p in rows if p['rule']==name]))
                         for k in rows[0] if k not in ('seed','rule')}
    return dict(means=summary, runs=rows)


if __name__ == '__main__':
    with zipfile.ZipFile(sys.argv[1]) as archive:
        result = replay(archive)
    print(result['means'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
