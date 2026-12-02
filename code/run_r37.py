"""R37 driver: theia seeds 5-9 + wget seeds 0-4 with R34 recipe, then evaluate."""
import subprocess, sys, time, json
from pathlib import Path
from datetime import datetime, timezone

import psutil

ROOT = Path(__file__).resolve().parents[1]
logs = ROOT / 'logs/r37'; logs.mkdir(parents=True, exist_ok=True)
PLAN = 'R37_EXTENDED_TRAINING_PLAN.json'

JOBS = [('theia', 'EDAPT-U-r37-theia', (5, 6, 7, 8, 9)),
        ('wget', 'EDAPT-U-r37-wget', (0, 1, 2, 3, 4))]

for ds, variant, seeds in JOBS:
    for seed in seeds:
        if (ROOT / 'STOP').exists():
            raise InterruptedError('STOP at task boundary')
        path = logs / f'{ds}_seed{seed}_research.log'
        with path.open('a', encoding='utf-8') as f:
            p = subprocess.Popen([sys.executable, str(ROOT / 'code' / 'research_r34.py'), '--dataset', ds, '--seed', str(seed),
                                  '--variant', variant, '--plan', PLAN], stdout=f, stderr=subprocess.STDOUT)
            while p.poll() is None:
                record = dict(utc=datetime.now(timezone.utc).isoformat(), dataset=ds, seed=seed, stage='train', pid=p.pid, running=True,
                              free_ram_gib=psutil.virtual_memory().available / 2**30)
                (ROOT / 'R37_PROGRESS.json').write_text(json.dumps(record), encoding='utf-8')
                if record['free_ram_gib'] < 12:
                    p.terminate(); p.wait(); raise MemoryError('12GiB reserve reached')
                time.sleep(5)
        if p.returncode:
            raise RuntimeError(f'train failed: {path}')
        print(path.read_text(encoding='utf-8')[-400:], flush=True)
        ep = logs / f'eval_{variant}_{ds}_seed{seed}.log'
        with ep.open('a', encoding='utf-8') as f:
            r = subprocess.run([sys.executable, str(ROOT / 'code' / 'evaluate.py'), '--dataset', ds, '--seed', str(seed), '--variant', variant],
                               stdout=f, stderr=subprocess.STDOUT)
        if r.returncode:
            print(f'EVAL_SKIP {variant} {ds} seed{seed}', flush=True)

(ROOT / 'R37_PROGRESS.json').write_text(json.dumps(dict(running=False, stage='R37 training finished',
    utc=datetime.now(timezone.utc).isoformat())), encoding='utf-8')
print('R37_TRAIN_DONE', flush=True)
