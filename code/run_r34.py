"""R34 driver: THEIA (EDAPT-U-r34-oas, 400 updates) + CADETS (Spread-r34, 200 updates),
five seeds each, then seal ratio readout (cadets) and evaluate all variants."""
import subprocess, sys, time, json
from pathlib import Path
from datetime import datetime, timezone

import psutil

ROOT = Path(__file__).resolve().parents[1]
logs = ROOT / 'logs/r34'; logs.mkdir(parents=True, exist_ok=True)

JOBS = [('theia', 'EDAPT-U-r34-oas', False),
        ('cadets', 'Spread-r34', True)]

for ds, variant, needs_ratio in JOBS:
    for seed in (0, 1, 2, 3, 4):
        for script, args in [('research_r34.py', ['--variant', variant])] + ([('spread_ratio_r34.py', [])] if needs_ratio else []):
            if (ROOT / 'STOP').exists():
                raise InterruptedError('STOP at task boundary')
            path = logs / f'{ds}_seed{seed}_{script}.log'
            with path.open('a', encoding='utf-8') as f:
                p = subprocess.Popen([sys.executable, str(ROOT / 'code' / script), '--dataset', ds, '--seed', str(seed), *args],
                                     stdout=f, stderr=subprocess.STDOUT)
                while p.poll() is None:
                    record = dict(utc=datetime.now(timezone.utc).isoformat(), dataset=ds, seed=seed, stage=script, pid=p.pid, running=True,
                                  free_ram_gib=psutil.virtual_memory().available / 2**30)
                    (ROOT / 'R34_PROGRESS.json').write_text(json.dumps(record), encoding='utf-8')
                    if record['free_ram_gib'] < 12:
                        p.terminate(); p.wait(); raise MemoryError('12GiB reserve reached')
                    time.sleep(5)
            if p.returncode:
                raise RuntimeError(f'{script} failed: {path}')
            print(path.read_text(encoding='utf-8')[-600:], flush=True)

# evaluate everything sealed by R34
EVALS = [('theia', 'EDAPT-U-r34-oas'), ('theia', 'EDAPT-U-r34'), ('cadets', 'Spread-r34-ratio')]
for ds, variant in EVALS:
    for seed in (0, 1, 2, 3, 4):
        path = logs / f'eval_{variant}_{ds}_seed{seed}.log'
        with path.open('a', encoding='utf-8') as f:
            p = subprocess.run([sys.executable, str(ROOT / 'code' / 'evaluate.py'), '--dataset', ds, '--seed', str(seed), '--variant', variant],
                               stdout=f, stderr=subprocess.STDOUT)
        if p.returncode:
            print(f'EVAL_SKIP {variant} {ds} seed{seed} (see log)', flush=True)

(ROOT / 'R34_PROGRESS.json').write_text(json.dumps(dict(running=False, stage='R34 finished',
    utc=datetime.now(timezone.utc).isoformat())), encoding='utf-8')
print('R34_DONE', flush=True)
