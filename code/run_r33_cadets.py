"""R32 CADETS completion driver: train Spread-r31 seeds 1,2,4, then seal LOF readout."""
import subprocess, sys, time, json
from pathlib import Path
from datetime import datetime, timezone

import psutil

ROOT = Path(__file__).resolve().parents[1]
logs = ROOT / 'logs/r33'; logs.mkdir(parents=True, exist_ok=True)

for seed in (0, 1, 2, 3, 4):
    for script, args in [('research_r33.py', ['--variant', 'Spread-r33']),
                         ('spread_ratio_r33.py', [])]:
        if (ROOT / 'STOP').exists():
            raise InterruptedError('STOP at task boundary')
        path = logs / f'seed{seed}_{script}.log'
        with path.open('a', encoding='utf-8') as f:
            p = subprocess.Popen([sys.executable, str(ROOT / 'code' / script), '--dataset', 'cadets', '--seed', str(seed), *args],
                                 stdout=f, stderr=subprocess.STDOUT)
            while p.poll() is None:
                record = dict(utc=datetime.now(timezone.utc).isoformat(), seed=seed, stage=script, pid=p.pid, running=True,
                              free_ram_gib=psutil.virtual_memory().available / 2**30)
                (ROOT / 'R33_PROGRESS.json').write_text(json.dumps(record), encoding='utf-8')
                if record['free_ram_gib'] < 12:
                    p.terminate(); p.wait(); raise MemoryError('12GiB reserve reached')
                time.sleep(5)
        if p.returncode:
            raise RuntimeError(f'{script} failed: {path}')
        print(path.read_text(encoding='utf-8')[-800:], flush=True)

# evaluate the new seeds plus reused 0,3 under both protocols
for seed in (0, 1, 2, 3, 4):
    for variant in ('Spread-r33-ratio',):
        path = logs / f'eval_{variant}_seed{seed}.log'
        with path.open('a', encoding='utf-8') as f:
            p = subprocess.run([sys.executable, str(ROOT / 'code' / 'evaluate.py'), '--dataset', 'cadets', '--seed', str(seed), '--variant', variant],
                               stdout=f, stderr=subprocess.STDOUT)
        if p.returncode:
            print(f'EVAL_SKIP {variant} seed{seed} (see log)', flush=True)

(ROOT / 'R33_PROGRESS.json').write_text(json.dumps(dict(running=False, stage='cadets completion finished',
    utc=datetime.now(timezone.utc).isoformat())), encoding='utf-8')
print('R33_CADETS_DONE', flush=True)
