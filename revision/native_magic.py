"""Record upstream MAGIC graph inference and replay a training-only cutoff."""
from pathlib import Path
import hashlib
import json
import os
import runpy
import sys
import tempfile
import zipfile
import torch
import numpy as np
import dgl
import sklearn
from sklearn.metrics import average_precision_score, f1_score
from sklearn.neighbors import NearestNeighbors

out = Path(__file__).resolve().parent
repo = Path(sys.argv[1]).resolve()
task = sys.argv[2]
assert task in ('wget', 'streamspot')
sys.path.insert(0, str(repo))
import model.eval as native
original = native.precision_recall_curve
rows = []
records = []

def capture(labels, scores):
    # Pass the exact upstream values through and read local IDs before the next shuffle.
    values = sys._getframe(1).f_locals
    pr, rec, ts = original(labels, scores)
    cutoff = ts[np.argmax(2*pr*rec/(pr+rec+1e-9))]
    k = values['n_neighbors']
    train = values['x_train']
    distances = NearestNeighbors(n_neighbors=k+1).fit(train).kneighbors(train)[0]
    normal = distances[:, 1:].mean(axis=1)/values['mean_distance']
    q = np.quantile(normal, .99, method='linear')
    oracle = scores >= cutoff
    fixed = scores >= q
    ids = np.r_[values['benign_idx'][len(train):], values['attack_idx']]
    assert np.array_equal(values['y'][ids], labels)
    rows.append(dict(split=len(rows), ap=average_precision_score(labels,scores),
                     selected_f1=f1_score(labels,oracle), q99_f1=f1_score(labels,fixed),
                     entrants=int(sum(fixed & ~oracle)), exits=int(sum(oracle & ~fixed)),
                     missed=int(sum(~fixed & (labels==1))), fp=int(sum(fixed & (labels==0))),
                     tau=float(q), selected_tau=float(cutoff)))
    records.append((ids.copy(), labels.copy(), scores.copy(), normal.copy(),
                    values['benign_idx'][:len(train)].copy()))
    return pr, rec, ts

native.precision_recall_curve = capture
torch.set_num_threads(4)
archive = repo/'data'/task/'graphs.zip'
checkpoint = repo/'checkpoints'/f'checkpoint-{task}.pt'
with tempfile.TemporaryDirectory() as folder:
    base = Path(folder)
    (base/'checkpoints').mkdir()
    (base/'checkpoints'/checkpoint.name).write_bytes(checkpoint.read_bytes())
    with zipfile.ZipFile(archive) as z:
        z.extract('graphs.pkl',base/'data'/task)
    old = Path.cwd()
    try:
        os.chdir(base)
        sys.argv = ['eval.py','--dataset',task,'--device','-1']
        runpy.run_path(str(repo/'eval.py'),run_name='__main__')
    finally:
        os.chdir(old)
assert len(rows)==100
summary = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='split'}
print(summary)
np.savez_compressed(out/f'{task}.npz', **dict(zip(['ids','labels','scores','normal','fit_ids'],map(np.stack,zip(*records)))))
report = dict(mean=summary, splits=rows, versions=[torch.__version__, dgl.__version__, sklearn.__version__, np.__version__],
              sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [checkpoint,archive,repo/'model/eval.py']})
(out/f'{task}.json').write_text(json.dumps(report,indent=2),encoding='utf8')
