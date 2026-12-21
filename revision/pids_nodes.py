"""Replay the pinned PIDSMaker node evaluation stage with shared archived inputs."""
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import zipfile

os.environ['WANDB_MODE'] = 'offline'
import torch
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, f1_score

from diagnostic_ablation import load_array, grouped_contributions, transitions

repo = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(repo))
from pidsmaker.detection.evaluation_methods import node_evaluation as node
from pidsmaker.detection.evaluation_methods import evaluation_utils as evaluation

root = Path(__file__).resolve().parent
torch.set_num_threads(2)

def run_node(ids, y, scores, reference, method):
    # This interface expects a database label lookup, a training-membership tag
    # and time-window metadata. Only the labels are available and evaluated.
    positives = set(ids[y == 1].tolist())
    cfg = SimpleNamespace(evaluation=SimpleNamespace(node_evaluation=SimpleNamespace(
        threshold_method=method, max_val_loss=SimpleNamespace(alpha=1.0), use_kmeans=False)),
        dataset=SimpleNamespace(timezone='UTC'))
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as folder:
        val = Path(folder) / 'val'
        test = Path(folder) / 'test'
        val.mkdir()
        test.mkdir()
        pd.DataFrame({'loss':reference.astype(float)}).to_csv(val/'0.csv',index=False)
        pd.DataFrame({'node':ids,'loss':scores.astype(float)}).to_csv(test/'0.csv',index=False)
        with patch.object(node,'get_ground_truth_nids',return_value=(positives,{})), \
             patch.object(node,'_get_train_node_set',return_value=set()), \
             patch.object(node,'datetime_to_ns_time_US_handle_nano',new=lambda *args,**kwargs:0):
            out,cutoff,_ = node.get_node_predictions_node_level(str(val),str(test),cfg)
    assert len(out)==len(ids)==len(np.unique(ids))
    pred = np.array([out[i]['y_hat'] for i in ids.tolist()],dtype=bool)
    observed = np.array([out[i]['score'] for i in ids.tolist()])
    np.testing.assert_array_equal([out[i]['y_true'] for i in ids.tolist()],y)
    np.testing.assert_allclose(observed, scores, rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(pred,observed>cutoff)
    np.testing.assert_array_equal(pred,scores.astype(float)>float(cutoff))
    expected = np.mean(reference.astype(float)) if method=='mean_val_loss' else np.max(reference)
    np.testing.assert_allclose(cutoff,expected)
    # Only metrics checked below are exported. The upstream auxiliary MCC
    # integer product may overflow at entity scale.
    with np.errstate(over='ignore', invalid='ignore'):
        stats = evaluation.classifier_evaluation(y,pred,observed)
    assert abs(stats['ap']-average_precision_score(y,observed))<.0000051
    assert abs(stats['fscore']-f1_score(y,pred,zero_division=0))<.0000051
    assert stats['tp']==np.sum(pred & (y==1)) and stats['fp']==np.sum(pred & (y==0))
    row = {k:float(stats[k]) for k in ['ap','fscore','tp','fp','fn','tn']}
    row.update(max_csv_error=float(abs(observed-scores).max()),cutoff=float(cutoff), ties=int(np.sum(observed==cutoff)))
    if method=='max_val_loss':
        second = np.partition(reference,-2)[-2]
        responsive = (observed>second)&(observed<=cutoff)
        row['max_omission_changes']=int(responsive.sum())
    del out
    gc.collect()
    return pred,row

def main():
    results = []
    methods = ['mean_val_loss','max_val_loss']
    raw = {}
    with zipfile.ZipFile(sys.argv[1]) as z:
        for task, models in [('cadets',['EDAPT-distance']),('theia',['EDAPT-U-r34','EDAPT-U-r34-oas'])]:
            lab = load_array(z, f'training/data/{task}/labels.npz')
            ids,y = lab['ids'],lab['labels'].astype(int)
            raw[task+'_ids'] = ids
            raw[task+'_labels'] = y
            for seed in range(5):
                record = dict(task=task,seed=seed)
                masks = {}
                for model in models:
                    base = f'runs/{model}/{task}/seed{seed}/'
                    data = load_array(z,base+'TARGET_SCORES.npz')
                    np.testing.assert_array_equal(ids,data['ids'])
                    s = data['score']
                    ref = load_array(z,base+'REFERENCE_COMPONENTS.npz')['score']
                    for method in methods:
                        name = model+'_'+method
                        pred,row = run_node(ids,y,s,ref,method)
                        raw[f'{task}_{seed}_{name}']=np.packbits(pred)
                        masks[name]=pred
                        record[name]=row
                    if task=='cadets':
                        values,counts = np.unique(s[y==1],return_counts=True)
                        block = (s==values[counts.argmax()]) & (y==1)
                        record['group_points']=100*grouped_contributions(s,y==1,block)[0]
                    a,b = [masks[model+'_'+method] for method in methods]
                    assert not np.any(b & ~a)
                    record[model+'_rule_transition']=transitions(a,b,y)
                if task=='theia':
                    for method in methods:
                        a,b = [masks[m+'_'+method] for m in models]
                        record[method+'_scorer_transition']=transitions(a,b,y)
                results.append(record)
                print(task,seed,record,flush=True)
    files = [Path(mod.__file__) for mod in (node,evaluation)]
    meta = dict(source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                versions=[torch.__version__,pd.__version__,np.__version__,sklearn.__version__])
    (root/'pids_nodes.json').write_text(json.dumps(dict(meta=meta,runs=results),indent=2),encoding='utf8')
    np.savez_compressed(root/'pids_decisions.npz',**raw)

if __name__=='__main__':
    main()
