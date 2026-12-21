"""Independently reconstruct native node decisions and matched counts from the archive."""
from pathlib import Path
import sys, zipfile, json
import numpy as np
from sklearn.metrics import average_precision_score
from diagnostic_ablation import load_array

root = Path(__file__).resolve().parent
runs = json.loads((root/'pids_nodes.json').read_text())['runs']
masks = np.load(root/'pids_decisions.npz')
rows = {}
def add(key, **fields):
    rows.setdefault(key,[]).append(fields)

def count(a,b,y,record,key):
    vals = []
    for k in (0,1):
        vals.extend([int(np.sum((a==0)&(b==1)&(y==k))), int(np.sum((a==1)&(b==0)&(y==k)))])
    u,v,x,w = vals
    assert vals+[u-v,x-w]==record[key]
    add(record['task']+'_'+key, neg_in=u,neg_out=v,pos_in=x,pos_out=w,
        net=abs(u-v),matched=u+v,hidden=2*min(u,v),hidden_positive=2*min(x,w))

assert len(runs)==10 and len({(r['task'],r['seed']) for r in runs})==10
with zipfile.ZipFile(sys.argv[1]) as z:
    for row in runs:
        task,seed = row['task'],row['seed']
        assert seed in range(5)
        lab = load_array(z,f'training/data/{task}/labels.npz')
        y,ids=lab['labels'].astype(int),lab['ids']
        assert len(ids)==len(np.unique(ids))
        np.testing.assert_array_equal(ids,masks[task+'_ids'])
        np.testing.assert_array_equal(y,masks[task+'_labels'])
        models=['EDAPT-distance'] if task=='cadets' else ['EDAPT-U-r34','EDAPT-U-r34-oas']
        methods=['mean_val_loss','max_val_loss']
        pred={}
        for model in models:
            base=f'runs/{model}/{task}/seed{seed}/'
            data=load_array(z,base+'TARGET_SCORES.npz')
            np.testing.assert_array_equal(ids,data['ids'])
            s=data['score'].astype(float)
            r=load_array(z,base+'REFERENCE_COMPONENTS.npz')['score'].astype(float)
            ap=average_precision_score(y,s)
            for method in methods:
                name=model+'_'+method
                tau=r.mean() if method==methods[0] else r.max()
                info=row[name]
                np.testing.assert_allclose(tau,info['cutoff'],rtol=1e-13,atol=1e-15)
                a=np.unpackbits(masks[f'{task}_{seed}_{name}'],count=len(y)).astype(bool)
                np.testing.assert_array_equal(a,s>tau)
                pred[name]=a
                tn,fp,fn,tp=np.bincount(2*y+a,minlength=4).tolist()
                f1=2*tp/(2*tp+fp+fn)
                assert abs(f1-info['fscore'])<5.1e-6 and abs(ap-info['ap'])<5.1e-6
                assert [tn,fp,fn,tp]==[info[k] for k in ('tn','fp','fn','tp')]
                extra={}
                if method==methods[1]:
                    b=s>np.delete(r,r.argmax()).max()
                    extra['remove_max']=int(sum(b!=a))
                    assert extra['remove_max']==info['max_omission_changes']
                add(task+'_'+name,ap=100*ap,f1=100*f1,fp=fp,tp=tp,**extra)
            count(*(pred[model+'_'+m] for m in methods),y,row,model+'_rule_transition')
        if len(models)>1:
            for m in methods:
                count(*(pred[model+'_'+m] for model in models),y,row,m+'_scorer_transition')
out={}
for name,items in rows.items():
    assert len(items)==5
    out[name]={k:float(np.mean([d[k] for d in items])) for k in items[0]}
print(json.dumps(out,indent=1))
(root/'pids_summary.json').write_text(json.dumps(out,indent=2),encoding='utf8')
