"""A normal-only regularized covariance metric on fully frozen representations."""
from unified import ROOT,guard,sha,dump,forbid_labels
from official_pretrained_cpu_probe import unique_rows,score
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch


from oas_geometry import geometry,shrinkage


def run(ds,seed):
    torch.set_num_threads(3);guard();started=time.monotonic()
    meta=json.loads((ROOT/'data'/ds/'MANIFEST.json').read_text(encoding='utf-8'));grain=meta['split']['granularity']
    original=ROOT/'results/EDAPT'/ds/f'seed{seed}';checkpoint=original/'checkpoint.pt';parent=json.loads((original/'SCORE_SEAL.json').read_text(encoding='utf-8'))
    if sha(checkpoint)!=parent['score_files']['checkpoint.pt']:raise ValueError('Frozen model changed')
    vectors={}
    if grain=='entity':
        audit=json.loads((ROOT/'results/EDAPT-full-index'/ds/f'seed{seed}/INDEX_AUDIT.json').read_text(encoding='utf-8'))
        def load_vector(tag):
            item=audit['query_vectors'][tag];p=Path(item['path'])
            if sha(p)!=item['sha256']:raise ValueError('Frozen representation cache changed')
            return np.load(p)
    else:
        audit=json.loads((ROOT/'results/EDAPT-adaptive-neighbors'/ds/f'seed{seed}/ADAPTIVE_AUDIT.json').read_text(encoding='utf-8'))
        cache=Path(audit['cached_vectors']);cached=json.loads((cache/'CACHE_METADATA.json').read_text(encoding='utf-8'))
        if cached['source_checkpoint_sha256']!=sha(checkpoint):raise ValueError('Graph representation model mismatch')
        def load_vector(tag):
            with np.load(cache/(tag+'.npz')) as z:return z['type_view']
    for group in ('fit','reference','test'):
        guard();vectors[group]=np.concatenate([load_vector(tag) for tag in meta['split'][group]])
    unique,_,weights=unique_rows(vectors['fit']);unique=unique.astype(np.float64)
    center,diagonal,whitener,cov=geometry(unique,weights)
    ids=np.load(original/'TARGET_SCORES.npz')['ids'];plan=ROOT/'R4_OAS_GEOMETRY_PLAN.json'
    for variant,transform in [('EDAPT-normal-geometry-diagonal',diagonal),('EDAPT-normal-geometry-oas',whitener)]:
        out=ROOT/'results'/variant/ds/f'seed{seed}'
        if (out/'SCORE_SEAL.json').exists():continue
        out.mkdir(parents=True,exist_ok=True);index=(unique-center)@transform
        ref=score(index,weights,(vectors['reference']-center)@transform,[10])[10]
        target=score(index,weights,(vectors['test']-center)@transform,[10])[10]
        if len(target)!=len(ids):raise ValueError('Prediction population changed')
        tau=float(np.quantile(ref,.99));np.savez_compressed(out/'TARGET_SCORES.npz',ids=ids,score=target)
        np.savez_compressed(out/'REFERENCE_COMPONENTS.npz',score=ref,threshold=np.array(tau))
        np.savez_compressed(out/'NORMAL_GEOMETRY.npz',center=center,transform=transform,covariance=cov)
        dump(out/'GEOMETRY_AUDIT.json',dict(source_checkpoint_sha256=sha(checkpoint),dimension=unique.shape[1],normal_units=int(weights.sum()),unique_normal_vectors=len(unique),
             pooling='entity' if grain=='entity' else 'native-type means',covariance_shrinkage=shrinkage(cov,weights.sum()),labels_read=False,
             score_helper_sha256=sha(ROOT/'code/official_pretrained_cpu_probe.py'),elapsed_seconds=time.monotonic()-started))
        dump(out/'SCORE_SEAL.json',dict(dataset=ds,variant=variant,seed=seed,granularity=grain,evaluated_units=len(ids),threshold=tau,reference_quantile=.99,
             config_file=str(plan),config_sha256=sha(plan),code_sha256=sha(__file__),manifest_sha256=sha(ROOT/'data'/ds/'MANIFEST.json'),
             score_files={n:sha(out/n) for n in ('TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','NORMAL_GEOMETRY.npz','GEOMETRY_AUDIT.json')},
             labels_read=False,model_and_threshold_frozen_before_labels=True,development_only=True))
        print('NORMAL_GEOMETRY_FROZEN',ds,seed,variant,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    sys.addaudithook(forbid_labels);run(a.dataset,a.seed)
