"""Exact duplicate-weighted local mean-distance ratio, distinct from LOF."""
from unified import ROOT,guard,sha,dump,forbid_labels
from official_pretrained_cpu_probe import unique_rows
import numpy as np
from scipy.spatial import cKDTree
import json,sys,argparse


def local_index(index,k=10):
    unique,_,weights=unique_rows(index);tree=cKDTree(unique)
    d,j=tree.query(unique,k=min(k+1,len(unique)),workers=3)
    if d.ndim==1:d=d[:,None];j=j[:,None]
    use_weights=weights[j]-(j==np.arange(len(unique))[:,None])
    before=np.cumsum(use_weights,1)-use_weights;use=np.minimum(use_weights,np.maximum(k-before,0))
    if not np.all(use.sum(1)==k):raise ValueError('Training self exclusion lost logical neighbors')
    local=(d*use).sum(1)/k;positive=local[local>0]
    floor=max(1e-12,np.finfo(np.float64).eps*max(1.,float(positive.mean()) if len(positive) else 1.))
    return unique,weights,local,floor


def ratio(index,weights,local,floor,query,k=10):
    unique,inverse,_=unique_rows(query);tree=cKDTree(index)
    d,j=tree.query(unique,k=min(k,len(index)),workers=3)
    if d.ndim==1:d=d[:,None];j=j[:,None]
    counts=weights[j];before=np.cumsum(counts,1)-counts;use=np.minimum(counts,np.maximum(k-before,0))
    if not np.all(use.sum(1)==k):raise ValueError('Query logical population changed')
    numerator=(d*use).sum(1)/k;denominator=(local[j]*use).sum(1)/k
    return (numerator/np.maximum(denominator,floor))[inverse]


def run(source,seed=0):
    guard();ds='cadets';parent=ROOT/'results'/source/ds/f'seed{seed}';receipt=json.loads((parent/'SCORE_SEAL.json').read_text(encoding='utf-8'))
    for name,expected in receipt['score_files'].items():
        if sha(parent/name)!=expected:raise ValueError('Modified frozen parent '+name)
    meta=json.loads((ROOT/'data'/ds/'MANIFEST.json').read_text(encoding='utf-8'));vectors={}
    for group in ('fit','reference','test'):vectors[group]=np.concatenate([np.load(parent/'frozen_vectors'/(tag+'.npy')) for tag in meta['split'][group]])
    index=vectors['fit'];center=index.mean(0,dtype=np.float64);scale=index.std(0,dtype=np.float64);scale[scale<1e-6]=1.
    normal,weights,local,floor=local_index((index-center)/scale)
    ref=ratio(normal,weights,local,floor,(vectors['reference']-center)/scale)
    target=ratio(normal,weights,local,floor,(vectors['test']-center)/scale)
    variant=source+'-local-ratio';out=ROOT/'results'/variant/ds/f'seed{seed}'
    if (out/'SCORE_SEAL.json').exists():return
    out.mkdir(parents=True,exist_ok=True);tau=float(np.quantile(ref,.99));plan=ROOT/'R12_LOCAL_DISTANCE_RATIO_PLAN.json'
    np.savez_compressed(out/'TARGET_SCORES.npz',ids=np.load(parent/'TARGET_SCORES.npz')['ids'],score=target)
    np.savez_compressed(out/'REFERENCE_COMPONENTS.npz',score=ref,threshold=np.array(tau))
    dump(out/'LOCAL_RATIO_AUDIT.json',dict(source_variant=source,source_checkpoint_sha256=receipt['score_files']['checkpoint.pt'],index_nodes=len(index),unique_index_vectors=len(normal),
        zero_local_density_vectors=int(np.sum(local==0)),density_floor=floor,training_self_excluded=True,duplicate_multiplicities_preserved=True,labels_read=False,gradient_training=False))
    dump(out/'SCORE_SEAL.json',dict(dataset=ds,variant=variant,seed=seed,granularity='entity',evaluated_units=len(target),threshold=tau,reference_quantile=.99,
        config_file=str(plan),config_sha256=sha(plan),code_sha256=sha(__file__),manifest_sha256=receipt['manifest_sha256'],
        score_files={name:sha(out/name) for name in ('TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','LOCAL_RATIO_AUDIT.json')},labels_read=False,model_and_threshold_frozen_before_labels=True,development_only=True))
    print('LOCAL_RATIO_FROZEN',variant,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--seed',type=int,default=0);a=p.parse_args();sys.addaudithook(forbid_labels);run(a.source,a.seed)
