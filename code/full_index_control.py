"""Exact duplicate-weighted KNN over a complete frozen normal population."""
from unified import ROOT,Store,RECALModel,guard,sha,dump,forbid_labels
from adaptive_neighbor_control import adaptive_k
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch


def unique_index(reference):
    center=reference.mean(0,dtype=np.float64);scale=reference.std(0,dtype=np.float64);scale[scale<1e-6]=1.
    unique,counts=np.unique(reference,axis=0,return_counts=True)
    return ((unique-center)/scale).astype(np.float32),counts,center,scale


@torch.no_grad()
def weighted_knn(index,counts,query,ks,device='cuda',query_block=256,index_block=16384):
    if np.any(counts<=0):raise ValueError('Multiplicity must be positive')
    total=int(np.sum(counts));take=min(max(ks),len(index));answers={k:[] for k in ks}
    if any(k>total or k<1 for k in ks):raise ValueError('Invalid logical neighbor count')
    normal=torch.as_tensor(index,device=device,dtype=torch.float32)
    weights=torch.as_tensor(counts,device=device,dtype=torch.int64)
    for start in range(0,len(query),query_block):
        guard();q=torch.as_tensor(query[start:start+query_block],device=device,dtype=torch.float32)
        best=q.new_empty((len(q),0));ident=torch.empty((len(q),0),dtype=torch.int64,device=device)
        for offset in range(0,len(normal),index_block):
            distance=torch.cdist(q,normal[offset:offset+index_block],compute_mode='donot_use_mm_for_euclid_dist')
            value,which=distance.topk(min(take,distance.shape[1]),largest=False,sorted=True)
            joined=torch.cat((best,value),1);joined_id=torch.cat((ident,which+offset),1)
            best,order=joined.topk(min(take,joined.shape[1]),largest=False,sorted=True)
            ident=torch.gather(joined_id,1,order)
        w=weights[ident];before=torch.cumsum(w,1)-w
        for k in ks:
            used=torch.minimum(w,torch.clamp(k-before,min=0))
            if not torch.all(used.sum(1)==k):raise ValueError('Lost duplicate multiplicity')
            answers[k].append(((best*used).sum(1)/k).cpu().numpy())
    return {k:np.concatenate(v) for k,v in answers.items()}


@torch.no_grad()
def run(dataset,seed):
    started=time.monotonic();guard();torch.set_num_threads(6)
    home=ROOT/'data'/dataset;meta=json.loads((home/'MANIFEST.json').read_text(encoding='utf-8'))
    if meta['split']['granularity']!='entity':raise ValueError('Complete graph index already exists; no entity expansion needed')
    source=ROOT/'results/EDAPT'/dataset/f'seed{seed}';seal=json.loads((source/'SCORE_SEAL.json').read_text(encoding='utf-8'))
    checkpoint=source/'checkpoint.pt'
    if sha(checkpoint)!=seal['score_files']['checkpoint.pt']:raise ValueError('Frozen checkpoint changed')
    state=torch.load(checkpoint,map_location='cuda',weights_only=False)
    model=RECALModel(meta['feature_dim'],meta['relations'],state['config']).cuda();model.load_state_dict(state['model']);model.eval()
    store=Store(home,meta);vectors={};paths={}
    cache=ROOT/'cache/full_index_vectors'/dataset/f'seed{seed}_{sha(checkpoint)[:12]}'
    cache.mkdir(parents=True,exist_ok=True)
    old_audit=ROOT/'results/EDAPT-adaptive-neighbors'/dataset/f'seed{seed}/ADAPTIVE_AUDIT.json'
    old_cache=Path(json.loads(old_audit.read_text(encoding='utf-8'))['cached_vectors']) if old_audit.exists() else None
    for group in ('fit','reference','test'):
        blocks=[]
        for tag in meta['split'][group]:
            path=cache/(tag+'.npy');old=old_cache/(tag+'.npz') if old_cache else None
            if path.exists():z=np.load(path)
            elif old is not None and old.exists():
                with np.load(old) as a:z=a['global_view']
                np.save(path,z,allow_pickle=False)
            else:
                guard();g=store.graph(tag).to(torch.device('cuda'));z=model.embed(g).float().cpu().numpy();del g
                np.save(path,z,allow_pickle=False)
            blocks.append(z);paths[tag]=dict(path=str(path),sha256=sha(path))
        vectors[group]=np.concatenate(blocks)
    del model;torch.cuda.empty_cache()
    ids=np.load(source/'TARGET_SCORES.npz')['ids']
    if len(ids)!=len(vectors['test']):raise ValueError('Target population changed')
    plan=ROOT/'R3_FULL_INDEX_PLAN.json'
    for kind,index in (('cap',np.load(source/'FIT_NEIGHBOR_INDEX.npy')),('full',vectors['fit'])):
        unique,counts,center,scale=unique_index(index);ks=[10] if kind=='cap' else [10,adaptive_k(len(index))]
        ks=sorted(set(ks));ref=weighted_knn(unique,counts,(vectors['reference']-center)/scale,ks)
        target=weighted_knn(unique,counts,(vectors['test']-center)/scale,ks)
        for k in ks:
            variant='EDAPT-full-index-cap-control' if kind=='cap' else ('EDAPT-full-index' if k==10 else 'EDAPT-full-index-adaptive')
            out=ROOT/'results'/variant/dataset/f'seed{seed}'
            if (out/'SCORE_SEAL.json').exists():continue
            out.mkdir(parents=True,exist_ok=True);threshold=float(np.quantile(ref[k],.99))
            np.savez_compressed(out/'TARGET_SCORES.npz',ids=ids,score=target[k])
            np.savez_compressed(out/'REFERENCE_COMPONENTS.npz',score=ref[k],threshold=np.array(threshold))
            dump(out/'INDEX_AUDIT.json',dict(normal_index_points=len(index),unique_vectors=len(unique),duplicate_weight_sum=int(counts.sum()),
                 k=k,query_vectors=paths,source_checkpoint_sha256=sha(checkpoint),labels_read=False,elapsed_seconds=time.monotonic()-started))
            dump(out/'SCORE_SEAL.json',dict(dataset=dataset,variant=variant,seed=seed,granularity='entity',evaluated_units=len(ids),
                 threshold=threshold,reference_quantile=.99,config_file=str(plan),config_sha256=sha(plan),code_sha256=sha(__file__),
                 manifest_sha256=sha(home/'MANIFEST.json'),model_and_threshold_frozen_before_labels=True,labels_read=False,
                 score_files={n:sha(out/n) for n in ('TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','INDEX_AUDIT.json')},development_only=True))
            print('FULL_INDEX_FROZEN',dataset,seed,variant,'logical',len(index),'unique',len(unique),'k',k,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True)
    a=p.parse_args();sys.addaudithook(forbid_labels);run(a.dataset,a.seed)
