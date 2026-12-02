"""Index-size-adaptive neighbors on frozen, fully retained prediction vectors."""
from unified import ROOT,Store,RECALModel,guard,dump,sha,forbid_labels
from type_pool_control import type_means
import argparse,json,sys,time,hashlib
import numpy as np
import torch


def adaptive_k(n):return min(n,max(2,min(200,int(.02*n))))


@torch.no_grad()
def knn_multi(reference,queries,ks):
    center=reference.mean(0);scale=reference.std(0);scale[scale<1e-6]=1.
    normal=torch.as_tensor((reference-center)/scale,device='cuda',dtype=torch.float32)
    answers={k:[] for k in ks};maximum=min(max(ks),len(reference))
    for start in range(0,len(queries),512):
        q=torch.as_tensor((queries[start:start+512]-center)/scale,device='cuda',dtype=torch.float32)
        distances=torch.cdist(q,normal).topk(maximum,largest=False,sorted=True).values
        for k in ks:answers[k].append(distances[:,:min(k,maximum)].mean(1).cpu().numpy())
    return {k:np.concatenate(v) for k,v in answers.items()}


@torch.no_grad()
def run(ds,seed):
    torch.set_num_threads(6);guard();started=time.monotonic();source=ROOT/'results/EDAPT'/ds/f'seed{seed}'
    source_seal=json.loads((source/'SCORE_SEAL.json').read_text(encoding='utf-8'));checkpoint=source/'checkpoint.pt'
    if sha(checkpoint)!=source_seal['score_files']['checkpoint.pt']:raise ValueError('Frozen source checkpoint changed')
    home=ROOT/'data'/ds;meta=json.loads((home/'MANIFEST.json').read_text(encoding='utf-8'));grain=meta['split']['granularity'];store=Store(home,meta)
    state=torch.load(checkpoint,map_location='cuda',weights_only=False)
    model=RECALModel(meta['feature_dim'],meta['relations'],state['config']).cuda();model.load_state_dict(state['model']);model.eval()
    key=hashlib.sha256((sha(checkpoint)+sha(home/'MANIFEST.json')+sha(__file__)).encode()).hexdigest()[:20]
    cache=ROOT/'cache/frozen_vectors'/ds/key;cache.mkdir(parents=True,exist_ok=True)
    dump(cache/'CACHE_METADATA.json',dict(source_checkpoint_sha256=sha(checkpoint),manifest_sha256=sha(home/'MANIFEST.json'),producer_sha256=sha(__file__),labels_read=False))
    def vectors(tag):
        p=cache/(tag+'.npz')
        if p.exists():
            with np.load(p) as z:return {k:z[k] for k in z.files}
        guard();g=store.graph(tag).to(torch.device('cuda'));h=model.embed(g)
        if grain=='entity':a=dict(global_view=h.float().cpu().numpy())
        else:a=dict(global_view=h.mean(0,keepdim=True).float().cpu().numpy(),type_view=type_means(h,g.ntype,meta['node_types']).float().cpu().numpy())
        del g,h;np.savez_compressed(p,**a);return a
    views=['global_view'] if grain=='entity' else ['global_view','type_view'];groups={}
    for group in ('fit','reference','test'):
        if group=='fit' and grain=='entity':groups[group]={'global_view':np.load(source/'FIT_NEIGHBOR_INDEX.npy')};continue
        blocks={v:[] for v in views}
        for tag in meta['split'][group]:
            a=vectors(tag)
            for v in views:blocks[v].append(a[v])
        groups[group]={v:np.concatenate(a) for v,a in blocks.items()}
    ids=np.load(source/'TARGET_SCORES.npz')['ids'];plan=ROOT/'R2_ADAPTIVE_NEIGHBOR_PLAN.json'
    for view in views:
        index=groups['fit'][view];k=adaptive_k(len(index));ks=sorted(set([10,k]))
        ref=knn_multi(index,groups['reference'][view],ks);target=knn_multi(index,groups['test'][view],ks)
        jobs=[('EDAPT-reencoded-k10',10)] if view=='global_view' else []
        jobs += [('EDAPT-adaptive-neighbors' if view=='global_view' else 'EDAPT-adaptive-typepool',k)]
        if grain=='entity':jobs += [('EDAPT-adaptive-typepool',k)]
        for variant,used_k in jobs:
            out=ROOT/'results'/variant/ds/source.name
            if (out/'SCORE_SEAL.json').exists():continue
            out.mkdir(parents=True,exist_ok=True);score=target[used_k];normal=ref[used_k];threshold=float(np.quantile(normal,.99))
            if len(score)!=len(ids):raise ValueError('Target identity population changed')
            np.savez_compressed(out/'TARGET_SCORES.npz',ids=ids,score=score)
            np.savez_compressed(out/'REFERENCE_COMPONENTS.npz',score=normal,threshold=np.array(threshold))
            dump(out/'ADAPTIVE_AUDIT.json',dict(view=view,k=used_k,index_points=len(index),source_checkpoint_sha256=sha(checkpoint),cached_vectors=str(cache),labels_read=False,
                neural_retraining=False,matched_k10_control_on_same_vectors=True,elapsed_seconds=time.monotonic()-started))
            dump(out/'SCORE_SEAL.json',dict(source_seal,variant=variant,threshold=threshold,config_file=str(plan),config_sha256=sha(plan),code_sha256=sha(__file__),
                 score_files={f:sha(out/f) for f in ('TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','ADAPTIVE_AUDIT.json')},development_only=True))
            print('ADAPTIVE_NEIGHBORS_FROZEN',ds,seed,variant,used_k,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();sys.addaudithook(forbid_labels);run(a.dataset,a.seed)
