"""One fixed profile-distilled canonical inference rule for all five tasks."""
from unified import ROOT,Store,guard,sha,dump,forbid_labels
from distilled_model import DistilledModel
from canonical_context import ContextClasses,CanonicalVectors
from local_ratio_r12 import local_index,ratio
from type_pool_control import type_means
import torch
import numpy as np
import json,sys,argparse,time


def run(ds,seed,source):
    torch.set_num_threads(3);guard()
    parent=ROOT/'results'/source/ds/f'seed{seed}'
    receipt=json.loads((parent/'SCORE_SEAL.json').read_text(encoding='utf-8'))
    for name,expected in receipt['score_files'].items():
        if sha(parent/name)!=expected:raise ValueError('Frozen source modified: '+name)
    meta=json.loads((ROOT/'data'/ds/'MANIFEST.json').read_text(encoding='utf-8'))
    plan=ROOT/'R31_REPRESENTATION_STABILITY_PLAN.json';variant=source+'-canonical'
    out=ROOT/'results'/variant/ds/f'seed{seed}'
    if (out/'SCORE_SEAL.json').exists():return
    state=torch.load(parent/'checkpoint.pt',map_location='cpu',weights_only=False)
    model=DistilledModel(meta['feature_dim'],meta['relations'],state['config'])
    model.load_state_dict(state['model']);model=model.double().eval()
    class StreamingStore(Store):
        def arrays(self,tag):
            z=super().arrays(tag)
            while len(self.cache)>1:self.cache.popitem(last=False)
            return z
    store=StreamingStore(ROOT/'data'/ds,meta)
    classes=ContextClasses(state['config']['model']['n_layers']);canonical=CanonicalVectors()
    groups={};audits=[];started=time.monotonic()
    cache=ROOT/'cache/r31_canonical'/ds/receipt['score_files']['checkpoint.pt'][:16]
    cache.mkdir(parents=True,exist_ok=True);vector_files={}
    reuse=None
    if False:  # R24 checkpoints must never reuse R14 model vectors
        old=ROOT/'results/Profile-distilled-r14-canonical-cpu/cadets/seed0'
        sealed=json.loads((old/'SCORE_SEAL.json').read_text(encoding='utf-8'))
        if sha(old/'CANONICAL_INFERENCE_AUDIT.json')!=sealed['score_files']['CANONICAL_INFERENCE_AUDIT.json']:raise ValueError('Prior canonical audit changed')
        reuse=json.loads((old/'CANONICAL_INFERENCE_AUDIT.json').read_text(encoding='utf-8'))
        if reuse['source_checkpoint_sha256']!=receipt['score_files']['checkpoint.pt']:raise ValueError('Wrong prior checkpoint')
    for group in ('fit','reference','test'):
        values=[]
        for tag in meta['split'][group]:
            guard()
            if reuse is not None:
                item=reuse['vector_sha256'][tag];path=item['path']
                if sha(path)!=item['sha256']:raise ValueError('Prior vector changed')
                vectors=np.load(path)
                audits.append(dict(tag=tag,reused_verified_canonical_vector=True,nodes=len(vectors)))
            else:
                z=store.arrays(tag);color=classes.classes(z['x'],z['edge_index'],z['etype'])
                g=store.graph(tag);g.x=g.x.double();g.edge_attr=g.edge_attr.double()
                with torch.no_grad():raw=model.embed(g).numpy()
                vectors=canonical.apply(color,raw)
                audits.append(dict(tag=tag,nodes=len(raw),structural_classes=len(np.unique(color)),
                                   maximum_canonicalization_difference=float(np.max(np.abs(vectors-raw)))))
                if meta['split']['granularity']=='graph':
                    vectors=type_means(torch.from_numpy(vectors),g.ntype,meta['node_types']).numpy()
                path=cache/(tag+'.npy');np.save(path,vectors,allow_pickle=False);del g,raw
            vector_files[tag]=dict(path=str(path),sha256=sha(path));values.append(vectors)
            print('R31_CANONICAL',ds,seed,tag,len(vectors),time.monotonic()-started,flush=True)
        groups[group]=np.concatenate(values)
    fit=groups['fit'];center=fit.mean(0,dtype=np.float64);scale=fit.std(0,dtype=np.float64);scale[scale<1e-6]=1.
    normal,count,local,floor=local_index((fit-center)/scale)
    ref=ratio(normal,count,local,floor,(groups['reference']-center)/scale)
    target=ratio(normal,count,local,floor,(groups['test']-center)/scale)
    tau=float(np.quantile(ref,.99));out.mkdir(parents=True,exist_ok=True)
    ids=np.load(parent/'TARGET_SCORES.npz')['ids']
    np.savez_compressed(out/'TARGET_SCORES.npz',ids=ids,score=target)
    np.savez_compressed(out/'REFERENCE_COMPONENTS.npz',score=ref,threshold=np.array(tau))
    dump(out/'CANONICAL_INFERENCE_AUDIT.json',dict(source_variant=source,source_checkpoint_sha256=receipt['score_files']['checkpoint.pt'],
        backend='CPU',precision='FP64',graph_audits=audits,vector_sha256=vector_files,normal_index_units=len(fit),unique_normal_vectors=len(normal),
        zero_local_radius_vectors=int((local==0).sum()),floor=floor,labels_read=False,gradient_training=False,
        pooling='native-type means for graph tasks; no pooling for entity tasks',elapsed_seconds=time.monotonic()-started))
    dump(out/'SCORE_SEAL.json',dict(dataset=ds,variant=variant,seed=seed,granularity=meta['split']['granularity'],evaluated_units=len(ids),threshold=tau,
        reference_quantile=.99,config_file=str(plan),config_sha256=sha(plan),code_sha256=sha(__file__),manifest_sha256=receipt['manifest_sha256'],
        score_files={name:sha(out/name) for name in ('TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','CANONICAL_INFERENCE_AUDIT.json')},
        labels_read=False,model_and_threshold_frozen_before_labels=True,development_only=True,
        selected_candidate_threshold='strict normal-reference q99.5 recorded separately in R16 budget metrics; this sealed q99 row is the unchanged control'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--source',required=True);a=p.parse_args()
    sys.addaudithook(forbid_labels);run(a.dataset,a.seed,a.source)
