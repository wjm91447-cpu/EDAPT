"""A single EDAPT producer for all five benchmarks, with fixed task readouts.

Legacy source attribution is retained in code/legacy_core. This is a new
controlled experiment, not a relabeling of earlier dataset-specific winners.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='6'
from pathlib import Path
from collections import OrderedDict
import argparse,hashlib,json,time
import numpy as np
import torch
from torch.nn import functional as F
import psutil
from legacy_core.src.graphio import Graph,_rel_caches
from legacy_core.src.model.autoencoder import RECALModel
from legacy_core.src.masking import RelationMasker
from legacy_core.src.inference import compute_errors,ErrorTable
from legacy_core.src.calibrate import CalibrationTable

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(temp,path)


def guard():
    if (ROOT/'STOP').exists():raise InterruptedError('User STOP at task boundary')
    headroom=float(os.environ.get('WB_MEM_GUARD_GIB','12'))
    if psutil.virtual_memory().available<headroom*1024**3:raise MemoryError('Preserve%.0fGiB system headroom'%headroom)


def forbid_labels(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        if 'label' in Path(os.fsdecode(args[0])).name.lower():raise PermissionError('Producer cannot open evaluation labels')


def make_graph(tag,x,edge_index,etype,ntype,nr):
    n=len(x);rs,rd,rp=_rel_caches(edge_index,etype,nr,n)
    edge_attr=np.eye(nr,dtype=np.float32)[etype]
    tensor=torch.from_numpy
    return Graph(tag,n,tensor(x),tensor(edge_index),tensor(etype.astype(np.int64)),tensor(edge_attr),tensor(ntype.astype(np.int64)),
                 [tensor(a) for a in rs],[tensor(a) for a in rd],[tensor(a) for a in rp])


class Store:
    def __init__(self,home,manifest):self.home=home;self.manifest=manifest;self.cache=OrderedDict()
    def arrays(self,tag):
        if tag in self.cache:self.cache.move_to_end(tag);return self.cache[tag]
        z=np.load(self.home/(tag+'.npz'));value={k:z[k] for k in z.files};z.close();self.cache[tag]=value
        while len(self.cache)>4:self.cache.popitem(last=False)
        return value
    def graph(self,tag,rng=None,max_edges=None):
        z=self.arrays(tag);edges=z['edge_index'];rel=z['etype'];x=z['x'];types=z['ntype']
        if max_edges is not None and len(rel)>max_edges:
            chosen=rng.choice(len(rel),max_edges,replace=False);edges=edges[:,chosen];rel=rel[chosen]
            nodes,reverse=np.unique(edges,return_inverse=True);edges=reverse.reshape(2,-1)
            x=x[nodes].copy();types=types[nodes].copy()
        return make_graph(tag,x,edges,rel,types,self.manifest['relations'])


def upper_position(reference,values):
    r=np.sort(np.asarray(reference,dtype=float));v=np.asarray(values,dtype=float)
    # Smoothed >= tail, preserving tied-score groups and bounded extreme values.
    return 1.0-(1+len(r)-np.searchsorted(r,v,side='left'))/(len(r)+1)


def combine_evidence(errors,cal,nr):
    q=cal.transform(errors,nr);p=np.clip(1-q,1e-12,1.)
    count=np.bincount(errors.node,minlength=errors.num_nodes)
    total=np.bincount(errors.node,weights=-np.log(p),minlength=errors.num_nodes)
    return np.divide(total,count,out=np.zeros_like(total),where=count>0)


@torch.no_grad()
def embed(model,graph,grain):
    value=model.embed(graph)
    return (value.mean(0,keepdim=True) if grain=='graph' else value).float().cpu().numpy()


@torch.no_grad()
def knn(reference,values,k=10):
    center=reference.mean(0);scale=reference.std(0);scale[scale<1e-6]=1.
    r=torch.as_tensor((reference-center)/scale,device='cuda',dtype=torch.float32)
    ans=[]
    for start in range(0,len(values),512):
        v=torch.as_tensor((values[start:start+512]-center)/scale,device='cuda',dtype=torch.float32)
        distance=torch.cdist(v,r).topk(min(k,len(r)),largest=False).values.mean(1)
        ans.append(distance.cpu().numpy())
    return np.concatenate(ans)


def produce(dataset,seed,variant):
    guard();torch.set_num_threads(6);torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    config=json.loads((ROOT/'EXPERIMENT_CONFIG.json').read_text(encoding='utf-8'))
    home=ROOT/'data'/dataset;meta=json.loads((home/'MANIFEST.json').read_text(encoding='utf-8'));split=meta['split']
    out=ROOT/'results'/variant/dataset/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'SCORE_SEAL.json').exists():print('REUSE_SEALED',out,flush=True);return
    cfg=dict(model=dict(config['model']),mask=dict(config['mask']))
    if variant=='MAGIC-style-matched':
        cfg['model'].update(decoder='shared_gat',embedding_view='last_layer')
        cfg['mask']['mode']='uniform'
    elif variant=='uniform-mask':cfg['mask']['mode']='uniform'
    elif variant=='shared-decoder':cfg['model']['decoder']='shared_linear'
    elif variant!='EDAPT':raise ValueError('Unknown fixed variant')
    rng=np.random.RandomState(seed);store=Store(home,meta);nr=meta['relations'];grain=split['granularity']
    freq=np.zeros(nr,dtype=np.float64)
    for tag in split['fit']:freq+=np.bincount(store.arrays(tag)['etype'],minlength=nr)
    masker=RelationMasker(cfg,freq)
    model=RECALModel(meta['feature_dim'],nr,cfg).cuda()
    checkpoint=out/'checkpoint.pt';curve=[];started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    if checkpoint.exists():
        state=torch.load(checkpoint,weights_only=False,map_location='cuda');model.load_state_dict(state['model']);curve=state['curve']
    else:
        optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        for step in range(config['optimizer_updates']):
            guard();tag=split['fit'][step%len(split['fit'])]
            # A shuffled cyclic schedule gives every fit graph priority before repeats.
            if step%len(split['fit'])==0:
                order=rng.permutation(len(split['fit']))
            tag=split['fit'][int(order[step%len(split['fit'])])]
            graph=store.graph(tag,rng,config['training_edge_cap']).to(torch.device('cuda'))
            model.train();mask=masker.sample(graph)
            if not mask.any():raise ValueError('Empty training mask')
            loss,_=model(graph,mask);optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            curve.append(dict(step=step+1,graph=tag,loss=float(loss.detach()),nodes=graph.num_nodes,edges=graph.num_edges))
            del graph
            if (step+1)%25==0:print(dataset,variant,'seed',seed,'update',step+1,'loss',curve[-1]['loss'],flush=True)
        torch.save(dict(model=model.state_dict(),curve=curve,config=cfg,seed=seed,manifest_sha256=sha(home/'MANIFEST.json')),checkpoint)
    dump(out/'FROZEN_TRAINING.json',dict(config=config,effective_model=cfg,seed=seed,
         checkpoint_sha256=sha(checkpoint),training_labels_read=False,optimizer_updates=len(curve),
         training_seconds=time.monotonic()-started,device=torch.cuda.get_device_name(0),
         peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
         note='200 optimizer updates are not200epochs; training-only edge cap; evaluation remains complete'))
    model.eval();fit_vectors=[]
    for tag in split['fit']:
        guard();g=store.graph(tag).to(torch.device('cuda'));z=embed(model,g,grain);del g
        if grain=='entity' and len(z)>config['knn_reference_cap']//len(split['fit']):
            z=z[rng.choice(len(z),config['knn_reference_cap']//len(split['fit']),replace=False)]
        fit_vectors.append(z)
    fit_vectors=np.concatenate(fit_vectors);np.save(out/'FIT_NEIGHBOR_INDEX.npy',fit_vectors,allow_pickle=False)
    del fit_vectors
    ref_errors=[];ref_vectors=[];ref_n=[]
    for i,tag in enumerate(split['reference']):
        guard();g=store.graph(tag).to(torch.device('cuda'))
        z=embed(model,g,grain);error=compute_errors(model,g,n_rounds=config['inference_mask_rounds'],seed=seed)
        ref_errors.append(error);ref_vectors.append(z);ref_n.append(g.num_nodes);del g
        if (i+1)%10==0:print(dataset,variant,'reference',i+1,'/',len(split['reference']),flush=True)
    offsets=np.cumsum([0]+ref_n[:-1]).tolist()
    errors=ErrorTable.concat(ref_errors,offsets);cal=CalibrationTable.build(errors,nr,min_samples=50)
    cal.save(out/'RELATION_REFERENCE.pkl')
    ref_residual=[combine_evidence(error,cal,nr) for error in ref_errors]
    if grain=='graph':ref_residual=np.array([value.mean() for value in ref_residual])
    else:ref_residual=np.concatenate(ref_residual)
    fit_vectors=np.load(out/'FIT_NEIGHBOR_INDEX.npy');ref_vectors=np.concatenate(ref_vectors)
    ref_knn=knn(fit_vectors,ref_vectors,k=config['knn_neighbors'])
    ref_score=(.5*upper_position(ref_residual,ref_residual)+.5*upper_position(ref_knn,ref_knn))
    if variant=='MAGIC-style-matched':ref_score=ref_knn.copy()
    threshold=float(np.quantile(ref_score,config['reference_quantile']))
    np.savez_compressed(out/'REFERENCE_COMPONENTS.npz',residual=ref_residual,knn=ref_knn,score=ref_score,threshold=np.array(threshold))
    all_ids=[];all_scores=[];all_residual=[];all_knn=[];test_offset=0
    for i,tag in enumerate(split['test']):
        guard();g=store.graph(tag).to(torch.device('cuda'));z=embed(model,g,grain)
        error=compute_errors(model,g,n_rounds=config['inference_mask_rounds'],seed=seed)
        residual=combine_evidence(error,cal,nr);del g
        if grain=='graph':residual=np.array([residual.mean()])
        kd=knn(fit_vectors,z,k=config['knn_neighbors'])
        s=.5*upper_position(ref_residual,residual)+.5*upper_position(ref_knn,kd)
        if variant=='MAGIC-style-matched':s=kd.copy()
        ids=np.array([int(tag.replace('graph',''))]) if grain=='graph' else np.arange(test_offset,test_offset+len(s))
        test_offset+=len(s);all_ids.append(ids);all_scores.append(s);all_residual.append(residual);all_knn.append(kd)
        print(dataset,variant,'target',i+1,'/',len(split['test']),'complete scores',len(s),flush=True)
    np.savez_compressed(out/'TARGET_SCORES.npz',ids=np.concatenate(all_ids),score=np.concatenate(all_scores),
                        residual=np.concatenate(all_residual),knn=np.concatenate(all_knn))
    dump(out/'SCORE_SEAL.json',dict(dataset=dataset,variant=variant,seed=seed,granularity=grain,
         evaluated_units=sum(map(len,all_ids)),model_and_threshold_frozen_before_labels=True,labels_read=False,
         config_sha256=sha(ROOT/'EXPERIMENT_CONFIG.json'),manifest_sha256=sha(home/'MANIFEST.json'),
         code_sha256=sha(__file__),threshold=threshold,reference_quantile=config['reference_quantile'],
         score_files={name:sha(out/name) for name in ('checkpoint.pt','REFERENCE_COMPONENTS.npz','TARGET_SCORES.npz')},
         elapsed_seconds=time.monotonic()-started,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))
    print('SCORES_FROZEN',dataset,variant,seed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--variant',default='EDAPT');a=p.parse_args();sys=__import__('sys');sys.addaudithook(forbid_labels)
    try:produce(a.dataset,a.seed,a.variant)
    except torch.cuda.OutOfMemoryError:
        dump(ROOT/'audit/OOM.json',dict(dataset=a.dataset,variant=a.variant,seed=a.seed,
             action='stop this configuration; scores incomplete, no evaluation population reduced'));raise
