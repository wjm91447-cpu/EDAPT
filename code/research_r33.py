"""Same native-input distilled encoder on the unchanged five-task manifests."""
from unified import ROOT,guard,dump,sha,forbid_labels,RelationMasker
from variance_regularizer_r33 import SpreadModel as DistilledModel
from cached_profile_store import CachedProfileStore
from official_pretrained_cpu_probe import unique_rows,score
from type_pool_control import type_means
from legacy_core.src.graphio import Graph
import torch
import numpy as np
import argparse,json,random,time,sys


def schedule(meta,seed,updates):
    rng=np.random.RandomState(seed);fit=meta['split']['fit'];sizes={g['tag']:g for g in meta['graphs']};result=[]
    batch_max=1 if meta['split']['granularity']=='entity' else 8
    while len(result)<updates:
        batch=[];nodes=0;edges=0
        for i in rng.permutation(len(fit)):
            tag=fit[int(i)];n=sizes[tag]['nodes'];e=sizes[tag]['edges']
            if batch and (len(batch)>=batch_max or nodes+n>100000 or edges+e>250000):
                result.append(batch);batch=[];nodes=edges=0
                if len(result)==updates:return result
            batch.append(tag);nodes+=n;edges+=e
        if batch:result.append(batch)
    return result[:updates]


def batch_graph(store,tags,nr):
    graphs=[store.graph(tag) for tag in tags]
    if len(graphs)==1:return graphs[0]
    offsets=np.cumsum([0]+[g.num_nodes for g in graphs[:-1]])
    empty=[torch.empty(0,device='cuda',dtype=torch.int64) for _ in range(nr)]
    return Graph('batch/'+','.join(tags),sum(g.num_nodes for g in graphs),torch.cat([g.x for g in graphs]),
                 torch.cat([g.edge_index+int(off) for g,off in zip(graphs,offsets)],dim=1),torch.cat([g.etype for g in graphs]),
                 torch.cat([g.edge_attr for g in graphs]),torch.cat([g.ntype for g in graphs]),empty,empty,empty)


def run(ds,seed,variant):
    torch.set_num_threads(6);guard();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    plan_path=ROOT/'R33_SPREAD_AMPLIFICATION_PLAN.json';plan=json.loads(plan_path.read_text(encoding='utf-8'));setting=plan['configurations'][variant]
    meta=json.loads((ROOT/'data'/ds/'MANIFEST.json').read_text(encoding='utf-8'));grain=meta['split']['granularity']
    original=json.loads((ROOT/'EXPERIMENT_CONFIG.json').read_text(encoding='utf-8'));cfg=dict(model=dict(original['model']),mask=dict(original['mask']),distillation=setting)
    cfg['model'].update(hidden=64 if grain=='entity' else 256,norm='none',decoder='shared_gat',embedding_view='last_layer',negative_mode='uniform',sampler_seed=seed)
    cfg['mask']['mode']='uniform';updates=plan['optimizer_updates'];order=schedule(meta,seed,updates)
    out=ROOT/'results'/variant/ds/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'SCORE_SEAL.json').exists():print('REUSE_SEALED',variant,ds,seed,flush=True);return
    run_config=dict(plan_sha256=sha(plan_path),effective_model=cfg,updates=updates,graph_batches=order,seed=seed,dataset=ds,
         dependency_sha256={n:sha(ROOT/'code'/n) for n in ('research_r33.py','variance_regularizer_r33.py','unified.py','distilled_model.py','cached_native_store.py','cached_profile_store.py','typed_link_model.py','paper_input_store.py','type_pool_control.py','official_pretrained_cpu_probe.py')})
    dump(out/'RUN_CONFIG.json',run_config)
    store=CachedProfileStore(ROOT/'data'/ds,meta,budget=plan['graph_cache_max_bytes'])
    masker=RelationMasker(cfg,np.ones(meta['relations']));model=DistilledModel(meta['feature_dim'],meta['relations'],cfg).cuda()
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.0005)
    curve=[];resume=out/'RESUMABLE.pt';checkpoint=out/'checkpoint.pt';started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cuda',weights_only=False)
        if state['run_config']!=run_config:raise ValueError('Changed completed R33 configuration')
        model.load_state_dict(state['model']);curve=state['curve']
    else:
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=False)
            if state['run_config']!=run_config:raise ValueError('Cannot resume a changed R33 configuration')
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);curve=state['curve']
            random.setstate(state['random_state']);torch.set_rng_state(state['torch_state']);torch.cuda.set_rng_state_all(state['cuda_state'])
        for step in range(len(curve),updates):
            guard();model.train();graph=batch_graph(store,order[step],meta['relations'])
            mask=masker.sample(graph,generator=model._generator(graph.device,'node_mask'))
            loss,_=model(graph,mask)
            if not torch.isfinite(loss):raise ValueError('Nonfinite R8 objective')
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            if setting['mode']=='distilled':model.ema_update()
            curve.append(dict(step=step+1,graphs=order[step],loss=float(loss.detach()),nodes=graph.num_nodes,edges=graph.num_edges,
                parts=dict(model.last_loss_parts),elapsed_seconds=time.monotonic()-started,graph_cache_bytes=store.used))
            if len(order[step])>1:model._normal_graph_cache.clear()
            del graph,loss
            if (step+1)%25==0:
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),curve=curve,run_config=run_config,
                    random_state=random.getstate(),torch_state=torch.get_rng_state(),cuda_state=torch.cuda.get_rng_state_all()),resume)
                print('R33_TRAIN',ds,variant,seed,step+1,'/',updates,'loss',curve[-1]['loss'],'seconds',curve[-1]['elapsed_seconds'],
                      'peakGiB',torch.cuda.max_memory_allocated()/1024**3,flush=True)
        torch.save(dict(model=model.state_dict(),curve=curve,config=cfg,seed=seed,run_config=run_config),checkpoint)
    training_seconds=time.monotonic()-started;model.eval();vectors={};ids=[];offset=0
    vector_home=out/'frozen_vectors';vector_home.mkdir(exist_ok=True);vector_files={}
    for group in ('fit','reference','test'):
        values=[]
        for tag in meta['split'][group]:
            guard();g=store.graph(tag)
            with torch.no_grad():value=model.embed(g)
            if grain=='graph':value=type_means(value,g.ntype,meta['node_types'])
            array=value.float().cpu().numpy();values.append(array)
            path=vector_home/(tag+'.npy');np.save(path,array,allow_pickle=False);vector_files[str(path.relative_to(out))]=sha(path)
            if group=='test':
                ids.append(np.array([int(tag.replace('graph',''))]) if grain=='graph' else np.arange(offset,offset+len(array)));offset+=len(array)
            del g,value
        vectors[group]=np.concatenate(values)
    index=vectors['fit'];guard();center=index.mean(0,dtype=np.float64);scale=index.std(0,dtype=np.float64);scale[scale<1e-6]=1.
    unique,_,count=unique_rows(index);norm=(unique-center)/scale
    ref=score(norm,count,(vectors['reference']-center)/scale,[10])[10]
    target=score(norm,count,(vectors['test']-center)/scale,[10])[10];threshold=float(np.quantile(ref,.99))
    np.savez_compressed(out/'TARGET_SCORES.npz',ids=np.concatenate(ids),score=target)
    np.savez_compressed(out/'REFERENCE_COMPONENTS.npz',score=ref,threshold=np.array(threshold))
    dump(out/'INDEX_AUDIT.json',dict(index_points=len(index),unique_vectors=len(unique),k=10,normal_moments_only=True,labels_read=False,
        duplicate_multiplicities_preserved=True,full_graph_inference=True,embedding_view='last_layer',exact_CPU_distance=True))
    dump(out/'FROZEN_TRAINING.json',dict(config=cfg,optimizer_updates=len(curve),normal_graph_exposures=sum(len(row['graphs']) for row in curve),
        normal_graph_passes=sum(len(row['graphs']) for row in curve)/len(meta['split']['fit']),training_seconds=training_seconds,seed=seed,
        device=torch.cuda.get_device_name(0),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),run_config=run_config))
    files={n:sha(out/n) for n in ('checkpoint.pt','RUN_CONFIG.json','TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','INDEX_AUDIT.json')};files.update(vector_files)
    dump(out/'SCORE_SEAL.json',dict(dataset=ds,variant=variant,seed=seed,granularity=grain,evaluated_units=offset,threshold=threshold,reference_quantile=.99,
        config_file=str(out/'RUN_CONFIG.json'),config_sha256=sha(out/'RUN_CONFIG.json'),code_sha256=sha(__file__),manifest_sha256=sha(ROOT/'data'/ds/'MANIFEST.json'),
        score_files=files,labels_read=False,model_and_threshold_frozen_before_labels=True,development_only=True,not_author_MGDA_code_reproduction=True))
    print('R33_TRAINING_FROZEN',ds,variant,seed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--variant',required=True);a=p.parse_args()
    sys.addaudithook(forbid_labels)
    try:run(a.dataset,a.seed,a.variant)
    except Exception as error:
        dump(ROOT/'results'/a.variant/a.dataset/f'seed{a.seed}/FAILURE.json',dict(error=repr(error),population_not_reduced=True));raise
