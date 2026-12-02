"""R34: distilled encoder + label-free checkpoint selection + spread warmup.

Per dataset (R34_UNIFIED_STABILITY_PLAN.json):
  theia : 'EDAPT-U-r34-oas' 400 updates; OAS-whitened KNN readout (primary, raw q99)
          plus EDAPT-U-r34 distance readout sealed alongside from the same checkpoint.
  cadets: 'Spread-r34'      200 updates; frozen vectors only (spread_ratio_r34.py seals ratio readout).

Checkpoint selection (label-free): every 25 steps embed two fixed fit selection graphs,
sample 2048 entities each, metric = mean intra-graph pairwise L2 / (mean per-dim std + 1e-12);
lowest metric wins. Collapse cannot win: std -> 0 makes the metric explode.
"""
from unified import ROOT,guard,dump,sha,forbid_labels,RelationMasker
from variance_regularizer_r34 import SpreadModel as DistilledModel
from cached_profile_store import CachedProfileStore
from official_pretrained_cpu_probe import unique_rows,score
from oas_geometry import geometry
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


def selection_metric(model,store,tags,rng):
    feats=[]
    for tag in tags:
        g=store.graph(tag)
        with torch.no_grad():v=model.embed(g)
        v=v.float().cpu().numpy()
        if len(v)>2048:v=v[rng.choice(len(v),2048,replace=False)]
        feats.append(torch.from_numpy(v));del g
    std=sum(float(f.std(0).mean()) for f in feats)/len(feats)
    intra=sum(float(torch.cdist(f,f).mean()) for f in feats)/len(feats)
    return intra/max(std,1e-12)


def seal_distance(dest,vectors,ids):
    index=vectors['fit'];center=index.mean(0,dtype=np.float64);scale=index.std(0,dtype=np.float64);scale[scale<1e-6]=1.
    unique,_,count=unique_rows(index);norm=(unique-center)/scale
    ref=score(norm,count,(vectors['reference']-center)/scale,[10])[10]
    target=score(norm,count,(vectors['test']-center)/scale,[10])[10];threshold=float(np.quantile(ref,.99))
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/'TARGET_SCORES.npz',ids=ids,score=target)
    np.savez_compressed(dest/'REFERENCE_COMPONENTS.npz',score=ref,threshold=np.array(threshold))
    dump(dest/'INDEX_AUDIT.json',dict(index_points=len(index),unique_vectors=len(unique),k=10,readout='distance',normal_moments_only=True,
        labels_read=False,duplicate_multiplicities_preserved=True,embedding_view='last_layer',exact_CPU_distance=True))
    return threshold,len(target),dest


def seal_oas(dest,vectors,ids,grain='entity',plan_label='R34_UNIFIED_STABILITY_PLAN.json'):
    index=vectors['fit'].astype(np.float64)
    unique,_,weights=unique_rows(index)
    center,_,whitener,cov=geometry(unique,weights)
    mem=(unique-center)@whitener
    ref=score(mem,weights,(vectors['reference'].astype(np.float64)-center)@whitener,[10])[10]
    target=score(mem,weights,(vectors['test'].astype(np.float64)-center)@whitener,[10])[10]
    threshold=float(np.quantile(ref,.99))
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/'TARGET_SCORES.npz',ids=ids,score=target)
    np.savez_compressed(dest/'REFERENCE_COMPONENTS.npz',score=ref,threshold=np.array(threshold))
    np.savez_compressed(dest/'NORMAL_GEOMETRY.npz',center=center,transform=whitener,covariance=cov)
    dump(dest/'GEOMETRY_AUDIT.json',dict(dimension=unique.shape[1],normal_units=int(weights.sum()),unique_normal_vectors=len(unique),
        pooling='entity' if grain=='entity' else 'native-type means',readout='OAS-whitened k=10',labels_read=False,exact_CPU_distance=True))
    return threshold,len(target),dest


def run(ds,seed,variant,plan_name='R34_UNIFIED_STABILITY_PLAN.json'):
    torch.set_num_threads(6);guard();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    plan_path=ROOT/plan_name;plan=json.loads(plan_path.read_text(encoding='utf-8'));setting=plan['configurations'][variant]
    assert setting['dataset']==ds,'variant/dataset mismatch'
    meta=json.loads((ROOT/'data'/ds/'MANIFEST.json').read_text(encoding='utf-8'));grain=meta['split']['granularity']
    original=json.loads((ROOT/'EXPERIMENT_CONFIG.json').read_text(encoding='utf-8'));cfg=dict(model=dict(original['model']),mask=dict(original['mask']),distillation=setting)
    cfg['model'].update(hidden=64 if grain=='entity' else 256,norm='none',decoder='shared_gat',embedding_view='last_layer',negative_mode='uniform',sampler_seed=seed)
    cfg['mask']['mode']='uniform';updates=int(setting['updates']);warmup=int(setting['warmup_steps']);order=schedule(meta,seed,updates)
    out=ROOT/'results'/variant/ds/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'SCORE_SEAL.json').exists():print('REUSE_SEALED',variant,ds,seed,flush=True);return
    run_config=dict(plan_sha256=sha(plan_path),effective_model=cfg,updates=updates,warmup_steps=warmup,selection_every=25,graph_batches=order,seed=seed,dataset=ds,
         dependency_sha256={n:sha(ROOT/'code'/n) for n in ('research_r34.py','variance_regularizer_r34.py','unified.py','distilled_model.py','cached_native_store.py','cached_profile_store.py','typed_link_model.py','paper_input_store.py','type_pool_control.py','official_pretrained_cpu_probe.py','oas_geometry.py')})
    dump(out/'RUN_CONFIG.json',run_config)
    store=CachedProfileStore(ROOT/'data'/ds,meta,budget=1073741824)
    masker=RelationMasker(cfg,np.ones(meta['relations']));model=DistilledModel(meta['feature_dim'],meta['relations'],cfg).cuda()
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.0005)
    curve=[];resume=out/'RESUMABLE.pt';checkpoint=out/'checkpoint.pt';started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    sel_tags=meta['split']['fit'][-2:];sel_rng=np.random.RandomState(seed+1000)
    best=None;best_state=None;selection_curve=[]
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cuda',weights_only=False)
        if state['run_config']!=run_config:raise ValueError('Changed completed R34 configuration')
        model.load_state_dict(state['model']);curve=state['curve'];best=state['selection']['best_ratio'];selection_curve=state['selection']['curve']
        if state['selection'].get('best_state'):
            model.load_state_dict({k:(v.cuda() if torch.is_tensor(v) else v) for k,v in state['selection']['best_state'].items()})
    else:
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=False)
            if state['run_config']!=run_config:raise ValueError('Cannot resume a changed R34 configuration')
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);curve=state['curve']
            best=state['selection']['best_ratio'];best_state=state['selection']['best_state'];selection_curve=state['selection']['curve']
            random.setstate(state['random_state']);torch.set_rng_state(state['torch_state']);torch.cuda.set_rng_state_all(state['cuda_state'])
        for step in range(len(curve),updates):
            guard();model.train();model.set_optimizer_step(step+1);graph=batch_graph(store,order[step],meta['relations'])
            mask=masker.sample(graph,generator=model._generator(graph.device,'node_mask'))
            loss,_=model(graph,mask)
            if not torch.isfinite(loss):raise ValueError('Nonfinite R34 objective')
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            if setting['mode']=='distilled':model.ema_update()
            curve.append(dict(step=step+1,graphs=order[step],loss=float(loss.detach()),nodes=graph.num_nodes,edges=graph.num_edges,
                parts=dict(model.last_loss_parts),elapsed_seconds=time.monotonic()-started))
            if len(order[step])>1:model._normal_graph_cache.clear()
            del graph,loss
            if (step+1)%25==0:
                model.eval();ratio=selection_metric(model,store,sel_tags,sel_rng);model.train()
                selection_curve.append(dict(step=step+1,ratio=round(ratio,6)))
                if best is None or ratio<best:
                    best=ratio;best_state={k:(v.detach().cpu().clone() if torch.is_tensor(v) else v) for k,v in model.state_dict().items()}
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),curve=curve,run_config=run_config,
                    selection=dict(best_ratio=best,best_state=best_state,curve=selection_curve),
                    random_state=random.getstate(),torch_state=torch.get_rng_state(),cuda_state=torch.cuda.get_rng_state_all()),resume)
                print('R34_TRAIN',ds,variant,seed,step+1,'/',updates,'loss',curve[-1]['loss'],'sel',round(ratio,4),'best',None if best is None else round(best,4),
                      'seconds',curve[-1]['elapsed_seconds'],'peakGiB',torch.cuda.max_memory_allocated()/1024**3,flush=True)
        if best_state is not None:
            model.load_state_dict({k:(v.cuda() if torch.is_tensor(v) else v) for k,v in best_state.items()})
        torch.save(dict(model=model.state_dict(),curve=curve,config=cfg,seed=seed,run_config=run_config,
            selection=dict(best_ratio=best,selected_step=None if not selection_curve else selection_curve[int(np.argmin([r['ratio'] for r in selection_curve]))]['step'],curve=selection_curve)),checkpoint)
    selected_step=None if not selection_curve else selection_curve[int(np.argmin([r['ratio'] for r in selection_curve]))]['step']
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
    dump(out/'FROZEN_TRAINING.json',dict(config=cfg,optimizer_updates=len(curve),selected_checkpoint_step=selected_step,best_selection_ratio=best,
        selection_curve=selection_curve,normal_graph_exposures=sum(len(row['graphs']) for row in curve),
        normal_graph_passes=sum(len(row['graphs']) for row in curve)/len(meta['split']['fit']),training_seconds=training_seconds,seed=seed,
        device=torch.cuda.get_device_name(0),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),run_config=run_config))
    if setting['readout']=='oas':
        seals=[]
        seals.append((variant,)+seal_oas(ROOT/'results'/variant/ds/f'seed{seed}',vectors,np.concatenate(ids),grain,plan_name))
        seals.append((variant+'-distance',)+seal_distance(ROOT/'results'/(variant+'-distance')/ds/f'seed{seed}',vectors,np.concatenate(ids)))
        for name,threshold,units,dest in seals:
            dump(dest/'READOUT_DEFINITION.json',dict(source_checkpoint=str(out/'checkpoint.pt'),source_checkpoint_sha256=sha(out/'checkpoint.pt'),
                method=name,no_retraining=True,scoring_labels_read=False,selected_checkpoint_step=selected_step,
                threshold_rule='quantile(reference, 0.99), raw domain; predeclared',plan=plan_name,
                plan_sha256=sha(plan_path),elapsed_seconds=time.monotonic()-started))
            dump(dest/'SCORE_SEAL.json',dict(dataset=ds,variant=name,seed=seed,granularity=grain,evaluated_units=units,threshold=threshold,reference_quantile=.99,
                config_file=str(out/'RUN_CONFIG.json'),config_sha256=sha(out/'RUN_CONFIG.json'),code_sha256=sha(__file__),
                manifest_sha256=sha(ROOT/'data'/ds/'MANIFEST.json'),
                score_files={n:sha(dest/n) for n in ('TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','READOUT_DEFINITION.json')},
                labels_read=False,model_and_threshold_frozen_before_labels=True,development_only=True,original_source_seal=str(out/'checkpoint.pt')))
    else:
        index=vectors['fit'];center=index.mean(0,dtype=np.float64);scale=index.std(0,dtype=np.float64);scale[scale<1e-6]=1.
        unique,_,count=unique_rows(index);norm=(unique-center)/scale
        ref=score(norm,count,(vectors['reference']-center)/scale,[10])[10]
        target=score(norm,count,(vectors['test']-center)/scale,[10])[10];threshold=float(np.quantile(ref,.99))
        np.savez_compressed(out/'TARGET_SCORES.npz',ids=np.concatenate(ids),score=target)
        np.savez_compressed(out/'REFERENCE_COMPONENTS.npz',score=ref,threshold=np.array(threshold))
        dump(out/'INDEX_AUDIT.json',dict(index_points=len(index),unique_vectors=len(unique),k=10,normal_moments_only=True,labels_read=False,
            duplicate_multiplicities_preserved=True,full_graph_inference=True,embedding_view='last_layer',exact_CPU_distance=True))
        files={n:sha(out/n) for n in ('checkpoint.pt','RUN_CONFIG.json','TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','INDEX_AUDIT.json')};files.update(vector_files)
        dump(out/'SCORE_SEAL.json',dict(dataset=ds,variant=variant,seed=seed,granularity=grain,evaluated_units=offset,threshold=threshold,reference_quantile=.99,
            config_file=str(out/'RUN_CONFIG.json'),config_sha256=sha(out/'RUN_CONFIG.json'),code_sha256=sha(__file__),manifest_sha256=sha(ROOT/'data'/ds/'MANIFEST.json'),
            score_files=files,labels_read=False,model_and_threshold_frozen_before_labels=True,development_only=True,not_author_MGDA_code_reproduction=True))
    print('R34_TRAINING_FROZEN',ds,variant,seed,'selected_step',selected_step,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--variant',required=True)
    p.add_argument('--plan',default='R34_UNIFIED_STABILITY_PLAN.json');a=p.parse_args()
    sys.addaudithook(forbid_labels);run(a.dataset,a.seed,a.variant,a.plan)
